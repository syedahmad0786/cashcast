"""cashcast engines — 1960 math vs. 2025 foundation models, honestly benchmarked.

Engine A: Holt-Winters exponential smoothing (Holt 1957, Winters 1960).
Engine B: Chronos-Bolt (Amazon, 2025) — zero-shot time-series foundation
          model. Optional: activates only if `chronos-forecasting` is
          installed; everything else works without it.

Both report the SAME honest artifacts: a backtest MAPE on the last 28 days
the model never saw, and empirical uncertainty bands from backtest
residuals — no bands invented from thin air.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

BACKTEST_DAYS = 28


@dataclass
class Forecast:
    engine: str
    horizon: int
    dates: list[str]
    mean: list[float]
    lo: list[float]                 # empirical 10th percentile band
    hi: list[float]                 # empirical 90th percentile band
    backtest_mape: float            # % error on held-out last 28 days
    naive_mape: float               # same-weekday-last-week baseline


def _prep(df: pd.DataFrame) -> pd.Series:
    s = df.copy()
    s["date"] = pd.to_datetime(s["date"])
    daily = s.groupby("date")["amount"].sum().asfreq("D").fillna(0.0)
    return daily


def _mape(actual: np.ndarray, pred: np.ndarray) -> float:
    mask = np.abs(actual) > 1e-9
    return float(np.mean(np.abs((actual[mask] - pred[mask]) / actual[mask])) * 100)


def _naive_forecast(train: pd.Series, horizon: int) -> np.ndarray:
    """Same weekday last week — the baseline every fancy model must beat."""
    last_week = train.iloc[-7:].to_numpy()
    reps = int(np.ceil(horizon / 7))
    return np.tile(last_week, reps)[:horizon]


def _hw_fit_predict(train: pd.Series, horizon: int) -> np.ndarray:
    from statsmodels.tsa.holtwinters import ExponentialSmoothing

    model = ExponentialSmoothing(
        train.clip(lower=0.01), trend="add", seasonal="add",
        seasonal_periods=7, initialization_method="estimated").fit()
    return np.asarray(model.forecast(horizon))


def _chronos_fit_predict(train: pd.Series, horizon: int) -> np.ndarray:
    """Zero-shot: no fitting at all — that's the foundation-model pitch."""
    import torch
    from chronos import BaseChronosPipeline

    pipe = BaseChronosPipeline.from_pretrained(
        "amazon/chronos-bolt-tiny", device_map="cpu", torch_dtype=torch.float32)
    q, _ = pipe.predict_quantiles(
        context=torch.tensor(train.to_numpy(), dtype=torch.float32),
        prediction_length=horizon, quantile_levels=[0.5])
    return q[0, :, 0].numpy()


ENGINES = {"holt-winters": _hw_fit_predict, "chronos-bolt": _chronos_fit_predict}


def chronos_available() -> bool:
    try:
        import chronos  # noqa: F401
        return True
    except ImportError:
        return False


def forecast(df: pd.DataFrame, horizon: int = 30,
             engine: str = "holt-winters") -> Forecast:
    """df: columns date, amount (transactions or daily totals)."""
    daily = _prep(df)
    if len(daily) < BACKTEST_DAYS + 60:
        raise ValueError(f"need ≥{BACKTEST_DAYS + 60} days of history, "
                         f"got {len(daily)} — honesty over extrapolation")
    fn = ENGINES[engine]

    # 1) backtest on the last 28 days the model never saw
    train, test = daily.iloc[:-BACKTEST_DAYS], daily.iloc[-BACKTEST_DAYS:]
    bt_pred = np.clip(fn(train, BACKTEST_DAYS), 0, None)
    bt_mape = _mape(test.to_numpy(), bt_pred)
    naive_mape = _mape(test.to_numpy(), _naive_forecast(train, BACKTEST_DAYS))
    resid = test.to_numpy() - bt_pred

    # 2) real forecast on full history; bands from backtest residuals
    mean = np.clip(fn(daily, horizon), 0, None)
    lo = np.clip(mean + np.quantile(resid, 0.10), 0, None)
    hi = mean + np.quantile(resid, 0.90)
    dates = pd.date_range(daily.index[-1] + pd.Timedelta(days=1),
                          periods=horizon).strftime("%Y-%m-%d").tolist()
    return Forecast(engine=engine, horizon=horizon, dates=dates,
                    mean=mean.round(2).tolist(), lo=lo.round(2).tolist(),
                    hi=hi.round(2).tolist(), backtest_mape=round(bt_mape, 1),
                    naive_mape=round(naive_mape, 1))


def runway(fc: Forecast, cash_on_hand: float, daily_fixed_costs: float) -> dict:
    """Cumulative cash trajectory under the pessimistic (lo) band."""
    net_lo = np.array(fc.lo) - daily_fixed_costs
    traj = cash_on_hand + np.cumsum(net_lo)
    breach = int(np.argmax(traj < 0)) if (traj < 0).any() else None
    return {"pessimistic_breach_day": (fc.dates[breach] if breach is not None else None),
            "cash_end_lo": round(float(traj[-1]), 2)}
