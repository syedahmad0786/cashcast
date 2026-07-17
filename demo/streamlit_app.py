"""cashcast LIVE DEMO — upload daily revenue, get a 30/60/90-day forecast
with honest uncertainty bands and a pessimistic runway date. No API keys."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).parent))

import pandas as pd
import streamlit as st

from aixcel_brand import brand, footer
from cashcast.forecast import chronos_available, forecast, runway

st.set_page_config(page_title="cashcast — cash-flow forecasting demo",
                   page_icon="📈", layout="wide")
brand("📈 cashcast",
      "**Upload daily revenue → 30/60/90-day forecast with honest bands.** "
      "Every forecast is backtested on the last 28 days the model never saw, "
      "and must beat a same-weekday-last-week baseline to earn your trust. "
      "[Code](https://github.com/syedahmad0786/cashcast)",
      chips=["Holt-Winters 1960", "Chronos-Bolt 2025 (optional)",
             "backtested MAPE", "no API keys"])

left, right = st.columns([1, 2], gap="large")

with left:
    st.subheader("1 · Your revenue")
    up = st.file_uploader("CSV with columns: date, amount", type=["csv"])
    use_sample = st.button("…or try 18 months of sample revenue",
                           type="primary", use_container_width=True)
    horizon = st.select_slider("Forecast horizon (days)", [30, 60, 90], 30)
    engines = ["holt-winters"] + (["chronos-bolt"] if chronos_available() else [])
    engine = st.selectbox("Engine", engines)
    if not chronos_available():
        st.caption("Chronos-Bolt engine off on this host (needs torch); "
                   "Holt-Winters is the verified default.")
    st.divider()
    cash = st.number_input("Cash on hand", 0.0, value=20000.0, step=1000.0)
    fixed = st.number_input("Daily fixed costs", 0.0, value=1150.0, step=50.0)

if "cdf" not in st.session_state:
    st.session_state.cdf = None
if up is not None:
    st.session_state.cdf = pd.read_csv(up)
elif use_sample:
    st.session_state.cdf = pd.read_csv(ROOT / "examples" / "sample_revenue.csv")

df = st.session_state.cdf
if df is None:
    with right:
        st.info("⬅ Upload revenue history or click the sample. "
                "You need ~3 months of dailies minimum — the model refuses "
                "to extrapolate from less.")
    st.stop()

with right:
    st.subheader("2 · Forecast")
    try:
        fc = forecast(df, horizon=horizon, engine=engine)
    except ValueError as e:
        st.error(str(e))
        st.stop()

    beats = fc.backtest_mape < fc.naive_mape
    c1, c2, c3 = st.columns(3)
    c1.metric(f"{horizon}-day expected revenue", f"{sum(fc.mean):,.0f}")
    c2.metric("Backtest error (MAPE)", f"{fc.backtest_mape}%",
              delta=f"naive baseline {fc.naive_mape}%", delta_color="inverse")
    c3.metric("Beats naive baseline", "yes ✅" if beats else "NO ⚠️")
    if not beats:
        st.warning("This model does NOT beat the trivial baseline on your "
                   "data — do not trust this forecast. (Most tools would "
                   "hide this. We won't.)")

    hist = df.copy()
    hist["date"] = pd.to_datetime(hist["date"])
    daily = hist.groupby("date")["amount"].sum().tail(120)
    chart = pd.concat([
        pd.DataFrame({"date": daily.index, "history": daily.values}),
        pd.DataFrame({"date": pd.to_datetime(fc.dates), "forecast": fc.mean,
                      "pessimistic": fc.lo, "optimistic": fc.hi}),
    ]).set_index("date")
    st.line_chart(chart, height=320)

    st.subheader("3 · Runway (pessimistic band)")
    r = runway(fc, cash, fixed)
    if r["pessimistic_breach_day"]:
        st.error(f"⚠️ Under the pessimistic band you go cash-negative on "
                 f"**{r['pessimistic_breach_day']}**. Cash at horizon end: "
                 f"{r['cash_end_lo']:,.0f}")
    else:
        st.success(f"Even under the pessimistic band, cash stays positive. "
                   f"Cash at horizon end: {r['cash_end_lo']:,.0f}")

    out = pd.DataFrame({"date": fc.dates, "forecast": fc.mean,
                        "lo_p10": fc.lo, "hi_p90": fc.hi})
    st.download_button("Download forecast CSV", out.to_csv(index=False).encode(),
                       "cashcast_forecast.csv", "text/csv")

footer("bands come from backtest residuals, never from wishful thinking")
