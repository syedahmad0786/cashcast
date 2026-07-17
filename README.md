<p align="center">
  <img src="https://img.shields.io/badge/Python-3.11+-3776AB?logo=python&logoColor=white" alt="Python"/>
  <img src="https://img.shields.io/badge/papers-Holt--Winters_1960_·_Chronos--Bolt_2025-blueviolet" alt="Papers"/>
  <img src="https://img.shields.io/badge/every_forecast-backtested-7ee787" alt="Backtested"/>
  <img src="https://img.shields.io/badge/API_keys-none_required-7ee787" alt="No keys"/>
  <img src="https://img.shields.io/badge/License-MIT-green" alt="MIT"/>
</p>

# cashcast — SMB cash-flow forecasting that admits when it's wrong

Upload daily revenue. Get a 30/60/90-day forecast, uncertainty bands, and a
pessimistic runway date ("under the bad band, you go cash-negative on X").

**[→ live demo](https://cashcast-live.streamlit.app)** *(input → output, no keys, data stays in your browser session)*

## The honesty contract

Most forecasting tools show you a confident line. cashcast shows you three
things first:

1. **Backtest MAPE** — error on the last 28 days the model never saw
2. **A naive baseline** — same-weekday-last-week; if the model can't beat
   it, the UI says **"do not trust this forecast"** in red
3. **Empirical bands** — 10th/90th percentiles of *actual backtest
   residuals*, not distributional wishful thinking

Verified on the bundled 18-month sample: Holt-Winters **16.0% MAPE vs 30.8%
naive** — the model earns its line.

## Two engines, one contract

| Engine | Year | Status |
|---|---|---|
| Holt-Winters exponential smoothing (statsmodels) | 1957/1960 | **verified** — default |
| [Chronos-Bolt](https://github.com/amazon-science/chronos-forecasting) zero-shot (`amazon/chronos-bolt-tiny`) | 2025 | code-complete, optional (`pip install chronos-forecasting`), **not yet verified on our hardware** — the badge stays off until it runs for real |

Same backtest, same bands, same baseline gate for both — foundation model
or 1960s math, nobody skips the exam. (Why take Chronos seriously: 600M+
downloads, and Chronos-2 currently tops GIFT-Eval among pretrained models.)

## Quickstart

```bash
pip install -r requirements.txt
python examples/make_sample.py
streamlit run demo/streamlit_app.py
```

```python
from cashcast.forecast import forecast, runway
fc = forecast(df, horizon=30)                  # df: date, amount
runway(fc, cash_on_hand=20000, daily_fixed_costs=1150)
# {'pessimistic_breach_day': None, 'cash_end_lo': 17240.37}
```

## Honest scope (v0.1)

Revenue only (expenses enter as a constant daily figure); refuses to
forecast with under ~3 months of history; bands assume the future resembles
the backtest window. A real cash crunch from a lost client is a structural
break no curve sees coming — cashcast tells you where the cliff is *if the
world stays the same*, which is exactly what it says on the label.

---

<p align="center">Built by <a href="https://github.com/syedahmad0786">Ahmad Bukhari</a> — AI &amp; Automation Architect · <i>agentic systems that run real businesses, not just demos</i></p>
