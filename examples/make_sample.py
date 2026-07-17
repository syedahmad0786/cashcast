"""18 months of realistic SMB daily revenue: weekly seasonality (weekends
quiet), gentle growth, month-end invoice spikes, noise, one bad month."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

rng = np.random.default_rng(11)
HERE = Path(__file__).parent

days = pd.date_range("2025-01-01", periods=545, freq="D")
weekday_level = np.array([950, 1000, 1020, 990, 1100, 420, 260])  # Mon..Sun
base = weekday_level[days.weekday]
trend = np.linspace(0, 260, len(days))
month_end = np.where(days.day >= 28, 380, 0)
slump = np.where((days >= "2025-08-01") & (days < "2025-09-01"), -320, 0)
noise = rng.normal(0, 90, len(days))
amount = np.clip(base + trend + month_end + slump + noise, 0, None).round(2)

pd.DataFrame({"date": days.strftime("%Y-%m-%d"), "amount": amount}) \
  .to_csv(HERE / "sample_revenue.csv", index=False)
print(f"wrote {len(days)} days -> sample_revenue.csv")
