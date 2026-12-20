# EXPLORATORY (not registered). Run after analysis.py. Results go to results/exploratory.md.
#   %run "/content/drive/MyDrive/buyback_paper/exploratory.py"
import os
import numpy as np
import pandas as pd

D = "/content/drive/MyDrive/buyback_paper"
IN, OUT = os.path.join(D, "data"), os.path.join(D, "results")
EVENT = pd.Timestamp("2026-08-19")
EXCL_DATES = ["2024-07-31", "2026-08-19", "2024-01-31", "2024-05-01", "2024-10-30", "2025-02-05",
              "2025-04-30", "2025-07-30", "2025-11-05", "2026-02-04", "2026-05-06", "2026-08-05", "2026-11-04"]

panel = pd.read_parquet(os.path.join(IN, "panel.parquet"))
panel["date"] = pd.to_datetime(panel["date"])
auc = pd.read_csv(os.path.join(IN, "auctions.csv"), parse_dates=["auction_date"])
days = pd.DatetimeIndex(sorted(panel["date"].unique()))


def X(m, t1=2.0, t2=10.0):
    a, b = m / t1, m / t2
    f2 = (1 - np.exp(-a)) / a
    return np.column_stack([np.ones_like(m), f2, f2 - np.exp(-a), (1 - np.exp(-b)) / b - np.exp(-b)])


fit = {}
for d, g in panel.groupby("date"):
    r = set(auc[(auc["auction_date"] <= d) & (auc["auction_date"] > d - pd.Timedelta(days=90))]["cusip"])
    f = g[(g["m"] >= 1) & ~g["cusip"].isin(r)]
    if len(f) >= 20:
        beta, *_ = np.linalg.lstsq(X(f["m"].values), f["y"].values, rcond=None)
        fit[d] = X(np.array([2.0, 10.0, 20.0, 30.0])) @ beta * 100
FIT = pd.DataFrame(fit, index=["y2", "y10", "y20", "y30"]).T
FIT["s30_2"] = FIT["y30"] - FIT["y2"]

ex = set()
for d in EXCL_DATES:
    i = days.searchsorted(pd.Timestamp(d))
    ex |= set(days[max(0, i - 10): i + 11])


def chg(s, d0, k):
    i = days.searchsorted(d0)
    if i < 1 or i + k >= len(days):
        return np.nan
    return s.get(days[i + k], np.nan) - s.get(days[i - 1], np.nan)


lines = ["# Exploratory (not registered)", "", "## Persistence of the Aug 19 level move (bp, placebo p)", "```"]
rows = []
for col in ["y2", "y10", "y20", "y30", "s30_2"]:
    for k in (0, 1, 2, 5, 10):
        ev = chg(FIT[col], EVENT, k)
        pl = np.array([chg(FIT[col], d, k) for d in days if d not in ex and d != EVENT])
        pl = pl[np.isfinite(pl)]
        rows.append(dict(series=col, window=f"0 to +{k}", change_bp=ev, placebo_p=(np.abs(pl) >= abs(ev)).mean()))
t = pd.DataFrame(rows).pivot(index="series", columns="window", values=["change_bp", "placebo_p"])
lines += [t.to_string(float_format="{:.3f}".format), "```", ""]

a20 = auc[(auc["auction_date"] >= EVENT - pd.Timedelta(days=3)) & (auc["auction_date"] <= EVENT + pd.Timedelta(days=3))]
lines += ["## Auctions within 3 days of Aug 19", "```", a20.to_string(), "```"]
txt = "\n".join(lines)
print(txt)
open(os.path.join(OUT, "exploratory.md"), "w").write(txt)
