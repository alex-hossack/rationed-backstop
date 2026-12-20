# Registered analysis for "A Rationed Backstop" (OSF preregistration, Dec 18, 2026; DEVIATIONS.md D1-D3).
# COMMIT THIS FILE TO GITHUB BEFORE RUNNING IT. It reads the files built by build_data.py and
# writes results.md plus CSVs to buyback_paper/results/.
#
# Colab:
#   from google.colab import drive; drive.mount('/content/drive')
#   %run "/content/drive/MyDrive/buyback_paper/analysis.py"

import os, sys
from datetime import date

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf

sys.path.insert(0, "/content/drive/MyDrive/buyback_paper")
import buyback_kill_test as k   # same group rule as the pre-period check

DATA_DIR = "/content/drive/MyDrive/buyback_paper"
IN = os.path.join(DATA_DIR, "data")
OUT = os.path.join(DATA_DIR, "results")
os.makedirs(OUT, exist_ok=True)
UA = {"User-Agent": "Mozilla/5.0 (academic research alexander.hossack@yale.edu)"}

DRY_RUN = True   # True: check inputs and sample sizes only, print no outcomes. Set False for the real run.
EVENT = pd.Timestamp("2026-08-19")
WINDOWS = {"day 0": 0, "days 0 to +2": 2, "days 0 to +10": 10}
PRE_DAYS = 60

# D1: cap-change events (announcement date, bucket, old cap, cap known on the day, realized cap,
# control bucket)
EVENTS = [
    ("2024-07-31", "7Y to 10Y", 2e9, 4e9, 4e9, "10Y to 20Y"),
    ("2026-08-19", "10Y to 20Y", 2e9, 4e9, 6e9, "7Y to 10Y"),
    ("2026-08-19", "20Y to 30Y", 2e9, 4e9, 6e9, "7Y to 10Y"),
]
BUCKET_RANGE = {"7Y to 10Y": (7, 10), "10Y to 20Y": (10, 20), "20Y to 30Y": (20, 30)}
# D3: quarterly refunding statement dates (placebo exclusions)
REFUNDING_DATES = ["2024-01-31", "2024-05-01", "2024-07-31", "2024-10-30", "2025-02-05",
                   "2025-04-30", "2025-07-30", "2025-11-05", "2026-02-04", "2026-05-06",
                   "2026-08-05", "2026-11-04"]
EXCLUDE_BDAYS = 10
TOL_PRICE = 0.05          # H6b: gaps within +/- 0.05 per $100 count as zero
OUTLIER_BP = 25           # robustness rule
EXPANDED = (pd.Timestamp("2026-09-09"), pd.Timestamp("2026-11-04"))

report = []


def say(s=""):
    print(s)
    report.append(s)


def table(df, floatfmt="{:.3f}"):
    s = df.to_string(float_format=floatfmt.format)
    say("```\n" + s + "\n```")


# ------------------------------------------------------------------ load
panel = pd.read_parquet(os.path.join(IN, "panel.parquet"))
panel["date"] = pd.to_datetime(panel["date"])
panel["maturity"] = pd.to_datetime(panel["maturity"])
ops = pd.read_csv(os.path.join(IN, "ops.csv"), parse_dates=["operation_date"])
import re
def _norm(b):   # "7Y to 10Y", "7-10 Year", ... -> "7Y to 10Y"
    n = re.findall(r"\d+", str(b))
    return f"{n[0]}Y to {n[1]}Y" if len(n) >= 2 else str(b)
ops["maturity_bucket"] = ops["maturity_bucket"].map(_norm)
assert {"7Y to 10Y", "10Y to 20Y", "20Y to 30Y"} <= set(ops["maturity_bucket"]), set(ops["maturity_bucket"])
elig = pd.read_csv(os.path.join(IN, "eligible.csv"), dtype=str)
elig["operation_date"] = pd.to_datetime(elig["operation_date"])
sec = pd.read_csv(os.path.join(IN, "buyback_security_details_all.csv"), dtype=str)
sec["operation_date"] = sec["operation_date"].str[:10]
sec["operation_date"] = pd.to_datetime(sec["operation_date"])
sec["par"] = pd.to_numeric(sec["par_amt_accepted"], errors="coerce")
sec["px"] = pd.to_numeric(sec["weighted_avg_accepted_price"], errors="coerce")
sec["cusip"] = sec["cusip_nbr"].str.upper()
auc = pd.read_csv(os.path.join(IN, "auctions.csv"), parse_dates=["auction_date"])

days = pd.DatetimeIndex(sorted(panel["date"].unique()))
R = panel.pivot_table(index="date", columns="cusip", values="resid")     # residual, bp
Y = panel.pivot_table(index="date", columns="cusip", values="y")         # yield, %
P = panel.pivot_table(index="date", columns="cusip", values="price")
M = panel.pivot_table(index="date", columns="cusip", values="m")         # years to maturity


def shift_day(d, k):
    i = days.searchsorted(d)
    j = i + k
    return days[j] if 0 <= j < len(days) else None


def prev_day(d):
    i = days.searchsorted(d) - 1
    return days[i] if i >= 0 else None


# ------------------------------------------------------------------ fitted curve
def basis(m, t1=2.0, t2=10.0):
    a, b = m / t1, m / t2
    f2 = (1 - np.exp(-a)) / a
    return np.column_stack([np.ones_like(m), f2, f2 - np.exp(-a), (1 - np.exp(-b)) / b - np.exp(-b)])


def spline_basis(m, knots=(2, 5, 10, 20)):
    cols = [np.ones_like(m), m, m ** 2, m ** 3] + [np.clip(m - k, 0, None) ** 3 for k in knots]
    return np.column_stack(cols)


def recent_set(d, ndays):
    r = auc[(auc["auction_date"] <= d) & (auc["auction_date"] > d - pd.Timedelta(days=ndays))]
    return set(r["cusip"])


def refit(fitfun=basis, extra_exclude=None):
    """Residuals and fitted 2/10/20/30y yields under a given curve basis."""
    out_r, fitted = {}, {}
    for d, g in panel.groupby("date"):
        excl = recent_set(d, 90) | (extra_exclude(d) if extra_exclude else set())
        f = g[(g["m"] >= 1) & ~g["cusip"].isin(excl)]
        if len(f) < 20:
            continue
        beta, *_ = np.linalg.lstsq(fitfun(f["m"].values), f["y"].values, rcond=None)
        out_r[d] = pd.Series((g["y"].values - fitfun(g["m"].values) @ beta) * 100, index=g["cusip"].values)
        fitted[d] = fitfun(np.array([2.0, 10.0, 20.0, 30.0])) @ beta
    return pd.DataFrame(out_r).T.sort_index(), pd.DataFrame(fitted, index=["y2", "y10", "y20", "y30"]).T


_, FIT = refit()

# H1 groups: identical rule to the pre-period check (fixed on the last priced day before Aug 19)
_a0 = max(d for d in days if d < EVENT)
_base = panel[panel["date"] == _a0].copy()
_base["m_ev"] = (_base["maturity"] - EVENT).dt.days / 365.25
_base = _base[~_base["cusip"].isin(recent_set(EVENT, k.RECENT_DAYS_GROUPS))]
for _band in (k.BAND, k.BAND_WIDE):
    TREATED = sorted(_base[(_base["m_ev"] > k.CUTOFF) & (_base["m_ev"] <= k.CUTOFF + _band)]["cusip"])
    CONTROL = sorted(_base[(_base["m_ev"] >= k.CUTOFF - _band) & (_base["m_ev"] <= k.CUTOFF)]["cusip"])
    if len(TREATED) >= k.MIN_PER_GROUP and len(CONTROL) >= k.MIN_PER_GROUP:
        break
# the control bond with the longest original term (a 30-year bond) is dropped in a robustness check
_mat = _base.set_index("cusip")["m_ev"]


# ------------------------------------------------------------------ placebo machinery
def excluded_days():
    ex = set()
    for d in [e[0] for e in EVENTS] + REFUNDING_DATES:
        i = days.searchsorted(pd.Timestamp(d))
        for j in range(i - EXCLUDE_BDAYS, i + EXCLUDE_BDAYS + 1):
            if 0 <= j < len(days):
                ex.add(days[j])
    return ex


EXCL = excluded_days()


def placebo_p(series_change_fn, event_day, k):
    """series_change_fn(d0, k) -> statistic for an event on day d0 with window k.
    p = share of eligible placebo days with |stat| >= |event stat| (event day itself excluded)."""
    ev = series_change_fn(event_day, k)
    stats = []
    for d in days:
        if d in EXCL or d == event_day:
            continue
        s = series_change_fn(d, k)
        if s is not None and np.isfinite(s):
            stats.append(s)
    stats = np.array(stats)
    p = (np.abs(stats) >= abs(ev)).mean() if len(stats) else np.nan
    return ev, p, len(stats)


def gap_series(Rmat, treated, control):
    ok = Rmat[treated + control].notna().all(axis=1)
    return (Rmat.loc[ok, treated].mean(axis=1) - Rmat.loc[ok, control].mean(axis=1))


def change(series):
    def f(d0, k):
        a, b = prev_day(d0), shift_day(d0, k)
        if a is None or b is None or a not in series.index or b not in series.index:
            return None
        return series[b] - series[a]
    return f


def holm(pvals):
    names = [n for n, p in pvals.items() if p is not None and np.isfinite(p)]
    ps = np.array([pvals[n] for n in names])
    order = np.argsort(ps)
    adj = np.empty(len(ps))
    running = 0
    for rank, i in enumerate(order):
        running = max(running, min(1, (len(ps) - rank) * ps[i]))
        adj[i] = running
    return dict(zip(names, adj))


FAMILY = {}

if DRY_RUN:
    print("DRY RUN (no outcomes)")
    print(f"  panel days {len(days)}, securities {panel['cusip'].nunique()}")
    print(f"  H1 groups band +/-{_band}y: treated {len(TREATED)}, control {len(CONTROL)}")
    print(f"  ops {len(ops)}, buckets {ops['maturity_bucket'].value_counts().to_dict()}")
    print(f"  ops with eligible lists: {elig['operation_date'].nunique()}")
    print(f"  security-detail rows {len(sec)}, accepted {int((sec['par'] > 0).sum())}")
    print(f"  placebo days available: {len([d for d in days if d not in EXCL])}")
    for d, b, *_ , ctrl in EVENTS:
        print(f"  H5 {d} {b}: prior ops {len(ops[(ops['maturity_bucket'] == b) & (ops['operation_date'] < pd.Timestamp(d))])}")
    sys.exit(0)

say("# Results: A Rationed Backstop")
say(f"Run on {date.today()}. Registered plan: OSF preregistration (Dec 18, 2026); deviations in DEVIATIONS.md.")
say(f"H1 groups (band +/-{_band}y): treated {len(TREATED)}, control {len(CONTROL)}.")
say(f"Price panel: {len(days)} business days, {panel['cusip'].nunique()} securities. "
    f"Operations: {len(ops)}. Placebo days available: {len([d for d in days if d not in EXCL])}.")

# ================================================================== H1
say("\n## H1. August 19, 2026: treated vs control (liquidity)")
gap = gap_series(R, TREATED, CONTROL)
h1 = []
for name, k in WINDOWS.items():
    ev, p, n = placebo_p(change(gap), EVENT, k)
    h1.append(dict(window=name, change_in_gap_bp=ev, placebo_p=p, n_placebo=n))
h1 = pd.DataFrame(h1).set_index("window")
table(h1)
FAMILY["H1 (day 0)"] = h1.loc["day 0", "placebo_p"]
b0 = h1.loc["day 0", "change_in_gap_bp"]

# regression form with HAC SEs
say("Regression form (security and day fixed effects, HAC 5 lags on the gap):")
pre = [d for d in gap.index if d < EVENT][-PRE_DAYS:]
rows = []
for name, k in WINDOWS.items():
    win = [d for d in gap.index if EVENT <= d <= shift_day(EVENT, k)]
    s = gap.loc[pre + win]
    X = sm.add_constant(pd.Series(s.index.isin(win).astype(float), index=s.index, name="event"))
    fit = sm.OLS(s.values, X.values).fit(cov_type="HAC", cov_kwds={"maxlags": 5})
    rows.append(dict(window=name, b=fit.params[1], se=fit.bse[1], p=fit.pvalues[1]))
table(pd.DataFrame(rows).set_index("window"))
say("Note: b here is the mean gap in the window minus the pre-period mean; the placebo table above reports the "
    "registered change-in-gap statistic.")

# ================================================================== H2
say("\n## H2. August 19, 2026: level move vs relative move (signaling)")
h2 = []
for col, label in [("y20", "fitted 20y"), ("y30", "fitted 30y")]:
    ev, p, n = placebo_p(change(FIT[col] * 100), EVENT, 0)
    h2.append(dict(measure=label, day0_change_bp=ev, placebo_p=p))
ev, p, n = placebo_p(change((FIT["y30"] - FIT["y2"]) * 100), EVENT, 0)
h2.append(dict(measure="fitted 30y minus 2y", day0_change_bp=ev, placebo_p=p))
h2 = pd.DataFrame(h2).set_index("measure")
h2["abs_vs_abs_b0"] = h2["day0_change_bp"].abs() / abs(b0) if b0 else np.nan
table(h2)
say(f"H2 prediction |level| > |b0| = {abs(b0):.2f} bp: "
    + ", ".join(f"{i}: {'yes' if abs(v) > abs(b0) else 'no'}" for i, v in h2["day0_change_bp"].items()))

# ================================================================== H5 (descriptive, D1)
say("\n## H5. All cap changes (descriptive: 3 events < 4, per registration)")


def bucket_bonds(d, bucket):
    """Eligible bonds in the bucket's most recent operation before d; fallback: maturity range."""
    o = ops[(ops["maturity_bucket"] == bucket) & (ops["operation_date"] < d)]
    excl = recent_set(d, 365)
    if len(o):
        last = o["operation_date"].max()
        c = set(elig.loc[elig["operation_date"] == last, "cusip"])
    else:
        lo, hi = BUCKET_RANGE[bucket]
        c = set(M.columns[(M.loc[prev_day(d)] > lo) & (M.loc[prev_day(d)] <= hi)])
    return sorted(c - excl)


h5 = []
for d, b, old, new_known, new_real, ctrl in EVENTS:
    d = pd.Timestamp(d)
    tb, cb = bucket_bonds(d, b), bucket_bonds(d, ctrl)
    tb, cb = [c for c in tb if c in R.columns], [c for c in cb if c in R.columns]
    prior = ops[(ops["maturity_bucket"] == b) & (ops["operation_date"] < d)].tail(4)
    off = pd.to_numeric(prior["total_par_amt_offered"], errors="coerce").mean()
    s = gap_series(R, tb, cb) if tb and cb else pd.Series(dtype=float)
    ev, p, n = placebo_p(change(s), d, 0) if len(s) else (np.nan, np.nan, 0)
    lv, lp, _ = placebo_p(change(FIT["y30"] * 100), d, 0)
    h5.append(dict(date=d.date(), bucket=b, control=ctrl, n_treated=len(tb), n_control=len(cb),
                   n_prior_ops=len(prior), dq_known=(new_known - old) / off,
                   dq_realized=(new_real - old) / off, pct_dcap=100 * (new_known - old) / old,
                   dgap_bp=ev, placebo_p=p, d30y_bp=lv, d30y_placebo_p=lp))
h5 = pd.DataFrame(h5)
table(h5.set_index(["date", "bucket"]))
h5.to_csv(os.path.join(OUT, "h5_events.csv"), index=False)
say("Prediction (descriptive): larger dq goes with more negative dgap. No regression is run (D1).")

# ================================================================== operation-level data
say("\n## Operation-level sample")
amt = None
try:
    import requests
    rows, page = [], 1
    while True:
        r = requests.get("https://api.fiscaldata.treasury.gov/services/api/fiscal_service/v1/accounting/od/auctions_query",
                         params={"page[size]": 10000, "page[number]": page,
                                 "fields": "cusip,issue_date,offering_amt,original_security_term"},
                         headers=UA, timeout=60).json()
        rows += r["data"]
        if page >= r["meta"]["total-pages"]:
            break
        page += 1
    amt = pd.DataFrame(rows)
    amt["issue_date"] = pd.to_datetime(amt["issue_date"], errors="coerce")
    amt["offering_amt"] = pd.to_numeric(amt["offering_amt"], errors="coerce")
    amt["cusip"] = amt["cusip"].str.upper()
except Exception as e:
    say(f"Could not load offering amounts ({e}); ShareAccepted terms dropped from H3.")

first_issue = amt.groupby("cusip")["issue_date"].min() if amt is not None else pd.Series(dtype="datetime64[ns]")
orig_term = amt.sort_values("issue_date").groupby("cusip")["original_security_term"].first() if amt is not None else pd.Series(dtype=str)


def outstanding(cusip, d):
    if amt is None:
        return np.nan
    a = amt[(amt["cusip"] == cusip) & (amt["issue_date"] <= d)]["offering_amt"].sum()
    bought = sec[(sec["cusip"] == cusip) & (sec["operation_date"] < d)]["par"].sum()
    return a - bought if a > 0 else np.nan


ops["q"] = pd.to_numeric(ops["max_par_amt_redeemed"], errors="coerce") / pd.to_numeric(ops["total_par_amt_offered"], errors="coerce")
rows = []
for _, o in ops.iterrows():
    d = o["operation_date"]
    a = prev_day(d)
    e = elig[elig["operation_date"] == d]["cusip"].unique()
    if a is None or len(e) == 0 or d not in R.index:
        continue
    acc = sec[(sec["operation_date"] == d) & (sec["par"] > 0)].set_index("cusip")
    for c in e:
        if c not in R.columns:
            continue
        r0, r1 = R.at[a, c], R.at[d, c]
        if not (np.isfinite(r0) and np.isfinite(r1)):
            continue
        bought = c in acc.index
        par = acc.at[c, "par"] if bought else 0.0
        out = outstanding(c, d)
        fi = first_issue.get(c, pd.NaT)
        rows.append(dict(op=str(d.date()) + "_" + o["maturity_bucket"], date=d, bucket=o["maturity_bucket"],
                         cusip=c, q=o["q"], expanded=float(EXPANDED[0] <= d <= EXPANDED[1]),
                         bought=float(bought), share=(par / out if out and np.isfinite(out) else np.nan),
                         d_resid=r1 - r0, resid_prior=r0, m=M.at[d, c],
                         age=((d - fi).days / 365.25) if pd.notna(fi) else np.nan,
                         acc_px=acc.at[c, "px"] if bought else np.nan, par=par,
                         eod_px=P.at[d, c], eod_px_prior=P.at[a, c]))
opd = pd.DataFrame(rows)
opd.to_csv(os.path.join(OUT, "operation_security_panel.csv"), index=False)
say(f"Security-operations: {len(opd)}; operations with data: {opd['op'].nunique()}; "
    f"accepted security-operations: {int(opd['bought'].sum())}.")

# ================================================================== H3
say("\n## H3. Operation days: bought vs eligible not bought")
use_share = opd["share"].notna().mean() > 0.9
f3 = "d_resid ~ bought + bought:q + bought:expanded" + (" + share + share:q + share:expanded" if use_share else "") + " + C(op)"
d3 = opd.dropna(subset=["d_resid", "q"] + (["share"] if use_share else []))
m3 = smf.ols(f3, d3).fit(cov_type="cluster", cov_kwds={"groups": d3["date"].astype(str)})
keep = [k for k in m3.params.index if not k.startswith("C(op)")]
table(pd.DataFrame({"coef": m3.params[keep], "se": m3.bse[keep], "p": m3.pvalues[keep]}))
say(f"N = {int(m3.nobs)}, operations = {d3['op'].nunique()}, SEs clustered by operation date."
    + ("" if use_share else " ShareAccepted dropped: outstanding amounts unavailable for >10% of rows."))
FAMILY["H3 (bought)"] = m3.pvalues["bought"]

# ================================================================== H6a
say("\n## H6a. Does Treasury buy the cheapest eligible bonds?")
d6 = opd.dropna(subset=["resid_prior", "age", "m"])
m6 = smf.ols("bought ~ resid_prior + age + m + C(op)", d6).fit(cov_type="cluster", cov_kwds={"groups": d6["date"].astype(str)})
table(pd.DataFrame({"coef": m6.params[["resid_prior", "age", "m"]], "se": m6.bse[["resid_prior", "age", "m"]],
                    "p": m6.pvalues[["resid_prior", "age", "m"]]}))
FAMILY["H6a"] = m6.pvalues["resid_prior"]
try:
    var = d6.groupby("op")["bought"].transform(lambda x: 0 < x.mean() < 1)
    dl = d6[var.astype(bool)]
    lg = smf.logit("bought ~ resid_prior + age + m + C(op)", dl).fit(disp=0, maxiter=200)
    say(f"Logit (ops with variation, N={int(lg.nobs)}): resid_prior coef {lg.params['resid_prior']:.3f}, p {lg.pvalues['resid_prior']:.3f}")
except Exception as e:
    say(f"Logit did not converge ({type(e).__name__}); linear probability model is primary, as registered.")

# ================================================================== H6b / H6c
say("\n## H6b. Price paid vs market (per $100 par)")
acc = opd[opd["bought"] == 1].dropna(subset=["acc_px", "eod_px"]).copy()
acc["gap"] = acc["acc_px"] - acc["eod_px"]
acc["gap_prior"] = acc["acc_px"] - acc["eod_px_prior"]
res = []
for col, label in [("gap", "same-day end-of-day (primary)"), ("gap_prior", "prior-day end-of-day (robustness)")]:
    w = acc.dropna(subset=[col])
    m = sm.WLS(w[col].values, np.ones(len(w)), weights=w["par"].values).fit(
        cov_type="cluster", cov_kwds={"groups": w["date"].astype(str).values})
    lo, hi = m.conf_int()[0]
    saving = ((-w[col]) * w["par"] / 100).sum()
    res.append(dict(benchmark=label, par_weighted_mean=m.params[0], ci_low=lo, ci_high=hi, p=m.pvalues[0],
                    unweighted_mean=w[col].mean(), n=len(w), treasury_saving_usd=saving))
res = pd.DataFrame(res).set_index("benchmark")
table(res, "{:.4f}")
pm = res.iloc[0]
verdict = ("within tolerance (treated as zero)" if abs(pm["par_weighted_mean"]) <= TOL_PRICE
           else ("Treasury paid less than market" if pm["par_weighted_mean"] < 0 else "Treasury paid MORE than market"))
say(f"Primary: {verdict}. Prediction: mean <= 0.")
FAMILY["H6b"] = pm["p"]

say("\n## H6c. Pricing gap vs q (operation level)")
og = acc.groupby(["op", "date"]).apply(lambda g: pd.Series({"gap": np.average(g["gap"], weights=g["par"]),
                                                             "q": g["q"].iloc[0]})).reset_index()
m6c = smf.ols("gap ~ q", og).fit(cov_type="cluster", cov_kwds={"groups": og["date"].astype(str)})
table(pd.DataFrame({"coef": m6c.params, "se": m6c.bse, "p": m6c.pvalues}))
say("Prediction: positive coefficient on q (lower q, more negative gap).")
FAMILY["H6c"] = m6c.pvalues["q"]

# ================================================================== H4 (secondary)
say("\n## H4 (secondary). q and cheapening over the next 5 business days")
rows = []
for op_id, g in opd.groupby("op"):
    d = g["date"].iloc[0]
    d5 = shift_day(d, 5)
    if d5 is None:
        continue
    cs = [c for c in g["cusip"] if c in R.columns]
    rows.append(dict(op=op_id, date=d, q=g["q"].iloc[0],
                     d_resid5=(R.loc[d5, cs] - R.loc[d, cs]).mean(),
                     d_y10=(FIT.at[d5, "y10"] - FIT.at[d, "y10"]) * 100 if d5 in FIT.index and d in FIT.index else np.nan))
h4 = pd.DataFrame(rows).dropna()
m4 = smf.ols("d_resid5 ~ q + d_y10", h4).fit(cov_type="cluster", cov_kwds={"groups": h4["date"].astype(str)})
table(pd.DataFrame({"coef": m4.params, "se": m4.bse, "p": m4.pvalues}))
say("Prediction: negative coefficient on q. Not part of the Holm family.")

# ================================================================== Holm
say("\n## Confirmatory family (Holm)")
adj = holm(FAMILY)
table(pd.DataFrame({"p": pd.Series(FAMILY), "holm_p": pd.Series(adj)}))
say("H5 is descriptive (D1) and not in the family.")

# ================================================================== robustness (registered)
say("\n## Robustness")
rob = []
old_bonds = [c for c in CONTROL if str(orig_term.get(c, "")).startswith("30")]
for name, ctrl in [(f"drop 30-year bonds from control ({len(old_bonds)})", [c for c in CONTROL if c not in old_bonds])]:
    ev, p, _ = placebo_p(change(gap_series(R, TREATED, ctrl)), EVENT, 0)
    rob.append(dict(check=name, day0_change_bp=ev, placebo_p=p))
for label, fn in [("curve decay 1.5/8", lambda m: basis(m, 1.5, 8)), ("curve decay 3/15", lambda m: basis(m, 3, 15)),
                  ("cubic spline curve", spline_basis)]:
    Ralt, _ = refit(fn)
    ev, p, _ = placebo_p(change(gap_series(Ralt, TREATED, CONTROL)), EVENT, 0)
    rob.append(dict(check=label, day0_change_bp=ev, placebo_p=p))
near_ev = lambda d: (recent_set(d, 7) if abs((d - EVENT).days) <= 7 else set())
Ralt, _ = refit(extra_exclude=near_ev)
ev, p, _ = placebo_p(change(gap_series(Ralt, TREATED, CONTROL)), EVENT, 0)
rob.append(dict(check="drop bonds auctioned within 5 bdays of event from fit", day0_change_bp=ev, placebo_p=p))
a0 = prev_day(EVENT)
ok = [c for c in TREATED + CONTROL if abs(R.at[a0, c]) <= OUTLIER_BP]
ev, p, _ = placebo_p(change(gap_series(R, [c for c in TREATED if c in ok], [c for c in CONTROL if c in ok])), EVENT, 0)
rob.append(dict(check=f"drop |prior resid| > {OUTLIER_BP} bp", day0_change_bp=ev, placebo_p=p))
for cut, label in [(15, "placebo cutoff 15y (both expanded; predict 0)"), (20, "cutoff 20y (both expanded; descriptive)")]:
    ex = recent_set(EVENT, 365)
    mm = M.loc[a0].dropna()
    above = [c for c in mm.index[(mm > cut) & (mm <= cut + 2.5)] if c not in ex]
    below = [c for c in mm.index[(mm > cut - 2.5) & (mm <= cut)] if c not in ex]
    if len(above) >= 2 and len(below) >= 2:
        ev, p, _ = placebo_p(change(gap_series(R, above, below)), EVENT, 0)
    else:
        ev, p = np.nan, np.nan
    rob.append(dict(check=f"{label} [{len(above)} vs {len(below)}]", day0_change_bp=ev, placebo_p=p))
table(pd.DataFrame(rob).set_index("check"))

with open(os.path.join(OUT, "results.md"), "w") as f:
    f.write("\n".join(report))
print(f"\nSaved results.md and CSVs to {OUT}")
