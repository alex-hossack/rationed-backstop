# Kill test: Treasury's Aug 19, 2026 long-end buyback expansion.
# Paste this whole file into ONE Colab cell and run it. About 2-4 minutes.
#
# Design (fixed before seeing any data):
#   Each day, fit a smooth curve (Nelson-Siegel-Svensson) to nominal coupon yields.
#   A bond's residual (yield minus the curve, in bp) measures how cheap it is.
#   Treated: remaining maturity just ABOVE 10 years on Aug 19 (inside the expanded
#   10-20 year bucket). Control: just BELOW 10 years (the 7-10 bucket, not expanded).
#   gap_t = mean residual(treated) - mean residual(control).
#
# STOP if any rule fails:
#   Rule 1 (data): prices on >= 95% of business days May 1 - Nov 30, 2026; every
#     band bond priced on >= 95% of days; buyback results found for operations
#     Sep 9 - Nov 4, with >= 90% of accepted nominal 7-30y CUSIPs in the price panel.
#   Rule 2 (parallel trends): over the 60 trading days before Aug 19, the gap has
#     no trend that is significant at 5% AND larger than 0.5 bp over 3 days.
#   Rule 3 (power): minimum detectable one-day effect, 2.8 x SD of daily gap
#     changes, is <= 2.0 bp.
# It prints NOTHING about the gap on or after Aug 19, so the result can't be peeked at.

import io, json, os, re, time
from datetime import date, datetime, timedelta

import numpy as np
import pandas as pd
import requests

START, END = date(2026, 5, 1), date(2026, 11, 30)
EVENT = date(2026, 8, 19)
OPS_FROM, OPS_TO = date(2026, 9, 9), date(2026, 11, 4)
CUTOFF, BAND, BAND_WIDE = 10.0, 1.5, 2.5   # years
MIN_PER_GROUP = 4
RECENT_DAYS_GROUPS = 365   # drop bonds auctioned (or reopened) within a year of Aug 19
RECENT_DAYS_FIT = 90       # drop near on-the-run bonds from the curve fit
PRE_DAYS = 60
MAX_DRIFT_3D, MAX_MDE = 0.5, 2.0   # bp
PRICE_DIR = "fedinvest_prices"
UA = {"User-Agent": "Academic research alexander.hossack@yale.edu"}
FD = "https://api.fiscaldata.treasury.gov/services/api/fiscal_service"


# ------------------------------------------------------------ prices (FedInvest)
# A plain POST gets 403 (the site wants a session cookie and a form token), so the
# script loads the form first, copies its hidden fields, and posts back like a browser.
# Fallback: the GET version of the results page, read as an HTML table.
BASE = "https://www.treasurydirect.gov/GA-FI/FedInvest/"
COLS = ["cusip", "type", "rate", "maturity", "call", "buy", "sell", "eod"]
CUSIP = re.compile(r'^"?[0-9A-Z]{9}"?,')
_S = {}


def _session():
    if "s" not in _S:
        s = requests.Session()
        s.headers.update({"User-Agent": "Mozilla/5.0 (academic research "
                          "alexander.hossack@yale.edu)"})
        html = s.get(BASE + "selectSecurityPriceDate", timeout=30).text
        _S.update(s=s, html=html, form=_parse_form(html), log=[])
    return _S["s"], _S["form"]


def _parse_form(html):
    """Return the price-date form: the one with day/month/year fields (the page also
    has a site-search form, which must be skipped)."""
    best = None
    for action, body in re.findall(r"<form[^>]*?action=[\"']([^\"']*)[\"'][^>]*>(.*?)</form>",
                                   html, re.S | re.I):
        hidden, names, button = {}, [], None
        for tag in re.findall(r"<(?:input|select)[^>]*>", body, re.I):
            name = re.search(r'name=["\']([^"\']+)', tag)
            if not name:
                continue
            name = name.group(1)
            value = re.search(r'value=["\']([^"\']*)', tag)
            value = value.group(1) if value else ""
            kind = (re.search(r'type=["\']([^"\']+)', tag) or [None, "select"])[1].lower()
            names.append(name)
            if kind == "hidden":
                hidden[name] = value
            if kind == "submit" and "csv" in value.lower():
                button = (name, value)
        pick = lambda w: next((n for n in names if w in n.lower()), None)
        f = dict(action=requests.compat.urljoin(BASE + "selectSecurityPriceDate", action),
                 hidden=hidden, day=pick("day"), month=pick("month"), year=pick("year"),
                 button=button, names=names)
        score = sum(bool(f[k]) for k in ("day", "month", "year")) + ("fedinvest" in action.lower())
        if score >= 2 and (best is None or score > best[0]):
            best = (score, f)
    if best is None:
        return None
    f = best[1]
    meta = re.search(r'<meta[^>]*name=["\']_csrf["\'][^>]*content=["\']([^"\']+)', html, re.I)
    if meta and "_csrf" not in f["hidden"]:
        f["hidden"]["_csrf"] = meta.group(1)
    return f


def _as_frame(text):
    """CSV text or an HTML results table -> DataFrame with COLS, else None."""
    t = text.lstrip()
    if CUSIP.match(t):
        return pd.read_csv(io.StringIO(t), header=None, names=COLS, dtype=str)
    if "<table" in t.lower():
        try:
            for tab in pd.read_html(io.StringIO(t)):
                ok = tab.iloc[:, 0].astype(str).str.strip().str.fullmatch(r"[0-9A-Z]{9}")
                if tab.shape[1] >= 8 and ok.sum() > 0:
                    tab = tab[ok].iloc[:, :8].astype(str).replace({"nan": "", "None": ""})
                    tab = tab.apply(lambda c: c.str.strip())
                    tab.columns = COLS
                    return tab
        except ValueError:
            pass
    return None


def fetch_day(d):
    """Load the date page (session cookie + _csrf token), then post the date; the reply is
    an HTML table of every security's price. Form layout confirmed in a browser, Dec 2026."""
    path = os.path.join(PRICE_DIR, f"{d:%Y%m%d}.csv")
    if os.path.exists(path):
        df = pd.read_csv(path, dtype=str)
    else:
        s, _ = _session()
        df, log = None, _S["log"]
        try:
            page = s.get(BASE + "selectSecurityPriceDate", timeout=30).text
            tok = re.search(r'name="_csrf"[^>]*value="([^"]+)"', page) or \
                re.search(r'value="([^"]+)"[^>]*name="_csrf"', page)
            data = {"priceDate": f"{d:%Y-%m-%d}", "submit": "Show Prices",
                    "_csrf": tok.group(1) if tok else ""}
            r = s.post(BASE + "selectSecurityPriceDate", data=data, timeout=60,
                       headers={"Referer": BASE + "selectSecurityPriceDate",
                                "Origin": "https://www.treasurydirect.gov"})
            df = _as_frame(r.text)
            log.append(f"{d} POST -> {r.status_code}, token={'yes' if tok else 'no'}, "
                       f"table={'yes' if df is not None else 'no'}: {' '.join(r.text.split())[:150]}")
        except requests.RequestException as e:
            log.append(f"{d} POST -> {type(e).__name__}")
        time.sleep(0.3)
        if df is None:
            return None
        df.to_csv(path, index=False)   # only real downloads are cached
    df["date"] = pd.Timestamp(d)
    return df


def _explain_failure():
    f = _S.get("form")
    print("\nDEBUG (paste this):")
    print("  form found:", bool(f))
    if f:
        print("  action:", f["action"])
        print("  field names:", f["names"])
        print("  hidden fields:", list(f["hidden"]))
        print("  date fields:", f["day"], f["month"], f["year"], "  csv button:", f["button"])
    print("  last attempts:", _S.get("log", [])[-4:])
    print("  page snippet:", " ".join(_S.get("html", "").split())[:600])


def load_prices():
    os.makedirs(PRICE_DIR, exist_ok=True)
    bdays = pd.bdate_range(START, END)
    from pandas.tseries.holiday import USFederalHolidayCalendar
    hol = USFederalHolidayCalendar().holidays(START, END)
    bdays = [d.date() for d in bdays if d not in hol]
    frames = []
    for i, d in enumerate(bdays):
        f = fetch_day(d)
        if f is not None:
            frames.append(f)
        elif i >= 4 and not frames:
            break
        print(f"  prices: {i + 1}/{len(bdays)} days, {len(frames)} with data", end="\r")
    print()
    if not frames:
        _explain_failure()
        raise SystemExit("INVALID: no FedInvest prices downloaded; paste the DEBUG lines.")
    p = pd.concat(frames, ignore_index=True)
    p["type"] = p["type"].str.upper().str.strip()
    p = p[p["type"].str.contains("NOTE|BOND") & ~p["type"].str.contains("TIPS|FRN|INFLATION")]
    p = p[p["call"].fillna("").str.strip().isin(["", "0", "nan", "00/00/0000"])]   # no callables
    r = pd.to_numeric(p["rate"].str.replace("%", ""), errors="coerce")
    p["coupon"] = np.where(r < 0.2, r * 100, r)
    p["maturity"] = pd.to_datetime(p["maturity"], errors="coerce", format="mixed")
    eod, buy, sell = (pd.to_numeric(p[c], errors="coerce") for c in ("eod", "buy", "sell"))
    p["price"] = eod.where(eod > 0, (buy + sell) / 2)
    p = p.dropna(subset=["coupon", "maturity", "price"]).query("price > 20")
    return p[["date", "cusip", "coupon", "maturity", "price"]], len(bdays)


# ------------------------------------------------------------ yields
def _ytm(price, coupon, mat, settle):
    from dateutil.relativedelta import relativedelta
    from scipy.optimize import brentq
    nxt, k = mat, 0
    while nxt - relativedelta(months=6) > settle:
        nxt -= relativedelta(months=6)
        k += 1
    prev = nxt - relativedelta(months=6)
    w = (nxt - settle).days / (nxt - prev).days
    dirty = price + coupon / 2 * (1 - w)
    t = w + np.arange(k + 1)
    cf = np.full(k + 1, coupon / 2)
    cf[-1] += 100
    f = lambda y: (cf / (1 + y / 2) ** t).sum() - dirty
    try:
        return brentq(f, -0.05, 0.5) * 100
    except ValueError:
        return np.nan


def add_yields(p):
    p = p.copy()
    p["m"] = (p["maturity"] - p["date"]).dt.days / 365.25
    p = p[p["m"] > 0.5]
    p["y"] = [_ytm(pr, c, m.date(), d.date()) for pr, c, m, d in
              zip(p["price"], p["coupon"], p["maturity"], p["date"])]
    return p.dropna(subset=["y"])


def residuals(p, recent):
    """Daily NSS fit with fixed decay parameters (OLS), on 1-30y bonds that are not recent."""
    t1, t2 = 2.0, 10.0
    def X(m):
        a, b = m / t1, m / t2
        f2 = (1 - np.exp(-a)) / a
        return np.column_stack([np.ones_like(m), f2, f2 - np.exp(-a),
                                (1 - np.exp(-b)) / b - np.exp(-b)])
    out = []
    for d, g in p.groupby("date"):
        fit = g[(g["m"] >= 1) & ~g["cusip"].isin(recent.get(d, set()))]
        if len(fit) < 20:
            continue
        beta, *_ = np.linalg.lstsq(X(fit["m"].values), fit["y"].values, rcond=None)
        g = g.assign(resid=(g["y"].values - X(g["m"].values) @ beta) * 100)  # bp
        out.append(g)
    return pd.concat(out, ignore_index=True)


# ------------------------------------------------------------ Fiscal Data
def fd_get(endpoint, filt=None):
    rows, page = [], 1
    while True:
        params = {"page[size]": 10000, "page[number]": page}
        if filt:
            params["filter"] = filt
        # metadata gives full paths ("/services/api/fiscal_service/v1/..."); others are short
        url = ("https://api.fiscaldata.treasury.gov" + endpoint
               if endpoint.startswith("/services/") else FD + endpoint)
        r = requests.get(url, params=params, headers=UA, timeout=60)
        r.raise_for_status()
        j = r.json()
        rows += j.get("data", [])
        if page >= j.get("meta", {}).get("total-pages", 1):
            return pd.DataFrame(rows)
        page += 1


def auctions():
    a = fd_get("/v1/accounting/od/auctions_query", "auction_date:gte:2000-01-01")
    a["cusip"] = a["cusip"].str.upper()
    a["auction_date"] = pd.to_datetime(a["auction_date"], errors="coerce")
    return a[["cusip", "auction_date"]].dropna()


def buyback_tables():
    """Find the buyback endpoints from Fiscal Data's metadata rather than guessing names."""
    eps = []
    try:
        meta = requests.get("https://api.fiscaldata.treasury.gov/services/dtg/metadata/",
                            headers=UA, timeout=60).json()
        for ds in meta:
            if "buyback" in json.dumps(ds).lower():
                eps += [a.get("endpoint_txt") for a in ds.get("apis", []) if a.get("endpoint_txt")]
    except Exception as e:
        print("  metadata lookup failed:", e)
    eps = eps or ["/v1/accounting/od/buybacks_operations",
                  "/v1/accounting/od/buybacks_security_details"]
    tables = {}
    for ep in eps:
        try:
            tables[ep] = fd_get(ep)
            print(f"  {ep}: {len(tables[ep]):,} rows; fields: {', '.join(tables[ep].columns)}")
        except Exception as e:
            print(f"  {ep}: failed ({e})")
    return tables


def accepted_cusips(tables):
    """Security-level table = the one with a CUSIP field. Keep accepted rows in the window,
    nominal coupons in the 7-30 year buckets only (the design's universe; TIPS and short
    buckets are outside it). Rule fixed Dec 9, 2026, before the verdict was read."""
    ops = next((t for t in tables.values() if "maturity_bucket" in t.columns), None)
    for ep, t in tables.items():
        if ops is not None and "cusip_nbr" in t.columns:
            keys = ["operation_date", "operation_start_time_est"]
            t = t.merge(ops[keys + ["security_type", "maturity_bucket"]], on=keys, how="left")
            t = t[t["security_type"].str.contains("Nominal", na=False) &
                  t["maturity_bucket"].isin(["7Y to 10Y", "10Y to 20Y", "20Y to 30Y"])]
        cus = [c for c in t.columns if "cusip" in c.lower()]
        dts = [c for c in t.columns if "operation" in c.lower() and "date" in c.lower()] or \
              [c for c in t.columns if c.lower().endswith("date")]
        if not cus or not dts:
            continue
        t = t.assign(_d=pd.to_datetime(t[dts[0]], errors="coerce"))
        t = t[t["_d"].between(pd.Timestamp(OPS_FROM), pd.Timestamp(OPS_TO))]
        acc = [c for c in t.columns if "accept" in c.lower() and "amt" in c.lower()] or \
              [c for c in t.columns if "accept" in c.lower()]
        if acc:
            t = t[pd.to_numeric(t[acc[0]], errors="coerce").fillna(0) > 0]
        return ep, t["_d"].nunique(), set(t[cus[0]].str.upper())
    return None, 0, set()


# ------------------------------------------------------------ main
def main():
    import statsmodels.api as sm
    print("1/4 Prices")
    p, n_bdays = load_prices()
    print("2/4 Yields and curve fits")
    p = add_yields(p)
    a = auctions()
    days = sorted(p["date"].unique())
    recent = {}
    for d in days:
        r = a[(a["auction_date"] <= d) & (a["auction_date"] > d - pd.Timedelta(days=RECENT_DAYS_FIT))]
        recent[d] = set(r["cusip"])
    p = residuals(p, recent)
    print("3/4 Buyback results")
    tables = buyback_tables()
    ep, n_ops, acc = accepted_cusips(tables)

    # groups, fixed on Aug 19 (or the last priced day before it)
    ev = pd.Timestamp(EVENT)
    pre_days = [d for d in days if d < ev][-PRE_DAYS:]
    base = p[p["date"] == max(pre_days)].copy()
    base["m_ev"] = (base["maturity"] - ev).dt.days / 365.25
    yr_ago = a[(a["auction_date"] <= ev) & (a["auction_date"] > ev - pd.Timedelta(days=RECENT_DAYS_GROUPS))]
    base = base[~base["cusip"].isin(set(yr_ago["cusip"]))]
    band = BAND
    for band in (BAND, BAND_WIDE):
        T = base[(base["m_ev"] > CUTOFF) & (base["m_ev"] <= CUTOFF + band)]["cusip"]
        C = base[(base["m_ev"] >= CUTOFF - band) & (base["m_ev"] <= CUTOFF)]["cusip"]
        if len(T) >= MIN_PER_GROUP and len(C) >= MIN_PER_GROUP:
            break
    grp = pd.concat([pd.Series("T", index=T), pd.Series("C", index=C)])

    # Rule 1: data
    day_cov = len(days) / n_bdays
    bond_cov = (p[p["cusip"].isin(grp.index)].groupby("cusip")["date"].nunique() / len(days)
                ).reindex(grp.index).fillna(0)
    acc_cov = len(acc & set(p["cusip"])) / len(acc) if acc else 0.0
    r1 = (day_cov >= 0.95 and (bond_cov >= 0.95).all() and len(T) >= MIN_PER_GROUP
          and len(C) >= MIN_PER_GROUP and n_ops > 0 and acc_cov >= 0.90)

    # Rules 2 and 3: pre-period only
    q = p[p["date"].isin(pre_days) & p["cusip"].isin(grp.index)].copy()
    q["g"] = q["cusip"].map(grp)
    gap = q.groupby(["date", "g"])["resid"].mean().unstack().dropna()
    gap = (gap["T"] - gap["C"]).sort_index()
    tt = np.arange(len(gap))
    ols = sm.OLS(gap.values, sm.add_constant(tt)).fit(cov_type="HAC", cov_kwds={"maxlags": 5})
    slope, pval = ols.params[1], ols.pvalues[1]
    drift3 = abs(slope * 3)
    r2 = not (pval < 0.05 and drift3 > MAX_DRIFT_3D)
    dg = gap.diff().dropna()
    sd = dg.std()
    sd_robust = 1.4826 * (dg - dg.median()).abs().median()
    mde = 2.8 * sd
    r3 = mde <= MAX_MDE

    print("\n4/4 Results (pre-period only; nothing on or after Aug 19 is shown)")
    print(f"\nRULE 1 data")
    print(f"  business days with prices: {len(days)}/{n_bdays} = {100 * day_cov:.1f}% (need 95%)")
    print(f"  band: +/-{band} years around {CUTOFF}y   treated {len(T)}, control {len(C)} "
          f"(need {MIN_PER_GROUP} each)")
    print(f"  lowest day coverage among band bonds: {100 * bond_cov.min():.1f}% (need 95%)")
    print(f"  buyback table used: {ep}   operations in Sep 9 - Nov 4: {n_ops}   "
          f"accepted CUSIPs: {len(acc)}, in price panel: {100 * acc_cov:.0f}% (need 90%)")
    print(f"\n  Band bonds (maturity, coupon, years to maturity on Aug 19):")
    show = base[base["cusip"].isin(grp.index)].assign(group=lambda x: x["cusip"].map(grp))
    print(show.sort_values("m_ev")[["group", "cusip", "maturity", "coupon", "m_ev"]]
          .to_string(index=False, float_format="{:.2f}".format))
    print(f"\nRULE 2 parallel trends ({len(gap)} trading days before Aug 19)")
    print(f"  trend {slope:+.3f} bp/day (HAC p = {pval:.3f}); 3-day drift {drift3:.2f} bp "
          f"(fail only if p < 0.05 AND drift > {MAX_DRIFT_3D})")
    print(f"\nRULE 3 power")
    print(f"  SD of daily gap changes {sd:.2f} bp (robust {sd_robust:.2f}); "
          f"one-day MDE {mde:.2f} bp (need <= {MAX_MDE}); three-day MDE {mde * 3 ** .5:.2f} bp")
    print(f"  curve-fit error, median absolute residual: {p['resid'].abs().median():.1f} bp")

    print("\n" + "=" * 60)
    for k, ok in (("Rule 1 data", r1), ("Rule 2 trends", r2), ("Rule 3 power", r3)):
        print(f"{k:16s} {'PASS' if ok else 'FAIL'}")
    if not acc or len(gap) < 40:
        print("VERDICT: INVALID. Data didn't load fully, so this says nothing about the idea.")
    else:
        print("VERDICT:", "CONTINUE" if r1 and r2 and r3 else "STOP")
    print("=" * 60)
    p.to_csv("treasury_panel.csv", index=False)
    print("Saved treasury_panel.csv (full panel; the event-window numbers are in there, "
          "so leave them alone until the plan is pre-registered)")


if __name__ == "__main__":
    main()
