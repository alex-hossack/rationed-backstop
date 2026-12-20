# Step 1 of the buyback paper: build the full dataset. Prints counts only, never outcomes.
#
# Colab setup (first cell):
#   from google.colab import drive; drive.mount('/content/drive')
#   Put buyback_kill_test.py and this file in the Drive folder named in DATA_DIR, then run:
#   %run "/content/drive/MyDrive/buyback_paper/build_data.py"
#
# Everything is saved to Google Drive, so a Colab disconnect loses nothing and a rerun
# picks up where it stopped (prices are cached one file per day).
#
# Takes roughly 20-30 minutes the first time (about 730 business days of prices).

import io, os, re, sys, time
from datetime import date

import numpy as np
import pandas as pd
import requests

DATA_DIR = "/content/drive/MyDrive/buyback_paper"
OUT = os.path.join(DATA_DIR, "data")
START, END = date(2024, 1, 2), date(2026, 11, 30)      # registered sample window
BUCKETS = ["7Y to 10Y", "10Y to 20Y", "20Y to 30Y"]
UA = {"User-Agent": "Mozilla/5.0 (academic research alexander.hossack@yale.edu)"}
CUSIP = re.compile(r"\b912[0-9A-Z]{6}\b")

sys.path.insert(0, DATA_DIR)
import buyback_kill_test as k   # reuses the tested price download, yield and curve code

k.PRICE_DIR = os.path.join(DATA_DIR, "fedinvest_prices")
k.START, k.END = START, END
os.makedirs(OUT, exist_ok=True)


def step(msg):
    print(f"\n== {msg}")


# ------------------------------------------------------------------ 1. prices
def build_prices():
    path = os.path.join(OUT, "panel.parquet")
    if os.path.exists(path):
        print("  panel.parquet exists, skipping (delete it to rebuild)")
        return pd.read_parquet(path)
    p, n_bdays = k.load_prices()
    days = p["date"].nunique()
    print(f"  business days with prices: {days}/{n_bdays} ({100 * days / n_bdays:.1f}%)")
    p = k.add_yields(p)
    a = k.auctions()
    a.to_csv(os.path.join(OUT, "auctions.csv"), index=False)
    recent = {}
    for d in sorted(p["date"].unique()):
        r = a[(a["auction_date"] <= d) & (a["auction_date"] > d - pd.Timedelta(days=90))]
        recent[d] = set(r["cusip"])
    p = k.residuals(p, recent)
    p.to_parquet(path, index=False)
    print(f"  saved panel.parquet: {len(p):,} security-days, {p['cusip'].nunique()} securities")
    return p


# ------------------------------------------------------------------ 2. buyback tables
def build_buybacks():
    tables = k.buyback_tables()
    ops = next(t for t in tables.values() if "maturity_bucket" in t.columns)
    sec = next(t for t in tables.values() if "cusip_nbr" in t.columns)
    ops.to_csv(os.path.join(OUT, "buyback_operations_all.csv"), index=False)
    sec.to_csv(os.path.join(OUT, "buyback_security_details_all.csv"), index=False)

    ops = ops.copy()
    ops["operation_date"] = pd.to_datetime(ops["operation_date"])
    for c in ["total_par_amt_offered", "max_par_amt_redeemed", "total_par_amt_accepted",
              "nbr_issues_eligible", "nbr_issues_accepted"]:
        ops[c] = pd.to_numeric(ops[c], errors="coerce")
    def keep_type(o):
        return (o["operation_type"].eq("Liquidity Support")
                & o["security_type"].str.contains("Nominal", na=False)
                & o["maturity_bucket"].isin(BUCKETS)
                & (o["operation_date"] >= pd.Timestamp(START)))
    keep = (ops["operation_type"].eq("Liquidity Support")
            & ops["security_type"].str.contains("Nominal", na=False)
            & ops["maturity_bucket"].isin(BUCKETS)
            & ops["operation_date"].between(pd.Timestamp(START), pd.Timestamp(END)))
    ops_all = ops[keep_type(ops)].sort_values(["maturity_bucket", "operation_date"])
    ops_all.to_csv(os.path.join(OUT, "ops_incl_after_window.csv"), index=False)
    ops = ops[keep].sort_values(["maturity_bucket", "operation_date"]).reset_index(drop=True)
    ops["q"] = ops["max_par_amt_redeemed"] / ops["total_par_amt_offered"]
    ops.to_csv(os.path.join(OUT, "ops.csv"), index=False)

    print(f"  qualifying operations: {len(ops)} "
          f"({', '.join(f'{b}: {(ops.maturity_bucket == b).sum()}' for b in BUCKETS)})")
    print(f"  first qualifying operation: {ops['operation_date'].min().date()}")
    return ops, sec


# ------------------------------------------------------------------ 3. eligible lists
FD_FILES = "https://fiscaldata.treasury.gov/static-data/published-reports/buybacks/"
FOLDER = {"BBPA": "preliminary", "BBA": "announcement", "BBR": "result"}


def fetch_text(url):
    """Fiscal Data gives bare file names (e.g. BBPA_20250604174000.xml); they live under
    static-data/published-reports/buybacks/<preliminary|announcement|result>/ (checked in a
    browser, Dec 2026: the June 4, 2025 file lists 31 CUSIPs, matching nbr_issues_eligible)."""
    if "/" not in url:
        prefix = url.split("_")[0].upper()
        url = FD_FILES + FOLDER.get(prefix, "preliminary") + "/" + url
    cands = [url] if url.startswith("http") else [
        "https://home.treasury.gov" + url, "https://www.treasurydirect.gov" + url,
        "https://fiscaldata.treasury.gov" + url]
    for u in cands:
        try:
            r = requests.get(u, headers=UA, timeout=60)
            if r.ok and r.content:
                return r.content
        except requests.RequestException:
            pass
    return None


def cusips_from(content):
    if content is None:
        return set()
    if content[:4] == b"%PDF":
        try:
            import pdfplumber
        except ImportError:
            os.system("pip -q install pdfplumber")
            import pdfplumber
        with pdfplumber.open(io.BytesIO(content)) as pdf:
            text = " ".join(pg.extract_text() or "" for pg in pdf.pages)
    else:
        text = content.decode("utf-8", errors="replace")
    return set(CUSIP.findall(text))


def build_eligible(ops):
    path = os.path.join(OUT, "eligible.csv")
    done = pd.read_csv(path, dtype=str) if os.path.exists(path) else pd.DataFrame(
        columns=["operation_date", "operation_start_time_est", "cusip", "source"])
    have = set(zip(done["operation_date"], done["operation_start_time_est"]))
    rows, problems = [], []
    for i, o in ops.iterrows():
        key = (str(o["operation_date"].date()), str(o["operation_start_time_est"]))
        if key in have:
            continue
        found, src = set(), None
        for col in ("preliminary_ann_xml", "preliminary_ann_pdf"):
            link = str(o.get(col) or "").strip()
            if link and link.lower() != "null":
                found = cusips_from(fetch_text(link))
                if found:
                    src = col
                    break
        n_expected = o["nbr_issues_eligible"]
        if not found or (pd.notna(n_expected) and len(found) != int(n_expected)):
            problems.append((key[0], o["maturity_bucket"], len(found), n_expected))
        rows += [dict(operation_date=key[0], operation_start_time_est=key[1], cusip=c,
                      source=src) for c in sorted(found)]
        time.sleep(0.2)
        print(f"  eligible lists: {i + 1}/{len(ops)}", end="\r")
    print()
    out = pd.concat([done, pd.DataFrame(rows)], ignore_index=True)
    out.to_csv(path, index=False)
    n_ops = out.groupby(["operation_date", "operation_start_time_est"]).ngroups
    print(f"  eligible lists saved for {n_ops}/{len(ops)} operations")
    if problems:
        print(f"  CHECK: {len(problems)} operations with no list, or a CUSIP count that differs "
              f"from nbr_issues_eligible (first 10):")
        for p in problems[:10]:
            print(f"    {p[0]}  {p[1]}  found {p[2]}, expected {p[3]}")
    return out


# ------------------------------------------------------------------ 4. cap changes (for H5)
def build_cap_changes(ops):
    """Changes are detected on all qualifying operations, including those after Nov 30, 2026,
    so that a change announced inside the window but first used after it is not missed.
    Such changes are flagged (first_op_after_window) and NOT counted in the registered total."""
    allp = os.path.join(OUT, "ops_incl_after_window.csv")
    if os.path.exists(allp):
        ops = pd.read_csv(allp, parse_dates=["operation_date"])
        for c in ["total_par_amt_offered", "max_par_amt_redeemed"]:
            ops[c] = pd.to_numeric(ops[c], errors="coerce")
    """Every change in a bucket's per-operation maximum. Announcement dates must be filled in
    by hand from Treasury refunding statements and press releases (pre-registered rule)."""
    rows = []
    for b, g in ops.groupby("maturity_bucket"):
        g = g.sort_values("operation_date").reset_index(drop=True)
        for j in range(1, len(g)):
            old, new = g.loc[j - 1, "max_par_amt_redeemed"], g.loc[j, "max_par_amt_redeemed"]
            if pd.notna(old) and pd.notna(new) and new != old:
                prior = g.loc[max(0, j - 4):j - 1, "total_par_amt_offered"]
                rows.append(dict(
                    bucket=b, last_op_old_cap=g.loc[j - 1, "operation_date"].date(),
                    first_op_new_cap=g.loc[j, "operation_date"].date(), old_cap=old, new_cap=new,
                    pct_change_cap=100 * (new - old) / old,
                    dq_ex_ante=(new - old) / prior.mean(), n_prior_ops=len(prior),
                    first_op_after_window=g.loc[j, "operation_date"] > pd.Timestamp(END),
                    announcement_date="", announcement_source=""))
    cc = pd.DataFrame(rows)
    path = os.path.join(OUT, "cap_changes_TO_DATE.csv")
    cc.to_csv(path, index=False)
    n_in = int((~cc["first_op_after_window"]).sum()) if len(cc) else 0
    print(f"  cap changes with first new-cap operation inside the window: {n_in}")
    print(f"  cap changes first used after Nov 30, 2026 (flagged, not counted): {len(cc) - n_in}")
    print("  saved to cap_changes_TO_DATE.csv; announcement dates still to be filled in by hand")
    return cc


if __name__ == "__main__":
    step("1/4 Prices, yields and curve residuals (nothing printed about them)")
    build_prices()
    step("2/4 Buyback operations")
    ops, sec = build_buybacks()
    step("3/4 Eligible securities per operation")
    build_eligible(ops)
    step("4/4 Cap changes")
    build_cap_changes(ops)
    print(f"\nAll files are in {OUT}. No outcome statistics were computed or printed.")
