"""Clean raw price CSVs into a split-adjusted panel.

Steps per file:
  1. Keep only the primary USD listing (drops CAD/SEK/AUD/THB/INR/... cross-listings).
  2. Drop exact duplicate rows (several listings have every row duplicated).
  3. Back-adjust prices and volume for stock splits (SPLITS table), and verify each split
     against the raw price jump on the split date.
  4. Compute daily simple and log returns from adjusted closes.

Outputs (in ./clean/):
  prices_clean.csv  long format: date,ticker,open,high,low,close,vwap,volume,split_factor,ret,log_ret
  log_returns.csv   wide format: date x ticker daily log returns (model input)

Note: data has no dividends, so returns are price returns, not total returns.

Every *.csv in data_dir is processed. When adding a stock, add its splits to
SPLITS; a missed split will trip the MAX_DAILY_MOVE check and stop the run.

Usage: python3 clean_data.py [data_dir]
"""
import csv
import math
import os
import sys
from collections import defaultdict

# (ticker, first date trading on post-split basis, ratio new shares per old share)
SPLITS = [
    ("AAPL", "2020-08-31", 4),
    ("AMZN", "2022-06-06", 20),
    ("GOOG", "2022-07-18", 20),
    ("WMT", "2024-02-26", 3),
    ("NFLX", "2025-11-17", 10),
    ("NVDA", "2021-07-20", 4),
    ("NVDA", "2024-06-10", 10),
]

PRICE_COLS = ["open", "high", "low", "close_usd", "vwap"]
MAX_DAILY_MOVE = 0.40  # after adjustment, any larger move is flagged as a data error


def load_primary_usd(path):
    rows = list(csv.DictReader(open(path, newline="")))
    usd = [r for r in rows if r["currency"] == "USD"]
    codes = {r["infocode"] for r in usd}
    if len(codes) != 1:
        sys.exit(f"{path}: expected exactly one USD listing, found infocodes {codes}")

    by_date = {}
    for r in usd:
        d = r["marketdate"]
        if d in by_date:
            if by_date[d] != r:
                sys.exit(f"{path}: conflicting duplicate rows on {d}")
            continue
        by_date[d] = r
    out = [by_date[d] for d in sorted(by_date)]
    for r in out:
        if not r["close_usd"]:
            sys.exit(f"{path}: missing close on {r['marketdate']}")
    return out


def adjust_splits(ticker, rows):
    splits = [(d, k) for t, d, k in SPLITS if t == ticker]
    dates = [r["marketdate"] for r in rows]
    for d, k in splits:
        if d not in dates:
            sys.exit(f"{ticker}: split date {d} not in data")
        i = dates.index(d)
        implied = float(rows[i - 1]["close_usd"]) / float(rows[i]["close_usd"])
        # implied ratio = k / (1 + same-day return); allow +-15% for the real move
        if not (k / 1.15 < implied < k * 1.15):
            sys.exit(f"{ticker}: split {d} ratio {k} inconsistent with raw jump ({implied:.2f}x)")
        print(f"  {ticker}: {k}:1 split on {d} verified (raw price ratio {implied:.2f}x)")

    out = []
    for r in rows:
        factor = 1.0
        for d, k in splits:
            if r["marketdate"] < d:
                factor *= k
        rec = {"date": r["marketdate"], "ticker": ticker, "split_factor": factor}
        for c in PRICE_COLS:
            name = "close" if c == "close_usd" else c
            rec[name] = float(r[c]) / factor if r[c] else None
        rec["volume"] = float(r["volume"]) * factor if r["volume"] else None
        out.append(rec)
    return out


def add_returns(ticker, rows):
    prev = None
    for r in rows:
        if prev is None:
            r["ret"] = r["log_ret"] = None
        else:
            r["ret"] = r["close"] / prev - 1
            r["log_ret"] = math.log(r["close"] / prev)
            if abs(r["ret"]) > MAX_DAILY_MOVE:
                sys.exit(f"{ticker}: {r['ret']:.1%} move on {r['date']} after adjustment -- check data")
        prev = r["close"]


def main():
    data_dir = sys.argv[1] if len(sys.argv) > 1 else os.path.dirname(os.path.abspath(__file__))
    out_dir = os.path.join(data_dir, "clean")
    os.makedirs(out_dir, exist_ok=True)

    panel = []
    files = sorted(f for f in os.listdir(data_dir) if f.endswith(".csv"))
    for f in files:
        rows = load_primary_usd(os.path.join(data_dir, f))
        ticker = rows[0]["ticker"]
        rows = adjust_splits(ticker, rows)
        add_returns(ticker, rows)
        print(f"  {ticker}: {len(rows)} days {rows[0]['date']}..{rows[-1]['date']}")
        panel.extend(rows)

    tickers = sorted({r["ticker"] for r in panel})
    date_sets = {t: {r["date"] for r in panel if r["ticker"] == t} for t in tickers}
    common = set.intersection(*date_sets.values())
    for t, ds in date_sets.items():
        if ds != common:
            print(f"  warning: {t} has {len(ds - common)} dates not shared by all tickers")

    cols = ["date", "ticker", "open", "high", "low", "close", "vwap", "volume", "split_factor", "ret", "log_ret"]
    with open(os.path.join(out_dir, "prices_clean.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        w.writerows(sorted(panel, key=lambda r: (r["date"], r["ticker"])))

    lr = defaultdict(dict)
    for r in panel:
        lr[r["date"]][r["ticker"]] = r["log_ret"]
    with open(os.path.join(out_dir, "log_returns.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["date"] + tickers)
        for d in sorted(common)[1:]:  # first day has no return
            w.writerow([d] + [lr[d][t] for t in tickers])

    print(f"wrote {out_dir}/prices_clean.csv ({len(panel)} rows) and log_returns.csv ({len(common) - 1} days x {len(tickers)} tickers)")


if __name__ == "__main__":
    main()
