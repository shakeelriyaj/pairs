"""Backtest engine for the long-short research plan (plan.md, Phase 2).

The engine takes a signal as a plug-in callable `signal(date) -> {ticker: score}` and never sees how
the scores are made. It implements Section 1 of plan.md:

  1.2 timing   signal at close t -> enter at VWAP(t+1) -> exit at VWAP(t+6)
  1.4 P1/P2/P3 constructions, 5 overlapping tranches
  1.5 costs    trading bps per side, 0.30%/yr short borrow, dividend yields on both legs
  1.6 proxy    EW-17 (equal-weight basket, daily rebalanced). No SPY data.

Accounting (one tranche):
  - At each rebalance the tranche's capital is reset to 1. Target weights w (sum +0.5 long, -0.5
    short) are bought at VWAP(t+1) and held, without rebalancing, to VWAP(t+6).
  - Daily gross return on day d of the hold = sum_i w_i * G_i(d-1) * r_i(d). Here r is the
    VWAP-to-VWAP return and G_i is the growth since entry. The 5 daily returns therefore sum to
    exactly sum_i w_i * (VWAP_i(t+6)/VWAP_i(t+1) - 1), the same realized return used for IC.
  - Trading cost on rebalance day (VWAP t+1) = bps * sum_i |w_new_i - w_old_i * G_old_i(exit)|.
    This covers entries, exits and rebalance deltas. The final exit is charged on the last day.
  - Borrow and dividends accrue daily on the drifted notional at the start of each day.
  - Portfolio daily return = mean of the 5 tranches. A tranche with no position yet contributes 0
    (ramp-up in the first ~5 days and wind-down in the last ~5).

Run `python backtest.py` to execute the Phase 2 engine checks: leakage, random-signal luck band,
and gross exposure. A summary is written to results/engine_checks.md.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))

# ---- Section 1: fixed design -------------------------------------------------------------------
WARMUP = ("2020-01-02", "2021-12-31")
DEV = ("2022-01-03", "2025-10-31")
HOLDOUT = ("2025-11-03", "2026-11-04")

HOLD = 5            # trading days held
N_TRANCHES = 5
VOL_WINDOW = 60     # days of log returns for trailing vol
BORROW_RATE = 0.0030
TRADING_DAYS = 252
NW_LAGS = 5

# Approximate annual dividend yields (%), plan.md Section 1.5. No actual dividend data is available.
DIV_YIELD = {
    "AAPL": 0.5, "AMZN": 0.0, "GOOG": 0.3, "MSFT": 0.8, "NFLX": 0.0, "NVDA": 0.0,
    "COST": 0.6, "TGT": 3.5, "WMT": 1.0, "ABBV": 3.6, "JNJ": 3.0, "LLY": 0.9,
    "CVX": 4.0, "XOM": 3.3, "JPM": 2.3, "MA": 0.5, "KO": 3.0,
}

SECTORS = {
    "Tech/media": ["AAPL", "AMZN", "GOOG", "MSFT", "NFLX", "NVDA"],
    "Retail": ["COST", "TGT", "WMT"],
    "Healthcare": ["ABBV", "JNJ", "LLY"],
    "Energy": ["CVX", "XOM"],
    "Financials": ["JPM", "MA"],
    "Staples": ["KO"],  # excluded from P2 (singleton)
}
P2_EXCLUDE = {"KO"}
P3_N = 4

Signal = Callable[[str], dict]


# ---- Data --------------------------------------------------------------------------------------
@dataclass
class Data:
    dates: list[str]
    tickers: list[str]
    close: pd.DataFrame      # date x ticker, split-adjusted
    vwap: pd.DataFrame
    log_ret: pd.DataFrame    # close-to-close daily log returns
    vol: pd.DataFrame        # std of the last 60 log returns ending day t (NaN before 60 obs)
    vwap_ret: pd.DataFrame   # VWAP(d)/VWAP(d-1) - 1, the return the portfolio actually earns
    fwd_ret: pd.DataFrame    # realized: VWAP(t+6)/VWAP(t+1) - 1, indexed by signal day t

    def idx(self, date: str) -> int:
        return self._pos[date]

    def __post_init__(self):
        self._pos = {d: i for i, d in enumerate(self.dates)}


def load_data(path: str | None = None) -> Data:
    path = path or os.path.join(HERE, "clean", "prices_clean.csv")
    df = pd.read_csv(path, dtype={"date": str})
    wide = lambda col: df.pivot(index="date", columns="ticker", values=col).sort_index()
    close, vwap, log_ret = wide("close"), wide("vwap"), wide("log_ret")
    if close.isna().any().any() or vwap.isna().any().any():
        raise ValueError("missing close/VWAP in clean panel; dates must be identical across names")
    tickers = list(close.columns)
    missing = set(tickers) - set(DIV_YIELD)
    if missing:
        raise ValueError(f"no dividend yield for {missing}")
    vol = log_ret.rolling(VOL_WINDOW, min_periods=VOL_WINDOW).std()
    vwap_ret = vwap / vwap.shift(1) - 1
    fwd_ret = vwap.shift(-(HOLD + 1)) / vwap.shift(-1) - 1
    return Data(list(close.index), tickers, close, vwap, log_ret, vol, vwap_ret, fwd_ret)


# ---- Portfolio construction (Section 1.4) ------------------------------------------------------
def _avg_rank(x: np.ndarray) -> np.ndarray:
    return pd.Series(x).rank(method="average").to_numpy()


def _rank_vol_legs(scores: np.ndarray, vol: np.ndarray) -> np.ndarray:
    """Common steps 1-5 over the given names: rank, demean, divide by vol, legs to +-0.5.
    Returns zeros if all scores are tied (no cross-sectional view)."""
    w = np.zeros(len(scores))
    d = _avg_rank(scores) - (len(scores) + 1) / 2
    if not np.any(d != 0):
        return w
    raw = d / vol
    pos, neg = raw > 0, raw < 0
    w[pos] = 0.5 * raw[pos] / raw[pos].sum()
    w[neg] = -0.5 * raw[neg] / raw[neg].sum()
    return w


def weights(scores: np.ndarray, vol: np.ndarray, tickers: list[str], construction: str) -> np.ndarray:
    """Target weights for one rebalance. Names with a NaN score or NaN/zero vol are excluded."""
    n = len(tickers)
    valid = np.isfinite(scores) & np.isfinite(vol) & (vol > 0)
    w = np.zeros(n)

    if construction == "P1":
        idx = np.flatnonzero(valid)
        if len(idx) >= 2:
            w[idx] = _rank_vol_legs(scores[idx], vol[idx])

    elif construction == "P2":
        # Steps 1-5 within each sector, each sector's legs sized proportional to its name count,
        # then the totals renormalized to +-0.5. Sectors with no spread drop out.
        pos = {t: i for i, t in enumerate(tickers)}
        total = 0
        for names in SECTORS.values():
            idx = np.array([pos[t] for t in names if t in pos and t not in P2_EXCLUDE and valid[pos[t]]], int)
            if len(idx) < 2:
                continue
            ws = _rank_vol_legs(scores[idx], vol[idx])  # legs +-0.5
            if not np.any(ws):
                continue
            w[idx] = ws * len(idx)
            total += len(idx)
        if total:
            w *= 1.0 / total  # each sector leg was 0.5 * n_s; sum of longs = 0.5 * total

    elif construction == "P3":
        idx = np.flatnonzero(valid)
        if len(idx) >= 2 * P3_N and np.ptp(scores[idx]) > 0:
            # stable sort: ties at the boundary are broken by ticker order (alphabetical)
            order = idx[np.argsort(scores[idx], kind="stable")]
            w[order[-P3_N:]] = 0.5 / P3_N
            w[order[:P3_N]] = -0.5 / P3_N
    else:
        raise ValueError(f"unknown construction {construction}")
    return w


# ---- Engine ------------------------------------------------------------------------------------
@dataclass
class Result:
    construction: str
    cost_bps: float
    daily: pd.DataFrame             # blended: gross, trade_cost, borrow, dividend, net, turnover
    tranche_net: pd.DataFrame       # day x tranche
    tranche_gross: pd.DataFrame
    positions: pd.DataFrame         # (signal_date, tranche) x ticker target weights at entry
    ic: pd.Series                   # daily Spearman IC by signal date
    scores: pd.DataFrame
    info: dict = field(default_factory=dict)


def scores_from_signal(signal: Signal, data: Data, dates: list[str]) -> pd.DataFrame:
    rows = []
    for d in dates:
        s = signal(d) or {}
        rows.append([s.get(t, np.nan) for t in data.tickers])
    return pd.DataFrame(rows, index=dates, columns=data.tickers, dtype=float)


def daily_ic(scores: pd.DataFrame, realized: pd.DataFrame) -> pd.Series:
    """Spearman correlation per day across names. Days with no score spread are dropped."""
    out = {}
    for d in scores.index:
        s, r = scores.loc[d].to_numpy(), realized.loc[d].to_numpy()
        m = np.isfinite(s) & np.isfinite(r)
        if m.sum() < 3 or np.ptp(s[m]) == 0:
            continue
        out[d] = np.corrcoef(_avg_rank(s[m]), _avg_rank(r[m]))[0, 1]
    return pd.Series(out, dtype=float, name="ic")


def check_period(start: str, end: str, allow_holdout: bool):
    if end > DEV[1] and not allow_holdout:
        raise PermissionError(f"end {end} reaches into the holdout ({HOLDOUT[0]}+). "
                              "Pass allow_holdout=True only in Phase 7.")


def backtest(signal: Signal | pd.DataFrame, data: Data, construction: str = "P1", cost_bps: float = 10,
             start: str = DEV[0], end: str = DEV[1], allow_holdout: bool = False,
             return_shift: int = 0) -> Result:
    """Run one signal x construction x cost cell.

    Signal days are the trading days t in [start, end] whose exit VWAP(t+6) is also <= end, so no
    price after `end` is used. `signal` is either a callable or a precomputed scores DataFrame
    (date x ticker), which lets a cell be re-run at another cost/construction without recomputing.

    `return_shift` > 0 replaces each day's realized return with the one from `return_shift` days
    earlier. It is used only by the leakage test.
    """
    check_period(start, end, allow_holdout)
    i0, i_end = data.idx(start), data.idx(end)
    sig_days = [data.dates[i] for i in range(i0, i_end - HOLD) if i + HOLD + 1 <= i_end]

    if isinstance(signal, pd.DataFrame):
        scores = signal.reindex(index=sig_days, columns=data.tickers).astype(float)
    else:
        scores = scores_from_signal(signal, data, sig_days)

    tickers, n = data.tickers, len(data.tickers)
    r = data.vwap_ret.to_numpy()
    if return_shift:
        r = np.vstack([np.full((return_shift, n), np.nan), r[:-return_shift]])
    vol = data.vol.to_numpy()
    y = np.array([DIV_YIELD[t] / 100 for t in tickers])
    bps = cost_bps * 1e-4

    first_day, last_day = data.idx(sig_days[0]) + 1, i_end
    span = range(first_day, last_day + 1)
    off = first_day
    T = len(span)
    comp = {k: np.zeros((N_TRANCHES, T)) for k in ("gross", "trade_cost", "borrow", "dividend", "turnover")}
    pos_rows, pos_index = [], []

    for k in range(N_TRANCHES):
        w_prev, g_prev, last_i = np.zeros(n), np.ones(n), None
        for j in range(k, len(sig_days), N_TRANCHES):
            i = data.idx(sig_days[j])
            w = weights(scores.iloc[j].to_numpy(), vol[i], tickers, construction)
            pos_rows.append(w)
            pos_index.append((sig_days[j], k))
            e = i + 1                                       # entry at VWAP(t+1)
            traded = np.abs(w - w_prev * g_prev).sum()
            comp["turnover"][k, e - off] += traded
            comp["trade_cost"][k, e - off] += bps * traded
            g = np.ones(n)
            for dday in range(e + 1, e + HOLD + 1):         # earn VWAP(e)->VWAP(e+5)
                notional = w * g                             # drifted notional at start of day
                rd = np.nan_to_num(r[dday], nan=0.0)
                comp["gross"][k, dday - off] += notional @ rd
                comp["dividend"][k, dday - off] += notional @ y / TRADING_DAYS
                comp["borrow"][k, dday - off] -= BORROW_RATE / TRADING_DAYS * np.abs(notional[notional < 0]).sum()
                g = g * (1 + rd)
            w_prev, g_prev, last_i = w, g, i
        if last_i is not None:                              # final exit at VWAP(t+6) of the last hold
            exit_day = last_i + HOLD + 1
            traded = np.abs(w_prev * g_prev).sum()
            comp["turnover"][k, exit_day - off] += traded
            comp["trade_cost"][k, exit_day - off] += bps * traded

    days = [data.dates[d] for d in span]
    net_t = comp["gross"] - comp["trade_cost"] + comp["borrow"] + comp["dividend"]
    daily = pd.DataFrame({c: comp[c].mean(0) for c in comp}, index=days)
    daily["net"] = net_t.mean(0)
    daily = daily[["gross", "trade_cost", "borrow", "dividend", "net", "turnover"]]

    realized = data.fwd_ret.loc[sig_days]
    if return_shift:
        realized = data.fwd_ret.shift(return_shift).loc[sig_days]
    return Result(
        construction=construction, cost_bps=cost_bps, daily=daily,
        tranche_net=pd.DataFrame(net_t.T, index=days), tranche_gross=pd.DataFrame(comp["gross"].T, index=days),
        positions=pd.DataFrame(pos_rows, index=pd.MultiIndex.from_tuples(pos_index, names=["date", "tranche"]),
                               columns=tickers),
        ic=daily_ic(scores, realized), scores=scores,
        info={"start": start, "end": end, "signal_days": len(sig_days), "return_shift": return_shift},
    )


# ---- Market proxy ------------------------------------------------------------------------------
def ew_proxy(data: Data) -> pd.Series:
    """EW-17: equal-weight basket rebalanced daily, VWAP-to-VWAP (same frame as the strategy)."""
    return data.vwap_ret.mean(axis=1).rename("ew17")


# ---- Statistics (numpy only; no scipy/statsmodels in the venv) ---------------------------------
def nw_mean_t(x: np.ndarray, lags: int = NW_LAGS) -> tuple[float, float]:
    """Mean and Newey-West (Bartlett) t-stat."""
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 2:
        return np.nan, np.nan
    u = x - x.mean()
    var = u @ u / n
    for l in range(1, min(lags, n - 1) + 1):
        var += 2 * (1 - l / (lags + 1)) * (u[l:] @ u[:-l]) / n
    se = np.sqrt(var / n)
    return x.mean(), x.mean() / se if se > 0 else np.nan


def nw_ols(y: np.ndarray, x: np.ndarray, lags: int = NW_LAGS) -> dict:
    """OLS of y on [1, x] with Newey-West standard errors."""
    m = np.isfinite(y) & np.isfinite(x)
    y, x = y[m], x[m]
    n = len(y)
    X = np.column_stack([np.ones(n), x])
    xtx_inv = np.linalg.inv(X.T @ X)
    b = xtx_inv @ X.T @ y
    u = y - X @ b
    Xu = X * u[:, None]
    S = Xu.T @ Xu
    for l in range(1, min(lags, n - 1) + 1):
        G = Xu[l:].T @ Xu[:-l]
        S += (1 - l / (lags + 1)) * (G + G.T)
    se = np.sqrt(np.diag(xtx_inv @ S @ xtx_inv))
    return {"alpha": b[0], "beta": b[1], "alpha_t": b[0] / se[0], "beta_t": b[1] / se[1], "n": n}


def max_drawdown(r: pd.Series) -> float:
    nav = (1 + r).cumprod()
    return float((nav / nav.cummax() - 1).min())


def sharpe(r) -> float:
    r = np.asarray(r, float)
    sd = r.std(ddof=1)
    return float(r.mean() / sd * np.sqrt(TRADING_DAYS)) if sd > 0 else np.nan


def metrics(res: Result, proxy: pd.Series) -> dict:
    d = res.daily
    r = d["net"]
    reg = nw_ols(r.to_numpy(), proxy.reindex(r.index).to_numpy())
    ic_mean, ic_t = nw_mean_t(res.ic.to_numpy())
    tranche_sh = [sharpe(res.tranche_net[k]) for k in res.tranche_net.columns]
    return {
        "construction": res.construction, "cost_bps": res.cost_bps,
        "ann_return": r.mean() * TRADING_DAYS,
        "ann_vol": r.std(ddof=1) * np.sqrt(TRADING_DAYS),
        "sharpe": sharpe(r),
        "sharpe_gross": sharpe(d["gross"]),
        "max_dd": max_drawdown(r),
        "ann_turnover": d["turnover"].mean() * TRADING_DAYS,
        "ann_trade_cost": d["trade_cost"].mean() * TRADING_DAYS,
        "ann_borrow": d["borrow"].mean() * TRADING_DAYS,
        "ann_dividend": d["dividend"].mean() * TRADING_DAYS,
        "alpha_ann": reg["alpha"] * TRADING_DAYS, "alpha_t": reg["alpha_t"], "beta": reg["beta"],
        "ic_mean": ic_mean, "ic_t": ic_t, "ic_hit": float((res.ic > 0).mean()) if len(res.ic) else np.nan,
        "ic_days": len(res.ic),
        "tranche_sharpe_spread": np.nanmax(tranche_sh) - np.nanmin(tranche_sh),
        "days": len(r),
    }


# ---- Phase 2 engine checks ---------------------------------------------------------------------
def momentum_signal(data: Data) -> Signal:
    """B2 (12-1 momentum) as defined in plan.md Phase 3: close(t-21)/close(t-252) - 1.
    Defined here only for the leakage test; signals.py (Phase 3) is the canonical home."""
    c = data.close.to_numpy()

    def sig(date):
        i = data.idx(date)
        if i < 252:
            return {}
        return dict(zip(data.tickers, c[i - 21] / c[i - 252] - 1))
    return sig


def random_scores(data: Data, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    return pd.DataFrame(rng.standard_normal((len(data.dates), len(data.tickers))),
                        index=data.dates, columns=data.tickers)


def oracle_scores(data: Data) -> pd.DataFrame:
    """Perfect foresight: score = realized VWAP(t+6)/VWAP(t+1)-1. Used to prove the engine pays the
    window the IC is measured on (IC must be 1, and the gross return must equal the rank-weighted
    realized spread)."""
    return data.fwd_ret


def check_gross_exposure(res: Result, tol: float = 1e-9) -> tuple[int, int]:
    """Every tranche at every rebalance: long = +0.5, short = -0.5, or flat (no view).
    Weights are target weights at entry. Over the hold they drift with prices (buy-and-hold)."""
    P = res.positions.to_numpy()
    longs, shorts = np.where(P > 0, P, 0).sum(1), np.where(P < 0, P, 0).sum(1)
    flat = (np.abs(P).sum(1) == 0)
    ok = flat | ((np.abs(longs - 0.5) < tol) & (np.abs(shorts + 0.5) < tol))
    if not ok.all():
        bad = res.positions.index[~ok][:5].tolist()
        raise AssertionError(f"{res.construction}: gross exposure violated at {bad}")
    return int(ok.sum()), int(flat.sum())


def run_checks(n_seeds: int = 100) -> str:
    data = load_data()
    proxy = ew_proxy(data)
    lines = ["# Phase 2 engine checks", "",
             f"Development period {DEV[0]} → {DEV[1]}. Market proxy: EW-17 (VWAP-to-VWAP).", ""]

    # 1. Gross exposure: every construction, momentum and random scores
    mom = momentum_signal(data)
    mom_scores = scores_from_signal(mom, data, [d for d in data.dates if DEV[0] <= d <= DEV[1]])
    lines += ["## 1. Gross exposure", "", "| construction | signal | rebalances checked | flat |", "|---|---|---|---|"]
    for c in ("P1", "P2", "P3"):
        for name, s in (("momentum", mom_scores), ("random seed 0", random_scores(data, 0))):
            res = backtest(s, data, c, 10)
            ok, flat = check_gross_exposure(res)
            lines.append(f"| {c} | {name} | {ok} | {flat} |")
    zero = backtest(pd.DataFrame(0.0, index=data.dates, columns=data.tickers), data, "P1", 10)
    ok, flat = check_gross_exposure(zero)
    assert flat == ok and zero.daily["net"].abs().max() == 0, "zero signal must hold no positions and earn 0"
    lines += [f"| P1 | zero (B1) | {ok} | {flat} |", "",
              "PASS: |long| = |short| = 0.5 at every rebalance of every tranche (or flat when there is "
              "no view). The zero signal earns exactly 0.", ""]

    # 2. Oracle: proves the paid window equals the IC window
    orc = backtest(oracle_scores(data), data, "P1", 0)
    m_orc = metrics(orc, proxy)
    assert abs(m_orc["ic_mean"] - 1) < 1e-12, "oracle IC must be exactly 1"
    # a tranche's 5 daily gross returns must sum to sum(w * realized) for that rebalance
    pos = orc.positions.xs(0, level="tranche")
    expected = (pos * data.fwd_ret.loc[pos.index]).sum(axis=1)
    t0 = orc.tranche_gross[0]
    first = data.idx(orc.daily.index[0])
    got = [t0.iloc[data.idx(d) + 2 - first:][:HOLD].sum() for d in pos.index]  # days t+2..t+6
    err = np.max(np.abs(np.array(got) - expected.to_numpy()))
    assert err < 1e-10, f"tranche P&L does not match realized window (max err {err})"
    lines += ["## 2. Oracle (perfect foresight) alignment", "",
              f"Score = realized VWAP(t+6)/VWAP(t+1)−1. IC = {m_orc['ic_mean']:.6f}. "
              f"The sum of tranche 0's 5 daily gross returns matches Σ w·realized for every rebalance "
              f"(max abs error {err:.1e}). Gross Sharpe {m_orc['sharpe_gross']:.1f}. PASS: the engine "
              "pays exactly the window the IC measures.", ""]

    # 3. Leakage: momentum with realized returns shifted one holding period into the past
    lines += ["## 3. Leakage test (momentum, P1, 10 bps)", "",
              "| run | IC mean | IC NW t | gross Sharpe | net Sharpe |", "|---|---|---|---|---|"]
    out = {}
    for label, shift in (("as designed", 0), (f"returns shifted {HOLD} days into the past", HOLD),
                         (f"returns shifted {HOLD + 1} days into the past (fully known at t)", HOLD + 1)):
        res = backtest(mom_scores, data, "P1", 10, return_shift=shift)
        m = metrics(res, proxy)
        out[shift] = m
        lines.append(f"| {label} | {m['ic_mean']:.4f} | {m['ic_t']:.2f} | {m['sharpe_gross']:.2f} | {m['sharpe']:.2f} |")
    lines += ["", "Read: 12-1 momentum barely changes from one week to the next, so shifting the realized "
              "returns by a week leaves its performance almost unchanged. With this signal the test "
              "cannot collapse, whether or not the engine leaks. The engine leaks if the as-designed "
              "run is much stronger than the shifted runs, or if the IC is implausibly large "
              "(|IC| > 0.1, |t| > 4) for 12-1 momentum on 17 names.", ""]

    # 3b. Same shift applied to the oracle: shows that the shift mechanism destroys timing-dependent skill
    lines += ["### 3b. Shift test on the oracle signal (P1, 0 bps)", "",
              "| run | IC mean | gross Sharpe |", "|---|---|---|"]
    for shift in (0, HOLD, HOLD + 1):
        m = metrics(backtest(oracle_scores(data), data, "P1", 0, return_shift=shift), proxy)
        lines.append(f"| shift {shift} | {m['ic_mean']:.4f} | {m['sharpe_gross']:.2f} |")
    lines += ["", "A signal whose skill depends on timing (the oracle) collapses to ≈0 once returns are "
              "shifted one period. The momentum result above is therefore a property of momentum, not "
              "of the engine.", ""]

    # 4. Random-signal luck band
    sh, sh_g, to = [], [], []
    for seed in range(n_seeds):
        res = backtest(random_scores(data, seed), data, "P1", 10)
        m = metrics(res, proxy)
        sh.append(m["sharpe"]); sh_g.append(m["sharpe_gross"]); to.append(m["ann_turnover"])
    sh, sh_g = np.array(sh), np.array(sh_g)
    drag = np.mean(to) * 10e-4  # annual trading-cost drag
    lines += [f"## 4. Random-signal luck band (P1, 10 bps, {n_seeds} seeds)", "",
              f"- Net Sharpe: mean {sh.mean():.2f}, 5th–95th pct [{np.percentile(sh, 5):.2f}, "
              f"{np.percentile(sh, 95):.2f}]",
              f"- Gross Sharpe: mean {sh_g.mean():.2f}, 5th–95th pct [{np.percentile(sh_g, 5):.2f}, "
              f"{np.percentile(sh_g, 95):.2f}]",
              f"- Annual turnover {np.mean(to):.0f}× → trading-cost drag ≈ {drag:.1%}/yr at 10 bps", "",
              "Expected: gross ≈ 0, and net ≈ 0 minus the cost drag. A signal must clear the 95th "
              "percentile of this band to be distinguishable from luck.", ""]
    report = "\n".join(lines)
    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    with open(os.path.join(HERE, "results", "engine_checks.md"), "w") as fh:
        fh.write(report)
    return report


if __name__ == "__main__":
    print(run_checks())
