# Research Plan: Timestral Forecasts for a Long-Short Equity Strategy

This document is the specification. An agent executing it should follow the phases in order, treat
every parameter in Section 1 as fixed, and stop at the decision gate (Phase 6) before touching the
holdout period. Design rationale is in Appendix A; do not re-open those decisions after seeing results.

## Hypothesis

**H1:** Ranking stocks by Mistral Timestral's zero-shot 5-day return forecasts produces a dollar-neutral
long-short portfolio with a higher net-of-cost risk-adjusted return than simple baseline signals, and
the forecasts carry information about the cross-section of next-week returns that momentum and
short-term reversal do not.

**H0 (assumed until proven otherwise):** Timestral's forecasts have no cross-sectional information
beyond what momentum / reversal already capture.

To reject H0, Timestral must win on **all three**:
1. **Forecast skill:** rank correlation (IC) between forecasts and realized 5-day returns is positive
   and significant.
2. **Incremental skill:** the IC survives after removing the part of the forecast explained by momentum
   and reversal (signal T1-orth below).
3. **Trading value:** net-of-cost alpha versus the equal-weight basket is significant and the net
   Sharpe beats the best baseline.

Accurate forecasts that don't make money after costs do not count. Money made from a market or sector
bet does not count.

---

## Phase 0: Setup

- [x] Clean data: USD primary listing only, duplicates removed, splits adjusted (`clean_data.py`)
- [x] Universe: 17 stocks, 1,720 trading days, 2020-01-02 → 2026-11-04, identical dates across names
- [x] Verify `.venv` works on Apple Silicon: `python -c "import numpy, pandas, torch"`
      (2026-11-09: numpy 2.4.6, pandas 3.1.1, torch 2.15.0, arm64, MPS available)
- [x] Install Timestral: `pip install git+https://github.com/mistralai/timestral.git` (v1.0.0; CPU only, MPS fails on float64)
- [x] Read the **actual** GitHub README and Hugging Face model card. Record in `notes/timestral_api.md`:
      class names, input tensor shape, how quantiles are returned, max context, whether multivariate
      (joint) forecasting is supported, and the weights license. Do not rely on the snippet in `readme.md`.
      (Verified against installed v1.0.0. Note the defaults `symmetric_averaging` / `clip_nonnegative`.)
- [x] Dividend yields: obtain actual ex-dividend dates and amounts if possible. Otherwise use the
      approximate annual yield table in Section 1.5 and state this limitation in the write-up.
      (Decision: no dividend data available. Use the Section 1.5 table and state the limitation.)
- [x] Optional but recommended: add a `spy.csv` (S&P 500 ETF) in the same format so the market proxy
      is a real index rather than the equal-weight basket.
      (Decision: not added; the downloaded file was the wrong security (SSP). Market proxy = EW-17.)

---

## 1. Fixed research design (locked before any results)

### 1.1 Time split

| Period | Dates | Purpose |
|---|---|---|
| Warm-up | 2020-01-02 → 2021-12-31 | History/context only, no trading |
| Development | 2022-01-03 → 2025-10-31 | Build, debug, compare signals (~965 trading days) |
| **Holdout** | 2025-11-03 → 2026-11-04 | **Run once**, at the very end (~250 trading days) |

### 1.2 Signal timing (prevents look-ahead)

- The signal on day *t* uses data up to and including the **close of day *t*** only.
- Positions are entered at the **VWAP of day *t+1*** and exited at the **VWAP of day *t+6***
  (5 trading days held).
- Realized return used everywhere (IC and P&L): `VWAP(t+6) / VWAP(t+1) − 1`.
- Note: a 5-day Timestral forecast covers closes *t+1…t+5*, half a day earlier than the holding window.
  This misalignment is conservative and is accepted; do not shift returns to match the forecast.

### 1.3 Signals are generated every trading day

Every signal (baselines and Timestral) produces a score for each of the 17 names on **every** trading
day in the development period. This is required for the overlapping-tranche construction below.

### 1.4 Portfolio construction

Three constructions. **P1 is the primary**; P2 and P3 are robustness checks. All three use the same
signal scores and the same cost model.

**Common steps**
1. Convert raw scores to cross-sectional ranks `r_i ∈ {1..N}` (average ranks for ties).
2. Demeaned rank `d_i = r_i − (N+1)/2` (sums to zero).
3. Trailing volatility `σ_i` = standard deviation of the last **60** daily log returns ending day *t*.
4. Raw weight `w_i = d_i / σ_i`.
5. Normalize the long leg (w_i > 0) to sum to **+0.5** and the short leg (w_i < 0) to sum to **−0.5**.
   Gross exposure is always 1.0, net is 0.0.

**P1 — Primary: rank-weighted, vol-scaled, dollar-neutral, all 17 names**
Common steps 1–5 over the full universe.

**P2 — Sector-neutral variant**
Common steps 1–5 **within each sector**, then each sector's long and short legs are scaled so that
every sector contributes risk-weight proportional to its name count; finally renormalize to ±0.5.
KO (sole staples name) is **excluded** from P2. Expect P2 to be noisier than P1: the Energy and
Financials sectors each have only 2 names, so they reduce to pair trades.

| Sector | Tickers |
|---|---|
| Tech/media | AAPL, AMZN, GOOG, MSFT, NFLX, NVDA |
| Retail | COST, TGT, WMT |
| Healthcare | ABBV, JNJ, LLY |
| Energy | CVX, XOM |
| Financials | JPM, MA |
| Staples | KO (P1 only) |

**P3 — Concentrated robustness check**
Long the top **4**, short the bottom **4** by raw score, equal-weighted (12.5% each), ±0.5 per leg.
No vol scaling. Shows whether the signal's value lives in the extremes.

**Overlapping tranches (applies to P1, P2, P3)**
Capital is split into **5 equal tranches**. Tranche *k* (k = 0..4) rebalances on every trading day
whose index ≡ k (mod 5), holds 5 days, and then rebalances again. The portfolio's daily return is the
average of the 5 tranches' daily returns. This yields a daily return series without dependence on the
start weekday. Also record each tranche's standalone result so the spread across offsets can be reported.

### 1.5 Costs (applied identically to every signal)

| Item | Base case | Stress cases |
|---|---|---|
| Trading cost | **5 bps** per side on traded notional (entries, exits, and rebalance deltas) | 10 bps, 20 bps |
| Short borrow | **0.30% / yr** on short notional, accrued daily | — |
| Dividends | Long leg **receives**, short leg **pays** `yield/252 × notional` daily | — |

Approximate annual dividend yields to use if actual dividend data is unavailable (2020–2026 averages, %):

| AAPL | AMZN | GOOG | MSFT | NFLX | NVDA | COST | TGT | WMT | ABBV | JNJ | LLY | CVX | XOM | JPM | MA | KO |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0.5 | 0.0 | 0.3 | 0.8 | 0.0 | 0.0 | 0.6 | 3.5 | 1.0 | 3.6 | 3.0 | 0.9 | 4.0 | 3.3 | 2.3 | 0.5 | 3.0 |

Trading cost per side is the dominant term; borrow and dividends are second-order but both bias
against a long-growth / short-value tilt, which is exactly the tilt that should not get a free pass.

### 1.6 Market proxy

Equal-weight basket of the 17 names, rebalanced daily (**EW-17**). If `spy.csv` is provided, use SPY
as the primary proxy and report EW-17 as a secondary. All alphas and betas are measured against the proxy.

### 1.7 Count of tests

Pre-registered: **9 signals × 3 constructions × 3 cost levels**. Only the P1 / 10 bps cell feeds the
decision gate. Everything else is reported, not optimised over.

---

## Phase 2: Backtest engine (`backtest.py`)

- [x] Load `clean/prices_clean.csv`. Build aligned daily matrices of close, VWAP, and log returns.
- [x] Plug-in interface: `signal(date) -> {ticker: score}`; the engine never sees how scores are made.
- [x] Implement 1.4 (P1/P2/P3 + tranches) and 1.5 (costs). Record per-tranche and blended daily
      returns, gross and net; positions; daily turnover (sum of |Δweight|); cumulative costs by type.
- [x] Metrics module: annualized return/vol/Sharpe from daily net returns; max drawdown; annualized
      turnover; alpha and beta vs market proxy (OLS of daily net return on proxy daily return) with
      **Newey-West (lag 5)** standard errors; daily IC series and its mean / NW t-stat / hit rate.
- [~] **Leakage test:** shift realized returns one period into the past and rerun with the momentum
      signal. Performance must collapse toward zero. If it does not, stop and fix the engine.
      (2026-11-09: momentum does NOT collapse (IC 0.040 → 0.040) because 12-1 momentum barely moves
      week to week, so this test cannot detect leakage with that signal. Engine alignment was verified
      with an oracle instead: IC = 1 as designed and ≈0 when shifted; per-rebalance P&L matches
      Σ w·realized to 1e-16. See results/engine_checks.md. Open: replace momentum with B3
      (reversal) for this test? Needs a decision.)
- [x] **Random-signal test:** 100 seeds of iid noise scores through P1 at 10 bps. Mean net Sharpe must
      be ≈ 0 minus the cost drag; report the 5th–95th percentile of Sharpe. This is the "luck band".
- [x] **Gross-exposure test:** assert |long| = |short| = 0.5 for every tranche on every day.

---

## Phase 3: Baselines (run and record before any Timestral work)

| # | Signal | Score on day *t* | Why |
|---|---|---|---|
| B0 | Random | iid noise, 100 seeds | Luck band |
| B1 | Zero | All equal → no positions | Floor |
| B2 | Momentum | Return over days *t−252…t−21* (12-1 month) | Classic medium-term effect |
| B3 | Short-term reversal | −(return over days *t−5…t*) | Known effect at 1-week horizon |
| B4 | Ridge regression | Features: 5/20/60-day past returns, 20-day vol. Target: next 5-day return. Refit each day on a rolling 504-day window, pooled across names. | Cheap learned model |

- [ ] Run B0–B4 × P1/P2/P3 × 5/10/20 bps on the development period.
- [ ] Write `results/baselines.csv`. Identify the **best baseline** by P1 net Sharpe at 10 bps.
      Timestral must beat that one.

---

## Phase 4: Timestral forecasts

### Fixed settings
- **Model:** Timestral-28M first. Escalate to 209M **only** if 28M shows IC t-stat > 1 on P1.
- **Context:** the previous **512** trading days ending at close *t*.
- **Horizon:** 5 steps.
- **Output used:** median and the 10th / 90th percentiles of the 5-step cumulative forecast.
- **Mode:** univariate (each name forecast independently). Multivariate/joint mode is a follow-up,
  not part of this plan.

### Pre-registered Timestral signals
| # | Signal | Definition |
|---|---|---|
| T1 | Median return forecast | Sum of the 5 median daily log-return forecasts (input: daily log returns) |
| T2 | Uncertainty-adjusted | T1 ÷ (q90 − q10) of the 5-day cumulative forecast |
| T3 | Price-level forecast | Input is the log-**price** series; signal = forecast log-price at step 5 − last log-price. Included because foundation models see return series as near-white noise and may forecast ≈ 0 for all names. |

### Evaluation-only derived signals (not traded as standalone strategies)
| # | Signal | Definition | Purpose |
|---|---|---|---|
| T1-orth | Orthogonalized Timestral | Each day, cross-sectional OLS of T1 on B2 and B3; take the residual | Tests **incremental** information (criterion 2 of H1) |
| C1 | Blend | Equal-weight sum of cross-sectional z-scores of T1 and the best baseline | Does adding Timestral help an existing signal? |

### Steps
- [ ] `forecast_timestral.py`: for every trading day in warm-up tail + development, produce forecasts
      for all 17 names. **Cache to disk** (`forecasts/timestral_28m_{returns,prices}.parquet`) with
      columns: date, ticker, q10, q50, q90 per step. Forecasting is the slow part; cache once, backtest
      many times. Resume from cache if interrupted.
- [ ] Sanity checks before any backtest (write to `results/timestral_diagnostics.md`):
  - [ ] Cross-sectional dispersion of T1 per day. If the median absolute T1 is < 0.1% while realized
        weekly dispersion is ~3%, note that the ranking is driven by tiny differences.
  - [ ] Daily cross-sectional correlation of T1 with B2 and B3. If consistently > 0.8, Timestral is
        mostly reproducing a known effect.
  - [ ] Calibration: fraction of realized 5-day returns inside the [q10, q90] band. Should be ≈ 0.80.
  - [ ] Fraction of days where all 17 medians have the same sign (a market-direction call rather than
        a cross-sectional one).

---

## Phase 5: Evaluation (development period only)

For every signal (B0–B4, T1–T3, T1-orth, C1) × construction (P1–P3) × cost (5/10/20 bps):

### Forecast skill
- [ ] Daily IC = Spearman correlation between the day's scores and realized `VWAP(t+6)/VWAP(t+1) − 1`.
- [ ] Mean IC, Newey-West (lag 5) t-stat, fraction of days IC > 0, IC by year.
- [ ] Rule of thumb: mean IC > 0.03 with NW t > 2 is worth taking seriously.

### Trading performance (from blended daily net returns)
- [ ] Annualized return, volatility, **Sharpe**; max drawdown; annualized turnover; costs by type.
- [ ] **Alpha and beta vs market proxy**, NW t-stat on alpha. Alpha is a headline number: a positive
      return with beta ≈ 0.5 is a market bet, not skill.
- [ ] Results by calendar year (2022, 2023, 2024, 2025 to Oct). Is the edge consistent or did one
      year carry it?
- [ ] Spread of Sharpe across the 5 tranche offsets (max − min). Large spread = fragile.
- [ ] Equity curves, all signals on one chart, P1 at 10 bps (`results/equity_curves.png`).

### Timestral vs best baseline
- [ ] Paired comparison on daily net returns: (Timestral − best baseline). NW t-stat and a
      stationary-block-bootstrap 90% CI (block length 10, 2,000 resamples) on the Sharpe difference.
- [ ] T1-orth IC and its t-stat: this is the direct test of "information beyond momentum/reversal".
- [ ] C1 vs best baseline alone: does the blend improve Sharpe?
- [ ] Report the total number of configurations examined (Section 1.7). With this many, one will look
      good by chance; Harvey–Liu–Zhu (2016) argue t > 3 for newly proposed predictors.

---

## Phase 6: Decision gate (before touching the holdout)

Proceed to holdout **only if all hold** on the development period, P1, 10 bps, using the single best
pre-registered Timestral signal (T1, T2, or T3 — chosen by P1 net Sharpe):

1. Mean IC > 0 with NW t-stat > 2
2. **T1-orth** mean IC > 0 with NW t-stat > 2 (incremental information)
3. Alpha vs market proxy > 0 with NW t-stat > 2
4. Net Sharpe > best baseline's net Sharpe, and the bootstrap 90% CI on the difference excludes 0
5. Net return > 0 in at least 3 of the 4 development years
6. P2 (sector-neutral) net Sharpe > 0

If any criterion fails: **stop, do not run the holdout, and write up a negative result.**
"A pretrained time-series foundation model does not beat short-term reversal on 17 large-cap US stocks
after costs" is a legitimate, useful finding. Do not add signal variants or tune parameters to pass.

---

## Phase 7: Holdout (run exactly once)

- [ ] Freeze code, model size, signal, construction, costs. `git tag holdout-frozen`.
- [ ] Run the chosen Timestral signal **and** the best baseline on 2025-11-03 → 2026-11-04, P1 and P2,
      10 bps.
- [ ] Report whatever comes out. With ~250 daily observations the standard error on Sharpe is ≈ 1.0,
      so the holdout is a consistency check, not proof.

---

## Phase 8: Write-up (`results/report.md`)

- [ ] Hypothesis, data, and the limitations:
  - 17 large-cap survivors (survivorship bias: these are stocks already known to have done well)
  - Price returns with approximate dividend yields (unless actual dividends were obtained)
  - ~4 years of development data; Sharpe standard error ≈ ±0.5
  - Market proxy is EW-17 unless SPY was added
  - Cost assumptions and sensitivity
- [ ] Tables: IC, Sharpe, alpha, beta, turnover for **every** configuration in Section 1.7, including
      the failures.
- [ ] Timestral diagnostics (dispersion, correlation with baselines, calibration).
- [ ] Holdout beside development, if the gate passed.
- [ ] Conclusion: H0 rejected or not, and which criterion failed if not.

---

## File layout

```
stock/
├── *.csv                  raw data (one file per ticker)
├── clean_data.py          → clean/prices_clean.csv, clean/log_returns.csv
├── backtest.py            engine: constructions P1–P3, tranches, costs, metrics  (Phase 2)
├── signals.py             B0–B4, T1–T3, T1-orth, C1                             (Phases 3–4)
├── forecast_timestral.py  generates and caches Timestral forecasts               (Phase 4)
├── forecasts/             cached forecasts (parquet)
├── evaluate.py            IC, Sharpe, alpha, bootstrap, charts                  (Phase 5)
├── notes/                 timestral_api.md
└── results/               baselines.csv, timestral_diagnostics.md, *.png, report.md
```

---

## Appendix A: Design rationale (why these choices, with tradeoffs)

Measured on this universe, 2020–2026: annualized vol ranges 20% (KO, JNJ) → 51% (NVDA); beta to
EW-17 ranges 0.51 (JNJ) → 1.79 (NVDA); average pairwise correlation 0.32; median weekly cross-sectional
std of returns 3.1%.

### Rank-weighted across all names instead of top-3 / bottom-3
- **Pro:** uses 17 bets per period instead of 6. Grinold's fundamental law (IR ≈ IC × √breadth)
  implies ~40% more achievable information ratio; with Sharpe standard errors of ±0.5 over the
  development period, this is the difference between a detectable and an undetectable edge. Portfolio
  return becomes nearly a linear function of IC, so forecast-skill and trading results agree.
  Largest single position falls from 16.7% to ~10%, so one earnings day (NFLX −35%, TGT −25%) no
  longer dominates a month. Standard construction in the literature (Asness, Moskowitz & Pedersen 2013).
- **Con:** higher turnover (every rank change trades), hence more cost sensitivity. Mitigated by
  reporting 10/20 bps and by keeping the concentrated P3 as a check.

### Inverse-volatility scaling
- **Pro:** equal dollar weights give NVDA 2.5× the risk of KO in the same slot; realized P&L would be
  decided by whichever high-vol names sit at the extremes rather than by the ranking across all 17.
  Vol scaling equalizes risk contributions (Moskowitz, Ooi & Pedersen 2012).
- **Con:** 60-day vol lags regime changes; adds some turnover. Both small relative to the benefit.
  Legs are renormalized to ±0.5 so gross exposure is constant and Sharpe ratios are comparable.

### Dollar-neutral with alpha reporting, rather than ex-ante beta hedging
- Dollar-neutral ≠ market-neutral: a long-tech / short-staples tilt carries net beta ≈ +0.5 here.
- **Ex-ante beta hedge:** cleaner in theory, but 252-day betas are noisy, the legs become unequal, and
  estimation error enters the trades.
- **Chosen — report alpha vs proxy:** no extra estimation noise in trading; a market bet still cannot
  pass the gate because criterion 3 demands significant alpha, not raw return.

### Sector-neutral variant kept, KO excluded
- Answers "is this more than a sector bet?", which matters because 6 of 17 names are tech.
- Singleton KO has nothing to rank against; 2-name sectors reduce to pair trades. The variant is
  informative but noisy, which is why it is a robustness check (criterion 6: Sharpe > 0) and not the
  primary.

### Five overlapping tranches instead of one weekly rebalance
- **Pro:** removes dependence on the start weekday; produces a daily return series with ~965 rather
  than ~195 observations (correlated, hence Newey-West); standard since Jegadeesh & Titman (1993).
- **Con:** signals and Timestral forecasts must be generated every trading day (~5× compute). For a
  28M model on CPU over ~1,000 days × 17 names this is minutes to hours, not days.

### Costs
- 5 bps per side is realistic for these mega-caps at modest size; 10 and 20 bps are required stress
  cases because rank weighting raises turnover and reversal-type signals are turnover-heavy
  (Novy-Marx & Velikov 2016).
- Dividends applied to both legs: the earlier draft charged the short leg only. Long/short yield gap
  on this universe can reach 3–4%/yr (CVX 4.0%, TGT 3.5% vs AMZN/NFLX/NVDA ≈ 0).

### Execution at t+1 VWAP
- Avoids the look-ahead of trading at the same close the signal is computed from. The half-day
  misalignment with the forecast window is accepted because it can only hurt the strategy.

### Signal additions
- **T1-orth** is the actual test of H0 as stated: Sharpe comparisons cannot show whether Timestral
  adds information beyond known effects; a residual IC can.
- **T3 (price-level input)** is pre-registered because return series look like white noise to a
  general-purpose forecaster; leaving this to be "tried later" would be a post-hoc test.
- **C1 (blend)** answers the practical question of additive value, separately from "does it win alone".

### Multiple testing
- 9 × 3 × 3 = 81 reported cells, one gate cell. Harvey, Liu & Zhu (2016) suggest t > 3 for new
  predictors; the gate uses t > 2 to proceed to holdout but the write-up must state the number of tests
  and the holdout serves as the out-of-sample check.
