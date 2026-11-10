# Phase 2 engine checks

Development period 2022-01-03 → 2025-10-31. Market proxy: EW-17 (VWAP-to-VWAP).

## 1. Gross exposure

| construction | signal | rebalances checked | flat |
|---|---|---|---|
| P1 | momentum | 956 | 0 |
| P1 | random seed 0 | 956 | 0 |
| P2 | momentum | 956 | 0 |
| P2 | random seed 0 | 956 | 0 |
| P3 | momentum | 956 | 0 |
| P3 | random seed 0 | 956 | 0 |
| P1 | zero (B1) | 956 | 956 |

PASS: |long| = |short| = 0.5 at every rebalance of every tranche (or flat when there is no view). The zero signal earns exactly 0.

## 2. Oracle (perfect foresight) alignment

Score = realized VWAP(t+6)/VWAP(t+1)−1. IC = 1.000000. The sum of tranche 0's 5 daily gross returns matches Σ w·realized for every rebalance (max abs error 9.0e-17). Gross Sharpe 19.4. PASS: the engine pays exactly the window the IC measures.

## 3. Leakage test (momentum, P1, 10 bps)

| run | IC mean | IC NW t | gross Sharpe | net Sharpe |
|---|---|---|---|---|
| as designed | 0.0395 | 1.68 | 0.57 | 0.38 |
| returns shifted 5 days into the past | 0.0403 | 1.71 | 0.55 | 0.36 |
| returns shifted 6 days into the past (fully known at t) | 0.0401 | 1.70 | 0.54 | 0.35 |

Read: 12-1 momentum barely changes from one week to the next, so shifting the realized returns by a week leaves its performance almost unchanged. With this signal the test cannot collapse, whether or not the engine leaks. The engine leaks if the as-designed run is much stronger than the shifted runs, or if the IC is implausibly large (|IC| > 0.1, |t| > 4) for 12-1 momentum on 17 names.

### 3b. Shift test on the oracle signal (P1, 0 bps)

| run | IC mean | gross Sharpe |
|---|---|---|
| shift 0 | 1.0000 | 19.38 |
| shift 5 | 0.0031 | 0.20 |
| shift 6 | -0.0173 | -0.41 |

A signal whose skill depends on timing (the oracle) collapses to ≈0 once returns are shifted one period. The momentum result above is therefore a property of momentum, not of the engine.

## 4. Random-signal luck band (P1, 10 bps, 100 seeds)

- Net Sharpe: mean -2.47, 5th–95th pct [-3.47, -1.57]
- Gross Sharpe: mean 0.01, 5th–95th pct [-0.94, 0.82]
- Annual turnover 67× → trading-cost drag ≈ 6.7%/yr at 10 bps

Expected: gross ≈ 0, and net ≈ 0 minus the cost drag. A signal must clear the 95th percentile of this band to be distinguishable from luck.
