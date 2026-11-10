# Timestral API notes (Phase 0)

Sources, read 2026-11-09:
- GitHub README: https://github.com/mistralai/timestral
- HF model card: https://huggingface.co/mistralai/Timestral-28M (and its LICENSE file)

Installed: `timestral` 1.0.0 in `.venv`. Checked against the installed source
(`site-packages/timestral/forecaster.py`) and a smoke test on `clean/log_returns.csv`, 2026-11-09.

## Verified against the package (overrides anything below if they conflict)
- `from_pretrained(path_or_repo_id, device="cpu", max_context=None, per_shot_horizon_patches=32,
  quantile_real_cap_k=1e4, revision=None, cache_dir=None, token=None, local_files_only=False)`
- `forecast(context, prediction_length, observation_mask=None, past_covariates=None,
  known_covariates=None, categorical_past_covariates=None, categorical_known_covariates=None,
  symmetric_averaging=True, clip_nonnegative=True) -> Forecast`
- `Forecast` holds `.quantiles` `(B, V, H, 21)`, `.quantile_levels`, `.median`, and `.quantile(level)`.
  It has **no samples** and **no cumulative/path output**, so the T2 caveat below applies.
- 28M config: quantile levels 0.01, 0.05, 0.10, 0.15, …, 0.95, 0.99; patch 32; context_length
  32,768; block 32; covariates supported.
- **Undocumented defaults that matter:**
  - `symmetric_averaging=True`: averages the forecast of `x` with the negated forecast of `-x`.
    The median becomes an odd function of the input, and compute doubles. Keep the default and use
    it for every signal.
  - `clip_nonnegative=True`: clamps forecasts at 0 when the **whole** context is >= 0. Return
    series (T1/T2) contain negatives, so they are unaffected. Log-price inputs (T3) are all > 0, so
    they would be clamped. That is harmless at these price levels, but pass
    `clip_nonnegative=False` explicitly for T3.
- **MPS does not work:** the scaler casts to float64, and MPS does not support float64
  (`TypeError: Cannot convert a MPS Tensor to float64`). Use CPU.
- **Speed (CPU, M-series):** a batch of 850 series × 512 context × 5 steps takes 2.4 s. The full run
  (~1,720 days × 17 names) is about 1–2 min per input type, so caching is optional but cheap.
- **Smoke test (context ends 2021-12-31):** T1 was **positive for all 17 names** (+0.03% JPM →
  +1.9% NVDA). Per-step q10/q90 averaged −1.6% / +1.9%. This is an early hint of the "same-sign /
  market-direction" issue in the Phase 4 diagnostics: a single day, not a result.

## Install
```
pip install git+https://github.com/mistralai/timestral.git
```
Requires Python >= 3.10 and torch >= 2.4. The venv has Python 3.11.4 and torch 2.15.0, so both are
met. Other dependencies: numpy, safetensors, huggingface_hub.

## Classes / loading
```python
from timestral import TimestralForecaster
forecaster = TimestralForecaster.from_pretrained("mistralai/Timestral-28M")  # device="cuda" for GPU
```
- `from_pretrained` takes a Hub repo id or a local directory with `config.json` and `model.safetensors`.
- Options: `revision`, `cache_dir`, `token`, `local_files_only=True` (or `HF_HUB_OFFLINE=1`).
- Pin `revision` to a specific commit hash for reproducibility.

| Model | Repo | Weights (fp32) |
|---|---|---|
| 5M | mistralai/Timestral-5M | 21 MB |
| 28M | mistralai/Timestral-28M | 111 MB |
| 123M | mistralai/Timestral-123M | 490 MB |
| 209M | mistralai/Timestral-209M | 837 MB |

## Input tensor shape
`forecaster.forecast(context, prediction_length=H)`
- `context`: `(B, V, T)` = (series, variates, time), or `(B, T)`, or `(T,)`. Accepts a numpy array
  or a torch tensor.
- Missing values: NaN, or `observation_mask` with the same shape (False = missing).
- **For this plan (univariate mode):** pass `(17, T=512)` or `(17, 1, 512)`, one row per ticker.
  Batching over dates is possible as `(17 × n_dates, 512)`.

## Quantile output
- `forecast.quantiles`: shape `(B, V, H, 21)`
- `forecast.quantile_levels`: `(0.01, 0.05, 0.1, …, 0.9, 0.95, 0.99)`. There are 21 levels. 0.1, 0.5
  and 0.9 are included, so q10, q50 and q90 come straight from the output with no interpolation.
- `forecast.median`: `(B, V, H)`. `forecast.quantile(0.9)`: `(B, V, H)`.
- **Caveat for T2:** quantiles are **per step** (marginal). Summing the q10s and q90s over 5 steps
  does not give the q10/q90 of the 5-day *cumulative* return. With only marginals, the 5-day band has
  to be approximated. One option is width ≈ sqrt(Σ per-step width²), which assumes independent
  steps. Before implementing T2, check whether the package exposes samples or a cumulative option.
  Record whichever approximation is chosen *before* looking at results. For **T3** this issue does
  not arise: the step-5 forecast of log-price is already a cumulative quantity.

## Context / horizon
- Maximum context is 32,768 steps (1,024 patches of 32). Longer input is truncated to the most
  recent steps.
- Patch size is 32, so the plan's 512-day context is exactly 16 patches.
- A horizon of 5 fits easily in one decode block (up to 1,024 steps).

## Multivariate / covariates
- Joint multivariate forecasting is supported: the V variates within a series are forecast jointly.
- Covariates: past-only (`past_covariates`, `(B, C, T)`), known-future (`known_covariates`,
  `(B, C, T+H)`), and categorical (`categorical_past_covariates` / `categorical_known_covariates`).
- The plan does not use either feature (univariate only; joint mode is a follow-up).

## Hardware
- The docs say CPU or GPU. MPS fails (see above). CPU is fast enough, and no GPU is needed.

## License
- Code: Apache 2.0.
- **Weights: "Modified MIT".** This is MIT, except that rights do **not** apply to a company whose
  global consolidated monthly revenue exceeded $20M in the preceding month. The cap also covers
  derivatives. Mistral offers a commercial license. Attribution and the as-is disclaimer are the same
  as standard MIT. This is not OSI open source. Personal/academic research use here is fine.

## Differences from the snippet in `readme.md`
- The `readme.md` snippet uses the 209M model and `forecast.median`. Both are consistent with the
  real API, but the plan starts at **28M**.
- `readme.md` describes a 5-stock universe (AAPL, AMZN, GOOGL, META, NFLX). The plan uses 17 names
  and no META. Follow `plan.md`.
