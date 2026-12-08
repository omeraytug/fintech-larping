# naive-vol60 results (V1, M10)

`naive-vol60` is naive with its Gaussian intervals scaled by the last 60
sessions' volatility instead of all history. Its median is the last close,
like naive's. It is a baseline, added to measure how much of XGBoost's and
TimesFM-3's CRPS edge over naive comes from sizing intervals to recent
volatility alone. It was declared after XGBoost's results were seen and
before any `naive-vol60` forecast existed (spec §3 and changelog).

**How to reproduce:**

```bash
make backtest-naive-vol60   # seconds
make report-v1              # all V1 models against naive
make report-v1-clean        # origins from 2024-07-01
# XGBoost and TimesFM-3 against naive-vol60 instead of naive:
uv run fintech-larper report xgboost timesfm3 --baseline naive-vol60 --input-version V1 [--origins-from 2024-07-01]
```

**Setup:**

| Item | Value |
|---|---|
| Median | `P_t`, so the point forecasts equal naive's: relative MAE is 1.000 at every horizon. |
| Quantile τ at horizon h | `P_t·exp(z_τ·σ_t·√h / 100)`, with `σ_t` the sample std of the last 60 daily log returns ×100: exactly XGBoost's `σ_t`. |
| Difference from naive | Naive's σ is the root mean square of all daily log returns since 2016. |
| Parameters | None estimated or chosen on data. |
| Run | Backtest run 9, code `adfe5e8`, 117,300 forecasts, 0 crossed quantiles, 11.4 s. |

Numbers are read as in `BASELINE_RESULTS.md`: relative = model ÷ baseline,
below 1 is better, brackets are the 95% paired block-bootstrap interval, \*
means the interval lies entirely below 1.

## 1. Against naive

Relative CRPS (geometric mean of the 5 stocks):

| model | h1 | h5 | h20 | h1–20 |
|---|---|---|---|---|
| **origins from 2024-07-01** | | | | |
| naive-vol60 | 1.001 [0.990, 1.013] | 0.996 [0.983, 1.011] | 0.997 [0.975, 1.021] | 0.994 [0.981, 1.010] |
| timesfm3 | 0.983 [0.972, 0.993] \* | 0.998 [0.982, 1.014] | 1.038 [1.004, 1.070] | 1.019 [0.994, 1.043] |
| xgboost | 0.977 [0.968, 0.985] \* | 0.985 [0.973, 1.000] \* | 1.004 [0.973, 1.032] | 0.993 [0.975, 1.010] |
| **all origins** | | | | |
| naive-vol60 | 0.991 [0.982, 0.999] \* | 0.994 [0.984, 1.003] | 0.996 [0.980, 1.011] | 0.993 [0.982, 1.003] |
| timesfm3 | 0.986 [0.978, 0.994] \* | 0.998 [0.983, 1.009] | 1.020 [0.992, 1.045] | 1.010 [0.990, 1.027] |
| xgboost | 0.973 [0.966, 0.979] \* | 0.987 [0.976, 0.995] \* | 1.001 [0.979, 1.020] | 0.992 [0.978, 1.005] |

- **Over all horizons, `naive-vol60` matches XGBoost**: 0.994 against
  0.993 in the clean period, 0.993 against 0.992 over the full period.
  Neither interval excludes 1.
- It beats naive at h1 over the full period (0.991), not in the clean
  period (1.001).
- On average its intervals are about as wide as naive's (80% width 17.5
  against 17.2, clean period). It gains by widening them when volatility
  is high and narrowing them when it is low, not by being wider or narrower
  overall.

## 2. Against naive-vol60: what XGBoost and TimesFM add

The same report with `naive-vol60` as the baseline gives a paired test of
each model against it:

| model | h1 | h5 | h20 | h1–20 |
|---|---|---|---|---|
| **origins from 2024-07-01** | | | | |
| xgboost | 0.976 [0.968, 0.983] \* | 0.990 [0.980, 0.998] \* | 1.007 [0.982, 1.028] | 0.999 [0.982, 1.013] |
| timesfm3 | 0.982 [0.968, 0.994] \* | 1.002 [0.988, 1.016] | 1.042 [0.998, 1.077] | 1.025 [0.997, 1.049] |
| **all origins** | | | | |
| xgboost | 0.982 [0.977, 0.987] \* | 0.992 [0.985, 0.998] \* | 1.005 [0.989, 1.021] | 0.999 [0.988, 1.010] |
| timesfm3 | 0.995 [0.986, 1.004] | 1.003 [0.992, 1.014] | 1.024 [0.999, 1.051] | 1.017 [0.998, 1.034] |

- **XGBoost's edge averaged over horizons is the volatility scaling.**
  Against `naive-vol60` it is 0.999 in both periods. By target year
  (all horizons) it is 1.004, 1.000, 0.996, 1.004 and 0.995 from 2022 to
  2026. Against naive, both have their best year in 2023 (0.952 each), the
  calmest test year (mean annualized volatility 29%, against 39% in 2022),
  when naive's all-history σ, which includes 2020, was too wide.
- **At short horizons XGBoost adds something of its own**: 2.4% at h1 and
  1.0% at h5 in the clean period, significant in both periods. At h20 it
  adds nothing.
- **TimesFM-3's h1 edge is partly its own**: 1.8% better than
  `naive-vol60` at h1 in the clean period (significant), 0.5% over the full
  period (not significant). From h5 on it is no better, and at h20 worse.

## 3. Where XGBoost's short-horizon edge shows

Coverage and width, origins from 2024-07-01, mean of 5 stocks (nominal in
brackets):

| model | horizon | 50% [0.50] | 80% [0.80] | 95% [0.95] | below q0.025 [2.5%] | above q0.975 [2.5%] | 80% width | 95% width |
|---|---|---|---|---|---|---|---|---|
| naive | h1 | 0.588 | 0.848 | 0.944 | 3.3% | 2.3% | 5.57 | 8.53 |
| naive-vol60 | h1 | 0.573 | 0.839 | 0.943 | 3.5% | 2.2% | 5.67 | 8.67 |
| xgboost | h1 | 0.495 | 0.800 | 0.955 | 2.7% | 1.8% | 4.95 | 9.03 |
| naive-vol60 | h1–20 | 0.539 | 0.808 | 0.931 | 4.0% | 2.8% | 17.47 | 26.72 |
| xgboost | h1–20 | 0.479 | 0.777 | 0.951 | 2.7% | 2.2% | 15.98 | 29.95 |

- **Both Gaussians have the wrong shape at h1**: too wide in the centre
  (the 50% interval covers 0.57–0.59 of outcomes) and slightly too narrow in the tails.
  XGBoost's h1 distribution has a narrower centre and wider tails, and its
  coverage is close to nominal at every level.
- This is consistent with XGBoost's short-horizon edge coming from the
  heavy-tailed shape rather than from a better volatility estimate. These
  numbers describe; they do not separate the two. A test would need another
  separately named model, declared before its run.

## 4. What this means

- **Most of what V1 models gained over naive on the distribution comes from
  one line of arithmetic:** scale the random walk's intervals by the last 60
  sessions' volatility. That baseline costs 11 s and has no parameters.
- **XGBoost's own contribution is at short horizons**, worth 0.8–2.4% of
  CRPS at h1 and h5 against `naive-vol60`. Over all horizons it adds nothing beyond the scaling.
- **From now on, interval improvements should be measured against
  `naive-vol60`**, not only against naive, or they will be credited for the
  scaling.
- Its point forecasts are naive's, so it says nothing about the median: no
  V1 model beats naive there.
