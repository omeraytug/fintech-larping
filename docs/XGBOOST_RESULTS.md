# XGBoost results (V1, M10)

XGBoost quantile regression, trained from scratch on the five stocks,
walk-forward. It is scored by the same code against the same naive run as
every other model.

**How to reproduce:**

```bash
make xgboost-validate    # inner validation on data <= 2021-12-31 (~5 min, CPU)
make backtest-xgboost    # 59 refits + the backtest (~4 min, CPU)
make report-v1           # all V1 models; tables to data/reports/V1/
make report-v1-clean     # origins from 2024-07-01, as for the other models
```

**Setup** (fixed before any XGBoost training, V1 spec §3; the selected tree
settings were recorded before any refit was trained):

| Item | Value |
|---|---|
| Library | `xgboost` 3.4.1 (CPU build), objective `reg:quantileerror` with the 9 levels in one booster. |
| Pooling | One model per refit, trained on all five stocks together, at the 59 refit dates (every 20 origins, 2021-12-31 → 2026-08-18). No ticker identifier. |
| Strategy | Direct: one booster per horizon 1 … 20. |
| Target | `100·ln(P_{t+h}/P_t) / (σ_t·√h)`, with `σ_t` the std of the last 60 daily log returns ×100. A quantile `q` maps back to `P_t·exp(q·σ_t·√h/100)`. |
| Features | 19 returns and ratios from the last 61 sessions of OHLC: returns over 1–60 sessions, short and long volatility, daily range, overnight gap, intraday move, close location, z-scores over 20 and 40 sessions, distance to the 60-session high and low. |
| Training rows | Every session with complete features and `t + h ≤` the refit date: 1,450 per stock at the first refit (h = 1), 2,610 at the last. |
| Tree settings | **Depth 2, minimum child weight 100, 100 rounds**, chosen by the inner validation (section 2). Learning rate 0.05, row and column subsample 0.8, seed 0. |
| Run | Backtest run 8, code `4ece363`, 117,300 forecasts, 0 crossed quantiles. |

**How to read the numbers:** as in `BASELINE_RESULTS.md`.
- Errors are `100·ln(forecast/actual)`.
- *Relative* means model ÷ naive; below 1 is better.
- Brackets give the 95% paired block-bootstrap interval.
- \* means the interval lies entirely below 1.

XGBoost has no pretraining, so every period is clean for it. The tables use
origins on or after **2024-07-01** (547 per stock), as for the other V1
models, so all of them are compared on the same origins. Full-period numbers
are given too.

## 1. Headline: the best V1 distribution so far, level with naive on the median

Relative CRPS, origins from 2024-07-01 (geometric mean of the 5 stocks):

| model | h1 | h5 | h20 | h1–20 |
|---|---|---|---|---|
| drift | 1.000 [0.999, 1.001] | 1.002 [0.997, 1.006] | 1.006 [0.985, 1.022] | 1.004 [0.991, 1.013] |
| arima | 1.004 [0.998, 1.010] | 1.004 [0.997, 1.011] | 1.009 [0.988, 1.026] | 1.008 [0.995, 1.017] |
| timesfm3 | 0.983 [0.972, 0.993] \* | 0.998 [0.982, 1.014] | 1.038 [1.004, 1.070] | 1.019 [0.994, 1.043] |
| kronos-base | 1.120 [1.091, 1.147] | 1.280 [1.196, 1.380] | 1.661 [1.494, 1.829] | 1.471 [1.347, 1.600] |
| kronos-base-ft | 1.048 [1.032, 1.062] | 1.029 [1.002, 1.055] | 1.082 [1.039, 1.111] | 1.050 [1.022, 1.075] |
| xgboost | **0.977 [0.968, 0.985] \*** | **0.985 [0.973, 1.000] \*** | **1.004 [0.973, 1.032]** | **0.993 [0.975, 1.010]** |

Relative MAE, same origins:

| model | h1 | h5 | h20 | h1–20 |
|---|---|---|---|---|
| drift | 0.999 [0.998, 1.001] | 1.000 [0.994, 1.007] | 1.005 [0.969, 1.038] | 1.002 [0.981, 1.021] |
| arima | 1.004 [0.999, 1.011] | 1.001 [0.995, 1.008] | 1.007 [0.974, 1.037] | 1.005 [0.985, 1.020] |
| timesfm3 | 1.003 [0.998, 1.010] | 1.011 [0.999, 1.026] | 1.038 [0.993, 1.075] | 1.024 [0.998, 1.046] |
| kronos-base | 1.076 [1.051, 1.104] | 1.087 [1.030, 1.149] | 1.187 [1.079, 1.304] | 1.132 [1.053, 1.209] |
| kronos-base-ft | 1.039 [1.026, 1.053] | 0.999 [0.983, 1.014] | 1.036 [0.991, 1.081] | 1.018 [0.991, 1.041] |
| xgboost | **1.000 [0.997, 1.004]** | **1.003 [0.992, 1.013]** | **1.011 [0.968, 1.047]** | **1.005 [0.981, 1.028]** |

- **It beats naive on the distribution at h1 and h5**, by 2.3% and 1.5%.
  The h5 interval's upper end rounds to 1.000 but lies below it. It is the
  first model to beat naive at h5. Before it, TimesFM's h1 edge was the
  only significant one anywhere.
- **Over all horizons it has the lowest CRPS of any V1 model**, 0.993
  against TimesFM's 1.019, but its interval includes 1. At h20 it is level
  with naive.
- **On the median it is level with naive**, like drift and ARIMA. The
  CRPS edge comes from the shape and width of the distribution
  (section 3), not from the point forecast.
- Its h1 CRPS (0.977) is slightly lower than TimesFM's (0.983). Paired
  against TimesFM (`report --baseline timesfm3`), XGBoost's relative CRPS
  is 0.994 [0.986, 1.002] at h1, 0.987 [0.975, 0.998] \* at h5, 0.967
  [0.940, 0.998] \* at h20 and 0.975 [0.955, 0.993] \* over all horizons:
  level at h1, better from h5 on.
- Over the full period: relative CRPS 0.973 \* / 0.987 \* / 1.001 / 0.992
  and relative MAE 1.001 / 1.001 / 1.002 / 1.002 (h1 / h5 / h20 / h1–20).
  The CRPS edge at h1 and h5 is about the same size over the full period.

Relative MAE per stock, origins from 2024-07-01:

| stock | h1 | h5 | h20 | h1–20 |
|---|---|---|---|---|
| FDS | 1.001 | 1.008 | 1.014 | 1.003 |
| HAE | 1.009 | 1.000 | 1.045 | 1.023 |
| JJSF | 1.002 | 1.020 | 1.070 | 1.044 |
| NVDA | 0.991 | 0.997 | 0.957 | 0.977 |
| XOM | 1.000 | 0.991 | 0.974 | 0.981 |

The stocks differ mostly at h20, where the median's upward drift (section
4) matters most. Over the clean period NVDA and XOM rose most (+63 and +36
log %) and gain; JJSF fell most (−75) and loses most. HAE rose (+24) and
still loses, so the drift is not the whole story. The report gives no
per-stock intervals, so none of these is shown to differ from 1.

## 2. Inner validation (how depth 2, weight 100 and 100 rounds were chosen)

Spec §3 fixed a grid of 40 configurations:
- maximum depth {2, 3, 4, 6} × minimum child weight {10, 100} × rounds
  {50, 100, 200, 400, 800};
- training rows with their target on or before 2020-06-30;
- validation at the origins whose 20 forecast sessions all fall in
  2020-07-01 → 2021-12-31, before the first backtest origin.

The criterion was the CRPS of the scaled target, averaged over the 20
horizons. It was run at commit `2102e66`, with 1,070 (h1) to 1,051 (h20)
training rows and 361 validation origins per stock.

Validation CRPS, minimum child weight 100:

| depth | 50 | 100 | 200 | 400 | 800 |
|---|---|---|---|---|---|
| 2 | 0.4037 | **0.4030** | 0.4034 | 0.4056 | 0.4103 |
| 3 | 0.4039 | 0.4036 | 0.4050 | 0.4091 | 0.4159 |
| 4 | 0.4043 | 0.4045 | 0.4069 | 0.4125 | 0.4214 |
| 6 | 0.4048 | 0.4060 | 0.4100 | 0.4181 | 0.4309 |

- **The reference scores 0.4071.** It is the standard normal distribution of
  the scaled target: a random walk whose daily std is the last 60 sessions'.
  The selection beats it by about 1%, at every one of the 20 horizons.
- **The selection is not a seed effect.** Retrained with seeds 1 and 2, it
  scores within 0.00003, less than the 0.0002 gap to the runner-up (depth 2,
  weight 10, 100 rounds). But the best entries differ by under 0.1%.
- **More capacity overfits.** At every depth the score worsens beyond 100
  rounds, and deeper trees are worse at every round count. The worst entry,
  depth 6 with 800 rounds, scores 0.4466. The selection is the grid's
  simplest corner, and the grid was not extended after seeing this (spec
  changelog).

## 3. Uncertainty: the tails are calibrated

Coverage, mean of 5 stocks, all horizons, origins from 2024-07-01 (nominal
values in brackets):

| model | 50% | 80% | 90% | 95% | below q0.025 [2.5%] | above q0.975 [2.5%] | 80% width | 95% width |
|---|---|---|---|---|---|---|---|---|
| naive | 0.55 | 0.81 | 0.89 | 0.93 | 4.0% | 2.8% | 17.2 | 26.3 |
| timesfm3 | 0.48 | 0.77 | 0.86 | 0.91 | 5.5% | 3.3% | 16.1 | 25.2 |
| kronos-base-ft | 0.42 | 0.70 | 0.80 | 0.87 | 7.2% | 6.4% | 13.8 | 22.4 |
| xgboost | **0.48** | **0.78** | **0.89** | **0.95** | **2.7%** | **2.2%** | 16.0 | 30.0 |

- **It is the only V1 model whose 95% interval covers 95%**, with both tails
  close to 2.5%. Over the full period the 95% coverage is 0.956 at h1, 0.956
  at h5 and 0.959 at h20.
- **It learned heavy tails.** Its 80% interval is narrower than naive's
  (16.0 against 17.2) and its 95% interval wider (30.0 against 26.3). A
  Gaussian, like naive's, cannot do both. These are the heavy tails of EDA
  §4, which every other model under-covers.
- **The lower tail is the longer one.** At h20 the 2.5% quantile lies 24.7
  log % below the median and the 97.5% quantile 19.9 above it: large falls
  are more likely than large rises of the same size.
- **The width follows recent volatility.** The correlation of the 80% width
  with the 20-session volatility at the origin is 0.72 / 0.74 / 0.69 (h1 /
  h5 / h20), against 0.62 / 0.64 / 0.63 for TimesFM and 0.57 / 0.55 / 0.55
  for Kronos fine-tuned.
- **The centre is slightly too narrow:** the 50% and 80% intervals cover
  0.48 and 0.78. The Winkler scores, which charge for both width and
  misses, are still the lowest of all models at 80% (26.3) and 95% (42.4).

## 4. The median: a drift, and no pull toward the mean

**An upward drift.** The median lies above the last close in 99.7% of all
forecasts. At h20 it is +1.74 log % for the typical forecast (1st–99th
percentile: +0.32 to +5.04). It over-forecasts by +1.80 log % on average at
h20, against naive's +0.02, drift's +1.25 and TimesFM's +1.59. The training
rows run from 2016, when these stocks rose on average, and the model learned
that. Apart from the drift, the median barely moves: at h1 it moves 0.13% on
average, against 0.45% for Kronos fine-tuned, so it does not lose accuracy
by moving without information.

**The pull diagnostic** (spec §5.4: the slope of the predicted move on the
40-session z-score, log % per unit of z; ALL = mean of the stocks; origins
from 2024-07-01):

| model | h1 | h5 | h20 | Spearman h1 / h20 |
|---|---|---|---|---|
| realized | −0.05 [−0.13, +0.01] | −0.26 [−0.62, +0.03] | −0.49 [−1.42, +0.41] | −0.03 / −0.08 |
| timesfm3 | −0.02 | −0.11 | −0.35 [−0.44, −0.23] | −0.11 / −0.35 |
| kronos-base-ft | −0.08 | −0.24 | −0.20 [−0.45, +0.06] | −0.16 / −0.16 |
| xgboost | **−0.03 [−0.03, −0.02]** | **−0.01 [−0.03, +0.01]** | **−0.03 [−0.12, +0.04]** | **−0.28 / −0.12** |

- **No pull at h5 and h20.** z is among its features, but the trees found no
  lasting use for it: the slopes are near zero, within the realized slopes'
  wide intervals.
- **A small pull at h1**, −0.03 per unit of z, close to the realized −0.05.
  The h1 median ranks with z (Spearman −0.28) but moves little, so this
  costs nothing measurable: relative MAE at h1 is 1.000.
- Over the full period the slopes are −0.02, +0.01 and +0.02.

## 5. Leakage and sanity review

- **Training never sees data after its refit date.** Training rows need
  their target `t + h` in the history, which the runner cuts at the refit
  date. The rows grow by exactly 20 per stock per refit (h1: 1,450 →
  2,610), the number of origins between refits.
- **Refits reproduce exactly.** Three refits (2021-12-31, 2024-04-24,
  2026-08-18) were retrained from scratch on histories cut by hand. Their
  cache keys and the sha256 of all 20 boosters matched the stored ones.
- **Unit tests** check, through the pooled runner:
  - multiplying every price after a date by random factors changes no
    forecast up to that date, and no training row before it;
  - the features of a forecast, computed from its last 61 sessions, equal
    bit for bit the features training computed from the full history;
  - the features are unchanged when all prices are scaled (spec §7's
    split-adjustment risk).
- **Alignment and output.** Target dates are the next 20 XNYS sessions
  (checked at 300 origins). The stored point is the median. No quantile is
  non-positive. No row has crossed or tied quantiles, although each level
  has its own trees.
- **No memorization question.** XGBoost sees only its own training rows. Its
  relative MAE is 0.997 before 2024-07-01 and 1.005 after, so the clean
  period costs it nothing.

## 6. By period

Full period, by target year (all horizons):

| target year | 2022 | 2023 | 2024 | 2025 | 2026 |
|---|---|---|---|---|---|
| relative MAE | 0.994 | 0.999 | 1.009 | 1.013 | 0.993 |
| relative CRPS | 1.003 | 0.952 | 0.994 | 1.008 | 0.974 |

- **The distribution edge is not constant.** 2023 is its best year
  (0.952), 2025 its worst (1.008). 2026 is a partial year of 189 target
  sessions.
- 2022 is level with naive on CRPS (1.003).
- In the clean report the 2024 column covers only targets in the second
  half of 2024: relative MAE 1.013, CRPS 0.987.

## 7. Cost

On the canonical machine (Pop!_OS 22.04, Intel Core i7-14700KF, 32 GB RAM).
XGBoost runs on the CPU only, with 8 threads. Times are for one complete
backtest of 117,300 forecasts:

| model | fits | wall time | relative to naive |
|---|---|---|---|
| naive | 5 | 12.5 s | 1× |
| arima | 295 | 99.2 s | 8× |
| xgboost | 295 | **250.6 s** | 20× |
| timesfm3 | 5 | 816.6 s | 65× |
| kronos-base-ft | 25 | 15,670 s | ≈ 1,260× |

- **Training is most of the cost**: 194 s for 59 refits of 20 boosters,
  3.6 s at most per refit. Forecasting all five stocks took about 56 s.
- The 295 "fits" are 59 trainings and 236 loads of cached boosters. The
  runner calls the pooled fit once per stock at each refit date, and the
  four later stocks reuse the first stock's boosters.
- The inner validation took a further 260 s.
- The boosters take 908 MB in all, in `data/models/xgboost-v1/`: about
  0.8 MB per booster of 900 small trees, mostly XGBoost's per-tree format.
  They are hashed in each refit's `training.json`.

## 8. What this means for the next models

- **The distribution is where V1 models can win, not the median.** No model
  beats the random walk on point forecasts. XGBoost beats it on CRPS at h1
  and h5 by getting the width and the tails right, at about 1/60 of
  Kronos-ft's cost.
- **The volatility-scaled target does much of the work.** On the inner
  validation the scaled Gaussian reference was only 1% behind the selected
  trees. The `naive-vol60` baseline, declared after these results, measures
  it in the backtest (`NAIVE_VOL60_RESULTS.md`). Over all horizons the
  scaling accounts for all of XGBoost's edge (relative CRPS 0.999 against
  `naive-vol60`). At h1 and h5 XGBoost still beats it, by 2.4% and 1.0% in
  the clean period.
- **The median drifts up.** It costs nothing on average here, but it loses
  on the stock that fell most (JJSF). Drift, TimesFM and Kronos-ft also
  over-forecast at h20.
- **For N-HiTS** (the rest of M10): the same pooled refits (every 240
  origins), the same inner-validation split and the same §5.4 diagnostic
  keep it comparable. Its target treatment will be fixed before training.
