# Kronos-base fine-tuned results (V1, M9)

Kronos-base fine-tuned on the five stocks, walk-forward, scored by the same
code against the same naive run as every other model. The zero-shot run it
starts from is in `KRONOS_RESULTS.md`.

**How to reproduce:**

```bash
uv sync --group kronos   # torch + Kronos's dependencies (Linux + NVIDIA GPU)
make kronos-ft-validate  # inner validation on data <= 2021-12-31 (~1 h)
make backtest-kronos-ft  # 5 refits + the backtest (~4.5 h)
make report-v1           # all V1 models; tables to data/reports/V1/
make report-v1-clean     # origins from 2024-07-01: the headline (spec §7)
```

**Setup** (fixed before any fine-tuning, V1 spec §3; the selected learning
rate and steps were recorded before any refit was trained):

| Item | Value |
|---|---|
| Starting point | Kronos-base and its tokenizer, the zero-shot checkpoints (`KRONOS_RESULTS.md`), loaded fresh at every refit. |
| Pooling | One model per refit, trained on all five stocks together. Refits at 2021-12-31, 2022-12-14, 2023-11-29, 2024-11-12 and 2025-10-29. |
| Training data | Every 60-session window (40 context + 20 forecast) whose last session is on or before the refit date: 1,452 windows per stock at the first refit, 2,412 at the last. |
| What is trained | Every predictor weight; the tokenizer is frozen. |
| Normalization | Each window is z-scored with its 40 context sessions only, as at inference. |
| Loss | The authors' token loss at the 20 forecast positions only. |
| Optimizer | The authors' recipe: AdamW, OneCycleLR, gradient clip 3.0, batches of 50, fp32, seed 0. |
| Learning rate, steps | **1e-5, 500 steps**, chosen by the inner validation (section 2). |
| Inference | Identical to zero-shot: 40-session OHLC context, T = 1, no truncation, 200 paths. |
| Run | Backtest run 7, code `4079108`, 117,300 forecasts, 0 crossed quantiles, 0 non-positive samples. |

**How to read the numbers:** as in `BASELINE_RESULTS.md`.
- Errors are `100·ln(forecast/actual)`.
- *Relative* means model ÷ naive; below 1 is better.
- Brackets give the 95% paired block-bootstrap interval.
- \* means the interval lies entirely below 1.

The headline scores only origins on or after **2024-07-01** (547 per stock),
after Kronos's pretraining data (spec §7). Full-period numbers are given too.

## 1. Headline: fine-tuning removes most of the zero-shot loss, but not enough to beat naive

Relative MAE, origins from 2024-07-01 (geometric mean of the 5 stocks):

| model | h1 | h5 | h20 | h1–20 |
|---|---|---|---|---|
| drift | 0.999 [0.998, 1.001] | 1.000 [0.994, 1.007] | 1.005 [0.969, 1.038] | 1.002 [0.981, 1.021] |
| arima | 1.004 [0.999, 1.011] | 1.001 [0.995, 1.008] | 1.007 [0.974, 1.037] | 1.005 [0.985, 1.020] |
| timesfm3 | 1.003 [0.998, 1.010] | 1.011 [0.999, 1.026] | 1.038 [0.993, 1.075] | 1.024 [0.998, 1.046] |
| kronos-base | 1.076 [1.051, 1.104] | 1.087 [1.030, 1.149] | 1.187 [1.079, 1.304] | 1.132 [1.053, 1.209] |
| kronos-base-ft | **1.039 [1.026, 1.053]** | **0.999 [0.983, 1.014]** | **1.036 [0.991, 1.081]** | **1.018 [0.991, 1.041]** |

Relative CRPS, same origins:

| model | h1 | h5 | h20 | h1–20 |
|---|---|---|---|---|
| drift | 1.000 [0.999, 1.001] | 1.002 [0.997, 1.006] | 1.006 [0.985, 1.022] | 1.004 [0.991, 1.013] |
| arima | 1.004 [0.998, 1.010] | 1.004 [0.997, 1.011] | 1.009 [0.988, 1.026] | 1.008 [0.995, 1.017] |
| timesfm3 | 0.983 [0.972, 0.993] \* | 0.998 [0.982, 1.014] | 1.038 [1.004, 1.070] | 1.019 [0.994, 1.043] |
| kronos-base | 1.120 [1.091, 1.147] | 1.280 [1.196, 1.380] | 1.661 [1.494, 1.829] | 1.471 [1.347, 1.600] |
| kronos-base-ft | **1.048 [1.032, 1.062]** | **1.029 [1.002, 1.055]** | **1.082 [1.039, 1.111]** | **1.050 [1.022, 1.075]** |

- **Fine-tuning closes most of the gap to naive.** Over all horizons,
  relative MAE goes from 1.132 to 1.018 and relative CRPS from 1.471 to
  1.050.
- **Point forecasts are now level with naive except at h1.** At h5 and h20
  the interval includes 1. At h1 the median is 3.9% worse (section 4).
- **The distribution is still significantly worse than naive** at every
  horizon, by 3–8%. The intervals are still too narrow, especially in the
  tails (section 3).
- **Against the other models**, its point accuracy is about TimesFM's
  (1.018 against 1.024 over all horizons), and its distribution is worse
  (1.050 against 1.019). Like every other model so far, it does not beat
  the random walk anywhere.
- Over the full period: relative MAE 1.027 / 0.999 / 1.015 / 1.007 and
  relative CRPS 1.037 / 1.023 / 1.054 / 1.037 (h1 / h5 / h20 / h1–20).

Relative MAE per stock, origins from 2024-07-01:

| stock | h1 | h5 | h20 | h1–20 |
|---|---|---|---|---|
| FDS | 1.032 | 0.997 | 1.043 | 1.018 |
| HAE | 1.070 | 1.010 | 1.034 | 1.019 |
| JJSF | 1.026 | 1.004 | 1.032 | 1.017 |
| NVDA | 1.015 | 0.984 | 1.078 | 1.035 |
| XOM | 1.052 | 1.002 | 0.995 | 1.002 |

The loss is now even across stocks (1.002–1.035 over all horizons), where
zero-shot ranged from 1.085 to 1.233.

## 2. Inner validation (how 1e-5 and 500 steps were chosen)

Spec §3 fixed a grid of 12 fine-tunes, from the pretrained weights:
- learning rate {1e-6, 1e-5, 4e-5} × steps {500, 1000, 2000, 4000};
- training windows ending by 2020-06-30;
- validation windows with all 20 forecast sessions in 2020-07-01 →
  2021-12-31, before the first backtest origin.

The criterion was the validation loss. It was run at commit `edf7694`, with
1,072 training and 361 validation windows per stock.

| learning rate | 500 | 1000 | 2000 | 4000 |
|---|---|---|---|---|
| 1e-6 | 2.366 | 2.255 | 2.226 | 2.215 |
| 1e-5 | **2.213** | 2.237 | 2.391 | 2.841 |
| 4e-5 | 2.359 | 2.789 | 3.611 | 4.643 |

- **The pretrained weights score 3.156.** Every fine-tune beats them except
  the two longest at 4e-5.
- **The selection is within noise.** The selected 1e-5 / 500 steps scores
  2.2133, the runner-up 1e-6 / 4,000 steps 2.2145. Retraining the selection
  with seeds 1 and 2 gives 2.2148 and 2.2137: a spread of 0.0015, wider
  than the 0.0011 gap. Both reach the same loss, by a short fast run or a
  long slow one.
- **Longer training overfits.** At 1e-5 the validation loss rises from 1,000
  steps on, and at 4e-5 from the first point, while the training loss keeps
  falling, down to 0.43. The selection sits at the grid's edge, and the grid
  was not extended after seeing this (spec changelog).

## 3. Uncertainty: wide enough at long horizons now, still too thin in the tails

Coverage, mean of 5 stocks, all horizons, origins from 2024-07-01 (nominal
values in brackets):

| model | 50% | 80% | 90% | 95% | below q0.025 [2.5%] | above q0.975 [2.5%] | 80% width | 95% width |
|---|---|---|---|---|---|---|---|---|
| naive | 0.55 | 0.81 | 0.89 | 0.93 | 4.0% | 2.8% | 17.2 | 26.3 |
| timesfm3 | 0.48 | 0.77 | 0.86 | 0.91 | 5.5% | 3.3% | 16.1 | 25.2 |
| kronos-base | 0.24 | 0.43 | 0.53 | 0.59 | 18.8% | 21.9% | 7.6 | 12.0 |
| kronos-base-ft | **0.42** | **0.70** | **0.80** | **0.87** | **7.2%** | **6.4%** | 13.8 | 22.4 |

By horizon (80% interval):

| | h1 | h5 | h20 |
|---|---|---|---|
| kronos-base-ft coverage | 0.67 | 0.68 | 0.74 |
| kronos-base-ft width | 3.9 | 9.3 | 21.6 |
| kronos-base width | 3.6 | 6.9 | 8.9 |
| naive width | 5.6 | 12.5 | 24.9 |

- **The intervals now widen with the horizon.** From h1 to h20 the 80%
  width grows 5.5×, against 2.5× zero-shot and 4.5× for a random walk. At
  h20 the interval is 2.4× as wide as zero-shot's and close to naive's.
- **The width no longer follows the context's price range.** The h20
  width's correlation with the 40-session close standard deviation falls
  from 0.88 to 0.58, while its correlation with recent volatility rises from
  0.44 to 0.55.
- **It is still too narrow, most at short horizons and in the tails.** The
  80% interval covers 0.67 at h1, where its width is 3.9 against naive's
  5.6. Beyond the 95% interval, 13.6% of outcomes fall outside, against 5%
  nominal. These are the heavy tails from EDA §4. A model trained on the
  average token loss has little reason to get the extremes right.
- The location is no longer the problem. Re-centring the intervals on the
  last close leaves the h20 coverage unchanged (0.733 against 0.736).

## 4. The pull toward the 40-session mean is gone

Spec §5.4: the slope of the predicted move on `z_t`, the last close's
z-score within the 40 sessions up to the origin, in log % per unit of z. ALL
is the mean of the five stocks. Origins are from 2024-07-01:

| model | h1 | h5 | h20 | Spearman h20 |
|---|---|---|---|---|
| realized | −0.05 [−0.13, +0.01] | −0.26 [−0.62, +0.03] | −0.49 [−1.42, +0.41] | −0.08 |
| timesfm3 | −0.02 | −0.11 | −0.35 [−0.44, −0.23] | −0.35 |
| kronos-base | −0.41 [−0.46, −0.35] | −1.82 [−1.99, −1.64] | −4.38 [−4.66, −4.03] | −0.96 |
| kronos-base-ft | **−0.08 [−0.11, −0.06]** | **−0.24 [−0.32, −0.17]** | **−0.20 [−0.45, +0.06]** | **−0.16** |

- **The h20 pull shrinks about 22-fold**, from −4.38 to −0.20, and is now
  weaker than the realized −0.49. At h5 it matches the realized slope. At h1
  it is slightly stronger, but the realized interval reaches −0.13.
- z now explains almost none of the forecast: R² of the h20 median on z
  falls from 0.78 to under 0.01.
- Every stock shows the same change. The strongest remaining h20 pull is
  NVDA's, at −0.64, which is close to NVDA's own realized −1.01.

**What remains at h1.** The h1 median moves 0.45% on average, far more than
TimesFM's 0.18%. After the cutoff that move correlates only +0.015 with the
realized move. That is the h1 point loss: movement without information.

**A positive drift at h20.** Over the clean period the h20 median
over-forecasts by +0.99 log % on average, against naive's +0.02. The
training windows (2016 onwards) rose on average, and the model learned that
drift. Drift, which extrapolates the same history explicitly, shows a
similar +1.25.

**The M8 hypothesis.** `KRONOS_RESULTS.md` §3 suggested that pretraining
normalized windows with their forecast sessions included (issue #307), which
would teach a pull toward the window's mean and a small spread. Fine-tuning
with context-only normalization removes both defects, which is consistent
with that hypothesis. It does not isolate it: the fine-tune also changed the
loss, the data and the window length at the same time.

## 5. Leakage and sanity review

- **Training never sees data after its refit date.** Each refit's windows
  end on or before it. The window counts grow by exactly 240 per stock per
  refit (1,452 → 2,412), the number of origins between refits. Unit tests
  check the same through the pooled runner:
  - every stock's history passed to a refit ends at the refit date;
  - tripling every price after a date changes neither the training windows
    nor any earlier forecast.
- **Stored forecasts reproduce exactly.** At four origins, one per refit
  period (NVDA 2022-03-15, XOM 2024-11-12, HAE 2025-06-02, JJSF 2026-02-10),
  the cached weights of the refit in force were reloaded. Their sha256 was
  checked on load. The 200 paths were regenerated from rows up to the origin
  and matched the stored paths bit for bit.
- **Alignment and the sample rule.** Target dates are the next 20 XNYS
  sessions (checked at 300 origins). Stored medians equal the medians of
  the stored paths. 0 non-positive samples. Tied neighbouring quantiles
  occur in 0.6% of rows.
- **Memorization (spec §7).** Relative MAE over all horizons, before and
  after the 2024-07-01 cutoff:

  | | FDS | HAE | JJSF | NVDA | XOM | all |
  |---|---|---|---|---|---|---|
  | before | 0.985 | 0.998 | 1.095 | 0.951 | 0.970 | 0.999 |
  | after | 1.018 | 1.019 | 1.017 | 1.035 | 1.002 | 1.018 |

  - Four of five stocks are better than naive before the cutoff, and none
    after it. The part of the median that z does not explain correlates
    +0.15 with the next day's move before the cutoff and +0.01 after it
    (h5: +0.20, then +0.06).
  - The zero-shot model showed the same residual signal (+0.15 before, +0.01
    after), but its pull dominated its errors. With the pull removed, the
    pattern now shows in the relative MAE itself.
  - The pretrained weights saw these stocks' prices up to mid-2024.
    Fine-tuning cannot add that knowledge, but it can stop hiding it.
    Memorized prices would leave exactly this pattern; a change of market
    regime could too.
  - This is why the headline uses origins after the cutoff. The full-period
    results (relative MAE 1.007) are flattered by it.

## 6. By period

Full period, by target year (all horizons):

| target year | 2022 | 2023 | 2024 | 2025 | 2026 |
|---|---|---|---|---|---|
| relative MAE | 0.967 | 0.998 | 1.050 | 1.042 | 0.987 |
| relative CRPS | 0.998 | 0.957 | 1.084 | 1.074 | 1.022 |

- 2022 and 2023, inside the pretraining period, are its best years (section
  5).
- 2024 and 2025 are its worst. 2026 is level with naive on MAE (0.987), on
  a partial year of 189 target sessions; it is not significant.
- In the clean report the 2024 column covers only targets in the second
  half of 2024: relative MAE 1.018, CRPS 1.003.

## 7. Cost

On the canonical machine (Pop!_OS 22.04, Intel Core i7-14700KF, 32 GB RAM,
RTX 4080 SUPER, CUDA 13.2, torch 2.15.0). Times are for one complete backtest
of 117,300 forecasts:

| model | fits | wall time | relative to naive |
|---|---|---|---|
| naive | 5 | 12.5 s | 1× |
| timesfm3 | 5 | 816.6 s | 65× |
| kronos-base | 5 | ≈ 15,760 s without the shared-GPU period (`KRONOS_RESULTS.md` §6) | ≈ 1,270× |
| kronos-base-ft | 25 | **15,670 s (4 h 21 min)** | ≈ 1,260× |

- **Fine-tuning is almost free next to sampling.** The five refits trained
  for 55 s each, 275 s in total, under 2% of the run. The remaining time is
  the same autoregressive sampling as zero-shot, at a median of 2.62 s per
  origin.
- The 25 "fits" are 5 trainings and 20 loads of cached weights. The runner
  calls the pooled fit once per stock at each refit date, and the four later
  stocks reuse the first stock's weights.
- The inner validation took a further 43 minutes: 14 fine-tunes from 55 to
  440 s each.
- Each refit's weights take 409 MB, 2 GB in all, in
  `data/models/kronos-base-ft-v1/`. They are hashed in their `training.json`.
- The GPU was not shared during this run.

## 8. What this means for the next models

- **Fine-tuning fixes what was broken, not what is hard.** It removes
  zero-shot Kronos's two defects, the pull toward the 40-session mean and
  intervals scaled by the context's price range. What remains is the
  common result: no model beats the random walk on point forecasts.
- **It is not the best V1 distribution forecaster.** TimesFM, zero-shot,
  still has the better CRPS (1.019 against 1.050) and the only significant
  edge anywhere (h1). Kronos-ft's intervals are too narrow at short
  horizons and in the tails.
- **For M10 (XGBoost, N-HiTS, trained from scratch):**
  - The tails are the open problem for every model that learns its
    distribution.
  - So is a short-horizon median that moves without information.
  - The memorization caveat does not apply to them: they see only their own
    training windows.
  - The same refit dates and §5.4 diagnostic keep them comparable.
