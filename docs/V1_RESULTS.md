# V1 results: what the historical OHLC series alone can do (M11)

One summary of the V1 phase: seven models and the naive baseline, run on the
same walk-forward, scored by the same code against the same naive run. V1 is
the input version with the stocks' own open, high, low and close history and
nothing else (`V1_EXPERIMENT_SPEC.md` §2). The per-model results are in
`BASELINE_RESULTS.md`, `TIMESFM3_RESULTS.md`, `KRONOS_RESULTS.md`,
`KRONOS_FT_RESULTS.md`, `XGBOOST_RESULTS.md` and `NAIVE_VOL60_RESULTS.md`.
This file reads them together and answers the spec's question. It adds no
new run and no new statistic: every number is copied from
`data/reports/V1/report.txt`, from the clean-period report
`data/reports/V1/origins-from-2024-07-01/report.txt`, or from one of those
docs.

**Answer: on the median, nothing beats the random walk. On the distribution,
two models beat it at short horizons, and most of that is volatility scaling.**
- **No model beats naive on the point forecast** at any horizon, in either
  period. Every model is within 2% of it or worse; Kronos-base zero-shot is
  13% worse over h1–20.
- **Of the candidate models, only XGBoost and TimesFM-3 beat naive on CRPS**,
  and only at short horizons: XGBoost at h1 (0.973) and h5 (0.987), TimesFM-3 at h1 (0.986).
  Over h1–20 no model is significantly below 1; the best is XGBoost at 0.992
  [0.978, 1.005].
- **A baseline with no parameters matches XGBoost over h1–20.**
  `naive-vol60`, naive with intervals sized to the last 60 sessions'
  volatility, scores 0.993. XGBoost adds 1.8% at h1 and 0.8% at h5 on top of
  it (all origins), and nothing at h20.
- **Fine-tuning fixes Kronos's two defects but does not make it competitive**
  (CRPS 1.479 zero-shot, 1.037 fine-tuned, over h1–20).
- **XGBoost is the only model whose 95% tails are not too thin**, at about
  1/60 of Kronos fine-tuned's run time.

**How to reproduce:**

```bash
make report-v1          # all V1 models against naive; tables to data/reports/V1/
make report-v1-clean    # origins from 2024-07-01
```

The backtests are in the per-model docs. Nothing was run for this write-up.

**Setup:**

| Item | Value |
|---|---|
| Stocks | NVDA, FDS, XOM, HAE, JJSF. |
| Input | V1: open, high, low, close up to the origin. No volume, no future covariates. |
| Origins | Every session from 2021-12-31 to 2026-09-03: 1,173 per stock, horizons 1–20, 117,300 forecasts per model, 9 quantiles each. |
| Snapshot | sha256 `80e8a054…01b4e3`. |
| Walk-forward | Expanding history from 2016-01-04. Hyperparameters fixed on data up to 2021-12-31. |
| Machine | The Linux PC (i7-14700KF, RTX 4080 SUPER for the GPU models). |

| Model | What it is | Backtest run |
|---|---|---|
| `naive` | Last close, Gaussian log-normal intervals from all history. The baseline everything is divided by. | 1 |
| `drift` | Naive plus a drift slope taken from the history. | 2 |
| `arima` | AutoARIMA on the log close, refit every 20 origins. | 3 |
| `naive-vol60` | Naive with intervals from the last 60 sessions' volatility. A baseline, declared after XGBoost's results were seen. | 9 |
| `timesfm3` | TimesFM-3 zero-shot, close only, full history, deciles mapped to the 9 levels. | 4 |
| `kronos-base` | Kronos-base zero-shot, OHLC, last 40 sessions, 200 sampled paths. | 6 |
| `kronos-base-ft` | Kronos-base fine-tuned on the five stocks, 5 refits, learning rate 1e-5, 500 steps. | 7 |
| `xgboost` | Pooled quantile regression, one booster per horizon, volatility-scaled target, 19 OHLC features, depth 2, 59 refits. | 8 |

Numbers are read as in `BASELINE_RESULTS.md`: errors are `100·ln(forecast /
actual)`, relative = model ÷ naive, below 1 is better, brackets are the 95%
paired block-bootstrap interval, \* means the interval lies entirely below 1.
An interval entirely above 1 means significantly worse. The intervals are
per comparison, not adjusted for the number of models, horizons and splits.
The geometric mean is over the five stocks.

**Which period.** The headline is all origins. Kronos's pretraining data
covers US stocks to mid-2024 (spec §7), so the **clean period** scores only
origins on or after 2024-07-01 (547 per stock), with every model on the same
origins.

## 1. Headline: every V1 model against naive

**All origins** (`data/reports/V1/report.txt`). Relative CRPS:

| model | h1 | h5 | h20 | h1–20 |
|---|---|---|---|---|
| drift | 1.000 [0.999, 1.001] | 1.001 [0.996, 1.005] | 0.999 [0.985, 1.013] | 1.000 [0.991, 1.009] |
| arima | 1.007 [1.003, 1.011] | 1.002 [0.995, 1.008] | 1.003 [0.986, 1.020] | 1.004 [0.991, 1.014] |
| naive-vol60 | **0.991 [0.982, 0.999] \*** | 0.994 [0.984, 1.003] | 0.996 [0.980, 1.011] | 0.993 [0.982, 1.003] |
| timesfm3 | **0.986 [0.978, 0.994] \*** | 0.998 [0.983, 1.009] | 1.020 [0.992, 1.045] | 1.010 [0.990, 1.027] |
| kronos-base | 1.105 [1.080, 1.125] | 1.291 [1.217, 1.354] | 1.639 [1.507, 1.754] | 1.479 [1.375, 1.563] |
| kronos-base-ft | 1.037 [1.022, 1.050] | 1.023 [0.999, 1.042] | 1.054 [1.019, 1.083] | 1.037 [1.009, 1.060] |
| xgboost | **0.973 [0.966, 0.979] \*** | **0.987 [0.976, 0.995] \*** | 1.001 [0.979, 1.020] | 0.992 [0.978, 1.005] |

Relative MAE:

| model | h1 | h5 | h20 | h1–20 |
|---|---|---|---|---|
| drift | 0.999 [0.998, 1.000] | 0.998 [0.993, 1.003] | 0.998 [0.980, 1.014] | 0.998 [0.987, 1.008] |
| arima | 1.009 [1.004, 1.013] | 1.000 [0.994, 1.004] | 0.999 [0.983, 1.015] | 1.000 [0.989, 1.009] |
| naive-vol60 | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] |
| timesfm3 | 1.005 [1.001, 1.009] | 1.010 [0.999, 1.020] | 1.025 [0.998, 1.051] | 1.016 [1.000, 1.032] |
| kronos-base | 1.059 [1.040, 1.077] | 1.099 [1.054, 1.140] | 1.167 [1.093, 1.237] | 1.131 [1.077, 1.183] |
| kronos-base-ft | 1.027 [1.013, 1.039] | 0.999 [0.983, 1.013] | 1.015 [0.985, 1.045] | 1.007 [0.987, 1.026] |
| xgboost | 1.001 [0.998, 1.004] | 1.001 [0.991, 1.008] | 1.002 [0.975, 1.027] | 1.002 [0.985, 1.016] |

**Clean period, origins from 2024-07-01**
(`data/reports/V1/origins-from-2024-07-01/report.txt`). Relative CRPS:

| model | h1 | h5 | h20 | h1–20 |
|---|---|---|---|---|
| drift | 1.000 [0.999, 1.001] | 1.002 [0.997, 1.006] | 1.006 [0.985, 1.022] | 1.004 [0.991, 1.013] |
| arima | 1.004 [0.998, 1.010] | 1.004 [0.997, 1.011] | 1.009 [0.988, 1.026] | 1.008 [0.995, 1.017] |
| naive-vol60 | 1.001 [0.990, 1.013] | 0.996 [0.983, 1.011] | 0.997 [0.975, 1.021] | 0.994 [0.981, 1.010] |
| timesfm3 | **0.983 [0.972, 0.993] \*** | 0.998 [0.982, 1.014] | 1.038 [1.004, 1.070] | 1.019 [0.994, 1.043] |
| kronos-base | 1.120 [1.091, 1.147] | 1.280 [1.196, 1.380] | 1.661 [1.494, 1.829] | 1.471 [1.347, 1.600] |
| kronos-base-ft | 1.048 [1.032, 1.062] | 1.029 [1.002, 1.055] | 1.082 [1.039, 1.111] | 1.050 [1.022, 1.075] |
| xgboost | **0.977 [0.968, 0.985] \*** | **0.985 [0.973, 1.000] \*** | 1.004 [0.973, 1.032] | 0.993 [0.975, 1.010] |

Relative MAE:

| model | h1 | h5 | h20 | h1–20 |
|---|---|---|---|---|
| drift | 0.999 [0.998, 1.001] | 1.000 [0.994, 1.007] | 1.005 [0.969, 1.038] | 1.002 [0.981, 1.021] |
| arima | 1.004 [0.999, 1.011] | 1.001 [0.995, 1.008] | 1.007 [0.974, 1.037] | 1.005 [0.985, 1.020] |
| naive-vol60 | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] |
| timesfm3 | 1.003 [0.998, 1.010] | 1.011 [0.999, 1.026] | 1.038 [0.993, 1.075] | 1.024 [0.998, 1.046] |
| kronos-base | 1.076 [1.051, 1.104] | 1.087 [1.030, 1.149] | 1.187 [1.079, 1.304] | 1.132 [1.053, 1.209] |
| kronos-base-ft | 1.039 [1.026, 1.053] | 0.999 [0.983, 1.014] | 1.036 [0.991, 1.081] | 1.018 [0.991, 1.041] |
| xgboost | 1.000 [0.997, 1.004] | 1.003 [0.992, 1.013] | 1.011 [0.968, 1.047] | 1.005 [0.981, 1.028] |

- **MAE: no interval lies below 1.** `naive-vol60`'s MAE is exactly 1 by
  construction (its median is naive's).
- **Significantly worse than naive on MAE (all origins):** Kronos-base at
  every horizon, and at h1 ARIMA (1.009), TimesFM-3 (1.005) and Kronos-base-ft
  (1.027).
- **CRPS: three starred cells for models and one for a baseline.** XGBoost
  at h1 and h5, TimesFM-3 at h1, and `naive-vol60` at h1 over all origins.
  The clean period keeps XGBoost's two and TimesFM-3's one; `naive-vol60`
  loses its (1.001).
- **XGBoost's h5 clean-period interval** has an upper end that rounds to
  1.000 but lies below 1 (`XGBOOST_RESULTS.md` §1).
- **Absolute size** (all origins, naive, log %): MAE 1.57 at h1, 3.73 at h5,
  7.45 at h20; CRPS 0.824, 1.908, 3.781 (`report.txt`, point accuracy).

## 2. The questions, one by one

The V1 spec poses one question (§1) and sets the rules for judging it. It
states no numbered hypotheses. The table splits the question into its parts
and adds the expectations that the spec and the model docs wrote down before
a run.

> How well can different modern forecasting approaches predict stock prices
> using historical OHLC information, and how do their accuracy and
> uncertainty change across 1-, 5-, and 20-trading-session horizons?

| # | Question or expectation (source) | Verdict | Result |
|---|---|---|---|
| 1 | **Does any approach beat the random walk on the point forecast?** Relative MAE is the spec's headline (§5.1). `BASELINE_RESULTS.md` §1 called "nothing beats naive" the expected result and the sanity check. | **Not supported** | No MAE interval lies below 1 at any horizon, in either period. Over h1–20 (all origins): drift 0.998, ARIMA 1.000, XGBoost 1.002, Kronos-ft 1.007, TimesFM-3 1.016, Kronos-base 1.131. |
| 2 | **Does any approach beat it on the distribution?** Relative CRPS is the second headline (§5.2). | **Partly** | Only at short horizons. XGBoost 0.973 \* at h1 and 0.987 \* at h5; TimesFM-3 0.986 \* at h1. None is below 1 at h20 or over h1–20 (XGBoost 0.992 [0.978, 1.005]). |
| 3 | **How do accuracy and uncertainty change across h1, h5, h20?** (spec §1) | **Answered** | Errors grow with the horizon for every model (naive MAE 1.57, 3.73, 7.45). The distribution edges are at h1–h5 and gone by h20. Trend-following models lose more at h20: TimesFM-3's MAE is 1.025 there, FDS 1.093 (`TIMESFM3_RESULTS.md` §1). Gaussian interval widths grow like √h; Kronos-base's 80% width grows only 2.5× from h1 to h20, Kronos-ft's 5.5× (`KRONOS_RESULTS.md` §2, `KRONOS_FT_RESULTS.md` §3). |
| 4 | **There is room on uncertainty even with no point skill:** volatility that adapts to recent conditions could improve CRPS while MAE stays near 1 (`BASELINE_RESULTS.md` §5). | **Supported** | At h1 and h5, for XGBoost and TimesFM-3, with relative MAE at h1 of 1.001 (XGBoost) and 1.005 (TimesFM-3). The edge is gone at h20. |
| 5 | **A general-purpose foundation model, zero-shot, handles stock prices** (approach 1, `PROJECT_DESCRIPTION.md`). | **Not supported** (point); **partly** (distribution) | TimesFM-3: no point skill (MAE 1.016), a small real CRPS edge at h1 only. Kronos-base: worst model, CRPS 1.479 over h1–20. |
| 6 | **Kronos, given the full OHLC bars, gets a more direct volatility signal than a close-only model** (`TIMESFM3_RESULTS.md` §7). | **Not supported** | Kronos-base's h1 CRPS is 1.105, against TimesFM-3's 0.986. Its h1 width does follow recent volatility (correlation 0.61, `KRONOS_RESULTS.md` §2), but the intervals are far too narrow and the pull toward the mean dominates the errors (§3.2). |
| 7 | **Financial adaptation improves on zero-shot** (approach 2, `PROJECT_DESCRIPTION.md`). | **Supported** against zero-shot; **not supported** against naive | Kronos-base to Kronos-ft over h1–20: MAE 1.131 to 1.007, CRPS 1.479 to 1.037. Still significantly worse than naive on CRPS over h1–20: 1.037 [1.009, 1.060]. |
| 8 | **A model trained on these stocks beats naive** (approach 3). | **Partly** | XGBoost: CRPS yes at h1 and h5, MAE no. |
| 9 | **How much of a CRPS edge is volatility scaling alone?** `naive-vol60` was added to measure it (spec §3). | **Most of it** | Over h1–20, `naive-vol60` 0.993, XGBoost 0.992 (all origins). XGBoost against `naive-vol60`: 0.999 [0.988, 1.010] over h1–20, 0.982 \* at h1, 0.992 \* at h5. TimesFM-3's h1 edge over it is 0.995 [0.986, 1.004] over all origins and 0.982 \* in the clean period (`NAIVE_VOL60_RESULTS.md` §2). |
| 10 | **Does pretraining overlap flatter a model?** (spec §7) | **Kronos-ft only, possibly** | Table in §3.3. Kronos-ft is better than naive before the cutoff and not after. The other docs find no memorization signal in the other models. |
| 11 | **Pull toward the 40-session mean** (spec §5.4, a diagnostic that ranks nothing). | **Zero-shot Kronos: large. Fixed by fine-tuning.** | Table in §3.2. |
| 12 | **How good is each model's own uncertainty?** (spec §4: native intervals evaluated as-is.) | **Answered** | Only XGBoost's 95% tails are not too thin, 0.019 and 0.023 against 0.025 each; naive's 95% coverage, 0.943, is as close to nominal as XGBoost's 0.957 (table in §3.4). The Gaussian baselines are too wide in the centre, TimesFM-3's tails are too thin, both Kronos models are too narrow. |
| 13 | **Is any edge regime-independent?** (spec §5.3, by period) | **Not supported** | 2023 is the best CRPS year for all seven models (§5). No model beats naive in every year. |
| 14 | **A model that wins big is suspect until leakage is ruled out** (`BASELINE_RESULTS.md` §1). | **No big wins; each result checked** | The lowest CRPS ratio is XGBoost's at h1 (0.973), and no MAE interval is below 1. Leakage checks are in each model's doc (§4). |
| 15 | **Cost is part of the comparison** (spec §6). | **Answered** | §6. XGBoost has the best CRPS at 20× naive's time; Kronos models cost about 1,250× or more. |

## 3. Evidence behind the verdicts

### 3.1 Volatility scaling and the median

- **The median is a random walk for everyone.** The per-model docs find
  the same thing from different sides: drift and ARIMA fit the history and
  gain nothing; TimesFM-3 follows trends; Kronos-base pulls toward a mean;
  XGBoost's median drifts up (+1.80 log % over-forecast at h20 against naive's
  +0.02, `XGBOOST_RESULTS.md` §4). None of it lifts the median past naive.
- **The CRPS edge is the width and shape of the distribution.** XGBoost's
  coverage is near nominal at every level at h1, with a narrower centre and
  wider tails than a Gaussian; it also gains nothing over `naive-vol60` at h20
  (`NAIVE_VOL60_RESULTS.md` §2–3).

### 3.2 Pull toward the 40-session mean (clean period)

Slope of the predicted move on the last close's 40-session z-score, in log %
per unit of z (spec §5.4). ALL is the mean of the stocks. A negative slope is
a pull toward the mean. The realized slope is the benchmark.

| model | h1 | h5 | h20 | Spearman h20 |
|---|---|---|---|---|
| realized | −0.046 [−0.127, +0.013] | −0.259 [−0.624, +0.029] | −0.485 [−1.416, +0.411] | −0.076 |
| timesfm3 | −0.024 [−0.039, −0.008] | −0.114 [−0.154, −0.065] | −0.349 [−0.440, −0.234] | −0.346 |
| kronos-base | −0.408 [−0.464, −0.353] | −1.817 [−1.987, −1.643] | −4.377 [−4.661, −4.031] | −0.957 |
| kronos-base-ft | −0.081 [−0.111, −0.055] | −0.240 [−0.324, −0.168] | −0.195 [−0.447, +0.055] | −0.156 |
| xgboost | −0.026 [−0.033, −0.020] | −0.012 [−0.034, +0.005] | −0.025 [−0.115, +0.042] | −0.116 |

- Kronos-base's pull is about 9 times the realized one at h20
  (`KRONOS_RESULTS.md` §3). It is the main source of its point loss.
- Fine-tuning shrinks the h20 pull about 22-fold and leaves it weaker than the
  realized slope (`KRONOS_FT_RESULTS.md` §4).
- That is consistent with the M8 suspicion that pretraining normalized windows
  with their forecast sessions included (issue #307). It does not isolate it:
  the fine-tune also changed the loss, the data and the window length.
- TimesFM-3 pulls in the same direction at about a twelfth of Kronos's
  strength. XGBoost shows almost none at h5 and h20.

### 3.3 Pretraining overlap

Relative MAE over all horizons, before and after each model's cutoff:

| model | before | after | cutoff | source |
|---|---|---|---|---|
| timesfm3 | 1.001 | 1.024 | Dec 2023 (latest documented) | `TIMESFM3_RESULTS.md` §4 |
| kronos-base | 1.111 | 1.132 | 2024-07-01 | `KRONOS_RESULTS.md` §4 |
| kronos-base-ft | 0.999 | 1.018 | 2024-07-01 | `KRONOS_FT_RESULTS.md` §5 |
| xgboost | 0.997 | 1.005 | 2024-07-01 (no pretraining) | `XGBOOST_RESULTS.md` §5 |

- **TimesFM-3 and Kronos-base:** no memorization signal in the point
  accuracy. Kronos-base shows a small signal in the part of its median that
  the z-score does not explain (+0.15 correlation with the next day's move
  before the cutoff, +0.01 after), which its pull swamps.
- **Kronos-ft is the one to read with care.** Four of five stocks beat naive
  before the cutoff and none after. Fine-tuning cannot add what the weights
  saw, but with the pull removed the pattern shows. Memorized prices would
  leave this pattern; so could a change of market regime. The clean period is
  the headline for this reason.
- **XGBoost** saw only its own training rows, so the clean period costs it
  nothing it could have memorized.

### 3.4 Calibration

Coverage over h1–20, all origins, mean of the five stocks (nominal 0.50 /
0.80 / 0.90 / 0.95, tails 0.025 each):

| model | 50% | 80% | 90% | 95% | below q0.025 | above q0.975 | 95% width |
|---|---|---|---|---|---|---|---|
| naive | 0.561 | 0.830 | 0.907 | 0.943 | 0.030 | 0.027 | 26.467 |
| drift | 0.563 | 0.832 | 0.907 | 0.942 | 0.034 | 0.024 | 26.527 |
| arima | 0.542 | 0.814 | 0.892 | 0.932 | 0.040 | 0.028 | 25.301 |
| naive-vol60 | 0.531 | 0.811 | 0.896 | 0.938 | 0.031 | 0.031 | 25.900 |
| timesfm3 | 0.478 | 0.779 | 0.874 | 0.922 | 0.045 | 0.033 | 24.835 |
| kronos-base | 0.239 | 0.427 | 0.523 | 0.593 | 0.165 | 0.242 | 11.679 |
| kronos-base-ft | 0.415 | 0.702 | 0.812 | 0.874 | 0.055 | 0.071 | 22.134 |
| xgboost | 0.467 | 0.782 | 0.900 | 0.957 | 0.019 | 0.023 | 29.457 |

- **The Gaussian baselines** are too wide in the centre and a little thin in
  the tails: the heavy tails of `EDA_FINDINGS.md` §4.
- **XGBoost learned the heavy tails.** Its 80% interval is narrower than
  naive's and its 95% interval wider (`XGBOOST_RESULTS.md` §3). Its centre is
  a little too narrow (0.467 at 50%). At h1 its coverage is close to nominal
  at every level (`NAIVE_VOL60_RESULTS.md` §3).
- **TimesFM-3's 95% interval and tails are mostly the spec §4 mapping
  rule**, which extends the deciles with Gaussian spacing. Its 80% interval
  is native and covers 0.779.
- **Kronos-base is far too narrow**, and Kronos-ft is better but still thin
  (13.6% of clean-period outcomes fall outside its 95% interval,
  `KRONOS_FT_RESULTS.md` §3).

## 4. What each model did

- **Drift and ARIMA** (`BASELINE_RESULTS.md`). Level with naive. ARIMA is
  significantly worse at h1 (MAE 1.009, CRPS 1.007), from FDS (1.024) and
  JJSF (1.022): AutoARIMA found mean reversion in 2016–2021 that did not
  persist. Drift helps NVDA (0.980 over h1–20) and hurts FDS (1.006).
- **`naive-vol60`** (`NAIVE_VOL60_RESULTS.md`). CRPS 0.991 \* at h1 and 0.993
  over h1–20 (all origins), in 11.4 s with no parameters. It is the
  reference for every interval improvement: most of what V1 models gained over
  naive on the distribution comes from this one line of arithmetic.
- **TimesFM-3** (`TIMESFM3_RESULTS.md`). The first model to beat naive
  anywhere (CRPS at h1). The edge is not from the mapping rule: on the levels
  native to both models the h1 pinball ratio is 0.988. It comes from
  intervals that follow recent volatility. At long horizons it follows
  trends: it helps NVDA and hurts FDS (MAE 1.093 at h20).
- **Kronos-base zero-shot** (`KRONOS_RESULTS.md`). Worst model on every
  metric. A pull toward the 40-session mean about 9 times the realized one,
  and intervals scaled by the context's price range instead of volatility.
  The first configuration (Kronos-small, 512 sessions) failed at run time and
  was amended, before any Kronos-base forecast existed, to the authors' 40-session
  lookback.
- **Kronos-base fine-tuned** (`KRONOS_FT_RESULTS.md`). Fixes the pull and the
  narrow long-horizon intervals. MAE is level with naive except at h1 (1.027),
  CRPS 1.037 over h1–20. The inner validation's choice (1e-5, 500 steps) was
  within seed noise of the runner-up. Flagged for possible memorization
  before the cutoff.
- **XGBoost** (`XGBOOST_RESULTS.md`). Depth 2, 100 rounds: the inner
  validation chose the grid's simplest corner and every extra unit of
  capacity scored worse. Best V1 CRPS, the only 95% tails that are not too
  thin, a median that drifts up and loses on JJSF.

## 5. By period and by stock

Full period, by target year, all horizons (relative to naive):

| | metric | 2022 | 2023 | 2024 | 2025 | 2026 |
|---|---|---|---|---|---|---|
| drift | MAE | 1.008 | 0.986 | 0.991 | 1.002 | 1.006 |
| | CRPS | 1.017 | 0.985 | 0.989 | 1.009 | 0.998 |
| arima | MAE | 1.013 | 0.981 | 0.988 | 1.003 | 1.013 |
| | CRPS | 1.034 | 0.968 | 0.979 | 1.012 | 1.009 |
| naive-vol60 | MAE | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| | CRPS | 0.999 | 0.952 | 0.997 | 1.004 | 0.979 |
| timesfm3 | MAE | 0.999 | 1.005 | 1.015 | 1.051 | 1.010 |
| | CRPS | 1.020 | 0.945 | 0.991 | 1.054 | 1.004 |
| kronos-base | MAE | 1.098 | 1.034 | 1.149 | 1.181 | 1.107 |
| | CRPS | 1.451 | 1.212 | 1.511 | 1.529 | 1.445 |
| kronos-base-ft | MAE | 0.967 | 0.998 | 1.050 | 1.042 | 0.987 |
| | CRPS | 0.998 | 0.957 | 1.084 | 1.074 | 1.022 |
| xgboost | MAE | 0.994 | 0.999 | 1.009 | 1.013 | 0.993 |
| | CRPS | 1.003 | 0.952 | 0.994 | 1.008 | 0.974 |

- **2023 is the best CRPS year for every model.** It was the calmest test
  year; naive's all-history volatility, which includes 2020, was too wide
  (`NAIVE_VOL60_RESULTS.md` §2).
- **2025 is the worst CRPS year for four of the seven models**
  (`naive-vol60`, TimesFM-3, Kronos-base, XGBoost). FDS fell 39% that year
  (`TIMESFM3_RESULTS.md` §5).
- No model is below 1 on CRPS in every year. There is no regime-independent
  edge. 2026 is a partial year of 189 target sessions.

Relative MAE per stock, h1–20, all origins (the report gives no per-stock
intervals, so none of these is shown to differ from 1):

| model | FDS | HAE | JJSF | NVDA | XOM |
|---|---|---|---|---|---|
| drift | 1.006 | 1.002 | 1.004 | 0.980 | 0.998 |
| arima | 1.014 | 1.003 | 1.000 | 0.981 | 1.000 |
| timesfm3 | 1.053 | 0.998 | 1.021 | 0.994 | 1.016 |
| kronos-base | 1.100 | 1.142 | 1.121 | 1.173 | 1.123 |
| kronos-base-ft | 1.003 | 1.010 | 1.056 | 0.981 | 0.984 |
| xgboost | 1.003 | 1.013 | 1.038 | 0.975 | 0.980 |

NVDA is the stock where drift, ARIMA, Kronos-ft and XGBoost all gain
(0.975–0.981). JJSF, the stock that fell most in the clean period
(`XGBOOST_RESULTS.md` §1), is where XGBoost, Kronos-ft and TimesFM-3 lose
(1.038, 1.056, 1.021). The aggregate hides this spread, as
`BASELINE_RESULTS.md` §1 warned.

## 6. Cost

One complete backtest of 117,300 forecasts on the canonical machine:

| model | fits | wall time | relative to naive |
|---|---|---|---|
| naive | 5 | 12.5 s | 1× |
| drift | 5 | 12.4 s | 1× |
| arima | 295 | 99.2 s | 8× |
| naive-vol60 | 5 | 11.4 s | 0.9× |
| xgboost | 295 | 250.6 s | 20× |
| timesfm3 | 5 (weights loaded) | 816.6 s | 65× |
| kronos-base | 5 (weights loaded) | 18,627.2 s recorded; about 15,760 s without a shared-GPU period | ≈ 1,500× recorded, ≈ 1,260× without |
| kronos-base-ft | 25 (5 trainings) | 15,669.9 s | ≈ 1,250× |

Kronos's cost is the sampling: 200 paths, 20 sequential steps and no KV
cache, per origin. Fine-tuning itself took about 55 s per refit
(`KRONOS_FT_RESULTS.md` §7).

## 7. What this means

- **The random walk stands on the median.** Five stocks, daily closes, OHLC
  history: a baseline, a classical model, two foundation models (one
  fine-tuned) and a trained tree model all land within a few percent of it
  or worse.
- **The distribution is where V1 could win, and it did, a little.** The
  short-horizon edges are small (XGBoost 0.973 at h1 and 0.987 at h5,
  TimesFM-3 0.986 at h1). Against `naive-vol60` they are smaller still
  (XGBoost 0.982 and 0.992), so interval improvements should be measured
  against `naive-vol60`, not only against naive.
- **The foundation models did not help on the median.** Zero-shot, TimesFM-3
  is level with naive or slightly worse on MAE and gains only at h1;
  Kronos-base is clearly worse. Fine-tuning repairs Kronos's defects at a
  cost of about 1,250× naive's time.
- **A cheap model has the best CRPS of the V1 models.** XGBoost, at 20×
  naive's time, with a volatility-scaled target and scale-free features,
  scores 0.992 over h1–20, against TimesFM-3's 1.010 and Kronos-ft's 1.037.
  Its interval includes 1.
- **What the V1 models found is volatility that adapts to recent
  conditions.** Volume added nothing to XGBoost; new information had to be
  different, not more of the same (`XGBOOST_V2_RESULTS.md` §6).

**Limits.**
- Five stocks, one period (2022–2026, mostly an up market for this basket).
- The intervals are not adjusted for multiple comparisons.
- `naive-vol60` was declared after XGBoost's results were seen (spec
  changelog), so it is a reference for reading them, not a pre-registered
  competitor.
- The Kronos-base configuration was amended once, before any Kronos-base
  forecast existed; run 5's forecasts are never scored.
- TimesFM-3's 95% interval and tails depend on the mapping rule. A heavier-tailed
  rule is a re-scoring of stored forecasts, not yet done
  (`TIMESFM3_RESULTS.md` §7).
- N-HiTS, in the spec's model list, was deferred and not run
  (`ROADMAP.md`, M10).
- Kronos's Monte-Carlo noise inflates its 9-level CRPS by about 1.2% at 200
  paths (spec §3). That is negligible against its loss.

## 8. What came after

- **V2, volume** (`XGBOOST_V2_RESULTS.md`). Three volume features change
  nothing that matters: CRPS 0.9992 [0.9984, 0.9999] \* against XGBoost V1
  over h1–20, median unchanged.
- **V3, S&P 500, VIX and earnings timing** (`XGBOOST_V3_RESULTS.md`). CRPS
  0.992 [0.986, 0.996] \* against XGBoost V2 over h1–20, almost all of it in
  windows with an earnings release (5–6% at h1 and h5). The first model to
  beat naive on CRPS over h1–20: 0.983 [0.967, 0.996] \* over all origins, not
  significant from 2024-07-01 (0.988 [0.966, 1.010]). Median unchanged.
- **Volatility baselines** (`VOL_BASELINES_RESULTS.md`). `cc60-earn`, a
  60-session volatility with earnings sessions removed plus an explicit
  earnings jump and no trained trees, beats `naive-vol60` by 2.8% CRPS over
  h1–20 (0.972 [0.962, 0.982] \*) and XGBoost V3 by 1.8% (0.982 [0.969,
  0.996] \*). Garman-Klass, HAR and GJR-GARCH add nothing over it.
- **Combination and recalibration** (`COMBINATION_RESULTS.md`). `combo-3`, an
  equal-weight quantile average of XGBoost V3, TimesFM-3 and `cc60-earn`,
  does not beat `cc60-earn` (1.007 [0.997, 1.018] over h1–20): averaging
  dilutes the earnings jump. Online recalibration fixes coverage but changes
  CRPS by at most 0.5%.

**The current best model is `cc60-earn`: 0.966 [0.955, 0.974] \* against
naive on CRPS over h1–20.** Its median is naive's, so on the point forecast
nothing in the project has beaten the random walk.
