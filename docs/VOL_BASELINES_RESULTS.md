# Volatility baselines results: does an explicit earnings jump help?

Four baselines with no trained trees and the median at the last close, run
next to `naive-vol60` (`VOL_BASELINES_SPEC.md`, committed and merged before
any run). Each estimates normal volatility without earnings sessions and
adds an earnings jump when a release is expected in the forecast window.
The question is whether that beats `naive-vol60`, and which normal-volatility
estimate does best.

**Answer: yes, clearly, and the simplest version is the best.**
`cc60-earn` (naive-vol60's own estimate with earnings sessions removed, plus
the jump) is 2.8% better than `naive-vol60` on CRPS over h1–20, significant
at h1, h5 and h20. It also beats XGBoost V3 by 1.8% over h1–20. Better
volatility estimators add nothing on top of it: Garman-Klass and GJR-GARCH
are level with it, and HAR is slightly worse. The median is naive's by
construction.

**How to reproduce:**

```bash
make vol-baselines-inner-check   # on data up to 2021 only (~40 s)
make backtest-vol-baselines      # the four under V3 (~3 min, CPU)
make report-vol-baselines        # against naive-vol60, naive, cc60-earn, XGBoost V3
```

**Setup:**

| Item | Value |
|---|---|
| Models | `cc60-earn`, `gk60-earn`, `har-earn`, `gjrt-earn` (spec §3). |
| Runs | Backtest runs 16–19, V3 input, 117,300 forecasts each, 0 crossed quantiles. Runs 16–18 recorded commit `b24a51f`; run 19 recorded `f90631f`, because a `git pull` landed between models. The process ran the code it loaded at `b24a51f`, and the volatility code, data code, walk-forward and config are identical in both commits. |
| GARCH refits | 59 per stock, 0 failed to converge (`failed_fits` in MLflow). |
| Baselines | `naive-vol60` (run 14) and XGBoost V3 (run 15), both under V3. |

Numbers are read as in `BASELINE_RESULTS.md`: relative = model ÷ baseline,
below 1 is better, brackets are the 95% paired block-bootstrap interval, \*
means the interval lies entirely below 1. The intervals are per comparison,
not adjusted for the number of models, horizons and splits.

## 1. Inner check (data up to 2021, before the backtest)

Recorded in the spec (§6.1) before the run, and re-run on the merged commit
`b24a51f` with the same result. Against `naive-vol60` over h1–20: HAR
0.964, GJR 0.968, GK 0.974, cc60 0.986. The ranking reversed in the
backtest (§3): the spec's warning that 2020–2021's falling volatility
favours models that revert to the long-run level was borne out.

## 2. Headline: each model against `naive-vol60`

| model | h1 | h5 | h20 | h1–20 |
|---|---|---|---|---|
| **all origins (pre-registered headline)** | | | | |
| cc60-earn | 0.971 [0.963, 0.979] \* | 0.962 [0.953, 0.971] \* | 0.980 [0.967, 0.993] \* | **0.972 [0.962, 0.982] \*** |
| gk60-earn | 0.971 [0.962, 0.979] \* | 0.961 [0.952, 0.970] \* | 0.981 [0.967, 0.995] \* | 0.973 [0.962, 0.983] \* |
| har-earn | 0.976 [0.966, 0.987] \* | 0.969 [0.957, 0.980] \* | 0.990 [0.976, 1.004] | 0.981 [0.970, 0.991] \* |
| gjrt-earn | 0.969 [0.959, 0.980] \* | 0.965 [0.953, 0.977] \* | 0.983 [0.968, 0.998] \* | 0.976 [0.964, 0.988] \* |
| **origins from 2024-07-01** | | | | |
| cc60-earn | 0.967 [0.956, 0.979] \* | 0.958 [0.945, 0.971] \* | 0.988 [0.969, 1.005] | 0.975 [0.961, 0.988] \* |
| gk60-earn | 0.969 [0.956, 0.980] \* | 0.957 [0.944, 0.971] \* | 0.990 [0.970, 1.010] | 0.975 [0.960, 0.991] \* |
| har-earn | 0.966 [0.952, 0.980] \* | 0.961 [0.945, 0.976] \* | 0.990 [0.970, 1.011] | 0.977 [0.962, 0.990] \* |
| gjrt-earn | 0.962 [0.946, 0.977] \* | 0.960 [0.942, 0.976] \* | 0.989 [0.965, 1.012] | 0.976 [0.958, 0.991] \* |

- **All four beat `naive-vol60` over h1–20 in both periods.** The gain is
  largest at h5 (about 4%).
- **At h20 the gain is significant over all origins** for three of the
  four (cc60 0.980). Against naive, `cc60-earn` is 0.976 \* at h20, the
  first significant h20 gain over naive of any model in the project. It
  does not hold in the clean period.
- **By target year** (`cc60-earn`, all horizons): 0.977, 0.994, 0.947,
  0.967 and 0.995 from 2022 to 2026. Better in every year.
- **By stock** (`cc60-earn`, h1–20): JJSF 0.925 \*, HAE 0.957 \*, NVDA
  0.988, FDS 0.992, XOM 1.002. XOM, whose earnings moves are the smallest
  relative to its normal volatility (1.6 times its daily std on 2016–2021,
  spec §3.3), does not change.
- **MAE is exactly 1**, as constructed.

## 3. Where the gain sits: earnings windows

Relative CRPS against `naive-vol60`, split by whether the window
`t+1 … t+h` holds an actual earnings session (all origins):

| model | window | h1 | h5 | h20 | h1–20 |
|---|---|---|---|---|---|
| cc60-earn | with release | **0.811 [0.770, 0.876] \*** | 0.899 [0.876, 0.931] \* | 0.986 [0.967, 1.010] | 0.958 [0.942, 0.983] \* |
| | without release | 0.987 [0.980, 0.994] \* | 0.982 [0.973, 0.990] \* | 0.975 [0.961, 0.987] \* | 0.980 [0.969, 0.990] \* |
| har-earn | without release | 0.994 [0.985, 1.003] | 0.993 [0.982, 1.002] | 0.994 [0.980, 1.009] | 0.993 [0.983, 1.003] |
| gjrt-earn | without release | 0.985 [0.976, 0.994] \* | 0.985 [0.975, 0.995] \* | 0.979 [0.963, 0.994] \* | 0.985 [0.972, 0.996] \* |

`gk60-earn` is within 0.007 of `cc60-earn` in every cell; the four models
are within 0.007 of each other in release windows.

- **In release windows the jump cuts CRPS by 19% at h1 and 10% at h5.**
  This is the spec's main hypothesis, and it holds, except at h20, where a
  release is one session in twenty.
- The spec expected a smaller gain at h1 than at h5, because the release
  date is uncertain one day ahead. **Not supported:** h1 gains most. Timing
  errors were rarer than the mixture allowed for, or cost less.
- **Outside release windows it gains too** (2% over h1–20): for about 60
  sessions after each release, `naive-vol60` keeps that release's move in
  its window and is too wide. Taking earnings sessions out fixes that.
  This was the second hypothesis.
- So the gain has two halves: wider intervals where a release is coming,
  and narrower ones after a release has passed.

## 4. Against XGBoost V3 (descriptive)

| model | h1 | h5 | h20 | h1–20 |
|---|---|---|---|---|
| **all origins** | | | | |
| cc60-earn | 0.992 [0.985, 0.999] \* | 0.984 [0.976, 0.994] \* | 0.979 [0.959, 0.998] \* | **0.982 [0.969, 0.996] \*** |
| gjrt-earn | 0.990 [0.983, 0.998] \* | 0.987 [0.977, 0.997] \* | 0.982 [0.961, 1.003] | 0.986 [0.972, 1.001] |
| **origins from 2024-07-01** | | | | |
| cc60-earn | 0.994 [0.983, 1.005] | 0.981 [0.968, 0.993] \* | 0.977 [0.951, 1.005] | 0.981 [0.962, 1.001] |

- **A model with no trained trees beats XGBoost V3**, at every horizon over
  all origins and at h5 in the clean period. XGBoost V3 learned the
  earnings effect only through two timing features; the baselines model it
  directly, and also remove past releases from the normal volatility.
- Against naive, `cc60-earn` is 0.966 [0.955, 0.974] \* over h1–20, the
  best of any model so far (XGBoost V3 0.983, XGBoost V1 0.992, TimesFM-3
  1.010).

## 5. Better volatility estimators: no gain

Each against `cc60-earn` (same earnings treatment), all origins:

| model | h1 | h5 | h20 | h1–20 |
|---|---|---|---|---|
| gk60-earn | 1.000 [0.997, 1.002] | 0.999 [0.995, 1.002] | 1.001 [0.997, 1.006] | 1.001 [0.998, 1.004] |
| har-earn | 1.006 [0.999, 1.012] | 1.007 [1.000, 1.013] | 1.010 [1.001, 1.020] | 1.008 [1.002, 1.016] |
| gjrt-earn | 0.998 [0.993, 1.003] | 1.003 [0.997, 1.009] | 1.003 [0.996, 1.010] | 1.004 [0.998, 1.009] |

Against the spec's hypotheses (§3.3):
- `gk60-earn` slightly better: **not supported**, level.
- `har-earn` level at h1 and better at h20: **not supported**, slightly
  worse, most at h20 (1.010). Its reversion to the long-run level, which
  helped in 2020–2021, did not help here.
- `gjrt-earn` better at h1: **not supported** (0.998, not significant);
  no better at h20: supported.
- In the clean period all three are level with `cc60-earn`.

The 60-session window, once earnings sessions are out of it, is as good an
estimate as range data, long-memory regressions or GARCH dynamics give
these five stocks. This is a result for these stocks and this period
only.

## 6. Calibration

Coverage over h1–20 (nominal 0.50 / 0.80 / 0.90 / 0.95):

| model | 50% | 80% | 90% | 95% | 95% width | Winkler 95% |
|---|---|---|---|---|---|---|
| naive-vol60 | 0.531 | 0.811 | 0.896 | 0.938 | 25.9 | 37.9 |
| cc60-earn | 0.511 | 0.804 | 0.897 | 0.942 | 25.2 | 34.7 |
| gjrt-earn | 0.473 | 0.774 | 0.884 | 0.941 | 25.5 | 34.7 |
| xgboost V3 | 0.466 | 0.778 | 0.899 | 0.958 | 29.1 | 37.0 |

`cc60-earn` is closer to nominal than `naive-vol60` in the centre, with
narrower 95% intervals and a lower Winkler score. Its tails are still a
little thin (5.8% of outcomes outside the 95% interval).

## 7. Cost

| model | fits | wall time |
|---|---|---|
| cc60-earn | 5 | 21.6 s |
| gk60-earn | 5 | 21.0 s |
| har-earn | 5,865 | 38.5 s |
| gjrt-earn | 295 | 85.8 s |
| xgboost V3 | 295 | 332.9 s |

## 8. What this means

- **The earnings calendar is the largest single source of skill found so
  far**, and it needs no machine learning: a jump of the stock's average
  past earnings move, placed with the estimated release date, plus
  removing past releases from the normal volatility.
- **`cc60-earn` is the new bar.** Any model should now be compared with it,
  not only with `naive-vol60`.
- **XGBoost's natural next step** is to use this: the earnings-cleaned
  volatility as its target scale, or `cc60-earn`'s quantiles as a
  feature or a combination member. Either needs its own spec.
- **The volatility estimator does not matter here;** the earnings
  treatment does. Further work on GARCH or HAR variants is unlikely to pay.
