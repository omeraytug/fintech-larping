# xgboost-earn with the early training rows: results

One model, `xgboost-earn-early` (`XGBOOST_EARN_EARLY_SPEC.md`, decided and
coded before any 2022+ run): `xgboost-earn` (`XGBOOST_EARN_RESULTS.md`, run
26) trained also on the 2016–2017 rows whose window cannot hold a release,
scaled by `σᶜ√h`. Its forecasts are computed exactly as `xgboost-earn`'s;
only the training rows differ.

**Answer: the early rows change nothing.**
- Against `xgboost-earn` it is 1.000 [0.996, 1.004] over h1–20 and 1.000
  [0.993, 1.006] at h20, in and outside release windows. The hypothesis,
  0.5–1% better and mostly at h20, is not met.
- The inner check had shown a gain: 0.984 against `xgboost-earn`'s 1.011
  over h1–20, both against `cc60-earn`. The backtest does not repeat it.
- Against `cc60-earn` it is `xgboost-earn` again: 0.992 [0.988, 0.996] \*
  at h1, 1.005 [0.990, 1.017] over h1–20. `cc60-earn` stays the bar over
  all horizons, and `xgboost-earn` the h1 model; this variant replaces
  neither.

On the median nothing changes: MAE against `xgboost-earn` is 1.001 [0.997,
1.004] over h1–20.

**How to reproduce:**

```bash
make xgboost-earn-early-inner-check   # reported only, data up to 2021 (~22 s)
make backtest-xgboost-earn-early      # run 27 (~5 min, CPU)
make report-xgboost-earn-early        # tables in data/reports/xgboost-earn-early/V3/
make xgboost-gain-earn-early          # data/reports/V3/xgboost-earn-early-gain.json
```

**Setup:**

| Item | Value |
|---|---|
| Run | `xgboost-earn-early` version 1, run 27, input V3, merged commit `268b843`, the same snapshot as runs 16 and 26. 117,300 forecasts, 295 fits (59 pooled refits × 5 stocks), 0 crossed quantiles. |
| Compared with | `xgboost-earn` run 26 (primary), `cc60-earn` run 16 (secondary), XGBoost V3 run 15, `naive-vol60` and naive under V3. |
| Training rows | `xgboost-earn`'s plus 428–437 early quiet rows per stock at h1 and 294–306 at h20, the same at every refit (all before 2018-03-27). At h1 they are 30–31% of the rows at the first refit (1,382–1,420 per stock, against `xgboost-earn`'s 949–988) and 17% at the last (2026-08-18). At h20, 23–25% and 12–13%. |

Numbers are read as in `BASELINE_RESULTS.md`: relative = model ÷ baseline,
below 1 is better, brackets are the 95% paired block-bootstrap interval,
\* means the interval lies entirely below 1, and an interval entirely
above 1 means significantly worse. The intervals are not adjusted for the
number of comparisons: two comparisons × 4 horizons × 2 windows (spec §6).

## 1. Primary: against `xgboost-earn`

Relative CRPS (MAE in the last row):

| period | h1 | h5 | h20 | h1–20 |
|---|---|---|---|---|
| all origins | 1.001 [1.000, 1.002] | 1.001 [0.999, 1.003] | 1.000 [0.993, 1.006] | **1.000 [0.996, 1.004]** |
| from 2024-07-01 | 1.001 [1.000, 1.002] | 1.002 [0.999, 1.005] | 1.006 [0.996, 1.016] | 1.004 [0.997, 1.010] |
| MAE, all origins | 1.000 [0.999, 1.001] | 1.000 [0.998, 1.002] | 1.001 [0.995, 1.007] | 1.001 [0.997, 1.004] |

- **By stock** (h1–20): NVDA 0.994, XOM 0.994, HAE 1.002, JJSF 1.005, FDS
  1.006, none significant. FDS is slightly but significantly worse at h1
  (1.002) and h5 (1.004). From 2024-07-01, JJSF is significantly worse
  over h1–20 (1.012 [1.003, 1.021]) and at h20 (1.020).
- **By target year** (all horizons): 1.002, 0.995, 0.997, 1.007, 0.999
  from 2022 to 2026. In 2022 the early rows are about 30% of the
  training rows, their largest share in the backtest, and there is no
  gain then either.

## 2. Earnings windows

Relative CRPS against `xgboost-earn`, split by whether the window
`t+1 … t+h` holds an actual earnings session (all origins):

| window | h1 | h5 | h20 | h1–20 |
|---|---|---|---|---|
| with release | 1.000 [0.995, 1.006] | 1.004 [0.999, 1.009] | 0.995 [0.988, 1.002] | 0.997 [0.992, 1.003] |
| without release | 1.001 [1.000, 1.002] | 1.001 [0.998, 1.003] | 1.004 [0.995, 1.012] | 1.002 [0.996, 1.006] |

From 2024-07-01, in release windows: 1.003 at h1 and 1.009 [1.003, 1.014]
at h5, significantly worse at h5. Outside them: 1.000 at h1, 1.010
[0.997, 1.022] at h20.

The early rows all have `earn_w = 0`, and the expected gain was outside
release windows at h20. There it is 1.004, the wrong side of 1.

## 3. Secondary: against `cc60-earn`

| window | h1 | h5 | h20 | h1–20 |
|---|---|---|---|---|
| all | **0.992 [0.988, 0.996] \*** | 0.999 [0.992, 1.005] | 1.011 [0.989, 1.031] | 1.005 [0.990, 1.017] |
| with release | 0.977 [0.960, 0.995] \* | 1.000 [0.988, 1.015] | 1.006 [0.985, 1.027] | 1.000 [0.984, 1.018] |
| without release | 0.993 [0.989, 0.997] \* | 0.999 [0.991, 1.005] | 1.015 [0.987, 1.041] | 1.006 [0.989, 1.020] |

From 2024-07-01: 0.988 [0.981, 0.993] \* at h1 and 1.007 [0.987, 1.024]
over h1–20; 0.978 [0.951, 1.006] at h1 in release windows.

`xgboost-earn` had 0.991 \*, 1.011 and 1.004 here (`XGBOOST_EARN_RESULTS.md`
§1). **By stock** over h1–20: XOM 0.985, NVDA 0.995, FDS 1.011, HAE 1.011,
JJSF 1.022 [1.002, 1.041], which is significantly worse, as it was for
`xgboost-earn` (1.017).

## 4. Against naive

Relative CRPS against naive:

| model | h1 | h5 | h20 | h1–20 | h1–20 from 2024-07-01 |
|---|---|---|---|---|---|
| cc60-earn | 0.962 \* | 0.957 \* | 0.976 \* | **0.966 \*** | **0.969 \*** |
| xgboost | 0.970 \* | 0.972 \* | 0.997 | 0.983 \* | 0.988 |
| xgboost-earn | **0.954 \*** | 0.954 \* | 0.987 | 0.970 \* | 0.973 \* |
| xgboost-earn-early | **0.954 \*** | 0.955 \* | 0.987 | 0.970 \* | 0.976 [0.953, 1.000] \* |

MAE against naive over h1–20, all origins: 0.999 to 1.001 for every model.

## 5. Calibration

Coverage, mean of the stocks (nominal 0.50 / 0.80 / 0.90 / 0.95; below
q0.025 and above q0.975, nominal 0.025 each):

| model | horizon | 50% | 80% | 90% | 95% | below | above | 95% width |
|---|---|---|---|---|---|---|---|---|
| xgboost-earn | h1 | 0.484 | 0.796 | 0.901 | 0.953 | 0.024 | 0.023 | 8.59 |
| xgboost-earn-early | h1 | 0.479 | 0.797 | 0.900 | 0.954 | 0.025 | 0.021 | 8.61 |
| xgboost-earn | h20 | 0.478 | 0.776 | 0.890 | 0.947 | 0.024 | 0.029 | 38.98 |
| xgboost-earn-early | h20 | 0.478 | 0.769 | 0.888 | 0.944 | 0.029 | 0.027 | 38.03 |
| xgboost-earn | h1–20 | 0.467 | 0.774 | 0.888 | 0.946 | 0.025 | 0.029 | 25.99 |
| xgboost-earn-early | h1–20 | 0.465 | 0.771 | 0.886 | 0.945 | 0.029 | 0.026 | 25.66 |

- At h20 its 95% interval is 2.4% narrower and shifted up: the lower tail
  is hit more often (0.029 against 0.024) and the upper tail less (0.027
  against 0.029).
- The median moved up with it: the mean error at h20 is +0.94 log %,
  against `xgboost-earn`'s +0.60. The forecast move's rank correlation
  with the 40-session z-score turns from 0.003 to 0.049 at h20 and from
  −0.003 to 0.055 at h5. All of this is descriptive; the MAE does not
  change.
- One reading: the early rows come from 2016–2017, a calm, rising
  market, and pull the h20 quantiles toward a small upward drift. The
  backtest cannot show whether this offsets a gain from the extra rows.

## 6. Inner check (reported only, data up to 2021)

One fit on targets up to 2020-06-30, 361 validation origins per stock
(2020-07-01 → 2021-12-31), relative CRPS against `cc60-earn` (spec §4):

| model | h1 | h5 | h20 | h1–20 | h1–20, with release | h1–20, without |
|---|---|---|---|---|---|---|
| xgboost-earn-early | 0.986 \* | 0.989 | 0.979 | **0.984 [0.966, 1.003]** | 0.989 | 0.984 |
| xgboost-earn | 0.987 \* | 1.001 | 1.007 | 1.011 [0.992, 1.032] | 1.014 | 1.011 |

- **The rows:** 1,002–1,040 per stock at h1 (433–437 of them early),
  854–890 at h20. These are the spec's counts (§3.2).
- **The gain on the inner split is 2.7% over h1–20,** larger than the
  2.3% XGBoost V3 lost there with `xgboost-earn`'s rows
  (`XGBOOST_EARN_RESULTS.md` §6). But the check makes one fit and scores
  18 months, and the two intervals overlap. It is not a paired test
  between the two models.
- **h1 leaf cover:** 93 of 5,149 rows have `w > 0`. They reach 3.6 of the
  4 leaves of a tree on average and make up 2.3% of those leaves' rows
  (at most 28%). The early rows dilute them further; the h1 scores are
  level with `xgboost-earn`'s anyway (§1).

## 7. Feature-group gain

Share of total gain over the 20 boosters (`make xgboost-gain-earn-early`):

| group | mean over 59 refits | last refit (2026-08-18) | `xgboost-earn`, mean |
|---|---|---|---|
| OHLC | 0.231 | 0.253 | 0.323 |
| volume | 0.013 | 0.012 | 0.016 |
| market | 0.596 | 0.542 | 0.558 |
| earnings timing | 0.039 | 0.040 | 0.016 |
| jump (`earn_w`, `earn_size`) | 0.121 | 0.154 | 0.086 |

The trees use the earnings timing and jump features more (16% together,
against 10%) and the OHLC features less. On the early rows `earn_size`
is estimated from 1–7 moves and so varies more, which gives the trees
splits on noise that the backtest rows, all with 8 or more moves, do not
share. That may be where the extra gain goes. This is descriptive only.

## 8. Against the hypotheses (spec §5)

| Hypothesis | Result |
|---|---|
| Against `xgboost-earn`: better over h1–20 by about 0.5–1%, mostly at h20 and outside release windows | No: 1.000 over h1–20, 1.000 at h20, 1.004 at h20 outside release windows |
| In release windows: level with `xgboost-earn` | Yes (0.997 over h1–20) |
| Against `cc60-earn`: at h1 as `xgboost-earn` (about 0.99) | Yes (0.992 \*) |
| Against `cc60-earn` over h1–20: level, possibly slightly better | Level (1.005), not better |
| MAE level with `xgboost-earn` and naive | Yes (1.001 and 1.000) |

## 9. Cost

The backtest took 318 s on the CPU, against `xgboost-earn`'s 302 s, and
the inner check 22 s.

## 10. What this means

- **The rows lost to the 8-event rule were not hiding skill in the
  backtest.** Adding back the early rows without a release, 17–31% of
  the training rows at h1, leaves every horizon and window level with
  `xgboost-earn`. The 2% row cost
  the inner check showed for XGBoost V3, and the 2.7% gain it showed
  here, came from one fit on 18 months and do not carry over.
- **Whether two effects cancel is open.** More rows could help while
  rows from 2016–2017 shift the h20 quantiles up (§5); the backtest
  cannot separate them. This run gives no reason to try another rule for
  the early rows.
- **`xgboost-earn` stays as it is.** It is simpler, it trains on fewer
  rows, and it scores the same. `cc60-earn` stays the bar over h1–20 and
  `xgboost-earn` the h1 model.
- **This was a post-hoc variant** (spec caveat). It came out level, so
  the choice after seeing run 26 does not inflate any result here.
