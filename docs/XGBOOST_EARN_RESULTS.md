# XGBoost with the earnings treatment: results

One model, `xgboost-earn` (`XGBOOST_EARN_SPEC.md`, decided and coded
before any 2022+ run): XGBoost V3 with its target scaled by `cc60-earn`'s
h-session std, which holds the stock's own expected earnings jump, and
two jump features, `earn_w` (the probability that the window holds the
release) and `earn_size` (the jump variance against the normal variance).
Training rows need `cc60-earn`'s 8 past events.

**Answer: it beats `cc60-earn` at h1 only.**
- At h1 it is 0.991 [0.987, 0.995] \* against `cc60-earn`, better both in
  release windows (0.977 \*) and outside them (0.993 \*). It is the best
  h1 model so far: 0.954 against naive (`cc60-earn` 0.962).
- Over h1–20 it is level with `cc60-earn` (1.004 [0.993, 1.015]); at h20 it
  is 1.011 [0.995, 1.028]. `cc60-earn` stays the model to beat over all
  horizons, at 22 s and no training.
- Against XGBoost V3 the earnings treatment does what it was meant to:
  0.834 \* at h1 in release windows, 0.986 \* over h1–20.

On the median nothing changes: MAE against `cc60-earn` (which is naive's)
is 0.999 over h1–20, and against XGBoost V3 0.999. Nothing in the project
beats the random walk on the point forecast.

**How to reproduce:**

```bash
make xgboost-earn-inner-check   # reported only, data up to 2021 (~25 s)
make backtest-xgboost-earn      # run 26 (~5 min, CPU)
make report-xgboost-earn        # tables in data/reports/xgboost-earn/V3/
make xgboost-gain-earn          # data/reports/V3/xgboost-earn-gain.json
```

**Setup:**

| Item | Value |
|---|---|
| Run | `xgboost-earn` version 1, run 26, input V3, merged commit `5ba4853`. 117,300 forecasts, 295 fits (59 pooled refits × 5 stocks, the first trains and the others load the cache), 0 crossed quantiles. |
| Compared with | `cc60-earn` run 16 (primary), XGBoost V3 run 15 (secondary), `combo-3` run 21 (descriptive), `naive-vol60` and naive under V3. |
| Training rows | From 2018-01-30 (JJSF) to 2018-03-27 (FDS), when 8 past estimate errors exist. At the first refit 949–988 rows per stock at h1, against XGBoost V3's 1,450 (spec §3.4). |

Numbers are read as in `BASELINE_RESULTS.md`: relative = model ÷ baseline,
below 1 is better, brackets are the 95% paired block-bootstrap interval,
\* means the interval lies entirely below 1. An interval entirely above 1
means significantly worse. The intervals are not adjusted for the number
of comparisons: two primary-level comparisons × 4 horizons × 2 windows
(spec §5).

## 1. Primary: against `cc60-earn`

Relative CRPS (MAE in the last row):

| period | h1 | h5 | h20 | h1–20 |
|---|---|---|---|---|
| all origins | **0.991 [0.987, 0.995] \*** | 0.998 [0.992, 1.003] | 1.011 [0.995, 1.028] | 1.004 [0.993, 1.015] |
| from 2024-07-01 | **0.987 [0.979, 0.993] \*** | 0.998 [0.990, 1.005] | 1.009 [0.986, 1.026] | 1.003 [0.988, 1.016] |
| MAE, all origins | 1.000 [0.997, 1.003] | 1.000 [0.991, 1.007] | 1.001 [0.979, 1.023] | 0.999 [0.986, 1.012] |

- **By stock**, every stock is below 1 at h1 (0.987 to 0.995). Over h1–20:
  XOM 0.991, NVDA 1.000, FDS 1.005, HAE 1.009, JJSF 1.017 [1.001, 1.031]
  (significantly worse). JJSF loses most at h20 (1.031).
- **By target year** (all horizons): 1.006, 0.997, 1.007, 1.006, 0.998
  from 2022 to 2026. No year stands out.

## 2. Earnings windows

Relative CRPS against `cc60-earn`, split by whether the window `t+1 … t+h`
holds an actual earnings session (all origins):

| window | h1 | h5 | h20 | h1–20 |
|---|---|---|---|---|
| with release | **0.977 [0.957, 0.994] \*** | 0.996 [0.983, 1.010] | 1.011 [0.991, 1.031] | 1.003 [0.987, 1.019] |
| without release | **0.993 [0.988, 0.997] \*** | 0.998 [0.991, 1.004] | 1.011 [0.990, 1.032] | 1.004 [0.990, 1.015] |

From 2024-07-01: 0.976 [0.944, 1.004] in release windows at h1 and 0.988
[0.980, 0.994] \* outside them.

- **Around releases it is at least as good as `cc60-earn`** at every
  horizon, and better at h1. XGBoost V3 was 1.171 there (`COMBINATION_RESULTS.md`
  §2): with the jump in the scale, the trees no longer have to learn it.
- **Outside release windows it keeps an h1 gain**, 0.7%, smaller than
  `combo-3`'s 1.1% there. At h20 it is 1.1% worse, not significant.

## 3. Secondary: against XGBoost V3

| window | h1 | h5 | h20 | h1–20 |
|---|---|---|---|---|
| all | 0.983 [0.977, 0.989] \* | 0.982 [0.975, 0.988] \* | 0.990 [0.976, 1.003] | **0.986 [0.976, 0.996] \*** |
| with release | **0.834 [0.795, 0.892] \*** | 0.956 [0.937, 0.981] \* | 1.004 [0.979, 1.025] | 0.987 [0.967, 1.007] |
| without release | 0.998 [0.993, 1.002] | 0.989 [0.983, 0.995] \* | 0.977 [0.963, 0.990] \* | 0.984 [0.975, 0.994] \* |

From 2024-07-01: 0.980 \* at h1 and 0.984 [0.969, 0.999] \* over h1–20;
0.866 \* at h1 in release windows.

- The two changes and the lost rows (§6) come together here; the backtest
  cannot separate them (spec §8, D5).
- **By stock** (h1–20): JJSF 0.957, HAE 0.986, FDS 0.992, XOM 0.997, NVDA
  1.000. The gain does not follow the size of a stock's earnings moves:
  on 2016–2021 data HAE's and FDS's were 3.8 times their normal daily
  std, NVDA's 3.4, JJSF's 3.1 and XOM's 1.6, yet NVDA gains nothing.
- **By target year**: 0.988, 0.999, 0.970, 0.977, 1.005 from 2022 to 2026.
- MAE: 0.999 [0.995, 1.003] over h1–20.

## 4. Against naive, and against `combo-3`

Relative CRPS against naive, all origins:

| model | h1 | h5 | h20 | h1–20 |
|---|---|---|---|---|
| naive-vol60 | 0.991 \* | 0.994 | 0.996 | 0.993 |
| cc60-earn | 0.962 \* | 0.957 \* | 0.976 \* | **0.966 [0.955, 0.974] \*** |
| xgboost | 0.970 \* | 0.972 \* | 0.997 | 0.983 \* |
| xgboost-earn | **0.954 [0.945, 0.961] \*** | 0.954 \* | 0.987 | 0.970 [0.955, 0.982] \* |

From 2024-07-01: `xgboost-earn` 0.955 \* at h1 and 0.973 \* over h1–20;
`cc60-earn` 0.968 \* and 0.969 \*.

**Descriptive only**, against `combo-3`: 0.992 \* at h1, 0.989 \* at h5,
0.997 [0.988, 1.005] over h1–20. In release windows 0.879 \* at h1;
outside them 1.003, level. `xgboost-earn` keeps `combo-3`'s ordinary-day
h1 skill without diluting the jump.

## 5. Calibration

Coverage, mean of the stocks (nominal 0.50 / 0.80 / 0.90 / 0.95; below
q0.025 and above q0.975, nominal 0.025 each):

| model | horizon | 50% | 80% | 90% | 95% | below | above | 95% width |
|---|---|---|---|---|---|---|---|---|
| cc60-earn | h1 | 0.530 | 0.813 | 0.895 | 0.936 | 0.035 | 0.029 | 7.97 |
| xgboost | h1 | 0.482 | 0.795 | 0.902 | 0.954 | 0.025 | 0.022 | 8.78 |
| xgboost-earn | h1 | 0.484 | 0.796 | 0.901 | 0.953 | 0.024 | 0.023 | 8.59 |
| cc60-earn | h1–20 | 0.511 | 0.804 | 0.897 | 0.942 | 0.031 | 0.028 | 25.24 |
| xgboost | h1–20 | 0.466 | 0.778 | 0.899 | 0.958 | 0.021 | 0.021 | 29.11 |
| xgboost-earn | h1–20 | 0.467 | 0.774 | 0.888 | 0.946 | 0.025 | 0.029 | 25.99 |

- At h1 `xgboost-earn` has XGBoost V3's shape: a centre slightly too
  narrow (0.484 at 50%) and tails near nominal, where `cc60-earn`'s
  Gaussian mixture is slightly too wide in the centre and thin in the
  tails.
- Over h1–20 its 95% interval is 11% narrower than XGBoost V3's (25.99
  against 29.11) and still covers 0.946. That fits the cleaned scale,
  which no longer carries the last release's move for 60 sessions.
- The pull toward the 40-session mean is XGBoost V3's: −0.021 log % per
  unit z at h1, against V3's −0.026, with no effect on MAE.

## 6. Inner check (reported only, data up to 2021)

One fit on targets up to 2020-06-30, 361 validation origins per stock
(2020-07-01 → 2021-12-31), relative CRPS against `cc60-earn` (spec §3.6).
The period favours models that revert to the long-run level and holds
about 30 releases.

| model | h1 | h1–20 | h1, with release | h1, without |
|---|---|---|---|---|
| xgboost-earn | 0.987 \* | 1.011 [0.992, 1.032] | 0.988 | 0.987 \* |
| XGBoost V3 | 0.977 \* | 1.000 [0.980, 1.023] | 1.083 | 0.972 \* |
| XGBoost V3 on `xgboost-earn`'s rows | 0.982 \* | 1.023 [1.001, 1.044] | 1.107 | 0.976 \* |
| naive-vol60 | 1.005 | 1.014 | 1.160 | 0.998 |

- **The row loss costs about 2% over h1–20 on the inner split**: XGBoost
  V3 on 569–608 rows per stock instead of 1,070 is 1.023 against 1.000.
  In the backtest the share of rows kept rises from 65–68% at the first
  refit to about 80% at the last, so the cost there is probably smaller,
  but it is not measured (D5).
- **How the h1 trees treat possible release rows** (the argument for D1,
  spec §3.2): 93 of the 2,985 h1 training rows have `w > 0`. In each
  tree they reach 3.5 of the 4 leaves on average and make up 3.4% of
  those leaves' rows (at most 28%). The trees never give them a leaf of
  their own, so a jump given only as a feature would most likely have
  been averaged away.
- **Leaf cover** per training row: median 0.82 (0.45 to 2.03). With a
  subsample of 0.8 that is about 1 per sampled row: the quantile
  objective's hessian looks like 1 per row, and `min_child_weight` 100
  means roughly 120 rows. Spec §9 had left this unverified.

## 7. Feature-group gain

Share of total gain over the 20 boosters (`make xgboost-gain-earn`):

| group | mean over 59 refits | last refit (2026-08-18) | XGBoost V3, mean |
|---|---|---|---|
| OHLC | 0.323 | 0.321 | 0.252 |
| volume | 0.016 | 0.017 | 0.007 |
| market | 0.558 | 0.503 | 0.319 |
| earnings timing | 0.016 | 0.023 | 0.421 |
| jump (`earn_w`, `earn_size`) | 0.086 | 0.136 | – |

The earnings timing carried 42% of V3's gain; with the jump in the scale
it carries 2%, and the two jump features 9%. What the trees still learn is
mostly about the market (S&P 500 and VIX) and the stock's own recent
range.

## 8. Against the hypotheses (spec §4)

| Hypothesis | Result |
|---|---|
| Against `cc60-earn`, outside release windows: better at h1 by about 1% | Yes, 0.7% (0.993 \*) |
| Outside release windows at h5 and h20: level | Yes (0.998, 1.011) |
| In release windows: level at every horizon, possibly slightly worse at h1 | Level at h5 and h20; better at h1 (0.977 \*), not worse |
| Over h1–20: level or slightly better; a gain at h1 at most | Level (1.004); the gain is at h1 only |
| Against XGBoost V3: better in release windows at h1 and h5, by roughly `cc60-earn`'s gap there | Yes: 0.834 \* and 0.956 \* (the gap implied 0.854 and 0.960) |
| Against XGBoost V3: better at h20 outside release windows | Yes (0.977 \*) |
| Against XGBoost V3: below 1 over h1–20 | Yes (0.986 \*) |
| MAE level with naive and with XGBoost V3 | Yes (0.999 and 0.999) |
| Jump features carry less gain than V3's timing features (42%) | Yes (9%) |

## 9. Cost

The backtest took 302 s on the CPU (XGBoost V3: 333 s), the inner check
22 s. Computing `cc60-earn`'s quantities for every training row takes
milliseconds per stock; fewer rows make each fit slightly cheaper.

## 10. What this means

- **The earnings treatment fixes XGBoost's weakness and costs it nothing
  around releases.** `xgboost-earn` beats XGBoost V3 by 17% at h1 in
  release windows and by 1.4% over h1–20. Pooled over the stocks, it is
  the first trained model that is not significantly worse than
  `cc60-earn` at any horizon, in either window (JJSF alone is, over
  h1–20).
- **What the trees add on top of `cc60-earn` is an h1 gain of about 1%.**
  Beyond h1 they add nothing measurable, and at h20 they lean slightly
  worse. XGBoost V3 and `combo-3` showed the same: the trees' skill is
  short-horizon. Over h1–20, `cc60-earn` (0.966 against naive) stays the
  bar, ahead of `xgboost-earn` (0.970).
- **The h1 gain is modest evidence.** It is below 1 in both periods and
  for every stock, and significant outside release windows in both
  periods; in release windows from 2024-07-01 it is not (0.976 [0.944,
  1.004]). It is about 1%, and the intervals are not adjusted for the
  comparisons made. The model was also designed
  after seeing `cc60-earn`'s and `combo-3`'s results (spec caveat).
- **The lost rows may hide part of the skill.** On the inner split they
  cost about 2% over h1–20. A version that keeps them would need its own
  name and a declaration before its run; it would be chosen after seeing
  these results.
- **On the median nothing has moved since V1**: every model's MAE is
  naive's.
