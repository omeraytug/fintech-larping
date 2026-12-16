# XGBoost V3 results: do market context and earnings timing help? (M11)

XGBoost V3 is XGBoost V2 plus 8 market features (S&P 500 and VIX) and 2
earnings-timing features, with everything else unchanged: target, refits,
training rows and tree settings (`V3_EXPERIMENT_SPEC.md`, committed before
any V3 training). The question is whether information from outside the
stock's own prices improves the forecasts.

**Answer: yes for the distribution, and it sits in earnings windows.**
Paired against XGBoost V2, V3's CRPS is 0.8% lower averaged over horizons and
1.4% lower at h5, both significant. The gain sits almost entirely in the
forecast windows that contain an earnings release (5–6% at h1 and h5). The
earnings features carry the largest share of the trees' gain. The market
features carry a third, with no separate effect measured outside release
windows; the run does not separate the two groups inside them (§4). The
median is unchanged.

**How to reproduce:**

```bash
make xgboost-inner-check-v3  # V2 vs V3 features on the inner split (~7 s)
make backtest-v3-baselines   # naive and naive-vol60 under V3 (~25 s)
make backtest-xgboost-v3     # 59 refits + backtest (~6 min, CPU)
make xgboost-gain-v3         # feature-group gain shares
make report-v3               # V3 models against naive and naive-vol60
make report-v3-vs-v2         # XGBoost V3 paired against XGBoost V2, with the earnings-window split
make report-v3-vs-v1         # XGBoost V3 paired against XGBoost V1
```

**Setup:**

| Item | Value |
|---|---|
| Market features | `mkt_ret1`, `mkt_ret5`, `mkt_ret20`, `mkt_vol20`, `corr60`, `vix_stock`, `vix_market`, `vix_change5` (`V3_EXPERIMENT_SPEC.md` §3). |
| Earnings features | `earn_since` (sessions since the last release) and `earn_next` (sessions to the **estimated** next release), from past events only. |
| Everything else | As XGBoost V2 (`XGBOOST_V2_RESULTS.md`): depth 2, minimum child weight 100, 100 rounds, 59 pooled refits, 32 features in all. |
| Runs | Backtest run 15 (XGBoost V3), runs 13 and 14 (naive and `naive-vol60` under V3), all at code `57a882c`, clean tree. 117,300 forecasts each, 0 crossed quantiles. |

Numbers are read as in `BASELINE_RESULTS.md`: relative = model ÷ baseline,
below 1 is better, brackets are the 95% paired block-bootstrap interval, \*
means the interval lies entirely below 1. The intervals are per comparison,
not adjusted for the many horizons, stocks and splits reported here, so one
interval that only just excludes 1 is weak evidence on its own.

## 1. Inner check (data up to 2021, before the backtest)

The fixed settings on the V1 inner split, seed 0, averaged over the 20
horizons:

| features | validation CRPS (scaled target) |
|---|---|
| V2 (22: OHLC + volume) | 0.4031 |
| V3 (32: + market + earnings) | 0.4001 |

- V3 is better on average by 0.0030 (0.7%), and better at all 20 horizons.
  The largest differences are at h5–h10 (about 0.005).
- V2's value reproduces the one in `XGBOOST_V2_RESULTS.md`. The check
  selects nothing; the backtest ran regardless, as pre-registered.
- The stored record (`data/reports/V3/xgboost-inner-check.json`, local:
  `data/` is gitignored) shows
  `57a882c-dirty`: an untracked folder of agent worktrees (`.claude/`, no
  project files) was present when it ran. Re-run on the clean tree at the
  same commit, it gives the same scores to every digit shown. The backtest
  runs were recorded clean.

## 2. Headline: XGBoost V3 against XGBoost V2

Paired on the same origins (`report --baseline xgboost
--baseline-input-version V2`):

| | h1 | h5 | h20 | h1–20 |
|---|---|---|---|---|
| **all origins (pre-registered headline)** | | | | |
| relative CRPS | 0.997 [0.996, 0.999] \* | 0.986 [0.981, 0.990] \* | 0.997 [0.990, 1.004] | **0.992 [0.986, 0.996] \*** |
| relative MAE | 0.999 [0.998, 1.001] | 1.000 [0.997, 1.003] | 1.000 [0.996, 1.006] | 0.999 [0.997, 1.003] |
| **origins from 2024-07-01** | | | | |
| relative CRPS | 0.998 [0.995, 1.000] | 0.988 [0.982, 0.993] \* | 1.004 [0.996, 1.014] | 0.996 [0.990, 1.002] |
| relative MAE | 0.998 [0.996, 1.000] | 0.998 [0.995, 1.001] | 0.999 [0.992, 1.007] | 0.998 [0.993, 1.004] |

- **Over all origins, V3's CRPS is 0.8% lower**, ten times V2's gain over
  V1 (0.08%, `XGBOOST_V2_RESULTS.md` §2). It is significant at every horizon from h1 to h16 and largest at
  h4–h7 (1.4%).
- **In the clean period it holds at h5 only** (1.2%). Over all horizons the
  interval just includes 1.
- **By target year** the gain is steady: 0.990, 0.992, 0.988, 0.995 and
  0.992 from 2022 to 2026.
- **By stock it is concentrated** (h1–20): JJSF 0.971 \* and HAE 0.982 \*
  gain; FDS 0.999, NVDA 1.004 and XOM 1.003 do not change.
- **The median is unchanged**, as expected: no MAE interval excludes 1.

## 3. Where the gain sits: earnings windows

Relative CRPS against XGBoost V2, split by whether the window `t+1 … t+h`
holds an actual earnings session (spec §4; the actual sessions only split
the scores):

| window | h1 | h5 | h20 | h1–20 |
|---|---|---|---|---|
| **all origins** | | | | |
| with release | 0.949 [0.935, 0.965] \* | 0.937 [0.920, 0.957] \* | 1.001 [0.990, 1.016] | 0.983 [0.973, 0.998] \* |
| without release | 1.002 [1.000, 1.003] | 1.000 [0.997, 1.002] | 0.997 [0.988, 1.005] | 0.999 [0.994, 1.003] |
| **origins from 2024-07-01** | | | | |
| with release | 0.944 [0.924, 0.971] \* | 0.947 [0.922, 0.987] \* | 1.011 [0.994, 1.035] | 0.992 [0.975, 1.017] |
| without release | 1.003 [1.001, 1.005] | 1.002 [0.998, 1.007] | 1.004 [0.994, 1.013] | 1.003 [0.997, 1.009] |
| **share of forecasts with a release** | 1.6% | 8.0% | 32.1% | 16.8% |

- **The earnings hypothesis holds at h1 and h5.** Where a release falls in
  the window, CRPS drops by 5–6%, in both periods. Those windows are a small
  share of forecasts at short horizons, which is why the overall gain at h1
  is only 0.3%.
- **At h20 the release windows gain nothing**, although a third of
  forecasts contain one. A possible reason: over 20 sessions the earnings jump
  is a smaller part of the window's total variance. This is a reading, not a
  tested result.
- **Outside release windows V3 is very slightly worse at h1**: 1.002 (all
  origins) and 1.003 (clean period), both significant. The cost is tiny,
  but it is consistent.

## 4. What the trees use

Share of the trees' total gain by feature group (`make xgboost-gain-v3`):

| group | last refit (2026-08-18) | mean over 59 refits | range over refits |
|---|---|---|---|
| OHLC (19) | 0.300 | 0.252 | 0.224–0.300 |
| volume (3) | 0.009 | 0.007 | 0.004–0.012 |
| market (8) | 0.238 | 0.319 | 0.238–0.354 |
| earnings (2) | 0.453 | 0.421 | 0.381–0.457 |

- **Two earnings features carry 42% of the gain**, more than the 19 OHLC
  features together.
- **The market features carry 32% of the gain, with no separate effect
  measured.** Outside release windows V3 is level with V2 at h5 and h20
  and very slightly worse at h1 (§3), and the spec's VIX
  hypothesis (gains at every horizon, largest at long ones) is not
  supported: h20 is 0.997 [0.990, 1.004]. As with volume in V2, the trees
  split on features that mostly repeat what `σ_t` and the range features
  already say. Gain importance is measured on training rows and does not
  prove that.
- **The two groups are not separated inside release windows.** V3 added
  both at once, so the run cannot say how much of the gain there comes
  from the earnings features alone. A V2-plus-earnings-only run would
  settle it; it was not pre-registered and has not been run.

## 5. Against the baselines

Relative CRPS against naive (geometric mean of the 5 stocks):

| model | h1 | h5 | h20 | h1–20 |
|---|---|---|---|---|
| **all origins** | | | | |
| naive-vol60 | 0.991 [0.982, 0.999] \* | 0.994 [0.984, 1.003] | 0.996 [0.980, 1.011] | 0.993 [0.982, 1.003] |
| xgboost V3 | 0.970 [0.963, 0.977] \* | 0.972 [0.961, 0.980] \* | 0.997 [0.972, 1.019] | **0.983 [0.967, 0.996] \*** |
| **origins from 2024-07-01** | | | | |
| naive-vol60 | 1.001 [0.990, 1.013] | 0.996 [0.983, 1.011] | 0.997 [0.975, 1.021] | 0.994 [0.981, 1.010] |
| xgboost V3 | 0.974 [0.965, 0.982] \* | 0.973 [0.960, 0.988] \* | 1.008 [0.974, 1.039] | 0.988 [0.966, 1.010] |

Paired against `naive-vol60`:

| | h1 | h5 | h20 | h1–20 |
|---|---|---|---|---|
| all origins | 0.979 [0.974, 0.984] \* | 0.978 [0.969, 0.985] \* | 1.001 [0.984, 1.019] | 0.990 [0.978, 1.002] |
| origins from 2024-07-01 | 0.974 [0.966, 0.980] \* | 0.977 [0.966, 0.988] \* | 1.011 [0.985, 1.032] | 0.994 [0.975, 1.010] |

- **XGBoost V3 is the first model to beat naive on CRPS averaged over all
  horizons** (0.983, all origins). XGBoost V1 was 0.992 [0.978, 1.005]. It
  does not hold in the clean period: 0.988 [0.966, 1.010].
- **Against `naive-vol60` its short-horizon edge nearly triples at h5**:
  2.2% (V1: 0.8%). At h1 it is 2.1% (V1: 1.8%). At h20 there is still
  nothing, and over all horizons the interval still includes 1.
- **Coverage is as XGBoost V1's**: 0.47 / 0.78 / 0.90 / 0.96 for the 50 /
  80 / 90 / 95% intervals over h1–20. The centre stays a little too narrow
  and the tails a little too wide; `naive-vol60` is the opposite (0.53 /
  0.81 / 0.90 / 0.94).
- Against XGBoost V1 the result is almost the same as against V2: 0.991
  [0.985, 0.996] \* over all horizons, 0.985 \* at h5.

## 6. Leakage and sanity review

- **Earnings timing:** only events whose earnings session is on or before
  the origin enter `earn_since` and `earn_next`. The unit tests recompute
  both columns with the events cut at each session and compare (spec §5).
  The V3 input, report and XGBoost tests pass on `57a882c`.
- **The earnings-window split** uses the actual sessions to group the
  scores only; no model reads them.
- **Market data:** values up to `t` only; VIX closes 15 minutes after the
  stocks, before the first target session opens (spec §2).
- **Baselines under V3:** naive and `naive-vol60` read the close only. Their
  V3 relative CRPS against naive equals their V1 values in
  `NAIVE_VOL60_RESULTS.md` to every digit shown.
- **Same training rows as V2:** for every stock and all 20 horizons, the
  examples with complete features and a known target are identical under V2
  and V3: the same sessions, the same scaled targets (checked on the full
  history). Each refit keeps the examples up to its date by the same rule
  for both, so every refit trains on the same rows. The inner check also
  uses the same rows for both feature sets (1,051 training and 361
  validation rows per stock).

## 7. Cost

| model | fits | wall time |
|---|---|---|
| xgboost V2 (run 12) | 295 | 254.2 s |
| xgboost V3 (run 15) | 295 | 332.9 s |

The extra time probably comes from the larger input (three snapshots, 32
features); it was not profiled. The inner check took 7 s.

## 8. What this means

- **Scheduled events are the likely source of the information.** The gain
  sits in release windows, and two point-in-time earnings features carry
  the largest share of the trees' gain; an earnings-only run would confirm
  it (§4). The analysis in `IMPROVEMENT_RESEARCH.md` §3.1 fits this: the
  60-session `σ_t` has usually dropped the last earnings move just before
  the next release (in 81 of 95 cases at h1 from 2022). V3 helps the model
  widen its intervals there.
- **The gain is still only in the distribution, and only at h1–h16.** The
  median is level with naive, and at h20 nothing beats `naive-vol60`.
- **Next:** the earnings-jump and better-volatility baselines (§3.1–3.2),
  which test the same effect without a trained model and could also fix the
  h20 gap, then quantile averaging and recalibration (§3.3–3.4).
