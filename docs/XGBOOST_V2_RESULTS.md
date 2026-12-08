# XGBoost V2 results: does volume help? (M11)

XGBoost V2 is XGBoost V1 plus three volume features, with everything else
unchanged: target, OHLC features, refits, training rows and tree settings
(`V2_EXPERIMENT_SPEC.md`, committed before any V2 training). The question is
whether volume improves the forecasts.

**Answer: no, not in any way that matters.** Paired against XGBoost V1, V2 is
0.08% better on CRPS averaged over horizons. That difference is statistically
detectable but practically nil, and it does not appear where the hypothesis
expected it. The median is unchanged.

**How to reproduce:**

```bash
make xgboost-inner-check     # V1 vs V2 features on the inner split (~10 s)
make backtest-v2-baselines   # naive and naive-vol60 under V2 (~25 s)
make backtest-xgboost-v2     # 59 refits + backtest (~4 min, CPU)
make report-v2               # V2 models against naive
make report-v2-vs-v1         # XGBoost V2 paired against XGBoost V1
```

**Setup:**

| Item | Value |
|---|---|
| Volume features | `volume1 = ln(V_t / V̄_60)`, `volume5 = ln(V̄_5 / V̄_60)`, `volume20 = ln(V̄_20 / V̄_60)`, with `V̄_k` the mean volume over the last `k` sessions. |
| Everything else | As XGBoost V1 (`XGBOOST_RESULTS.md`): depth 2, minimum child weight 100, 100 rounds, 59 pooled refits. The training rows are identical to V1's at every refit, horizon and stock (checked). |
| Runs | Backtest run 12 (XGBoost V2), runs 10 and 11 (naive and `naive-vol60` under V2), all at code `60a9299`. 117,300 forecasts each, 0 crossed quantiles. |

Numbers are read as in `BASELINE_RESULTS.md`: relative = model ÷ baseline,
below 1 is better, brackets are the 95% paired block-bootstrap interval, \*
means the interval lies entirely below 1.

## 1. Inner check (data up to 2021, before the backtest)

The fixed settings on the V1 inner split, seed 0, averaged over the 20
horizons:

| features | validation CRPS (scaled target) |
|---|---|
| V1 (19 OHLC) | 0.4030 |
| V2 (+3 volume) | 0.4031 |

V1's value reproduces the one recorded by the V1 inner validation. Volume is
better at 9 of the 20 horizons and worse on average by 0.0001. The check
selects nothing; the backtest ran regardless, as pre-registered.

## 2. Headline: XGBoost V2 against XGBoost V1

Paired on the same origins (`report --baseline xgboost
--baseline-input-version V1`). Four decimals, because the differences are
small:

| | h1 | h5 | h20 | h1–20 |
|---|---|---|---|---|
| **all origins (pre-registered headline)** | | | | |
| relative CRPS | 0.9997 [0.9994, 1.0000] \* | 1.0000 [0.9997, 1.0003] | 0.9989 [0.9977, 0.9998] \* | **0.9992 [0.9984, 0.9999] \*** |
| relative MAE | 1.0001 [0.9998, 1.0003] | 1.0000 [0.9997, 1.0004] | 0.9997 [0.9985, 1.0009] | 0.9995 [0.9983, 1.0005] |
| **origins from 2024-07-01** | | | | |
| relative CRPS | 0.9997 [0.9993, 1.0002] | 0.9998 [0.9993, 1.0003] | 0.9988 [0.9968, 1.0003] | 0.9990 [0.9975, 1.0002] |
| relative MAE | 1.0000 [0.9996, 1.0003] | 0.9998 [0.9992, 1.0004] | 0.9999 [0.9980, 1.0016] | 0.9994 [0.9973, 1.0011] |

- **Over all origins, V2's CRPS is 0.08% lower**, and the interval excludes
  1. At h1 its upper end is 0.999997, the barest exclusion.
- **The test is significant only because it is very precise.** V1 and V2
  forecasts are nearly identical, so their paired difference has almost no
  noise. In the clean period none of the differences is significant.
- **It contradicts the hypothesis.** The spec expected a CRPS gain at short
  horizons. The gain is largest at long horizons (h20: 0.11%) and absent at
  h5.
- **The median is unchanged**, as expected: relative MAE is within 0.3%
  of 1 at every one of the 20 horizons, and no interval excludes 1.

Against naive, XGBoost V2 is within 0.001 of V1 everywhere (V1's values in
`XGBOOST_RESULTS.md`):

| relative CRPS vs naive | h1 | h5 | h20 | h1–20 |
|---|---|---|---|---|
| all origins | 0.973 [0.965, 0.979] \* | 0.986 [0.976, 0.995] \* | 1.000 [0.978, 1.020] | 0.992 [0.976, 1.004] |
| origins from 2024-07-01 | 0.977 [0.968, 0.984] \* | 0.985 [0.973, 0.999] \* | 1.003 [0.971, 1.031] | 0.992 [0.974, 1.009] |

## 3. The trees use volume, but it changes little

- **Volume takes about 8% of the trees' total gain** at h1 and h20 (6% at
  h5), averaged over the 59 refits, and between 4% and 11% in every one.
  In the last refit:
  - at h1 `volume1` is the third feature, after the 1- and 5-session daily
    range (72% of the gain together);
  - at h20 `volume20` is the fourth, after `σ_t`, the 20-session range and
    the 60-session return.
- **The forecasts barely move.** Against V1, the median shifts by 0.009 log
  % on average at h1 (0.076 at h20), and the 80% interval's width stays
  within ±2% of V1's for 90% of forecasts.
- So the trees split on volume where it was about as informative as the
  range or volatility features, and the result is nearly the same forecast.
  This is consistent with volume repeating what the high–low range already
  says about volatility. Gain importance is measured on training rows and
  does not prove that.

## 4. Leakage and sanity review

- **Same training rows as V1** at all 59 refits, for every horizon and
  stock: the volume features need 60 sessions, inside V1's 61-session
  lookback.
- **Unit tests** check, through the pooled runner:
  - multiplying volume after a date by random factors changes no forecast
    up to that date;
  - the volume features are unchanged when volume is scaled;
  - the 61-session tail gives the same features, bit for bit, as the full
    history;
  - adding volume changes no V1 feature.
- **V1 is untouched:** the 59 stored V1 refits rebuild to their recorded
  cache keys under the V2 code, and V2's boosters are stored separately.
- **Baselines under V2:** naive and `naive-vol60` ignore volume, and their
  V2 forecasts are identical to their V1 forecasts (checked), so the V2
  tables are on the same footing as V1's.

## 5. Cost

| model | fits | wall time |
|---|---|---|
| xgboost V1 (run 8) | 295 | 250.6 s |
| xgboost V2 (run 12) | 295 | 254.2 s |

Training took 196 s for 59 refits (at most 3.6 s each), as for V1. The inner
check took 6 s.

## 6. What this means

- **Volume adds nothing useful to these five stocks' own OHLC history**, at
  least as three log-ratio features in a depth-2 model. V2 for XGBoost is
  answered.
- **New information has to be different, not more of the same.** Volume is
  closely tied to volatility, which the range features already measure. The
  next candidates should carry information that is not in a stock's own
  prices: market-wide moves (an index, VIX) or scheduled events (earnings
  dates). That is V3, and it needs new data in a new snapshot.
- **The paired comparison is now available for every later step**
  (`report --baseline-input-version`): a new input version can be tested
  against the same model on the previous one.
