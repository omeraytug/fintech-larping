# Combination and recalibration results

Two post-processing methods built only from stored V3 forecasts
(`COMBINATION_SPEC.md`, committed and amended before any derived forecast
existed): `combo-3`, the equal-weight quantile average of XGBoost V3,
TimesFM-3 and `cc60-earn`; and online recalibration with ACI (γ = 0.005)
of each member and of the combination.

**Answer: neither beats `cc60-earn`.**
- `combo-3` beats XGBoost V3 (0.989 \*) and TimesFM-3 (0.964 \*) on CRPS
  over h1–20, but not its best member: against `cc60-earn` it is 1.007
  over h1–20 (not significant) and 1.009 \* worse at h5. Averaging dilutes
  the earnings jump to a third: in windows that hold a release it is 11%
  worse at h1; outside them it is 1.1% better at h1.
- Recalibration moves coverage to nominal for every source, most for
  TimesFM-3's tails, but changes CRPS by at most 0.5%, and no change is
  significant.

`cc60-earn` stays the best model. On the median nothing changes:
`combo-3`'s MAE against `cc60-earn` (which is naive's) is 0.998 over
h1–20, level, and recalibration keeps each source's median.

**How to reproduce:**

```bash
make backtest-timesfm-v3   # TimesFM-3 under V3 (GPU, ~14 min)
make backtest-combo        # combo-3 (~12 s)
make backtest-aci          # the four recalibrated models (~17 s each)
make report-combo          # tables in data/reports/combination/V3/
```

**Setup:**

| Item | Value |
|---|---|
| Source runs | XGBoost V3 run 15, `cc60-earn` run 16, TimesFM-3 V3 run 20. Each derived run records them, with a sha256 of the forecasts read. |
| TimesFM-3 under V3 | Run 20 equals V1's run 4 exactly: all 117,300 forecasts, target dates, medians and the 9 quantiles identical (largest difference 0), as the spec required before going on. |
| Derived runs | `combo-3` run 21; `xgboost-aci` 22, `cc60-earn-aci` 23, `timesfm3-aci` 24, `combo-3-aci` 25. All on merged commit `51a6b25`, 117,300 forecasts each. Crossed quantiles: 0, except `cc60-earn-aci` with 18 rows, sorted and counted as the spec sets out. |

Numbers are read as in `BASELINE_RESULTS.md`: relative = model ÷ baseline,
below 1 is better, brackets are the 95% paired block-bootstrap interval,
\* means the interval lies entirely below 1. An interval entirely above 1
means significantly worse. The intervals are not adjusted for the number
of comparisons.

## 1. Primary: each model against `cc60-earn`

Relative CRPS, all origins (pre-registered headline):

| model | h1 | h5 | h20 | h1–20 |
|---|---|---|---|---|
| xgboost | 1.008 [1.001, 1.015] | 1.016 [1.006, 1.025] | 1.022 [1.002, 1.043] | 1.018 [1.004, 1.032] |
| timesfm3 | 1.025 [1.017, 1.034] | 1.043 [1.028, 1.056] | 1.045 [1.018, 1.072] | 1.045 [1.026, 1.065] |
| **combo-3** | **0.999 [0.995, 1.004]** | **1.009 [1.002, 1.016]** | **1.006 [0.992, 1.020]** | **1.007 [0.997, 1.018]** |
| cc60-earn-aci | 1.001 [0.999, 1.004] | 1.002 [0.999, 1.005] | 1.000 [0.998, 1.002] | 1.000 [0.998, 1.002] |
| xgboost-aci | 1.010 [1.004, 1.017] | 1.017 [1.009, 1.025] | 1.022 [1.003, 1.043] | 1.018 [1.005, 1.032] |
| timesfm3-aci | 1.025 [1.017, 1.034] | 1.041 [1.028, 1.054] | 1.040 [1.018, 1.066] | 1.041 [1.024, 1.058] |
| combo-3-aci | 1.002 [0.998, 1.007] | 1.010 [1.004, 1.017] | 1.006 [0.994, 1.020] | 1.007 [0.998, 1.017] |

From 2024-07-01, `combo-3` is 0.994 [0.988, 1.001] at h1, 1.011
[1.002, 1.021] at h5 and 1.011 [0.998, 1.025] over h1–20: the same picture.

- **Nothing beats `cc60-earn` significantly** at any horizon, in either
  period.
- **By target year**, `combo-3` against `cc60-earn` (all horizons): 1.007,
  0.981, 1.015, 1.026, 0.996 from 2022 to 2026. Better in 2023 and 2026
  only.
- **By stock** (h1–20): NVDA 0.991, XOM 0.999, HAE 1.003, FDS 1.010, JJSF
  1.034 (significantly worse). JJSF has the largest earnings gain from
  `cc60-earn` (`VOL_BASELINES_RESULTS.md` §2), so it loses most when the
  jump is diluted.

## 2. Where `combo-3` wins and loses: earnings windows

Relative CRPS against `cc60-earn`, split by whether the window `t+1 … t+h`
holds an actual earnings session (all origins):

| model | window | h1 | h5 | h20 | h1–20 |
|---|---|---|---|---|---|
| combo-3 | with release | 1.112 [1.059, 1.147] | 1.041 [1.021, 1.058] | 1.001 [0.985, 1.018] | 1.013 [0.997, 1.028] |
| | without release | **0.989 [0.986, 0.993] \*** | 0.999 [0.993, 1.005] | 1.010 [0.991, 1.028] | 1.004 [0.992, 1.015] |
| xgboost | with release | 1.171 [1.101, 1.223] | 1.042 [1.012, 1.068] | 1.007 [0.983, 1.039] | 1.016 [0.994, 1.041] |
| | without release | 0.995 [0.989, 1.000] | 1.009 [1.000, 1.018] | 1.035 [1.009, 1.060] | 1.020 [1.004, 1.036] |
| timesfm3 | with release | 1.283 [1.181, 1.359] | 1.142 [1.097, 1.178] | 1.045 [1.007, 1.081] | 1.073 [1.037, 1.104] |
| | without release | 1.004 [0.997, 1.011] | 1.015 [1.003, 1.026] | 1.041 [1.006, 1.078] | 1.029 [1.007, 1.051] |

- **Outside release windows, `combo-3` is the best model at h1** (1.1%
  better than `cc60-earn`, also from 2024-07-01: 0.985 \*). XGBoost and
  TimesFM-3 each add something there, and averaging adds to it.
- **In release windows it loses** 11% at h1 and 4% at h5: two of its three
  members do not know a release is coming, so a third of the jump is
  left.
- Releases are rare at h1, so the two halves nearly cancel there (0.999);
  at h5 more windows hold a release, and the loss wins (1.009,
  significantly worse).

## 3. `combo-3` against its other members

| `combo-3` against | h1 | h5 | h20 | h1–20 |
|---|---|---|---|---|
| xgboost | 0.991 [0.987, 0.995] \* | 0.993 [0.989, 0.997] \* | 0.985 [0.974, 0.996] \* | 0.989 [0.982, 0.998] \* |
| timesfm3 | 0.975 [0.970, 0.980] \* | 0.967 [0.960, 0.975] \* | 0.963 [0.949, 0.977] \* | 0.964 [0.953, 0.973] \* |

Averaging does what the literature says it does: the combination beats
its two weaker members at every horizon. From 2024-07-01 the
gain over XGBoost holds at h1 and h5 (0.988 \*, 0.992 \*); over TimesFM-3
at every horizon.

## 4. Recalibration

Each recalibrated model against its own source (relative CRPS, all
origins):

| model, against its source | h1 | h5 | h20 | h1–20 |
|---|---|---|---|---|
| cc60-earn-aci | 1.001 [0.999, 1.004] | 1.002 [0.999, 1.005] | 1.000 [0.998, 1.002] | 1.000 [0.998, 1.002] |
| xgboost-aci | 1.002 [0.999, 1.006] | 1.001 [0.997, 1.005] | 1.000 [0.997, 1.004] | 1.000 [0.996, 1.004] |
| timesfm3-aci | 1.000 [0.997, 1.004] | 0.998 [0.992, 1.005] | 0.996 [0.991, 1.001] | 0.995 [0.990, 1.002] |
| combo-3-aci | 1.003 [1.000, 1.006] | 1.001 [0.997, 1.006] | 1.000 [0.997, 1.003] | 1.000 [0.996, 1.004] |

Coverage at h1 (nominal 0.50 / 0.80 / 0.90 / 0.95; below q0.025 and above
q0.975, nominal 0.025 each):

| model | 50% | 80% | 90% | 95% | below | above |
|---|---|---|---|---|---|---|
| cc60-earn | 0.530 | 0.813 | 0.895 | 0.936 | 0.035 | 0.029 |
| cc60-earn-aci | 0.506 | 0.803 | 0.898 | 0.947 | 0.026 | 0.027 |
| xgboost | 0.482 | 0.795 | 0.902 | 0.954 | 0.025 | 0.022 |
| xgboost-aci | 0.499 | 0.800 | 0.900 | 0.950 | 0.025 | 0.025 |
| timesfm3 | 0.477 | 0.773 | 0.867 | 0.918 | 0.042 | 0.040 |
| timesfm3-aci | 0.497 | 0.796 | 0.896 | 0.944 | 0.027 | 0.028 |
| combo-3 | 0.498 | 0.802 | 0.896 | 0.942 | 0.032 | 0.026 |
| combo-3-aci | 0.501 | 0.801 | 0.899 | 0.949 | 0.026 | 0.026 |

- **Calibration works**: every recalibrated model is within 0.006 of
  nominal at h1, at every level. Over h1–20 the correction is smaller
  (TimesFM-3's 95% interval: 0.922 → 0.933), as expected with 59 outcomes
  per chain at h20.
- **CRPS barely moves.** Better coverage came with wider intervals, and
  CRPS rewards sharpness as well as calibration; the two nearly cancel.
  The largest gain is TimesFM-3's at h1–20, 0.995, not significant.
- In release windows `cc60-earn-aci` is 0.990 at h1 (not significant):
  one level per chain cannot tell release windows from the others.

## 5. Against the hypotheses (spec §3.1, §3.2)

| Hypothesis | Result |
|---|---|
| `combo-3` about 1 against `cc60-earn` at h1 and h5 | h1 yes (0.999); h5 slightly worse (1.009, significant) |
| Worse in release windows, slightly better outside | Yes: 1.112 and 0.989 \* at h1 |
| Worse at h20 | Direction only (1.006, not significant) |
| Below 1 against XGBoost and TimesFM-3 at h1 and h5 | Yes, at every horizon |
| MAE level at h1 and h5, possibly worse at h20 | Level everywhere (h20 0.998) |
| Coverage between the members', 50% near 0.50, tails closer to 2.5% than TimesFM-3's | Yes (0.498; 3.2% / 2.6%) |
| Recalibration moves coverage toward nominal, least at h20 | Yes |
| `cc60-earn-aci` about 1 | Yes (1.000) |
| `xgboost-aci` about 1, at most ~0.3% worse | Yes (1.000; h1 1.002) |
| `timesfm3-aci` below 1, mostly from the tails | Direction only (0.995, not significant); the tails moved from 4.2% / 4.0% to 2.7% / 2.8% at h1 |
| `combo-3-aci` about 1 | Yes (1.000) |

## 6. Cost

Nothing is trained. `combo-3` took 12 s, each recalibrated model about
17 s, on the CPU. TimesFM-3's V3 run took 846 s on the GPU.

## 7. What this means

- **The earnings jump is what matters, and an equal-weight average
  throws two thirds of it away.** A combination can only beat
  `cc60-earn` if every member knows about releases, or if the
  combination keeps the jump.
- **XGBoost and TimesFM-3 do add something outside release windows**
  (`combo-3` 0.989 \* at h1 there). A model that uses `cc60-earn`'s
  treatment of earnings and XGBoost's or TimesFM-3's adaptation otherwise
  could beat both. Two candidates, each needing its own spec:
  - XGBoost with the earnings-cleaned volatility as its target scale and
    the expected jump as a feature;
  - a combination that takes `cc60-earn` in release windows and the
    average elsewhere (a rule, fixed before its run).
- **Online recalibration is not worth adding for CRPS.** It fixes coverage
  cheaply, which matters if calibrated intervals are reported, but none of
  these sources is mis-calibrated enough for it to pay in CRPS.
