# TimesFM-3 zero-shot results (V1, M7)

TimesFM-3, run zero-shot on the same walk-forward as the baselines and scored
by the same code against the same naive run (`BASELINE_RESULTS.md`).

**How to reproduce:**

```bash
uv sync --group timesfm  # torch + timesfm (Linux + NVIDIA GPU)
make backtest-timesfm    # fetches the pinned checkpoint, then the backtest
make report-v1           # all V1 models; tables to data/reports/V1/
```

**Setup** (fixed before the run, V1 spec §3, commit `7cdb041`):

| Item | Value |
|---|---|
| Checkpoint | `google/timesfm-3.0-pytorch` at revision `297aa8f8`, `timesfm` 3.0.2, 330M parameters |
| Input | Close only, one series, log price. Same information as the baselines. |
| Context | The full expanding history, 1,511 → 2,683 sessions (the model's maximum is 15,360). |
| Settings | The authors' benchmark settings: symmetric averaging, no z-normalisation. Two deviations: no clamping at zero, because log prices can be negative; and the library's quantile sorting is off, because the runner sorts and counts crossings. |
| Quantiles | The model emits **deciles 0.1 … 0.9**. 0.1, 0.5 and 0.9 are native. 0.25 and 0.75 are interpolated, and 0.025 / 0.05 / 0.95 / 0.975 are extrapolated with the spec §4 rule. The native deciles are stored with the forecasts. |
| Run | Backtest run 4, code `f103801`, 117,300 forecasts, 0 crossed quantiles. |

**How to read the numbers:** as in `BASELINE_RESULTS.md`.
- Errors are `100·ln(forecast/actual)`.
- *Relative* means model ÷ naive; below 1 is better.
- Brackets give the 95% paired block-bootstrap interval.
- \* means the interval lies entirely below 1.

## 1. Headline: no point skill; a small, real uncertainty edge at h = 1

Relative MAE (geometric mean of the 5 stocks):

| model | h1 | h5 | h20 | h1–20 |
|---|---|---|---|---|
| drift | 0.999 [0.998, 1.000] | 0.998 [0.993, 1.003] | 0.998 [0.980, 1.014] | 0.998 [0.987, 1.008] |
| arima | 1.009 [1.004, 1.013] | 1.000 [0.994, 1.004] | 0.999 [0.983, 1.015] | 1.000 [0.989, 1.009] |
| timesfm3 | 1.005 [1.001, 1.009] | 1.010 [0.999, 1.020] | 1.025 [0.998, 1.051] | 1.016 [1.000, 1.032] |

Relative CRPS:

| model | h1 | h5 | h20 | h1–20 |
|---|---|---|---|---|
| drift | 1.000 [0.999, 1.001] | 1.001 [0.996, 1.005] | 0.999 [0.985, 1.013] | 1.000 [0.991, 1.009] |
| arima | 1.007 [1.003, 1.011] | 1.002 [0.995, 1.008] | 1.003 [0.986, 1.020] | 1.004 [0.991, 1.014] |
| timesfm3 | **0.986 [0.978, 0.994] \*** | 0.998 [0.983, 1.009] | 1.020 [0.992, 1.045] | 1.010 [0.990, 1.027] |

- **TimesFM-3 does not beat the random walk on point accuracy.** Its median is slightly but significantly worse at h1 (1.005). It tends to be worse at longer horizons (1.025 at h20), though not significantly.
- **It is the first model to beat naive anywhere: CRPS at h1, by 1.4%.**
  - All five stocks are below 1 at h1 (0.979–0.994). Individually, only NVDA's interval excludes 1 ([0.969, 0.999]); the significance comes from the five stocks together.
  - Section 3 explains where this comes from. Under the sanity rule it was checked for leakage first (§4).
- The edge fades by h5 and turns into a loss at h20, where point errors dominate.

Relative MAE per stock:

| stock | h1 | h5 | h20 | h1–20 |
|---|---|---|---|---|
| FDS | 1.008 | 1.031 | **1.093** | 1.053 |
| HAE | 1.002 | 1.001 | 0.995 | 0.998 |
| JJSF | 1.009 | 1.011 | 1.041 | 1.021 |
| NVDA | 1.000 | 0.999 | 0.980 | 0.994 |
| XOM | 1.007 | 1.006 | 1.021 | 1.016 |

**At long horizons it acts as a trend follower**, like drift but more strongly:

| h20 bias, log % | FDS | HAE | JJSF | NVDA | XOM |
|---|---|---|---|---|---|
| naive | +0.78 | −1.24 | +1.13 | −3.68 | −1.43 |
| timesfm3 | **+4.16** | −0.17 | +1.75 | **+0.13** | −1.80 |

- On **NVDA** it follows the rally: its bias is near zero where naive under-forecasts by 3.7%, giving 0.980 at h20.
- On **FDS** it keeps extrapolating a trend that reversed, over-forecasting by 4.2%. That makes FDS its worst stock (1.093 at h20).
- Across the basket the two effects do not cancel: its mean h20 bias is +0.81, against naive's −0.89.

## 2. Uncertainty: sharper, nearly right in the middle, too thin in the tails

Coverage, mean of 5 stocks, all horizons (nominal values in brackets):

| model | 50% | 80% | 90% | 95% | below q0.025 [2.5%] | above q0.975 [2.5%] | 80% width | 95% width |
|---|---|---|---|---|---|---|---|---|
| naive | 0.56 | 0.83 | 0.91 | 0.94 | 3.0% | 2.7% | 17.3 | 26.5 |
| timesfm3 | 0.48 | 0.78 | 0.87 | 0.92 | 4.5% | 3.3% | 15.9 | 24.8 |

**Which numbers belong to the model and which to the mapping rule:**
- The **80% interval (0.1 / 0.9)** is fully native. It covers 0.78, slightly under the nominal 0.80, so the model is somewhat overconfident on its own terms.
- The **50% interval** uses interpolated 0.25 / 0.75. It covers 0.48, much closer to nominal than naive's 0.56: TimesFM does not show the over-wide middle of the Gaussian baselines.
- The **90% / 95% intervals and the tail exceedances** are mostly the extrapolation rule (spec §4). The rule extends the outermost deciles with Gaussian spacing, and the tails come out too thin: 4.5% of actuals fall below q0.025 and 3.3% above q0.975, against 2.5% nominal. This is the heavy-tail problem from EDA §4. A heavier-tailed mapping rule could be tested later without re-running, because the native deciles are stored.
- **Winkler score** (width plus a penalty for misses): at the 80% level, which is native, TimesFM is better at h1 (7.70 vs 7.93) and equal over all horizons (24.96 vs 25.00). At the 95% level, which is rule-based, it is better at h1 (12.49 vs 12.67) and worse over all horizons (38.48 vs 37.80).

## 3. Where the h1 CRPS edge comes from

**Not from the mapping rule.** Restricted to levels that are native for both models (0.1, 0.5, 0.9), the h1 pinball ratio is 0.988. On the levels inside the native range (0.1 … 0.9), it is 0.989.

**From intervals that adapt to recent volatility.** The table shows the correlation, across origins, between the h1 80% width and the realized volatility of the 20 sessions up to the origin:

| model | FDS | HAE | JJSF | NVDA | XOM |
|---|---|---|---|---|---|
| naive | 0.57 | 0.16 | 0.20 | −0.19 | 0.29 |
| timesfm3 | 0.80 | 0.30 | 0.52 | 0.75 | 0.81 |

- Naive's width comes from the variance of the whole expanding history, so it barely reacts to calm or turbulent spells.
- TimesFM widens its intervals when the recent past was volatile and narrows them when it was calm. Its widths also correlate more with the next day's absolute return (0.12–0.31, against −0.17 to 0.20 for naive).
- This is the volatility clustering seen in EDA §4. `BASELINE_RESULTS.md` §5 named it as the place where a model could win without point skill. It uses only data up to the origin.
- The edge is largest in 2023 (relative CRPS 0.945, §5), as expected for a model that narrows its intervals when markets calm down. 2023 was the calmest year of the evaluation: mean daily volatility across the five stocks was 1.80%, against 2.46% in 2022.

## 4. Leakage review (sanity rule)

A model that beats naive is suspect until leakage is ruled out. Results:

- **Code path.** The model only receives the log close of rows up to the origin. Tests check that changing every row after a date leaves all earlier forecasts unchanged, both with a fake backend (unit) and with the real checkpoint (`make test-timesfm`). The model is deterministic: repeated calls give bit-identical forecasts.
- **No look-ahead in the output.** At h1, the median is on average only 0.18% away from the origin's close. The correlation between the predicted and the realized next-day move is −0.01 (h5: −0.01, h20: +0.06). A leak of `close(t+1)` would show up as a strong positive correlation.
- **No memorization signal** (spec §7). The model card documents no equity prices; the latest documented cutoff is Wikipedia pageviews to Nov 2023. Relative MAE over all horizons is **1.001 before Dec 2023 and 1.024 after**. There is no point skill even in the period it could in principle have seen. Memorized prices would show up as clear wins before the cutoff.
- **The edge has an in-sample mechanism** (§3), and it is modest. It is what volatility clustering predicts, not the "too good" pattern that leakage produces.

## 5. By period

| target year | 2022 | 2023 | 2024 | 2025 | 2026 |
|---|---|---|---|---|---|
| relative MAE | 0.999 | 1.005 | 1.015 | 1.051 | 1.010 |
| relative CRPS | 1.020 | **0.945** | 0.991 | 1.054 | 1.004 |

- 2025 is its worst year on both metrics. FDS fell 39% that year, and TimesFM's trend extrapolation over-forecast it (§1).
- The CRPS edge is concentrated in 2023, the calm year after 2022's turbulence. That year is before the documented Nov 2023 cutoff, but it contains no equity data the model is documented to have seen, and the point accuracy that year (1.005) shows no memorization.
- Years 2024–2026 come after every documented cutoff. There, TimesFM is level with naive or worse.

## 6. Cost

All on the canonical machine (Pop!_OS 22.04, Intel Core i7-14700KF, 32 GB RAM). Times are for one complete backtest of 117,300 forecasts:

| model | hardware | fits | wall time | relative to naive |
|---|---|---|---|---|
| naive | CPU | 5 | 12.5 s | 1× |
| drift | CPU | 5 | 12.4 s | 1× |
| arima | CPU | 295 | 99.2 s | 8× |
| timesfm3 | GPU: RTX 4080 SUPER, CUDA 13.2, torch 2.15.0 | 5 | 816.6 s | 65× |

- About 163 s per stock, or 139 ms per origin. Each origin is one forward pass of two series (the series and its negation, for symmetric averaging) over up to 2,683 sessions.
- The 5 "fits" only load the weights; nothing is trained. Downloading the checkpoint (1.3 GB) is excluded, because `make backtest-timesfm` fetches it first.
- The baseline runs predate the hardware field's CPU name, so `backtest_runs` shows them as `x86_64`. They ran on the same machine.

## 7. What this means for the next models

- **The random walk still stands on point forecasts.** A 330M-parameter foundation model, zero-shot on 10 years of closes, does not beat it at any horizon.
- **Uncertainty is where the room is**, as the baselines suggested. TimesFM's short-horizon win comes entirely from adapting its interval width to recent volatility. Kronos (M8) gets the full OHLC bars, including the intraday range, a more direct volatility signal. Its sampled trajectories will also give native tails, with no extrapolation rule.
- **Trend extrapolation is the main liability at long horizons.** It helped NVDA and hurt FDS. Watch for the same behaviour in fine-tuned and trained models.
- **A later experiment, not a re-run:** a heavier-tailed mapping rule for the extrapolated levels. The native deciles are stored, so it is a re-scoring of existing forecasts.
