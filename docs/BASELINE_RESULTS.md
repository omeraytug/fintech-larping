# Baseline results (V1, M5)

The first end-to-end result: frozen snapshot → walk-forward → naive, drift and
ARIMA → metrics from `V1_EXPERIMENT_SPEC.md` §5. These numbers are the bar
every later model has to clear.

**How to reproduce:**

```bash
make backtest-baselines  # forecasts → forecasts table
make report-baselines    # tables → terminal and data/reports/V1/
```

The figures come from `notebooks/03_baseline_results.ipynb`.

**Setup:**
- 5 stocks, 1,173 daily origins each (2021-12-31 → 2026-09-03), horizons 1–20.
- Snapshot sha256 `80e8a054…01b4e3`.
- Numbers are from the canonical machine (§6): Pop!_OS 22.04, Intel Core i7-14700KF, 32 GB RAM, Python 3.13.9, code at `9193d94`.

**Cost** (wall-clock time of one complete backtest, 117,300 forecasts, on the CPU):

| model | fits | wall time |
|---|---|---|
| naive | 5 | 12.5 s |
| drift | 5 | 12.4 s |
| arima | 295 | 99.2 s |

**How to read the numbers:**
- Errors are `100·ln(forecast / actual)` (≈ %).
- *Relative* means model ÷ naive; below 1 is better.
- Each relative figure is followed by a 95% paired moving-block bootstrap interval (block 20, 1,000 replicates).

## 1. Headline: nothing beats the random walk

Relative MAE (geometric mean of the 5 stocks):

| model | h1 | h5 | h20 | h1–20 |
|---|---|---|---|---|
| drift | 0.999 [0.998, 1.000] | 0.998 [0.993, 1.003] | 0.998 [0.980, 1.014] | 0.998 [0.987, 1.008] |
| arima | **1.009 [1.004, 1.013]** | 1.000 [0.994, 1.004] | 0.999 [0.983, 1.015] | 1.000 [0.989, 1.009] |

Relative CRPS:

| model | h1 | h5 | h20 | h1–20 |
|---|---|---|---|---|
| drift | 1.000 [0.999, 1.001] | 1.001 [0.996, 1.005] | 0.999 [0.985, 1.013] | 1.000 [0.991, 1.009] |
| arima | **1.007 [1.003, 1.011]** | 1.002 [0.995, 1.008] | 1.003 [0.986, 1.020] | 1.004 [0.991, 1.014] |

- **No interval lies entirely below 1.** Neither drift nor ARIMA beats naive at any horizon. This is the expected result for daily stock prices, and it is the sanity check from the plan: a model that "wins big" later is suspect until leakage is ruled out.
- **ARIMA is significantly worse at h = 1**, by about 0.9% MAE.
  - The cause is FDS (1.024) and JJSF (1.022). AutoARIMA picks AR/MA terms in 2016–2021 that capture the mean reversion found in the EDA (§5), but that pattern did not persist.
  - On XOM and HAE, ARIMA selects a (near-)random walk, so its ratio is ≈ 1.
- **Drift helps NVDA** (0.967 at h20), because NVDA's 2016–2021 uptrend continued. It hurts FDS (1.018 at h20). The two cancel in the geometric mean. That is exactly why the spec requires per-stock tables next to the aggregate.

![Relative MAE and CRPS by horizon](figures/03_relative_skill_by_horizon.png)

## 2. Absolute accuracy

Mean across stocks, in log %:

| model | MAE h1 | MAE h5 | MAE h20 | bias h20 |
|---|---|---|---|---|
| naive | 1.57 | 3.73 | 7.45 | −0.89 |
| drift | 1.57 | 3.72 | 7.40 | +0.40 |
| arima | 1.58 | 3.73 | 7.42 | +0.07 |

- A typical 1-day miss is about 1.6% and a 20-day miss about 7.4%.
- Naive's negative bias means it under-forecasts. 2022–2026 was mostly an up market for this basket, and naive assumes no change.

## 3. Uncertainty: decent at 95%, too wide in the middle, light lower tail

![Coverage vs nominal](figures/03_coverage.png)
![Reliability](figures/03_reliability.png)

Coverage, mean of 5 stocks, all horizons (nominal values in brackets):

| model | 50% | 80% | 90% | 95% | below q0.025 [2.5%] | above q0.975 [2.5%] |
|---|---|---|---|---|---|---|
| naive | 0.56 | 0.83 | 0.91 | 0.94 | 3.0% | 2.7% |
| drift | 0.56 | 0.83 | 0.91 | 0.94 | 3.4% | 2.4% |
| arima | 0.54 | 0.81 | 0.89 | 0.93 | 4.0% | 2.8% |

- **The central intervals are too wide and the extreme tails too thin.** The Gaussian-in-log-space intervals over-cover at 50% and 80% but are about right at 95%.
  - The reliability curve is S-shaped: too few actuals fall below q0.25 and too many below q0.75.
  - This is the heavy-tail signature from the EDA (§4): most days are calmer than a normal distribution with that variance, and a few are far wilder.
- **There are more lower-tail misses than nominal.** FDS is the extreme case: 5.5% of actuals fall below the naive q0.025, against 2.5% nominal.
  - These are sharp drops after earnings that a normal distribution does not anticipate.
  - XOM goes the other way: its 95% intervals are too wide (0.97), because its 2016–2021 volatility included the 2020 oil crash.
- **ARIMA's intervals are narrower but less well calibrated.** Its 95% coverage is 0.93, and its Winkler score is slightly worse than naive's. The narrowness is not justified.
- **Interval width grows like √h.** The 95% width goes from about 6–12% at h1 to 29–55% at h20, and NVDA has the widest.

![95% width by horizon](figures/03_width95_by_horizon.png)
![Fan charts](figures/03_fan_charts.png)

## 4. By period

![Relative skill by year](figures/03_relative_skill_by_year.png)

- Drift and ARIMA beat naive slightly (about 1–3%) in 2023–2024, when the 2016–2021 trends happened to continue.
- They lose in 2022, 2025 and 2026.
- No baseline wins consistently, so there is no regime-independent edge.

## 5. What this means for the main models

- **The bar is the random walk.** A model needs a relative MAE or CRPS interval entirely below 1 to count as beating it.
- **There is room on uncertainty, even with no point skill.** Heavier tails, and volatility that adapts to recent conditions (the clustering seen in EDA §4), could improve CRPS, tail exceedance and Winkler scores while relative MAE stays at about 1. The quantile models (TimesFM, Kronos, XGBoost, N-HiTS) can learn this; the Gaussian baselines cannot.
- **Watch h = 1 on mean-reverting stocks.** ARIMA shows that fitting in-sample autocorrelation is a trap there.

## 6. Reproducibility across machines

These baselines were first run on an M4 MacBook Air (M5) and re-run from the same snapshot and code on the Linux PC that runs the GPU models from M7 on. **The Linux PC is the canonical machine:** every model, baselines included, is run and timed there, so costs are comparable (spec §6). The numbers above are from that machine.

- **Naive and drift are identical** on both machines, down to the last printed digit.
- **ARIMA differs on one stock, HAE, in the third decimal** (per-stock relative MAE). This shifts some aggregate ARIMA figures by 0.001 (e.g. the h1 interval moved from [1.005, 1.014] to [1.004, 1.013]).
- **Why:** AutoARIMA selects its orders by comparing information criteria across candidate models. When two candidates score almost the same, floating-point differences between platforms (CPU architecture, BLAS library) can tip the choice, and a different order gives slightly different forecasts.
- **No conclusion changes.** Forecasts are therefore reproducible bit-for-bit only on the same platform. Results from different machines should not be mixed in one comparison.
