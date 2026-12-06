# V1 Experiment Specification

The frozen protocol for the V1 experiment (Decision #12). It is committed
**before** any main modeling, so that results cannot shape the rules they are
judged by. Changes after modeling starts must be recorded in the changelog at
the bottom, with the reason.

## 1. Question

> How well can different modern forecasting approaches predict stock prices
> using historical OHLC information, and how do their accuracy and
> uncertainty change across 1-, 5-, and 20-trading-session horizons?

## 2. Data

| Item | Value |
|---|---|
| Assets | NVDA, FDS, XOM, HAE, JJSF |
| Source | Yahoo Finance via `yfinance` 1.7.0 |
| Snapshot | `bars_20160101_20261002.parquet`, sha256 `80e8a054424d868cfd4c6ae291948f63a9ccc309aac0ca4707f256346e01b4e3` (see `DATA.md`) |
| Range | 2016-01-04 → 2026-10-02, 2,703 NYSE sessions per stock |
| Target | `close` (split-adjusted) |
| V1 inputs | Historical `open`, `high`, `low`, `close` only. No volume, no future covariates. |

All runs read the frozen snapshot file, never the live database, because
Yahoo back-adjusts history (`EDA_FINDINGS.md` §3). Every run records the
snapshot hash.

## 3. Walk-forward design

*Decision #9, amended by M3: forecasts are made daily; refitting stays on a
block schedule.*

| Item | Value |
|---|---|
| Initial training | 2016-01-04 → 2021-12-31 (1,511 sessions) |
| Evaluation targets | 2022-01-03 → 2026-10-02 (1,192 sessions) |
| Forecast origins | **Every session** from 2021-12-31 to 2026-09-03: **1,173 origins per stock** |
| Forecast | Full trajectory `t+1 … t+20` at every origin |
| Origin set | The same 1,173 origins for every horizon, model, and stock (every origin's `t+20` is ≤ 2026-10-02) |
| Window | Expanding: history always starts 2016-01-04 |
| Size | 1,173 × 5 stocks × 20 horizons = 117,300 forecasts per model per input version |

**Timing convention:** a forecast at origin `t` is made after the close of
session `t`. It may use every row with `session_date ≤ t`, and nothing after.

### Refit schedule

Between refits, a model keeps its parameters/weights fixed but receives the
latest history up to each origin as input (context).

| Model | Training | Refit at | Refits per stock |
|---|---|---|---|
| Naive | none | recomputed at every origin | — |
| Drift | slope from history | recomputed at every origin | — |
| ARIMA (AutoARIMA) | order + parameters | every 20 origins (2021-12-31, 2022-01-31, …, 2026-08-18) | 59 |
| TimesFM-3 | frozen, zero-shot | never | 0 |
| Kronos zero-shot | frozen | never | 0 |
| Kronos fine-tuned | fine-tune from pretrained weights | every 240 origins: 2021-12-31, 2022-12-14, 2023-11-29, 2024-11-12, 2025-10-29 | 5 |
| XGBoost | from scratch | every 20 origins | 59 |
| N-HiTS | from scratch (random init) | every 240 origins (same dates as Kronos fine-tuned) | 5 |

A model refit at origin `r` trains only on rows with `session_date ≤ r`.

### Hyperparameters and model selection

- Hyperparameters, context lengths, architectures, and feature sets are
  chosen **using data ≤ 2021-12-31 only**, for example with an inner
  walk-forward that validates on 2020-07-01 → 2021-12-31. They are then
  **frozen** for the whole evaluation period.
- Any scaler or normalization statistic is fit on each refit's training
  window only.
- Each model gets one configuration per input version. Picking the best of
  several configurations by their 2022–2026 results is not allowed; that
  would be tuning on the test set.
- **Zero-shot foundation models** (TimesFM-3, Kronos zero-shot) are not tuned
  at all. Their configuration is fixed in advance, without looking at any
  data:
  - The pinned checkpoint, with the inference settings the authors use in
    their own published evaluation.
  - Context: all history up to the origin. It is cut to the most recent
    rows only where it exceeds the model's documented maximum context.
  - The input representation chosen on modeling grounds and stated before
    the run.
  - Any input or library setting that deviates from the authors' defaults
    is recorded with its reason.
- **TimesFM-3 (V1), fixed 2026-12-06 before any run:**
  - Checkpoint `google/timesfm-3.0-pytorch` at revision `297aa8f8`, with the
    `timesfm` 3.0.2 library.
  - Input: the **close only**, as one series, in **log price**. This is the
    same information the baselines use, so the comparison isolates the
    model. Log price also keeps variance stable across NVDA's ~290-fold
    price rise ($0.81 → $233.95 over the snapshot). Open/high/low as covariates would add mostly the intraday
    range; that variant is left for a separately named model, declared
    before it is run.
  - Context: the full expanding history, 1,511 → 2,683 sessions. This is
    below the model's 15,360 maximum, so nothing is cut.
  - Settings from the authors' benchmark evaluator: symmetric averaging on
    (the series and its negation are forecast and averaged), no
    z-normalisation.
  - Deviations:
    - **No clamping to non-negative values.** Log prices can be negative:
      NVDA's split-adjusted 2016 close is below $1.
    - **The library's quantile sorting is off.** The runner sorts the
      quantiles and counts crossings, as for every other model.
- **Kronos zero-shot (V1), fixed 2026-12-06 before any run on real data:**
  - Code: the authors' inference code, vendored unmodified at commit
    `67b630e6` (Kronos is not a package). Checkpoint
    `NeoQuasar/Kronos-small` at revision `901c26c1`, tokenizer
    `NeoQuasar/Kronos-Tokenizer-base` at revision `0e011738`.
  - **Kronos-small, not Kronos-base.** Kronos has no KV cache, so every
    sampling step reruns the whole context for every path. Benchmarked on
    synthetic data on the RTX 4080 SUPER, a full backtest with this
    configuration takes ~15 h for small and ~49 h for base, and the
    fine-tuned model (M9) costs the same again. The paper shows base adding
    little over small: average price-forecasting IC 0.0431 vs 0.0435
    (Table 14), investment information ratio 1.42 vs 1.52 (Table 10). M9
    fine-tunes the same checkpoint.
  - Input: **open/high/low/close as raw prices**, the V1 information set.
    Volume and amount are zero-filled, the official path for data without
    volume; the paper evaluates crypto and forex this way. The predictor
    z-scores each column over the context and clips at ±5, so the
    split-adjustment factor cancels out (§7).
  - Context: the **last 512 sessions** (the documented maximum), by the rule
    above.
  - Future dates (Kronos's calendar features) come from the published XNYS
    schedule, never from the data. The calendar includes closures that were
    announced only shortly before, e.g. 2025-01-09; that is schedule
    information, not price information.
  - Sampling: **temperature 1, no top-k or top-p truncation, 200 paths per
    origin**. Each path is drawn as its own batch row, because the official
    predictor averages its samples into one path. The seed is derived from
    the context (sha256), so a forecast is reproducible and identical after
    a resumed run. Full fp32 precision.
  - Deviations from the paper's price-forecasting settings (Table 6:
    T = 0.6, top-p 0.9, N = 10 averaged; Table 8: daily lookback 40):
    - **T = 1, top-p = 1.** §4 evaluates each model's own predictive
      distribution. A lower temperature sharpens it and top-p cuts its
      tails; the paper tuned both for a point metric (IC).
    - **N = 200.** Ten samples cannot give 2.5% / 97.5% quantiles. N only
      sets Monte-Carlo precision. Under a Gaussian approximation, quantile
      noise inflates the 9-level CRPS by about 2.3% at N = 100 and 1.2% at
      N = 200, a handicap for Kronos that results must state.
    - **Context 512, not 40.** The paper's lookback is a task setting; this
      protocol gives every foundation model all history up to its maximum.

## 4. Forecast output (every model)

At every origin, every model emits, for each horizon `h = 1 … 20`:

- **9 quantiles** of `close(t+h)` at levels
  `τ ∈ {0.025, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.975}`. These give
  central **50 / 80 / 90 / 95 %** prediction intervals.
- **Point forecast = the median** (`τ = 0.5`) for every model. The median is
  the optimal point forecast under absolute error, which matches the headline
  metric.

All of it is stored in the `forecasts` table: `point` plus `quantiles` (JSONB).

- **Native uncertainty only.** Each model's own quantiles are evaluated as-is.
  Comparing how good each model's own uncertainty is, is part of the
  question. Conformal recalibration is a possible later experiment.
- **Sources of quantiles:**
  - Naive, drift, ARIMA: their analytic (Gaussian) intervals.
  - TimesFM: its quantile head (deciles 0.1 … 0.9), mapped to the 9 levels
    as described below.
  - Kronos: empirical quantiles of its sampled trajectories (rule below).
  - XGBoost: quantile regression.
  - N-HiTS: multi-quantile loss.
- **Quantile crossing:** quantiles must be non-decreasing in `τ`. Crossed
  outputs are sorted, and the count is logged per run.
- **Models whose native levels differ from the 9 levels** (e.g. TimesFM-3,
  whose head emits fixed deciles) are mapped with one rule, the same for
  every such model:
  - Work in log price, `ln q̂_τ`, so every mapped quantile stays a positive
    price.
  - Native levels are kept unchanged.
  - Between native levels, interpolate linearly in the normal score
    `Φ⁻¹(τ)`. Beyond the outermost native level on each side, extrapolate
    with the slope of the outermost segment on that side (e.g. 0.1–0.2 for
    the lower tail).
  - If the native quantiles are Gaussian, the rule reproduces Gaussian
    quantiles exactly. It keeps the model's own asymmetry. It adds no
    parameter.
  - Levels outside the native range are not the model's own: for TimesFM-3
    the 95% interval, the tail exceedances, and 4 of the 9 CRPS levels partly
    reflect this rule. Results say so, and its 80% interval (0.1 / 0.9) is
    the cleanest read of its calibration.
  - The native quantiles are stored too, in the same `quantiles` map, with
    the native levels recorded in the run's config. Changing the rule later
    therefore never requires re-running the model.
  - Crossings are counted on the native output, before the mapping.
- **Sample-based models** (Kronos) are summarised with one rule, applied by
  the runner:
  - At each horizon, the 9 levels are the empirical quantiles of the sampled
    prices (numpy's default `linear` method, Hyndman–Fan type 7). They
    cannot cross. Kronos decodes discrete tokens, so its samples repeat
    values and neighbouring quantiles can tie.
  - The sampled paths are stored (Parquet, one file per stock and chunk of
    origins, logged to MLflow). Other summaries, e.g. an exact sample CRPS,
    can be computed later without re-running.
  - A sampled price ≤ 0 is kept and counted per run. The derived quantiles
    must be positive, because the metrics take logs.

## 5. Metrics

**Notation:** `P_t` is the close at the origin, `y` the actual `close(t+h)`,
`ŷ` the point forecast, and `q̂_τ` the forecast quantiles. Errors are measured
in **log space ×100**, so they are scale-free and roughly percentages:

```text
e      = 100 · ln(ŷ / y)          point error      (≈ % error; >0 = over-forecast)
z      = 100 · ln(y / P_t)        realized h-session log return
q_τ    = 100 · ln(q̂_τ / P_t)      forecast quantile in the same space
```

Log space is used because dollar errors are not comparable across stocks or
time (`EDA_FINDINGS.md` §8). Quantiles survive the transform because `ln` is
monotonic.

### 5.1 Point accuracy (Decision #10)

Computed per model × stock × horizon:

| Metric | Definition | Role |
|---|---|---|
| **Relative MAE** | `MAE_log(model) / MAE_log(naive)` on the same origins | **Headline.** < 1 means it beats the random walk |
| MAE_log | mean of `\|e\|` | ≈ mean absolute % error |
| RMSE_log | √ mean of `e²` | Penalizes large misses |
| Bias | mean of `e` | Systematic over/under-forecasting |
| MAE $, RMSE $ | in price units | Per-stock interpretability only. **Never aggregated across stocks.** |

### 5.2 Probabilistic quality (Decision #11)

Computed per model × stock × horizon:

| Metric | Definition | Role |
|---|---|---|
| **Relative CRPS** | `CRPS(model) / CRPS(naive)` | **Headline.** Overall distribution quality |
| CRPS | `(2/9) · Σ_τ pinball_τ`, where `pinball_τ = (1{z < q_τ} − τ)(q_τ − z)`, averaged over origins | Quantile approximation of CRPS |
| Coverage | share of `z` inside each central interval (50/80/90/95%) | Calibration; ideal = nominal level |
| Tail exceedance | share below `q_0.025` and above `q_0.975` (ideal 2.5% each) | Tail calibration and asymmetry (heavy tails, §4 of EDA) |
| Width | mean `q_hi − q_lo` for the 80% and 95% intervals | Sharpness, judged together with coverage |
| Winkler score | `(u − l) + (2/α)(l − z)·1{z<l} + (2/α)(z − u)·1{z>u}` at 80% and 95% | Combines width with a penalty for misses |
| Reliability | share of `z ≤ q_τ` for each `τ` | Calibration diagram |

### 5.3 Aggregation and reporting

- **Horizons:** report `t+1`, `t+5`, `t+20`, plus the average over all
  `h = 1 … 20`.
- **Across stocks:** use the geometric mean of the per-stock relative
  MAE/CRPS, so each stock counts equally. Ratios are averaged geometrically,
  so a 2× win and a 2× loss cancel out.
- **Uncertainty of the metrics:** a paired moving-block bootstrap over origin
  dates.
  - Block length is 20 sessions, because errors from overlapping
    trajectories are correlated.
  - 1,000 replicates.
  - The same resampled dates are used for every model and stock, which keeps
    comparisons paired and preserves correlation across stocks.
  - Report 95% intervals. A model "beats naive" at a horizon only if the
    upper end of its relative-MAE interval is below 1.
- **By period:** report results per calendar year too, so performance that
  depends on the market regime is visible.
- **Standard figures:**
  - relative MAE vs horizon
  - coverage vs nominal level
  - 95% width vs horizon
  - reliability diagram

## 6. Fair-comparison checklist

Every model, for each input version:

- [ ] same snapshot (hash checked at run start)
- [ ] same 1,173 origins per stock, same 20 horizons, same target
- [ ] same information set (V1: OHLC history ≤ origin)
- [ ] point forecast = median; 9 quantiles stored
- [ ] hyperparameters frozen using data ≤ 2021-12-31
- [ ] refit schedule as in §3
- [ ] scored by the same metrics code against the same naive run
- [ ] wall-clock time and hardware recorded (cost is part of the comparison)

## 7. Leakage review

| Risk | Mitigation |
|---|---|
| Model sees rows after the origin | The walk-forward splitter passes only `session_date ≤ t`, and the scorer alone receives the future. Unit tests assert this. |
| Training data after the refit date | A refit at `r` gets rows ≤ `r` only. Tested. |
| Tuning on the test period | Hyperparameters frozen with data ≤ 2021-12-31 (§3). |
| Scalers or normalization fit on future data | Fit within each refit's training window only. |
| History revised after the fact | Frozen snapshot plus hash. |
| **Split adjustment uses later knowledge.** Pre-2024 NVDA prices are divided by the 2024 split ratio, which wasn't known then. | Only affects the price *level*, not returns. Mitigation: features must be scale-invariant (returns or ratios, never the raw price level), and metrics are in log space. Known and accepted. |
| **Foundation-model pretraining overlaps the test period.** TimesFM-3 and Kronos may have seen 2022–2026 prices of these stocks during pretraining (memorization, not forecasting). | Record each model's documented pretraining data and cutoff in the results. Where a cutoff falls inside 2022–2026, also report results before and after it. Treat as a known threat to validity. |
| EDA looked at the evaluation period | Only for the price-scale analysis that informed the *metric* choice. Nothing model-related (documented in `EDA_FINDINGS.md`). |
| Data available after the close | Forecasts are made after the close of `t`; using `close(t)` is legitimate. |

**Documented pretraining data** (sources checked 2026-12-06):

- **TimesFM-3.** The model card lists the pretraining data:
  - GiftEvalPretrain, minus its fev-bench overlap. None of its 154 subsets
    is a stock-price dataset. The finance-adjacent ones are bitcoin,
    FRED-MD macro series, and the anonymous M1/M3 competition series.
  - Wikipedia pageviews up to Nov 2023.
  - Google Trends up to the end of 2022.
  - Unspecified synthetic and augmented data.

  No equity prices are documented. The latest documented cutoff is Nov 2023,
  so the per-year results (§5.3) give the required before/after view: target
  years 2024–2026 come after every documented cutoff. The blog post's
  "more than 1 trillion time points" is not broken down further, so the
  unspecified augmented data remains a residual risk.
- **Kronos.** The paper (arXiv 2508.02739 v1, appendix "Forecasting Task
  Setup") says the pre-training data "extends up to June 2024" and the test
  period begins in July 2024. The authors' answers in the GitHub issues
  ([#14](https://github.com/shiyu-coder/Kronos/issues/14),
  [#40](https://github.com/shiyu-coder/Kronos/issues/40),
  [#117](https://github.com/shiyu-coder/Kronos/issues/117),
  [#204](https://github.com/shiyu-coder/Kronos/issues/204)) give training
  data up to Feb 2024 and validation in Mar–May 2024. The data includes
  Nasdaq (8,725 assets) and NYSE (7,073 assets) daily bars from 2000 (paper
  Table 13). Ticker lists are not published
  ([#265](https://github.com/shiyu-coder/Kronos/issues/265), unanswered), but
  the paper's own examples forecast NVDA (Figure 17), so these five stocks
  are assumed to be in it.
  - **Kronos's headline results use only origins on or after 2024-07-01**,
    so the origin and all 20 targets come after both cutoff statements.
    Every model is scored against naive on the same origins
    (`report --origins-from 2024-07-01`). Full-period results are reported
    too, marked as overlapping the pretraining data.
  - Whether the released weights were pretrained with the per-window
    normalization that included the forecast window
    ([#307](https://github.com/shiyu-coder/Kronos/issues/307), unanswered)
    affects model quality, not this evaluation: at inference the
    normalization uses the context only, and the context holds only rows up
    to the origin.

## 8. Run record

Each run stores:
- model name and version
- input version
- config / hyperparameters
- snapshot hash
- code version (git SHA)
- refit dates
- crossed-quantile count
- wall-clock time and hardware (CPU model; for GPU models also the GPU, CUDA and torch versions)

This lives in the database for now, and in MLflow from M6.

## Changelog

| Date | Change | Reason |
|---|---|---|
| 2026-12-05 | Initial specification | M3 decisions #10–#12 |
| 2026-12-05 | Clarified §4: naive, drift, and ARIMA model the **log** close (statsforecast), so their Gaussian intervals are log-normal in price space and the naive median is exactly `P_t`. No change to protocol. | In price space a variance estimated over 2016–2026 mixes very different price levels (e.g. NVDA), making intervals meaningless. |
| 2026-12-06 | Clarified §5.3 as implemented in M5, with no change to the protocol: **(1)** "averaged over h = 1 … 20" means a metric's mean over all 20 horizons per origin, then over origins. **(2)** Bootstrap blocks start uniformly in `[0, n − 20]` (non-circular) and are concatenated and truncated to `n` origins. **(3)** "Per calendar year" means the year of the **target** date, so 2022–2026 are all clean years. | The spec did not pin these details down. |
| 2026-12-06 | M7, before any TimesFM-3 run: **(1)** §3 fixes the configuration of zero-shot foundation models in advance (no tuning) and records the TimesFM-3 V1 configuration. **(2)** §4 adds one rule for models whose native quantile levels differ from the 9 levels, and states that native quantiles are stored. **(3)** §7 records TimesFM-3's documented pretraining data. **(4)** §8 hardware includes the GPU for GPU models. | TimesFM-3's quantile head emits fixed deciles (0.1 … 0.9), so 0.025 / 0.05 / 0.95 / 0.975 do not exist natively and 0.25 / 0.75 are not native; the protocol must say how they are produced before results exist. Kronos zero-shot (M8) faces the same configuration question, so the rule is written once. |
| 2026-12-06 | M8, before any Kronos run on real data: **(1)** §3 records the Kronos zero-shot V1 configuration (Kronos-small, OHLC, 512-session context, T = 1 / top-p = 1, 200 paths, XNYS dates) and its deviations from the paper. **(2)** §4 adds the rule for sample-based models: empirical quantiles, stored paths, non-positive samples counted. **(3)** §7 records Kronos's pretraining data and makes origins on or after 2024-07-01 its headline period, with every model scored on the same origins. | Kronos returns sampled paths, not quantiles, and its pretraining overlaps 2022–mid-2024 for US stocks. The checkpoint, sample count and context were chosen from a cost benchmark on synthetic data and the paper's own numbers, before any Kronos forecast of these stocks existed. |
