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
| Naive, volatility-scaled (`naive-vol60`) | none | recomputed at every origin | — |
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
  - Context: the lookback the authors use for daily data in their own
    published forecasting evaluation. Where they publish none, all history
    up to the origin, cut to the most recent rows only where it exceeds the
    model's documented maximum context. A documented maximum is a capacity
    limit, not a recommended setting.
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
  - Context: the full expanding history, 1,511 → 2,683 sessions. The
    authors' benchmark runners pass all available history and cut only
    above the model's 15,360 maximum (GIFT-Eval `evaluate_all_gift.py` and
    the fev-bench notebook in `google-research/timesfm` at commit
    `918df02c`); they publish no daily lookback. Our history is below the
    maximum, so nothing is cut.
  - Settings from the authors' benchmark evaluator: symmetric averaging on
    (the series and its negation are forecast and averaged), no
    z-normalisation.
  - Deviations:
    - **No clamping to non-negative values.** Log prices can be negative:
      NVDA's split-adjusted 2016 close is below $1.
    - **The library's quantile sorting is off.** The runner sorts the
      quantiles and counts crossings, as for every other model.
- **Kronos zero-shot (V1), fixed 2026-12-06; amended the same day after the
  first configuration failed at run time (changelog, "M8 amendment"):**
  - Code: the authors' inference code, vendored unmodified at commit
    `67b630e6` (Kronos is not a package). Checkpoint
    `NeoQuasar/Kronos-base` at revision `2b554741`, tokenizer
    `NeoQuasar/Kronos-Tokenizer-base` at revision `0e011738`.
  - **Kronos-base**, the largest released checkpoint (102.3M parameters;
    Kronos-large is not public). Kronos has no KV cache, so every sampling
    step reruns the whole context for every path; at the 40-session
    context below, a full backtest takes ~5 h on the RTX 4080 SUPER
    (synthetic-data benchmark). M9 fine-tunes the same checkpoint.
  - Input: **open/high/low/close as raw prices**, the V1 information set.
    Volume and amount are zero-filled, the official path for data without
    volume; the paper evaluates crypto and forex this way. The predictor
    z-scores each column over the context and clips at ±5, so the
    split-adjustment factor cancels out (§7).
  - Context: the **last 40 sessions**, the daily lookback of the paper's
    price-forecasting evaluation (Table 8), by the rule above. The
    authors use other daily lookbacks for other purposes: 90 in the
    investment simulation and the fine-tuning config, 400 in a demo script
    (`examples/prediction_cn_markets_day.py`). Neither is a forecasting
    evaluation, so neither applies. The paper's daily horizon is 12; ours
    is 20 (§2).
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
    T = 0.6, top-p 0.9, N = 10 averaged):
    - **T = 1, top-p = 1.** §4 evaluates each model's own predictive
      distribution. A lower temperature sharpens it and top-p cuts its
      tails; the paper tuned both for a point metric (IC).
    - **N = 200.** Ten samples cannot give 2.5% / 97.5% quantiles. N only
      sets Monte-Carlo precision. Under a Gaussian approximation, quantile
      noise inflates the 9-level CRPS by about 2.3% at N = 100 and 1.2% at
      N = 200, a handicap for Kronos that results must state.
- **Kronos fine-tuned (V1), fixed 2026-12-07 before any fine-tuning:**
  - Named `kronos-base-ft`. It starts from the zero-shot model's code,
    checkpoint and tokenizer (same revisions). **Inference is identical to
    Kronos zero-shot**: the last 40 sessions, T = 1, top-p = 1, 200 paths,
    XNYS dates, seed from the context. Fine-tuning is the only difference.
  - **One shared model per refit**, trained on all five stocks together:
    5 fine-tunes, at the refit dates above. Each starts **from the
    pretrained weights**, so refits never build on each other.
  - **Trained: every predictor parameter** (no LoRA). The tokenizer is
    frozen, so tokens mean what they mean in zero-shot.
  - **Training samples:** every 60-session window of a stock (40 context
    sessions + the next 20) whose last session is ≤ the refit date, with
    history from 2016-01-04. The inputs are the ones inference sees: OHLC,
    volume and amount zero-filled, calendar features from the sessions'
    dates.
  - **Normalization:** each window is z-scored with the mean and std of its
    40 context sessions only (the predictor's own formula), and clipped at
    ±5. The 20 following sessions use the same statistics.
  - **Loss:** the authors' loss (paper eq. 7–8: the mean cross-entropy of
    the coarse and the fine sub-token, the fine one conditioned on a
    sampled coarse one), counted **only at the 20 forecast positions**:
    each of sessions `t+1 … t+20` predicted from all earlier sessions of
    its window. This is the task inference performs. Context positions
    carry no loss.
  - **Optimization**, from the authors' `finetune/train_predictor.py`:
    - AdamW, β = 0.9 / 0.95, weight decay 0.1;
    - PyTorch's OneCycleLR over the total steps, `pct_start` 0.03,
      `div_factor` 10, other arguments at their defaults (so, as in the
      authors' runs, it also cycles AdamW's β1 between 0.85 and 0.95);
    - gradient-norm clip 3.0;
    - batches of 50 windows, drawn uniformly with replacement from the
      windows of all five stocks;
    - the checkpoint's dropout, active while training;
    - fp32, seed 0.
  - **Learning rate and number of steps**, chosen by an inner validation on
    data ≤ 2021-12-31:
    - Training windows end on or before 2020-06-30. Validation windows
      have all 20 forecast sessions in 2020-07-01 → 2021-12-31; their
      context may start earlier.
    - Grid: learning rate {1e-6, 1e-5, 4e-5} × total steps {500, 1000,
      2000, 4000}, 12 fine-tunes from the pretrained weights. The learning
      rates span the authors' two recipes (`finetune_csv/` 1e-6,
      `finetune/` 4e-5).
    - Criterion: the loss above over every validation window, with dropout
      off and a fixed seed for the sampled coarse sub-token. The lowest
      wins; ties at 4 decimals go to fewer steps, then the lower rate.
    - Reported alongside: the pretrained weights' validation loss (a
      reference, not a candidate), and the selected configuration
      retrained with seeds 1 and 2. If the seed spread is wider than the
      gap to the runner-up, the results say the selection is within
      noise. Neither changes the selection.
    - The selected values are recorded in the changelog before any refit
      is trained. Every refit then trains for exactly that many steps,
      with no validation and no early stopping.
  - Deviations from the authors' fine-tuning recipe:
    - **40 + 20 sessions instead of 90 + 10:** the inference setting
      above.
    - **Loss at forecast positions only** (theirs: every position).
      Context positions are normalized with statistics of their own
      window, the setting suspected of teaching the pull toward the mean
      (changelog, "M8 amendment"); §5.4 measures whether fine-tuning
      changes it.
    - **No tokenizer fine-tuning** (theirs: tokenizer first).
    - **Fixed steps instead of keeping the best epoch** by a validation
      loss, which at a refit would need validation data after the
      training data.
  - Each refit's weights are stored with their sha256; the training curve
    and timing are logged with the run. Training time counts in the cost
    (§6).
  - Fine-tuning cannot remove what the pretrained weights saw: the
    origins-from-2024-07-01 headline (§7) applies unchanged.

- **XGBoost (V1), fixed 2026-12-07 before any XGBoost training:**
  - Named `xgboost`: `xgboost` 3.4.1 (the CPU build), objective
    `reg:quantileerror` with the 9 levels in one booster (one set of trees
    per level), `hist` trees.
  - **One shared model per refit**, trained from scratch on all five
    stocks together, at the 59 refit dates of the table above. As for
    Kronos fine-tuned, pooling gives five times the training rows, and the
    scale-free inputs below make the stocks comparable. No ticker
    identifier: the V1 information is each stock's own OHLC history.
  - **Direct, one booster per horizon** `h = 1 … 20`, all with the same
    settings.
  - **Target:** the h-session log return scaled by recent volatility,
    `y = 100·ln(P_{t+h} / P_t) / (σ_t·√h)`, where `σ_t` is the sample std
    of the last 60 daily log returns ×100, ending at `t`. A forecast
    quantile `q` maps back to the price `P_t·exp(q·σ_t·√h / 100)`.
    - Returns are stationary and prices are not (`EDA_FINDINGS.md` §6).
      Volatility differs across the stocks (26–47% a year in training) and
      clusters in time (§4). Scaling puts every stock and horizon on one unit scale,
      so one quantile loss weighs them alike, and the trees learn how the
      distribution departs from a random walk at recent volatility, not
      each stock's volatility level.
  - **Features** (19), at origin `t`, from the last 61 sessions only
    (`σ = σ_t`):
    - the log return over 1, 2, 5, 10, 20 and 60 sessions, each
      ÷ `σ·√k`;
    - the std of daily log returns over 5 and 20 sessions ÷ `σ`, and `σ`
      itself;
    - the mean daily range `100·ln(high/low)` over 1, 5 and 20 sessions
      ÷ `σ`;
    - the overnight gap `100·ln(open_t / close_{t−1})` and the intraday
      move `100·ln(close_t / open_t)`, ÷ `σ`;
    - where the close sits in the day's range, `(close − low) / (high −
      low)` (0.5 if high = low);
    - the z-score of the close over 20 and 40 sessions (the 40-session one
      is §5.4's `z`);
    - the distance to the 60-session high and low,
      `100·ln(max high / close)` and `100·ln(close / min low)`, ÷ `σ`.

    All are returns or ratios, never a price level (§7). No calendar
    features: V1 is OHLC only. Window statistics are computed per window,
    so a forecast sees exactly the features training saw for that session.
  - **Training rows:** every session `t` of every stock from the 61st on
    (all features defined) with `t + h ≤` the refit date.
  - **Fixed settings:** learning rate 0.05, row subsample 0.8, column
    subsample per tree 0.8, other parameters at XGBoost's defaults, seed 0,
    a fixed number of rounds (no early stopping), 8 CPU threads.
  - **Maximum depth, minimum child weight and number of rounds**, chosen
    by an inner validation on data ≤ 2021-12-31, with the same split as
    Kronos fine-tuned:
    - Training rows have their target session on or before 2020-06-30.
      Validation rows are the origins whose 20 forecast sessions all fall
      in 2020-07-01 → 2021-12-31, the same origins for every horizon.
    - Grid: maximum depth {2, 3, 4, 6} × minimum child weight {10, 100} ×
      rounds {50, 100, 200, 400, 800}, 40 configurations. Each depth and
      weight pair is trained once per horizon with 800 rounds and scored
      after each round count, which equals training that many rounds.
    - Criterion: the §5.2 quantile CRPS of the scaled target, averaged over
      the validation rows and the 20 horizons. The lowest wins; ties at 4
      decimals go to fewer rounds, then shallower trees, then the larger
      minimum child weight.
    - Reported alongside: the CRPS of standard normal quantiles of the
      scaled target (a random walk with daily std `σ_t`; a reference, not
      a candidate), and the selected configuration retrained with seeds 1
      and 2. If the seed spread is wider than the gap to the runner-up,
      the results say the selection is within noise. Neither changes the
      selection.
    - The selected values are recorded in the changelog before any refit
      is trained.
  - Each refit's boosters are stored with their sha256; training time
    counts in the cost (§6).
  - The levels are fit separately, so quantiles can cross; the runner
    sorts and counts them (§4).

- **Naive, volatility-scaled (V1), fixed 2026-12-08 before any run:**
  - Named `naive-vol60`. A baseline (Decision #5), not a candidate model:
    it measures how much of a model's CRPS edge over naive comes from
    scaling its intervals to recent volatility alone.
  - **Median = `P_t`**, as for naive, so its point forecasts equal
    naive's and its relative MAE is 1 by construction. Only its
    distribution differs.
  - **Quantiles:** `P_t·exp(z_τ·σ_t·√h / 100)`, where `z_τ` is the
    standard normal quantile and `σ_t` is the sample std (n − 1) of the
    last 60 daily log returns ×100, ending at `t`. This is XGBoost's `σ_t`,
    and the Gaussian reference of its inner validation.
  - Naive's σ (statsforecast) is the root mean square of all daily log
    returns up to `t`. The main difference is the window. The other is
    that `σ_t` subtracts the window's mean return: over 60 sessions this
    makes it 0.3–0.6% smaller at the median, and up to 10% smaller in
    strong trends (NVDA). XGBoost's definition is kept, because this
    baseline is the reference for XGBoost.
  - Nothing is estimated or chosen on data: the window is XGBoost's. No
    variant (another window, exponential weighting, a heavy-tailed
    distribution) is run unless it is declared as a separately named
    model before its run.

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
  - Naive volatility-scaled: Gaussian with the last 60 sessions' volatility (§3).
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
    must be positive, because the metrics take logs. A non-positive
    quantile stops the run. No floor or repair rule exists, so a model
    whose quantiles reach zero cannot be scored as configured.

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

### 5.4 Secondary diagnostic: pull toward the recent mean

Defined before any Kronos-base forecast existed (changelog). It describes
behaviour; it never ranks or selects models, and the headline stays §5.1–5.3.

- For each origin `t`: `z_t = (close_t − mean) / std` of the close over the
  40 sessions ending at `t` (sample std). The window is fixed at 40 for
  every model; it is Kronos's V1 context.
- Predicted move `m̂(t,h) = log(median(t,h) / close_t)`; realized move
  `m(t,h) = log(close_{t+h} / close_t)`.
- Report per model, stock and `h ∈ {1, 5, 20}`: the OLS slope of `m̂` on
  `z_t` and of `m` on `z_t` (the realized slope is the benchmark, the same
  for every model), with the §5.3 block-bootstrap intervals, plus the
  Spearman correlation of `m̂` with `z_t`.
- Reading: a negative predicted slope is a pull toward the recent mean. It
  is an error only to the extent it differs from the realized slope; these
  stocks show some short-term mean reversion of their own
  (`EDA_FINDINGS.md` §5). M9 reports the same diagnostic, so zero-shot and
  fine-tuned Kronos can be compared on it.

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
| 2026-12-06 | **M8 amendment, after the first Kronos run failed.** **(1)** §3's zero-shot context rule becomes: the authors' published daily lookback from their forecasting evaluation, else all history up to the documented maximum. TimesFM-3 is unchanged: its authors' benchmark runners pass all history and publish no daily lookback (verified in their code). **(2)** Kronos's context becomes the last **40** sessions (paper Table 8), replacing 512. **(3)** The checkpoint becomes **Kronos-base** (revision `2b554741`), replacing Kronos-small; the model is named `kronos-base`. T = 1 / top-p = 1, 200 paths, OHLC input and XNYS dates are unchanged. The abandoned `kronos-small` run (backtest run 5, 300 NVDA origins, status `failed`) stays in the database. Its forecasts are never scored or reported. | Run 5 (Kronos-small, 512 sessions) stopped at NVDA origin 2023-04-11: the 2.5% quantile at h = 20 was ≤ 0, which the runner rejects because metrics take logs. A diagnostic looked only at forecast shapes, never at realized prices or scores. It showed that the failure was systematic. With 256–512-session contexts, Kronos pulls the price toward the context mean. Examples: NVDA's 20-day median at 0.5–0.66× the last close; XOM's at 0.70×; a 1-day median of 0.86–0.93× at 256–400 sessions. This held for every seed, for both sampling settings, and with real volume added. It did not happen on synthetic random walks. It is not a context-handling or numerical fault: 256–400-session contexts never reach the predictor's sliding window but are already biased at h = 1, and the inputs are finite and inside the ±5 clip. Synthetic trending series reproduce it in both checkpoints, without market data. In these tests the pull acted toward the context mean in z-score space. Its direction followed the sign of the last price's z-score within the context. Its size in price grew with the context's price range, so a long context on a trending stock turned it into a large move, with tails below zero. Why the model behaves this way is not established. With 40 sessions the forecasts are well-formed. The pull shrinks but is not removed. Mean reversion is not in itself an error, so §5.4 measures it against realized moves. The rule now follows the authors' evaluation setting instead of the capacity limit. Kronos-small had been chosen only because Kronos-base cost ~49 h at 512 sessions; at 40 sessions it costs ~5 h, so the largest released checkpoint is used. 40 was chosen from the paper, not from comparing contexts; no context was picked by its results. |
| 2026-12-06 | M8, before any Kronos-base run: §5.4 adds a secondary diagnostic, the slope of each model's predicted move on the last price's z-score over 40 sessions, next to the realized slope. | The amendment diagnostic found that Kronos pulls toward the context mean. Whether that helps or hurts is an empirical question, so its measurement is fixed before results exist. It ranks nothing. |
| 2026-12-07 | M9, before any fine-tuning or inner validation: §3 records the Kronos fine-tuned V1 configuration: one shared model per refit trained from the pretrained Kronos-base weights on all five stocks; predictor only, tokenizer frozen; 40 + 20-session windows normalized by their context, loss at the 20 forecast positions only; the authors' optimizer; learning rate and steps from a pre-registered 12-point inner-validation grid on data ≤ 2021-12-31; inference identical to Kronos zero-shot. | The authors' two fine-tuning pipelines disagree on normalization (#227 fixed in `finetune/`, still present in `finetune_csv/`) and on the learning rate (4e-5 vs 1e-6), and neither trains on the task inference performs. The objective is the one inference uses, and the grid spans both learning rates, so neither recipe is preferred by its results. |
| 2026-12-07 | **M9 inner validation, before any refit is trained.** The §3 rule selects **learning rate 1e-5, 500 steps** (`LEARNING_RATE` / `STEPS` in `models/kronos_ft.py`). Run at commit `edf7694` on snapshot `80e8a054`, with 1,072 training and 361 validation windows per stock; record in `data/reports/V1/kronos-ft-validation.json` and MLflow run `5ddb4cbe`. Validation loss: selected 2.2133; runner-up 1e-6 / 4,000 steps 2.2145 (gap 0.0011); seeds 1 and 2 retrained: 2.2148 and 2.2137 (spread 0.0015); pretrained weights 3.1558. | Applies the pre-registered rule unchanged. The seed spread is wider than the gap to the runner-up, so the choice between the two best configurations is within noise; they reach the same loss, about 0.94 below the pretrained weights. The selection sits at the grid's edge (fewest steps). At 1e-5 the validation loss rises from 1,000 steps on, and at 4e-5 from the first point, while the training loss keeps falling: longer training overfits. The grid is not extended after seeing these results. |
| 2026-12-07 | M10, before any XGBoost training: §3 records the XGBoost V1 configuration: one shared model per refit, trained from scratch on all five stocks; one multi-quantile booster per horizon; the target is the h-session log return ÷ (60-session volatility · √h); 19 scale-free OHLC features from the last 61 sessions; the tree settings from a pre-registered 40-point inner-validation grid on data ≤ 2021-12-31, with the same split as Kronos fine-tuned. | Decision #8 left the features, target representation, training scope and procedure to the experiment design, and §4 named only "quantile regression". These are fixed before any XGBoost fit exists. Before writing them, one timing probe trained boosters on the inner training rows only (no validation score was computed): 3–8 s for 800 rounds, identical results at 1, 8 and 28 threads, and the first k rounds of a longer fit equal a k-round fit. That set the grid's size and the round-truncation shortcut. |
| 2026-12-07 | **M10 XGBoost inner validation, before any refit is trained.** The §3 rule selects **maximum depth 2, minimum child weight 100, 100 rounds** (`MAX_DEPTH` / `MIN_CHILD_WEIGHT` / `ROUNDS` in `models/xgb.py`). Run at commit `2102e66` on snapshot `80e8a054` with xgboost 3.4.1, in 260 s, with 1,070 (h = 1) to 1,051 (h = 20) training rows and 361 validation origins per stock; record in `data/reports/V1/xgboost-validation.json` and MLflow run `96c338c3`. Validation CRPS (scaled target): selected 0.4030; runner-up depth 2 / weight 10 / 100 rounds 0.4032 (gap 0.0002); seeds 1 and 2 retrained: spread 0.00003; Gaussian reference 0.4071; worst grid entry (depth 6, 800 rounds) 0.4466. | Applies the pre-registered rule unchanged. The seed spread is smaller than the gap to the runner-up, so seeds do not explain the choice, but the top entries differ by under 0.1%. The selection beats the Gaussian reference by about 1% at every one of the 20 horizons. It sits at the grid's simplest corner (the shallowest depth and the larger minimum child weight); at every depth the score worsens beyond 100 rounds, and deeper trees are worse at every round count, so more capacity overfits. The grid is not extended after seeing these results. |
| 2026-12-08 | M10, before any `naive-vol60` run: §3 adds a baseline, naive with Gaussian intervals scaled by the std of the last 60 daily log returns instead of all history. Its median is the last close, so only its distribution differs from naive. It has no parameters; the window is XGBoost's `σ_t`. | XGBoost's and TimesFM-3's CRPS edges over naive may come mostly from sizing intervals to recent volatility. This baseline measures that part. It is added **after XGBoost's backtest results were seen**, as a reference for reading them; no `naive-vol60` backtest result has been seen. Its inner-validation counterpart was: the Gaussian reference, CRPS 0.4071 on the scaled target vs XGBoost's 0.4030. It changes no other model and no selection. |
