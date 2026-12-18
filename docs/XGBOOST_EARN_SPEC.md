# XGBoost with the Earnings Treatment: Specification

One new model, `xgboost-earn`: XGBoost V3 (`V3_EXPERIMENT_SPEC.md` §3,
`models/xgb.py`) with two changes taken from the `cc60-earn` baseline
(`VOL_BASELINES_SPEC.md` §3.1, §3.2.1, `models/vol_baselines.py`):
- its target is scaled by `cc60-earn`'s volatility, with earnings
  sessions removed;
- it is told the expected earnings jump in the forecast window, computed
  as `cc60-earn` computes it, from past events only.

Everything else stays as XGBoost V3. This file is written before any code
or run of the model. Later changes go in the changelog at the bottom, with
the reason.

**Status: decided.** The user confirmed the recommended option for each
decision in §8 on 2026-12-17. Coded in `models/xgb_earn.py`; nothing has
been run on 2022+ data. The counts in this file come from data up to
2021-12-31 only (§9).

**Caveat: the idea was chosen after seeing 2022+ results.**
- `cc60-earn` is the best model so far: against `naive-vol60` its CRPS is
  0.972 \* over h1–20, against XGBoost V3 0.982 \*, and in windows that
  hold a release 0.811 \* at h1 (`VOL_BASELINES_RESULTS.md` §2–4).
- `combo-3`, the average of XGBoost V3, TimesFM-3 and `cc60-earn`, is
  0.989 \* against `cc60-earn` at h1 outside release windows, but 11% worse
  inside them (`COMBINATION_RESULTS.md` §2). So XGBoost adds something on
  ordinary days, and `cc60-earn` wins around releases.
- This model was designed to keep both. It is chosen on the backtest's
  results, so a good result is not a clean out-of-sample test of the idea.
  The decisive test is the paired comparison against `cc60-earn` (§5),
  which the selection helps as much as it helps this model.
- To limit this, nothing is fitted or chosen on 2022+ data. The tree
  settings are V1's, and every `cc60-earn` quantity is as its spec fixed
  it before its run. A variant is a separately named model, declared before
  its run.

## 1. Question

> Does XGBoost beat `cc60-earn` once it is given `cc60-earn`'s treatment of
> earnings?

- XGBoost V3 learns the earnings effect only from two timing features
  (`earn_since`, `earn_next`). In release windows it is 1.171 against
  `cc60-earn` at h1 (`COMBINATION_RESULTS.md` §2). It does not know how
  large a stock's earnings moves are, and its scale `σ_t` keeps the last
  release's move for 60 sessions.
- `cc60-earn` knows both, but it has a fixed Gaussian shape and no other
  information.
- If the trees start from `cc60-earn`'s scale, they only need to learn what
  `cc60-earn` misses.

## 2. Inputs

Everything in `V1_EXPERIMENT_SPEC.md` §2–§8 and `V3_EXPERIMENT_SPEC.md` §2
applies unless this file says otherwise.

- **Input version: V3.** No new data. The model reads the same columns as
  XGBoost V3. The new quantities use the close and `earn_since` and
  `earn_next`, as `cc60-earn` does.
- Same snapshots and hashes as V3: bars `80e8a054…`, market `0c9dae90…`,
  earnings `2c7d9823…`.
- Same walk-forward as V1: 1,173 daily origins per stock from 2021-12-31,
  horizons 1–20, expanding history from 2016-01-04, 9 quantiles.

**Notation**, as in `VOL_BASELINES_SPEC.md` §2. All returns are daily log
returns ×100; `r_i` is the close-to-close return of session `i`. Earnings
sessions are the history rows with `earn_since = 0`; normal sessions are all
others. At origin `t`:
- `σ_t`: the sample std of the last 60 `r_i` (all sessions). This is
  XGBoost V3's scale and `naive-vol60`'s.
- `σᶜ_t`: the sample std (n − 1) of the last 60 **normal** `r_i` up to `t`.
  This is `cc60-earn`'s normal volatility.
- `m_t`: the mean of `r_i²` over every earnings session in the history up to
  `t` (from 2016, no mean subtracted). This is `cc60-earn`'s jump variance.
- `w_{t,h}`: the probability that the window `t+1 … t+h` holds the next
  release, from V3's estimate `earn_next` and the stock's past estimate
  errors (`VOL_BASELINES_SPEC.md` §3.1, `release_probabilities`).
- `V_{t,h} = h·σᶜ_t² + w_{t,h}·(m_t − σᶜ_t²)`: the variance of
  `cc60-earn`'s `h`-session mixture. With probability `w` the window has
  `h − 1` normal sessions and the release, otherwise `h` normal sessions.

## 3. Model

### 3.1 What stays as XGBoost V3

- Pooled over the five stocks, refit from scratch every 20 origins
  (59 refits), on every row whose target `t+h` is on or before the refit
  date.
- Direct and multi-output: one booster per horizon, each giving the 9
  quantiles with `reg:quantileerror`.
- Tree settings from V1's inner validation, not selected again: maximum
  depth 2, minimum child weight 100, 100 rounds, learning rate 0.05,
  subsample 0.8, column sample 0.8, seed 0.
- V3's 32 features, unchanged: the 19 OHLC features, 3 volume, 8 market
  and 2 earnings-timing features. They stay divided by `σ_t` where V3
  divides them by `σ_t`, and the `scale` feature stays `σ_t` (§8, D3).
- The median is the trees' own, as in V3.

### 3.2 The target scale: today and the change

**Today** (`xgb.examples`, `xgb.scale`, `XGBoostForecaster.predict`):
- target `y = 100·ln(P_{t+h} / P_t) / (σ_t·√h)`;
- a quantile `q` maps back to `P_t·exp(q·σ_t·√h / 100)`;
- `σ_t` also enters as the `scale` feature, divides 15 of the OHLC
  features and is compared with VIX in `vix_stock`. Its 60-session window holds the last release's move for about
  60 sessions after it, and usually drops it just before the next one
  (`VOL_BASELINES_SPEC.md` §1).

**The change** (§8, D1):
- target `y = 100·ln(P_{t+h} / P_t) / √V_{t,h}`;
- a quantile `q` maps back to `P_t·exp(q·√V_{t,h} / 100)`;
- on rows with `w_{t,h} = 0` this is `σᶜ_t·√h`: the cleaned volatility
  alone;
- on rows where a release may fall in the window, it is `cc60-earn`'s full
  `h`-session std, including the stock's own expected jump.

So if every booster returned standard normal quantiles, the model would be
a Gaussian with `cc60-earn`'s variance. That equals `cc60-earn` wherever
`w` is 0 or 1. Where `w` is between them, `cc60-earn` is a two-part mixture
with heavier tails than a Gaussian of the same variance, and the trees can
learn that from `earn_w` (§3.3).

**Why the jump goes into the scale, not only into a feature** (§8, D1):
- The trees are piecewise constant. With a feature only, each booster has
  to learn a multiplicative widening `√(V_{t,h} / (h·σᶜ_t²))` that depends
  on the stock's own jump size: on 2016–2021 data the root mean square
  earnings move was 1.6 (XOM) to 3.8 times the normal daily std, a
  variance ratio of about 2.6 to 14 (`VOL_BASELINES_SPEC.md` §3.3).
- At h1 the rows that can hold a release are few. From the first row with 8
  past estimate errors to 2021-12-30, `w_{t,1} > 0` on 2.0–6.7% of rows per
  stock (FDS 2.5%, HAE 3.9%, JJSF 2.0%, NVDA 6.7%, XOM 2.6%): about 170
  pooled rows at the first backtest refit, fewer at earlier refits and in
  the inner check.
- `min_child_weight` 100 is a sum of hessians. On synthetic data
  (xgboost 3.4.1, the quantile objective), a leaf's cover was about 0.6 to
  1.5 per row, so a leaf needs very roughly 70–170 rows. Depth-2 trees can
  then give release rows at h1 one or two leaves at most: one widening for
  all five stocks.
- XGBoost V3 already had the timing features, and its release-window CRPS
  at h1 was 17% worse than `cc60-earn`'s. Results already seen, so this is
  a reason, not evidence.
- With the jump in the scale, each stock's jump size is exact from the
  first row, and the trees only correct the shape. On rows with
  `w_{t,h} = 0` the targets of the two options are identical, so the ordinary-day
  behaviour that `combo-3` showed is not given up.

### 3.3 The jump features

Two features are added (§8, D2), 34 in all:
- `earn_w = w_{t,h}`: the probability that the window holds the release.
  It differs by horizon, so each booster gets its own value. V3's features
  are the same for every horizon; this one is not.
- `earn_size = ln(m_t / σᶜ_t²)`: the stock's jump variance against its
  normal daily variance, at `t`. The same for every horizon.

Together they fix the shape of `cc60-earn`'s mixture in the scaled target:
its weight `w` and the variance ratio of its two parts,
`1 + (m_t/σᶜ_t² − 1)/h`, with `h` fixed within a booster. Both are
scale-free, as V1 spec §7 requires of every feature.

### 3.4 Training rows

`cc60-earn` refuses a forecast with fewer than 8 past earnings sessions or
8 past estimate errors (`MIN_EVENTS`). An estimate error needs two
consecutive earnings sessions in the price history, so 8 errors need 9
releases from 2016-01-05 on. The first such row is between 2018-01-30
(JJSF) and 2018-03-27 (FDS).

XGBoost V3 trains on every row with 61 sessions of history, from
March 2016. Dropping the rows with fewer than 8 events (§8, D4) leaves,
per stock at h1:

| training rows up to | XGBoost V3 | ≥ 8 errors (chosen, D4) | ≥ 4 errors |
|---|---|---|---|
| 2020-06-30 (inner check) | 1,070 | 569–608 (53–57%) | 820–864 (77–81%) |
| 2021-12-31 (first backtest refit) | 1,450 | 949–988 (65–68%) | 1,200–1,244 (83–86%) |

By the last refit (2026-08) about 500 rows per stock are lost of about
2,650, so the share kept rises to about 80%. V3's spec rejected the size of
past earnings moves for this reason (it "would drop the first year of
training rows"). Here it drops about two years. The cost is measured on the
inner split (§3.6). In the backtest it can only hurt `xgboost-earn`, so it
makes the primary test harder, not easier. Against XGBoost V3 it is a
confound, stated in the results.

**Every row's quantities are as of its own origin.** For a training row at
session `i`, `σᶜ`, `m`, `w` and therefore the target's scale and the two
features are what `cc60-earn` would compute on `history.iloc[: i + 1]`. They
are never computed from the refit-date history and broadcast back: that
would put earnings moves after `i`, including a release inside the row's
own target window, into the row's scale (§6).

### 3.5 Forecast

At origin `t` the model computes `σᶜ_t`, `m_t` and `w_{t,h}` from the
history up to `t`, exactly as `cc60-earn` does at that origin, and maps the
booster's quantiles back with `√V_{t,h}` (§3.2). Unlike V3, it needs the
whole history, not a 61-session tail: `m_t` and the estimate errors go back
to 2016. The runner already passes the whole history.

The model is `xgboost-earn`, version 1, stored under input version V3. Its
boosters are cached under `data/models/xgboost-earn-v1/`. Any variant, such
as the feature-only option of §8 D1, is a new model name, declared before
its run. Nothing is tuned on 2022+ results.

### 3.6 Inner check (reported only)

As for XGBoost V3 and the volatility baselines, on data up to 2021-12-31
only (every snapshot cut on read, `load_inputs_until`). It decides nothing
about 2022+, and the backtest runs whatever it shows. It is a sanity check
of the code and of the row loss.

- **Split:** the V1 inner split. One fit per XGBoost model on rows whose
  target is on or before 2020-06-30. Validation origins: those whose 20
  forecast sessions all fall in 2020-07-01 → 2021-12-31, 361 per stock.
  No refit inside the validation period (§8, D7).
- **Models:** `xgboost-earn`; XGBoost V3 (V3 features, all its rows);
  XGBoost V3 on `xgboost-earn`'s rows (≥ 8 errors), to measure the row
  loss alone (§8, D5); `cc60-earn`; `naive-vol60`.
- **Scores:** in price space, with V1's metrics and paired block
  bootstrap, through `evaluation/inner.py`. The scaled-target CRPS of
  `make xgboost-inner-check-v3` cannot be used: the two XGBoost models scale
  their targets differently, so their scaled CRPS are in different units.
- **Reported:** relative CRPS against `cc60-earn` at h1, h5, h20 and
  h1–20, split by whether the window holds an actual release, and per
  stock.
- The period is 18 months of falling volatility after COVID, with about 30
  releases. It favours models that revert to the long-run level
  (`VOL_BASELINES_RESULTS.md` §1). Read it as a hint.
- **Also reported:** each XGBoost model's training rows, and how the h1
  trees of `xgboost-earn` treat the rows with `w_{t,1} > 0`: the leaves
  they reach per tree, their share of those leaves' rows, and every
  leaf's cover per training row (§3.2's row-count argument, §9's
  unverified hessian). Descriptive only.
- Command: `make xgboost-earn-inner-check`.

## 4. Hypotheses, stated before any result

- **Against `cc60-earn` (primary):**
  - Outside release windows, better at h1, by about 1%. On `w = 0` rows the
    model is XGBoost on the cleaned scale. XGBoost V3 alone was 0.995 there
    at h1, and `combo-3` 0.989 \* (already seen).
  - Outside release windows at h5 and h20, level. XGBoost V3 was worse
    there (1.009 and 1.035), but much of that is expected to come from its
    uncleaned `σ_t`, which this model no longer uses.
  - In release windows, level at every horizon: the scale carries
    `cc60-earn`'s jump. Possibly slightly worse at h1, if the pooled trees
    apply an ordinary-day shape to release rows.
  - Over h1–20, level or slightly better. A gain over `cc60-earn` is
    expected at h1 at most.
- **Against XGBoost V3:** better in release windows at h1 and h5, by
  roughly the gap `cc60-earn` has there (V3 is 1.171 and 1.042 against it).
  Better at h20 outside release windows. Below 1 over h1–20.
- **MAE:** level with naive and with XGBoost V3. Neither change says which
  way a stock will move.
- **Gain shares:** `earn_w` and `earn_size` carry less gain than V3's two
  timing features did (42%), because the scale already holds most of what
  they say.

## 5. Comparison

All comparisons are paired: the same origins, stocks and horizons for every
model. Metrics, horizons (h1, h5, h20, h1–20), the geometric mean across
stocks and the 95% block-bootstrap intervals are those of V1 spec §5. A
difference counts only if its interval excludes 1.

- **Primary: `xgboost-earn` against `cc60-earn`** under V3, relative CRPS
  and relative MAE, split by whether the window `t+1 … t+h` holds an actual
  earnings session (`report --baseline cc60-earn --input-version V3
  --earnings-windows`). Actual sessions only split the scores; no model sees
  them.
- **Secondary: `xgboost-earn` against XGBoost V3** (run 15), with the same
  split (`report --baseline xgboost --input-version V3 --earnings-windows`).
  It isolates the two changes, together with the row loss (§3.4).
- **Periods:** all origins as the headline; origins from 2024-07-01
  reported too (`--origins-from 2024-07-01`), as in V2, V3 and the
  volatility baselines. Per target year and per stock, as in every report.
- **Also:** `naive-vol60`, `cc60-earn`, XGBoost V3 and `xgboost-earn`
  against naive; coverage, tail exceedance, width and Winkler scores (V1
  spec §5.2); the crossed-quantile count.
- **Descriptive only:** `xgboost-earn` paired against `combo-3` (run 21),
  with the earnings-window split. No hypothesis.
- **Diagnostic:** the share of the trees' gain by feature group (V3 spec
  §4), with `earn_w` and `earn_size` as a fifth group, at the last refit
  and averaged over refits.
- **Multiplicity:** two primary-level comparisons × 4 horizon columns ×
  2 windows. One interval that only just excludes 1 is weak evidence. The
  intervals are not adjusted; the results say so.
- Commands: `make backtest-xgboost-earn`, then `make report-xgboost-earn`
  (tables under `data/reports/xgboost-earn/`) and `make xgboost-gain-earn`.

## 6. Leakage review additions

These add to V1 spec §7, V3 spec §5 and `VOL_BASELINES_SPEC.md` §5:

| Risk | Mitigation |
|---|---|
| A training row's scale or features use events after its origin | Each row's `σᶜ`, `m` and `w` are computed as of that row (§3.4). Test: for sampled rows, the values in the training table equal `cc60-earn`'s on `history.iloc[: i + 1]`; changing every row after `i` (prices and earnings columns) leaves row `i` unchanged. |
| A release inside a row's target window enters its own scale | Follows from the as-of rule: `m` uses earnings sessions on or before the origin only. Covered by the same test, with a hand-built release at `i + 1`. |
| Release dates used before they were announced | `w` comes from `earn_next` (past events) and errors of past estimates whose two sessions are on or before the origin. Announced dates are never read. |
| The forecast differs from `cc60-earn`'s quantities | Test: at an origin, the model's `σᶜ²`, `m` and `w_h` equal `CloseVolEarningsForecaster`'s; with boosters returning standard normal quantiles and `w ∈ {0, 1}`, the forecast equals `cc60-earn`'s. |
| A cached booster from another definition is reused | The cache key holds the model name and version (`xgboost-earn`, 1), the feature list and the scale definition. |
| Settings chosen on 2022+ data | None. Tree settings are V1's; `σᶜ`, `m`, `w` and the 8-event minimum are `cc60-earn`'s, fixed before its run. The counts in this file use data ≤ 2021-12-31. |
| The idea chosen on results already seen | Stated as a caveat at the top. The decisive comparison is paired against `cc60-earn`, the model whose results motivated it. |
| A variant tuned after the run | A variant is a new model name, declared in this file's changelog before its run. |

## 7. Run record and cost

- One row in `backtest_runs`, written by the usual runner: model name and
  version, input version, config, snapshot hashes, git SHA, hardware,
  crossed quantiles, wall time (V1 spec §8).
- The config adds, to XGBoost V3's: the target
  (`100*ln(P[t+h]/P[t]) / sqrt(V[t,h])`), the definitions of `σᶜ`, `m` and
  `w` with a pointer to `VOL_BASELINES_SPEC.md` §3.1, the two new features,
  and the 8-event minimum for training rows.
- Each refit's `training.json` records, per horizon, the rows used and the
  rows dropped by the 8-event minimum, per stock.
- The inner check is stored as JSON under `data/reports/V3/` and logged to
  MLflow, as the earlier inner checks are.
- **Expected cost**, not measured. XGBoost V3 took 333 s on the CPU (run
  15, 295 fits, i.e. 59 pooled trainings). Training is the same size or
  smaller (fewer rows). The new quantities add per-row work:
  - the training table, computed once per stock with as-of values and cut
    at each refit, rather than recomputed per horizon and refit, about
    seconds;
  - the forecasts, about what `cc60-earn`'s whole backtest took (22 s).

  So about 6–7 minutes in all. The inner check: under a minute.

## 8. Decisions

The draft listed eight open decisions with a recommended option for each.
The user confirmed every recommendation on 2026-12-17, before any code. The
evidence column says where each choice comes from. No option was scored on
2022+ data.

| # | Decision | Options | Chosen | Evidence |
|---|---|---|---|---|
| D1 | How the jump enters | (A) feature only: target scaled by `σᶜ_t·√h`, jump as features; (B) scale only: target scaled by `√V_{t,h}`, no new feature; (C) both: scale `√V_{t,h}` and the features of D2; (D) the target as `cc60-earn`'s normal score, `Φ⁻¹(F_h(return))`, mapped back through `cc60-earn`'s quantile function | **C** | Trees are piecewise constant, and at h1 only about 170 pooled rows can hold a release, so with A one leaf would set one jump for all stocks with jump-variance ratios of 2.6–14 (§3.2). With B the stock's jump is exact but the trees cannot tell a mixture row from a Gaussian one. C adds that at no cost; on `w = 0` rows the targets of A, B and C coincide. D makes `cc60-earn` the exact default, but needs a numeric inverse per quantile and changes the loss weighting; more than the brief asks |
| D2 | Form of the jump feature | (i) one feature, the expected jump's share of the window variance, `w·(m − σᶜ²)/V`; (ii) two features, `earn_w = w_{t,h}` and `earn_size = ln(m_t/σᶜ_t²)`; (iii) both | **(ii)** | Under C the scaled target's shape depends on `w` and the variance ratio separately (§3.3); one share cannot tell a likely small jump from an unlikely large one. Two scale-free columns cost nothing |
| D3 | The 15 OHLC features divided by `σ_t`, `vix_stock`, and the `scale` feature | keep `σ_t`; switch to `σᶜ_t`; keep and add `ln(σᶜ_t/σ_t)` | **Keep `σ_t`, add nothing** | The brief: everything else as V3. Known limitation: on ordinary days after a release the features are in `σ_t` units and the target in `σᶜ_t` units. `earn_since` tells the trees whether `σ_t`'s window holds a release, not how large it was |
| D4 | Training rows with fewer than 8 past events or errors | drop them (`cc60-earn`'s rule); a lower minimum of 4 for training rows only; keep all rows with the jump features missing and the scale `σᶜ√h` | **Drop** | Every training row's scale is then exactly `cc60-earn`'s. A minimum of 4 keeps 77–86% of rows instead of 53–68% (§3.4) but sizes jumps from 4–7 moves. Missing features would give pre-2018 release rows a scale without the jump, the confusion C is meant to remove |
| D5 | Control for the row loss | none; XGBoost V3 on the reduced rows in the inner check only; also as a named backtest model (e.g. `xgboost-v3-rows`, ~6 min) | **Inner check only** | The primary test is unaffected (the loss can only hurt `xgboost-earn`). A backtest control would separate the loss from the changes against XGBoost V3, but adds a model and comparisons. If the user wants that comparison clean, the backtest control is cheap |
| D6 | Tree settings | V1's (depth 2, weight 100, 100 rounds); re-run V1's grid on the inner split with `xgboost-earn`'s target | **V1's** | As V2 and V3: chosen on data ≤ 2021, and keeping them isolates the change. The grid would select on 18 months that favour mean reversion |
| D7 | Inner check design | one fit on targets ≤ 2020-06-30, scored in price space against `cc60-earn`; a walk-forward with refits every 20 origins (`vol-baselines-inner-check`); the scaled-target CRPS of `xgboost-inner-check` | **One fit, price space** | The brief's split, as in V3's check. Price space is needed because the targets are scaled differently. The walk-forward would train on targets after 2020-06-30 |
| D8 | Models in the backtest | `xgboost-earn` only; also A as `xgboost-earn-feat` | **`xgboost-earn` only** | One model keeps the primary comparison to one test. A is expected to fail at h1 for the row-count reason in D1, which the inner check can show without a 2022+ run |

## 9. Sources

Only project files and two local checks; no paper was read for this draft.

- **Code read:** `src/fintech_larper/models/xgb.py` (target, scale,
  features, training rows, cache key, inner split and `inner_score`),
  `src/fintech_larper/models/vol_baselines.py` (`cc60-earn`, jump,
  release probabilities, `MIN_EVENTS`),
  `src/fintech_larper/evaluation/inner.py`,
  `src/fintech_larper/evaluation/runner.py` (the runner passes the whole
  history), `src/fintech_larper/data/inputs.py` (`earnings_timing`,
  `load_inputs_until`), `Makefile`.
- **Specs and results read:** `V3_EXPERIMENT_SPEC.md`,
  `VOL_BASELINES_SPEC.md`, `COMBINATION_SPEC.md`, `XGBOOST_V3_RESULTS.md`,
  `VOL_BASELINES_RESULTS.md`, `COMBINATION_RESULTS.md`, `DATA.md`. Every
  2022+ number in this file is quoted from these results files; none was
  computed for it.
- **Read-only check on data ≤ 2021-12-31** (not committed): the V3 inputs
  through `load_inputs_until(2021-12-31)`, with the snapshots cut on read.
  It counted, per stock, the earnings sessions in the history, the first row
  with 8 errors, the training rows of §3.4 (from `xgb.examples`), and at h1
  the share of rows with `w_{t,1} > 0` (`release_probabilities` on each
  prefix). No forecast was made and nothing was scored.
- **Synthetic check** (not committed): 1,000 rows of random data, one
  depth-1 tree with `reg:quantileerror` under xgboost 3.4.1. Leaf cover was
  about 0.6–1.5 per row, so `min_child_weight` is not a row count.
  **Unverified:** how XGBoost defines the quantile objective's hessian; only
  the cover was observed.

## Changelog

| Date | Change | Reason |
|---|---|---|
| 2026-12-16 | Initial draft, before any code or run: `xgboost-earn`, XGBoost V3 with the target scaled by `cc60-earn`'s `h`-session std and two jump features, training rows from 8 past events, the inner check, the paired comparisons against `cc60-earn` and XGBoost V3 with the earnings-window split, leakage additions, run record, open decisions D1–D8. | `VOL_BASELINES_RESULTS.md` §8 and `COMBINATION_RESULTS.md` §7: `cc60-earn` wins around releases, XGBoost adds something on ordinary days. Chosen after seeing those results, as the caveat states. |
| 2026-12-17 | Decisions settled (§8), before any code: D1 C, the target scaled by `√V_{t,h}` plus the jump features; D2 two features, `earn_w` and `earn_size`; D3 the V3 features stay on `σ_t`; D4 rows with fewer than 8 events dropped; D5 the row-loss control in the inner check only; D6 V1's tree settings; D7 one inner fit on targets ≤ 2020-06-30, scored in price space; D8 `xgboost-earn` the only backtest model. | The draft's recommendations, confirmed by the user. |
| 2026-12-17 | Code, before any run on 2022+ data: `models/xgb_earn.py`, the inner check and the `make` targets. The inner check also reports the h1 trees' leaf cover and the leaves that rows with `w_{t,1} > 0` reach (§3.6), descriptive only. | The row-count argument for D1 rests on a hessian §9 left unverified; the fit shows it directly. |
| 2026-12-18 | Variant declared before its run: `xgboost-earn-early` (`XGBOOST_EARN_EARLY_SPEC.md`), this model plus the 2016–2017 training rows whose window cannot hold a release (`w_{t,h} = 0` from at least one past estimate error), scaled by `σᶜ_t·√h`. Its forecasts are this model's; `xgboost-earn` itself is unchanged. | §3.5: a variant is a new name, declared here before its run. The reason is §3.6's inner check (`XGBOOST_EARN_RESULTS.md` §6); chosen after seeing run 26. |
| 2026-12-18 | Variant declared before its run: `xgboost-earn-pool` (`POOL_SPEC.md`), this model trained also on about 500 US stocks drawn from the S&P 1500 holdings of 2021-12-31, with tree settings chosen again on the pooled inner split. It forecasts the five stocks with this model's features and forecast; `xgboost-earn` itself is unchanged. | §3.5: a variant is a new name, declared here before its run. Chosen after seeing runs 26 and 27. |
| 2026-12-18 | Variant declared before its run: `xgboost-earn-pool-d2` (`POOL_SPEC.md` §3.1), `xgboost-earn-pool`'s pooled rows with this model's tree settings, refit every 20 origins. Run only if `POOL_SPEC.md` D6 sets 60 refits for `xgboost-earn-pool`. | Keeps the comparison of the pooled rows at the same refit interval as this model. |
