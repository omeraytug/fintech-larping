# Combination and Recalibration Specification

Two post-processing methods built only from forecasts that are already
stored under V3: an equal-weight quantile average of three models
(`combo-3`), and online recalibration of quantile levels with adaptive
conformal inference (`xgboost-aci`, `cc60-earn-aci`, `timesfm3-aci`,
`combo-3-aci`). This file fixes both
before any of their forecasts exist. Later changes go in the changelog at
the bottom, with the reason.

**Status: decided.** The choices in §7 were confirmed by the user on
2026-12-16, after an independent review that used only published evidence,
synthetic data and project practice (no stored 2022+ forecast or outcome).
**Amended the same day**, after the volatility baselines' results
(`VOL_BASELINES_RESULTS.md`): `cc60-earn` replaces `naive-vol60` as a
member, as the primary baseline and as a recalibrated source (changelog).
No combined or recalibrated forecast exists yet.

**Caveat: the members' results have already been seen.**
- XGBoost, TimesFM-3 and `cc60-earn` were all scored before this file
  was settled (`XGBOOST_RESULTS.md`, `XGBOOST_V3_RESULTS.md`,
  `TIMESFM3_RESULTS.md`, `VOL_BASELINES_RESULTS.md`).
- The members were chosen because of those results: XGBoost and TimesFM-3
  are the two models with a significant CRPS edge at h1, and both Kronos
  models are worse than naive. XGBoost V3 replaced V1 after V3's result
  was known, and `cc60-earn` replaced `naive-vol60` after its result was
  known: it is the best model so far (§7, decision 1).
- So a good result for `combo-3` is not a clean out-of-sample test of
  combining. The paired comparison against the best member (§4) is the
  test that matters: selection helps the members as much as the
  combination.
- To limit this, nothing in either method is fitted or chosen on the
  backtest's results. The members, the weights, the step sizes and every
  other setting are fixed here. A variant is a separately named model,
  declared before its run.

## 1. Question

> Can the stored forecasts be made better without new information, by
> averaging models and by correcting their calibration online?

- Every model is level with naive on the median. The only CRPS gains come
  from the width and shape of the distribution (`NAIVE_VOL60_RESULTS.md`).
- XGBoost V3 and TimesFM-3 each beat `naive-vol60` at h1 in the clean
  period (0.974 and 0.982; `XGBOOST_V3_RESULTS.md` §5,
  `NAIVE_VOL60_RESULTS.md` §2). Their intervals adapt in different ways: XGBoost has a
  heavy-tailed shape, TimesFM-3 a sharper centre. A combination may keep
  both edges.
- `cc60-earn` beats XGBoost V3 by 1.8% on CRPS over h1–20, most of it
  from the earnings calendar (`VOL_BASELINES_RESULTS.md` §3–4). XGBoost
  and TimesFM-3 adapt their intervals from the price history in other
  ways. Whether that adds to the earnings jump is the combination's
  question.
- Calibration is imperfect in different ways: `naive-vol60` is too wide in
  the centre at h1 (the 50% interval covers 0.56), `cc60-earn` is close in
  the centre (0.53) but a little thin in the tails (3.5% of outcomes below
  its h1 q0.025), and TimesFM-3's tails are thinner (4.5%). Online
  recalibration targets exactly this.

## 2. Inputs

Everything in `V1_EXPERIMENT_SPEC.md` §2–§8 applies unless this file says
otherwise: the snapshot, the 1,173 daily origins per stock, horizons
1 … 20, the 9 quantile levels, the metrics and the bootstrap.

- **Data read:** only the stored V3 forecasts of the source models and the
  closes of the frozen snapshot. No model is refit and nothing is trained.
- **Source runs** (V3 input, model version 1):

  | Model | Backtest run | Forecasts |
  |---|---|---|
  | `xgboost` | 15 | 117,300 |
  | `cc60-earn` | 16 | 117,300 |
  | `timesfm3` | new: `make backtest-timesfm-v3` | 117,300 expected |
  | `combo-3` (for `combo-3-aci`) | from this spec | 117,300 expected |

  The derived run records the runs it actually read (§6).
- **TimesFM-3 under V3.** TimesFM-3 reads the close only, and the V3 input
  holds the same sessions and closes as V1, so its V3 forecasts should equal
  its V1 forecasts (run 4), as `naive-vol60`'s V3 forecasts equal its V1
  ones. This is checked after
  the run and reported; a difference stops the work until it is explained.
  Storing it under V3 lets every member be read under one input version
  with no code change.
- **Information set:** the sources use V3 information (XGBoost the market
  and earnings features; `cc60-earn` the close and the past earnings
  releases, `VOL_BASELINES_SPEC.md`; TimesFM-3 the close alone). The
  derived models add the closes up to the origin, for recalibration. They
  are stored under input version V3.
- **Timing:** unchanged. A derived forecast at origin `t` is made after the
  close of `t`. The outcome of horizon `h` from origin `j` is the close of
  session `j + h`, so it is known from origin `j + h` on, and not before.

## 3. Methods

Both methods run through the ordinary walk-forward runner as models with
`sources` (`models/stored.py`). Before a stock's first origin, the runner
loads that stock's stored source forecasts. At each origin the model gets
the history up to the origin, as every model does. It uses source rows
only up to the origin.

### 3.1 Quantile averaging: `combo-3`

- **Members, fixed now:** `xgboost`, `timesfm3` and `cc60-earn`, V3 runs,
  model version 1. Nothing else. Members are the same at every horizon:
  choosing them per horizon would use TimesFM-3's already-seen h20 loss.
- **Weights, fixed now:** equal, 1/3 each. They are not tuned on the
  backtest.
  - Learned weights could only be chosen on the inner split
    (2020-07-01 → 2021-12-31), but no member has forecasts stored for those
    origins: every backtest starts at 2021-12-31. Learned weights would
    need the members re-run on the inner period first, a separate spec.
- **Rule:** at each origin, stock, horizon and level τ:

  `q̂_τ(combo-3) = exp( (ln q̂_τ(xgboost) + ln q̂_τ(timesfm3) + ln q̂_τ(cc60-earn)) / 3 )`

  - This is the mean of the members' quantiles in log price, i.e. the
    geometric mean of their prices. The metrics are in log space, and the
    spec §4 mapping rule works in log price too.
  - The stored member quantiles are sorted, so the average is sorted:
    nothing can cross.
  - The point forecast is the averaged median, as for every model. It is
    not naive's: TimesFM-3's median moves it (it follows trends at long
    horizons), so `combo-3`'s MAE can differ from 1.
- **Why quantiles, not probabilities:** averaging quantiles keeps the mean
  of averaging probabilities, and is always sharper (lower variance)
  (Lichtendahl, Grushka-Cockayne & Winkler 2013, *Management Science*
  59(7), abstract). Simple quantile averaging is the usual default
  (Wang, Hyndman, Li & Kang 2023, *IJF*, arXiv:2205.04216).
- **A missing member forecast:** the combination is formed only where all
  three members have a forecast for the same origin, stock and horizon,
  with the same target date. If one is missing, the run stops with an
  error. No row is formed from a subset of members. The report already
  refuses to score models whose rows differ (`bootstrap.metric_cube`), so
  `combo-3` is always scored on exactly the rows of its members and the
  baselines. All three source runs hold the full 117,300 forecasts.
- **Hypothesis**, stated before any `combo-3` forecast exists. With
  `cc60-earn` as the strongest member, beating it is uncertain:
  - CRPS against `cc60-earn`: about 1 at h1 and h5. Averaging makes the
    intervals sharper, but it dilutes the earnings jump to a third, so in
    windows that hold a release `combo-3` is expected to be worse than
    `cc60-earn`, and outside them slightly better. Worse at h20, where
    TimesFM-3 is weakest (1.020 against naive at h20, V1, against
    `cc60-earn`'s 0.976).
  - Against XGBoost and against TimesFM-3, paired: below 1 at h1 and h5.
  - MAE: level with naive at h1 and h5. At h20 possibly slightly worse,
    from TimesFM-3's trend following (its h20 MAE is 1.025).
  - Coverage between the members': the 50% interval near 0.50; the tails
    closer to 2.5% than TimesFM-3's.

### 3.2 Online recalibration: `<source>-aci`

**Applied to** every member and the combination: `xgboost`
(`xgboost-aci`), `cc60-earn` (`cc60-earn-aci`), `timesfm3`
(`timesfm3-aci`) and `combo-3` (`combo-3-aci`).

**Method: ACI with one fixed step size**, γ = 0.005 (Gibbs & Candès 2021,
*Adaptive conformal inference under distribution shift*, NeurIPS,
arXiv:2106.00170, eq. 2; γ from their §2.1, chosen on a stock-volatility
example "because it was found to give relatively stable trajectories").
The draft used DtACI (Gibbs & Candès 2024, *Conformal inference for online
prediction with arbitrary distribution shifts*, JMLR 25(162),
arXiv:2208.08401, Algorithm 2), which runs 8 step sizes and weights them by
their recent loss. A synthetic check (below) favoured plain ACI: beyond h2
each chain has fewer outcomes (about 390 at h3, 59 at h20) than the 500
steps DtACI's settings assume, and its large steps add noise. In code, ACI is the DtACI update
with a single expert, which reduces to ACI exactly (tested). Both papers
were read for this spec, together with the authors' code
(`github.com/isgibbs/DtACI`, commit `1288af7`).

**What is adjusted.** One ACI sequence per stock, horizon, chain (below) and
quantile level, for the 8 levels other than the median.
- The **family of sets** for level τ is `{y ≤ q̂_t(λ)}`, where `q̂_t(λ)` is
  the source's quantile function at level λ. It is read off the source's
  9 stored quantiles with the V1 spec §4 rule: log price, linear in the
  normal score `Φ⁻¹(λ)`, the outermost segment extended beyond 0.025 and
  0.975. So it exists for every λ in (0, 1), is non-decreasing, and runs
  from 0 to ∞ in price, as ACI requires (2021, §2). In the papers'
  notation the target miscoverage is `α = 1 − τ` and `λ = 1 − α_t`.
- The model reports `q̂_t(λ_t)` as its τ-quantile, with `λ_t` learned
  online. The conformity score is the outcome's PIT value under the
  source's quantile function, compared with a uniform distribution, so
  no calibration window of past scores is needed.
- **The median is not adjusted.** The point forecast stays the source's
  exactly, so MAE is unchanged by construction and the comparison isolates
  the distribution.

**The update**, for one sequence with target level τ:
- `u_t`: the smallest λ with `q̂_t(λ) ≥ y_t`, the outcome's PIT value
  (`β_t` in the 2024 paper, on the λ scale).
- After the outcome: `λ ← λ + γ (τ − 1{λ ≥ u_t})`, with γ = 0.005. This is
  ACI (2021, eq. 2) on the λ scale: a miss raises the level, a cover
  lowers it.
- Start: `λ = τ`, the nominal level (2021, §2: "α₁ = α"). Nothing else is
  set, and nothing is tuned on the backtest.

**Delayed outcomes: one sequence per chain of origins.**
- The outcome of horizon h is known h origins after its forecast. The
  papers assume each outcome is known before the next forecast.
- For horizon h, the origins are split into h interleaved chains: origin
  positions with the same remainder mod h. In a chain, consecutive origins
  are h sessions apart. Each outcome is known exactly at the chain's next
  origin, as the papers assume, and the outcomes' windows do not overlap.
- Each chain runs its own ACI sequence. This is the subsampling reduction for
  delayed feedback (Weinberger & Ordentlich 2002, *On delayed prediction
  of individual sequences*, IEEE Trans. Inf. Theory 48(7), 1959–1976; known
  from its abstract and from later papers that cite it for this).
- At h1 there is one chain and no delay. At h20 there are 20 chains of
  about 59 origins each, so recalibration at long horizons is slow.
- The alternative is one sequence per horizon, updated h origins late
  (Wang & Hyndman 2024, *Online conformal inference for multi-step time
  series forecasting*, arXiv:2410.13115, eq. 2). A check on synthetic data
  (below) found that it hurts CRPS at h20.

**Design check on synthetic data**, on no stored forecast and no real
price (`scripts/sim_recalibration_delay.py`, seeds from 1000 and 2000):
- Data: 200 series per scenario of the backtest's length (1,173 origins,
  h1–20, all origins scored). S1: GARCH(1,1) returns (α = 0.08, β = 0.90)
  with Student-t(4) innovations, 1.8% daily volatility. S2: S1 plus an
  earnings-like jump every 63 sessions that the source does not know. S3:
  i.i.d. Student-t(4) with an already calibrated source.
- Sources: the `naive-vol60` Gaussian rule; it ×1.25 (too wide); ×0.8 (too
  narrow); with its outer levels pulled in (thin tails, a stand-in for
  TimesFM-3). Nine scenario × source combinations.
- The decision rules were written before each simulation was run.
- **Delay handling** (DtACI on chains against one sequence per horizon
  updated h origins late, Wang & Hyndman 2024, *Online conformal inference
  for multi-step time series forecasting*, arXiv:2410.13115): chains were
  better in all 9 combinations, by 1.8% of CRPS over h1–20. With one delayed
  sequence, h20 outcomes from neighbouring origins share 19 of 20 daily
  returns and arrive 20 steps late, so misses come in long runs and the
  levels overshoot: 21–32% of h20 forecasts had crossed levels, against
  about 2% with chains.
- **ACI against DtACI**, both on chains: ACI was better in 6 of 9
  combinations and worse in none (8 of 9 with the second seed set), by
  0.24% of CRPS over h1–20. DtACI is better at h1 when the source is
  mis-scaled; ACI is better from h5 on. On the calibrated source ACI cost
  at most 0.3% (DtACI 0.5–0.8%).
- CRPS relative to the source, ACI on chains, h1 / h5 / h20 / h1–20 (S1,
  seeds from 1000):

  | source | relative CRPS |
  |---|---|
  | `naive-vol60` rule | 0.997 / 1.001 / 1.001 / 1.001 |
  | too wide (×1.25) | 0.966 / 0.987 / 0.996 / 0.990 |
  | too narrow (×0.8) | 0.993 / 0.990 / 0.995 / 0.993 |
  | thin tails | 0.992 / 0.996 / 0.998 / 0.997 |
  | calibrated (S3) | 1.003 / 1.002 / 1.001 / 1.001 |

- The first 2.5 years of origins and the rest differed by less than 0.6
  points, so no warm-up is excluded (§7, decision 11).
- These numbers chose the method and the delay handling only. They say
  nothing about the real stocks.

**Monotone quantiles.** The 8 levels are adjusted separately, so they can
cross.
- Lower levels are kept in [0.001, 0.5] and upper levels in [0.5, 0.999],
  so the median stays in place and stays the source's.
- Within a side, crossed quantiles are sorted by the runner and counted
  in the run's `crossed_quantiles`, as for every model (V1 spec §4).
  Sorting the quantiles is the same as sorting the levels, because the
  quantile function is monotone.
- The bounds keep every reported quantile a finite, positive price:
  `q̂(0)` is 0 and `q̂(1)` is infinite. They clip only the reported level,
  never an expert's level, so the updates are as in the paper.

**Warm-up.** There is none beyond the start: every expert starts at the
nominal level. For horizon h, the first h origins have no known outcome, so
they report the source's quantiles unchanged. All 1,173 origins are scored.
The origins from 2024-07-01 come after at least 2.5 years of updates.

**Resumed runs.** At every origin the model replays the stored source
forecasts and closes up to that origin in order. Its output therefore
depends only on them, not on which origins a resumed run skips (tested).

**Hypothesis**, stated before any recalibrated forecast exists:
- Coverage moves toward nominal: most for TimesFM-3's tails and at short
  horizons, least at h20, where each chain has about 59 outcomes.
- CRPS: small changes, within 1% of the source. CRPS rewards sharpness
  as well as calibration.
  - `cc60-earn-aci` against `cc60-earn`: about 1. Its coverage is
    already close to nominal, and the synthetic Gaussian source gave 0.997
    at h1 and 1.001 over h1–20. One level per chain cannot tell release
    windows from the others, so it cannot add to the earnings jump.
  - `xgboost-aci` against `xgboost`: about 1, at most about 0.3% worse.
    XGBoost's coverage is already close to nominal, and on a calibrated
    source the synthetic check cost up to 0.3%.
  - `timesfm3-aci` against `timesfm3`: below 1, mostly from the tails
    (4.5% of outcomes below its q0.025).
  - `combo-3-aci` against `combo-3`: about 1.
- MAE unchanged (the median is the source's).

## 4. Comparison

All comparisons are paired: the same origins, stocks and horizons for
every model (the report refuses anything else). Metrics, horizons (h1, h5,
h20, h1–20), the geometric mean across stocks and the 95% block-bootstrap
intervals are those of V1 spec §5. A difference counts only if its
interval excludes 1.

- **Primary: each derived model against `cc60-earn`**, the best model so
  far and the bar any interval improvement has to clear
  (`VOL_BASELINES_RESULTS.md` §8): relative CRPS and relative MAE, also
  split by whether the window holds an earnings release (V3 spec §4).
- **`combo-3` against each member:** against `xgboost`, against `timesfm3`
  (and against `cc60-earn`, the primary). The combination helps only if
  it beats its best member at a horizon.
- **Each recalibrated model against its source:** `xgboost-aci` against
  `xgboost`, `cc60-earn-aci` against `cc60-earn` (in the primary
  report), `timesfm3-aci` against `timesfm3`, `combo-3-aci` against
  `combo-3`.
- **Calibration:** the existing coverage table of the report against
  naive: coverage of the 50/80/90/95% intervals, the two tail exceedances,
  the 80% and 95% widths and Winkler scores, for every source and derived
  model. Plus each run's crossed-quantile count.
- **Periods:** all origins as the headline; origins from 2024-07-01 too
  (after Kronos's cutoff and TimesFM-3's latest documented one, and after
  2.5 years of recalibration). Per target year, as in every report.
- **Multiplicity:** these are many comparisons. The intervals are not
  adjusted. The primary comparisons are read first; the rest describe.
- Commands: `make backtest-timesfm-v3` (GPU), `make backtest-combo`,
  `make backtest-aci`, `make report-combo`. Tables go to
  `data/reports/combination/V3/`, so the V3 tables are not overwritten.

## 5. Leakage review additions

These add to V1 spec §7:

| Risk | Mitigation |
|---|---|
| A derived forecast uses a source forecast made after its origin | The model asks the stored forecasts only for origins up to the current one. Tests change every source row after a date and check that earlier derived forecasts are unchanged. |
| An outcome is used before it is known | Realized prices come only from the history the runner passes (rows up to the origin). An outcome is applied at its chain's next origin, whose session is its target date; the model stops with an error if a target is after the origin. Tests: changing every close after a date leaves earlier forecasts unchanged; changing the close at the origin changes that origin's h1 forecast and nothing earlier (a positive control of the timing). |
| A resumed run differs from an uninterrupted one | The model replays all stored origins up to the current one. Tested. |
| Settings tuned on 2022–2026 | None chosen on the backtest. Members and weights are fixed here; γ = 0.005 and the start come from the 2021 paper. The method (ACI over DtACI) and the delay handling were chosen on synthetic data only (§3.2). |
| Members chosen by their results | Stated as a caveat at the top, including the switches to XGBoost V3 and to `cc60-earn` after their results; the decisive comparison is against the best member, paired. |
| Source forecasts changed after the derived run | The run records the source backtest runs and a sha256 of the forecasts read (§6). A rerun of a source changes the hash. |
| TimesFM-3's pretraining overlaps the test period | Inherited by `combo-3` and `combo-3-aci`. Per-year results and origins from 2024-07-01 are reported, as for TimesFM-3. |

## 6. Run record

Each derived run is a row in `backtest_runs`, written by the same runner
code as every backtest: model name and version, input version, config,
snapshot hash, git SHA, hardware, crossed quantiles and wall time
(V1 spec §8). Its config adds `sources`, for each source model:
- the model version;
- every backtest run that wrote its stored forecasts (id, status, git SHA,
  forecasts written);
- the number of forecasts read and their sha256.

The run stops before it is recorded if a source has no stored forecasts,
no backtest run, or a run on another snapshot.

## 7. Decisions

The draft listed 18 protocol choices. An independent review decided each
from published evidence, synthetic simulation (rules written before each
run) or simplicity, without reading any stored 2022+ forecast. The user
confirmed the result on 2026-12-16.

| # | Choice | Chosen | Decided by |
|---|---|---|---|
| 1 | Combination members | `xgboost` **V3**, `timesfm3`, **`cc60-earn`**, all stored under V3; changed from the draft (V1, `naive-vol60`) | `cc60-earn` replaced `naive-vol60` in the amendment: it beats `naive-vol60` by 2.8% and XGBoost V3 by 1.8% (`VOL_BASELINES_RESULTS.md`), so a combination with the weaker Gaussian would not test whether combining beats the best model. V3 holds V1's information and more, and a V1 combination would test a superseded member. Post-hoc: stated in the caveat; it does not touch the decisive paired test against the best member. Members per horizon rejected (would use TimesFM-3's seen h20 loss) |
| 2 | Weights | Equal | No member has stored inner-split forecasts to learn weights on |
| 3 | Averaging space | Log price | Consistency with the metrics and the V1 §4 rule; the difference is second order |
| 4 | Missing member forecast | The run stops | Simplicity; all sources hold the full 117,300 forecasts |
| 5 | `combo-3`'s median | The averaged median | Consistency with V1 §4; keeping naive's median would be chosen on TimesFM-3's seen MAE |
| 6 | Recalibration method | **ACI, γ = 0.005**; changed from the draft (DtACI) | Synthetic check (§3.2): 6 of 9 combinations favour ACI, none DtACI, 0.24% of CRPS; confidence medium |
| 7 | What is adjusted | Each of the 8 non-median levels | Asymmetric tails need separate levels; the median is kept so MAE is the source's |
| 8 | Family of sets | The source's own quantile function | No calibration window needed; at most 1,173 origins |
| 9 | Delayed outcomes | h interleaved chains | Synthetic check (§3.2): better in 9 of 9 combinations, 1.8% of CRPS. AcMCP (Wang & Hyndman) also updates one delayed sequence and adds constants the paper does not report |
| 10 | σ, η, step grid | Not needed with ACI | Follows from 6 |
| 11 | Start and warm-up | Nominal level, no warm-up, all origins scored | Synthetic check: early and late origins differ by under 0.6 points |
| 12 | Level bounds | [0.001, 0.999] | Immaterial: ACI's levels never reached them in the check |
| 13 | Monotone quantiles | Lower ≤ 0.5 ≤ upper; crossings sorted and counted | Sorting never worsens the quantile score (Chernozhukov, Fernández-Val & Galichon 2010; checked numerically) |
| 14 | Pooling | One sequence per stock | Simplicity |
| 15 | Models recalibrated | Every member and the combination: **adds `timesfm3-aci`**; changed from the draft | A rule ("all members"), not a pick; on synthetic thin tails ACI helped slightly (0.996–0.997) |
| 16 | Headline period | All origins; from 2024-07-01 also reported | Project practice (V2, V3) |
| 17 | Report location | `data/reports/combination/V3/` | Keeps the V3 tables |
| 18 | Synthetic check | **Committed** as `scripts/sim_recalibration_delay.py`; changed from the draft | It decides two choices (6 and 9), so it must be rerunnable |

## Changelog

| Date | Change | Reason |
|---|---|---|
| 2026-12-16 | Initial draft, written before any combined or recalibrated forecast exists: the `combo-3` quantile average with fixed members and equal weights; DtACI recalibration per stock, horizon, chain and level, with the 2024 paper's fixed settings; the paired comparisons; leakage review additions; the run record; open decisions. | `IMPROVEMENT_RESEARCH.md` §3.3 and §3.4: both use only stored forecasts, so they cost no model runs. The members' results were already seen; this is stated, and nothing is tuned on them. |
| 2026-12-16 | Decisions settled (§7), before any derived forecast exists: members moved to XGBoost V3, with TimesFM-3 re-run under V3 and every member read under V3; recalibration by plain ACI with γ = 0.005 instead of DtACI; `timesfm3-aci` added; the synthetic check committed and rerun at the backtest's length with three scenarios and two seed sets; hypotheses for `naive-vol60-aci` and `xgboost-aci` revised from the synthetic check. | Independent review on literature and synthetic data only; confirmed by the user. XGBoost V3 superseded V1 (`XGBOOST_V3_RESULTS.md`). |
| 2026-12-16 | Amendment, before any derived forecast exists: `cc60-earn` (run 16) replaces `naive-vol60` (run 14) as a `combo-3` member and as the primary baseline, and `cc60-earn-aci` replaces `naive-vol60-aci` (decision 15: every member is recalibrated). The primary report adds the earnings-window split. Hypotheses for `combo-3` and the recalibrated member rewritten. | `VOL_BASELINES_RESULTS.md`: `cc60-earn` is the best model so far. The swap was made after seeing that result, which the caveat at the top states. |
