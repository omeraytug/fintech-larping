# V2 Experiment Specification

V2 adds the daily **volume** to V1's open, high, low and close (Decision #4).
This file fixes what changes for V2. It is committed before any V2 model is
trained or run. Later changes go in the changelog at the bottom, with the
reason.

## 1. Question

> Does adding volume to OHLC history improve forecasts of the close, and at
> which of the 1-, 5- and 20-session horizons?

## 2. What carries over from V1

Everything in `V1_EXPERIMENT_SPEC.md` §2–§8 applies unchanged unless this
file says otherwise:
- the snapshot (same file and sha256: it already holds volume);
- the walk-forward design, origins, refit schedules and the timing
  convention;
- the forecast output, metrics, bootstrap and reporting;
- the fair-comparison checklist, the leakage review and the run record.

The inputs are the snapshot's `open`, `high`, `low`, `close` and `volume`
(`INPUT_COLUMNS["V2"]`). Volume is split-adjusted like the close
(`EDA_FINDINGS.md` §2), and no session has zero volume. Volume at session `t`
is known after its close, so the V1 timing convention is unchanged.

## 3. Models

V2 starts with XGBoost, the V1 model with the clearest edge and the lowest
cost. Every other model gets its V2 configuration here, before its run.

- **Baselines:** naive and `naive-vol60` are run again under V2. They ignore
  volume, so their forecasts equal their V1 forecasts; they are stored under
  V2 so that the report scores V2 models against them.
- **XGBoost (V2), fixed 2026-12-08 before any V2 training:**
  - Everything as in XGBoost V1 (V1 spec §3): the target, the 19 OHLC
    features, the pooled refits every 20 origins, the training rows, and the
    tree settings the V1 inner validation selected (maximum depth 2,
    minimum child weight 100, 100 rounds).
  - **Plus 3 volume features**, at origin `t`, with `V̄_k` the mean volume of
    the last `k` sessions ending at `t`:
    - `volume1 = ln(V_t / V̄_60)`: today's volume against the last 60
      sessions';
    - `volume5 = ln(V̄_5 / V̄_60)` and `volume20 = ln(V̄_20 / V̄_60)`: the
      last week's and month's.

    They are ratios, so they do not depend on a stock's size or share
    count, and they use only the last 60 sessions, inside V1's 61-session
    lookback: every V1 training row is a V2 training row and vice versa.
  - **The tree settings are not selected again.** V1's were chosen on data
    up to 2021-12-31, so V2 may use them, and keeping them means volume is
    the only difference between the two models.
  - **Hypothesis**, stated before any V2 result: volume tends to rise with
    volatility, so unusual volume may signal a change in volatility that the
    60-session `σ_t` and the range features have not yet absorbed. If volume
    helps, it should show in CRPS at short horizons. No change in MAE is
    expected.
  - **Inner check, reported only:** on the V1 inner split (training targets
    up to 2020-06-30, validation origins 2020-07-01 → 2021-12-31), the
    validation CRPS of the fixed settings with the V1 and with the V2
    features, seed 0, averaged over the 20 horizons. It selects nothing, and
    the backtest runs whatever it shows.

## 4. Comparison

- **Primary: XGBoost V2 against XGBoost V1**, paired on the same origins
  (`report --baseline xgboost --baseline-input-version V1`): relative CRPS
  and relative MAE at h1, h5, h20 and h1–20, with the V1 bootstrap
  intervals. XGBoost has no pretraining, so the headline uses **all
  origins**; origins from 2024-07-01 are reported too, as for V1.
- Also: XGBoost V2 against naive and `naive-vol60` under V2.
- A difference counts only if its 95% interval excludes 1, as in V1.

## Changelog

| Date | Change | Reason |
|---|---|---|
| 2026-12-08 | Initial specification: V2 inputs, the baselines under V2, the XGBoost V2 configuration (V1 plus 3 volume features, V1's tree settings), the inner check, and the paired comparison against XGBoost V1. Written before any V2 model was trained. | M11's V2 step, started early: every V1 model is level with naive on the median, and the volatility scaling explains XGBoost's CRPS edge averaged over horizons (`NAIVE_VOL60_RESULTS.md`). New information is the next thing to test. |
| 2026-12-08 | **XGBoost V2 inner check**, run before the V2 backtest at commit `60a9299` on snapshot `80e8a054` with xgboost 3.4.1, in 6 s; record in `data/reports/V2/xgboost-inner-check.json` and MLflow experiment `V2-xgboost-inner-check`. Validation CRPS (scaled target, averaged over the 20 horizons): V1 features 0.4030 (reproduces the V1 inner validation), V2 features 0.4031; V2 is better at 9 of 20 horizons. | Records the pre-registered check. It selects nothing, and the backtest ran as specified. The row is added after the backtest, which followed the check within minutes. |
