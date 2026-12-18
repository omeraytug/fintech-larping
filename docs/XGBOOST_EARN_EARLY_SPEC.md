# xgboost-earn with the early training rows: Specification

One new model, `xgboost-earn-early`: `xgboost-earn`
(`XGBOOST_EARN_SPEC.md`, run 26) trained on more rows. `xgboost-earn`
drops every training row where `cc60-earn` would refuse a forecast, which
is everything before early 2018 (spec §3.4, D4). This model keeps the
early rows that cannot hold a release, where the target's scale does not
depend on the jump size. Its forecasts are computed exactly as
`xgboost-earn`'s: only the training rows differ.

This file is written before any code or run of the model. As
`XGBOOST_EARN_SPEC.md` requires of a variant, it has its own name and is
declared before its run. Later changes go in the changelog at the bottom.

**Status: decided.** The user confirmed the recommended option for each
decision in §9 on 2026-12-18. Coded in `models/xgb_earn.py`; nothing has
been run on 2022+ data. The counts in this file come from data up to
2021-12-31 only (§10).

**Caveat: chosen after seeing `xgboost-earn`'s results.**
- The reason is the inner check, on data up to 2021: XGBoost V3 trained on
  `xgboost-earn`'s rows was 1.023 [1.001, 1.044] against `cc60-earn` over
  h1–20, XGBoost V3 on all its rows 1.000 (`XGBOOST_EARN_RESULTS.md` §6).
- But the variant was chosen after run 26: `xgboost-earn` is level with
  `cc60-earn` over h1–20 (1.004) and 1.1% worse at h20 (§1 there). A
  better result here is not a clean out-of-sample test.
- To limit this, nothing is fitted or chosen on 2022+ data. Tree settings,
  features and the forecast are `xgboost-earn`'s, and the row rule is fixed
  here from data up to 2021.

## 1. Question

> Does `xgboost-earn` improve when it also trains on the 2016–2017 rows
> whose scale does not depend on the earnings jump?

## 2. What changes, and what does not

- **Unchanged:** inputs (V3, same snapshots), the walk-forward (1,173
  origins per stock from 2021-12-31, horizons 1–20, refits every 20
  origins), the 34 features, the tree settings (depth 2, minimum child
  weight 100, 100 rounds), the target `y = 100·ln(P_{t+h}/P_t) / √V_{t,h}`
  and the forecast. Notation as in `XGBOOST_EARN_SPEC.md` §2.
- **At every backtest origin** `cc60-earn` has its 8 events, so the
  forecast's σᶜ, m, w and scale are `xgboost-earn`'s, which are
  `cc60-earn`'s.
- **Changed:** the training rows only (§3).

## 3. Training rows

### 3.1 The rule (§9 D1–D2)

A row at session `t` with a known target `t+h` and complete V3 features is
kept if either:
1. `cc60-earn` gives a forecast at `t` (8 past earnings sessions, 8 past
   estimate errors, 60 normal sessions): `xgboost-earn`'s rows, unchanged;
2. or it is an **early quiet row**: 60 normal sessions exist, at least one
   past earnings session and one past estimate error exist, and with the
   errors available `w_{t,h} = 0`, so the release cannot fall in
   `t+1 … t+h`.

On an early quiet row the scale is `σᶜ_t·√h` (`V_{t,h} = h·σᶜ_t²` at
`w = 0`), the same as `cc60-earn` would use if it had its 8 events: it
does not depend on m. So no early row carries a jump estimated from fewer
than 8 moves in its scale. Rows that may hold a release are still dropped
until 8 events exist.

`w_{t,h}` on early rows uses `cc60-earn`'s own timing rule
(`release_probabilities`, "errors") with the errors available in the price
history, as of `t`. It is the 8-event minimum that is relaxed, to 1, for
deciding `w = 0` on training rows only.

### 3.2 Rows kept

Per stock (h1 / h20), training rows up to 2020-06-30 (the inner check):

| rule | h1 | h20 |
|---|---|---|
| XGBoost V3 | 1,070 | 1,051 |
| `xgboost-earn` (8 events) | 569–608 | 550–589 |
| **+ early quiet rows, errors ≥ 1 (chosen)** | **1,002–1,040 (94–97%)** | **854–890 (81–85%)** |
| + early quiet rows, errors ≥ 4 | 817–854 | 726–757 |
| + early quiet rows, 8 errors from the 2014–2015 events (§9 D2 (iii)) | 879–914 | 757–800 |

Early rows are all before 2018-03-27, so the same numbers are added at
every backtest refit: at the first refit (2021-12-31) `xgboost-earn` has
949–988 rows at h1 and this rule 1,382–1,420 of 1,450.

### 3.3 How often a "quiet" row holds a release

The rule trusts few past errors. On data up to 2020-06-30, pooled over the
stocks, the share of `w = 0` rows whose window holds an actual earnings
session:

| rows | h1 | h5 | h20 |
|---|---|---|---|
| `cc60-earn`'s (8 errors) | 0.1% | 0.0% | 0.1% |
| early, errors ≥ 1 | 0.4% | 1.2% | 1.7% |
| early, errors ≥ 4 | 0.4% | 1.1% | 1.1% |
| early, 8 errors from 2014–2015 events | 0.2% | 0.3% | 0.4% |

At h20, about 25 of about 1,500 early quiet rows hold a release that their
scale omits. Its jump then sits unscaled in the target of a row labelled
`earn_w = 0`. Estimate errors in 2014–2021 ranged from −4 to 10 sessions;
the timing is reliable early, even from one error.

### 3.4 Features on early quiet rows

- `earn_w = 0` (it is `w_{t,h}`).
- `earn_size = ln(m_t / σᶜ_t²)` with m from the earnings moves available
  (at least one, §9 D3). It is noisy from few moves, but it is the same
  quantity, and on `w = 0` rows the scale does not use it.
- V3's 32 features: unchanged.

`training.json` records, per horizon and stock, the rows kept under each
part of the rule and the rows dropped.

## 4. Inner check (reported only)

As `XGBOOST_EARN_SPEC.md` §3.6: one fit on targets up to 2020-06-30, 361
validation origins per stock (2020-07-01 → 2021-12-31), data up to
2021-12-31 only, price-space scores against `cc60-earn`, split by earnings
window and per stock. Models: `xgboost-earn-early`, `xgboost-earn`,
`cc60-earn`. Also reported: the training rows of each part of the rule,
and the leaf diagnostic of the h1 trees. It decides nothing; the backtest
runs whatever it shows. Command: `make xgboost-earn-early-inner-check`.

## 5. Hypotheses, stated before any result

- **Against `xgboost-earn` (primary):** better over h1–20, by about 0.5–1%,
  mostly at h20 and outside release windows. On the inner split the row
  loss cost XGBoost V3 2.6% at h20 and 0.5% at h1; this rule recovers about
  60–90% of those rows, and the backtest's later refits lose a smaller
  share anyway (65–80% kept).
- **In release windows:** level with `xgboost-earn`. The rows that may hold
  a release are the same.
- **Against `cc60-earn`:** at h1 as `xgboost-earn` (about 0.99); over h1–20
  level, possibly slightly better.
- **MAE:** level with `xgboost-earn` and naive.

## 6. Comparison

Paired, V1 spec §5 metrics, 95% block-bootstrap intervals, all origins as
the headline and origins from 2024-07-01 too, per target year and stock:

- **Primary:** `xgboost-earn-early` against `xgboost-earn` (run 26), with the
  earnings-window split. It isolates the rows.
- **Secondary:** against `cc60-earn` (run 16), with the split.
- **Also:** against naive, with `cc60-earn`, XGBoost V3 and
  `xgboost-earn`; coverage and widths; feature-group gain.
- **Multiplicity:** two comparisons × 4 horizons × 2 windows, not adjusted.
- Commands: `make backtest-xgboost-earn-early`,
  `make report-xgboost-earn-early`, `make xgboost-gain-earn-early`.

## 7. Leakage review additions

Add to `XGBOOST_EARN_SPEC.md` §6:

| Risk | Mitigation |
|---|---|
| An early row's `w = 0` uses a release it could not know | `w` from `earn_next` and errors of estimates whose two sessions are on or before `t` (the as-of rule of `xgboost-earn`). Test: changing every row after `t` leaves the row's inclusion and values unchanged. |
| A forecast differs from `xgboost-earn`'s path | Test: with the same boosters, `predict` equals `xgboost-earn`'s. |
| The rule picks rows by their outcome | Inclusion depends on `w`, computed before `t+1`; the actual release only splits the reports. |
| A cached booster from `xgboost-earn` is reused | The cache key holds the model name and the row rule. |

## 8. Run record and cost

As `xgboost-earn` (`XGBOOST_EARN_SPEC.md` §7), with the row rule in the
config. About 45% more rows than `xgboost-earn` at h1 at the first refit, about
20% more at the last: a little slower than run 26's 302 s, about
5–6 minutes. Inner check: under a minute.

## 9. Decisions

The draft listed five open decisions with a recommended option for each.
The user confirmed every recommendation on 2026-12-18, before any code. No
option was scored on any data; the counts are from data up to 2021.

| # | Decision | Options | Chosen | Evidence |
|---|---|---|---|---|
| D1 | Which early rows | (A) quiet rows only (`w_{t,h} = 0`), scale `σᶜ√h`; (B) every early row, with m padded to 8 events by the normal variance, `m = (Σ r² + (8 − k)·σᶜ²)/8`; (C) every early row with at least 4 events and errors (`XGBOOST_EARN_SPEC.md` D4's rejected option) | **A** | A keeps every row's scale free of a jump estimated from few moves; B and C put such jumps into the scale of early release rows, the confusion `xgboost-earn`'s D4 avoided. A drops only the rows near a release (§3.2) |
| D2 | Timing on early rows | (i) the errors in the price history, at least 1; (ii) at least 4; (iii) 8 errors, including those of 2014–2015 events from the earnings snapshot | **(i)** | (i) keeps the most rows with 0.4–1.7% mislabelled (§3.3). (iii) is cleanest (0.2–0.4%) but needs the earnings events passed to the model, a new input path, and keeps about 30% fewer early rows. (ii) keeps fewer rows than (iii) and is no cleaner |
| D3 | `earn_size` on early quiet rows | from the moves available (at least one); missing (NaN, XGBoost's default branch); m padded as in D1 (B) | **Available moves** | The same quantity, noisy early. Missing values would let the trees single out 2016–2017 through the default branch, a split no backtest row can take. Padding mixes two definitions |
| D4 | Inner check | as §4, reported only; also select the rule by the inner check | **Reported only** | 18 months with about 30 releases, favouring mean reversion; `XGBOOST_EARN_SPEC.md` D7 |
| D5 | Name | `xgboost-earn-early`, version 1 | **`xgboost-earn-early`** | A new name, as `XGBOOST_EARN_SPEC.md` §3.5 requires of a variant |

## 10. Sources

- **Code:** `models/xgb_earn.py` (`earnings_asof`, `earn_rows`),
  `models/vol_baselines.py` (`release_probabilities`, `estimate_errors`,
  `MIN_EVENTS`), `data/inputs.py` (`earnings_timing`: earnings events are
  stored from 2014, so `earn_since` and `earn_next` exist from the first
  2016 session).
- **Results read:** `XGBOOST_EARN_RESULTS.md` (run 26 and its inner check).
- **Read-only checks on data up to 2021-12-31** (not committed): through
  `load_inputs_until(2021-12-31)`. Per stock: the first date with 8 errors
  counted from the 2014 events (2016-10-28 to 2016-12-20) and with 8 moves
  in the price history (2017-10-27 to 2017-12-19); the rows of §3.2 with
  `cc60-earn`'s minimum relaxed to 1 and 4; and §3.3's share of `w = 0`
  rows holding an actual release, to 2020-06-30. No forecast was made and
  nothing was scored.

## Changelog

| Date | Change | Reason |
|---|---|---|
| 2026-12-17 | Initial draft, before any code or run: `xgboost-earn-early`, `xgboost-earn` plus the 2016–2017 training rows that cannot hold a release, scaled by `σᶜ√h`; inner check; comparisons against `xgboost-earn` and `cc60-earn`; open decisions D1–D5. | `XGBOOST_EARN_RESULTS.md` §6: the 8-event rule cost XGBoost V3 about 2% over h1–20 on the inner split. Chosen after seeing run 26, as the caveat states. |
| 2026-12-18 | Decisions settled (§9), before any code: D1 A, early quiet rows only, scaled by `σᶜ√h`; D2 (i), timing from the errors in the price history, at least one; D3 `earn_size` from the moves available; D4 inner check reported only; D5 `xgboost-earn-early`, version 1. | The draft's recommendations, confirmed by the user. |
