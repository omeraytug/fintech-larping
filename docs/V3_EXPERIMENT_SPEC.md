# V3 Experiment Specification

V3 adds information that is not in a stock's own prices to V2's open, high,
low, close and volume (Decision #4): the market's level and expected
volatility (S&P 500 and VIX) and the timing of the stock's earnings releases.
This file fixes what changes for V3. It is committed before any V3 model is
trained or run. Later changes go in the changelog at the bottom, with the
reason.

## 1. Question

> Does information about the market and about the stock's earnings calendar
> improve forecasts of the close, and at which of the 1-, 5- and 20-session
> horizons?

So far every model is level with naive on the median, and the only CRPS gain
comes from scaling intervals by recent volatility (`NAIVE_VOL60_RESULTS.md`).
Volume added nothing (`XGBOOST_V2_RESULTS.md`). V3 tests information aimed at
the intervals: the market's forward-looking volatility (VIX) and whether an
earnings release is likely inside the forecast window.

## 2. Data

Everything in `V1_EXPERIMENT_SPEC.md` §2–§8 and `V2_EXPERIMENT_SPEC.md` §2
applies unless this file says otherwise. V3 runs read three frozen files and
verify each hash (`DATA.md`):

| Dataset | File | sha256 |
|---|---|---|
| Stock bars (as V1, V2) | `bars_20160101_20261002.parquet` | `80e8a054424d868cfd4c6ae291948f63a9ccc309aac0ca4707f256346e01b4e3` |
| S&P 500 and VIX | `market_20160101_20261002.parquet` | `0c9dae9052aa0eb39ad5fff16ed3be60d1e65a0136710f771dc561ea96acbed5` |
| Earnings releases | `earnings_20140101_20261002.parquet` | `2c7d9823a3ed9959e2b51b24b34ba4c8aa5ed4941120b4b0dc1aeefdb8aedbc3` |

The market file covers exactly the bars' 2,703 sessions. The earnings file
holds 51 releases per stock from 2014, timing only, each mapped to the first
session whose close follows the release (`DATA.md`).

### Inputs

The V3 input of a stock is one frame per session `t`, holding the stock's
`open`, `high`, `low`, `close` and `volume` and four more columns:

- `market_close`: the S&P 500 (`^GSPC`) close;
- `vix_close`: the VIX close;
- `earn_since`: the number of sessions from the stock's last earnings
  session on or before `t` to `t` (0 on an earnings session);
- `earn_next`: the number of sessions from `t` to the **estimated** next
  earnings session, 0 if the estimate is on or before `t`.

The next session is estimated from past events only, because release dates
are announced just 15–21 sessions ahead (`DATA.md`), often less than the
20-session horizon. With `e_1 … e_n` the stock's earnings sessions on or
before `t`, the next one is estimated as the first session on or after
`e_{n−3}` + 364 days, which is the same quarter a year earlier, on the same
weekday. Over 2016–2026 this estimate is off by a median of 0 sessions,
within 5 for 95% of the 215 events and at most 10. This measures the
calendar only: no price or return was looked at.

`earn_since` and `earn_next` at `t` are computed from the events with an
earnings session on or before `t` only. A release after the close of `t`
counts on `t + 1` and is not used at `t`, even though it is public by the
evening.

### Timing

The convention of V1 is unchanged: forecasts are made after the close of
`t`, from information up to `t`. The S&P 500 closes with the stocks at
4:00 pm. VIX is calculated during Cboe's regular session, 8:30 am to
3:15 pm Central time, which is 4:15 pm Eastern
([Cboe VIX methodology](https://cdn.cboe.com/resources/vix/VIX_Methodology.pdf)).
Its close is therefore known the same evening, before any target session
opens.

## 3. Models

V3 starts with XGBoost, as V2 did. Every other model gets its V3
configuration here, before its run.

- **Baselines:** naive and `naive-vol60` are run again under V3. They use the
  close only, so their forecasts equal their V1 forecasts. They are stored
  under V3 so that the report scores V3 models against them.
- **XGBoost (V3), fixed 2026-12-09 before any V3 training:**
  - Everything as in XGBoost V2 (V2 spec §3): the target, the 19 OHLC and 3
    volume features, the pooled refits every 20 origins, the training rows,
    and V1's tree settings (maximum depth 2, minimum child weight 100,
    100 rounds).
  - **Plus 8 market features**, at origin `t`, with `S` the S&P 500 close,
    `r^S` its daily log returns ×100, `σ^S_t` the std of its last 60
    `r^S` (as `σ_t` is for the stock), and `X` the VIX close:
    - `mkt_ret1`, `mkt_ret5`, `mkt_ret20`: `100·ln(S_t / S_{t−k})`
      ÷ (`σ^S_t`·√k), the market's recent moves, as `ret{k}` is for the
      stock;
    - `mkt_vol20`: the std of the last 20 `r^S` ÷ `σ^S_t`;
    - `corr60`: the correlation of the stock's and the market's daily log
      returns over the last 60 sessions;
    - `vix_stock = ln(X_t / (σ_t·√252))`: the market's expected volatility
      against the stock's recent volatility, both annualized, in percent;
    - `vix_market = ln(X_t / (σ^S_t·√252))`: the same against the market's
      recent volatility;
    - `vix_change5 = ln(X_t / X_{t−5})`: the VIX move over the last week.

    All are returns, ratios or correlations, never a level, and they use
    only the last 61 sessions, like V1's features.
  - **Plus 2 earnings features:** `earn_since` and `earn_next` as defined
    in §2. They come precomputed in the input, because the estimate looks a
    year back, beyond the 61-session window; each value depends only on
    events up to its own session.
  - 32 features in all. Every V1 and V2 training row is a V3 training row
    and vice versa, so the only difference between V2 and V3 is the 10 new
    features.
  - **The tree settings are not selected again**, for the reason given in
    the V2 spec: they were chosen on data up to 2021-12-31, and keeping them
    isolates the information.
  - **Not included**, decided now:
    - EPS estimates and surprises: Yahoo revises them after the fact
      (`DATA.md`).
    - Release dates as announced: not point-in-time (§2).
    - Sector ETFs: one per stock, so the pooled model could only learn them
      as a ticker identifier. They are tested only if market context helps.
    - The size of past earnings moves: it needs prices from a year back,
      which would drop the first year of training rows and confound the
      comparison with V2.
  - **Hypothesis**, stated before any V3 result:
    - VIX looks forward, while `σ_t` looks 60 sessions back. If it helps,
      intervals should be better when volatility changes, so CRPS should
      improve at every horizon, most at long ones.
    - A release inside the forecast window widens the spread of outcomes.
      If the earnings features help, the CRPS gain should concentrate in
      windows that contain a release (diagnostic in §4).
    - No change in MAE is expected: neither source says which way a stock
      will move.
  - **Inner check, reported only:** on the V1 inner split (training targets
    up to 2020-06-30, validation origins 2020-07-01 → 2021-12-31), the
    validation CRPS of the fixed settings with the V2 and with the V3
    features, seed 0, averaged over the 20 horizons. It selects nothing, and
    the backtest runs whatever it shows.

## 4. Comparison

- **Primary: XGBoost V3 against XGBoost V2**, paired on the same origins
  (`report --baseline xgboost --baseline-input-version V2`). The setup is as
  in the V2 spec:
  - relative CRPS and relative MAE at h1, h5, h20 and h1–20, with the V1
    bootstrap intervals;
  - all origins as the headline, and origins from 2024-07-01 reported too.
- **Also:**
  - XGBoost V3 against `naive-vol60` and naive under V3. `naive-vol60` is
    the bar XGBoost has to clear: it matches XGBoost V1's CRPS averaged over
    horizons;
  - XGBoost V3 against XGBoost V1.
- **Diagnostics**, defined now and reported whatever they show:
  - **Earnings windows:** XGBoost V3's relative CRPS against XGBoost V2, split
    by whether the window `t+1 … t+h` contains an actual earnings session.
    The actual sessions are used only to split the scores, never as an
    input.
  - **Feature groups:** the share of XGBoost V3's total gain from the OHLC,
    volume, market and earnings features, at the last refit and averaged
    over all refits.
- A difference counts only if its 95% interval excludes 1, as in V1.

## 5. Leakage review additions

These add to V1 spec §7:

| Risk | Mitigation |
|---|---|
| Earnings dates used before they were announced | Only events whose earnings session is on or before the origin are used. The next date is estimated from past events (§2). A test recomputes both columns with the events cut at each session and compares. |
| Yahoo's EPS values revised after the fact | Not stored (`DATA.md`). |
| VIX closes after the stocks | Its session ends at 4:15 pm ET, 15 minutes after the stocks, so it is known before the first target session opens (§2). |
| Market data on days the stocks did not trade | Dropped at ingest. The market file covers exactly the bars' sessions. |
| The index contains some of the stocks (NVDA, XOM) | Only values up to `t` are used, so this is not look-ahead. |

## Changelog

| Date | Change | Reason |
|---|---|---|
| 2026-12-09 | Initial specification, written before any V3 model was trained:<br>• V3 inputs: V2 plus the S&P 500 and VIX closes and two earnings-timing columns from past events only.<br>• The baselines under V3.<br>• The XGBoost V3 configuration: V2 plus 8 market and 2 earnings features, with V1's tree settings.<br>• The inner check.<br>• The paired comparison against XGBoost V2, with two diagnostics. | V2 found nothing in volume. V3 brings the first information that is not in the stock's own prices. Dates announced in advance are not point-in-time, so only past events are used (`DATA.md`). |
