# Volatility Baselines Specification

Four new baselines test two ideas from `IMPROVEMENT_RESEARCH.md`: an
explicit earnings jump (§3.1) and better estimates of normal volatility
(§3.2). They run next to `naive-vol60`. Like naive, their median is the
last close, so only the distribution differs. This file is written before
any of them is run. Later changes go in the changelog at the bottom, with
the reason.

**Status: decided.** The choices in §6 were confirmed by the user on
2026-12-16, after an independent review that used only published evidence
and data up to 2021-12-31. No backtest of these models has run.

## 1. Question

> Do intervals improve when earnings sessions are modelled as a separate
> jump, and when normal volatility is estimated better than by the
> 60-session close-to-close std?

`naive-vol60` matches XGBoost's CRPS averaged over horizons
(`NAIVE_VOL60_RESULTS.md`). Two things about it are known to be wrong:

- **It handles earnings badly.** Releases are a median of 63 sessions
  apart, so its 60-session window drops the last release's return just
  before the next one. At origins one session before a release, the window
  still held the previous release's return in only 19 of 115 cases in
  2016–2021 (data ≤ 2021-12-31, calendar positions only). The main session
  found 14 of 95 for 2022+ (calendar positions only, no prices). So
  the intervals are narrowest exactly when a release is about to come.
- **Its shape is wrong at h1:** too wide in the centre, slightly too narrow
  in the tails (`NAIVE_VOL60_RESULTS.md` §3).

## 2. Data

Everything in `V1_EXPERIMENT_SPEC.md` §2–§8 and `V3_EXPERIMENT_SPEC.md` §2
applies unless this file says otherwise.

- **Input version: V3.** The models need V3's `earn_since` and `earn_next`
  (V3 spec §2). They read the open, high, low and close too. They ignore
  volume, the S&P 500 and VIX.
- `naive-vol60` is already defined under V3 (`make backtest-v3-baselines`).
  Its V3 forecasts equal its V1 forecasts.
- Same snapshots and hashes as V3: bars `80e8a054…`, market `0c9dae90…`,
  earnings `2c7d9823…`.
- Same walk-forward as V1: 1,173 daily origins per stock from 2021-12-31,
  horizons 1–20, expanding history from 2016-01-04, 9 quantiles.

**Notation.** All returns are daily log returns ×100. For session `i`, with
`O, H, L, C` its open, high, low and close and `C₋₁` the previous close:

- `r_i = ln(C_i / C₋₁)`, the close-to-close return;
- `o_i = ln(O_i / C₋₁)`, the opening gap;
- `u_i = ln(H_i / O_i)`, `d_i = ln(L_i / O_i)`, `c_i = ln(C_i / O_i)`.

**Earnings sessions** are the history rows with `earn_since = 0`: the first
session whose close follows a release (`DATA.md`). An earnings session's
move is its own `r_i`. It holds the whole reaction: the overnight gap of an
after-close release and the session of a before-open one. Each row's
`earn_since` is computed from the events up to that row only (V3 spec §5).

**Normal sessions** are all other sessions. The first row of the history
has no previous close and is not used.

## 3. Models

### 3.1 What every model shares

Each model splits the variance of the `h`-session log return into two
parts.

**Normal variance.** `N(j)` is the variance of `j` normal sessions, from
one estimator per model (§3.2). Earnings sessions are left out of every
estimator: of the window estimators, the HAR fit and the GARCH fit.

**The earnings jump.**
- The release session's variance is `m_e`, the mean of `r_i²` over every
  past earnings session in the history (from 2016; no mean subtracted).
  It **replaces** one normal session's variance, so a window with the
  release has variance `N(h − 1) + m_e`, and one without has `N(h)`.
- `m_e` is recomputed at every origin, from events with a session on or
  before the origin only. A stock has 24 such events at the first origin
  (2016–2021) and about 43 at the last.
- A forecast needs at least 8 past earnings sessions and 8 past estimate
  errors (below). In the backtest the minimum is 23. Fewer stops the run.

**Where the release falls.** The release is placed with V3's estimated next
session, never with an announced date:
- An estimate error is measured for each pair of consecutive past earnings
  sessions `a < b`, both in the history: `b − (a + earn_next_a)` in
  sessions, where `earn_next_a` is the estimate made at `a`. Both sessions
  are on or before the origin, so these are past events only.
- At origin `t`, with `a` the last earnings session, the estimated next
  release lies `D = a + earn_next_a − t` sessions ahead (≤ 0: overdue).
- The release session is `K = D + e` for each past error `e`. Values with
  `K ≤ 0` are dropped, because the release has not come by `t`. `P(K = k)`
  is the share of the remaining values equal to `k`. If none remains, the
  release is expected at `t + 1`.
- The probability that the window `t+1 … t+h` holds the release is
  `w_h = P(K ≤ h)`. There is at most one: releases are at least 42
  sessions apart (`DATA.md`).
- Each stock uses its own past errors.

**Predictive distribution** (cc60, gk60, HAR). The `h`-session log
return is a zero-mean two-part Gaussian mixture:

```text
F_h(x) = w_h · Φ(x / √(N(h−1) + m_e)) + (1 − w_h) · Φ(x / √N(h))
```

- The jump is Gaussian. With `w_h` 0 or 1 this is one Gaussian.
- Quantile `τ` is the root of `F_h(x) = τ`, found by bisection (80 steps).
  The mixture is symmetric, so the median is exactly 0 and
  `q_{1−τ} = −q_τ`.
- Prices: `P_t · exp(q_τ / 100)`. The median is `P_t`, as for naive, and
  relative MAE is 1 by construction.

GJR-GARCH has its own distribution (§3.2.4).

### 3.2 The four models

All are per stock (none pooled), version 1, no GPU.

#### 3.2.1 `cc60-earn`: the earnings treatment alone

- Normal variance: `N(j) = j · σ²`, where `σ²` is the sample variance
  (n − 1) of `r_i` over the **last 60 normal sessions** up to `t`. This is
  `naive-vol60`'s `σ_t²` with earnings sessions taken out of the window.
- Recomputed at every origin. Nothing is fitted.
- Without an earnings session among the last 60 returns and with `w_h = 0`,
  it equals `naive-vol60` exactly (tested).

#### 3.2.2 `gk60-earn`: Garman-Klass with the opening gap

- Per session (TTR's `gk.yz`):
  `v_i = o_i² + ½(u_i − d_i)² − (2 ln 2 − 1)·c_i²`.
- `σ_gk² = (1/60) Σ v_i` over the last 60 normal sessions.
- **Rescaled to the close-to-close level** (§6, D8): `σ² = σ_gk² · ρ`, with
  `ρ` the mean of `r_i²` over the mean of `v_i`, both over **every** normal
  session in the history up to `t`. `N(j) = j·σ²`. So the range estimate
  supplies the dynamics and the stock's own close-to-close moves the
  level. On 2016–2021 data `1/ρ` was FDS 1.20, HAE 0.88, JJSF 1.11,
  NVDA 0.97, XOM 1.08.
- `v_i ≥ 0` always, because `|c_i| ≤ u_i − d_i`.
- Plain Garman-Klass has no `o_i²` term. It estimates open-to-close
  variance and assumes no opening gaps. The target is the close-to-close
  move, and the gap is 16–43% of the close-to-close variance of these
  stocks (normal sessions, 2016–2021), so the gap term is kept (§6, D7).

#### 3.2.3 `har-earn`: HAR, horizon by horizon

Corsi's HAR (2009) regresses future volatility on its daily, weekly
(5-session) and monthly (22-session) averages.
- Series: the normal sessions only, in order, as if earnings sessions did
  not exist.
- Regressors at normal session `s`: `v_s`, the mean of `v` over the last 5
  and the last 22 normal sessions, with `v` the Garman-Klass-with-gap term
  of §3.2.2, plus an intercept.
- Target, one regression per `j = 1 … 20`: `y_s(j)`, the mean of `r²`
  over the next `j` normal sessions. The target is close-to-close, so the
  fit also maps the range-based regressors onto the close-to-close scale.
- Fitted by OLS on every row with all 22 regressor values and all `j`
  target sessions in the history. History expands from 2016.
- Refit at every origin (§6, D9): 1,173 OLS fits per stock, each in
  milliseconds.
  Between refits the coefficients stay fixed and the regressors come from
  the latest history.
- `N(j) = j·ŷ(j)`, with `ŷ(j)` the forecast at the last normal session up
  to `t`; `N(0) = 0`. A forecast `ŷ(j) ≤ 0` is replaced by the training mean
  of `y(j)`.
- Differences from Corsi: the variance, not its square root (Corsi
  presents the model in volatility and notes the variance form as an
  analogue); a range-based daily term in place of intraday realized
  variance; direct regressions per horizon; an expanding window.
- Parameters: 4 per horizon per stock, estimated at each refit from data up
  to the refit date. Nothing else is chosen.

#### 3.2.4 `gjrt-earn`: GJR-GARCH(1,1) with Student-t errors

- Model (`arch` 9.0.0, `arch_model(mean="zero", vol="GARCH", p=1, o=1,
  q=1, dist="t", rescale=False)`):
  `r_s = σ_s·z_s`, `σ²_{s+1} = ω + (α + γ·1{r_s < 0})·r_s² + β·σ²_s`,
  with `z_s` a Student-t with `ν` degrees of freedom, scaled to unit
  variance. Zero mean, matching the median of every other baseline.
- Fitted by maximum likelihood on the normal sessions' returns only, in
  order (earnings sessions removed from the sequence). Per stock, expanding
  from 2016, refit every 20 origins (59 refits per stock). If the optimizer
  reports non-convergence, the previous fit is kept and the date is counted
  (MLflow metric `failed_fits/<ticker>`, reported in the results); only a
  failure of a stock's first fit stops the run (§6, D13).
- Between refits: the fixed parameters filter the latest normal returns to
  give `σ²` for the next session.
- **Predictive distribution, by simulation** (10,000 paths per origin):
  - each path runs the GJR recursion with t draws for 20 normal sessions;
  - each path draws its release session `K` from §3.1's probabilities
    and a Gaussian jump `J ~ N(0, m_e)`;
  - the `h`-session return is the sum of the first `h − 1{K ≤ h}`
    normal-session returns, plus `J` if `K ≤ h`;
  - quantiles are numpy's linear empirical quantiles per horizon, then
    shifted so the median is exactly 0 (the median is `P_t`);
  - the seed comes from a sha256 of the history, so a resumed run gives
    the same forecasts.
- So this model differs from `cc60-earn` in its dynamics (reaction to
  shocks, more to falls, and reversion to the long-run level) and in its
  shape (t tails at h1, skew from the GJR term at long horizons).

### 3.3 Hypotheses, stated before any result

- **`cc60-earn` against `naive-vol60` (idea §3.1):**
  - In windows that hold a release, CRPS improves at every horizon. The
    jump is large: on 2016–2021 data, a stock's root mean square earnings
    move was 1.6 (XOM) to 3.8 times its normal daily std.
  - In windows without a release it improves too, or stays level: for
    about 60 sessions after each release `naive-vol60` keeps that release's
    move in its window, and `cc60-earn` does not.
  - At h1 the timing is uncertain (§6, D2), so the gain there is smaller
    than at h5 and h20.
- **`gk60-earn` against `cc60-earn`:** slightly better. It estimates from
  more information per session, and its level is now matched to
  close-to-close moves (D8). This was written after the inner check (§6.1),
  which showed the same direction.
- **`har-earn` against `cc60-earn`:** level at h1, better at h20, where
  reversion toward the long-run level matters most.
- **`gjrt-earn` against `cc60-earn`:** better at h1 (heavier tails, a
  faster reaction to shocks), no better at h20.
- **MAE:** exactly level with naive for all four.

## 4. Comparison

- **Primary: each of the four against `naive-vol60` under V3**, paired on
  the same origins (`report --baseline naive-vol60 --input-version V3
  --earnings-windows`):
  - relative CRPS at h1, h5, h20 and h1–20, with V1's 95% block-bootstrap
    intervals;
  - split by whether the window `t+1 … t+h` holds an actual earnings
    session (V3 spec §4). Actual sessions only split the scores; no model
    sees them;
  - all origins as the headline; origins from 2024-07-01 reported too, as
    in V2 and V3.
- **Secondary: `gk60-earn`, `har-earn` and `gjrt-earn` against
  `cc60-earn`**, with the same split. They share the earnings
  treatment, so this isolates the normal-volatility estimate (idea §3.2).
- **Also:** all four, `naive-vol60` and XGBoost V3 against naive, and
  coverage, tail exceedance and width (V1 spec §5.2).
- **Descriptive only: each of the four paired against XGBoost V3** (stored
  under V3, run 15), with the earnings-window split. It asks whether a
  model with no trained trees matches XGBoost now that both use the
  earnings timing. No hypothesis is stated and it is not one of the
  primary intervals.
- A difference counts only if its 95% interval excludes 1, as in V1. The
  primary comparison has 4 models × 4 horizon columns, so one interval
  excluding 1 by chance is possible. The results say so.
- Commands: `make backtest-vol-baselines`, then `make report-vol-baselines`.

## 5. Leakage review additions

These add to V1 spec §7 and V3 spec §5:

| Risk | Mitigation |
|---|---|
| Earnings sessions used before they happened | Only history rows (≤ `t`) with `earn_since = 0` are used, to exclude sessions and to size the jump. Each row's `earn_since` comes from events up to that row (V3 spec §5 test). |
| Release dates used before they were announced | The release is placed with `earn_next` (estimated from past events) and errors of past estimates whose release is on or before `t`. Announced dates are never read. Tested on hand-built timing. |
| HAR or GARCH fitted on data after the refit date | `fit` receives rows up to the refit date only (runner). HAR targets are built inside that history. |
| Random draws depend on the future | The GARCH seed is a hash of the history up to `t`. |
| Choices made on backtest data | None. Every fixed value is from a source or from `naive-vol60` (the 60-session window). The observations in this file come from data ≤ 2021-12-31, apart from the main session's calendar count for 2022+ (§1), which holds no prices or forecasts. |
| Choices shaped by results already seen | `naive-vol60`'s results (2022+) were seen before this spec, and its h1 shape motivates trying t errors. The hypotheses are stated before any of these four models is run on 2022+ data. |

## 6. Decisions

The draft listed 15 protocol choices. An independent review decided each
from published evidence or from data up to 2021-12-31 only, with the scoring
rule written down before any scoring: the draft's option against one
alternative, CRPS over h1–20 on the V1 inner split, V1's paired block
bootstrap; if the 95% interval includes 1, the draft's option stays. The
user confirmed the result on 2026-12-16. Relative CRPS below is the
alternative ÷ the draft's option on the inner split.

| # | Decision | Chosen | Decided by |
|---|---|---|---|
| D1 | Input version | V3 | simplicity: V3 already has the earnings timing |
| D2 | Release timing | Mixture over past estimate errors (§3.1) | inner split: the point estimate was worse, 1.0025 [1.0010, 1.0043]; 2.3% worse at h1, mostly by adding a jump on days without a release |
| D3 | Whose estimate errors | Each stock's own | calendar data up to 2021: the stocks' errors differ (XOM and JJSF within ±1 session 78% of the time, NVDA 35%) |
| D4 | Jump size | Mean squared move of all past earnings sessions | inner split: scaling past moves by today's volatility was worse, 1.0195 [1.0068, 1.0317], 7% worse in release windows |
| D5 | Jump shape | Gaussian | Dubinsky & Johannes (2006) model the earnings jump as normal; resampling has only 24–43 values |
| D6 | Excluded sessions | The earnings session only | simplicity |
| D7 | Garman-Klass form | With the opening-gap term | correctness: the gap is 16–43% of close-to-close variance here |
| D8 | Range estimator level | **Rescaled to the close-to-close level** (§3.2.2); changed from the draft | inner split: 0.9947 [0.9911, 0.9990]; better for FDS, JJSF and XOM, worse for HAE (1.005) |
| D9 | HAR form | Variance, OLS, per stock, direct, expanding; **refit at every origin**; changed from the draft (every 20) | Audrino & Chassot (2024), read in full: refit frequency matters most, and they do not show rolling windows beat expanding ones. Inner split: refit rate made no difference (1.0000 [0.9999, 1.0002]); a rolling 1,000-session window was worse (1.0044 [1.0009, 1.0084]) |
| D10 | HAR inputs | Range term as regressor, `r²` as target | theory: a noisier regressor biases the coefficients toward 0 |
| D11 | GARCH distribution | Its own simulated distribution | project rule: a model's native uncertainty (V1 spec §4) |
| D12 | GARCH median | Shift all simulated quantiles | simplicity |
| D13 | GARCH non-convergence | **Keep the previous fit and count it**; stop only if a stock's first fit fails; changed from the draft (stop the run) | protocol: avoids a mid-run amendment. 0 of 95 inner refits failed |
| D14 | Model list | **Four**: `yz60-earn` dropped; changed from the draft | inner check: it matched `gk60-earn` to three decimals on every summary score, so it would add a comparison and no information |
| D15 | Inner check | Run, reported only (§6.1) | as V2 and V3 |
| + | XGBoost V3 comparison | Added, descriptive only (§4) | a comparison, not a model choice |

**Not adopted:** a log-variance HAR (Brini, 2026, reports a variance-form HAR
5–19% worse than log-HAR on realized variance; here the target is daily
`r²`, which needs its own back-transform, so it would be a separate model)
and shrinking each stock's jump toward a pooled value (the stocks' jumps
differ, 1.6 to 3.8 times their normal daily std, and it adds a free
parameter).

### 6.1 Inner check (reported only)

The four and `naive-vol60` on the V1 inner validation origins (all 20
forecast sessions between 2020-07-01 and 2021-12-31), with every snapshot
cut at 2021-12-31 on read (`make vol-baselines-inner-check`). Relative CRPS
against `naive-vol60`, final settings:

| model | h1 | h5 | h20 | h1–20 |
|---|---|---|---|---|
| cc60-earn | 0.995 [0.987, 1.001] | 0.987 [0.972, 1.002] | 0.990 [0.973, 1.007] | 0.986 [0.971, 1.001] |
| gk60-earn | 0.980 [0.967, 0.996] \* | 0.974 [0.957, 0.995] \* | 0.976 [0.956, 1.002] | 0.974 [0.957, 0.996] \* |
| har-earn | 0.971 [0.948, 0.999] \* | 0.972 [0.943, 1.008] | 0.963 [0.933, 1.002] | 0.964 [0.938, 0.998] \* |
| gjrt-earn | 0.968 [0.939, 0.997] \* | 0.973 [0.941, 1.008] | 0.963 [0.937, 0.994] \* | 0.968 [0.942, 0.997] \* |

The period is 18 months of falling volatility after COVID, with about 30
earnings releases. Models that revert toward the long-run level are
favoured in such a period, so this is a hint, not a result.

## 7. Sources

Formulas were taken from these sources and checked against hand-computed
values in `tests/test_vol_baselines.py`.

- **Corsi, F. (2009).** *A simple approximate long-memory model of realized
  volatility.* Journal of Financial Econometrics 7(2), 174–196. Read in
  full ([copy](https://statmath.wu.ac.at/~hauser/LVs/FinEtricsQF/References/Corsi2009JFinEtrics_LMmodelRealizedVola.pdf)):
  - eq. (4): the weekly value is the mean of the last 5 daily values; the
    monthly one covers 22 working days;
  - eq. (8): `RV_{t+1} = c + β_d RV_t + β_w RV_t^(w) + β_m RV_t^(m) + ω`,
    fitted by OLS;
  - the model is presented "for the realized volatility (i.e., the
    square-root transformation of the variance), but analogous models could
    be written for the variance or for its logarithmic transformation";
  - out of sample, it is re-estimated daily on a moving window of 1,000
    observations (Table 5 notes).
- **TTR reference manual, `volatility()`** (R package, CRAN):
  [search.r-project.org/CRAN/refmans/TTR/html/volatility.html](https://search.r-project.org/CRAN/refmans/TTR/html/volatility.html).
  The formulas for Garman-Klass and Garman-Klass-Yang-Zhang (`gk.yz`),
  and for Rogers-Satchell and Yang-Zhang (used in the draft only), with `1/n` for the range terms, `1/(n − 1)` for
  `σ_o²` and `σ_c²`, `k = (α − 1)/(α + (n + 1)/(n − 1))`, and `α = 1.34` by
  default.
- **Kempthorne, P. (2024).** *Case study: estimating historical volatility
  of the S&P 500.* MIT OpenCourseWare 18.642, Fall 2024, lecture 17
  ([PDF](https://ocw.mit.edu/courses/18-642-topics-in-mathematics-with-applications-in-finance-fall-2024/mit18_642_f24_lec17_2.pdf)).
  The same formulas. It states that Garman-Klass assumes zero drift and no
  opening jumps, that the `gk.yz` extension allows for opening jumps, and
  that Yang-Zhang is independent of drift and opening gaps.
- **Meilijson, I. (2011).** *The Garman-Klass volatility estimator
  revisited.* REVSTAT ([arXiv:0807.3492](https://arxiv.org/abs/0807.3492)).
  It restates Garman and Klass's best analytic estimator as
  `0.511(h − l)² − 0.019(c(h + l) − 2hl) − 0.383c²`, efficiency 7.4
  against `(close − open)²`. The form used here (and in TTR) is the
  simplified `½(h − l)² − (2 ln 2 − 1)c²`.
- **Audrino, F. & Chassot, J. (2024).** *HARd to beat: the overlooked
  impact of rolling windows in the era of machine learning.*
  [arXiv:2406.08041](https://arxiv.org/abs/2406.08041). Read in full by the
  decision review: refitting often matters most; longer windows are better;
  rolling windows are not shown to beat expanding ones (D9).
- **Dubinsky, A. & Johannes, M. (2006).** *Earnings announcements and
  equity options.* Columbia working paper
  ([PDF](https://business.columbia.edu/sites/default/files-efs/pubfiles/6051/DJ_2006.pdf)).
  Read by the decision review: a normally distributed jump on each earnings
  date on top of normal volatility (D5).
- **`arch` 9.0.0.** The GJR parameterization is checked in the tests
  against `arch`'s own analytic variance forecast.
- **Not read:** Garman & Klass (1980), Rogers & Satchell (1991), Yang &
  Zhang (2000) and Glosten, Jagannathan & Runkle (1993) themselves. They
  are paywalled. Their formulas are taken from TTR and the MIT notes, which
  cite them. No number from these papers is used.

## Changelog

| Date | Change | Reason |
|---|---|---|
| 2026-12-16 | Initial draft, before any run of these models: five baselines under V3 (`cc60-earn`, `gk60-earn`, `yz60-earn`, `har-earn`, `gjrt-earn`), each normal volatility from non-earnings sessions plus an earnings jump placed with V3's estimated release and past estimate errors. Primary comparison against `naive-vol60` with the earnings-window split. Open decisions D1–D15 await the user. | `IMPROVEMENT_RESEARCH.md` §3.1 and §3.2. `naive-vol60` drops the last release from its window just before the next one, and its Gaussian shape is wrong at h1. |
| 2026-12-16 | Decisions settled (§6), before any backtest of these models: D8 rescales `gk60-earn` to the close-to-close level; D9 refits HAR at every origin; D13 keeps the previous GARCH fit on non-convergence and counts it; `yz60-earn` dropped (four models); XGBoost V3 added as a descriptive comparison; inner check run and reported (§6.1); the `gk60-earn` hypothesis rewritten after the inner check. | Independent review on published evidence and data ≤ 2021-12-31 only; confirmed by the user. |
