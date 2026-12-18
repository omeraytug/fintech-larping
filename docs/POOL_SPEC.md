# Training on a pool of stocks: Specification

Two new models, both trained on the five project stocks plus about 500
other US stocks, both forecasting only the five:
- **`xgboost-earn-pool`**: `xgboost-earn` (`XGBOOST_EARN_SPEC.md`, run 26)
  with the pooled training rows. Same features, target and forecast; tree
  settings chosen again (§4).
- **`mlp-earn-pool`**: a neural network (multilayer perceptron) with
  exactly the same inputs, target, loss and training rows as
  `xgboost-earn-pool`. Only the learner differs.

When either model forecasts NVDA it reads NVDA's data alone, exactly as
`xgboost-earn` does. The other stocks are only training examples.

This file is written before any data is fetched, any code is written or
any model is run. As `XGBOOST_EARN_SPEC.md` requires of a variant, each
model has its own name and is declared before its run. Later changes go in
the changelog at the bottom.

**Status: decided.** The user confirmed the recommended option for every
decision in §9 on 2026-12-18: D1–D8 (the pool and `xgboost-earn-pool`),
then D9–D12 (`mlp-earn-pool`, added at the user's request). No price
data has been fetched, and no model has been coded, trained or run. Read
so far: the three N-PORT filings and OpenFIGI's ticker answers (§2.1).

**Caveat: chosen after seeing 2022+ results.**
- The idea is `IMPROVEMENT_RESEARCH.md` §3.5, written before V3. But it
  was picked now, after `xgboost-earn` (run 26) and `xgboost-earn-early`
  (run 27) came out level with `cc60-earn` over h1–20. The MLP was added
  at the same time.
- The reason for it comes from data up to 2021: the inner validation chose
  the simplest trees in its grid, and every step up in capacity scored
  worse (`XGBOOST_RESULTS.md` §2). With few rows, that is what a model
  short of data does.
- To limit the post-hoc choice: nothing is fitted or chosen on 2022+
  data. The stock list is fixed from information dated 2021-12-31 (§2.1),
  and all tuning uses the V1 inner split (§4).

## 1. Questions

> 1. Does `xgboost-earn` forecast the five stocks better when it learns
>    from about 100 times more rows of the same kind, from other US
>    stocks?
> 2. On those rows, does a neural network beat the trees?

A row is one stock on one session: its own scale-free features, the
market's, its own earnings timing and jump, and its own scaled move
(`XGBOOST_EARN_SPEC.md` §3).

## 2. Data

### 2.1 The stock list (D1, D2)

- **Source:** the holdings of the iShares Core S&P 500, S&P Mid-Cap and
  S&P Small-Cap ETFs (IVV, IJH, IJR) on 2021-12-31, from their Form
  N-PORT filings with the SEC. These are dated, public and filed at the
  time, so the list uses no information after 2021. Together the three
  funds hold the S&P Composite 1500. The filings (report period
  2021-12-31, all filed 2022-02-25): IVV 0001752724-22-046281 (505 stock
  positions), IJH 0001752724-22-046262 (400), IJR 0001752724-22-046380
  (602). iShares' own dated holdings files could not be downloaded
  (2026-12-18), so there is no cross-check.
- **Not used:** today's index lists (they select on survival to 2026 and
  on later index joins) and Wikipedia's change lists (the S&P 500 page has
  none; the 400 list is labelled "Selected", the 600 list starts in 2020;
  read 2026-12-18).
- **Units:** one per company. A company with two share classes in the
  filings (6 cases, such as Alphabet) keeps the class with the larger
  position value; a stock held by two funds (one case) belongs to the
  fund with the larger position. The filings identify stocks by CUSIP and
  ISIN only, without tickers.
- **Sample:** 500 companies drawn at random with a fixed seed, in
  proportion to the three indexes (about 167 large, 133 mid, 200 small),
  from the 2021 list itself, before any ticker is looked up. The five
  project stocks are left out of the draw. The five are two large, two
  mid and one small cap, so the pool keeps their mix.
- **Tickers, for the 500 only:** the current US ticker that OpenFIGI
  gives for the 2021 ISIN. Where it gives none, a ticker set by hand (the
  current one if the company still trades, else its 2021 ticker), with a
  note, in `pool/ticker_overrides.csv`. Each ticker is committed with its
  source.
- **Price check:** a ticker is accepted only if Yahoo's close on
  2021-12-31, adjusted for the splits Yahoo lists after that date, is
  within 1% of the filing's price (position value ÷ shares held). A wrong
  ticker, or one now used by another company, fails it, and the company
  counts as lost (§2.2). The hand-set notes are not evidence; this check
  is.
  A 2021 ISIN often stops resolving while the company still trades (a
  stock split, a move of its legal home, a new holding company): on
  2026-12-18, 1,231 of the 1,506 ISINs gave a current US ticker directly.
- **Committed:** the three filings, the list of companies, the seed, the
  500 drawn and their tickers with sources, in `pool/` at the top of the
  repository (`data/` is not under version control).

### 2.2 Survivorship

Yahoo Finance has no data for delisted stocks. A stock in the 2021 list
that was acquired or delisted by 2026 has no bars, and leaves the pool.
- Those stocks are counted and listed in the ingestion record, by
  reason, each counted separately: no data on Yahoo; data, but the price
  check of §2.1 fails. Both counts are split by the ticker's source
  (OpenFIGI or set by hand), so wrong hand-set tickers cannot pass as
  survivorship.
- A hand-set ticker that fails the price check may be corrected once,
  with a note, before the pool snapshot is frozen; the correction must
  pass the same check. OpenFIGI tickers are not corrected. Nothing else
  is retried.
- A company that still trades under another ticker or identifier is
  kept, through the ticker rule of §2.1.
- The survivors' 2016–2021 rows may be calmer than the lost stocks'.
  This matters less for volatility than for returns, but the pool lacks
  some failed companies' extreme tails. The results state the count lost.
- Lost stocks are not replaced by new draws: replacing them would select
  on survival again.

### 2.3 Ingestion and snapshot

- **Same pipeline as the five stocks:** Yahoo daily bars from 2016-01-01
  and earnings release times from 2014-01-01, to 2026-10-02, normalized
  and validated with the same checks (`DATA.md`).
- **Separate tables and files:** `pool_daily_bars` and
  `pool_earnings_events`, and two new snapshots,
  `pool_bars_20160101_20261002.parquet` and
  `pool_earnings_20140101_20261002.parquet`, each with its own content
  hash. The three existing snapshots and their hashes do not change, so
  every earlier run stays reproducible.
- **Validation:** a stock failing any bar or earnings check is dropped
  from the pool and listed, never repaired (D7). The earnings coverage
  check starts at the stock's first bar, not at 2014, for stocks listed
  after 2014.
- **The pool's earnings gap rule:** consecutive events 35 to 110 sessions
  apart (the five stocks: 42 to 84), and two releases mapped to the same
  session count as one event (the earliest release time is kept). A
  missing quarter leaves a gap near 126 sessions; an extra event splits a
  quarter into two gaps, one under 35. The five stocks' rule fitted their
  calendars; across 500 companies it mostly rejected real ones: 16-week
  fourth quarters (Costco, AutoZone), late full-year results, a short
  March-to-May gap (Signet). The coverage check is unchanged.
- **Rate limits:** about 1,000 requests to Yahoo. The ingest pauses
  between stocks and resumes from where it stopped.
- **Market series:** the S&P 500 and VIX snapshot, already frozen, is
  shared.

### 2.4 Rows a pool stock contributes

Exactly `xgboost-earn`'s rule, per stock: complete V3 features, a known
target, and `cc60-earn`'s minimum (8 past earnings sessions and estimate
errors, 60 normal sessions). A stock listed after 2016 contributes from
the session where it first meets the rule. Its V3 columns follow
`data.inputs` (estimated next release from 4 past events); sessions
before that are left out rather than refused.

## 3. Models

### 3.1 Shared by both

- **Training rows at each refit:** the five stocks' rows, identical to
  `xgboost-earn`'s, plus every pool stock's rows with target on or before
  the refit date. The pool is cut at the refit date exactly as the five
  are.
- **Inputs:** `xgboost-earn`'s 34 features, unchanged. No ticker input.
  `scale` (σ_t itself) is the one feature that is not scale-free; it now
  ranges over about 505 stocks.
- **Target and forecast:** `xgboost-earn`'s: the move divided by
  `cc60-earn`'s h-session std √V(t,h); the predicted quantiles of it are
  multiplied back by √V(t,h).
- **Loss:** the pinball loss averaged over the 9 quantile levels, the
  loss XGBoost's `reg:quantileerror` minimizes.
- **One model per horizon**, 20 per refit, as `xgboost-earn`.
- **Weights:** every row weighs the same (D5). The five stocks are about
  1% of the rows.
- **Refits:** every 20 origins (D6). If D6's rule sets 60 for
  `xgboost-earn-pool`, a third pooled model is also run,
  `xgboost-earn-pool-d2`: the pooled rows with `xgboost-earn`'s tree
  settings (depth 2, minimum child weight 100, 100 rounds), refit every 20
  origins (about 3–4 hours). It is declared here and run only in that
  case.
- **Features of pool stocks** are computed once per stock on its full
  history and cut at each refit. A row's features use only sessions up to
  it, so this equals computing them on the cut history; a test checks it.

### 3.2 `xgboost-earn-pool`

`xgboost-earn` with the pooled rows and the tree settings chosen on the
pooled inner split (§4, D3).

### 3.3 `mlp-earn-pool` (D9–D12)

- **Network:** fully connected layers of equal width with ReLU and
  dropout 0.1, then a 9-quantile head. The head outputs the lowest
  quantile and 8 non-negative increments (softplus), so the quantiles
  never cross.
- **Input scaling:** `scale` enters as ln σ_t, the other features as
  they are: σ_t is the one input that is not a ratio, and across about
  505 stocks it is skewed. Each input is then standardized by the mean and
  std of the refit's own training rows, and clipped to ±10. Nothing from
  later rows enters the scaling. The trees keep σ_t: a monotone transform
  does not change their splits.
- **Training:** AdamW (PyTorch's, with decoupled weight decay),
  learning rate 0.001, weight decay 0.00001, batch
  4,096, rows shuffled each epoch, a fixed number of epochs chosen on the
  inner split (§4). No early stopping on the training rows.
- **Width, depth and epochs:** chosen by a grid on the inner split (§4,
  D10).
- **Seeds:** one seed per fit; the inner check reports the spread over
  two more (D11). If that spread (the largest minus the smallest
  validation score of the selected entry over the three seeds) exceeds
  the gap between the best and second-best grid entries, every MLP fit
  averages the quantiles of 3 seeds (D11's option B) instead. This rule
  is fixed here; its outcome is recorded in the changelog before the
  backtest.
- **Hardware:** PyTorch on the GPU (the optional `torch` group; unit
  tests run on the CPU with tiny settings). GPU training is not bit-exact
  across runs; the run records the torch and CUDA versions, and
  deterministic algorithms are switched on where torch offers them.
- **Cache:** weights saved per refit, keyed like XGBoost's boosters.

## 4. Inner validation and inner check (data up to 2021-12-31 only)

**Settings of both models.** V1's inner split and procedure
(`xgb.inner_validation`): train on targets up to 2020-06-30, validate on
origins whose 20 forecast sessions fall in 2020-07-01 → 2021-12-31, score
by the mean pinball loss (CRPS) of the scaled target averaged over h1–20,
ties to the simpler model. Rows, inputs and target as §3.1, on the pooled
data. Scored on every validation row, pool and five stocks (D4); the five
stocks' score is reported beside it. Each snapshot is cut at 2021-12-31 on
read.
- **XGBoost grid (D3):** V1's depths (2, 3, 4, 6) and rounds (50, 100,
  200, 400, 800), with minimum child weight 100 and 1,000: 40 entries.
  The hessian is about 1 per sampled row (`XGBOOST_EARN_RESULTS.md` §6),
  so 100 is a far smaller share of a 100-times larger table; 1,000 keeps
  leaves near today's share. `xgboost-earn`'s settings (depth 2, weight
  100, 100 rounds) are in the grid, so the inner score of "more data,
  same trees" is reported too. Ties, at 4 decimals as in V1, go to fewer
  rounds, then shallower trees, then the larger minimum child weight
  (V1's `select`: the simpler model each time).
- **MLP grid (D10):** width (64, 256) × hidden layers (2, 3), each scored
  after 5, 10, 20 and 40 epochs of one run: 16 entries. Ties go to fewer
  epochs, then fewer layers, then the smaller width.

**Inner check (reported only).** As `XGBOOST_EARN_SPEC.md` §3.6: one fit
of each model with its selected settings on targets up to 2020-06-30, the
five stocks' 361 validation origins each, price-space CRPS against
`cc60-earn`, split by earnings window and per stock. Models:
`xgboost-earn-pool`, `xgboost-earn-pool` with `xgboost-earn`'s settings,
`mlp-earn-pool`, `xgboost-earn`, `cc60-earn`. It decides nothing.

## 5. Hypotheses, stated before any result

`xgboost-earn-pool`:
- **Against `xgboost-earn` (primary):** better over h1–20, by about
  1–3%, at every horizon. The largest gains in release windows, where
  the five stocks have about 35 h1 release rows each at the first refit
  and the pool adds about 17,000.
- **Against `cc60-earn`:** better at h1 (as `xgboost-earn`, about 1% or
  more) and, for the first time for a trained model, below 1 over h1–20,
  though possibly not significantly.
- **Tree settings:** the grid selects more capacity than depth 2 and 100
  rounds.
- **By stock:** JJSF, whose earnings jumps are among the largest, gains
  least or loses: the pool's typical stock has smaller jumps relative to
  its normal volatility, and the trees learn the typical case.
- **MAE:** level with `xgboost-earn` and naive.

`mlp-earn-pool`:
- **Against `xgboost-earn-pool` (primary):** level, within 1% over h1–20.
  Trees usually beat neural networks on tabular data of moderate size
  (Grinsztajn et al., 2022); with about a million rows of 34 smooth,
  scale-free inputs the gap should close, but not reverse.
- **Against `cc60-earn`:** as `xgboost-earn-pool`.
- **Calibration:** no crossed quantiles (by construction); coverage within
  2 points of nominal at h1.

## 6. Comparison

Paired, V1 spec §5 metrics, 95% block-bootstrap intervals, the five
stocks only, all origins and origins from 2024-07-01, per target year and
stock, all with the earnings-window split:
- **Primary:** `xgboost-earn-pool` against `xgboost-earn` (run 26): the
  effect of the pooled rows. `mlp-earn-pool` against `xgboost-earn-pool`:
  the effect of the learner.
- **If D6 sets 60 for `xgboost-earn-pool`:** the effect of the pooled rows
  is `xgboost-earn-pool-d2` against `xgboost-earn` (both refit every 20),
  with `xgboost-earn-pool` against `xgboost-earn` beside it, flagged as
  mixing the pooled rows with fewer refits. The MLP is compared with the
  pooled tree model that refits as often as it does, and the report says
  which.
- **Secondary:** each against `cc60-earn` (run 16).
- **Also:** against naive, with `cc60-earn`, XGBoost V3, `xgboost-earn`;
  coverage and widths; feature-group gain for `xgboost-earn-pool`.
- Reports mark the pooled models as trained on about 505 stocks, the
  others on five.
- **Multiplicity:** four comparisons × 4 horizons × 2 windows, five
  with `xgboost-earn-pool-d2`; not adjusted.
- Commands, added with the code: `make pool-ingest`, `make pool-snapshot`,
  `make pool-validate` (both grids), `make pool-inner-check`,
  `make backtest-xgboost-earn-pool`, `make backtest-mlp-earn-pool`,
  `make report-pool`, `make xgboost-gain-earn-pool`.

## 7. Leakage review additions

Add to `XGBOOST_EARN_SPEC.md` §6:

| Risk | Mitigation |
|---|---|
| The stock list uses later information (survival, later index joins) | The list is the N-PORT holdings dated 2021-12-31; only data availability at fetch time removes stocks, and those are counted (§2.2). |
| A pool row's target lies after the refit date | The pool is cut at the refit date with the five stocks' rule. Test: a pool changed after the refit date gives identical boosters, and identical MLP inputs and targets. |
| Pool features computed on the full history see later rows | Test: features of every kept row equal those computed on the history cut at that row's session. |
| The MLP's input scaling uses later rows | Mean and std from the refit's training rows only, stored with the weights. Test: changing rows after the refit date leaves them unchanged. |
| Same-day information from another stock reaches a forecast | A forecast reads its own stock's row only, as now. Pool rows enter training only, with targets up to the refit date. |
| Settings tuned on test data | Both grids use data up to 2021-12-31 only, cut on read. |
| A cached fit of another model is reused | The cache key holds the model name, the pool's snapshot hashes and the stock list. |

## 8. Run record and cost

As `xgboost-earn`, plus the pool's snapshot hashes, the stock list's hash,
the stocks used and dropped, and the training rows per refit split into
five stocks and pool. The MLP also records the torch and CUDA versions,
the GPU and the input scaling.

XGBoost, timed on this PC (i7-14700KF, 8 XGBoost threads) with random data
of the right shape, 34 features, 9 quantiles:

| fit | 500,000 rows | 1,100,000 rows |
|---|---|---|
| depth 2, 100 rounds | 6.7 s | 13.8 s |
| depth 6, 800 rounds | 66 s | 150 s |

- **`xgboost-earn-pool` backtest:** 59 refits × 20 horizons = 1,180 fits
  on about 0.5 to 1.1 million rows. With `xgboost-earn`'s settings about
  3–4 hours; with depth 6 and 800 rounds about 30–35 hours (D6).
- **XGBoost grid:** 8 settings pairs × 20 horizons, each fit once at 800
  rounds (fewer rounds are read off the same fit) on about 0.5 million
  rows: about 2–4 hours.
- **`mlp-earn-pool`:** not timed yet. A small network on 0.5–1.1 million
  rows should take seconds per epoch on the RTX 4080 Super, so roughly
  1–6 hours for 1,180 fits depending on the epochs chosen; the grid is
  timed first and the estimate added here before the backtest.
- **Ingestion:** about 1,000 Yahoo requests with pauses: about an hour.
- Overnight runs use the thermal guard.

## 9. Decisions

The draft listed each decision with a recommended option; the user
confirmed every recommendation on 2026-12-18, D1–D8 first, then D9–D12. No
option was scored on any data.

| # | Decision | Options | Chosen | Evidence |
|---|---|---|---|---|
| D1 | Source of the stock list | (A) N-PORT holdings of IVV, IJH and IJR dated 2021-12-31; (B) iShares' dated holdings files for the same funds and date; (C) today's S&P 1500 lists | **Chosen: A**; B was to be a cross-check, but iShares' files could not be downloaded (§2.1) | A is a dated public filing made at the time. C selects on survival to 2026 and on later index joins. Wikipedia cannot rebuild 2021 membership (§2.1) |
| D2 | Pool size | (A) all of the S&P 1500 (about 1,500); (B) 500 drawn at random, stratified by index; (C) 100, stratified | **Chosen: B** | B is 100 times today's rows at about 3–4 hours a backtest with today's settings. A triples every cost for a smaller relative step. C is 20 times, perhaps too little to change the trees |
| D3 | Tree settings | (A) `xgboost-earn`'s; (B) chosen again by V1's grid on the pooled inner split, with minimum child weight 100 and 1,000 | **Chosen: B** | The reason for pooling is that today's trees are as simple as the grid allows. A keeps them; the inner check reports A anyway |
| D4 | Rows the grids are scored on | (A) every validation row, pool and five; (B) the five stocks' only | **Chosen: A** | Grid entries scored on 5 stocks × 361 origins would pick on noise; the pool's validation rows are the same kind of data. The five's score is reported |
| D5 | Row weights | (A) equal; (B) the five stocks' rows together weigh 50% | **Chosen: A** | The premise is that rows are alike across stocks; B brings back the small sample pooling avoids |
| D6 | Refit frequency | (A) every 20 origins, as `xgboost-earn`; (B) every 20, but every 60 if a model's selected settings give an estimated backtest over 24 hours | **Chosen: B** | Keeps the comparison where it is cheap. The estimate is 1,180 fits × the time of one fit with the selected settings on random data of the last refit's shape (its row count, 34 inputs, 9 quantiles), timed on this PC before the backtest; for the MLP, the same with its selected width, layers and epochs on the GPU. Twenty new sessions add about 2% to a pooled table, so a longer gap costs little. The rule is fixed before the grids run, and applies to each model separately. If it sets 60 for `xgboost-earn-pool`, `xgboost-earn-pool-d2` (§3.1) keeps the comparison of the pooled rows at 20 refits |
| D7 | Stocks failing a check | (A) dropped and listed; (B) repaired by hand | **Chosen: A** | 500 stocks are too many to repair by hand consistently |
| D8 | Name of the tree model | `xgboost-earn-pool`, version 1 | **Chosen: `xgboost-earn-pool`** | A new name, as `XGBOOST_EARN_SPEC.md` §3.5 requires of a variant |
| D9 | MLP inputs and target | (A) exactly `xgboost-earn-pool`'s (34 features, √V scaling, pinball loss); (B) the raw last 60 sessions (a sequence model) | **Chosen: A** | A isolates the learner. B is a different model family with its own pipeline; a later spec if pooling helps |
| D10 | MLP grid | (A) width 64/256 × 2/3 layers × 5/10/20/40 epochs, fixed optimizer; (B) a wider search including learning rate and dropout | **Chosen: A** | 16 entries, comparable with the trees' 40. A wider search raises the risk of picking on the inner split's noise, and its cost |
| D11 | MLP seeds | (A) one seed per fit, spread reported in the inner check; (B) the average of 3 seeds' quantiles at every fit | **Chosen: A** | B triples the cost and is an ensemble, which the trees are not given. If the inner check shows a seed spread larger than the gap between grid entries, this is revisited before the backtest, in the changelog |
| D12 | MLP name | `mlp-earn-pool`, version 1 | **Chosen: `mlp-earn-pool`** | A new model, declared before its run |

## 10. Sources

- **Code:** `models/xgb.py` (`inner_validation`, `train_booster`,
  `TreeSettings`), `models/xgb_earn.py` (`earn_rows`, the row rule),
  `models/gpu.py`, `data/ingest.py`, `data/validate.py`,
  `data/inputs.py`.
- **Results read:** `XGBOOST_RESULTS.md` §2 (the grid's choice),
  `XGBOOST_EARN_RESULTS.md` (run 26, the hessian per row),
  `XGBOOST_EARN_EARLY_RESULTS.md` (run 27).
- **Row counts:** `training.json` of run 26: 4,885 rows at h1 at the
  first refit (2021-12-31), 10,685 at the last (2026-08-18); 174 h1 rows
  that can hold a release at the first.
- **Timing:** a scratch benchmark of `xgb.train_booster` on random data
  (not committed), 2026-12-18.
- **Wikipedia, read 2026-12-18:** "List of S&P 500 companies" (no changes
  table), "List of S&P 400 companies" ("Selected past and announced
  changes"), "List of S&P 600 companies" (changes from about 2020).
- **Pooling and learners:**
  - Sirignano & Cont (2019), *Universal features of price formation in
    financial markets: perspectives from deep learning*, Quantitative
    Finance 19(9): a model trained on all stocks beat stock-specific ones
    out of sample (high-frequency data; supports pooling, does not prove
    it here).
  - Grinsztajn, Oyallon & Varoquaux (2022), *Why do tree-based models
    still outperform deep learning on typical tabular data?*, NeurIPS
    Datasets and Benchmarks: trees win on medium-sized tabular data.
  - Gu, Kelly & Xiu (2020), *Empirical Asset Pricing via Machine
    Learning*, Review of Financial Studies 33(5): neural networks did best
    on a large pooled panel of stocks (monthly returns, not daily
    volatility).
- **Verified 2026-12-18:** the N-PORT filings of IVV, IJH and IJR with a
  2021-12-31 report date are public on EDGAR (accession numbers in §2.1).
  How many of the 500 drawn companies Yahoo still serves is counted at
  ingestion (§2.2).

## Changelog

| Date | Change | Reason |
|---|---|---|
| 2026-12-18 | Initial draft, before any fetch, code or run: `xgboost-earn-pool`, `xgboost-earn` trained also on about 500 US stocks from the S&P 1500 holdings of 2021-12-31; tree settings chosen again on the pooled inner split; inner check; comparisons against `xgboost-earn` and `cc60-earn`; open decisions D1–D8. | `IMPROVEMENT_RESEARCH.md` §3.5; the inner validation chose the simplest trees, a sign of too little data. Chosen after runs 26 and 27, as the caveat states. |
| 2026-12-18 | D1–D8 settled as recommended. `mlp-earn-pool` added: the same inputs, target, loss and rows with a neural network, its grid on the same inner split, primary comparison against `xgboost-earn-pool`; open decisions D9–D12. | The user's answers. The MLP tests whether a neural network gains more from the pool than the trees, which five stocks' rows could not test. |
| 2026-12-18 | D9–D12 settled as recommended, before any fetch or code: the MLP takes `xgboost-earn-pool`'s inputs, target and loss; grid of width 64/256 × 2/3 layers × 5/10/20/40 epochs; one seed per fit; named `mlp-earn-pool`. | The user's answers. |
| 2026-12-18 | §2.1 made concrete after checking the sources, before any price fetch: the three N-PORT filings (accession numbers), one unit per company, the draw from the 2021 list before any ticker lookup, tickers for the 500 only (OpenFIGI, else the 2021 ticker checked by hand), committed under `pool/`. No cross-check against iShares' own files. | The filings carry no tickers, and many 2021 ISINs no longer resolve though the company still trades. Drawing first keeps later survival out of the selection. |
| 2026-12-18 | Tickers for the 500: 413 from OpenFIGI by ISIN, 87 set by hand with notes (OpenFIGI's other listings gave foreign or pre-2021 symbols). Added the price check against the filing's price on 2021-12-31, which accepts or rejects every ticker. | A wrong ticker, or one reused by another company (BBBY, SAIL), would otherwise bring the wrong stock's prices into the pool. |
| 2026-12-18 | After the PR review, before any price fetch or code: the status names what has been read (filings, OpenFIGI); D1 records that there is no cross-check; lost stocks counted by reason and ticker source, with one correction allowed for a failing hand-set ticker; `xgboost-earn-pool-d2` declared (pooled rows, `xgboost-earn`'s settings, refit every 20), run only if D6 sets 60 for `xgboost-earn-pool`; the MLP takes ln σ_t for `scale`. | The review found that D6's 60-origin case would mix the pooled rows with fewer refits, that hand-set tickers could inflate the survivorship count, and that a raw, skewed σ_t would squeeze the five stocks' inputs in the MLP. |
| 2026-12-18 | Five details fixed after the second PR review, before any price fetch, grid or code: the XGBoost tie-break order (V1's `select`: fewer rounds, shallower, larger minimum child weight); the D6 estimate (1,180 × one fit timed on random data of the last refit's shape); the D11 trigger (seed spread above the gap between the two best grid entries switches the MLP to 3-seed averages); AdamW named; §10's verification item marked done. | So that no tie-break, estimate or trigger is chosen after seeing results. |
| 2026-12-18 | After the first pool fetch, before any snapshot or model read pool data: the pool's own earnings gap rule (35–110 sessions, same-session releases counted once; §2.3). Under the five stocks' 42–84 rule, 120 of 500 companies were lost on earnings (16 large, 30 mid, 74 small), 111 of them on gaps. The 95 lost on gaps or same-session duplicates alone are decided once more under the new rule; the record keeps each one's first decision. The 25 that fail the coverage check stay lost. | The gap rule is there to catch missing or extra events. Across 500 companies it mostly removed real but irregular calendars, a third of the small caps: a selection by reporting calendar the spec never meant to make. Decided on data quality alone, before any model result on pool data. |
