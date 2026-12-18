# Data Pipeline

```text
Yahoo Finance → yfinance → normalize → validate → PostgreSQL
                                                  (daily_bars, market_bars, earnings_events)
                                                        ↓
                       load_bars() / load_market() / load_earnings() → EDA / models / evaluation
                                                        ↓
                                     frozen Parquet snapshots (+ sha256), one per dataset
```

## Running it

```bash
cp .env.example .env   # then set POSTGRES_PASSWORD (any local password)
make db-up             # start PostgreSQL in Docker
make db-init           # create tables, seed the 5 tickers (idempotent)
make ingest            # fetch bars, market series, earnings; validate, upsert
make snapshot          # export bars, market (2016 →) and earnings (2014 →) to 2026-10-02
make db-shell          # psql into the database
make backtest-baselines  # naive, drift, ARIMA over all origins (reads the snapshot)
make report-baselines    # metrics from stored forecasts + snapshot actuals
```

## Tables

| Table | Purpose |
|---|---|
| `tickers` | The stock basket (seeded from `config.py`) |
| `daily_bars` | One row per (ticker, session_date): OHLC, `adj_close`, volume, dividends, splits |
| `market_bars` | One row per (symbol, session_date) for `^GSPC` (S&P 500) and `^VIX`: OHLC only (Yahoo reports no VIX volume) |
| `earnings_events` | One row per (ticker, session_date) of a past earnings release: `release_time` and the session that first reflects it (below) |
| `pool_daily_bars`, `pool_earnings_events` | The same columns for the pool of training stocks (`POOL_SPEC.md`), in tables of their own so the five stocks' tables and snapshots never change; no foreign key to `tickers` |
| `pool_attempts` | One row per pool company and ticker tried: `kept` or why it was lost (`no_data`, `price_check`, `bars`, `earnings`), the filing's price and Yahoo's, first bar, row counts. The ingestion record of `POOL_SPEC.md` §2.2, exported to `pool/ingest_record.csv` |
| `ingestion_runs` | Audit log: when, what range, which symbols (stocks and market series; the column is named `tickers`), how many rows, status, yfinance version, error |
| `forecasts` | Raw model forecasts: median `point` + 9 `quantiles` per (model, version, input version, ticker, origin, horizon) |
| `backtest_runs` | One row per backtest run: model, config, snapshot hash, git SHA, hardware, timing, fits, crossed quantiles |

## Ingestion rules

- **All-or-nothing.** Every ticker is fetched and validated before anything is
  written. One bad ticker fails the whole run, and the run is recorded as
  `failed` with the reason.
- **Idempotent.** Rows are upserted on (ticker, session_date). Re-running
  updates values that Yahoo revised and never creates duplicates.
- **No partial sessions.** `--end` is exclusive and defaults to today, so a
  bar for a session that has not closed yet is never stored.
- **Session dates are New York dates.** yfinance timestamps are converted to
  `America/New_York` before taking the date.
- **One run, three datasets.** A run fetches the stocks' bars and the market
  series for `[start, end)` and the stocks' earnings releases from
  `EARNINGS_START` (2014-01-01, so the first origins see a full year of
  earlier events). All three must pass validation before anything is written.
- **Market series follow the NYSE calendar.** Cboe publishes VIX on some days
  the NYSE is closed (2026-05-25, 09-07 and 11-26); those rows are dropped and
  logged.
- **Earnings: timing only, past only.** Yahoo also lists scheduled releases;
  only releases before `end` are stored. EPS estimates, reported EPS and
  surprises are discarded: Yahoo revises them after the fact.
- **Earnings session rule.** An event's `session_date` is the first NYSE
  session whose close is after the release: before or during a session counts
  on that session; at or after the close (4 pm, or 1 pm on early-close days),
  overnight or on a non-session day counts on the next session.

## Validation checks

Missing values, duplicate dates, non-positive prices, negative volume,
High/Low consistency, rows on non-trading days, and **missing XNYS sessions**
across the whole requested range (via `exchange_calendars`).

Market series get the same checks except volume. Earnings events are checked
for missing values, duplicate and non-session dates, **gaps between
consecutive events outside 42–84 sessions** (a quarter is about 63; the
2014–2026 gaps were 51–79, the short ones being JJSF's November annual
results followed by Q1 in late January), and **coverage**: at most 84
sessions from the range start to the first event and from the last event to
the range end.

## Earnings dates: what is known when

Yahoo gives the date and time each release happened, not when the date was
announced. The companies announce dates only a few weeks ahead. Sessions from
the company's "date set" press release to the first session that reflects the
results:

| Release | Announced | First reacting session | Sessions |
|---|---|---|---|
| NVDA Q4 FY26 | 2026-01-28 | 2026-02-26 | 20 |
| NVDA Q1 FY27 | 2026-04-29 | 2026-05-21 | 16 |
| NVDA Q2 FY27 | 2026-07-29 | 2026-08-27 | 21 |
| NVDA Q3 FY27 | 2026-10-28 | 2026-11-18 | 15 |
| FDS Q1 FY27 | 2026-11-23 | 2026-12-17 | 17 |
| HAE Q1 FY27 | 2026-07-08 | 2026-08-06 | 21 |

Sources: NVIDIA's "Sets Conference Call" releases on nvidianews.nvidia.com
(the Q1 and Q3 FY27 pages read directly), FactSet's and Haemonetics' "date
set" releases (via search). Forecasts reach 20 sessions ahead, so a release
date is often not public at the origin of a forecast whose window contains
it. **Models may use only events whose `session_date` is on or before the
origin.** A next date can be estimated from past events alone, e.g. the same
quarter a year earlier plus 364 days: over 2016–2026 that is off by a median
of 0–3 sessions per stock, at most 10.

Yahoo's dates agree with every company release checked: NVDA's four 2026
reports (02-25, 05-20, 08-26, 11-17), FDS 2026-09-30, HAE 2026-08-06,
XOM 2026-10-30 and JJSF 2026-11-18.

## Price columns

Yahoo's `close` is **split-adjusted** (e.g. NVDA's 2021 4:1 and 2024 10:1
splits do not appear as price jumps). `adj_close` additionally reflects
dividends. The forecasting target is `close` (Decision #3).

## Snapshots

Yahoo can revise history, so experiments record which data they ran on. The
hash is computed from a canonical CSV rendering of the data, so it does not
depend on the Parquet library version.

| Snapshot | Range | Rows | sha256 | Created |
|---|---|---|---|---|
| `bars_20160101_20261002.parquet` | 2016-01-04 → 2026-10-02 | 13,515 | `80e8a054424d868cfd4c6ae291948f63a9ccc309aac0ca4707f256346e01b4e3` | 2026-12-05, yfinance 1.7.0 |
| `market_20160101_20261002.parquet` | 2016-01-04 → 2026-10-02 | 5,406 | `0c9dae9052aa0eb39ad5fff16ed3be60d1e65a0136710f771dc561ea96acbed5` | 2026-12-09, yfinance 1.7.0 |
| `earnings_20140101_20261002.parquet` | 2014-01-27 → 2026-09-30 | 255 | `2c7d9823a3ed9959e2b51b24b34ba4c8aa5ed4941120b4b0dc1aeefdb8aedbc3` | 2026-12-09, yfinance 1.7.0 |

Each dataset is its own file, so adding one never changes another's hash.
`snapshot` never overwrites a frozen file: an identical export leaves it as it
is, a different one is refused. The market series cover exactly the bars'
2,703 sessions; the earnings file has 51 events per stock (the earnings range
applies to `session_date`).

On 2026-12-09 a fresh ingest gave bars that differ from the frozen file in
`adj_close` only (7,949 rows of FDS, JJSF, NVDA and XOM, relative change
< 1e-6, from Yahoo re-applying dividend adjustments); `close`, the target, is
unchanged. The bars export was refused and the frozen file kept.

## The pool of training stocks

`make pool-ingest` fills the pool tables for the 500 companies of
`pool/tickers.csv` (`POOL_SPEC.md` §2). It differs from `make ingest` in
three ways:

- **Per company, resumable.** Each company is fetched, decided and written
  in its own transaction, with a pause between companies; a run stopped by a
  rate limit keeps what it decided, and the next run starts from there.
- **A price check first.** History is fetched from 2014 to the day of the
  run in one request. Yahoo's 2021-12-31 close, multiplied back by every
  later split, must be within 1% of the filing's price (position value ÷
  shares held), or the ticker is rejected.
- **Empty answers asked twice.** A throttled Yahoo often returns an empty
  table instead of an error, so an empty history or earnings answer is asked
  again after 30 seconds; only two empty answers count as no data.
- **Lost, not failed.** A company that fails any check is recorded in
  `pool_attempts` and left out; the run goes on. The bar and earnings checks
  are those above, from the stock's first bar if it listed after 2016 (bars)
  or 2014 (earnings). The earnings gaps may be 35 to 110 sessions (42 to 84
  for the five stocks), and two releases mapped to one session count as one
  event (`POOL_SPEC.md` §2.3). A company lost on the gap or duplicate checks
  alone under the five stocks' rule was decided once more under this one;
  `pool_attempts.earlier` keeps its first decision.

`make pool-snapshot` refuses until every company is decided, then writes
`pool_bars_20160101_20261002.parquet`, `pool_earnings_20140101_20261002.parquet`
and `pool/ingest_record.csv`; after that `pool-ingest` fetches nothing.
