# Data Pipeline

```text
Yahoo Finance → yfinance → normalize → validate → PostgreSQL (daily_bars)
                                                        ↓
                                     load_bars() → EDA / models / evaluation
                                                        ↓
                                     frozen Parquet snapshot (+ sha256)
```

## Running it

```bash
cp .env.example .env   # then set POSTGRES_PASSWORD (any local password)
make db-up             # start PostgreSQL in Docker
make db-init           # create tables, seed the 5 tickers (idempotent)
make ingest            # fetch 2016 → yesterday, validate, upsert
make snapshot          # export 2016 → 2026-10-02 to data/snapshots/
make db-shell          # psql into the database
make backtest-baselines  # naive, drift, ARIMA over all origins (reads the snapshot)
make report-baselines    # metrics from stored forecasts + snapshot actuals
```

## Tables

| Table | Purpose |
|---|---|
| `tickers` | The stock basket (seeded from `config.py`) |
| `daily_bars` | One row per (ticker, session_date): OHLC, `adj_close`, volume, dividends, splits |
| `ingestion_runs` | Audit log: when, what range, how many rows, status, yfinance version, error |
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

## Validation checks

Missing values, duplicate dates, non-positive prices, negative volume,
High/Low consistency, rows on non-trading days, and **missing XNYS sessions**
across the whole requested range (via `exchange_calendars`).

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
