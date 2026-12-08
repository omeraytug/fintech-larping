# Fintech Larper

A learning project that builds an end-to-end **CI/CD and MLOps workflow**
around a real ML workload: multi-horizon stock price forecasting.

## The ML problem

Forecast the daily **`Close`** price of five U.S. stocks — **NVDA, FDS,
XOM, HAE, JJSF** — over the full `t+1 … t+20` trading-session trajectory,
reporting primarily at `t+1`, `t+5`, and `t+20`, with prediction intervals.

Models compared under one expanding-window walk-forward evaluation
(2016–2021 initial training, 2022 → 2026-10-02 evaluation, a forecast from
every session; see the [V1 experiment spec](docs/V1_EXPERIMENT_SPEC.md)):

| Role | Model |
|---|---|
| Baselines | Naive / random walk, Drift, ARIMA |
| General foundation model | TimesFM-3 (zero-shot) |
| Finance foundation model | Kronos (zero-shot and fine-tuned) |
| Custom models | XGBoost, N-HiTS |

Inputs grow across versions: **V1** OHLC → **V2** OHLCV → **V3** richer,
model-appropriate information.

## Docs

- [Project description](docs/PROJECT_DESCRIPTION.md) — background and philosophy
- [Project decisions](docs/PROJECT_DECISIONS.md) — what has been decided and why
- [Pre-coding TODO](docs/PRE_CODING_TODO.md) — remaining research/decisions
- [Roadmap](docs/ROADMAP.md) — build milestones and progress
- [Data pipeline](docs/DATA.md) — ingestion, validation, tables, snapshots
- [EDA findings](docs/EDA_FINDINGS.md) — what the data looks like and what it implies
- [V1 experiment spec](docs/V1_EXPERIMENT_SPEC.md) — the frozen evaluation protocol
- [V2 experiment spec](docs/V2_EXPERIMENT_SPEC.md) — what changes when volume is added
- [V3 experiment spec](docs/V3_EXPERIMENT_SPEC.md) — what changes when market context (S&P 500, VIX) and earnings timing are added
- [Baseline results](docs/BASELINE_RESULTS.md) — naive, drift, ARIMA: the bar to beat
- [TimesFM-3 results](docs/TIMESFM3_RESULTS.md) — zero-shot foundation model vs the baselines
- [Kronos-base results](docs/KRONOS_RESULTS.md) — zero-shot candlestick foundation model; worst V1 model (strong pull toward the recent mean, intervals too narrow)
- [Kronos-base fine-tuned results](docs/KRONOS_FT_RESULTS.md) — fine-tuned on the five stocks; removes the zero-shot defects, level with naive on point forecasts, still worse on the distribution
- [XGBoost results](docs/XGBOOST_RESULTS.md) — quantile trees on volatility-scaled returns; level with naive on point forecasts, best V1 distribution (beats naive at h1 and h5, calibrated tails)
- [naive-vol60 results](docs/NAIVE_VOL60_RESULTS.md) — naive with intervals from the last 60 sessions' volatility; accounts for all of XGBoost's CRPS edge averaged over horizons, not its h1 and h5 edge
- [XGBoost V2 results](docs/XGBOOST_V2_RESULTS.md) — adding volume (V2): the trees use it, but the forecasts barely change; no practical gain over XGBoost V1
- [Experiment tracking](docs/TRACKING.md) — MLflow server, what each run logs

## Development

Requires [uv](https://docs.astral.sh/uv/), Python 3.13, and Docker.

```bash
uv sync                # install (dev + notebook dependencies)
make check             # lint + format check + unit tests (same as CI)
make format            # auto-fix lint and formatting
make test              # unit tests only

cp .env.example .env   # then set POSTGRES_PASSWORD (gitignored, never committed)
make db-up             # start PostgreSQL (Docker Compose)
make db-init           # create tables
make ingest            # load market data from Yahoo Finance
make test-integration  # tests that need the database
make snapshot          # export the frozen snapshots experiments read
make backtest-baselines  # run naive, drift, ARIMA walk-forward backtests
make report-baselines    # score them (V1 spec §5); tables to data/reports/V1/
make mlflow-up           # MLflow UI on http://localhost:5001 (tracking: TRACKING.md)
make test-mlflow         # tests against the running MLflow server

# GPU models (Linux + NVIDIA GPU; optional dependency groups, not in CI)
uv sync --group timesfm --group kronos  # torch, TimesFM-3, Kronos (a plain `uv sync` removes them)
make test-timesfm        # tests against the real TimesFM-3 checkpoint
make test-kronos         # tests against the real Kronos-base checkpoint
make backtest-timesfm    # TimesFM-3 zero-shot backtest (~14 min on an RTX 4080 SUPER)
make backtest-kronos     # Kronos-base zero-shot backtest (~5 h; resumable)
make kronos-ft-validate  # Kronos fine-tuned: the pre-registered inner validation
make backtest-kronos-ft  # Kronos fine-tuned backtest (5 refits + ~5 h; resumable)
make report-v1           # every V1 model next to the baselines, with cost
make report-v1-clean     # the same, only origins after Kronos's pretraining cutoff

make notebooks-run     # execute all notebooks top to bottom
make notebooks-strip   # remove outputs before committing a notebook
```

Reports against a baseline other than naive (`report --baseline <model>`,
optionally from another input version with `--baseline-input-version`) are
saved under `data/reports/<version>/baseline-<label>/`, so they never
overwrite the main tables.

Work happens on feature branches → pull request → CI + Claude review →
merge into protected `main`.
