# Experiment tracking (MLflow)

From M6 on, every backtest and every report can be logged to an MLflow
tracking server. The database stays the source of truth (`forecasts`,
`backtest_runs`). MLflow is where runs are browsed, compared and plotted.

## Running it

```bash
# once: add to .env (see .env.example)
MLFLOW_TRACKING_URI=http://localhost:5001

make mlflow-up             # build the image, start postgres + mlflow
open http://localhost:5001
make backtest-baselines    # logged to experiment V1-backtest
make report-baselines      # logged to experiment V1-evaluation
make mlflow-logs           # follow the server log
make mlflow-down
```

Tracking is **opt-in**. Without `MLFLOW_TRACKING_URI` the commands print
`MLflow tracking off` and behave exactly as before. To skip tracking for one
run, add `--no-track`.

## What gets logged

There are two experiments per input version, plus one per pre-registered
inner validation (see the end of this section).

**`V1-backtest`** gets one run per model per `backtest` command:

- **Tags:** model, model version, input version, `backtest_run_id` (the row in `backtest_runs`), snapshot sha256, git SHA, hardware (OS, CPU model, Python; for GPU models also the GPU, CUDA and torch versions).
- **Params:** model, version, tickers, `train_end` / `eval_end`, and the model config flattened (e.g. `config.refit_every`).
- **Metrics:**
  - per ticker, as each ticker finishes: `forecasts/NVDA`, `fits/NVDA`, `seconds/NVDA`, `crossed_quantiles/NVDA`
  - at the end: `forecasts_written`, `fits`, `wall_seconds`, `crossed_quantiles`
  - sample-based models (Kronos) also log `nonpositive_samples/NVDA` and `nonpositive_samples` (sampled prices ≤ 0, kept in the stored paths)
- **Artifacts:** a sample-based model's sampled paths, one Parquet file per stock and chunk of 50 origins. They are also kept locally under `data/samples/<V>/<model>-v<version>/run<id>/<ticker>/`.
- **Status:** `FAILED` if the backtest raises or is interrupted (Ctrl-C). Forecasts are stored every 50 origins, so running the same command again resumes.

**`V1-evaluation`** gets one parent run per `report` command, with one child run per model under it:

- **Parent:**
  - params: baseline, models, tickers, bootstrap settings, snapshot and its hash, `origins_from` (`all`, or the first scored origin for a `--origins-from` report such as `make report-v1-clean`)
  - tags: the git SHA of the metrics code
  - artifacts: `report.txt`, `summary.csv`, `relative_skill.csv`, `by_year.csv`, `pull.csv` (the spec §5.4 pull-toward-the-mean slopes), `cost.csv` (wall time, fits and hardware of each model's latest backtest)
- **Child (per model):**
  - params: model version, config, and the backtest run that produced the forecasts
  - relative skill vs naive (geometric mean across stocks), with the 95% bootstrap interval: `rel_mae/h1`, `rel_mae_lo/h1`, `rel_mae_hi/h1`, `rel_crps/…`, for `h1`, `h5`, `h20` and `h1-20`
  - per stock: `rel_mae/NVDA/h20`, …
  - means across stocks: `mae/…`, `rmse/…`, `bias/…`, `crps/…`, `cover_50…95/…`, `below_lo95/…`, `above_hi95/…`, `width_80|95/…`, `winkler_80|95/…`. Dollar metrics are never aggregated across stocks.
  - `rel_mae_by_year` and `rel_crps_by_year`, logged with **step = target year**, so the UI draws them as a line over 2022–2026
  - cost: `backtest.wall_seconds`, `backtest.fits`, `backtest.crossed_quantiles`. These cover the latest backtest that wrote forecasts. An interrupted and resumed backtest spreads its cost over several runs, which you can see in `V1-backtest`.

**Inner validations** (`make kronos-ft-validate` → `V1-kronos-ft-validation`,
`make xgboost-validate` → `V1-xgboost-validation`) get one run each. So does
V2's inner check (`make xgboost-inner-check` → `V2-xgboost-inner-check`),
with the V1 and V2 validation CRPS and their difference as metrics:

- **Tags:** git SHA, hardware.
- **Params:** snapshot sha256, the selected configuration, and the training
  and validation sizes per stock.
- **Metrics:** every grid entry's validation score (e.g.
  `valid_crps/depth2_mcw100_rounds100_seed0`), the seed spread, the gap to
  the runner-up, and the reference score (pretrained weights for Kronos,
  the scaled Gaussian for XGBoost).
- **Artifacts:** the saved record, `data/reports/V1/<model>-validation.json`.

To compare models in the UI, open `V1-evaluation`, expand the latest report, select its child runs, and click **Compare**.

## Setup choices

| Choice | Why |
|---|---|
| A server, not a local `mlruns/` folder | MLflow 3.18 refuses the file store ("maintenance mode"). A server is also what a team or a cloud deployment would use. |
| PostgreSQL backend store | Reuses the `postgres` service. MLflow gets its own `mlflow` database, so its tables (including its own `alembic_version`) never mix with ours. `docker/mlflow/start.py` creates the database on first start, which also works for an existing data volume where Postgres init scripts would not run. |
| Custom image (`docker/mlflow/Dockerfile`) | The official image has no PostgreSQL driver. We add psycopg 3, the same driver the project uses. Server and client versions are pinned together (`mlflow-skinny` in `pyproject.toml`). |
| Artifacts proxied by the server | Clients upload over HTTP. Files land in the `mlflow-artifacts` volume, and no shared filesystem is needed. |
| Port 5001, bound to 127.0.0.1 | Port 5000 is taken by AirPlay on macOS. The server has no authentication, so it is not exposed beyond this machine. |
| `mlflow-skinny` client | The tracking client without the server and its heavy dependencies. |

## Tests

- **Unit tests:** use `RecordingTracker` (in `tests/factories.py`), an in-memory stand-in that records every call. No server is needed.
- **`make test-mlflow`:** a round trip against the real server: nested runs, params, more than 1,000 metrics, steps and artifacts.
- **CI:** the `mlflow` job builds the image, starts the Compose stack with a throwaway password, and runs that test.
