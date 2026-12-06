.PHONY: check lint format test test-integration test-mlflow test-timesfm test-all \
	db-up db-down db-shell db-init mlflow-up mlflow-down mlflow-logs ingest snapshot backtest-baselines report-baselines \
	timesfm-download backtest-timesfm report-v1 \
	notebooks-strip notebooks-run

# Unit tests: no database, MLflow server, torch or checkpoint needed.
UNIT := -m "not integration and not mlflow and not timesfm"
# GPU models run with their optional dependency group (see pyproject.toml).
# Install it once with `uv sync --group timesfm`; a plain `uv sync` removes it.
TIMESFM := uv run --group timesfm

# --- Code quality -----------------------------------------------------------

check:
	uv run ruff check .
	uv run ruff format --check .
	uv run nbstripout --verify notebooks/*.ipynb
	uv run pytest $(UNIT)

lint:
	uv run ruff check .

format:
	uv run ruff check . --fix
	uv run ruff format .

test:
	uv run pytest $(UNIT)

test-integration:
	uv run pytest -m integration

test-mlflow:
	uv run pytest -m mlflow

# The real TimesFM-3 checkpoint (GPU if available); not run in CI.
test-timesfm:
	$(TIMESFM) pytest -m timesfm

test-all:
	uv run pytest

# --- Database (Docker Compose) ----------------------------------------------

db-up:
	docker compose up -d --wait postgres

db-down:
	docker compose down

db-shell:
	docker compose exec postgres sh -c 'psql -U "$$POSTGRES_USER" -d "$$POSTGRES_DB"'

db-init:
	uv run fintech-larper db-init

# --- Experiment tracking (MLflow, backed by the postgres service) ------------

mlflow-up:
	docker compose up -d --build --wait mlflow
	@echo "MLflow UI: http://localhost:5001 (or MLFLOW_PORT from .env)"

mlflow-down:
	docker compose stop mlflow

mlflow-logs:
	docker compose logs -f mlflow

# --- Data -------------------------------------------------------------------

ingest:
	uv run fintech-larper ingest

snapshot:
	uv run fintech-larper snapshot

# --- Backtests (read the frozen snapshot, write to the forecasts table) -------

backtest-baselines:
	uv run fintech-larper backtest naive drift arima --input-version V1

# Scores stored forecasts against the snapshot; tables go to data/reports/V1/.
report-baselines:
	uv run fintech-larper report naive drift arima --input-version V1

# --- TimesFM-3 zero-shot (M7; needs `uv sync --group timesfm`) ----------------

# Fetch the pinned checkpoint first, so the download is not in the wall time.
timesfm-download:
	$(TIMESFM) python -c "from fintech_larper.models.timesfm import download_checkpoint as d; print(d())"

backtest-timesfm: timesfm-download
	$(TIMESFM) fintech-larper backtest timesfm3 --input-version V1

# Every V1 model next to the baselines (reads stored forecasts; no torch needed).
report-v1:
	uv run fintech-larper report drift arima timesfm3 --input-version V1

# --- Notebooks --------------------------------------------------------------
# Notebooks are committed without outputs (clean diffs); key figures are saved
# to docs/figures/. Run `make notebooks-strip` before committing a notebook.

notebooks-strip:
	uv run nbstripout notebooks/*.ipynb

notebooks-run:
	for nb in notebooks/*.ipynb; do \
		uv run jupyter nbconvert --to notebook --execute "$$nb" --output-dir data/notebook-runs || exit 1; \
	done
