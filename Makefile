.PHONY: check lint format test test-integration test-mlflow test-all \
	db-up db-down db-shell db-init mlflow-up mlflow-down mlflow-logs ingest snapshot backtest-baselines report-baselines \
	notebooks-strip notebooks-run

# --- Code quality -----------------------------------------------------------

check:
	uv run ruff check .
	uv run ruff format --check .
	uv run nbstripout --verify notebooks/*.ipynb
	uv run pytest -m "not integration and not mlflow"

lint:
	uv run ruff check .

format:
	uv run ruff check . --fix
	uv run ruff format .

test:
	uv run pytest -m "not integration and not mlflow"

test-integration:
	uv run pytest -m integration

test-mlflow:
	uv run pytest -m mlflow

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

# --- Notebooks --------------------------------------------------------------
# Notebooks are committed without outputs (clean diffs); key figures are saved
# to docs/figures/. Run `make notebooks-strip` before committing a notebook.

notebooks-strip:
	uv run nbstripout notebooks/*.ipynb

notebooks-run:
	for nb in notebooks/*.ipynb; do \
		uv run jupyter nbconvert --to notebook --execute "$$nb" --output-dir data/notebook-runs || exit 1; \
	done
