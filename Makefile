.PHONY: check lint format test test-integration test-all \
	db-up db-down db-shell db-init ingest snapshot

# --- Code quality -----------------------------------------------------------

check:
	uv run ruff check .
	uv run ruff format --check .
	uv run pytest -m "not integration"

lint:
	uv run ruff check .

format:
	uv run ruff check . --fix
	uv run ruff format .

test:
	uv run pytest -m "not integration"

test-integration:
	uv run pytest -m integration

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

# --- Data -------------------------------------------------------------------

ingest:
	uv run fintech-larper ingest

snapshot:
	uv run fintech-larper snapshot
