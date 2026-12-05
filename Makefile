.PHONY: check lint format test

check:
	uv run ruff check .
	uv run ruff format --check .
	uv run pytest

lint:
	uv run ruff check .

format:
	uv run ruff check . --fix
	uv run ruff format .

test:
	uv run pytest
