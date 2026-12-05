"""Integration fixtures: a throwaway `<db>_test` database on the configured server.

Tests never touch the development database itself.
"""

from collections.abc import Iterator

import pytest
from sqlalchemy import Engine, create_engine, text
from sqlalchemy.exc import OperationalError

from fintech_larper.config import get_settings
from fintech_larper.data.db import init_db
from fintech_larper.data.schema import metadata


@pytest.fixture(scope="session")
def test_engine() -> Iterator[Engine]:
    base_url = get_settings().db_url
    test_db = f"{base_url.database}_test"
    admin = create_engine(base_url, isolation_level="AUTOCOMMIT")
    try:
        with admin.connect() as conn:
            conn.execute(text(f'DROP DATABASE IF EXISTS "{test_db}" WITH (FORCE)'))
            conn.execute(text(f'CREATE DATABASE "{test_db}"'))
    except OperationalError as exc:
        raise RuntimeError(
            "PostgreSQL is not reachable at DATABASE_URL. Start it with `make db-up`."
        ) from exc

    engine = create_engine(base_url.set(database=test_db))
    yield engine

    engine.dispose()
    with admin.connect() as conn:
        conn.execute(text(f'DROP DATABASE IF EXISTS "{test_db}" WITH (FORCE)'))
    admin.dispose()


@pytest.fixture
def engine(test_engine: Engine) -> Engine:
    """A freshly initialised schema for each test."""
    metadata.drop_all(test_engine)
    init_db(test_engine)
    return test_engine
