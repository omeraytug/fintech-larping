"""Database engine and schema initialisation."""

from sqlalchemy import Engine, create_engine
from sqlalchemy.dialects.postgresql import insert

from fintech_larper.config import TICKERS, get_settings
from fintech_larper.data.schema import metadata, tickers


def get_engine(url: str | None = None) -> Engine:
    return create_engine(url or get_settings().db_url)


def seed_tickers(engine: Engine) -> None:
    """Insert or update the configured stock basket in the tickers table."""
    rows = [
        {"symbol": t.symbol, "name": t.name, "sector": t.sector, "size": t.size}
        for t in TICKERS
    ]
    stmt = insert(tickers).values(rows)
    stmt = stmt.on_conflict_do_update(
        index_elements=[tickers.c.symbol],
        set_={c: stmt.excluded[c] for c in ("name", "sector", "size")},
    )
    with engine.begin() as conn:
        conn.execute(stmt)


def init_db(engine: Engine) -> None:
    """Create all tables (if missing) and seed the tickers. Safe to re-run."""
    metadata.create_all(engine)
    seed_tickers(engine)
