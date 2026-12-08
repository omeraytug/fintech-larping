"""Database schema, defined with SQLAlchemy Core.

`create_all` is idempotent (CREATE TABLE IF NOT EXISTS), which is enough while
the schema is young. Introduce Alembic migrations once tables need to change.
"""

from sqlalchemy import (
    BigInteger,
    CheckConstraint,
    Column,
    Date,
    DateTime,
    Double,
    ForeignKey,
    Integer,
    MetaData,
    SmallInteger,
    Table,
    Text,
    func,
)
from sqlalchemy.dialects.postgresql import ARRAY, JSONB

metadata = MetaData()

tickers = Table(
    "tickers",
    metadata,
    Column("symbol", Text, primary_key=True),
    Column("name", Text, nullable=False),
    Column("sector", Text, nullable=False),
    Column("size", Text, nullable=False),
    CheckConstraint("size IN ('large', 'mid', 'small')", name="ck_tickers_size"),
)

ingestion_runs = Table(
    "ingestion_runs",
    metadata,
    Column("id", BigInteger, primary_key=True, autoincrement=True),
    Column(
        "started_at", DateTime(timezone=True), nullable=False, server_default=func.now()
    ),
    Column("finished_at", DateTime(timezone=True)),
    Column("status", Text, nullable=False),
    Column("tickers", ARRAY(Text), nullable=False),
    Column("start_date", Date, nullable=False),
    Column("end_date", Date, nullable=False),
    Column("rows_upserted", Integer),
    Column("yfinance_version", Text, nullable=False),
    Column("error", Text),
    CheckConstraint(
        "status IN ('running', 'succeeded', 'failed')",
        name="ck_ingestion_runs_status",
    ),
)

daily_bars = Table(
    "daily_bars",
    metadata,
    Column("ticker", Text, ForeignKey("tickers.symbol"), primary_key=True),
    Column("session_date", Date, primary_key=True),
    Column("open", Double, nullable=False),
    Column("high", Double, nullable=False),
    Column("low", Double, nullable=False),
    # Yahoo's Close is split-adjusted; Adj Close also reflects dividends.
    Column("close", Double, nullable=False),
    Column("adj_close", Double, nullable=False),
    Column("volume", BigInteger, nullable=False),
    Column("dividends", Double, nullable=False, server_default="0"),
    Column("stock_splits", Double, nullable=False, server_default="0"),
    Column("ingestion_run_id", BigInteger, ForeignKey("ingestion_runs.id")),
    Column(
        "ingested_at",
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
    ),
)

# Market context (V3 data): index levels, not forecast targets. Prices only;
# Yahoo reports no volume for ^VIX.
market_bars = Table(
    "market_bars",
    metadata,
    Column("symbol", Text, primary_key=True),
    Column("session_date", Date, primary_key=True),
    Column("open", Double, nullable=False),
    Column("high", Double, nullable=False),
    Column("low", Double, nullable=False),
    Column("close", Double, nullable=False),
    Column("ingestion_run_id", BigInteger, ForeignKey("ingestion_runs.id")),
    Column(
        "ingested_at",
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
    ),
)

# Past earnings releases (V3 data). `session_date` is the first session whose
# close follows the release, the first one whose prices can reflect it. Only
# the timing is stored: Yahoo's EPS estimates and surprises are revised after
# the fact, so they are not information a model could have had.
earnings_events = Table(
    "earnings_events",
    metadata,
    Column("ticker", Text, ForeignKey("tickers.symbol"), primary_key=True),
    Column("session_date", Date, primary_key=True),
    Column("release_time", DateTime(timezone=True), nullable=False),
    Column("ingestion_run_id", BigInteger, ForeignKey("ingestion_runs.id")),
    Column(
        "ingested_at",
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
    ),
)

# Raw forecasts: metrics are computed later from these rows, so changing a
# metric never requires re-running a model.
forecasts = Table(
    "forecasts",
    metadata,
    Column("model", Text, primary_key=True),
    Column("model_version", Text, primary_key=True),
    Column("input_version", Text, primary_key=True),
    Column("ticker", Text, ForeignKey("tickers.symbol"), primary_key=True),
    Column("origin_date", Date, primary_key=True),
    Column("horizon", SmallInteger, primary_key=True),
    Column("target_date", Date, nullable=False),
    Column("point", Double, nullable=False),
    # e.g. {"0.025": 101.2, "0.1": 103.4, ..., "0.975": 110.8}
    Column("quantiles", JSONB, nullable=False, server_default="{}"),
    Column(
        "created_at", DateTime(timezone=True), nullable=False, server_default=func.now()
    ),
    CheckConstraint("horizon BETWEEN 1 AND 20", name="ck_forecasts_horizon"),
    CheckConstraint(
        "input_version IN ('V1', 'V2', 'V3')", name="ck_forecasts_input_version"
    ),
)

# One row per backtest run: everything needed to reproduce and compare it
# (V1 experiment spec §6 and §8).
backtest_runs = Table(
    "backtest_runs",
    metadata,
    Column("id", BigInteger, primary_key=True, autoincrement=True),
    Column("model", Text, nullable=False),
    Column("model_version", Text, nullable=False),
    Column("input_version", Text, nullable=False),
    Column("config", JSONB, nullable=False),
    Column("tickers", ARRAY(Text), nullable=False),
    Column("snapshot_sha256", Text, nullable=False),
    Column("git_sha", Text),
    Column("hardware", Text),
    Column(
        "started_at", DateTime(timezone=True), nullable=False, server_default=func.now()
    ),
    Column("finished_at", DateTime(timezone=True)),
    Column("status", Text, nullable=False),
    Column("forecasts_written", Integer),
    Column("crossed_quantiles", Integer),
    Column("fits", Integer),
    Column("wall_seconds", Double),
    Column("error", Text),
    CheckConstraint(
        "status IN ('running', 'succeeded', 'failed')",
        name="ck_backtest_runs_status",
    ),
)
