"""Project-wide constants and environment settings.

This module is the single source of truth for the stock basket and the
experiment's date boundaries (see docs/PROJECT_DECISIONS.md #1 and #9).
"""

from dataclasses import dataclass
from datetime import date
from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict
from sqlalchemy.engine import URL, make_url


@dataclass(frozen=True)
class Ticker:
    symbol: str
    name: str
    sector: str
    size: Literal["large", "mid", "small"]


TICKERS: tuple[Ticker, ...] = (
    Ticker("NVDA", "NVIDIA", "Information Technology", "large"),
    Ticker("FDS", "FactSet Research Systems", "Financials", "mid"),
    Ticker("XOM", "Exxon Mobil", "Energy", "large"),
    Ticker("HAE", "Haemonetics", "Healthcare", "mid"),
    Ticker("JJSF", "J&J Snack Foods", "Consumer Staples", "small"),
)

SYMBOLS: tuple[str, ...] = tuple(t.symbol for t in TICKERS)

# Market context stored alongside the stocks (V3 data): the S&P 500 index and
# Cboe's VIX. These are not forecast; they are information for V3 inputs.
MARKET_SYMBOLS: tuple[str, ...] = ("^GSPC", "^VIX")

# Decision #9: expanding-window walk-forward.
HISTORY_START = date(2016, 1, 1)  # first U.S. session of 2016 is the start
TRAIN_END = date(2021, 12, 31)  # initial training period ends here
EVAL_END = date(2026, 10, 2)  # last session of the evaluation period
# Earnings events are stored from two years before HISTORY_START, so features
# at the first origins can see a full year of earlier events.
EARNINGS_START = date(2014, 1, 1)

MAX_HORIZON = 20  # forecast t+1 ... t+20 trading sessions

# Decision #11: every model emits these quantiles of close(t+h); the median is
# the point forecast. Central intervals: 50 / 80 / 90 / 95 %.
QUANTILES: tuple[float, ...] = (0.025, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.975)
MEDIAN_INDEX = QUANTILES.index(0.5)

# Decision #4: information available to models per input version.
INPUT_COLUMNS: dict[str, tuple[str, ...]] = {
    "V1": ("open", "high", "low", "close"),
    "V2": ("open", "high", "low", "close", "volume"),
    # V3 spec §2: the S&P 500 and VIX closes and the earnings timing, built
    # from the market and earnings snapshots (data.inputs.add_v3_columns).
    "V3": (
        "open",
        "high",
        "low",
        "close",
        "volume",
        "market_close",
        "vix_close",
        "earn_since",
        "earn_next",
    ),
}

# V1 experiment spec §2: the frozen data every backtest runs on.
SNAPSHOT_PATH = Path("data/snapshots/bars_20160101_20261002.parquet")
SNAPSHOT_SHA256 = "80e8a054424d868cfd4c6ae291948f63a9ccc309aac0ca4707f256346e01b4e3"

# V3 data: market series and earnings events, each a frozen file of its own
# (docs/DATA.md). The bars snapshot above is unchanged by them.
MARKET_SNAPSHOT_PATH = Path("data/snapshots/market_20160101_20261002.parquet")
MARKET_SNAPSHOT_SHA256 = (
    "0c9dae9052aa0eb39ad5fff16ed3be60d1e65a0136710f771dc561ea96acbed5"
)
EARNINGS_SNAPSHOT_PATH = Path("data/snapshots/earnings_20140101_20261002.parquet")
EARNINGS_SNAPSHOT_SHA256 = (
    "2c7d9823a3ed9959e2b51b24b34ba4c8aa5ed4941120b4b0dc1aeefdb8aedbc3"
)


class Settings(BaseSettings):
    """Runtime settings read from the environment or a local .env file.

    The password is never hardcoded: it comes from POSTGRES_PASSWORD in the
    (gitignored) .env file or the environment. DATABASE_URL, if set, overrides
    the individual POSTGRES_* values.
    """

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    postgres_user: str = "larper"
    postgres_password: SecretStr = SecretStr("")
    postgres_host: str = "localhost"
    postgres_port: int = 5432
    postgres_db: str = "larper"
    database_url: str | None = None
    # Experiment tracking (M6): unset means tracking is off.
    mlflow_tracking_uri: str | None = None

    @property
    def db_url(self) -> URL:
        if self.database_url:
            return make_url(self.database_url)
        return URL.create(
            "postgresql+psycopg",
            username=self.postgres_user,
            password=self.postgres_password.get_secret_value() or None,
            host=self.postgres_host,
            port=self.postgres_port,
            database=self.postgres_db,
        )


@lru_cache
def get_settings() -> Settings:
    return Settings()
