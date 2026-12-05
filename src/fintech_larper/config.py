"""Project-wide constants and environment settings.

This module is the single source of truth for the stock basket and the
experiment's date boundaries (see docs/PROJECT_DECISIONS.md #1 and #9).
"""

from dataclasses import dataclass
from datetime import date
from functools import lru_cache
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

# Decision #9: expanding-window walk-forward.
HISTORY_START = date(2016, 1, 1)  # first U.S. session of 2016 is the start
TRAIN_END = date(2021, 12, 31)  # initial training period ends here
EVAL_END = date(2026, 10, 2)  # last session of the evaluation period

MAX_HORIZON = 20  # forecast t+1 ... t+20 trading sessions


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
