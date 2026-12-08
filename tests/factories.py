"""Synthetic market data for tests."""

from datetime import date, timedelta

import numpy as np
import pandas as pd

from fintech_larper.calendar import xnys_sessions


def raw_yfinance_history(
    start: date, end: date, base_price: float = 100.0, seed: int = 0
) -> pd.DataFrame:
    """A frame shaped like `yf.Ticker(...).history(auto_adjust=False, actions=True)`.

    Covers XNYS sessions in [start, end), with a tz-aware New York index.
    """
    sessions = xnys_sessions(start, end - timedelta(days=1))
    rng = np.random.default_rng(seed)
    close = base_price * np.exp(np.cumsum(rng.normal(0, 0.01, len(sessions))))
    open_ = close * (1 + rng.normal(0, 0.003, len(sessions)))
    high = np.maximum(open_, close) * 1.01
    low = np.minimum(open_, close) * 0.99
    index = pd.DatetimeIndex(sessions, name="Date").tz_localize("America/New_York")
    return pd.DataFrame(
        {
            "Open": open_,
            "High": high,
            "Low": low,
            "Close": close,
            "Adj Close": close * 0.98,
            "Volume": rng.integers(1_000_000, 5_000_000, len(sessions)),
            "Dividends": 0.0,
            "Stock Splits": 0.0,
        },
        index=index,
    )


def raw_earnings_dates(
    start: date, end: date, every: int = 63, hour: int = 16
) -> pd.DataFrame:
    """A frame shaped like `yf.Ticker(...).get_earnings_dates()`: one release
    every `every` sessions in [start, end) at `hour` New York time, newest
    first, with the EPS columns Yahoo adds."""
    sessions = xnys_sessions(start, end - timedelta(days=1))[::every]
    index = pd.DatetimeIndex(
        sessions + pd.Timedelta(hours=hour), name="Earnings Date"
    ).tz_localize("America/New_York")
    n = len(index)
    return pd.DataFrame(
        {
            "EPS Estimate": np.full(n, 1.0),
            "Reported EPS": np.full(n, 1.1),
            "Surprise(%)": np.full(n, 10.0),
        },
        index=index,
    ).iloc[::-1]


def bars(start: date = date(2024, 1, 2), end: date = date(2024, 2, 1)) -> pd.DataFrame:
    """A valid normalized bars frame (the `daily_bars` layout)."""
    from fintech_larper.data.ingest import normalize_history

    return normalize_history(raw_yfinance_history(start, end), "TEST")


def stock_frame(
    start: date = date(2024, 1, 2),
    end: date = date(2024, 7, 1),
    seed: int = 0,
    input_version: str = "V1",
) -> pd.DataFrame:
    """One stock's history indexed by session_date, with the columns of
    `input_version` (the model input; V2 adds volume, V3 the market closes
    and the earnings timing of `market_frame` and `earnings_sessions`)."""
    from fintech_larper.config import INPUT_COLUMNS
    from fintech_larper.data.ingest import normalize_history
    from fintech_larper.data.inputs import add_v3_columns

    df = normalize_history(raw_yfinance_history(start, end, seed=seed), "TEST")
    if input_version == "V3":
        sessions = pd.DatetimeIndex(df["session_date"])
        events = pd.DataFrame(
            {"ticker": "TEST", "session_date": earnings_sessions(start, end, seed)}
        )
        df = add_v3_columns(df, market_frame(sessions, seed), events)
    return df.set_index("session_date")[list(INPUT_COLUMNS[input_version])]


def market_frame(sessions: pd.DatetimeIndex, seed: int = 0) -> pd.DataFrame:
    """S&P 500 and VIX rows (the `market_bars` layout, close only matters)
    for `sessions`: a random walk, and a positive series around 18."""
    rng = np.random.default_rng(1000 + seed)
    n = len(sessions)
    spx = 4000 * np.exp(np.cumsum(rng.normal(0, 0.01, n)))
    vix = 18 * np.exp(np.cumsum(rng.normal(0, 0.05, n)) * 0.3)
    rows = []
    for symbol, close in (("^GSPC", spx), ("^VIX", vix)):
        rows.append(
            pd.DataFrame(
                {
                    "symbol": symbol,
                    "session_date": sessions,
                    "open": close,
                    "high": close,
                    "low": close,
                    "close": close,
                }
            )
        )
    return pd.concat(rows, ignore_index=True)


def earnings_sessions(start: date, end: date, seed: int = 0) -> pd.DatetimeIndex:
    """Quarterly earnings sessions from two years before `start` to `end`:
    roughly every 63 sessions, jittered by up to 3 sessions."""
    calendar = xnys_sessions(start - timedelta(days=730), end)
    rng = np.random.default_rng(2000 + seed)
    at = np.arange(5, len(calendar), 63) + rng.integers(
        -3, 4, size=len(range(5, len(calendar), 63))
    )
    return calendar[np.clip(at, 0, len(calendar) - 1)]


def in_memory_forecasts(
    bars: pd.DataFrame,
    model_classes,
    train_end: date,
    eval_end: date,
) -> pd.DataFrame:
    """What `load_forecasts` returns, generated in memory instead of the DB."""
    from fintech_larper.evaluation.metrics import QUANTILE_COLUMNS
    from fintech_larper.evaluation.runner import generate_forecasts, stock_frame
    from fintech_larper.evaluation.walk_forward import forecast_origins

    frames = []
    for cls in model_classes:
        for ticker in bars["ticker"].unique():
            frame = stock_frame(bars, ticker, "V1")
            origins = forecast_origins(frame.index, train_end, eval_end)
            df, _ = generate_forecasts(cls(), frame, origins)
            # Native quantiles and sampled paths are not read by reports.
            df = df.drop(columns=["native", "samples"], errors="ignore")
            q = pd.DataFrame(df.pop("quantiles").tolist(), columns=QUANTILE_COLUMNS)
            frames.append(
                pd.concat([df, q], axis=1).assign(model=cls.name, ticker=ticker)
            )
    return pd.concat(frames, ignore_index=True)


class RecordingTracker:
    """An in-memory `Tracker`: records every call instead of talking to MLflow."""

    def __init__(self) -> None:
        self.runs: dict[str, dict] = {}

    def start_run(self, experiment, name, tags=None, parent_run_id=None) -> str:
        run_id = f"run{len(self.runs)}"
        self.runs[run_id] = {
            "experiment": experiment,
            "name": name,
            "tags": dict(tags or {}),
            "parent": parent_run_id,
            "params": {},
            "metrics": {},  # name -> {step: value}
            "artifacts": [],
            "status": "RUNNING",
        }
        return run_id

    def log_params(self, run_id, params) -> None:
        self.runs[run_id]["params"] |= dict(params)

    def log_metrics(self, run_id, metrics, step=0) -> None:
        for key, value in metrics.items():
            self.runs[run_id]["metrics"].setdefault(key, {})[step] = float(value)

    def log_artifacts(self, run_id, paths) -> None:
        self.runs[run_id]["artifacts"] += list(paths)

    def end_run(self, run_id, status="FINISHED") -> None:
        self.runs[run_id]["status"] = status
