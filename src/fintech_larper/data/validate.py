"""Data-quality checks for normalized daily bars.

Each check is a pure function taking a normalized bars DataFrame (see
`ingest.normalize_history`) and returning a `ValidationIssue` or None.
"""

from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import date

import pandas as pd

from fintech_larper.calendar import xnys_sessions

PRICE_COLUMNS = ["open", "high", "low", "close", "adj_close"]
REQUIRED_COLUMNS = [*PRICE_COLUMNS, "volume", "dividends", "stock_splits"]
MAX_LISTED_DATES = 10


@dataclass(frozen=True)
class ValidationIssue:
    check: str
    message: str
    dates: tuple[str, ...] = ()


@dataclass
class ValidationReport:
    ticker: str
    rows: int
    issues: list[ValidationIssue] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.issues

    def summary(self) -> str:
        if self.ok:
            return f"{self.ticker}: OK ({self.rows} rows)"
        lines = [f"{self.ticker}: {len(self.issues)} issue(s) in {self.rows} rows"]
        for issue in self.issues:
            lines.append(f"  - [{issue.check}] {issue.message}")
            if issue.dates:
                lines.append(f"    e.g. {', '.join(issue.dates)}")
        return "\n".join(lines)


def _dates(values) -> tuple[str, ...]:
    return tuple(
        pd.Timestamp(d).strftime("%Y-%m-%d") for d in list(values)[:MAX_LISTED_DATES]
    )


def _issue_from_mask(
    df: pd.DataFrame, mask: pd.Series, check: str, what: str
) -> ValidationIssue | None:
    count = int(mask.sum())
    if count == 0:
        return None
    return ValidationIssue(
        check, f"{count} row(s) {what}", _dates(df.loc[mask, "session_date"])
    )


def check_missing_values(df: pd.DataFrame) -> ValidationIssue | None:
    mask = df[REQUIRED_COLUMNS].isna().any(axis=1)
    return _issue_from_mask(df, mask, "missing_values", "have missing values")


def check_duplicate_dates(df: pd.DataFrame) -> ValidationIssue | None:
    mask = df["session_date"].duplicated(keep=False)
    return _issue_from_mask(df, mask, "duplicate_dates", "share a session date")


def check_non_positive_prices(df: pd.DataFrame) -> ValidationIssue | None:
    mask = (df[PRICE_COLUMNS] <= 0).any(axis=1)
    return _issue_from_mask(df, mask, "non_positive_prices", "have a price <= 0")


def check_negative_volume(df: pd.DataFrame) -> ValidationIssue | None:
    mask = df["volume"] < 0
    return _issue_from_mask(df, mask, "negative_volume", "have negative volume")


def check_high_low_consistency(df: pd.DataFrame) -> ValidationIssue | None:
    high_bad = df["high"] < df[["open", "low", "close"]].max(axis=1)
    low_bad = df["low"] > df[["open", "high", "close"]].min(axis=1)
    return _issue_from_mask(
        df,
        high_bad | low_bad,
        "high_low_consistency",
        "violate low <= open/close <= high",
    )


def check_non_session_dates(df: pd.DataFrame) -> ValidationIssue | None:
    dates = pd.DatetimeIndex(df["session_date"])
    sessions = xnys_sessions(dates.min(), dates.max())
    extra = dates.difference(sessions)
    if extra.empty:
        return None
    return ValidationIssue(
        "non_session_dates",
        f"{len(extra)} row(s) fall on non-trading days",
        _dates(extra),
    )


def check_missing_sessions(
    df: pd.DataFrame,
    expected_start: date | None = None,
    expected_end: date | None = None,
) -> ValidationIssue | None:
    """All XNYS sessions in the expected range must be present.

    Defaults to the data's own first/last date, which only catches interior
    gaps; pass the requested range to also catch truncated history.
    """
    dates = pd.DatetimeIndex(df["session_date"])
    start = expected_start or dates.min()
    end = expected_end or dates.max()
    missing = xnys_sessions(start, end).difference(dates)
    if missing.empty:
        return None
    return ValidationIssue(
        "missing_sessions",
        f"{len(missing)} trading session(s) missing between {start} and {end}",
        _dates(missing),
    )


ROW_CHECKS: tuple[Callable[[pd.DataFrame], ValidationIssue | None], ...] = (
    check_missing_values,
    check_duplicate_dates,
    check_non_positive_prices,
    check_negative_volume,
    check_high_low_consistency,
    check_non_session_dates,
)


def validate_bars(
    df: pd.DataFrame,
    ticker: str,
    expected_start: date | None = None,
    expected_end: date | None = None,
) -> ValidationReport:
    report = ValidationReport(ticker=ticker, rows=len(df))
    if df.empty:
        report.issues.append(ValidationIssue("empty", "no rows returned"))
        return report

    for check in ROW_CHECKS:
        if issue := check(df):
            report.issues.append(issue)
    if issue := check_missing_sessions(df, expected_start, expected_end):
        report.issues.append(issue)
    return report
