import numpy as np
import pandas as pd
import pytest

from fintech_larper.analysis import (
    log_returns,
    naive_errors,
    return_summary,
    rolling_volatility,
    to_wide,
)

DATES = pd.to_datetime(["2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05"])


@pytest.fixture
def prices() -> pd.DataFrame:
    return pd.DataFrame(
        {"AAA": [100.0, 110.0, 99.0, 99.0], "BBB": [10.0, 10.0, 20.0, 10.0]},
        index=DATES,
    )


def test_to_wide(prices: pd.DataFrame) -> None:
    long = prices.stack().rename("close").rename_axis(["session_date", "ticker"])
    wide = to_wide(long.reset_index())
    pd.testing.assert_frame_equal(wide, prices, check_names=False, check_freq=False)


def test_log_returns(prices: pd.DataFrame) -> None:
    r = log_returns(prices)
    assert len(r) == 3
    assert r["AAA"].iloc[0] == pytest.approx(np.log(1.1))
    assert r["BBB"].sum() == pytest.approx(0.0)  # back to the starting price


def test_return_summary_columns(prices: pd.DataFrame) -> None:
    summary = return_summary(log_returns(prices))
    assert list(summary.index) == ["AAA", "BBB"]
    assert summary.loc["AAA", "days"] == 3


def test_rolling_volatility_window(prices: pd.DataFrame) -> None:
    vol = rolling_volatility(log_returns(prices), window=2)
    assert vol["AAA"].isna().sum() == 1
    assert (vol.dropna() >= 0).all().all()


def test_naive_errors_by_horizon(prices: pd.DataFrame) -> None:
    errs = naive_errors(prices, horizons=[1, 2])
    aaa = errs[errs["ticker"] == "AAA"].set_index(["horizon", "origin"])

    # h=1 from 2024-01-02: forecast 100, actual 110.
    first = aaa.loc[(1, DATES[0])]
    assert first["abs_error"] == pytest.approx(10.0)
    assert first["abs_pct_error"] == pytest.approx(10.0)
    assert first["log_error"] == pytest.approx(np.log(1.1))

    # Each horizon loses h origins at the end of the sample.
    assert (
        errs.groupby(["ticker", "horizon"]).size()
        == pd.Series(
            [3, 2, 3, 2],
            index=pd.MultiIndex.from_product([["AAA", "BBB"], [1, 2]]),
        )
    ).all()
