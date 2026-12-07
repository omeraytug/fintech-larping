from datetime import date

import numpy as np
import pandas as pd
import pytest

from fintech_larper.data.ingest import normalize_history
from fintech_larper.evaluation.bootstrap import ALL_TICKERS
from fintech_larper.evaluation.pull import REALIZED, pull_table, recent_z
from tests.factories import raw_yfinance_history

TICKERS = ["AAA", "BBB"]
PULL = 0.8  # log % of predicted move per unit z, toward the mean


@pytest.fixture(scope="module")
def bars() -> pd.DataFrame:
    return pd.concat(
        [
            normalize_history(
                raw_yfinance_history(date(2024, 1, 2), date(2024, 9, 3), seed=i), t
            )
            for i, t in enumerate(TICKERS)
        ],
        ignore_index=True,
    )


def forecasts_with_actuals(bars: pd.DataFrame, first: int = 45) -> pd.DataFrame:
    """Two models on every origin from session `first`: `naive` (no move) and
    `puller`, whose median moves exactly -PULL·z away from the last close."""
    z = recent_z(bars).set_index(["ticker", "session_date"])["z"]
    rows = []
    for ticker, one in bars.groupby("ticker"):
        close = one.set_index("session_date")["close"].sort_index()
        dates = close.index
        for i in range(first, len(dates) - 20):
            p_t = close.iloc[i]
            zt = z[(ticker, dates[i])]
            for h in (1, 5, 20):
                base = {
                    "ticker": ticker,
                    "origin_date": dates[i],
                    "horizon": h,
                    "target_date": dates[i + h],
                    "origin_close": p_t,
                    "actual": close.iloc[i + h],
                }
                # Stored medians carry float error (as naive's do in the DB).
                noise = 1 + 1e-15 * (i % 3 - 1)
                rows.append(base | {"model": "naive", "point": p_t * noise})
                rows.append(
                    base | {"model": "puller", "point": p_t * np.exp(-PULL * zt / 100)}
                )
    return pd.DataFrame(rows)


@pytest.fixture(scope="module")
def table(bars) -> pd.DataFrame:
    pull = pull_table(forecasts_with_actuals(bars), bars, reps=50)
    return pull.set_index(["model", "ticker", "horizon"]).sort_index()


def test_recent_z_is_the_zscore_within_the_last_40_closes(bars) -> None:
    z = recent_z(bars)
    one = bars[bars["ticker"] == "BBB"].sort_values("session_date")
    window = one["close"].iloc[20:60]
    expected = (window.iloc[-1] - window.mean()) / window.std(ddof=1)
    at = one["session_date"].iloc[59]
    got = z[(z["ticker"] == "BBB") & (z["session_date"] == at)]
    assert got["z"].item() == pytest.approx(expected)
    assert z.groupby("ticker")["z"].apply(lambda s: s.isna().sum()).eq(39).all()


def test_a_pull_toward_the_mean_has_its_slope(table) -> None:
    puller = table.loc["puller"]
    assert puller["slope"].to_numpy() == pytest.approx(-PULL)
    assert puller["lo"].to_numpy() == pytest.approx(-PULL)
    assert puller["spearman"].to_numpy() == pytest.approx(-1.0)
    naive = table.loc["naive"]
    assert naive["slope"].to_numpy() == pytest.approx(0.0)
    assert naive["spearman"].isna().all()  # no move: undefined, not noise


def test_realized_slope_is_the_regression_of_the_realized_move(bars, table) -> None:
    df = forecasts_with_actuals(bars)
    one = df[(df["model"] == "naive") & (df["ticker"] == "AAA") & (df["horizon"] == 5)]
    z = recent_z(bars).set_index(["ticker", "session_date"])["z"]
    x = z.reindex(list(zip(one["ticker"], one["origin_date"], strict=True))).to_numpy()
    y = 100 * np.log(one["actual"] / one["origin_close"]).to_numpy()
    expected = np.polyfit(x, y, 1)[0]
    row = table.loc[(REALIZED, "AAA", 5)]
    assert row["slope"] == pytest.approx(expected)
    assert row["lo"] < row["slope"] < row["hi"]


def test_all_is_the_mean_of_the_stocks(table) -> None:
    for model in (REALIZED, "naive", "puller"):
        per_stock = table.loc[[(model, t, 20) for t in TICKERS], "slope"].mean()
        assert table.loc[(model, ALL_TICKERS, 20), "slope"] == pytest.approx(per_stock)


def test_needs_bars_before_the_first_origin(bars) -> None:
    df = forecasts_with_actuals(bars, first=10)
    df = df[df["model"] == "naive"]
    with pytest.raises(ValueError, match="sessions of bars"):
        pull_table(df, bars, reps=10)
