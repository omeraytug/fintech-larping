"""The pool's stock list (docs/POOL_SPEC.md §2.1): reading the N-PORT
filings, one row per company, the fixed-seed stratified draw, and the
ticker rules. No network: OpenFIGI is faked."""

import pandas as pd
import pytest

from fintech_larper.data import pool

NPORT = """<?xml version="1.0" encoding="UTF-8"?>
<edgarSubmission xmlns="http://www.sec.gov/edgar/nport">
  <formData>
    <genInfo><repPdDate>{date}</repPdDate></genInfo>
    <invstOrSecs>{items}</invstOrSecs>
  </formData>
</edgarSubmission>"""

ITEM = """<invstOrSec>
  <name>{name}</name><title>{name}</title><cusip>{cusip}</cusip>
  <identifiers><isin value="{isin}"/></identifiers>
  <balance>{balance}</balance><valUSD>{value}</valUSD><pctVal>0.1</pctVal>
  <assetCat>{cat}</assetCat><invCountry>US</invCountry>
</invstOrSec>"""


def filing(items, date="2021-12-31") -> bytes:
    return NPORT.format(
        date=date,
        items="".join(
            ITEM.format(name=n, cusip=c, isin=i, balance=b, value=v, cat=k)
            for n, c, i, b, v, k in items
        ),
    ).encode()


def positions(rows) -> pd.DataFrame:
    """Positions as `read_filings` returns them."""
    columns = ["name", "cusip", "isin", "value_usd", "fund", "stratum"]
    table = pd.DataFrame(rows, columns=columns)
    return table.assign(
        title=table["name"],
        balance=10.0,
        pct=0.1,
        asset_cat="EC",
        country="US",
        accession="x",
    )


# --- Reading a filing -------------------------------------------------------------


def test_holdings_reads_every_position_and_the_report_date() -> None:
    xml = filing(
        [
            ("Alpha Inc", "000001101", "US0000011010", 100, 5000.0, "EC"),
            ("Cash fund", "000002101", "US0000021010", 1, 10.0, "STIV"),
        ]
    )
    date, table = pool.holdings(xml)
    assert date == "2021-12-31"
    assert list(table["name"]) == ["Alpha Inc", "Cash fund"]
    assert table.loc[0, "isin"] == "US0000011010"
    assert table.loc[0, "value_usd"] == 5000.0 and table.loc[0, "balance"] == 100


def test_read_filings_refuses_another_report_date(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(pool, "NPORT_DIR", tmp_path)
    f = pool.Filing("IVV", "large", "1")
    f.path.write_bytes(filing([], date="2022-03-31"))
    with pytest.raises(ValueError, match="report date 2022-03-31"):
        pool.read_filings((f,))


def test_the_committed_filings_are_those_of_the_spec() -> None:
    table = pool.read_filings()
    stocks = table[table["asset_cat"] == pool.EQUITY]
    assert stocks.groupby("fund").size().to_dict() == {
        "IVV": 505,
        "IJH": 400,
        "IJR": 602,
    }
    assert set(pool.PROJECT_CUSIPS) <= set(stocks["cusip"])


# --- Companies ------------------------------------------------------------------------


def test_companies_keep_one_row_per_company_without_the_project_stocks() -> None:
    table = positions(
        [
            ("Alphabet A", "02079K305", "US02079K3059", 900.0, "IVV", "large"),
            ("Alphabet C", "02079K107", "US02079K1079", 800.0, "IVV", "large"),
            ("Moved Co", "12740C103", "US12740C1036", 50.0, "IJH", "mid"),
            ("Moved Co", "12740C103", "US12740C1036", 70.0, "IJR", "small"),
            ("Irish plc", pool.NO_CUSIP, "IE00BLP1HW54", 60.0, "IVV", "large"),
            ("Other plc", pool.NO_CUSIP, "IE00B4BNMY34", 60.0, "IVV", "large"),
            ("NVIDIA", "67066G104", "US67066G1040", 999.0, "IVV", "large"),
        ]
    )
    out = pool.companies(table)
    assert list(out["name"]) == ["Other plc", "Irish plc", "Alphabet A", "Moved Co"]
    assert out.set_index("name").loc["Moved Co", "stratum"] == "small"
    assert (out["price_usd"] == out["value_usd"] / 10.0).all()


def test_companies_ignore_other_assets() -> None:
    table = positions([("Futures", "000003101", "US0000031010", 5.0, "IVV", "large")])
    table["asset_cat"] = "DE"
    assert pool.companies(table).empty


# --- The draw -------------------------------------------------------------------------


def test_allocation_is_proportional_and_exact() -> None:
    out = pool.allocation({"large": 497, "mid": 399, "small": 599}, 500)
    assert out == {"large": 166, "mid": 134, "small": 200}
    assert sum(pool.allocation({"a": 1, "b": 1, "c": 1}, 2).values()) == 2
    with pytest.raises(ValueError):
        pool.allocation({"a": 3}, 4)


def synthetic(n_per_stratum=(50, 40, 60)) -> pd.DataFrame:
    rows = []
    for stratum, n in zip(("large", "mid", "small"), n_per_stratum, strict=True):
        rows += [
            {"isin": f"US{stratum[0]}{i:09d}", "stratum": stratum} for i in range(n)
        ]
    return pd.DataFrame(rows)


def test_draw_is_fixed_by_the_seed_and_stratified() -> None:
    table = synthetic()
    a, b = pool.draw(table, size=30, seed=1), pool.draw(table, size=30, seed=1)
    assert a.equals(b)
    assert a["stratum"].value_counts().to_dict() == {"large": 10, "mid": 8, "small": 12}
    assert a["isin"].is_unique and set(a["isin"]) <= set(table["isin"])
    assert not pool.draw(table, size=30, seed=2)["isin"].equals(a["isin"])


def test_draw_does_not_depend_on_row_order() -> None:
    table = synthetic()
    shuffled = table.sample(frac=1, random_state=3)
    assert pool.draw(table, size=30).equals(pool.draw(shuffled, size=30))


def test_the_committed_draw_is_reproduced() -> None:
    sample = pool.draw(pool.companies(pool.read_filings()))
    committed = pd.read_csv(pool.SAMPLE_PATH, dtype={"cusip": str})
    assert list(sample["isin"]) == list(committed["isin"])
    assert sample["stratum"].value_counts().to_dict() == {
        "small": 200,
        "large": 166,
        "mid": 134,
    }


# --- Tickers --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "listing, root",
    [
        ("DFSEUR", "DFS"),
        ("TWTRUSD", "TWTR"),
        ("MRO*", "MRO"),
        ("FLT1EUR", "FLT"),
        ("HES", "HES"),
    ],
)
def test_listing_root(listing, root) -> None:
    assert pool.listing_root(listing) == root


def test_yahoo_symbol_writes_share_classes_with_a_dash() -> None:
    assert pool.yahoo_symbol("BRK/B") == "BRK-B"
    assert pool.yahoo_symbol("NVDA") == "NVDA"


def sample_of(*isins_and_cusips) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {"isin": i, "cusip": c, "name": f"Co {i}", "stratum": "large"}
            for i, c in isins_and_cusips
        ]
    )


def test_resolve_prefers_override_then_isin_then_listings() -> None:
    sample = sample_of(("I1", "C1"), ("I2", "C2"), ("I3", "C3"), ("I4", "C4"))
    answers = {
        "I1": {"isin": [{"ticker": "AAA"}]},
        "I2": {"isin": [{"ticker": "BRK/B"}]},
        "I3": {
            "isin": [],
            "cusip": [{"ticker": "OLDEUR"}, {"ticker": "OLD*"}, {"ticker": "XYZ"}],
        },
        "I4": {"isin": [], "cusip": []},
    }
    overrides = pd.DataFrame([{"isin": "I1", "ticker": "AAB", "note": "renamed"}])
    out = pool.resolve_tickers(sample, answers, overrides).set_index("isin")
    assert out.loc["I1", ["ticker", "source", "note"]].tolist() == [
        "AAB",
        "override",
        "renamed",
    ]
    assert out.loc["I2", ["ticker", "source"]].tolist() == ["BRK-B", "openfigi-isin"]
    assert out.loc["I3", ["ticker", "source"]].tolist() == ["OLD", "openfigi-listings"]
    assert out.loc["I4", ["ticker", "source"]].tolist() == ["", "unresolved"]


def test_lookup_asks_by_cusip_only_where_the_isin_finds_nothing() -> None:
    sample = sample_of(("I1", "C1"), ("I2", "C2"), ("I3", pool.NO_CUSIP))
    calls = []

    def post(jobs):
        calls.append(jobs)
        return [
            {"data": [{"ticker": "AAA"}]}
            if j["idValue"] in ("I1", "C2")
            else {"warning": pool.NO_MATCH}
            for j in jobs
        ]

    out = pool.openfigi_lookup(sample, post=post, pause=0, retry_pause=0)
    assert [j["idType"] for j in calls[0]] == ["ID_ISIN"] * 3
    assert calls[1] == [{"idType": "ID_CUSIP", "idValue": "C2"}]  # not the no-CUSIP row
    assert out["I1"] == {"isin": [{"ticker": "AAA"}]}
    assert out["I2"]["cusip"] == [{"ticker": "AAA"}]
    assert "cusip" not in out["I3"]


def test_lookup_retries_a_refused_batch() -> None:
    sample = sample_of(("I1", "C1"))
    attempts = []

    def post(jobs):
        attempts.append(jobs)
        if len(attempts) == 1:
            raise pool.OpenFigiRefusal(
                "OpenFIGI answered {'error': 'Too Many Requests'}"
            )
        return [{"data": [{"ticker": "AAA"}]}]

    out = pool.openfigi_lookup(sample, post=post, pause=0, retry_pause=0)
    assert len(attempts) == 2 and out["I1"]["isin"] == [{"ticker": "AAA"}]


def test_the_committed_draw_is_never_overwritten(tmp_path) -> None:
    from fintech_larper.cli import _write_once

    path = tmp_path / "sample.csv"
    table = pd.DataFrame({"isin": ["A", "B"]})
    assert _write_once(path, table)
    assert not _write_once(path, table)  # same content: left as it is
    with pytest.raises(RuntimeError, match="different content"):
        _write_once(path, pd.DataFrame({"isin": ["A", "C"]}))
    assert path.read_text() == table.to_csv(index=False)


def test_lookup_retries_a_failed_job_and_never_stores_it_as_no_match() -> None:
    sample = sample_of(("I1", "C1"))
    answers = iter([[{"error": "Internal error"}], [{"data": [{"ticker": "AAA"}]}]])
    out = pool.openfigi_lookup(
        sample, post=lambda jobs: next(answers), pause=0, retry_pause=0
    )
    assert out["I1"]["isin"] == [{"ticker": "AAA"}]


def test_lookup_fails_at_once_on_a_bug() -> None:
    calls = []

    def post(jobs):
        calls.append(jobs)
        raise KeyError("not a network error")

    with pytest.raises(KeyError):
        pool.openfigi_lookup(sample_of(("I1", "C1")), post=post, pause=0, retry_pause=0)
    assert len(calls) == 1


def test_resolve_refuses_repeated_overrides_and_shared_tickers() -> None:
    sample = sample_of(("I1", "C1"), ("I2", "C2"))
    answers = {"I1": {"isin": [{"ticker": "AAA"}]}, "I2": {"isin": [{"ticker": "AAA"}]}}
    none = pd.DataFrame(columns=["isin", "ticker", "note"])
    with pytest.raises(ValueError, match="more than one company"):
        pool.resolve_tickers(sample, answers, none)
    twice = pd.DataFrame([{"isin": "I1", "ticker": "X", "note": ""}] * 2)
    with pytest.raises(ValueError, match="more than once"):
        pool.resolve_tickers(sample, answers, twice)
