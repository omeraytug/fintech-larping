"""The pool of training stocks (docs/POOL_SPEC.md §2.1).

The pool is drawn from the stock holdings of three iShares ETFs on
2021-12-31, as their Form N-PORT filings with the SEC report them: IVV
(S&P 500), IJH (S&P MidCap 400) and IJR (S&P SmallCap 600), together the
S&P Composite 1500. The filings are committed under `pool/nport/`, so the
list uses no information after 2021 and the draw can be repeated exactly.

* `holdings` reads one filing: every position, with its CUSIP and ISIN
  (the filings carry no tickers), share count and value.
* `companies` keeps the stock positions, one per company: the share class
  with the larger position value, and a stock held by two funds in the
  fund with the larger position. The five project stocks are left out.
* `draw` picks `POOL_SIZE` companies at random with a fixed seed, in
  proportion to the three indexes, before any ticker is looked up, so a
  company's later survival cannot affect whether it is drawn.
"""

import xml.etree.ElementTree as ET
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

POOL_DIR = Path("pool")
NPORT_DIR = POOL_DIR / "nport"
COMPANIES_PATH = POOL_DIR / "companies.csv"
SAMPLE_PATH = POOL_DIR / "sample.csv"

REPORT_DATE = "2021-12-31"
POOL_SIZE = 500
SEED = 20211231


@dataclass(frozen=True)
class Filing:
    fund: str
    stratum: str  # large, mid or small
    accession: str

    @property
    def path(self) -> Path:
        return NPORT_DIR / f"{self.fund}_{self.accession}.xml"


# Spec §2.1: report period 2021-12-31, all filed 2022-02-25.
FILINGS: tuple[Filing, ...] = (
    Filing("IVV", "large", "0001752724-22-046281"),
    Filing("IJH", "mid", "0001752724-22-046262"),
    Filing("IJR", "small", "0001752724-22-046380"),
)

# The five project stocks, by CUSIP: never drawn into the pool.
PROJECT_CUSIPS: Mapping[str, str] = {
    "67066G104": "NVDA",
    "303075105": "FDS",
    "30231G102": "XOM",
    "405024100": "HAE",
    "466032109": "JJSF",
}

NO_CUSIP = "000000000"  # what the filings give for some non-US issuers
NS = "{http://www.sec.gov/edgar/nport}"
EQUITY = "EC"  # N-PORT asset category: common equity

HOLDING_COLUMNS = (
    "name",
    "title",
    "cusip",
    "isin",
    "balance",
    "value_usd",
    "pct",
    "asset_cat",
    "country",
)


def _text(node: ET.Element, tag: str) -> str:
    found = node.find(NS + tag)
    return "" if found is None or found.text is None else found.text.strip()


def holdings(xml: bytes) -> tuple[str, pd.DataFrame]:
    """The report date and every position of one N-PORT filing."""
    root = ET.fromstring(xml)
    report = root.find(f".//{NS}repPdDate")
    if report is None or not report.text:
        raise ValueError("the filing has no report date")
    rows = []
    for item in root.iter(NS + "invstOrSec"):
        isin = item.find(f"{NS}identifiers/{NS}isin")
        rows.append(
            {
                "name": _text(item, "name"),
                "title": _text(item, "title"),
                "cusip": _text(item, "cusip"),
                "isin": "" if isin is None else isin.get("value", ""),
                "balance": float(_text(item, "balance") or "nan"),
                "value_usd": float(_text(item, "valUSD") or "nan"),
                "pct": float(_text(item, "pctVal") or "nan"),
                "asset_cat": _text(item, "assetCat"),
                "country": _text(item, "invCountry"),
            }
        )
    return report.text.strip(), pd.DataFrame(rows, columns=list(HOLDING_COLUMNS))


def read_filings(filings: tuple[Filing, ...] = FILINGS) -> pd.DataFrame:
    """Every position of the committed filings, with fund and stratum."""
    parts = []
    for filing in filings:
        report, table = holdings(filing.path.read_bytes())
        if report != REPORT_DATE:
            raise ValueError(f"{filing.path}: report date {report}, not {REPORT_DATE}")
        parts.append(
            table.assign(
                fund=filing.fund, stratum=filing.stratum, accession=filing.accession
            )
        )
    return pd.concat(parts, ignore_index=True)


def company_key(cusip: str, isin: str) -> str:
    """The issuer part of the CUSIP (its first six characters), shared by a
    company's share classes; the whole ISIN where the filing gives no
    CUSIP."""
    if cusip and cusip != NO_CUSIP:
        return cusip[:6]
    if not isin:
        raise ValueError("a position has neither CUSIP nor ISIN")
    return isin


def companies(positions: pd.DataFrame) -> pd.DataFrame:
    """One row per company among the stock positions, without the project
    stocks: the position with the larger value where a company has two
    share classes or is held by two funds. Sorted by ISIN."""
    stocks = positions[positions["asset_cat"] == EQUITY].copy()
    if stocks["isin"].eq("").any():
        raise ValueError("a stock position has no ISIN")
    stocks = stocks[~stocks["cusip"].isin(list(PROJECT_CUSIPS))]
    stocks["company"] = [
        company_key(c, i) for c, i in zip(stocks["cusip"], stocks["isin"], strict=True)
    ]
    # Implied price on the report date: checks a ticker against Yahoo later.
    stocks["price_usd"] = stocks["value_usd"] / stocks["balance"]
    stocks = stocks.sort_values(
        ["company", "value_usd", "isin"], ascending=[True, False, True]
    )
    kept = stocks.drop_duplicates("company", keep="first")
    return kept.sort_values("isin").reset_index(drop=True)


def allocation(counts: Mapping[str, int], size: int) -> dict[str, int]:
    """`size` split over the strata in proportion to `counts`, by largest
    remainder (ties to the stratum listed first)."""
    total = sum(counts.values())
    if size > total:
        raise ValueError(f"cannot draw {size} of {total}")
    exact = {k: size * n / total for k, n in counts.items()}
    out = {k: int(np.floor(v)) for k, v in exact.items()}
    by_remainder = sorted(counts, key=lambda k: -(exact[k] - out[k]))
    for k in by_remainder[: size - sum(out.values())]:
        out[k] += 1
    return out


def draw(table: pd.DataFrame, size: int = POOL_SIZE, seed: int = SEED) -> pd.DataFrame:
    """`size` companies drawn without replacement, in proportion to the
    strata, in the order of FILINGS; each stratum's rows in ISIN order."""
    strata = [f.stratum for f in FILINGS if (table["stratum"] == f.stratum).any()]
    counts = {s: int((table["stratum"] == s).sum()) for s in strata}
    rng = np.random.default_rng(seed)
    parts = []
    for stratum, n in allocation(counts, size).items():
        rows = table[table["stratum"] == stratum].sort_values("isin")
        picked = np.sort(rng.choice(len(rows), size=n, replace=False))
        parts.append(rows.iloc[picked])
    return pd.concat(parts).sort_values("isin").reset_index(drop=True)


# --- Tickers for the drawn companies (spec §2.1) -------------------------------

OPENFIGI_URL = "https://api.openfigi.com/v3/mapping"
OPENFIGI_PATH = POOL_DIR / "openfigi.json"
TICKERS_PATH = POOL_DIR / "tickers.csv"
OVERRIDES_PATH = POOL_DIR / "ticker_overrides.csv"
OPENFIGI_BATCH = 10  # jobs per request without an API key
OPENFIGI_PAUSE = 2.6  # seconds: under 25 requests a minute

# How OpenFIGI writes a listing in another currency or market: the root is
# the ticker the company had (DFSEUR, TWTRUSD, MRO*, FLT1EUR).
_LISTING_SUFFIX = ("USD", "EUR", "CHF", "GBP")


class OpenFigiRefusal(RuntimeError):
    """OpenFIGI answered, but not with one result per job: retried."""


# OpenFIGI's per-job answer when an identifier matches nothing. Any other
# per-job warning or error is a failed lookup, never stored as "no match".
NO_MATCH = "No identifier found."


def _post_openfigi(jobs: list[dict]) -> list[dict]:
    import json
    import urllib.request

    request = urllib.request.Request(
        OPENFIGI_URL,
        data=json.dumps(jobs).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=60) as response:
        answers = json.load(response)
    if not isinstance(answers, list) or len(answers) != len(jobs):
        raise OpenFigiRefusal(f"OpenFIGI answered {str(answers)[:200]!r}")
    return answers


def _job_data(answer: dict) -> list[dict]:
    """A job's matches; [] only for OpenFIGI's own "no match" warning."""
    if "data" in answer:
        return answer["data"]
    if answer.get("warning") == NO_MATCH:
        return []
    raise OpenFigiRefusal(f"OpenFIGI job failed: {answer!r}")


def _is_transient(exc: Exception) -> bool:
    """Refusals, rate limits, server errors and network failures; not a
    bad request or a bug, which fail at once."""
    import urllib.error

    if isinstance(exc, urllib.error.HTTPError):
        return exc.code == 429 or exc.code >= 500
    return isinstance(exc, OpenFigiRefusal | urllib.error.URLError | TimeoutError)


OPENFIGI_RETRIES = 5
OPENFIGI_RETRY_PAUSE = 60.0  # seconds: the free rate limit resets each minute


def _with_retries(post, pause: float = OPENFIGI_RETRY_PAUSE):
    """`post`, tried again after a pause when OpenFIGI refuses a batch."""
    import logging
    import time

    def call(jobs: list[dict]) -> list[dict]:
        for attempt in range(1, OPENFIGI_RETRIES + 1):
            try:
                return post(jobs)
            except Exception as exc:
                if attempt == OPENFIGI_RETRIES or not _is_transient(exc):
                    raise
                logging.getLogger(__name__).warning(
                    "OpenFIGI attempt %d failed (%s); retrying in %.0fs",
                    attempt,
                    exc,
                    pause,
                )
                time.sleep(pause)
        raise AssertionError("unreachable")

    return call


def openfigi_lookup(
    sample: pd.DataFrame,
    post=_post_openfigi,
    pause: float = OPENFIGI_PAUSE,
    retry_pause: float = OPENFIGI_RETRY_PAUSE,
) -> dict:
    """OpenFIGI's answers for each drawn company: by ISIN on US exchanges,
    and, where that finds nothing and the filing gives a CUSIP, by CUSIP on
    every exchange."""
    import time

    def checked(jobs: list[dict]) -> list[list[dict]]:
        return [_job_data(a) for a in post(jobs)]

    ask = _with_retries(checked, retry_pause)

    def batches(jobs):
        for i in range(0, len(jobs), OPENFIGI_BATCH):
            if i:
                time.sleep(pause)
            yield jobs[i : i + OPENFIGI_BATCH]

    rows = list(sample[["isin", "cusip"]].itertuples(index=False))
    out: dict[str, dict] = {}
    by_isin = [{"idType": "ID_ISIN", "idValue": r.isin, "exchCode": "US"} for r in rows]
    answers = [a for batch in batches(by_isin) for a in ask(batch)]
    for r, answer in zip(rows, answers, strict=True):
        out[r.isin] = {"isin": answer}
    missing = [r for r in rows if not out[r.isin]["isin"] and r.cusip != NO_CUSIP]
    if missing:
        time.sleep(pause)
        by_cusip = [{"idType": "ID_CUSIP", "idValue": r.cusip} for r in missing]
        answers = [a for batch in batches(by_cusip) for a in ask(batch)]
        for r, answer in zip(missing, answers, strict=True):
            out[r.isin]["cusip"] = answer
    return out


def yahoo_symbol(ticker: str) -> str:
    """Yahoo writes a share class with a dash: BRK/B → BRK-B."""
    return ticker.replace("/", "-").replace(".", "-")


def listing_root(ticker: str) -> str:
    """The ticker behind another listing's symbol: DFSEUR → DFS, MRO* → MRO,
    FLT1EUR → FLT."""
    for suffix in _LISTING_SUFFIX:
        if ticker.endswith(suffix) and len(ticker) > len(suffix):
            ticker = ticker[: -len(suffix)]
            break
    return ticker.rstrip("*").rstrip("0123456789")


def resolve_tickers(
    sample: pd.DataFrame, answers: Mapping[str, dict], overrides: pd.DataFrame
) -> pd.DataFrame:
    """One Yahoo ticker per drawn company, with its source:
    `override` (set by hand, with a note), `openfigi-isin` (the current US
    ticker of the 2021 ISIN), `openfigi-listings` (the most common root of
    the CUSIP's other listings: the 2021 ticker) or `unresolved`. Every
    ticker is checked against the filing's price when the prices are
    fetched."""
    from collections import Counter

    repeated = (
        overrides["isin"][overrides["isin"].duplicated()] if len(overrides) else []
    )
    if len(repeated):
        raise ValueError(
            f"ISINs set more than once in the overrides: {sorted(set(repeated))}"
        )
    manual = overrides.set_index("isin") if len(overrides) else None
    rows = []
    for r in sample.itertuples(index=False):
        entry = answers.get(r.isin, {})
        ticker, source, note = "", "unresolved", ""
        us = [d["ticker"] for d in entry.get("isin", []) if d.get("ticker")]
        roots = Counter(
            listing_root(d["ticker"]) for d in entry.get("cusip", []) if d.get("ticker")
        )
        if manual is not None and r.isin in manual.index:
            ticker = manual.loc[r.isin, "ticker"]
            source, note = "override", manual.loc[r.isin, "note"]
        elif us:
            ticker, source = Counter(us).most_common(1)[0][0], "openfigi-isin"
        elif roots:
            ticker, source = roots.most_common(1)[0][0], "openfigi-listings"
        rows.append(
            {
                "isin": r.isin,
                "name": r.name,
                "stratum": r.stratum,
                "ticker": yahoo_symbol(ticker) if ticker else "",
                "source": source,
                "note": note,
            }
        )
    out = pd.DataFrame(rows)
    named = out.loc[out["ticker"] != "", "ticker"]
    shared = sorted(set(named[named.duplicated()]))
    if shared:
        raise ValueError(f"tickers given to more than one company: {shared}")
    return out
