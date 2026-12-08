"""Results report: stored forecasts + snapshot actuals -> metric tables.

Forecasts come from the `forecasts` table; actual closes come from the
frozen snapshot, the same data the models were run on. Nothing is refit
here, so changing a metric never means re-running a model.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sqlalchemy import Engine, and_, or_, select

from fintech_larper.config import QUANTILES, SYMBOLS
from fintech_larper.data.schema import forecasts
from fintech_larper.evaluation.bootstrap import (
    ALL_TICKERS,
    BLOCK,
    REPLICATES,
    block_bootstrap_counts,
    metric_cube,
    relative_skill,
)
from fintech_larper.evaluation.metrics import (
    ALL_HORIZONS,
    QUANTILE_COLUMNS,
    score,
    summarize,
)
from fintech_larper.evaluation.pull import REALIZED

REPORT_HORIZONS = (1, 5, 20, ALL_HORIZONS)  # spec §5.3


# --- Loading -----------------------------------------------------------------


def load_forecasts(
    engine: Engine,
    models: Mapping[str, str],
    input_version: str,
    tickers: Sequence[str] = SYMBOLS,
) -> pd.DataFrame:
    """Stored forecasts for `models` ({name: model_version}), one row per
    (model, ticker, origin, horizon), with the quantiles as `q0.025` … columns.
    """
    quantile_cols = [
        forecasts.c.quantiles[f"{q:g}"].as_float().label(col)
        for q, col in zip(QUANTILES, QUANTILE_COLUMNS, strict=True)
    ]
    query = select(
        forecasts.c.model,
        forecasts.c.ticker,
        forecasts.c.origin_date,
        forecasts.c.horizon,
        forecasts.c.target_date,
        forecasts.c.point,
        *quantile_cols,
    ).where(
        forecasts.c.input_version == input_version,
        forecasts.c.ticker.in_(list(tickers)),
        or_(
            *(
                and_(forecasts.c.model == name, forecasts.c.model_version == version)
                for name, version in models.items()
            )
        ),
    )
    df = pd.read_sql(query, engine)
    for col in ("origin_date", "target_date"):
        df[col] = pd.to_datetime(df[col])
    df["horizon"] = df["horizon"].astype(int)
    missing = set(models) - set(df["model"])
    if missing:
        raise ValueError(
            f"no stored {input_version} forecasts for {sorted(missing)}; "
            "run `fintech-larper backtest` first"
        )
    return df


def comparison_sources(
    models: Sequence[str],
    baseline: str,
    input_version: str,
    baseline_version: str | None = None,
) -> dict[str, tuple[str, str]]:
    """{label: (model name, input version)} for a report, baseline first. A
    baseline from another input version (e.g. XGBoost V1 against XGBoost V2)
    is labelled `<baseline>@<version>`, so it can sit next to the same model
    on `input_version`."""
    baseline_version = baseline_version or input_version
    label = (
        baseline
        if baseline_version == input_version
        else f"{baseline}@{baseline_version}"
    )
    sources = {label: (baseline, baseline_version)}
    for name in models:
        sources.setdefault(name, (name, input_version))
    return sources


def load_comparison(
    engine: Engine,
    sources: Mapping[str, tuple[str, str]],
    versions: Mapping[str, str],
    tickers: Sequence[str] = SYMBOLS,
) -> pd.DataFrame:
    """`load_forecasts` for every label of `comparison_sources`
    ({name: model_version} in `versions`), with `model` set to the label."""
    parts = []
    for input_version in dict.fromkeys(v for _, v in sources.values()):
        labels = {n: lab for lab, (n, v) in sources.items() if v == input_version}
        fc = load_forecasts(
            engine, {n: versions[n] for n in labels}, input_version, tickers
        )
        parts.append(fc.assign(model=fc["model"].map(labels)))
    return pd.concat(parts, ignore_index=True)


def attach_actuals(fc: pd.DataFrame, bars: pd.DataFrame) -> pd.DataFrame:
    """Add `origin_close` (P_t) and `actual` (close at the target date)."""
    close = bars[["ticker", "session_date", "close"]]
    out = fc.merge(
        close.rename(columns={"session_date": "origin_date", "close": "origin_close"}),
        on=["ticker", "origin_date"],
        how="left",
    ).merge(
        close.rename(columns={"session_date": "target_date", "close": "actual"}),
        on=["ticker", "target_date"],
        how="left",
    )
    unmatched = out[["origin_close", "actual"]].isna().any(axis=1)
    if unmatched.any():
        raise ValueError(
            f"{int(unmatched.sum())} forecasts have no matching close in the "
            "bars (wrong snapshot?)"
        )
    return out


# --- Building ----------------------------------------------------------------


@dataclass
class Report:
    input_version: str
    baseline: str
    models: list[str]  # display order
    summary: pd.DataFrame  # summarize(): model × ticker × horizon
    skill: pd.DataFrame  # relative MAE / CRPS with bootstrap CIs
    by_year: pd.DataFrame  # relative MAE / CRPS per target year
    # Backtest cost per model (spec §6), from `backtest_runs`; see cost_table.
    cost: pd.DataFrame | None = None
    # Only origins on or after this date were scored (e.g. after a model's
    # pretraining cutoff, spec §7); None = all origins.
    origins_from: str | None = None
    # Pull toward the recent mean (spec §5.4), see pull.pull_table.
    pull: pd.DataFrame | None = None
    # Relative CRPS split by whether the window holds an earnings session
    # (V3 spec §4), see relative_by_earnings_window.
    earnings: pd.DataFrame | None = None


COST_COLUMNS = [
    "forecasts",
    "fits",
    "wall_seconds",
    "complete",
    "hardware",
    "backtest_run",
]


def cost_table(
    runs: Mapping[str, Mapping[str, Any] | None],
    stored: Mapping[str, int] | None = None,
) -> pd.DataFrame:
    """One row per model from its latest backtest that wrote forecasts
    (`runner.latest_backtest`). An interrupted and resumed backtest spreads
    its cost over several runs: `complete` is False when the latest run wrote
    fewer forecasts than are stored (`stored`: model -> stored forecasts), so
    its wall time is not the model's full cost."""
    stored = stored or {}
    rows = {
        model: {
            "forecasts": run["forecasts_written"],
            "fits": run["fits"],
            "wall_seconds": run["wall_seconds"],
            "complete": run["forecasts_written"] >= stored.get(model, 0),
            "hardware": run["hardware"],
            "backtest_run": run["id"],
        }
        for model, run in runs.items()
        if run is not None
    }
    table = pd.DataFrame.from_dict(rows, orient="index", columns=COST_COLUMNS)
    table.index.name = "model"
    return table


def relative_by_year(scored: pd.DataFrame, metric: str, baseline: str) -> pd.DataFrame:
    """Geometric-mean (across stocks) relative `metric` per target-date year,
    averaged over all horizons. Point estimates only."""
    year = scored["target_date"].dt.year.rename("year")
    means = scored.groupby([year, "ticker", "model"])[metric].mean().unstack("model")
    rel = means.div(means[baseline], axis=0)
    return np.exp(np.log(rel).groupby(level="year").mean())


def build_report(
    df: pd.DataFrame,
    input_version: str,
    baseline: str = "naive",
    models: Sequence[str] | None = None,
    reps: int = REPLICATES,
    block: int = BLOCK,
    seed: int = 0,
    earnings: pd.DataFrame | None = None,
) -> Report:
    """Score forecasts joined with actuals (see `attach_actuals`). With the
    `earnings` events, CRPS is also split by earnings window."""
    models = list(models or sorted(df["model"].unique()))
    if baseline not in models:
        raise ValueError(f"baseline {baseline!r} must be one of the models")
    scored = score(df)
    skill = pd.concat(
        [
            relative_skill(scored, col, baseline, block, reps, seed).assign(metric=name)
            for name, col in (("mae", "abs_err"), ("crps", "crps"))
        ],
        ignore_index=True,
    )
    by_year = pd.concat(
        {
            name: relative_by_year(scored, col, baseline)
            for name, col in (("mae", "abs_err"), ("crps", "crps"))
        },
        names=["metric"],
    )
    report = Report(input_version, baseline, models, summarize(scored), skill, by_year)
    if earnings is not None:
        report.earnings = relative_by_earnings_window(
            scored, earnings, baseline, block, reps, seed
        )
    return report


# --- Earnings windows (V3 spec §4) -------------------------------------------

WINDOWS = {True: "with release", False: "without release"}


def earnings_in_window(fc: pd.DataFrame, earnings: pd.DataFrame) -> np.ndarray:
    """True where an actual earnings session of the stock falls in the
    forecast window t+1 … t+h, i.e. origin < session <= target. The actual
    sessions only split the scores; no model sees them."""
    flags = np.zeros(len(fc), dtype=bool)
    origin = fc["origin_date"].to_numpy(dtype="datetime64[ns]")
    target = fc["target_date"].to_numpy(dtype="datetime64[ns]")
    for ticker, rows in fc.groupby("ticker").indices.items():
        events = np.sort(
            earnings.loc[earnings["ticker"] == ticker, "session_date"].to_numpy(
                dtype="datetime64[ns]"
            )
        )
        flags[rows] = np.searchsorted(events, target[rows], side="right") > (
            np.searchsorted(events, origin[rows], side="right")
        )
    return flags


def relative_by_earnings_window(
    scored: pd.DataFrame,
    earnings: pd.DataFrame,
    baseline: str,
    block: int = BLOCK,
    reps: int = REPLICATES,
    seed: int = 0,
    level: float = 0.95,
) -> pd.DataFrame:
    """Relative CRPS against `baseline` on the forecasts whose window holds
    an earnings session and on the others, at h1, h5, h20 and pooled over
    h1–20.

    Per stock, the ratio is the model's mean CRPS over the forecasts of the
    group divided by the baseline's over the same forecasts; stocks are
    combined by geometric mean, as in `relative_skill`. The interval resamples
    origins in the same moving blocks. `share` is the fraction of forecasts
    in the group.
    """
    cube, models, tickers, horizons, origins = metric_cube(scored, "crps")
    cube, horizons = cube[:, :, 1:], horizons[1:]  # drop the h1–20 mean
    base_rows = scored[scored["model"] == baseline]
    flags = pd.Series(
        earnings_in_window(base_rows, earnings),
        index=pd.MultiIndex.from_frame(base_rows[["ticker", "horizon", "origin_date"]]),
    )
    grid = pd.MultiIndex.from_product([tickers, horizons, origins])
    inside = flags.reindex(grid).to_numpy(dtype=bool)
    inside = inside.reshape(len(tickers), len(horizons), len(origins))
    counts = block_bootstrap_counts(len(origins), block, reps, seed)
    base = models.index(baseline)
    alpha = (1 - level) / 2

    def geo(sums: np.ndarray) -> np.ndarray:
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.exp(np.log(sums / sums[base]).mean(axis=1))

    rows = []
    for window, label in WINDOWS.items():
        for h in REPORT_HORIZONS:
            sel = (
                list(range(len(horizons))) if h == ALL_HORIZONS else [horizons.index(h)]
            )
            mask = inside[:, sel] if window else ~inside[:, sel]
            per_origin = (cube[:, :, sel] * mask).sum(axis=2)  # (M, S, O)
            estimate = geo(per_origin.sum(axis=-1))
            boot = geo(per_origin @ counts.T)  # (M, B)
            lo, hi = np.nanquantile(boot, [alpha, 1 - alpha], axis=-1)
            for m, model in enumerate(models):
                if m == base:
                    continue
                rows.append(
                    {
                        "model": model,
                        "window": label,
                        "horizon": h,
                        "estimate": estimate[m],
                        "lo": lo[m],
                        "hi": hi[m],
                        "share": float(mask.mean()),
                    }
                )
    return pd.DataFrame(rows)


# --- Formatting --------------------------------------------------------------


def horizon_label(h: int) -> str:
    return "h1-20" if h == ALL_HORIZONS else f"h{h}"


def _skill_table(report: Report, metric: str, ticker: str = ALL_TICKERS):
    rows = report.skill[
        (report.skill["metric"] == metric)
        & (report.skill["ticker"] == ticker)
        & (report.skill["model"] != report.baseline)
        & report.skill["horizon"].isin(REPORT_HORIZONS)
    ]

    def cell(r: pd.Series) -> str:
        mark = " *" if r.hi < 1 else "  "
        return f"{r.estimate:.3f} [{r.lo:.3f}, {r.hi:.3f}]{mark}"

    table = rows.assign(cell=rows.apply(cell, axis=1)).pivot(
        index="model", columns="horizon", values="cell"
    )
    order = [m for m in report.models if m in table.index]
    table = table.loc[order, list(REPORT_HORIZONS)]
    table.columns = [horizon_label(h) for h in table.columns]
    return table


def per_stock_skill(report: Report, metric: str) -> pd.DataFrame:
    rows = report.skill[
        (report.skill["metric"] == metric)
        & (report.skill["model"] != report.baseline)
        & report.skill["horizon"].isin(REPORT_HORIZONS)
    ]
    table = rows.pivot(index=["model", "ticker"], columns="horizon", values="estimate")
    models = [m for m in report.models if m in table.index.get_level_values(0)]
    table = table.loc[models, list(REPORT_HORIZONS)]
    table.columns = [horizon_label(h) for h in table.columns]
    return table


def across_stocks(report: Report) -> pd.DataFrame:
    """Log-space metrics averaged over stocks (equal weight). $ metrics are
    excluded: they are never aggregated across stocks (spec §5.1)."""
    cols = [
        "mae",
        "rmse",
        "bias",
        "crps",
        "cover_50",
        "cover_80",
        "cover_90",
        "cover_95",
        "below_lo95",
        "above_hi95",
        "width_80",
        "width_95",
        "winkler_80",
        "winkler_95",
    ]
    s = report.summary.reset_index()
    s = s[s["horizon"].isin(REPORT_HORIZONS)]
    table = s.groupby(["model", "horizon"])[cols].mean()
    order = [
        (m, h) for m in report.models for h in REPORT_HORIZONS if (m, h) in table.index
    ]
    table = table.loc[order]
    table.index = pd.MultiIndex.from_tuples(
        [(m, horizon_label(h)) for m, h in table.index], names=["model", "horizon"]
    )
    return table


def pull_tables(report: Report) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Slopes with intervals, and Spearman correlations: rows (model,
    ticker), realized moves first; columns h1 / h5 / h20."""
    pull = report.pull
    order = [REALIZED, *(m for m in report.models if m in set(pull["model"]))]
    cells = pull.assign(
        cell=[f"{r.slope:+.3f} [{r.lo:+.3f}, {r.hi:+.3f}]" for r in pull.itertuples()]
    )

    def table(values: str) -> pd.DataFrame:
        t = cells.pivot(index=["model", "ticker"], columns="horizon", values=values)
        t = t.loc[order]
        t.columns = [horizon_label(h) for h in t.columns]
        return t

    return table("cell"), table("spearman")


def earnings_tables(report: Report) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Relative CRPS with intervals, rows (model, window); and the share of
    forecasts with a release in the window. Columns h1 / h5 / h20 / h1-20."""
    e = report.earnings
    cells = e.assign(
        cell=[
            f"{r.estimate:.3f} [{r.lo:.3f}, {r.hi:.3f}]{' *' if r.hi < 1 else '  '}"
            for r in e.itertuples()
        ]
    )
    table = cells.pivot(index=["model", "window"], columns="horizon", values="cell")
    order = [
        (m, w) for m in report.models for w in WINDOWS.values() if (m, w) in table.index
    ]
    table = table.loc[order, list(REPORT_HORIZONS)]
    table.columns = [horizon_label(h) for h in table.columns]
    shares = (
        e[e["window"] == WINDOWS[True]]
        .drop_duplicates("horizon")
        .set_index("horizon")["share"]
        .loc[list(REPORT_HORIZONS)]
        .to_frame()
        .T
    )
    shares.columns = [horizon_label(h) for h in shares.columns]
    return table, shares


def format_report(report: Report) -> str:
    fmt = {"float_format": "{:.3f}".format}
    acc = across_stocks(report)
    point = acc[["mae", "rmse", "bias", "crps"]]
    calib = acc.drop(columns=["mae", "rmse", "bias", "crps"]).rename(
        columns=lambda c: c.replace("cover_", "cov").replace("winkler_", "wink")
    )
    year = report.by_year[[m for m in report.models if m != report.baseline]]

    period = f" · origins from {report.origins_from}" if report.origins_from else ""
    sections = [
        f"Results · input {report.input_version} · baseline {report.baseline}{period}",
        "Errors are 100·ln(forecast/actual) (≈ %). Relative = model / "
        f"{report.baseline}; < 1 is better. [95% block-bootstrap interval]; "
        "* = beats the baseline (upper end < 1).",
        "== Relative MAE (geometric mean across stocks) ==",
        _skill_table(report, "mae").to_string(),
        "== Relative CRPS (geometric mean across stocks) ==",
        _skill_table(report, "crps").to_string(),
        "== Relative MAE per stock ==",
        per_stock_skill(report, "mae").to_string(**fmt),
        "== Point accuracy, log % (mean across stocks) ==",
        point.to_string(**fmt),
        "== Calibration and sharpness (mean across stocks; nominal coverage "
        "0.50/0.80/0.90/0.95, tails 0.025 each) ==",
        calib.to_string(**fmt),
        "== Relative MAE / CRPS by target year (all horizons) ==",
        year.to_string(**fmt),
    ]
    if report.earnings is not None:
        windows, shares = earnings_tables(report)
        sections += [
            "== Relative CRPS by earnings window (V3 spec §4): forecasts whose "
            "window t+1 … t+h holds an actual earnings session, and the others ==",
            windows.to_string(),
            "== Share of forecasts whose window holds an earnings session ==",
            shares.to_string(**fmt),
        ]
    if report.pull is not None:
        slopes, rho = pull_tables(report)
        sections += [
            "== Pull toward the 40-session mean (spec §5.4; describes, ranks "
            "nothing): OLS slope of the move on z, log % per unit z; "
            "realized = the benchmark; ALL = mean of the stocks ==",
            slopes.to_string(),
            "== Spearman correlation of the move with z ==",
            rho.to_string(**fmt),
        ]
    if report.cost is not None and not report.cost.empty:
        cost = report.cost.drop(columns="hardware")
        machines = "\n".join(
            f"  {model}: {hw}" for model, hw in report.cost["hardware"].items()
        )
        sections += [
            "== Cost (latest backtest per model; wall time in seconds; "
            "complete = False: resumed run, partial cost) ==",
            cost.to_string(float_format="{:.1f}".format) + "\n\nhardware:\n" + machines,
        ]
    return "\n\n".join(sections) + "\n"


def save_report(report: Report, out_dir: Path) -> list[Path]:
    """Write the full tables as CSV plus the formatted text report."""
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "summary.csv": lambda p: report.summary.to_csv(p),
        "relative_skill.csv": lambda p: report.skill.to_csv(p, index=False),
        "by_year.csv": lambda p: report.by_year.to_csv(p),
        "report.txt": lambda p: p.write_text(format_report(report)),
    }
    if report.pull is not None:
        paths["pull.csv"] = lambda p: report.pull.to_csv(p, index=False)
    if report.earnings is not None:
        paths["earnings_windows.csv"] = lambda p: report.earnings.to_csv(p, index=False)
    if report.cost is not None:
        paths["cost.csv"] = lambda p: report.cost.to_csv(p)
    written = []
    for name, write in paths.items():
        path = out_dir / name
        write(path)
        written.append(path)
    return written
