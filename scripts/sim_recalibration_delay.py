"""Synthetic check behind `docs/COMBINATION_SPEC.md` §3.2: how to handle
outcomes that arrive h sessions late, and ACI against DtACI. Uses no stored
forecast and no real price: GARCH(1,1)-t returns and Gaussian sources.

Methods: CH (DtACI, h interleaved chains), DL (DtACI, one sequence per
horizon updated h steps late), ACI (γ = 0.005, chains: the method used).

  uv run python scripts/sim_recalibration_delay.py [n_seeds] [CH,DL|CH,ACI]

`SEED_BASE` (default 1000) sets the seeds; the spec's results used 1000
and 2000. One run takes about 2.5 min and 3 GB of memory.
"""

import os
import sys
import time

import numpy as np
from scipy.special import ndtri

from fintech_larper.config import QUANTILES
from fintech_larper.models.recalibration import (
    ADJUSTED,
    LEVEL_BOUNDS,
    DtACI,
    pit,
    quantile_at,
    reported_levels,
)

N_ORIGINS = 1173
H = 20
HIST = 60
BURN = 500
VOL = 1.8
TAUS = np.asarray(QUANTILES)
Z = ndtri(TAUS)


def t4(rng, size):
    return rng.standard_t(4, size) / np.sqrt(2.0)  # unit variance


def garch_t(rng, n_series, n):
    a, b = 0.08, 0.90
    w = VOL**2 * (1 - a - b)
    r = np.empty((n_series, n))
    s2 = np.full(n_series, VOL**2)
    eps = t4(rng, (n_series, n))
    for t in range(n):
        r[:, t] = np.sqrt(s2) * eps[:, t]
        s2 = w + a * r[:, t] ** 2 + b * s2
    return r


def simulate(scenario, rng, n_series):
    n = BURN + HIST + N_ORIGINS + H
    if scenario == "S3":
        r = VOL * t4(rng, (n_series, n))
    else:
        r = garch_t(rng, n_series, n)
        if scenario == "S2":
            phase = rng.integers(0, 63, n_series)
            idx = np.arange(n)
            jump_days = (idx[None, :] - phase[:, None]) % 63 == 0
            r = r + jump_days * rng.normal(0, 3 * VOL, (n_series, n))
    return r[:, BURN:]


def outcomes(r):
    """y[s, i, h-1]: cumulative log-% return from origin s over h sessions."""
    c = np.concatenate([np.zeros((r.shape[0], 1)), np.cumsum(r, axis=1)], axis=1)
    o = HIST + np.arange(N_ORIGINS)  # origin index: returns up to o-1 known
    # close at position o corresponds to cumulative sum c[:, o]
    y = np.stack([c[:, o + h] - c[:, o] for h in range(1, H + 1)], axis=-1)
    return np.transpose(y, (1, 0, 2))  # (s, series, h)


_EXACT = {}


def exact_t4_quantiles(rng):
    if "q" not in _EXACT:
        sims = VOL * t4(rng, (1_000_000, H))
        cs = np.cumsum(sims, axis=1)
        _EXACT["q"] = np.quantile(cs, TAUS, axis=0).T  # (H, 9)
    return _EXACT["q"]


def source(kind, r, rng):
    """Source quantiles (s, series, h, 9) in log-% return space."""
    n_series = r.shape[0]
    if kind == "exact":
        q = exact_t4_quantiles(rng)
        return np.broadcast_to(q, (N_ORIGINS, n_series, H, 9)).copy()
    o = HIST + np.arange(N_ORIGINS)
    sig = np.stack([r[:, k - HIST : k].std(axis=1, ddof=1) for k in o])  # (s, series)
    z = Z.copy()
    if kind == "wide":
        z = z * 1.25
    elif kind == "narrow":
        z = z * 0.8
    elif kind == "thin":
        z[[0, 1, 7, 8]] *= 0.85
    sqh = np.sqrt(np.arange(1, H + 1))
    return sig[:, :, None, None] * sqh[None, None, :, None] * z


def pinball_crps(q, y):
    """(2/9) Σ pinball over the 9 levels; q (..., 9), y (...)."""
    d = y[..., None] - q
    return (2 / 9) * np.maximum(TAUS * d, (TAUS - 1) * d).sum(-1)


def run_method(method, q_src, y):
    """Recalibrated quantiles for every origin (s, series, h, 9), plus the
    adjusted level arrays (s, series, h, 8) before bounds."""
    n_s, n_series, _, _ = q_src.shape
    L = len(ADJUSTED)
    out_levels = np.empty((n_s, n_series, H, L))
    if method == "ACI":  # plain ACI, one step size, chains
        dt = DtACI(ADJUSTED, shape=(n_series, H, H), gammas=(0.005,))
        method = "CH"
    elif method == "CH":
        dt = DtACI(ADJUSTED, shape=(n_series, H, H))
    else:
        dt = DtACI(ADJUSTED, shape=(n_series, H))
        buf = np.empty((H, n_series, H, L, dt.gammas.size))  # ring of issued
    for s in range(n_s):
        for hi in range(H):
            h = hi + 1
            p = s - h
            if method == "CH":
                idx = (slice(None), hi, s % h)
                if p >= 0:
                    u = pit(q_src[p, :, hi], y[p, :, hi])
                    dt.update(idx, dt.levels[idx].copy(), u[:, None, None])
            else:
                idx = (slice(None), hi)
                if p >= 0:
                    u = pit(q_src[p, :, hi], y[p, :, hi])
                    dt.update(idx, buf[p % H, :, hi], u[:, None, None])
                buf[s % H, :, hi] = dt.levels[idx]
            out_levels[s, :, hi] = dt.level(idx)
    lev = reported_levels(out_levels)
    q = quantile_at(q_src, lev)
    q[..., 4] = q_src[..., 4]
    crossed = (np.diff(q, axis=-1) < 0).any(-1)
    q = np.sort(q, axis=-1)
    clipped = (out_levels <= LEVEL_BOUNDS[0]) | (out_levels >= LEVEL_BOUNDS[1])
    return q, crossed, clipped


def coverage(q, y, lo, hi):
    return ((y >= q[..., lo]) & (y <= q[..., hi])).mean()


def main(n_seeds=40, methods=("CH", "DL")):
    combos = [(s, k) for s in ("S1", "S2") for k in ("vol60", "wide", "narrow", "thin")]
    combos.append(("S3", "exact"))
    n_series = 5 * n_seeds
    results = {}
    for ci, (scen, kind) in enumerate(combos):
        t0 = time.time()
        rng = np.random.default_rng(int(os.environ.get("SEED_BASE", "1000")) + ci)
        r = simulate(scen, rng, n_series)
        y = outcomes(r)
        q_src = source(kind, r, rng)
        crps_src = pinball_crps(q_src, y)  # (s, series, h)
        res = {
            "src_cov50": coverage(q_src, y, 3, 5),
            "src_cov90": coverage(q_src, y, 1, 7),
        }
        for m in methods:
            q, crossed, clipped = run_method(m, q_src, y)
            crps = pinball_crps(q, y)
            rel = crps.mean(0) / crps_src.mean(0)  # (series, h)
            early = crps[:630].mean(0) / crps_src[:630].mean(0)
            late = crps[630:].mean(0) / crps_src[630:].mean(0)
            res[m] = {
                "log_rel": np.log(rel),
                "log_rel_early": np.log(early),
                "log_rel_late": np.log(late),
                "cov50": coverage(q, y, 3, 5),
                "cov90": coverage(q, y, 1, 7),
                "cov50_h20": coverage(q[:, :, 19], y[:, :, 19], 3, 5),
                "crossed": crossed.mean(),
                "crossed_h20": crossed[:, :, 19].mean(),
                "clipped": clipped.mean(),
            }
        results[(scen, kind)] = res
        print(f"{scen}/{kind} done in {time.time() - t0:.0f}s", flush=True)
    report(results, methods)


def gm(x):
    return float(np.exp(np.mean(x)))


def report(results, methods=("CH", "DL")):
    a, b = methods
    print("\nrelCRPS vs source (geometric mean over series) h1 / h5 / h20 / h1-20")
    favour = {a: 0, b: 0}
    adv = []
    for key, res in results.items():
        line = (
            f"{key[0]}/{key[1]:7s} src cov50 {res['src_cov50']:.3f}"
            f" cov90 {res['src_cov90']:.3f}"
        )
        print(line)
        for m in methods:
            lr = res[m]["log_rel"]
            print(
                f"   {m}: {gm(lr[:, 0]):.4f} / {gm(lr[:, 4]):.4f} / {gm(lr[:, 19]):.4f}"
                f" / {gm(lr.mean(1)):.4f}"
                f"  early {gm(res[m]['log_rel_early'].mean(1)):.4f}"
                f" late {gm(res[m]['log_rel_late'].mean(1)):.4f}"
                f"  cov50 {res[m]['cov50']:.3f} cov90 {res[m]['cov90']:.3f}"
                f" cov50@h20 {res[m]['cov50_h20']:.3f}"
                f" crossed {res[m]['crossed']:.3%} (h20 {res[m]['crossed_h20']:.3%})"
                f" clipped {res[m]['clipped']:.3%}"
            )
        d = res[a]["log_rel"].mean(1) - res[b]["log_rel"].mean(1)
        mean, se = d.mean(), d.std(ddof=1) / np.sqrt(len(d))
        lo, hi = mean - 1.97 * se, mean + 1.97 * se
        print(f"   d = ln {a} - ln {b} (h1-20): {mean:+.5f} [{lo:+.5f}, {hi:+.5f}]")
        if hi < 0:
            favour[a] += 1
        elif lo > 0:
            favour[b] += 1
        adv.append(mean)
    print(f"\ncombinations clearly favouring: {favour}")
    print(f"mean advantage of {a} over {b} (h1-20): {-np.mean(adv):+.4%} of CRPS")


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 40
    methods = tuple(sys.argv[2].split(",")) if len(sys.argv) > 2 else ("CH", "DL")
    main(n, methods)
