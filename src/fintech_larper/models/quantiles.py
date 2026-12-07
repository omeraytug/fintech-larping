"""Map quantiles from a model's native levels to the 9 V1 levels (spec §4).

One rule for every model whose native levels differ (e.g. TimesFM-3's
deciles). It is part of the protocol, not of a model, so the runner applies
it and models cannot override it:

* work in log price, so every mapped quantile stays a positive price;
* keep native levels unchanged;
* interpolate linearly in the normal score z = Φ⁻¹(τ) between native levels;
* beyond the outermost native level on each side, extrapolate with the slope
  of the outermost segment on that side.

If the native quantiles are Gaussian, the rule reproduces Gaussian quantiles
exactly. It keeps the model's own asymmetry and has no parameters.
"""

from collections.abc import Sequence
from statistics import NormalDist

import numpy as np

from fintech_larper.config import QUANTILES

# Sample-based models (spec §4): the empirical quantiles of the sampled
# paths at each horizon, numpy's default ("linear", Hyndman-Fan type 7).
SAMPLE_QUANTILE_METHOD = "linear"
SAMPLE_RULE = "empirical quantiles of the sampled paths, numpy method 'linear'"

MAPPING_RULE = (
    "log price; linear in normal score between native levels; "
    "outermost-segment extrapolation (V1 spec §4)"
)

_inv_cdf = NormalDist().inv_cdf


def _check_levels(levels: Sequence[float], name: str) -> np.ndarray:
    arr = np.asarray(levels, dtype=float)
    if arr.ndim != 1 or len(arr) < 2:
        raise ValueError(f"{name} needs at least two levels")
    if not ((arr > 0) & (arr < 1)).all() or not (np.diff(arr) > 0).all():
        raise ValueError(f"{name} must be strictly increasing and inside (0, 1)")
    return arr


def map_levels(
    values: np.ndarray, native: Sequence[float], target: Sequence[float]
) -> np.ndarray:
    """Quantiles at `target` levels from quantiles at `native` levels.

    `values` has shape (..., len(native)) and must be non-decreasing along
    the last axis. The rule is applied in the space of `values` as given;
    `to_quantiles` passes log prices.
    """
    native_arr = _check_levels(native, "native")
    target_arr = _check_levels(target, "target")
    values = np.asarray(values, dtype=float)
    if values.shape[-1] != len(native_arr):
        raise ValueError(
            f"values have {values.shape[-1]} levels, expected {len(native_arr)}"
        )

    z_native = np.array([_inv_cdf(t) for t in native_arr])
    out = np.empty(values.shape[:-1] + (len(target_arr),))
    for k, tau in enumerate(target_arr):
        exact = np.flatnonzero(np.isclose(native_arr, tau, rtol=0, atol=1e-12))
        if exact.size:
            out[..., k] = values[..., exact[0]]  # native level: unchanged
            continue
        z = _inv_cdf(tau)
        # Segment [j, j + 1] containing z; clamped to the outermost segment
        # on each side, which turns interpolation into extrapolation.
        j = int(np.clip(np.searchsorted(z_native, z) - 1, 0, len(z_native) - 2))
        w = (z - z_native[j]) / (z_native[j + 1] - z_native[j])
        lo, hi = values[..., j], values[..., j + 1]
        out[..., k] = lo + w * (hi - lo)
    return out


def to_quantiles(native_prices: np.ndarray, native_levels: Sequence[float]):
    """Map sorted native price quantiles, shape (horizon, len(native_levels)),
    to the V1 levels `QUANTILES`, shape (horizon, 9), with the spec §4 rule."""
    if tuple(native_levels) == QUANTILES:
        return np.asarray(native_prices, dtype=float)
    log_q = map_levels(np.log(native_prices), native_levels, QUANTILES)
    return np.exp(log_q)


def sample_quantiles(paths: np.ndarray) -> np.ndarray:
    """Empirical quantiles at the V1 levels of sampled price paths.

    `paths` has shape (n_paths, horizon); returns (horizon, len(QUANTILES)),
    non-decreasing along the levels by construction."""
    paths = np.asarray(paths, dtype=float)
    if paths.ndim != 2 or paths.shape[0] < 2:
        raise ValueError(f"expected (n_paths >= 2, horizon), got {paths.shape}")
    q = np.quantile(paths, QUANTILES, axis=0, method=SAMPLE_QUANTILE_METHOD)
    return q.T
