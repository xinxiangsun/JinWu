"""Read threshold crossings on a sampled likelihood profile."""

from __future__ import annotations

import astropy.units as u
import numpy as np


def profile_intervals(axis, delta_stat, threshold, *, log=False):
    """Return all connected ranges with a likelihood drop at most threshold.

    Supply a strictly increasing 1D axis (optionally a Quantity), and the
    corresponding nonnegative twice-log-likelihood drops. The threshold is an
    explicit positive drop, with no automatic confidence interpretation.
    Interpolate in the axis coordinate, or its logarithm if log is True.
    Each (lower, upper) pair keeps the axis unit. None means the grid ends
    inside the region or the adjacent point has infinite drop. An empty
    tuple means the sampled region never met this threshold.
    """
    if any(np.ma.is_masked(v) for v in (axis, delta_stat, threshold)):
        raise ValueError("A likelihood profile cannot contain masked values")
    unit = getattr(axis, "unit", None)
    x = np.asarray(axis, dtype=float)
    y = np.asarray(u.Quantity(delta_stat, u.one, dtype=float).value)
    threshold = u.Quantity(threshold, u.one, dtype=float).value
    if np.ndim(threshold) or not np.isfinite(threshold) or threshold <= 0:
        raise ValueError("delta_stat threshold must be finite and positive")
    if x.ndim != 1 or not x.size or not np.all(np.isfinite(x)) or np.any(np.diff(x) <= 0):
        raise ValueError("Profile axis must be finite and strictly increasing")
    if y.shape != x.shape or np.any(np.isnan(y)) or np.any(y < 0):
        raise ValueError("Provide one nonnegative delta statistic per grid point")
    if log and x[0] <= 0:
        raise ValueError("Logarithmic interpolation requires a positive axis")
    coords = np.log(x) if log else x

    def crossing(inside, outside):
        if not 0 <= outside < x.size or not np.isfinite(y[outside]):
            return None
        pair = [inside, outside]
        value = float(np.interp(threshold, y[pair], coords[pair]))
        if log:
            value = float(np.exp(value))
        return value if unit is None else value * unit

    # Padding keeps a boundary-touching interval distinct from an actual root.
    edges = np.flatnonzero(np.diff(y <= threshold, prepend=False, append=False))
    return tuple((crossing(i, i - 1), crossing(j - 1, j)) for i, j in edges.reshape(-1, 2))
