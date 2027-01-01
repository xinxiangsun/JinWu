"""Bayesian count hardness for two disjoint bands with common good time."""

from __future__ import annotations

from functools import lru_cache

from astropy.table import Table
import numpy as np
from scipy.optimize import brentq
from scipy.special import betainc

from jinwu.statistics._counts import _as_count_array
from jinwu.statistics.model_comparison import PreparedOnOffMarginalLikelihood


def hardness_ratio(soft_on, soft_off, hard_on, hard_off, *, alpha, credible_mass=0.68):
    """Return median, lower and upper equal-tail limits of (H-S)/(H+S).

    Use independent raw Poisson ON/OFF counts in disjoint bands with the
    same exposure. alpha scales expected OFF counts to ON, either scalar
    or (soft, hard). S and H are nonnegative source expectations. Priors
    are flat on each source mean and Gamma(shape=0.5, rate=1e-6) on each
    OFF mean. This is a count ratio conditional on the observed bands and
    binning, without a spectral response correction. See Park et al. (2006),
    doi:10.1086/507406. Intended for low counts.
    """
    if not 0 < credible_mass < 1:
        raise ValueError("credible_mass must be between zero and one")
    a_s, a_h = np.broadcast_to(np.asarray(alpha, dtype=float), (2,))
    s, ws = PreparedOnOffMarginalLikelihood(soft_on, soft_off, a_s).source_mixture()
    h, wh = PreparedOnOffMarginalLikelihood(hard_on, hard_off, a_h).source_mixture()

    # Given a pair of Gamma components, H/(H+S) is Beta(h,s).
    def quantile(p):
        def residual(x):
            cdf = sum(w * np.dot(ws, betainc(shape, s, x)) for shape, w in zip(h, wh))
            return cdf - p

        return 2 * brentq(residual, 0.0, 1.0) - 1

    tail = (1 - credible_mass) / 2
    return quantile(0.5), quantile(tail), quantile(1 - tail)


def hardness_curve(start_s, stop_s, soft_on, soft_off, hard_on, hard_off, *,
                   exposure_s, alpha, credible_mass=0.68) -> Table:
    """Evaluate count hardness on common bins and return a self-describing table.

    Supply sorted non-overlapping start/stop arrays in seconds on one clock,
    effective exposure in seconds for each bin and four aligned raw count
    arrays. alpha is a constant or a pair of band-specific scale factors.
    Bins without ON events or exposure are flagged and have NaN estimates.
    """
    start, stop, live = (np.asarray(a, dtype=float) for a in (start_s, stop_s, exposure_s))
    if (start.ndim != 1 or not start.size or start.shape != stop.shape or start.shape != live.shape
            or not np.isfinite([start, stop, live]).all() or np.any(stop <= start)
            or np.any(start[1:] < stop[:-1] - 1e-7) or np.any(live < 0) or np.any(live > stop - start + 1e-7)):
        raise ValueError("Invalid time bins or exposure for hardness curve")
    names = ("soft_on", "soft_off", "hard_on", "hard_off")
    arrays = (soft_on, soft_off, hard_on, hard_off)
    if any(np.shape(x) != start.shape for x in arrays):
        raise ValueError("Expected one raw count per region and band in each time bin")
    scale = np.broadcast_to(np.asarray(alpha, dtype=float), (2,))
    if not np.isfinite(scale).all() or np.any(scale <= 0) or not 0 < credible_mass < 1:
        raise ValueError("Expected positive alpha and credible_mass between zero and one")
    counts = {name: _as_count_array(v, name) for name, v in zip(names, arrays)}
    if any(np.any(x[live == 0]) for x in counts.values()):
        raise ValueError("Nonzero counts in a bin with zero exposure")
    table = Table(dict(start_s=start, stop_s=stop, exposure_s=live, **counts))
    for key in ("start_s", "stop_s", "exposure_s"):
        table[key].unit = "s"
    table.meta.update(alpha=scale.tolist(), credible_mass=credible_mass, quantity="(H-S)/(H+S)",
                      source_prior="flat nonnegative", off_prior="Gamma(shape=0.5, rate=1e-6)")

    @lru_cache(maxsize=256)
    def estimate(*values):
        return hardness_ratio(*values, alpha=scale, credible_mass=credible_mass)

    estimates = np.full((len(start), 3), np.nan)
    empty = (counts["soft_on"] == 0) & (counts["hard_on"] == 0)
    for i in np.flatnonzero(~empty):
        estimates[i] = estimate(*(x[i] for x in counts.values()))
    table["hr"], table["hr_low"], table["hr_high"] = estimates.T
    table["status"] = np.where(live == 0, "no_exposure", np.where(empty, "empty_on", "ok"))
    return table
