"""Correlation diagnostics for measured variables and one-sided truncation."""
from __future__ import annotations

from dataclasses import dataclass

import astropy.units as u
import numpy as np
from scipy.stats import rankdata


def _finite(v):
    if np.ma.is_masked(v):
        raise ValueError("Select the same complete observations for all variables")
    a = np.asarray(v, dtype=float)
    if not np.isfinite(a).all():
        raise ValueError("Non-finite observation in correlation sample")
    return a


def partial_correlation(x, y, control, *, method="spearman"):
    """Correlate residuals after projecting out one or more control variables.

    Supply matched detections with controls shaped (n,) or (n, p). Spearman
    uses midranks for every column before linear residualization. Returns a
    coefficient only, without a censoring or sample-selection correction.
    """
    x, y, control = map(_finite, (x, y, control))
    if control.ndim == 1:
        control = control[:, None]
    if (x.ndim != 1 or x.shape != y.shape or control.ndim != 2 or
            len(control) != len(x) or not 0 < control.shape[1] < x.size - 2):
        raise ValueError("Expected matched vectors with n > number of controls + 2")
    data = np.column_stack((x, y, control))
    if method == "spearman":
        data = rankdata(data, axis=0)
    elif method != "pearson":
        raise ValueError("Use pearson or spearman")
    data -= data.mean(axis=0)
    scale = np.linalg.norm(data, axis=0)
    if np.any(scale == 0):
        raise ValueError("Constant variable in correlation sample")
    data /= scale
    xy, design = data[:, :2], data[:, 2:]
    coeff, _, rank, _ = np.linalg.lstsq(design, xy, rcond=None)
    residual = xy - design @ coeff
    if rank < design.shape[1] or np.min(np.linalg.norm(residual, axis=0)) < 1e-12:
        raise ValueError("Degenerate control variables or zero residual variance")
    return float(np.corrcoef(residual.T)[0, 1])


@dataclass(frozen=True)
class EfronPetrosianResult:
    """Standardized rank statistic and per-object diagnostics in input order."""

    tau: float
    rank: np.ndarray
    size: np.ndarray
    evolution: float


def efron_petrosian(redshift, luminosity, minimum, *, evolution=0.):
    """Test independence given a known lower luminosity threshold at each z.

    Supply luminosities and corresponding hard truncation thresholds
    in the same units. Divide both by (1+z)**evolution. Each associated set
    includes the source and every brighter source whose threshold permits the
    source luminosity. Tied redshifts use midranks. Tied luminosities enter as
    a group sampled without replacement from the same associated set.
    Scan trial exponents for a zero of tau. A soft or unknown selection function
    cannot be replaced by the faintest observed point.

    See Efron & Petrosian (1992), ApJ 399, 345, and Bryant et al. (2021),
    arXiv:2010.02935, for sensitivity to the assumed threshold.
    """
    if isinstance(luminosity, u.Quantity) or isinstance(minimum, u.Quantity):
        minimum = u.Quantity(minimum).to_value(u.Quantity(luminosity).unit)
    z, lum, limit = map(_finite, (redshift, luminosity, minimum))
    limit = np.broadcast_to(limit, lum.shape)
    if z.ndim != 1 or z.size < 2 or z.shape != lum.shape or not np.isfinite(evolution):
        raise ValueError("Expected aligned 1D observations and one finite evolution exponent")
    if np.any((z < 0) | (lum <= 0) | (limit < 0) | (lum < limit)):
        raise ValueError("Require z >= 0, positive luminosity and 0 <= threshold <= luminosity")
    with np.errstate(over="raise", under="raise"):
        scale = (1 + z)**float(evolution)
        lum, limit = lum/scale, limit/scale
    ranks, sizes = np.empty(z.size), np.empty(z.size, dtype=int)
    variance = 0.
    for value in np.unique(lum):
        members = (lum >= value) & (limit <= value)
        group = lum == value
        scores = rankdata(z[members])
        n, k = scores.size, int(group.sum())
        sizes[group] = n
        ranks[group] = scores[group[members]]
        if n > 1:
            variance += k * (n - k) / (n - 1) * scores.var()
    if variance == 0:
        raise ValueError("No comparable pairs in the associated sets")
    tau = (ranks - (1 + sizes)/2).sum() / np.sqrt(variance)
    return EfronPetrosianResult(float(tau), ranks, sizes, float(evolution))
