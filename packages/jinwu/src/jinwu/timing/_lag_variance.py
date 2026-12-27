"""Poisson moments of correlations between two independent detector bands."""

from dataclasses import dataclass

import numpy as np
from astropy import units as u

from .lags import _counts


@dataclass(frozen=True)
class RateBand:
    """Net rate and estimated covariance diag(diagonal) + factors.T @ factors."""

    rate: np.ndarray
    diagonal: np.ndarray
    factors: np.ndarray

    def quadratic(self, matrix):
        return (matrix**2 @ self.diagonal
                + np.sum((matrix @ self.factors.T)**2, axis=-1))


def rate_bands(result):
    """Recover per-band rates and noise from the raw ON and OFF measurements."""
    curves, bands = result.lightcurves, result.bands
    live = curves["exposure"].quantity.to_value(u.s)
    if not np.isfinite(live).all() or np.any(live <= 0):
        raise ValueError("Expected positive finite exposure in every time bin")
    on = _counts(curves["on"], "on").T
    rates = curves["net_rate"].quantity.to_value(u.ct / u.s).T
    if "off" in curves.colnames:
        off = _counts(curves["off"], "off").T
        alpha = bands["alpha"].value[:, None]
        background = off * alpha
        diagonal = (on + off * alpha**2) / live**2
        factors = np.empty((len(bands), 0, len(live)))
    else:
        off = _counts(bands["off_by_window"], "off_by_window")
        weights = curves["off_weights"].value.T
        background = off @ weights
        diagonal = on / live**2
        factors = np.sqrt(off[:, :, None]) * (weights / live)
    if not np.allclose((on - background) / live, rates, rtol=1e-10, atol=1e-12):
        raise ValueError("Inconsistent ON/OFF counts, exposure or net rates")
    return [RateBand(x, v, f) for x, v, f in zip(rates, diagonal, factors, strict=True)]


def _shift(vector, shift):
    """P_k v at index i is v[i-k] inside the window, zero outside."""
    n = len(vector)
    i = np.arange(n) - np.asarray(shift)[..., None]
    return np.where((i >= 0) & (i < n), vector[i % n], 0.)


def _contrast(x, y, j, k):
    """Noise-product floor and unbiased variance for C(j) - C(k), j != k.

    For A=P_j-P_k and independent rate vectors X, Y, the two plug-in
    quadratic forms each contain tr(A.T Vx A Vy). Subtract one copy for
    an unbiased variance estimate. Keep that nonnegative trace separately
    as a lower bound on the population variance. The nonrandom denominator
    of the population CCF cancels in all peak comparisons.
    """
    def forward(v):
        return _shift(v, j) - _shift(v, k)

    def transpose(v):
        return _shift(v, -j) - _shift(v, -k)

    plugin = x.quadratic(forward(y.rate)) + y.quadratic(transpose(x.rate))
    # Distinct shifts have no common nonzero entries. Include the shared
    # temporal background in both bands without forming dense covariance.
    trace = (_shift(y.diagonal, j) + _shift(y.diagonal, k)) @ x.diagonal
    for f in y.factors:
        trace += x.quadratic(forward(f))
    for f in x.factors:
        trace += transpose(f)**2 @ y.diagonal
    return np.column_stack([trace, plugin - trace])


def contrast_variance(x, y, j, k):
    """Evaluate distinct-shift variances in bounded blocks of time-lag pairs."""
    j, k = np.broadcast_arrays(j, k)
    step = max(1, 500_000 // len(x.rate))
    return np.concatenate([_contrast(x, y, j[i:i + step], k[i:i + step])
                           for i in range(0, len(j), step)])


def peak_moments(x, y, shifts, ccf):
    """Get the grid gap errors and the local derivative's variance polynomial."""
    winner = int(np.argmax(ccf))
    compare = shifts != shifts[winner]
    errors = np.zeros_like(ccf)
    var = contrast_variance(x, y, shifts[winner], shifts[compare])
    errors[compare] = np.sqrt(var.max(axis=1))
    # D(q) = (.5-q)*(C_k-C_{k-1}) + (.5+q)*(C_{k+1}-C_k).
    # Reconstruct Var(D) from Var(left), Var(right) and Var(left+right).
    adjacent = contrast_variance(x, y, shifts[1:], shifts[:-1])
    across = contrast_variance(x, y, shifts[2:], shifts[:-2])
    left, right = adjacent[:-1], adjacent[1:]
    variance = np.stack([across / 4, right - left, 2 * (left + right) - across], axis=-1)
    return errors, variance
