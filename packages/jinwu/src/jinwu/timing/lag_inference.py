"""Confidence sets and two-sided tests for the maximum of a transient CCF."""

from __future__ import annotations

from dataclasses import dataclass
from numbers import Integral, Real

import numpy as np
from astropy import units as u
from astropy.table import MaskedColumn, Table
from jinwu.statistics.model_comparison import p_to_sigma
from scipy.special import ndtr

from ._lag_variance import peak_moments, rate_bands
from .lags import SpectralLagResult, _ccf, _peaks

# Reserve part of each test's error budget for choosing the discrete peak.
_GRID_SHARE = 0.10


@dataclass(frozen=True, slots=True)
class LagInference:
    """Energy bands, pair summaries and all components of the confidence sets.

    In pairs, ci_low/high and family_low/high give the *outer bounds* in
    seconds. Use intervals for membership when several components survive.
    The family correction covers all requested comparisons, including
    unmeasured pairs. A masked reject_zero means no test was possible.
    """

    bands: Table
    pairs: Table
    intervals: Table


def _quadratic_regions(coeff):
    """Intersect {q: c + b*q + a*q**2 >= 0} with a single lag cell."""
    c, b, a = coeff
    lo, hi = -0.5, 0.5
    if a == 0:
        if b == 0:
            return [(lo, hi)] if c >= 0 else []
        regions = [(-c / b, hi)] if b > 0 else [(lo, -c / b)]
    else:
        disc = b*b - 4*a*c
        if disc < 0:
            return [(lo, hi)] if a > 0 else []
        # Use the product of the roots to avoid cancellation near zero.
        r = -0.5 * (b + np.copysign(np.sqrt(disc), b))
        x, y = sorted((r / a, c / r if r != 0 else 0.))
        regions = [(x, y)] if a < 0 else [(lo, x), (y, hi)]
    return [(max(left, lo), min(right, hi)) for left, right in regions if left <= hi and right >= lo]


def _confidence_set(grid_p, slope, curvature, variance, alpha):
    """Invert both the peak-selection inequalities and the Fieller slope test."""
    cutoff = p_to_sigma(alpha * (1 - _GRID_SHARE), sided="two")**2
    keep = grid_p >= alpha * _GRID_SHARE
    centre = len(grid_p) // 2
    parts = []
    for i in np.flatnonzero(keep):
        k = i - centre
        if i == 0 or i == len(grid_p) - 1 or variance[i-1, :, 0].max() <= 0:
            # No two-sided slope test at the search limit or without noise
            # information from neighbouring shifts. Retain the entire cell.
            parts.append((max(-centre, k - .5), min(centre, k + .5)))
            continue
        a, b = slope[i-1], curvature[i-1]
        # At least one of the two variance estimates must allow the
        # derivative to vanish. This is the pointwise maximum, not their sum.
        for poly in cutoff * variance[i-1] - np.array([a*a, 2*a*b, b*b]):
            parts.extend((k+lo, k+hi) for lo, hi in _quadratic_regions(poly))
    merged = []
    for lo, hi in sorted(parts):
        if merged and lo <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(hi, merged[-1][1]))
        else:
            merged.append((lo, hi))
    return np.asarray(merged, dtype=float).reshape(-1, 2)


def _pair_inference(x, y, shifts, ccf, alpha, family_size):
    """Invert tests on the unnormalised correlation, avoiding noisy ratios."""
    scores = ccf * (np.linalg.norm(x.rate) * np.linalg.norm(y.rate))
    error, variance = peak_moments(x, y, shifts, scores)
    if variance[scores.argmax()-1, :, 0].max() <= 0:
        # Empty neighbours around a single populated lag would give a
        # spurious point interval. The observed peak can still be reported.
        return None
    zero = len(shifts) // 2
    # H_k requires every other expected score to be <= the score at k.
    # The challenger is selected from the data, so count all possible j != k.
    gap = scores.max() - scores
    z = np.divide(gap, error, out=np.zeros_like(gap), where=error > 0)
    grid_p = np.minimum(1., (len(shifts) - 1) * ndtr(-z))
    slope = (scores[2:] - scores[:-2]) / 2
    curvature = scores[2:] + scores[:-2] - 2 * scores[1:-1]
    var0 = variance[zero-1, :, 0].max()
    p_slope = 2 * ndtr(-abs(slope[zero-1]) / np.sqrt(var0)) if var0 > 0 else 1.
    p = min(1., p_slope / (1 - _GRID_SHARE), grid_p[zero] / _GRID_SHARE)
    local = _confidence_set(grid_p, slope, curvature, variance, alpha)
    simultaneous = local if family_size == 1 else _confidence_set(
        grid_p, slope, curvature, variance, alpha / family_size
    )
    return p, local, simultaneous


def _check_measurement(result, shifts, dt):
    """Ensure saved CCF columns still match the selected bands and pair order."""
    pairs = result.pairs
    ref, band = pairs["reference"].value, pairs["band"].value
    if (not len(pairs) or len(shifts) < 3 or len(shifts) % 2 != 1
            or not np.isfinite(dt) or dt <= 0 or shifts[-1] > len(result.lightcurves) - 2
            or not np.allclose(result.ccf["shift"].quantity.to_value(u.s), shifts * dt, rtol=1.e-10, atol=0)):
        raise ValueError("Expected a symmetric lag grid and a positive bin width")
    if (np.any(ref == band) or np.minimum(ref, band).min() < 0
            or np.maximum(ref, band).max() >= len(result.bands)):
        raise ValueError("Invalid band indices in lag pairs")
    rates = result.lightcurves["net_rate"].quantity.to_value(u.ct / u.s).T
    ccf = _ccf(rates, ref, band, shifts)
    saved = result.ccf["ccf"].value.T
    lag, *_ = _peaks(ccf, shifts, dt)
    ok = pairs["status"] == "ok"
    if (ccf.shape != saved.shape or not np.allclose(ccf, saved, atol=1.e-12, rtol=1.e-10, equal_nan=True)
            or not np.allclose(lag[ok], pairs["lag"].quantity.to_value(u.s)[ok], atol=1.e-10 * dt, rtol=1.e-10)):
        raise ValueError("Inconsistent lag pairs, CCF columns or light curves")


def infer_spectral_lags(
    result: SpectralLagResult, *, confidence: float = 0.95, family_size: int | None = None,
) -> LagInference:
    """Infer the observer-frame peak of the expected net-rate CCF.

    The estimand uses the same fixed time bins, lag grid and three-point
    quadratic interpolation as spectral_lags. Independent Poisson ON/OFF
    counts, fixed live times, and an unbiased linear background projection
    are assumed. The tests use a normal approximation to score contrasts.
    There is no common pulse-shape assumption. Results are approximate,
    especially with sparse counts or a poorly identified peak. The peak
    may differ from a physical time shift for unresolved or evolving pulses.

    Parameters
    ----------
    result : SpectralLagResult
        Measured lag result, including a previously saved and reloaded run.
    confidence : float
        Nominal coverage in (0, 1), separately for each pair and for the
        simultaneous confidence sets. Only pre-specified searches are covered.
    family_size : int, optional
        Total number of planned pairs across runs, at least the number
        requested here. Defaults to all pairs in this run before screening.

    Returns
    -------
    LagInference
        Times in seconds. p_zero tests zero lag against either sign,
        accounting for the lag scan. p_family also applies Bonferroni across
        pairs. sigma and sigma_family are two-sided Gaussian equivalents,
        not simulation-calibrated discovery significances. Search-limited
        bounds are flagged. No inference is made for a failed quality gate
        or zero estimated slope variance at the peak (status zero_variance).
    """
    if not isinstance(confidence, Real) or not 0 < float(confidence) < 1:
        raise ValueError("confidence must be between zero and one")
    pairs = result.pairs
    size = len(pairs) if family_size is None else family_size
    if not isinstance(size, Integral) or isinstance(size, bool) or size < len(pairs):
        raise ValueError("family_size must include all requested pairs")
    alpha = 1. - float(confidence)
    dt = pairs.meta["dt_s"]
    shifts = np.arange(len(result.ccf)) - len(result.ccf) // 2
    _check_measurement(result, shifts, dt)
    data = rate_bands(result)
    summary = pairs["reference", "band", "status", "lag"].copy()
    summary["lag"].convert_unit_to(u.s)
    summary["status"] = summary["status"].astype("U24")
    summary.meta.update(confidence=float(confidence), family_size=int(size),
                        method="Poisson score contrasts and Fieller inversion",
                        uncertainty="normal approximation for the expected CCF peak, fixed live times",
                        grid_limit_s=float(shifts[-1] * dt), grid_error_fraction=_GRID_SHARE,
                        correction="Bonferroni",
                        p_floor=float(np.finfo(float).tiny))
    for name in ("p_zero", "p_family", "sigma", "sigma_family"):
        summary[name] = np.full(len(pairs), np.nan)
    for prefix in ("ci", "family"):
        for suffix in ("low", "high"):
            summary[f"{prefix}_{suffix}"] = np.full(len(pairs), np.nan) * u.s
        summary[f"{prefix}_parts"] = np.zeros(len(pairs), dtype=int)
        summary[f"{prefix}_limited"] = np.zeros(len(pairs), dtype=bool)
    summary["reject_zero"] = MaskedColumn(np.zeros(len(pairs), dtype=bool), mask=True)
    components = []
    for i, row in enumerate(summary):
        if row["status"] != "ok":
            continue
        ref, band = row["reference"], row["band"]
        inference = _pair_inference(
            data[ref], data[band], shifts, result.ccf["ccf"].value[:, i], alpha, size
        )
        if inference is None:
            row["status"] = "zero_variance"
            continue
        p, local, family = inference
        row["p_zero"] = max(p, summary.meta["p_floor"])
        row["p_family"] = min(1., row["p_zero"] * size)
        row["sigma"] = p_to_sigma(row["p_zero"], sided="two")
        row["sigma_family"] = p_to_sigma(row["p_family"], sided="two")
        row["reject_zero"] = row["p_family"] < alpha
        for name, parts in (("ci", local), ("family", family)):
            row[f"{name}_parts"] = len(parts)
            row[f"{name}_low"], row[f"{name}_high"] = parts[0, 0] * dt, parts[-1, 1] * dt
            row[f"{name}_limited"] = bool(np.any(np.abs(parts) == shifts[-1]))
            for low, high in parts:
                components.append((ref, band, "pair" if name == "ci" else name, low * dt, high * dt))
    intervals = Table(rows=components or None, names=["reference", "band", "scope", "low", "high"],
                      dtype=[int, int, "U6", float, float], meta=summary.meta.copy())
    intervals["low"].unit = intervals["high"].unit = u.s
    return LagInference(result.bands.copy(), summary, intervals)
