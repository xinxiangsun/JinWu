"""Compare background estimates at one fixed source aperture and time window."""
from __future__ import annotations

import astropy.units as u
from astropy.table import QTable
import numpy as np

from jinwu.statistics.model_comparison import _as_count_array
from jinwu.statistics.significance import _values as _count_values
from jinwu.utils._units import _values
from .iterative import _polynomial_rate


def _counts(x, size):
    if np.ma.is_masked(x) or np.shape(x) != (size,):
        raise ValueError("Supply one unmasked count per time bin")
    return _as_count_array(_count_values(x, "counts", counts=True), "counts")


def background_stability(edges, counts, *, exposure, source_interval, windows=None,
                         orders=(0, 1), regions=None, reference=None):
    """Compare temporal fits and/or alternative OFF regions without rebinning.

    Supply increasing bin edges, raw ON counts and live seconds per bin.
    The fixed source interval must align with edges. Times default to seconds.
    For each named set of off-source windows and each polynomial order, fit
    rates at whole live bin centers with exposure weighting as in JinWu's
    iterative duration estimator. Invalid fits are flagged, never clipped or
    silently downgraded. Each named region supplies (raw OFF counts, alpha)
    on the same grid. Alpha is scalar or per bin and includes area and
    exposure. Regions are simultaneous alternatives to temporal fitting.

    Returns a QTable. Choose a reference by its case name (e.g. "wide:p1"
    or "off:annulus"). The default is the first valid row. Errors are
    plug-in Poisson standard deviations for a fixed linear prediction,
    including temporal coefficient covariance. The spread across choices
    is a sensitivity diagnostic, not an independent additional error.
    """
    edges = _values(edges, u.s, "edges")
    live = _values(exposure, u.s, "exposure")
    src = _values(source_interval, u.s, "source_interval")
    if edges.ndim != 1 or edges.size < 2 or np.any(np.diff(edges) <= 0):
        raise ValueError("Use increasing 1D time edges")
    if src.shape != (2,) or src[0] >= src[1]:
        raise ValueError("Expected a positive-width source interval")
    idx = np.array([np.argmin(abs(edges - x)) for x in src])
    if idx[0] >= idx[1] or not np.allclose(edges[idx], src, atol=1e-8, rtol=0):
        raise ValueError("Align source_interval with bin edges. Do not split raw counts")
    on = _counts(counts, edges.size-1)
    if (live.shape != on.shape or np.any(live < 0) or np.any(live > np.diff(edges)+1e-7)
            or np.any((live == 0) & (on > 0))):
        raise ValueError("Invalid exposure for raw ON counts")
    source = np.zeros_like(on, dtype=bool)
    source[slice(*idx)] = True
    source &= live > 0
    if not source.any():
        raise ValueError("No live time in source_interval")
    total = int(on[source].sum())
    centers = (edges[:-1]+edges[1:])/2
    # Rescale for well-conditioned fits on large mission time axes.
    t = (centers - src.mean()) / (edges[-1] - edges[0])
    orders = tuple(orders)
    if windows and (not orders or len(set(orders)) != len(orders) or any(
            not isinstance(o, (int, np.integer)) or o < 0 for o in orders)):
        raise ValueError("Supply distinct nonnegative integer orders")
    rows, settings = [], {}

    def add(name, status, bg=np.nan, var=np.nan):
        if name in settings or not name:
            raise ValueError("Each case requires a distinct name")
        rows.append((name, status, total, bg, np.sqrt(var), total-bg, np.sqrt(total+var)))

    for label, intervals in (windows or {}).items():
        limits = np.atleast_2d(_values(intervals, u.s, "windows"))
        if limits.shape[1:] != (2,) or np.any(limits[:, 1] <= limits[:, 0]):
            raise ValueError("Supply increasing pairs of off-source times")
        mask = np.zeros_like(source)
        for lo, hi in limits:
            if max(lo, src[0]) < min(hi, src[1]):
                raise ValueError("Background windows must not overlap the source interval")
            mask |= (edges[:-1] >= lo) & (edges[1:] <= hi)
        mask &= live > 0
        for degree in orders:
            key = f"{label}:p{degree}"
            if mask.sum() <= degree:
                add(key, "insufficient_bins")
            elif not on[mask].sum():
                add(key, "no_off_counts")
            else:
                coef = _polynomial_rate(t[mask], on[mask], live[mask], degree)
                design = np.polynomial.polynomial.polyvander(t, degree)
                rates = design @ coef
                # Integrated count prediction as a linear combination of OFF
                # counts. This keeps correlations of predicted source bins.
                root = np.sqrt(live[mask])
                target = live[source] @ design[source]
                influence, _, rank, _ = np.linalg.lstsq(
                    (root[:, None] * design[mask]).T, target, rcond=None)
                if rank < degree+1:
                    add(key, "singular")
                elif np.any(rates[mask | source] < 0):
                    add(key, "negative_model")
                else:
                    add(key, "ok", live[source] @ rates[source],
                        (influence / root)**2 @ on[mask])
            settings[key] = dict(windows_s=limits.tolist(), order=int(degree),
                                 off_bins=int(mask.sum()), off_exposure_s=float(live[mask].sum()),
                                 bracketed=bool(mask[:idx[0]].any() and mask[idx[1]:].any()))

    for label, (raw, alpha) in (regions or {}).items():
        key = f"off:{label}"
        off = _counts(raw, on.size)[source]
        scale = np.broadcast_to(_values(alpha, u.one, "alpha", positive=True), on.shape)[source]
        if off.sum():
            add(key, "ok", scale @ off, scale**2 @ off)
        else:
            add(key, "no_off_counts", 0.)
        settings[key] = dict(off_counts=int(off.sum()), alpha_min=float(scale.min()),
                             alpha_max=float(scale.max()))
    if not rows:
        raise ValueError("Supply temporal background windows or OFF regions")
    result = QTable(rows=rows, names=("case", "status", "on", "background", "background_error",
                                     "net", "net_error"), units=[None, None] + [u.ct]*5)
    valid = result["status"] == "ok"
    if reference is None and valid.any():
        reference = str(result["case"][valid][0])
    if reference is not None and reference not in result["case"][valid]:
        raise ValueError("Choose a valid reference case")
    result["net_change"] = np.full(len(rows), np.nan)*u.ct
    if valid.any():
        base = result["net"][result["case"] == reference][0]
        result["net_change"][valid] = result["net"][valid]-base
    result.meta.update(reference=reference, source_interval_s=src.tolist(), settings=settings,
                       source_exposure_s=float(live[source].sum()))
    return result
