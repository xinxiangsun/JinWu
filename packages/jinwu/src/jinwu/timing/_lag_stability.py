"""Width selection and descriptive stability of multiscale peak estimates."""

import numpy as np
from astropy import units as u
from scipy.stats import rankdata

from .lags import _constant_source


def _variability(data, grid, meta):
    """Constant-source screen. Repeat the best-width rank in every trial."""
    mean = _constant_source(data.on, data.off, data.project, data.live)
    _, off_rng, on_rng = map(np.random.default_rng, np.random.SeedSequence(meta["seed"]).spawn(3))
    n = meta["n_simulations"]
    variance = np.empty((n + 1, len(data.on), len(grid.widths)))
    for i, (_, rates) in enumerate(grid.windows(data.net)):
        variance[0, :, i] = np.var(rates, axis=-1)
    batch = max(1, min(128, 500_000 // data.on.size))
    for start in range(1, n + 1, batch):
        rows = variance[start : start + batch]
        net = on_rng.poisson(mean, (len(rows), *mean.shape)) - data.project(
            off_rng.poisson(data.off, (len(rows), *data.off.shape))
        )
        for i, (_, rates) in enumerate(grid.windows(net)):
            rows[:, :, i] = np.var(rates, axis=-1)
    # The observed row participates in both rankings, including all ties.
    most_variable = rankdata(-variance, axis=0, method="max").min(axis=-1)
    return np.mean(most_variable <= most_variable[0], axis=0)


def _best_width(gain):
    """Argmax over sorted widths. A missing score prevents a partial search."""
    finite = np.isfinite(gain)
    return np.where(finite.all(axis=-1), gain.argmax(axis=-1), 0)


def _summarize_scales(scales, n_widths):
    gain = scales["gain"].value.reshape(-1, n_widths)
    best = np.arange(len(gain)) * n_widths + _best_width(gain)
    complete = np.isfinite(gain).all(axis=1)
    scales["selected"] = False
    scales["selected"][best[complete]] = True
    summary = scales[best].copy()
    summary.remove_column("selected")
    # Do not fall back to the next best width if a winner fails a gate.
    missing = ~complete & (summary["status"] == "ok")
    summary["status"][missing] = "flat"
    for name in ("width", "lag", "peak_ccf", "zero_ccf", "gain", "second_shift", "second_ccf"):
        summary[name][~complete] = np.nan
    lags = scales["lag"].value.reshape(-1, n_widths)
    valid = np.isfinite(lags)
    n = valid.sum(axis=1)
    lo = np.min(lags, axis=1, where=valid, initial=np.inf)
    hi = np.max(lags, axis=1, where=valid, initial=-np.inf)
    summary["n_valid"] = n
    summary["lag_min"] = np.where(n > 0, lo, np.nan) * u.s
    summary["lag_max"] = np.where(n > 0, hi, np.nan) * u.s
    summary["lag_span"] = np.where(n > 1, hi - lo, np.nan) * u.s
    summary["same_sign"] = (n == n_widths) & (n > 1) & ((lo > 0) | (hi < 0))
    return summary


def _span_bounds(sets):
    """Smallest and largest span obtained by taking one peak per width.

    For a fixed right endpoint of a covering interval, the furthest left
    it needs to reach is set by the smallest last accessible upper bound.
    A minimal interval ends at a lower endpoint of one of the components.
    Using the outer envelope alone would fill gaps between competing peaks.
    """
    ends = np.full(len(sets), -np.inf)
    lower = np.inf
    for lo, hi, i in sorted((lo, hi, i) for i, parts in enumerate(sets) for lo, hi in parts):
        ends[i] = hi
        lower = min(lower, max(0.0, lo - ends.min()))
    # The two extremes must come from different widths.
    first = np.array([parts[0, 0] for parts in sets])
    left = first.argmin()
    upper = max(np.delete(ends, left).max() - first[left], ends[left] - np.delete(first, left).min())
    return lower, upper


def _calibrated_pairs(scan, scales, n_widths, family_sets):
    """Keep the original selection and project the simultaneous confidence sets."""
    pairs = scan.pairs.copy()
    selected = scales["selected"].value.reshape(-1, n_widths)
    index = np.arange(len(pairs)) * n_widths + selected.argmax(axis=1)
    missing = ~selected.any(axis=1)
    for name in scales.colnames:
        if name == "status" or name not in scan.scales.colnames:
            pairs[name] = scales[name][index]
            if name == "status":
                pairs[name][missing] = scan.pairs[name][missing]
            elif pairs[name].dtype.kind == "f":
                pairs[name][missing] = np.nan
            elif name == "reject_zero":
                pairs[name].mask[missing] = True
            else:
                pairs[name][missing] = 0
    lower = scales["family_low"].value.reshape(-1, n_widths)
    upper = scales["family_high"].value.reshape(-1, n_widths)
    pairs["direction"] = np.select(
        [~np.isfinite(lower).all(axis=1), (lower > 0).all(axis=1), (upper < 0).all(axis=1)],
        ["incomplete", "positive", "negative"],
        default="unresolved",
    )
    span = np.full((len(pairs), 2), np.nan)
    if n_widths > 1:
        for j in range(len(pairs)):
            regions = family_sets[j * n_widths : (j + 1) * n_widths]
            if all(parts is not None for parts in regions):
                span[j] = _span_bounds(regions)
    pairs["span_low"], pairs["span_high"] = span.T * u.s
    pairs["scale_status"] = np.select(
        [n_widths == 1, ~np.isfinite(span[:, 0]), span[:, 0] > 0],
        ["single_width", "incomplete", "different"],
        default="compatible",
    )
    return pairs
