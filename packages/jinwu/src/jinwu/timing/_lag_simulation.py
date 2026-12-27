"""Poisson templates and joint native-bin draws for a multiscale lag scan."""

import numpy as np
from astropy import units as u
from scipy.ndimage import gaussian_filter1d

from ._lag_profile import PeakProfile
from ._lag_stability import _best_width


def _means(values, shape, unit, name):
    if np.any(getattr(values, "mask", False)):
        raise ValueError(f"Masked {name}")
    a = u.Quantity(values).to_value(unit)
    if a.shape != shape or not np.isfinite(a).all() or np.any(a < 0):
        raise ValueError(f"Expected finite, nonnegative {name} with shape {shape}")
    return a


def _smoothed_rate(counts, live, sigma):
    """Smooth counts and exposure separately and preserve integrated counts."""

    def smooth(x):
        return gaussian_filter1d(x.astype(float), sigma, axis=-1, mode="constant")

    rate = np.maximum(smooth(counts) / smooth(live), 0.0)
    total = np.maximum(counts.sum(axis=-1), 0.0)
    predicted = rate @ live
    scale = np.divide(total, predicted, out=np.zeros_like(predicted), where=predicted > 0)
    return rate * scale[:, None]


def templates(data, dt, smoothing, source_rate, null_rate, off_mean):
    """Working signal, zero-peak reference and OFF means, in that order."""
    if (smoothing is None) == (source_rate is None):
        raise ValueError("Specify either smoothing or an independent source_rate")
    if smoothing is not None:
        sigma = u.Quantity(smoothing).to_value(u.s) / dt
        if np.ndim(sigma) or not np.isfinite(sigma) or sigma <= 0:
            raise ValueError("smoothing must be a positive finite Gaussian standard deviation")
        rate = _smoothed_rate(data.net, data.live, sigma)
    else:
        rate = _means(source_rate, data.on.shape, u.ct / u.s, "source_rate")
    if off_mean is not None:
        off = _means(off_mean, data.off.shape, u.ct, "off_mean")
    elif data.alpha is not None and smoothing is not None:
        off = _smoothed_rate(data.off, data.live, sigma) * data.live
    else:
        off = data.off.astype(float)
    if null_rate is None:
        total = rate @ data.live
        shapes = total / total.sum() if total.sum() else total
        null = shapes[:, None] * rate.sum(axis=0)
    else:
        null = _means(null_rate, data.on.shape, u.ct / u.s, "null_rate")
    return rate, null, off


def simulate(grid, data, rate, off, targets, n, seed, dt, *, paired=False):
    """Joint peak losses and peak positions at every width.

    Sample one realization per band on the disjoint input grid. Rolling
    sums, shared OFF windows and shared reference bands are projections
    of the same random counts. Never resample overlapping windows.
    """
    on_rng, off_rng, alt_on, alt_off = map(np.random.default_rng, seed.spawn(4))
    on = rate * data.live + data.project(off)
    losses = np.empty((n, len(grid.ref), len(grid.widths)))
    selected = np.empty(losses.shape[:2], dtype=int)
    lags = np.empty_like(losses)
    # Bound the number of simultaneous time and correlation samples.
    elements = max(on.size, len(grid.ref) * len(grid.widths) * len(grid.shifts))
    batch = max(1, min(128, 500_000 // elements))
    for start in range(0, n, batch):
        part = losses[start : start + batch]
        m = len(part)
        raw = on_rng.poisson(on, (m, *on.shape))
        net = raw - data.project(off_rng.poisson(off, (m, *off.shape)))
        profile = PeakProfile.fit(grid.curves(net))
        gain = profile.gain
        part[:] = profile.loss(targets)
        if paired:
            # A plug-in profile can erase a competing peak. Require the
            # confidence region also to accommodate a peak identified
            # independently in a second realization of the working model.
            repeat = alt_on.poisson(on, (m, *on.shape)) - data.project(alt_off.poisson(off, (m, *off.shape)))
            other = PeakProfile.fit(grid.curves(repeat)).lag
            # Inside the same fitted parabola, the nominal loss already
            # measures local jitter. Only guard against a peak outside it.
            competing = abs(other - np.rint(profile.lag)) > 1
            alternative = profile.loss(np.nan_to_num(other))
            np.maximum(part, alternative, out=part, where=competing)
            part[~np.isfinite(other)] = 3.0
        winner = _best_width(gain)
        winner[~np.isfinite(gain).all(axis=-1)] = -1
        selected[start : start + m] = winner
        lags[start : start + m] = profile.lag * dt * grid.shifts[len(grid.shifts) // 2 + 1]
    # Undefined correlations count against significance, never disappear
    # from the denominator. The normalized samples lie in [-1, 1] and
    # the three-point vertex can rise by at most 0.5 above the top sample.
    losses[~np.isfinite(losses)] = 3.0
    return losses, lags, selected
