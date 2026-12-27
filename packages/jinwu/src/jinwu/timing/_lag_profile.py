"""Evaluate and invert the same piecewise MCCF for data and Monte Carlo."""

from dataclasses import dataclass

import numpy as np

from .lags import _peaks


@dataclass(frozen=True, slots=True)
class PeakProfile:
    """Three-point parabola around the winning sample, linear elsewhere.

    Coordinates are in lag steps about zero. The curve joins continuously
    at the two neighbouring samples and never raises a competing peak.
    """

    scores: np.ndarray
    lag: np.ndarray
    height: np.ndarray
    curvature: np.ndarray
    edge: np.ndarray
    tied: np.ndarray

    @classmethod
    def fit(cls, scores):
        n = scores.shape[-1]
        flat = scores.reshape(-1, n)
        lag, peak, edge, tied = _peaks(flat, np.arange(n) - n // 2, 1.0)
        # A failed trial still participates with its discrete maximum.
        centre = np.rint(np.where(np.isfinite(lag), lag, 0.0)).astype(int) + n // 2
        rows = np.arange(len(flat))
        bend = peak - 0.5 * (flat[rows, centre - 1] + flat[rows, centre + 1])
        curvature = np.where(np.isfinite(lag), bend, 0.0)
        return cls(scores, *(a.reshape(scores.shape[:-1]) for a in (lag, peak, curvature, edge, tied)))

    @property
    def gain(self):
        return self.loss(0.0)

    def loss(self, target):
        """Drop below the interpolated maximum at arbitrary sub-bin lags."""
        n = self.scores.shape[-1]
        x = np.broadcast_to(target, self.lag.shape) + n // 2
        left = np.clip(np.floor(x).astype(int), 0, n - 2)
        frac = x - left
        a = np.take_along_axis(self.scores, left[..., None], axis=-1)[..., 0]
        b = np.take_along_axis(self.scores, (left + 1)[..., None], axis=-1)[..., 0]
        offset = self.lag - np.rint(self.lag)
        height = self.height + self.curvature * np.nan_to_num(offset) ** 2
        linear = height - (a + frac * (b - a))
        local = self.curvature * (target - self.lag) ** 2
        return np.where(abs(target - np.rint(self.lag)) <= 1, local, linear)


def profile_regions(scores, lag, step, cutoff):
    """Connected intervals where the interpolated loss is at most cutoff."""
    centre = len(scores) // 2
    i = centre + round(lag / step)
    bend = scores[i] - 0.5 * (scores[i - 1] + scores[i + 1])
    height = scores[i] + bend * (lag / step - (i - centre)) ** 2
    margin = scores - (height - cutoff)
    parts = []
    for start, stop in ((0, i), (i + 1, len(scores))):
        # On the two outer flanks, interpolate each threshold crossing.
        changes = np.flatnonzero(np.diff(np.r_[False, margin[start:stop] >= 0, False]))
        for left, right in changes.reshape(-1, 2) + start:
            lo, hi = float(left), float(right - 1)
            if left > start:
                lo -= margin[left] / (margin[left] - margin[left - 1])
            if right < stop:
                hi += margin[right - 1] / (margin[right - 1] - margin[right])
            parts.append(((lo - centre) * step, (hi - centre) * step))
    radius = step * np.sqrt(cutoff / bend)
    parts.append((max((i - 1 - centre) * step, lag - radius), min((i + 1 - centre) * step, lag + radius)))
    merged = []
    for lo, hi in sorted(parts):
        if merged and lo <= merged[-1][1] + step * 1.0e-10:
            merged[-1] = (merged[-1][0], max(hi, merged[-1][1]))
        else:
            merged.append((lo, hi))
    return np.array(merged)
