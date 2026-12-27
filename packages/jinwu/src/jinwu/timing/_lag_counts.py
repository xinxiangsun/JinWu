"""Raw disjoint counts and the shared OFF projection used by all lag estimators."""

from dataclasses import dataclass

import numpy as np
from astropy import units as u
from jinwu.statistics.model_comparison import _as_count_array


def _counts(values, name):
    if np.any(getattr(values, "mask", False)):
        raise ValueError(f"Masked {name} are not observed counts")
    if getattr(values, "unit", None) is not None:
        values = u.Quantity(values).to_value(u.ct)
    return _as_count_array(values, name).reshape(np.shape(values))


@dataclass(frozen=True, slots=True)
class NativeCounts:
    """Arrays in band, time order. Temporal OFF columns index control windows."""

    on: np.ndarray
    off: np.ndarray
    live: np.ndarray
    alpha: np.ndarray | None
    weights: np.ndarray | None

    @classmethod
    def prepare(cls, counts, off_counts, alpha, off_weights, live, nb):
        nt = len(live)
        if np.shape(counts) != (nb, nt) or np.ndim(off_counts) != 2 or np.shape(off_counts)[0] != nb:
            raise ValueError("Expected raw ON and OFF arrays with one row per band")
        on = _counts(counts, "counts")
        off = _counts(off_counts, "off_counts")
        if not np.isfinite(live).all() or np.any(live <= 0):
            raise ValueError("Expected positive finite exposure in every time bin")
        if (alpha is None) == (off_weights is None):
            raise ValueError("Supply either spatial alpha or temporal off_weights")
        if alpha is not None:
            scale = np.broadcast_to(u.Quantity(alpha).to_value(u.one), (nb,))
            if off.shape != on.shape or not np.isfinite(scale).all() or np.any(scale <= 0):
                raise ValueError("Expected aligned OFF counts with positive, finite ON/OFF scaling")
            return cls(on, off, live, scale, None)
        weights = u.Quantity(off_weights).to_value(u.one)
        if (
            weights.shape != (off.shape[1], nt)
            or not np.isfinite(weights).all()
            or np.any(weights < 0)
            or np.any(weights.sum(axis=0) <= 0)
        ):
            raise ValueError("Expected nonnegative OFF weights mapping control windows to every bin")
        return cls(on, off, live, None, weights)

    @classmethod
    def from_result(cls, result):
        curves, bands = result.lightcurves, result.bands
        spatial = "off" in curves.colnames
        data = cls.prepare(
            curves["on"].T,
            curves["off"].T if spatial else bands["off_by_window"],
            bands["alpha"] if spatial else None,
            None if spatial else curves["off_weights"].T,
            curves["exposure"].quantity.to_value(u.s),
            len(bands),
        )
        rates = curves["net_rate"].quantity.to_value(u.ct / u.s).T
        if not np.allclose(data.net / data.live, rates, rtol=1e-10, atol=1e-12):
            raise ValueError("Inconsistent ON/OFF counts, exposure or net rates")
        return data

    def project(self, off):
        if self.alpha is not None:
            return off * self.alpha[:, None]
        return off @ self.weights

    @property
    def net(self):
        return self.on - self.project(self.off)

    def total_background_variance(self):
        if self.alpha is not None:
            return self.off.sum(axis=1) * self.alpha**2
        # A temporal control is observed once, not independently per bin.
        return self.off @ self.weights.sum(axis=1) ** 2
