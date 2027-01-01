"""GRB observables and pivots for log10 power-law relations.

The pivots specify units and orientation only. There are no hard-coded
literature slopes, intercepts, sample cuts or assumed detection thresholds.
"""
from __future__ import annotations

from dataclasses import dataclass

import astropy.units as u
import numpy as np

from jinwu.statistics.relations import LinearRelation, RelationSource
from jinwu.utils._units import _values
from .energetics import EnergeticsResult

__all__ = ["GRBRelation", "GRB_RELATIONS"]


@dataclass(frozen=True)
class GRBRelation:
    """Log10 coordinates, physical pivots and table keys for one GRB relation.

    Choose a preset from ``GRB_RELATIONS``. Pass energies, times, column
    densities and luminosities in the frames named by the keys. Bare values
    use the pivot units without the pivot's numeric scale. The redshift
    coordinate is log10(1+z). No k-correction or time conversion is implicit.
    """

    x_key: str
    y_key: str
    x_pivot: u.Quantity
    y_pivot: u.Quantity

    def _linear(self, x, y):
        xv = _values(x, self.x_pivot.unit, self.x_key)
        if self.x_key == "redshift":
            if np.any(xv < 0):
                raise ValueError("Negative redshift")
            xv = 1 + xv
        if np.any(xv <= 0):
            raise ValueError(f"{self.x_key} must be positive for logarithmic regression")
        return xv, _values(y, self.y_pivot.unit, self.y_key, positive=True)

    def coordinates(self, x, y):
        """Return log10 coordinates for measured values or paired posterior draws."""
        xv, yv = self._linear(x, y)
        return np.log10(xv / self.x_pivot.value), np.log10(yv / self.y_pivot.value)

    def measurements(self, x, y, *, x_error=0., y_error=0., xy_cov=0.,
                     censor="detected", x_censor="detected", x_population=None, sources=()):
        """Construct a LinearRelation with first-order propagation to dex.

        Errors and covariance refer to the untransformed inputs. For large
        or asymmetric errors use paired draws or source likelihoods instead.
        ``x_population`` and any additional ``sources`` are in log coordinates.
        The threshold of a censored observation is the supplied x or y value.
        """
        xv, yv = self._linear(x, y)
        ux, uy = self.x_pivot.unit, self.y_pivot.unit
        dx, dy = xv * np.log(10), yv * np.log(10)
        return LinearRelation(
            np.log10(xv / self.x_pivot.value), np.log10(yv / self.y_pivot.value),
            x_error=_values(x_error, ux, "x_error") / dx,
            y_error=_values(y_error, uy, "y_error") / dy,
            xy_cov=_values(xy_cov, ux * uy, "xy_cov") / (dx * dy),
            censor=censor, x_censor=x_censor, x_population=x_population, sources=sources,
        )

    def posterior_source(self, posterior, *, log_prior, weights=None):
        """Turn an EnergeticsResult or named table into one joint source.

        ``log_prior`` must describe the induced interim density in the two
        log10 coordinates, including Jacobians. It may be a function of those
        coordinates. The table's weight column is used by default. Never drop
        peakless rows silently or combine data from different spectral windows.
        """
        data = posterior.samples if isinstance(posterior, EnergeticsResult) else posterior
        fields = data.keys()
        if self.x_key not in fields or self.y_key not in fields:
            raise ValueError(f"Expected columns {self.x_key!r} and {self.y_key!r}")
        x, y = self.coordinates(data[self.x_key], data[self.y_key])
        if weights is None and "weight" in fields:
            weights = data["weight"]
        return RelationSource.from_posterior(x, y, log_prior=log_prior, weights=weights)

    def predict(self, fit, x):
        """Evaluate a fitted line in physical units, without intrinsic scatter."""
        log_x, _ = self.coordinates(x, self.y_pivot)
        return self.y_pivot * 10.**fit.predict(log_x)


_L = 1e52 * u.erg / u.s
_EP = 100 * u.keV
_NH = 1e22 / u.cm**2
GRB_RELATIONS = {
    "amati": GRBRelation("eiso", "epeak_rest", 1e52 * u.erg, _EP),
    "yonetoku": GRBRelation("liso", "epeak_rest", _L, _EP),
    "dainotti": GRBRelation("plateau_end_rest", "plateau_luminosity", 1e3 * u.s, 1e47 * u.erg/u.s),
    "lag_luminosity": GRBRelation("lag_rest", "liso", 0.1 * u.s, _L),
    "variability_luminosity": GRBRelation("variability", "liso", 1 * u.one, _L),
    "epeak_fluence": GRBRelation("fluence", "epeak", 1e-6 * u.erg/u.cm**2, _EP),
    "width_energy": GRBRelation("energy", "width", _EP, 1 * u.s),
    "nhx_redshift": GRBRelation("redshift", "nhx", 1 * u.one, _NH),
    "nhx_nhi": GRBRelation("nhi", "nhx", 1e21 / u.cm**2, _NH),
}
