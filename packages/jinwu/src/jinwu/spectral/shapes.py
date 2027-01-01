"""Continuous photon spectra in observer-frame keV with XSPEC index conventions."""

from __future__ import annotations

import astropy.units as u
import numpy as np

from jinwu.utils._units import _values


def _band_parameters(alpha, beta, *, e0=None, epeak=None):
    """Common Band (1993) parameters for photon densities and energy integrals.

    Use the continuous 100 keV pivot shape even for breaks below 1 keV.
    The coefficient of E**beta includes both the pivot and the join.
    """
    if alpha is None or beta is None or (e0 is None) == (epeak is None):
        raise ValueError("Band requires alpha, beta and exactly one of e0 and epeak")
    a = _values(alpha, u.one, "alpha")
    b = _values(beta, u.one, "beta")
    if np.any(a <= b):
        raise ValueError("Band requires alpha > beta")
    peaked = (a > -2) & (b < -2)
    if epeak is not None:
        if not np.all(peaked):
            raise ValueError("Band epeak requires alpha > -2 and beta < -2. Supply e0 otherwise")
        ec = _values(epeak, u.keV, "epeak", positive=True) / (2 + a)
    else:
        ec = _values(e0, u.keV, "e0", positive=True)
    br = (a - b) * ec
    tail = (br / 100)**(a - b) * np.exp(b - a) * 100.0**(-b)
    return a, b, ec, br, tail, np.where(peaked, (2 + a) * ec, np.nan)


# Each set is a complete parameterization. A peak and a scale cannot both vary.
_PARAMETERS = {
    "grbm": ({"alpha", "beta", "epeak"}, {"alpha", "beta", "e0"}),
    "cutoffpl": ({"photon_index", "ecut"}, {"photon_index", "epeak"}),
    "powerlaw": ({"photon_index"},),
    "bknpower": ({"gamma1", "gamma2", "ebreak"},),
}
_ENERGIES = {"epeak", "e0", "ebreak", "ecut"}


def _photon_shape(model, parameters):
    """Return the per-unit-normalization density at one validated scan point."""
    if model == "grbm":
        a, b, ec, br, tail, _ = _band_parameters(**parameters)

        def band(energy):
            return np.where(energy < br, (energy / 100)**a * np.exp(-energy / ec),
                            tail * energy**b)

        return band
    if model == "bknpower":
        g1, g2, br = parameters["gamma1"], parameters["gamma2"], parameters["ebreak"]
        return lambda e: np.where(e < br, e**-g1, br**(g2 - g1) * e**-g2)
    gamma = parameters["photon_index"]
    if model == "powerlaw":
        return lambda e: e**-gamma
    if "epeak" in parameters:
        if gamma >= 2:
            raise ValueError("cutoffpl epeak requires photon_index < 2")
        cutoff = parameters["epeak"] / (2 - gamma)
    else:
        cutoff = parameters["ecut"]
    return lambda e: e**-gamma * np.exp(-e / cutoff)
