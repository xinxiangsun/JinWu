"""Observer-frame energy integrals for aligned spectral draws (keV, XSPEC signs)."""

from __future__ import annotations

import warnings

import astropy.units as u
import numpy as np
from scipy.integrate import quad
from scipy.special import exprel

from jinwu.spectral.parameters import _validate_energy_band
from jinwu.spectral.shapes import _band_parameters
from jinwu.utils._units import _values


_PHOTON_DENSITY = u.photon / (u.s * u.cm**2 * u.keV)
_NODES, _WEIGHTS = np.polynomial.legendre.leggauss(48)


def _band_kev(band):
    return _validate_energy_band(_values(band, u.keV, "energy band"))


def _power(lo, hi, p):
    # Integral of E**(p-1). exprel(0) = 1 gives the logarithmic limit.
    width = np.log(hi / lo)
    return lo**p * width * exprel(p * width)


def _cutoff(lo, hi, p, e0):
    # Log-energy quadrature also works for p <= 0, where the usual regularized
    # incomplete gamma formula is undefined. Bound memory on long chains.
    lo, hi, p, e0 = np.broadcast_arrays(lo, hi, p, e0)
    result = np.zeros(lo.shape)
    active = np.flatnonzero(hi > lo)
    for start in range(0, active.size, 8192):
        i = active[start:start + 8192]
        left, power, scale = lo.flat[i], p.flat[i], e0.flat[i]
        # Resolve a narrow tail even when the entire band is above the cutoff.
        # The omitted relative mass is below exp(-40) (Gamma tail bound).
        right = np.minimum(hi.flat[i], left + (80 + 2 * np.maximum(power, 0)) * scale)
        low = np.log(left)[:, None]
        width = np.log(right / left)[:, None] / 2
        log_e = low + width * (1 + _NODES)
        f = np.exp(power[:, None] * log_e - np.exp(log_e) / scale[:, None])
        result.flat[i] = width[:, 0] * np.sum(_WEIGHTS * f, axis=1)
    return result


def _spectrum_integral(*, photon_index=None, ecut=None, alpha=None, beta=None,
                       e0=None, epeak=None, gamma1=None, gamma2=None, ebreak=None,
                       photon_model=None, _native_tem=False):
    """Return model name, integral of E N(E) per norm, and observed peak in keV.

    A scale energy alone does not imply that E**2 N(E) has a unique maximum.
    The Band pivot and branches follow Bloom et al. (2001), equations 6–7.
    """
    pl = photon_index is not None or ecut is not None
    band = any(v is not None for v in (alpha, beta, e0, epeak))
    broken = any(v is not None for v in (gamma1, gamma2, ebreak))
    if sum((pl, band, broken, photon_model is not None)) != 1:
        raise ValueError("Specify one spectrum: photon_index [+ ecut], alpha/beta and "
                         "e0 or epeak, gamma1/gamma2/ebreak, or photon_model")
    if pl:
        if photon_index is None:
            raise ValueError("ecut requires photon_index")
        p = 2 - _values(photon_index, u.one, "photon_index")
        if ecut is None:
            return "powerlaw", lambda lo, hi: _power(lo, hi, p), None
        ec = _values(ecut, u.keV, "ecut", positive=True)
        return "cutoffpl", lambda lo, hi: _cutoff(lo, hi, p, ec), np.where(p > 0, p * ec, np.nan)

    if band:
        a, b, ec, br, tail, peak = _band_parameters(alpha, beta, e0=e0, epeak=epeak)
        if _native_tem and np.any(br < 1):
            warnings.warn("Band break below 1 keV. JinWu uses the continuous Band spectrum. "
                          "XSPEC 12.15.1 grbm clamps this break to 1 keV. Check the fitted model "
                          "before interpreting these draws.", UserWarning, stacklevel=3)

        def grbm(lo, hi):
            split = np.clip(br, lo, hi)
            return (_cutoff(lo, split, a + 2, ec) * 100.0**(-a)
                    + tail * _power(split, hi, b + 2))

        return "grbm", grbm, peak

    if broken:
        if any(v is None for v in (gamma1, gamma2, ebreak)):
            raise ValueError("bknpower requires gamma1, gamma2 and ebreak")
        g1 = _values(gamma1, u.one, "gamma1")
        g2 = _values(gamma2, u.one, "gamma2")
        br = _values(ebreak, u.keV, "ebreak", positive=True)

        def bknpower(lo, hi):
            split = np.clip(br, lo, hi)
            return _power(lo, split, 2 - g1) + br**(g2 - g1) * _power(split, hi, 2 - g2)

        return "bknpower", bknpower, np.where((g1 < 2) & (g2 > 2), br, np.nan)

    def integrand(log_e):
        energy = np.exp(log_e)
        density = photon_model(energy)
        if isinstance(density, u.Quantity):
            density = density.to_value(_PHOTON_DENSITY)
        if not np.isfinite(density) or density < 0:
            raise ValueError("photon_model must return finite, nonnegative photon densities")
        return energy**2 * density

    def integrate(lo, hi):
        if hi == lo:
            return 0.0
        return quad(integrand, np.log(lo), np.log(hi), epsabs=0, epsrel=1e-9)[0]

    return "callable", np.vectorize(integrate, otypes=[float]), None
