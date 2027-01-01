"""Afterglow peak diagnostics and pre-jet-break synchrotron relations."""
from __future__ import annotations

from dataclasses import dataclass

import astropy.units as u
from astropy.constants import c, m_p
from astropy.table import MaskedColumn, Table
import numpy as np

from jinwu.timing.temporal_fit import BinnedLightcurveFit, fit_binned_lightcurve
from jinwu.utils._units import _values

__all__ = ["AfterglowPeak", "afterglow_peak", "smooth_peak_time",
           "LorentzEstimate", "initial_lorentz_factor", "closure_relations"]


def smooth_peak_time(t_break, index1, index2, *, smoothness=1.):
    """Peak of JinWu's smoothly broken power law, in seconds.

    The early and late indices are signed exponents of time, respectively
    positive and negative. Inputs can be aligned posterior samples. See
    Molinari et al. (2007), Table 1, with the opposite index convention.
    """
    tb = _values(t_break, u.s, "t_break", positive=True)
    a = _values(index1, u.one, "index1", positive=True)
    b = -_values(index2, u.one, "index2")
    if np.any(b <= 0):
        raise ValueError("index2 must be a negative decay exponent")
    k = _values(smoothness, u.one, "smoothness", positive=True)
    return tb * np.exp((np.log(a)-np.log(b))/(k*(a+b))) * u.s


@dataclass(frozen=True)
class AfterglowPeak:
    """Candidate maximum of a single component. Keep the fit and its caveats."""
    time: u.Quantity | None
    error: u.Quantity | None
    status: str
    fit: BinnedLightcurveFit


def afterglow_peak(bins, *, gtis=None):
    """Estimate the observer-frame peak from binned data or an existing fit.

    Supply the six columns accepted by fit_binned_lightcurve (s, s, value,
    minus error, plus error, live s). A new fit uses a smooth break of
    smoothness 1. Use an existing broken or smoothly broken power-law fit
    to reuse its window, exposure integration and diagnostics. A rising
    and a fading side must both be sampled. The local 1-sigma error uses
    the full fit covariance. This alone cannot identify a deceleration peak.
    """
    if isinstance(bins, BinnedLightcurveFit):
        if gtis is not None:
            raise ValueError("Specify gtis when fitting, not after the fit")
        fit = bins
    else:
        fit = fit_binned_lightcurve(bins, model="smoothly_broken_powerlaw", gtis=gtis)
    info = fit.summary
    if fit.evaluate is None:
        return AfterglowPeak(None, None, info["status"], fit)
    pars = {name: entry["value"] for name, entry in info["parameters"].items()}
    if "t_break" not in pars:
        raise ValueError("Use a broken or smoothly broken power-law fit")
    a, b, tb = pars["index1"], pars["index2"], pars["t_break"]
    if not a > 0 > b:
        return AfterglowPeak(None, None, "no_turnover", fit)
    if "smoothness" in pars:
        k = pars["smoothness"]
        peak = smooth_peak_time(tb, a, b, smoothness=k)
        # Differentiate ln(t_peak/t_break) w.r.t. the two signed slopes.
        ratio = np.log(-a/b) / (a-b)
        grad = {"index1": (1/a-ratio)/(k*(a-b)),
                "index2": (ratio-1/b)/(k*(a-b)), "t_break": 1/tb}
    else:
        peak = tb * u.s
        grad = {"t_break": 1/tb}
    if not (np.any(fit.bins[:, 1] <= peak.value) and np.any(fit.bins[:, 0] >= peak.value)):
        return AfterglowPeak(None, None, "not_bracketed", fit)
    if info["status"] != "completed":
        return AfterglowPeak(peak, None, "requires_review", fit)
    jac = np.array([grad.get(name, 0.) for name in info["covariance_parameter_order"]])
    variance = jac @ np.asarray(info["covariance"]) @ jac
    if not np.isfinite(variance) or variance <= 0:
        return AfterglowPeak(peak, None, "requires_review", fit)
    return AfterglowPeak(peak, peak*np.sqrt(variance), "measured", fit)


@dataclass(frozen=True)
class LorentzEstimate:
    """Thin-shell estimate of Gamma_0 and direction of a timing-derived limit."""
    value: float | np.ndarray
    limit: str | None
    medium: str


def initial_lorentz_factor(peak_time, kinetic_energy, redshift, *, density=None,
                           wind_a=None, peak_limit=None, prompt_duration=None):
    """Estimate Gamma_0 = 2 Gamma_dec for an assumed thin-shell forward shock.

    Times are observer-frame seconds since launch. Supply isotropic-equivalent
    kinetic energy in erg, not gamma-ray energy. Choose one external number
    density, either constant density in cm^-3 or n(r)=wind_a/r^2 with wind_a
    in cm^-1. Inputs can be aligned draws. A time upper (lower) bound gives
    a lower (upper) Lorentz-factor bound with other inputs fixed. Optionally
    compare to an observed prompt duration as a necessary thin-shell check.

    Molinari et al. (2007), A&A 469, L13, equations 1 and 2, with E_kin
    supplied in place of their E_gamma/eta normalization.
    """
    t = _values(peak_time, u.s, "peak_time", positive=True)
    e = _values(kinetic_energy, u.erg, "kinetic_energy", positive=True)
    z = _values(redshift, u.one, "redshift")
    if np.any(z < 0) or (density is None) == (wind_a is None):
        raise ValueError("Use z >= 0 and exactly one of density or wind_a")
    if peak_limit not in (None, "upper", "lower"):
        raise ValueError("Use upper or lower for the time limit")
    if prompt_duration is not None:
        duration = _values(prompt_duration, u.s, "prompt_duration", positive=True)
        if np.any(t <= duration):
            raise ValueError("Peak time must be later than the prompt duration for this thin-shell estimate")
    rest = t / (1+z)
    speed, mass = c.cgs.value, m_p.cgs.value
    if density is not None:
        n = _values(density, u.cm**-3, "density", positive=True)
        deceleration = (3*e / (32*np.pi*n*mass*speed**5*rest**3))**(1/8)
    else:
        a = _values(wind_a, u.cm**-1, "wind_a", positive=True)
        deceleration = (e / (8*np.pi*a*mass*speed**3*rest))**(1/4)
    limit = {None: None, "upper": "lower", "lower": "upper"}[peak_limit]
    return LorentzEstimate(2*deceleration, limit, "ISM" if density is not None else "wind")


def closure_relations(alpha, beta, *, alpha_error, beta_error, covariance=0.):
    """Compare adiabatic, optically thin synchrotron branches for p > 2.

    F_nu ~ t**(-alpha) nu**(-beta). Use a decay index alpha and spectral
    index beta (photon index minus one), marginal 1-sigma errors, and their
    measurement covariance. Assumes no jet break or energy injection.
    Return the model indices, jointly fitted p when identifiable, and
    chi-square distances sorted in ascending order. Identical predictions
    are grouped. A p=2 boundary is flagged and has no regular chi-square
    calibration. Fixed-index branches have two degrees of freedom.

    See Zhang & Mészáros (2004), Table 1, reversing their index signs.
    """
    values = _values([alpha, beta, alpha_error, beta_error, covariance], u.one, "indices and errors")
    if (values.shape != (5,) or not np.isfinite(values).all() or min(alpha_error, beta_error) <= 0
            or abs(covariance) >= alpha_error * beta_error):
        raise ValueError("Provide two finite indices and a positive definite measurement covariance")
    weight = np.linalg.inv([[alpha_error**2, covariance], [covariance, beta_error**2]])
    # (medium, cooling, frequency range, intercepts, slopes w.r.t. p).
    branches = [
        ("ISM", "slow", "nu_a < nu < nu_m", (-.5, -1/3), None),
        ("wind", "slow", "nu_a < nu < nu_m", (0., -1/3), None),
        ("ISM", "fast", "nu_a < nu < nu_c", (-1/6, -1/3), None),
        ("wind", "fast", "nu_a < nu < nu_c", (2/3, -1/3), None),
        ("ISM/wind", "fast", "nu_c < nu < nu_m", (.25, .5), None),
        ("ISM", "slow", "nu_m < nu < nu_c", (-.75, -.5), (.75, .5)),
        ("wind", "slow", "nu_m < nu < nu_c", (-.25, -.5), (.75, .5)),
        ("ISM/wind", "slow/fast", "nu > max(nu_m,nu_c)", (-.5, 0.), (.75, .5)),
    ]
    rows = []
    for medium, cooling, regime, intercept, slopes in branches:
        model = np.array(intercept)
        p = error = np.nan
        status, dof = "fixed_indices", 2
        if slopes is not None:
            v = np.array(slopes)
            information = v @ weight @ v
            p = max(2., v @ weight @ (values[:2]-model) / information)
            model += p*v
            if p == 2.:
                status, dof = "p_boundary", 0
            else:
                status, dof = "interior", 1
                error = 1/np.sqrt(information)
        delta = values[:2] - model
        rows.append((medium, cooling, regime, *model, p, error, delta @ weight @ delta, dof, status))
    result = Table(rows=rows, names=["medium", "cooling", "regime", "alpha_model", "beta_model",
                                    "p", "p_error", "chi2", "dof", "status"])
    for name in ("p", "p_error"):
        result[name] = MaskedColumn(result[name], mask=~np.isfinite(result[name]))
    result["dof"] = MaskedColumn(result["dof"], mask=result["status"] == "p_boundary")
    result.meta.update(alpha=float(alpha), beta=float(beta), alpha_error=float(alpha_error),
                       beta_error=float(beta_error), covariance=float(covariance))
    result.sort("chi2")
    return result
