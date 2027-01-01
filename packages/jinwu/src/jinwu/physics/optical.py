"""Photon-counting optical bands, dust, dark bursts and dropout screening.

Flux densities use F_nu proportional to nu**(-beta). Measurements compared
across filters or with X-rays must refer to the same epoch. No dust maps or
filter profiles are fetched and no correction is inferred from a band name.
"""
from __future__ import annotations

from dataclasses import dataclass

import astropy.units as u
from astropy.table import QTable
import numpy as np
from scipy.integrate import trapezoid
from scipy.optimize import minimize_scalar
from scipy.special import log_ndtr

from jinwu.utils._units import _values

__all__ = ["Bandpass", "band_extinction", "deredden", "DarkBurst", "beta_ox", "lyman_break_scan"]


@dataclass(frozen=True)
class Bandpass:
    """Photon response sampled at increasing observed wavelengths (default Å).

    Pass the total relative photon throughput including the detector. This is
    different from a filter's central wavelength or rectangular width.
    """
    wavelength: u.Quantity
    throughput: np.ndarray

    def __post_init__(self):
        wave = _values(self.wavelength, u.AA, "wavelength", positive=True)
        trans = _values(self.throughput, u.one, "throughput")
        if wave.ndim != 1 or len(wave) < 2 or np.any(np.diff(wave) <= 0):
            raise ValueError("Supply increasing 1D wavelengths")
        if trans.shape != wave.shape or np.any(trans < 0) or not trans.max() > 0:
            raise ValueError("Supply matching nonnegative throughput with positive support")
        object.__setattr__(self, "wavelength", wave * u.AA)
        object.__setattr__(self, "throughput", trans)

    @property
    def pivot(self):
        """Pivot wavelength for converting band-averaged F_nu to F_lambda."""
        w = self.wavelength.value
        return np.sqrt(trapezoid(self.throughput * w, w) / trapezoid(self.throughput / w, w)) * u.AA

    def mean_fnu(self, fnu):
        """Mean F_nu in the supplied units. The last axis runs over wavelength."""
        if np.ma.is_masked(fnu) or np.shape(fnu)[-1:] != self.wavelength.shape or not np.all(np.isfinite(fnu)):
            raise ValueError("Provide a finite Fnu on the full wavelength grid")
        wave = self.wavelength.value
        weight = self.throughput / wave
        # Preserve Quantity even with SciPy versions that strip units.
        value = trapezoid(np.asarray(fnu) * weight, wave, axis=-1) / trapezoid(weight, wave)
        return value * fnu.unit if isinstance(fnu, u.Quantity) else value


def _dust(wave, amount, *, host, law=None):
    if amount == 0:
        return np.ones_like(wave)
    if law is None:
        try:
            from dust_extinction.averages import G03_SMCBar
            from dust_extinction.parameter_averages import F99
        except ImportError as exc:
            raise ImportError("Install jinwu[optical] or supply an extinction law") from exc
        law = G03_SMCBar() if host else F99(Rv=3.1)
    result = law.extinguish(wave * u.AA, **({"Av": amount} if host else {"Ebv": amount}))
    return _transmission(result, wave.shape)


def _transmission(values, shape):
    t = np.broadcast_to(_values(values, u.one, "transmission"), shape)
    if np.any((t < 0) | (t > 1)):
        raise ValueError("Transmission must be between zero and one")
    return t


def _scalar(x, unit, name):
    v = _values(x, unit, name)
    if np.ndim(v) or v < 0:
        raise ValueError(f"{name} must be a nonnegative scalar")
    return float(v)


def band_extinction(band, *, mw_ebv=0., host_av=0., redshift=None, beta=0., mw_law=None, host_law=None):
    """Combined dust extinction in mag for one photon band or wavelength.

    Use Galactic E(B-V) and rest-frame host A_V in mag. Positive host A_V
    requires a redshift. The input continuum is F_nu ~ nu**(-beta). Defaults
    are Fitzpatrick (1999), R_V=3.1, and Gordon et al. (2003) SMC bar.
    Custom dust_extinction models must implement extinguish(). Outside the
    model wavelength range, select a different curve rather than extrapolate.
    """
    ebv = _scalar(mw_ebv, u.mag, "mw_ebv")
    av = _scalar(host_av, u.mag, "host_av")
    if av and redshift is None:
        raise ValueError("Provide redshift for host extinction")
    z = 0. if redshift is None else _scalar(redshift, u.one, "redshift")
    if np.ndim(beta) or not np.isfinite(beta):
        raise ValueError("beta must be finite and scalar")
    if isinstance(band, Bandpass):
        active = band.throughput > 0
        wave = band.wavelength.value[active]
    else:
        wave = _values(band, u.AA, "wavelength", positive=True)
    trans = _dust(wave, ebv, host=False, law=mw_law) * _dust(wave / (1 + z), av, host=True, law=host_law)
    if isinstance(band, Bandpass):
        flux = (band.wavelength.value / band.pivot.value)**beta
        attenuated = np.zeros_like(flux)
        attenuated[active] = flux[active] * trans
        trans = band.mean_fnu(attenuated) / band.mean_fnu(flux)
    if np.any(trans <= 0):
        raise ValueError("No transmitted flux. The dust correction is undefined")
    return (-2.5 * np.log10(trans)) * u.mag


def deredden(value, extinction):
    """Remove extinction (mag) from magnitudes, signed flux densities or limits.

    Supply a Quantity. Multiply flux-density errors by the same factor. No
    uncertainty in the extinction itself is added.
    """
    a = _values(extinction, u.mag, "extinction")
    if np.any(a < 0) or np.ma.is_masked(value) or not np.all(np.isfinite(value)):
        raise ValueError("Require finite values and nonnegative extinction")
    if isinstance(value, u.Quantity):
        if value.unit == u.mag or isinstance(value, u.Magnitude):
            return value - a * u.mag
        if value.unit.is_equivalent(u.Jy) or value.unit.is_equivalent(u.erg / (u.cm**2 * u.s * u.AA)):
            return value * 10**(.4 * a)
    raise ValueError("Pass magnitudes or flux densities with units")


@dataclass(frozen=True)
class DarkBurst:
    """Optical-to-X-ray index, limit direction, conservative range and decisions."""
    beta_ox: float
    limit: str | None
    beta_range: tuple[float, float]
    jakobsson: str
    van_der_horst: str | None


def _errors(x, unit):
    values = _values(x, unit, "errors")
    if np.any(values < 0) or np.shape(values) not in ((), (2,)):
        raise ValueError("Use a nonnegative error or (minus, plus) distances")
    return np.broadcast_to(values, (2,))


def beta_ox(optical_fnu, xray_fnu, *, optical=None, xray=3*u.keV, beta_x=None,
            optical_error=0., xray_error=0., beta_x_error=0.,
            optical_upper=False, xray_upper=False):
    """Evaluate the Jakobsson (2004) and van der Horst (2009) dark-burst tests.

    Use Galactic-corrected optical F_nu and unabsorbed X-ray F_nu at the
    same epoch. Pass spectral coordinates as Quantities (frequency, energy
    or wavelength) or use a Bandpass for its pivot. An OpticalObservation
    supplies its own optical errors, upper-limit flag, recorded Galactic
    correction and, if available, filter pivot. The record is not modified.
    Fluxes and errors default to microJy. Supply beta_x (photon index
    minus one) for the second test. Errors are positive
    distances, symmetric or (minus, plus). Classify only if the entire
    interval lies on one side. Endpoint combinations are conservative
    sensitivity ranges, not joint confidence intervals.
    """
    from jinwu.photometry import OpticalObservation

    if isinstance(optical_fnu, OpticalObservation):
        if optical_upper or _errors(optical_error, u.uJy).any():
            raise ValueError("Use the errors and limit flag recorded in the OpticalObservation")
        obs = optical_fnu
        row = obs.to_flux_row(obs.time, correct_galactic_extinction=True)
        if row["status"] != "ok":
            raise ValueError(f"Cannot use optical observation: {row['status']}")
        if optical is None:
            optical = getattr(obs.filter_info, "lambda_pivot", None)
        optical_fnu, optical_upper = row["fnu_uJy"], row["is_upper_limit"]
        if row["fnu_error_minus_uJy"] is not None:
            optical_error = (row["fnu_error_minus_uJy"], row["fnu_error_plus_uJy"])
    if optical is None:
        raise ValueError("Specify an optical wavelength, frequency or bandpass")

    def frequency(q):
        if isinstance(q, Bandpass):
            q = q.pivot
        hz = u.Quantity(q).to_value(u.Hz, equivalencies=u.spectral())
        if np.ndim(hz) or not np.isfinite(hz) or hz <= 0:
            raise ValueError("Use positive scalar spectral coordinates")
        return hz

    span = np.log(frequency(xray) / frequency(optical))
    if span <= 0 or (optical_upper and xray_upper):
        raise ValueError("Require ordered frequencies and at least one detection")
    fo = _scalar(optical_fnu, u.uJy, "optical_fnu")
    fx = _scalar(xray_fnu, u.uJy, "xray_fnu")
    eo, ex = _errors(optical_error, u.uJy), _errors(xray_error, u.uJy)
    eb = _errors(beta_x_error, u.one)
    if fo <= eo[0] or fx <= ex[0]:
        raise ValueError("Flux and lower endpoints must be positive. Use measured limits for non-detections")
    if (optical_upper and eo.any()) or (xray_upper and ex.any()):
        raise ValueError("Do not attach an error to an upper bound")
    if beta_x is None and eb.any():
        raise ValueError("Supply beta_x with beta_x_error")
    lower = -np.inf if optical_upper else np.log((fo-eo[0]) / (fx+ex[1])) / span
    upper = np.inf if xray_upper else np.log((fo+eo[1]) / (fx-ex[0])) / span

    def classify(low, high):
        if upper < low:
            return "dark"
        return "not_dark" if lower >= high else "indeterminate"

    second = None
    if beta_x is not None:
        if np.ndim(beta_x) or not np.isfinite(beta_x):
            raise ValueError("beta_x must be finite and scalar")
        second = classify(beta_x - eb[0] - .5, beta_x + eb[1] - .5)
    limit = "upper" if optical_upper else "lower" if xray_upper else None
    return DarkBurst(float(np.log(fo/fx)/span), limit, (float(lower), float(upper)), classify(.5, .5), second)


def _templates(band, z, slopes, dust, foreground, igm, host_law):
    """Band coefficients for a unit intrinsic continuum at observed 1 micron."""
    wave = band.wavelength.value
    weight = band.throughput / wave
    denom = trapezoid(weight, wave)
    if igm is None:
        # Integrate *from* the break. A trapezoid across a discontinuity
        # produces artificial redshift steps with sparsely sampled filters.
        edge = 1215.67 * (1+z)
        if edge >= wave[-1]:
            return np.zeros((len(dust), len(slopes)))
        if edge > wave[0]:
            i = np.searchsorted(wave, edge, side="right")
            weight = np.r_[np.interp(edge, wave, band.throughput)/edge, weight[i:]]
            foreground = np.r_[np.interp(edge, wave, foreground), foreground[i:]]
            wave = np.r_[edge, wave[i:]]
    else:
        weight = weight * _transmission(igm(wave*u.AA, z), wave.shape)
    # At fixed extinction law A(lambda) is linear in A_V. Evaluate it once
    # per redshift/filter. Combine slopes and columns without a 3D cube.
    active = weight > 0
    unit = np.ones_like(wave)
    if dust.any() and active.any():
        unit[active] = _dust(wave[active]/(1+z), 1., host=True, law=host_law)
    dx = np.diff(wave, prepend=wave[0], append=wave[-1])
    quadrature = (dx[:-1] + dx[1:]) * weight * foreground / (2 * denom)
    continuum = (wave[None, :] / 1e4)**slopes[:, None]
    return (unit**dust[:, None] * quadrature) @ continuum.T


def _amplitude(template, data, upper):
    # All inputs whitened by measurement errors. Non-detection probabilities
    # decrease with normalization. The detection-only optimum is an upper bound.
    x, y = template[~upper], data[~upper]
    if not np.any(x):
        return 0., -.5 * (y @ y) + log_ndtr(data[upper]).sum()
    best = max(0., (x @ y) / (x @ x))
    if not upper.any() or not best:
        return best, -.5 * np.sum((y - best*x)**2) + log_ndtr(data[upper]).sum()

    def loss(fraction):
        r = data - fraction * best * template
        return .5 * np.sum(r[~upper]**2) - log_ndtr(r[upper]).sum()

    fit = minimize_scalar(loss, method="bounded", bounds=(0., 1.), options={"xatol": 1e-10})
    if not fit.success:
        raise RuntimeError("Could not profile the continuum normalization")
    value, fraction = min((fit.fun, fit.x), (loss(0.), 0.), (loss(1.), 1.))
    return best * fraction, -value


def lyman_break_scan(bands, fnu, error, redshift, *, upper_limit=False, beta=(0., .5, 1.),
                     host_av=0., mw_ebv=0., igm=None, mw_law=None, host_law=None, z_cut=5., min_delta=9.):
    """Screen a common-epoch SED for a Lyman break using measured filter curves.

    Supply a sequence of Bandpass objects, signed F_nu measurements or
    upper thresholds, and positive Gaussian noise levels in microJy. For a
    threshold row the likelihood is the probability of non-detection
    (Sawicki 2012). Use independent bands and do not count a forced flux
    and its limit twice. Supply increasing redshifts straddling z_cut.
    Profile over the supplied beta and host A_V (mag) grids and a nonnegative
    normalization. Use fixed dust laws with A(lambda) proportional to A_V.
    Default IGM transmission is a sharp rest 1215.67 Å
    dropout. An igm(observed_wavelength, z) callable can replace it.

    Returns a QTable with the best fit per redshift, including the intrinsic
    flux density at observed 1 micron. Metadata gives the high-vs-low
    likelihood contrast, coverage, and a heuristic candidate flag, not a
    redshift posterior. See the guide for the screening rule.
    """
    bands = tuple(bands)
    y = _values(fnu, u.uJy, "fnu")
    sigma = _values(error, u.uJy, "error", positive=True)
    limits = np.broadcast_to(upper_limit, y.shape)
    if (len(bands) < 3 or y.shape != (len(bands),) or sigma.shape != y.shape
            or limits.dtype.kind != "b" or np.ma.is_masked(upper_limit) or np.any(y[limits] <= 0)):
        raise ValueError("Supply aligned flux, error and boolean limit flags for at least three filters")
    z = _values(redshift, u.one, "redshift")
    slopes = np.atleast_1d(_values(beta, u.one, "beta"))
    dust = np.atleast_1d(_values(host_av, u.mag, "host_av"))
    ebv = _scalar(mw_ebv, u.mag, "mw_ebv")
    cut, threshold = _scalar(z_cut, u.one, "z_cut"), _scalar(min_delta, u.one, "min_delta")
    if (z.ndim != 1 or np.any(np.diff(z) <= 0) or z[0] < 0 or not z[0] < cut <= z[-1]
            or slopes.ndim != 1 or dust.ndim != 1 or np.any(dust < 0)):
        raise ValueError("Use an increasing z grid across z_cut, a 1D beta grid and nonnegative A_V")
    if not np.any(~limits & (y > 0)):
        raise ValueError("At least one positive measured flux is required")
    foreground = [_dust(b.wavelength.value, ebv, host=False, law=mw_law) for b in bands]
    rows = []
    data = y / sigma
    for trial in z:
        best = None
        grid = np.stack([_templates(b, trial, slopes, dust, mw, igm, host_law)
                         for b, mw in zip(bands, foreground)], axis=-1) / sigma
        for av, templates in zip(dust, grid):
            for slope, template in zip(slopes, templates):
                norm, ll = _amplitude(template, data, limits)
                if best is None or ll > best[-1]:
                    best = trial, slope, av, norm, ll
        rows.append(best)
    result = QTable(rows=rows, names=["redshift", "beta", "host_av", "fnu_1um", "loglike"],
                    units=[None, None, u.mag, u.uJy, None])
    ll = result["loglike"]
    result["delta_stat"] = 2 * (ll.max() - ll)
    contrast = float(2 * (ll[z >= cut].max() - ll[z < cut].max()))
    i = int(np.argmax(ll))
    edge = 1215.67 * (1 + z[i])
    pivot = np.array([b.pivot.value for b in bands])
    blue = (pivot < edge) & (limits | (data < 2))
    red = (pivot >= edge) & ~limits & (data >= 3)
    if z[i] < cut:
        status = "low_z_preferred" if contrast < 0 and -contrast >= threshold else "ambiguous"
    elif not blue.any() or red.sum() < 2:
        status = "insufficient_coverage"
    elif contrast < threshold:
        status = "ambiguous"
    else:
        status = "candidate"
    result.meta.update(
        best_z=float(z[i]), z_cut=cut, min_delta=threshold, delta_low_high=contrast,
        grid_boundary=bool(ll[0] == ll[i] or ll[-1] == ll[i]),
        n_blue_nondetections=int(blue.sum()), n_red_detections=int(red.sum()),
        candidate=status == "candidate", status=status, pivot_angstrom=pivot.tolist(),
        beta_grid=slopes.tolist(), host_av_grid=dust.tolist(),
        mw_law="F99" if mw_law is None else type(mw_law).__name__,
        host_law="G03_SMCBar" if host_law is None else type(host_law).__name__,
        igm="sharp_lyman_alpha" if igm is None else "custom", mw_ebv=ebv,
    )
    if np.any(red):
        ref = np.flatnonzero(red)[np.argmin(pivot[red])]
        result.meta["color_reference_index"] = int(ref)
        result.meta["ab_colors"] = [float(-2.5 * np.log10(v/y[ref])) if v > 0 else None for v in y]
        result.meta["color_is_lower_limit"] = limits.tolist()
    return result
