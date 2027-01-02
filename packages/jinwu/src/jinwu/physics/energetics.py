"""GRB energetics from observer-frame energy measurements and joint spectral draws.

Use the incident spectrum and unabsorbed energy flux in the same observer band.
Plain numbers denote keV, seconds and cgs units. See Bloom, Frail & Sari (2001),
equations 2–5, and Tsvetkova et al. (2017), section 4.3.2.
"""

from __future__ import annotations

from dataclasses import dataclass

import astropy.units as u
from astropy.constants import h
from astropy.cosmology import Planck18
from astropy.table import QTable
import numpy as np

from jinwu.spectral._posterior import _parameter_key, _posterior_columns
from jinwu.utils._units import _values
from ._energy_integrals import _PHOTON_DENSITY, _band_kev, _spectrum_integral

__all__ = [
    "EnergeticsResult", "energetics", "k_correction", "eiso", "liso",
    "restframe_epeak", "restframe_duration", "restframe_lightcurve",
    "fluence_ratio", "photon_to_fnu",
]

_FLUENCE = u.erg / u.cm**2
_FLUX = _FLUENCE / u.s
_REST_BAND = (1.0, 1.0e4)


def _redshift(z):
    z = _values(z, u.one, "redshift")
    if np.any(z < 0):
        raise ValueError("redshift must be nonnegative")
    return z


def _isotropic_factors(z, cosmology):
    """Return the multipliers for energy fluence and energy flux, in cm²."""
    if np.any(z == 0):
        raise ValueError("A positive redshift is required for a luminosity distance")
    # Astropy integrates the distance separately at each supplied redshift.
    at = z.flat[0] if np.ndim(z) and np.all(z == z.flat[0]) else z
    distance = cosmology.luminosity_distance(at).to_value(u.cm)
    area = np.broadcast_to(4 * np.pi * distance**2, np.shape(z))
    if not np.all(np.isfinite(area) & (area > 0)):
        raise ValueError("Expected a positive finite luminosity distance")
    return area / (1 + z), area


def _correction(integral, z, observer, rest):
    lo, hi = (e / (1 + z) for e in rest)
    measured = integral(*observer)
    target = integral(lo, hi)
    if (not np.all(np.isfinite(measured) & (measured > 0))
            or not np.all(np.isfinite(target) & (target > 0))):
        raise ValueError("Spectral energy integrals must be finite and positive in both bands")
    # Count only the intersection, including partial and disjoint bandpasses.
    if np.all((lo <= observer[0]) & (hi >= observer[1])):
        overlap = measured
    elif np.all((lo >= observer[0]) & (hi <= observer[1])):
        overlap = target
    else:
        lower = np.maximum(lo, observer[0])
        upper = np.maximum(lower, np.minimum(hi, observer[1]))
        overlap = integral(lower, upper)
    fraction = np.clip(1 - overlap / target, 0, 1)
    k = target / measured
    if not np.all(np.isfinite(k) & (k > 0) & np.isfinite(fraction)):
        raise ValueError("Invalid band ratio. Check the spectrum and integration range")
    return k, fraction, measured


def k_correction(redshift, observer_band, rest_band=_REST_BAND, *,
                 return_extrapolation=False, **spectrum):
    """Return the energy-flux ratio for a rest band relative to an observed band.

    Bands are increasing pairs in keV or energy quantities. The target limits
    are divided by 1 + redshift. Specify one observer-frame spectral shape:

    * ``photon_index`` for N(E) proportional to E**(-Gamma), optionally with
      ``ecut`` for XSPEC cutoffpl (e-folding energy).
    * ``alpha, beta`` (signed Band indices) and ``e0`` or ``epeak``.
    * ``gamma1, gamma2, ebreak`` for XSPEC bknpower.
    * ``photon_model``, a callable taking keV and returning photon density
      in photons per cm² per second per keV, or a proportional shape.

    Numeric parameters can be arrays of aligned draws. With
    ``return_extrapolation=True`` return (k, fraction of the target energy
    outside observer_band). Both are dimensionless.
    """
    _, integral, _ = _spectrum_integral(**spectrum)
    k, fraction, _ = _correction(integral, _redshift(redshift),
                                  _band_kev(observer_band), _band_kev(rest_band))
    return (k, fraction) if return_extrapolation else k


def eiso(fluence, redshift, k=1, *, cosmology=Planck18):
    """Isotropic-equivalent energy in erg from energy fluence (erg/cm²).

    Use a positive redshift and the energy k-correction for the fluence
    spectrum. The default k=1 assumes a matching, already shifted band.
    """
    z = _redshift(redshift)
    s = _values(fluence, _FLUENCE, "fluence", positive=True)
    factor, _ = _isotropic_factors(z, cosmology)
    return factor * s * _values(k, u.one, "k", positive=True) * u.erg


def liso(peak_flux, redshift, k=1, *, cosmology=Planck18):
    """Isotropic peak luminosity in erg/s from peak energy flux (erg/cm²/s).

    Use the peak spectrum for k. A mean flux gives a mean luminosity instead.
    There is no additional time-dilation divisor for an energy flux.
    """
    flux = _values(peak_flux, _FLUX, "peak_flux", positive=True)
    _, area = _isotropic_factors(_redshift(redshift), cosmology)
    return area * flux * _values(k, u.one, "k", positive=True) * u.erg / u.s


def restframe_epeak(epeak, redshift):
    """将观测者系 νFν 谱峰能量换算到静止系，返回带 keV 单位的量。

    ``epeak`` 可以是按 keV 表示的正数、数组或能量 Quantity。
    如果手上只有 Band 谱的 ``e0`` 和指数，请把谱形和测量值传给 ``jw.energetics``。

    >>> import jinwu as jw
    >>> print(jw.rest_epeak(150, redshift=2))
    450.0 keV
    """
    return _values(epeak, u.keV, "epeak", positive=True) * (1 + _redshift(redshift)) * u.keV


def restframe_duration(duration, redshift):
    """按红移校正观测时长的时间膨胀，返回带秒单位的量。

    ``duration`` 可以是按秒表示的正数、数组或时间 Quantity。
    此调用保留原测量的观测能段，不重新提取事件或测量其他能段的持续时间。

    >>> import jinwu as jw
    >>> print(jw.rest_duration(30, redshift=2))
    10.0 s
    """
    return _values(duration, u.s, "duration", positive=True) / (1 + _redshift(redshift)) * u.s


def photon_to_fnu(energy, photon_flux_density):
    """Convert differential photon flux at observer energy to Fnu in microJy.

    Plain inputs are keV and photons/(cm² s keV). Uses Fnu = h E N(E).
    """
    e = _values(energy, u.keV, "energy", positive=True)
    n = _values(photon_flux_density, _PHOTON_DENSITY, "photon_flux_density")
    return (h * e * n / (u.cm**2 * u.s)).to(u.uJy)


def fluence_ratio(xray, gamma_ray, **spectrum):
    """Return S_X / S_gamma for the same time window (dimensionless).

    Pass two energy fluences (erg/cm²), or two observer bands (keV) and
    the time-integrated spectral shape accepted by `k_correction`.
    """
    if spectrum:
        return k_correction(0, gamma_ray, xray, **spectrum)
    x = _values(xray, _FLUENCE, "xray", positive=True)
    return x / _values(gamma_ray, _FLUENCE, "gamma_ray", positive=True)


def _metadata(observer, rest, model, cosmology):
    return {"observer_band_keV": observer, "rest_band_keV": rest,
            "model": model, "cosmology": str(cosmology)}


def restframe_lightcurve(time, flux, redshift, observer_band, rest_band, *,
                         flux_error=None, upper_limit=False, cosmology=Planck18, **spectrum):
    """Convert a light curve into a fixed rest band, returning an Astropy QTable.

    Supply signed observer times relative to one origin (s), energy fluxes
    (erg/cm²/s), a common redshift and a fixed or per-bin spectral shape
    as for `k_correction`. Times are dilated only. The target flux is still
    measured at Earth. A boolean upper-limit flag is carried through each bin.
    Optional flux errors (one per bin, or a pair of lower and upper error
    arrays) scale at fixed spectrum and redshift. Errors on limits are NaN.
    Use `energetics` per bin for joint spectral and redshift uncertainties.
    """
    z = _redshift(redshift)
    t = _values(time, u.s, "time")
    f = _values(flux, _FLUX, "flux")
    if np.ndim(z) or np.ndim(t) != 1 or np.shape(t) != np.shape(f):
        raise ValueError("Expected one redshift and aligned 1D time and flux arrays")
    observer, rest = _band_kev(observer_band), _band_kev(rest_band)
    model, integral, _ = _spectrum_integral(**spectrum)
    k, fraction, _ = _correction(integral, z, observer, rest)
    k = np.broadcast_to(k, t.shape)
    _, area = _isotropic_factors(z, cosmology)
    limits = np.broadcast_to(upper_limit, t.shape)
    if np.ma.is_masked(upper_limit) or limits.dtype.kind != "b" or np.any(limits & (f <= 0)):
        raise ValueError("upper_limit must be boolean and upper limits must be positive")
    curve = QTable(meta={**_metadata(observer, rest, model, cosmology), "redshift": float(z)})
    curve["time_rest"] = t / (1 + z) * u.s
    curve["k_correction"] = k
    curve["extrapolated_fraction"] = np.broadcast_to(fraction, t.shape)
    curve["target_flux"] = f * k * _FLUX
    curve["luminosity"] = area * f * k * u.erg / u.s
    curve["upper_limit"] = limits
    if flux_error is not None:
        shape = np.shape(flux_error)
        if shape not in (t.shape, (2, t.size)):
            raise ValueError("Expected flux_error of shape (n_bins,) or (2, n_bins)")
        rows = [("", flux_error)] if shape == t.shape else zip(("_minus", "_plus"), flux_error)
        for suffix, raw in rows:
            row = u.Quantity(raw, _FLUX, dtype=float).value
            if np.any(~limits & (np.ma.getmaskarray(raw) | ~np.isfinite(row) | (row < 0))):
                raise ValueError("Expected finite nonnegative flux errors on detections")
            error = np.where(limits, np.nan, row) * k
            curve["target_flux_error" + suffix] = error * _FLUX
            curve["luminosity_error" + suffix] = area * error * u.erg / u.s
    return curve


@dataclass(frozen=True, slots=True)
class EnergeticsResult:
    """Derived joint draws, in input order, with units and band metadata."""

    samples: QTable

    def summary(self, probabilities=(0.16, 0.5, 0.84)) -> QTable:
        """Return marginal quantiles, by default the median and 68% equal tails.

        Equal weights use linear sample quantiles. Unequal weights use the
        inverse empirical CDF. A peak absent in any positive-weight draw leaves
        its quantiles undefined. See ``samples.meta["peak_probability"]``.
        """
        q = np.atleast_1d(_values(probabilities, u.one, "probabilities"))
        if q.ndim != 1 or np.any((q < 0) | (q > 1)):
            raise ValueError("Expected probabilities between 0 and 1")
        table = QTable({"probability": q}, meta=self.samples.meta)
        w = np.asarray(self.samples["weight"])
        use = w > 0
        w = w[use]
        equal = np.all(w == w[0])
        for key in self.samples.colnames:
            if key in ("weight", "has_peak"):
                continue
            x = self.samples[key][use]
            if key == "epeak_rest" and np.isnan(x).any():
                result = np.full(q.shape, np.nan) * u.keV
            elif equal:
                result = np.quantile(x, q)
            else:
                order = np.argsort(x)
                cdf = np.cumsum(w[order])
                result = x[order[np.searchsorted(cdf, q * cdf[-1])]]
            table[key] = result
        return table


_FIELDS = {
    "photon_index": ("phoindex", "gamma"), "ecut": ("highecut", "ecut_kev"),
    "alpha": (), "beta": (), "e0": ("tem", "e0_kev", "e0_obs_kev"),
    "epeak": ("epeak_obs_kev", "epeak_observer_kev"),
    "gamma1": ("phoindx1",), "gamma2": ("phoindx2",), "ebreak": ("breake",),
    "log10_e0": ("log10_e0_kev",), "log10_ecut": ("log10_ecut_kev",),
    "log10_ebreak": ("log10_ebreak_kev",),
    "flux": (), "log10_flux": ("lg10flux",), "norm": (), "fluence": (),
    "peak_flux": (), "log10_peak_flux": (), "redshift": ("z",), "duration": (),
}


def _draws(posterior, columns, fixed, redshift, duration):
    data, selected = _posterior_columns(posterior, _FIELDS, columns)
    constants = dict(fixed or {})
    for name, value in (("redshift", redshift), ("duration", duration)):
        if value is not None:
            if name in constants:
                raise ValueError(f"Supply {name} only once")
            constants[name] = value
    unknown = constants.keys() - _FIELDS.keys()
    if unknown:
        raise ValueError(f"Unknown fixed fields: {sorted(unknown)}")
    duplicate = data.keys() & constants.keys()
    if duplicate:
        raise ValueError(f"Both sampled and supplied: {sorted(duplicate)}")
    data.update(constants)
    shapes = {np.shape(x) for x in data.values() if np.ndim(x)}
    if len(shapes) > 1 or any(len(shape) != 1 or not shape[0] for shape in shapes):
        raise ValueError("Expected scalar values or aligned 1D joint draws of the same length")
    n = next(iter(shapes), (1,))[0]
    for name in list(data):
        if name.startswith("log10_"):
            key = name.removeprefix("log10_")
            if key in data:
                raise ValueError(f"Both {name} and {key} supplied")
            data[key] = 10.0**_values(data.pop(name), u.one, name)
    return data, n, selected


def energetics(posterior=None, *, redshift=None, observer_band, rest_band=_REST_BAND,
               duration=None, columns=None, fixed=None, cosmology=Planck18,
               **measurements) -> EnergeticsResult:
    """由单组 GRB 测量值或成对后验样本计算能段修正、能量和光度。

    已有能量注量时用 ``fluence``，平均能量通量用 ``flux``，峰值能量通量用
    ``peak_flux``。``observer_band`` 为测量能段，``rest_band`` 为静止系目标能段。
    只需红移换算时可直接用 ``jw.rest_epeak`` 或 ``jw.rest_duration``。

    Parameters
    ----------
    posterior : mapping, Table, fit result, str or pathlib.Path, optional
        列名到测量值的字典、表格、JinWu 的 XSPEC 链或 BXA 结果，也可以传
        ``chain.fits``、``equal_weighted_post.txt`` 或 ``weighted_post.txt`` 路径。
        每一行是一组联合样本，谱形、通量和红移应保持配对。
    redshift : float or array, optional
        固定红移或逐行红移。默认取样本的红移列。
    observer_band, rest_band : pair of energies
        观测者系的能量通量或注量所在能段、静止系的目标能段。裸数为 keV。
        目标默认 1–10000 keV。请使用同一时段的入射谱形与去吸收测量值。
    duration : float, array or Quantity, optional
        观测者系时长（秒）。仅在没有 ``fluence`` 时与平均通量相乘求注量。
        不用于缩放峰值通量。
    columns : mapping, optional
        读取后验时显式指定物理量与原列名的对应关系，例如
        ``{"log10_flux": "lg10Flux__6", "photon_index": "PhoIndex__7"}``。
        若存在样本权重仍会读取。
    fixed : mapping, optional
        补入后验中缺少的参数，例如拟合时冻结的 Band 谱指数。
    cosmology : astropy.cosmology.Cosmology
        计算光度距离的宇宙学模型，默认 Planck18。
    **measurements
        省略 ``posterior`` 时用关键字直接给出 ``jw.kcorr`` 支持的谱形和测量值。
        至少提供能量注量 ``fluence``（erg/cm²）、平均通量 ``flux``、峰值通量
        ``peak_flux``（均为 erg/cm²/s）或 XSPEC 默认光子谱归一化 ``norm``。
        支持以 10 为底的 ``log10_flux`` 和 ``log10_peak_flux``。

    Returns
    -------
    EnergeticsResult
        ``samples`` 是带单位的表，保留修正系数和输入所支持的输出列。
        ``eiso`` 使用能量注量，``luminosity`` 使用平均通量，``liso`` 使用峰值通量。
        一次调用只用一套谱形，峰值谱和时间积分谱不同时请分两次调用。

    Examples
    --------
    输入一个模拟的 Band 谱和观测者系 10–1000 keV 的能量注量（erg/cm²）。

    >>> import jinwu as jw
    >>> burst = jw.energetics(
    ...     redshift=2, observer_band=(10, 1000), fluence=2e-6,
    ...     alpha=-1, beta=-2.3, epeak=150,
    ... )
    >>> print(burst.samples["epeak_rest"][0])
    450.0 keV

    ``burst.samples["eiso"]`` 带 erg 单位。``extrapolated_fraction`` 是目标能段中
    依赖观测带外外推的能量比例。输入单组值时只得到点估计，有联合抽样时再用
    ``burst.summary()`` 读取各列分位数。
    """
    if posterior is None:
        if columns is not None:
            raise ValueError("Use columns= with a posterior, or pass the measurements by name")
        unknown = measurements.keys() - _FIELDS.keys() - {"weight"}
        if unknown:
            raise ValueError(f"Unknown measurement fields: {sorted(unknown)}")
        posterior = measurements
    elif measurements:
        raise ValueError("Supply measurements directly or pass a posterior with fixed= parameters")
    data, n, selected = _draws(posterior, columns, fixed, redshift, duration)
    if "redshift" not in data:
        raise ValueError("Supply redshift or a redshift column")
    z = _redshift(data.pop("redshift"))
    duration = data.pop("duration", None)
    weight = _values(data.pop("weight", 1.0), u.one, "weight")
    weight = np.broadcast_to(weight, (n,))
    total = weight.sum()
    if np.any(weight < 0) or not 0 < total < np.inf:
        raise ValueError("Expected nonnegative weights with a positive finite sum")
    weight = weight / total

    flux = data.pop("flux", None)
    fluence = data.pop("fluence", None)
    peak_flux = data.pop("peak_flux", None)
    norm = data.pop("norm", None)
    if norm is not None and flux is not None:
        raise ValueError("Select either flux or XSPEC norm with columns")
    if all(x is None for x in (flux, fluence, peak_flux, norm)):
        raise ValueError("Supply flux, fluence, peak_flux or norm in the observer band")
    observer, rest = _band_kev(observer_band), _band_kev(rest_band)
    native_tem = _parameter_key(selected.get("e0", "")) == "tem"
    model, integral, peak = _spectrum_integral(**data, _native_tem=native_tem)
    k, fraction, measured = _correction(integral, z, observer, rest)
    energy_factor, area = _isotropic_factors(z, cosmology)
    out = QTable({"redshift": np.broadcast_to(z, (n,)), "weight": weight},
                 meta=_metadata(observer, rest, model, cosmology))
    out.meta["columns"] = selected
    out["k_correction"] = k
    out["extrapolated_fraction"] = fraction
    if peak is not None:
        out["has_peak"] = np.isfinite(peak)
        out["epeak_rest"] = peak * (1 + z) * u.keV
        out.meta["peak_probability"] = float(weight[out["has_peak"]].sum())
    if duration is not None:
        duration = _values(duration, u.s, "duration", positive=True)
        out["duration_rest"] = duration / (1 + z) * u.s
    if norm is not None:
        flux = _values(norm, _PHOTON_DENSITY, "norm", positive=True) * measured * u.keV.to(u.erg)
    if flux is not None:
        flux = _values(flux, _FLUX, "flux", positive=True)
        out["target_flux"] = flux * k * _FLUX
        out["luminosity"] = flux * k * area * u.erg / u.s
        if fluence is None and duration is not None:
            fluence = flux * duration
    if fluence is not None:
        s = _values(fluence, _FLUENCE, "fluence", positive=True)
        out["target_fluence"] = s * k * _FLUENCE
        out["eiso"] = s * k * energy_factor * u.erg
    if peak_flux is not None:
        f = _values(peak_flux, _FLUX, "peak_flux", positive=True)
        out["target_peak_flux"] = f * k * _FLUX
        out["liso"] = f * k * area * u.erg / u.s
    return EnergeticsResult(out)
