"""Model-derived fluxes, fixed-shape quicklook products and their presentation."""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
from typing import Any, Mapping, Sequence, TYPE_CHECKING

import astropy.units as u
from astropy.table import Table
import numpy as np

from jinwu.spectral.parameters import _fit_point, _parameter, _validate_energy_band
from jinwu.utils.provenance import write_json

if TYPE_CHECKING:
    from .lightcurve import NetLightcurve

__all__ = [
    "FluxCurveResult", "FluxPoint", "flux_point_from_fit", "build_flux_curve",
    "build_quicklook_flux_curve", "passes_detection_threshold", "plot_flux_points", "save_flux_curve",
]


@dataclass(frozen=True, slots=True)
class FluxPoint:
    """One flux measurement. A detection flag requires a positive test.

    Missing significance leaves the test unevaluated. A fitted value below
    threshold is still a measurement. Only explicitly computed upper bounds
    should set is_upper_limit. None retains the legacy plotting convention.
    """

    label: str
    start: float
    stop: float
    time: float
    time_error: float
    flux: float
    error_low: float | None
    error_high: float | None
    energy_min_keV: float
    energy_max_keV: float
    kind: str
    is_detection: bool
    significance: float | None = None
    model: str | None = None
    model_key: str | None = None
    model_expression: str | None = None
    is_upper_limit: bool | None = None
    detection_sigma: float | None = None
    significance_method: str | None = None


@dataclass(frozen=True, slots=True)
class FluxCurveResult:
    """Science and fixed-shape quicklook flux points."""

    science_points: tuple[FluxPoint, ...]
    aggregate_points: tuple[FluxPoint, ...] = ()
    quicklook_points: tuple[FluxPoint, ...] = ()
    status: str = "ok"
    count_band_keV: tuple[float, float] | None = None


def plot_flux_points(
    points: Sequence[FluxPoint],
    *,
    ax=None,
    fmt: str | None = None,
    upper_limits: bool = False,
    **artist_kwargs: Any,
):
    """Draw one series of model-derived fluxes on an existing or new axis.

    Times and horizontal errors are in seconds. Flux and asymmetric error
    magnitudes are in erg cm^-2 s^-1. With `upper_limits=True`, the caller
    supplies explicit bounds and the arrows indicate their direction.
    Axis scales and labels belong to the figure that composes the series.
    """
    from matplotlib import pyplot as plt
    from jinwu.plotting.plotstyle import apply_style, fit_panel_aspect, get_style, resolve_layout

    apply_style()
    standalone = ax is None
    if standalone:
        _, ax = plt.subplots(**resolve_layout()["figure_kwargs"])
    if points:
        time = [p.time for p in points]
        flux = [p.flux for p in points]
        xerr = [p.time_error for p in points]
        errors = [(p.error_low, p.error_high) for p in points]
        yerr = None
        if upper_limits:
            yerr = np.asarray(flux) * 0.25
        elif any(lo is not None or hi is not None for lo, hi in errors):
            yerr = np.asarray(errors, dtype=float).T
        if fmt is None:
            fmt = "o"
            if "color" not in artist_kwargs and "c" not in artist_kwargs:
                artist_kwargs["color"] = get_style()["palette"]["data"]
        ax.errorbar(time, flux, xerr=xerr, yerr=yerr, uplims=upper_limits, fmt=fmt, **artist_kwargs)
    if standalone:
        fit_panel_aspect(ax)
    return ax


def passes_detection_threshold(significance: float | None, detection_sigma: float) -> bool:
    """Require a finite signed local significance above a positive threshold in sigma.

    False means a detection has not been established. Retain a missing
    significance as None to distinguish an unevaluated test from a weak signal.
    """
    if not math.isfinite(detection_sigma) or detection_sigma <= 0:
        raise ValueError("detection_sigma must be finite and positive")
    return bool(significance is not None and math.isfinite(significance) and significance > detection_sigma)


def flux_point_from_fit(
    label: str,
    fit: Mapping[str, Any],
    start: float,
    stop: float,
    *,
    kind: str,
    energy_range_keV: tuple[float, float],
    significance: float | None = None,
    detection_sigma: float = 3.0,
    significance_method: str | None = None,
) -> FluxPoint:
    """Make a cflux measurement in erg cm⁻² s⁻¹ for an interval in seconds.

    Read the fitted point (including BXA best_fit), checking any recorded
    observer-frame band against the requested keV limits. A finite signed
    local significance must exceed detection_sigma to flag a detection.
    """
    fit = _fit_point(fit)
    parameters = fit.get("parameters") or {}
    cflux = _parameter(parameters, "cflux.lg10flux")
    if cflux is None:
        raise ValueError(f"Fit {label} does not contain cflux.lg10Flux")
    band = _validate_energy_band(energy_range_keV)
    limits = [_parameter(parameters, "cflux." + name) for name in ("Emin", "Emax")]
    unabsorbed = fit.get("flux_unabs") or {}
    if unabsorbed.get("frame", "observer") != "observer":
        raise ValueError(f"Fit {label} requires an observer-frame cflux measurement")
    recorded = [unabsorbed.get("energy_range_keV"), fit.get("flux_band_keV")]
    if any(p is not None for p in limits):
        if any(not p or p.get("value") is None for p in limits):
            raise ValueError(f"Fit {label} has incomplete cflux band limits")
        recorded.append([p["value"] for p in limits])
    for actual in recorded:
        if actual is not None and not np.allclose(_validate_energy_band(actual), band, rtol=0, atol=1e-10):
            raise ValueError(f"Fit {label} has flux band {actual}, expected {band} keV")
    if significance is not None:
        significance = float(significance)
        if not math.isfinite(significance):
            significance = None
    lg_flux = float(cflux["value"])
    if not math.isfinite(lg_flux):
        raise ValueError(f"Fit {label} has a non-finite cflux.lg10Flux")
    flux = 10.0**lg_flux
    error_low = cflux.get("error_lo")
    error_high = cflux.get("error_hi")
    lo = flux - 10.0 ** (lg_flux - float(error_low)) if error_low is not None else None
    hi = 10.0 ** (lg_flux + float(error_high)) - flux if error_high is not None else None
    return FluxPoint(
        label=label,
        start=float(start),
        stop=float(stop),
        time=0.5 * (float(start) + float(stop)),
        time_error=0.5 * (float(stop) - float(start)),
        flux=flux,
        error_low=lo,
        error_high=hi,
        energy_min_keV=band[0],
        energy_max_keV=band[1],
        kind=kind,
        is_detection=passes_detection_threshold(significance, detection_sigma),
        significance=significance,
        is_upper_limit=False,
        detection_sigma=detection_sigma,
        significance_method=significance_method if significance is not None else None,
        model=str(fit.get("model")) if fit.get("model") is not None else None,
        model_key=str(fit.get("model_key")) if fit.get("model_key") is not None else None,
        model_expression=(
            str(fit.get("model")) if fit.get("model") is not None else None
        ),
    )


def build_flux_curve(
    fits: Mapping[str, Mapping[str, Any]],
    segments: Sequence[Mapping[str, Any]],
    duration: Mapping[str, Any],
    *,
    energy_range_keV: tuple[float, float],
    include_t90_aggregate: bool = True,
    t90_significance: float | None = None,
    detection_sigma: float = 3.0,
    significance_method: str | None = None,
) -> FluxCurveResult:
    """Construct flux measurements from cflux fits and independent significance inputs.

    Segment and T90 significances are signed, in sigma. The local detection
    threshold does not affect the decision to fit a spectrum.
    """

    science = []
    for segment in segments:
        label = f"bb{int(segment['index']):03d}"
        if label not in fits:
            continue
        science.append(
            flux_point_from_fit(
                label, fits[label], float(segment["start"]), float(segment["stop"]),
                kind="time_resolved", energy_range_keV=energy_range_keV,
                significance=segment.get("significance"), detection_sigma=detection_sigma,
                significance_method=significance_method,
            )
        )
    aggregate = []
    if include_t90_aggregate and "t90" in fits:
        aggregate.append(
            flux_point_from_fit(
                "t90", fits["t90"], float(duration["t90_tstart"]),
                float(duration["t90_tstop"]), kind="aggregate",
                energy_range_keV=energy_range_keV, significance=t90_significance,
                detection_sigma=detection_sigma, significance_method=significance_method,
            )
        )
    status = "ok" if science else "insufficient_time_resolution"
    return FluxCurveResult(tuple(science), tuple(aggregate), status=status)


def build_quicklook_flux_curve(
    curve: NetLightcurve,
    *,
    t90_flux: float,
    t90_start: float,
    t90_stop: float,
    energy_range_keV: tuple[float, float],
    model_key: str | None = None,
    model_expression: str | None = None,
    detection_sigma: float = 3.0,
) -> tuple[FluxPoint, ...]:
    """Apply a fixed T90 spectral conversion while retaining signed bins.

    The quicklook significance is a rate/error ratio, not an ON/OFF test.
    """

    centers = curve.time + curve.timezero
    bin_start = centers - 0.5 * curve.bin_width
    bin_stop = centers + 0.5 * curve.bin_width
    overlap = np.maximum(
        0.0,
        np.minimum(bin_stop, float(t90_stop))
        - np.maximum(bin_start, float(t90_start)),
    )
    mask = overlap > 0
    weights = overlap[mask] * curve.fractional_exposure[mask]
    if not np.any(mask) or np.sum(weights) <= 0:
        raise ValueError("T90 does not overlap the quicklook light curve")
    t90_rate = float(np.sum(curve.net_rate[mask] * weights) / np.sum(weights))
    if not math.isfinite(t90_rate) or t90_rate <= 0:
        raise ValueError("T90 net rate must be positive for count-to-flux conversion")
    factor = float(t90_flux) / t90_rate
    points = []
    for index, (center, start, stop, rate, error) in enumerate(
        zip(centers, bin_start, bin_stop, curve.net_rate, curve.net_error)
    ):
        flux = float(rate * factor)
        sigma = float(abs(error * factor))
        snr = flux / sigma if sigma > 0 and math.isfinite(flux) and math.isfinite(sigma) else None
        points.append(
            FluxPoint(
                label=f"quicklook{index:05d}", start=float(start), stop=float(stop),
                time=float(center), time_error=float(0.5 * (stop - start)),
                flux=flux, error_low=sigma, error_high=sigma,
                energy_min_keV=float(energy_range_keV[0]),
                energy_max_keV=float(energy_range_keV[1]), kind="fixed_shape_quicklook",
                is_detection=passes_detection_threshold(snr, detection_sigma),
                significance=snr, significance_method="rate_over_error",
                detection_sigma=detection_sigma, is_upper_limit=False,
                model_key=model_key,
                model_expression=model_expression,
                model=model_expression,
            )
        )
    return tuple(points)


def save_flux_curve(
    result: FluxCurveResult,
    output_base: str | Path,
    *,
    formats: Sequence[str] = ("png", "svg"),
    dpi: int = 300,
    title: str = "Flux curve",
    figsize: tuple[float, float] | None = None,
    xlabel: str = "Mission time [s]",
    ylabel: str = "Unabsorbed flux\n[erg cm$^{-2}$ s$^{-1}$]",
    xlog: bool = False,
    upper_limits: bool = False,
    single_panel_without_quicklook: bool = False,
) -> dict[str, Path]:
    """Save machine-readable points and science/quicklook plots.

    ``figsize`` overrides the standard single or equal-height stacked canvas.
    ``upper_limits`` draws explicit limits as arrows. For older points with
    no limit flag it retains the non-detection convention. Open symbols
    indicate measurements without an established detection. The quicklook
    panel is omitted only when ``single_panel_without_quicklook`` is true and
    there are no quicklook points. ``xlabel``/``ylabel`` and ``xlog`` control
    the axis labels and logarithmic time axis.
    """

    import matplotlib.pyplot as plt

    base = Path(output_base)
    base.parent.mkdir(parents=True, exist_ok=True)
    points = result.science_points + result.aggregate_points + result.quicklook_points
    table = Table(
        {
            "label": [point.label for point in points],
            "start": [point.start for point in points],
            "stop": [point.stop for point in points],
            "time": [point.time for point in points],
            "time_error": [point.time_error for point in points],
            "flux": [point.flux for point in points],
            "error_low": [
                np.nan if point.error_low is None else point.error_low for point in points
            ],
            "error_high": [
                np.nan if point.error_high is None else point.error_high for point in points
            ],
            "energy_min_keV": [point.energy_min_keV for point in points],
            "energy_max_keV": [point.energy_max_keV for point in points],
            "kind": [point.kind for point in points],
            "is_detection": [point.is_detection for point in points],
            "is_upper_limit": [point.is_upper_limit for point in points],
            "significance": [p.significance if p.significance is not None else np.nan for p in points],
            "significance_method": [p.significance_method for p in points],
            "detection_sigma": [p.detection_sigma if p.detection_sigma is not None else np.nan for p in points],
            "model_key": [point.model_key for point in points],
            "model_expression": [point.model_expression for point in points],
        }
    )
    if result.count_band_keV is not None:
        lo, hi = result.count_band_keV
        table["count_energy_min_keV"] = np.full(len(points), lo) * u.keV
        table["count_energy_max_keV"] = np.full(len(points), hi) * u.keV
    for name in ("start", "stop", "time", "time_error"):
        table[name].unit = u.s
    for name in ("flux", "error_low", "error_high"):
        table[name].unit = u.erg / (u.cm**2 * u.s)
    table["energy_min_keV"].unit = u.keV
    table["energy_max_keV"].unit = u.keV
    ecsv = base.with_suffix(".ecsv")
    csv = base.with_suffix(".csv")
    manifest = base.with_suffix(".json")
    table.write(ecsv, format="ascii.ecsv", overwrite=True)
    table.write(csv, format="ascii.csv", overwrite=True)
    write_json(manifest, result)
    outputs = {"ecsv": ecsv, "csv": csv, "manifest": manifest}
    if not formats:
        return outputs

    from jinwu.plotting.plotstyle import (
        apply_style, fit_panel_aspect, get_style, resolve_layout, save_figure, set_plot_title,
    )

    apply_style()
    palette = get_style()["palette"]
    quick = result.quicklook_points
    stacked = bool(quick) or not single_panel_without_quicklook
    layout = resolve_layout(
        "stack" if stacked else "single", nrows=2 if stacked else 1,
        figsize=figsize, fallback=(10, 8),
    )
    if stacked:
        fig, (science_ax, quicklook_ax) = plt.subplots(
            2, 1, sharex=True, **layout["figure_kwargs"], gridspec_kw=layout["gridspec_kw"],
        )
    else:
        fig, science_ax = plt.subplots(**layout["figure_kwargs"])
        quicklook_ax = None
    science = result.science_points or result.aggregate_points
    measurements, weak, untested, limits = [], [], [], []
    for point in science:
        limit = point.is_upper_limit if point.is_upper_limit is not None else not point.is_detection
        if upper_limits and limit:
            limits.append(point)
        elif not point.is_detection and point.is_upper_limit is False:
            (weak if point.significance is not None else untested).append(point)
        else:
            measurements.append(point)
    plot_flux_points(measurements, ax=science_ax)
    if weak or untested:
        plot_flux_points(weak, ax=science_ax, mfc="none", label="Below detection threshold")
        plot_flux_points(untested, ax=science_ax, fmt="s", mfc="none", color=palette["data"],
                         label="Detection not assessed")
        science_ax.legend(loc="best")
    if limits:
        plot_flux_points(limits, ax=science_ax, fmt="v", upper_limits=True, color=palette["data"])
    if science:
        science_ax.set_yscale("log")
        if xlog:
            science_ax.set_xscale("log")
    science_ax.set_ylabel(ylabel)
    if quicklook_ax is not None:
        if quick:
            plot_flux_points(quick, ax=quicklook_ax, fmt=".", color=palette["background"])
            quicklook_ax.axhline(0.0, color=palette["reference"], linestyle="--")
        quicklook_ax.set_ylabel("Fixed-shape quicklook flux")
        quicklook_ax.set_xlabel(xlabel)
    else:
        science_ax.set_xlabel(xlabel)
    set_plot_title(fig, title)
    fit_panel_aspect(science_ax, figsize=figsize)
    plot_outputs = save_figure(fig, base, formats=formats, dpi=dpi, **layout["savefig_kwargs"])
    outputs.update({f"plot_{extension}": path for extension, path in plot_outputs.items()})
    plt.close(fig)
    return outputs
