"""Build the observer-frame optical and X-ray frequency-density light curve."""

from __future__ import annotations

import json
import math
from pathlib import Path

import astropy.units as u
import numpy as np
from astropy.constants import h
from astropy.table import QTable
from scipy.optimize import minimize_scalar

from jinwu.plotting.plotstyle import SERIES_COLORS, apply_style, save_figure
from jinwu.time import Time
from jinwu.utils.provenance import jsonable

# Convert an energy density per keV to a frequency density per Hz.
_PER_KEV_TO_UJY = (h * u.erg / (u.keV * u.cm**2 * u.s)).to_value(u.uJy)
_FIXED_SHAPE_BOUNDS = "scaled flux bounds with fixed spectral shape"
_CONDITIONAL_UPPER_BOUND = "original conditional upper bound"


def _band_integral(gamma, lo, hi):
    exponent = 2.0 - gamma
    log_ratio = math.log(hi / lo)
    if abs(exponent) < 1e-12:
        return log_ratio
    return lo**exponent * math.expm1(exponent * log_ratio) / exponent


def one_kev_flux_density(interval, fit, group, flux, *, gamma=None, assumed_shape=None):
    """Derive observer-frame, unabsorbed 1 keV Fnu in microjanskys.

    Analytic power-law fits use the rectangle of available marginal profile
    bounds. Other variable-shape models keep their central estimates because
    marginal amplitude errors alone omit the shape dependence. Only the
    fixed-shape interval and conditional upper bound retain input confidence.
    """
    missing = {"fnu_uJy": None, "status": "pending", "reason": "No usable unabsorbed spectrum"}
    band = interval.get("flux_band_keV")
    if not flux or not band or interval.get("flux_kind") != "unabsorbed" or interval.get("flux_frame") != "observer":
        return missing
    lo, hi = map(float, band)
    if not (0 < lo < hi < math.inf) or not 0 < flux["value"] < math.inf:
        return missing

    value = flux["value"]
    assumed_shape = assumed_shape or {}
    assumed_gamma = assumed_shape.get("photon_index") if flux["upper_limit"] else None
    flux_errors = flux.get("error_minus"), flux.get("error_plus")
    error_minus = error_plus = uncertainty = None
    evaluation_bin = None
    parameters = {key.lower(): param for key, param in (group.get("parameters") or fit.get("parameters") or {}).items()}
    shape_fixed = False

    if assumed_gamma is not None or gamma is not None:
        index = float(assumed_gamma) if assumed_gamma is not None else gamma.get("best_fit")
        if index is None or not math.isfinite(index):
            return missing
        def convert(amplitude, photon_index):
            return amplitude * _PER_KEV_TO_UJY / _band_integral(photon_index, lo, hi)

        density = convert(value, index)
        method = "analytic power law"
        shape_fixed = assumed_gamma is not None or gamma.get("status") == "fixed"
        if not shape_fixed and not flux["upper_limit"] and all(e is not None for e in flux_errors):
            gm, gp = gamma.get("error_minus"), gamma.get("error_plus")
            if (gm is not None and gp is not None and value > flux_errors[0]
                    and gamma.get("confidence") == flux.get("confidence")):
                left, right = index - gm, index + gp
                minimum = min(convert(1.0, left), convert(1.0, right))
                maximum = max(convert(1.0, left), convert(1.0, right), convert(1.0, index))
                # The inverse band integral is log-concave in photon index.
                if right > left:
                    peak = minimize_scalar(lambda test: -convert(1.0, test), bounds=(left, right),
                                           method="bounded", options={"xatol": 1e-12})
                    if peak.success:
                        maximum = max(maximum, -peak.fun)
                error_minus = max(0.0, density - (value - flux_errors[0]) * minimum)
                error_plus = max(0.0, (value + flux_errors[1]) * maximum - density)
                uncertainty = "envelope over marginal flux and photon-index profile bounds"
    elif fit.get("model_family") == "bknpower" or "bknpower.breake" in parameters:
        names = ("bknpower.phoindx1", "bknpower.breake", "bknpower.phoindx2")
        if any(name not in parameters for name in names):
            return missing
        g1, eb, g2 = (float(parameters[name]["value"]) for name in names)
        if eb <= 0 or not all(math.isfinite(x) for x in (g1, eb, g2)):
            return missing
        normalization = eb ** (g2 - g1)
        integral = (_band_integral(g1, lo, min(eb, hi)) if eb > lo else 0.0)
        integral += normalization * (_band_integral(g2, max(eb, lo), hi) if eb < hi else 0.0)
        density = value * _PER_KEV_TO_UJY * (1.0 if eb >= 1.0 else normalization) / integral
        method = "analytic broken power law"
        shape_fixed = all(parameters[key].get("frozen") for key in names)
    else:
        data = (group.get("fnu_1keV") if group else fit.get("fnu_1keV")) or {}
        density = data.get("fnu_uJy")
        if density is None:
            return {**missing, "reason": data.get("reason") or missing["reason"]}
        method = data["method"]
        evaluation_bin = data.get("bin_keV")

    if not math.isfinite(density) or density <= 0:
        return missing
    if shape_fixed and not flux["upper_limit"] and all(e is not None for e in flux_errors):
        error_minus, error_plus = (e * density / value for e in flux_errors)
        uncertainty = _FIXED_SHAPE_BOUNDS
    elif flux["upper_limit"] and shape_fixed:
        uncertainty = _CONDITIONAL_UPPER_BOUND

    return {
        "fnu_uJy": float(density), "fnu_error_minus_uJy": error_minus, "fnu_error_plus_uJy": error_plus,
        "status": "ok" if lo <= 1.0 <= hi else "outside_normalization_band", "method": method,
        "confidence": (flux.get("confidence")
                       if uncertainty in {_FIXED_SHAPE_BOUNDS, _CONDITIONAL_UPPER_BOUND} else None),
        "uncertainty_method": uncertainty,
        "energy_keV": 1.0, "evaluation_bin_keV": evaluation_bin,
    }


def _xray_row(row, anchor):
    density = row.get("fnu_1keV") or {}
    flux = row.get("flux") or {}
    gamma = row.get("gamma") or {}
    # Older evolution files copied marginal energy-flux confidence even when
    # the Fnu errors were an envelope or absent. Normalize on redraw as well.
    preserves_level = density.get("uncertainty_method") in {_FIXED_SHAPE_BOUNDS, _CONDITIONAL_UPPER_BOUND}
    shift = 0.0
    if anchor and row.get("t0_utc"):
        shift = float((Time(row["t0_utc"], scale="utc") - Time(anchor, scale="utc")).to_value(u.s))
    return {
        **density,
        "time_s": row["t_center"] + shift, "time_start_s": row["t_start"] + shift,
        "time_stop_s": row["t_stop"] + shift,
        "band": "1 keV", "instrument": row["instrument"], "telescope": "Einstein Probe",
        "obsid": row.get("obsid"), "segment": row.get("segment"), "model": row.get("model"),
        "frequency_Hz": (1 * u.keV / h).to_value(u.Hz),
        "absorption_state": "unabsorbed", "is_upper_limit": flux.get("upper_limit", False),
        "confidence": density.get("confidence") if preserves_level else None,
        "status": density.get("status", "pending"),
        "provenance": {**(row.get("provenance") or {}), "original_t0_utc": row.get("t0_utc"),
                       "fit_status": row.get("source_status"), "limit_shape": row.get("assumed_limit_shape"),
                       "input_flux_confidence": flux.get("confidence"),
                       "input_photon_index_confidence": gamma.get("confidence")},
    }


def _write_density_table(rows, path, anchor, anchor_source, *, active_counterpart=None):
    units = dict(time_s=u.s, time_start_s=u.s, time_stop_s=u.s, frequency_Hz=u.Hz,
                 energy_keV=u.keV, exposure_s=u.s, fnu_uJy=u.uJy,
                 fnu_error_minus_uJy=u.uJy, fnu_error_plus_uJy=u.uJy)
    columns = ("time_s", "time_start_s", "time_stop_s", "fnu_uJy", "fnu_error_minus_uJy",
               "fnu_error_plus_uJy", "frequency_Hz", "is_upper_limit", "confidence",
               "instrument", "band", "counterpart_id", "status", "provenance")
    # Keep the scalar table easy to use in notebooks. Nested fit metadata is
    # retained in JSON cells, including links to the spectrum and source notice.
    def cell(value):
        return json.dumps(jsonable(value), ensure_ascii=False, sort_keys=True) if isinstance(value, (dict, list, tuple)) else value

    extra = sorted({key for row in rows for key in row} - set(columns))
    table = QTable(masked=True)
    for key in (*columns, *extra):
        values = [cell(row.get(key)) for row in rows]
        present = [value for value in values if value is not None]
        if key in units:
            table[key] = np.ma.array([value if value is not None else np.nan for value in values],
                                     mask=[value is None for value in values], dtype=float)
            table[key].unit = units[key]
        elif present:
            filler = False if isinstance(present[0], bool) else 0 if isinstance(present[0], (int, float)) else ""
            array = [value if value is not None else filler for value in values]
            table[key] = np.ma.array(array, mask=[value is None for value in values])
        elif key in columns:
            dtype = bool if key == "is_upper_limit" else float if key == "confidence" else "U1"
            table[key] = np.ma.masked_all(len(values), dtype=dtype)
    table.meta.update(t0_utc=anchor, t0_source=anchor_source, time_frame="observer", xray_energy_keV=1.0,
                      xray_absorption_state="unabsorbed")
    if active_counterpart:
        table.meta["active_counterpart_id"] = active_counterpart
    table.write(path, format="ascii.ecsv", overwrite=True)


def _plot_density(rows, path, title, *, active_counterpart=None):
    import matplotlib.pyplot as plt

    apply_style()
    fig, ax = plt.subplots(figsize=(8.7, 5.2))
    try:
        series = {}
        plotted = []
        optical_styles = 0
        for row in rows:
            value, time = row.get("fnu_uJy"), row.get("time_s")
            if value is None or time is None or not math.isfinite(value) or value <= 0:
                continue
            if row["instrument"] in {"WXT", "FXT"} and row.get("energy_keV") == 1.0:
                label = f"{row['instrument']} · 1 keV, unabsorbed"
                marker, color = ("s", SERIES_COLORS[1]) if row["instrument"] == "FXT" else ("o", SERIES_COLORS[0])
            else:
                label = str(row.get("filter_id") or row["band"])
                if active_counterpart and row.get("counterpart_id") is None:
                    label += " · counterpart unassigned"
                extinction = row.get("galactic_extinction_status")
                if extinction in {"corrected", "corrected_here"}:
                    label += " · dereddened"
                palette = SERIES_COLORS[2:]
                color = palette[optical_styles % len(palette)]
                marker = ("D", "p", "h", "X", "^")[optical_styles // len(palette) % 5]
                optical_styles += int(label not in series)
            color, display, marker = series.get(label, (color, label, marker))
            series[label] = (color, None, marker)
            start, stop = row.get("time_start_s"), row.get("time_stop_s")
            xerr = [[time - start], [stop - time]] if start is not None and stop is not None and start <= time <= stop else None
            lower, upper = row.get("fnu_error_minus_uJy"), row.get("fnu_error_plus_uJy")
            uplim = row.get("is_upper_limit", False)
            yerr = 0.23 * value if uplim else [[lower], [upper]] if lower is not None and upper is not None else None
            ax.errorbar(time, value, xerr=xerr, yerr=yerr, uplims=uplim, fmt=marker, ms=4,
                        color=color, capsize=2, label=display)
            plotted.append(start if start is not None else time)
        if plotted:
            ax.set_xscale("log" if min(plotted) > 0 else "symlog", **({"linthresh": 1} if min(plotted) <= 0 else {}))
            ax.set_yscale("log")
            if len(series) > 5:
                ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), frameon=False,
                          ncols=3, fontsize=8.5, columnspacing=1.2)
            else:
                ax.legend(frameon=False)
        else:
            ax.text(0.5, 0.5, "Flux density pending", ha="center", va="center", transform=ax.transAxes)
        ax.set(title=title, xlabel="Observer time since T0 (s)", ylabel=r"Flux density $F_\nu$ (µJy)")
        ax.grid(alpha=0.2)
        fig.tight_layout()
        return save_figure(fig, path)["png"]
    finally:
        plt.close(fig)


def save_flux_density(output, target, evolution, optical=(), *, correct_galactic_extinction=False,
                      xray_rows=None, active_counterpart=None):
    """Save the Fnu PNG and ECSV from an evolution report or in-memory rows."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    evolution = evolution or {}
    if xray_rows is None:
        table_path = evolution.get("table")
        xray_rows = json.loads(Path(table_path).read_text(encoding="utf-8")) if table_path else ()
    else:
        xray_rows = tuple(xray_rows)
    row_anchor = next((row["t0_utc"] for row in xray_rows if row.get("t0_utc")), None)
    anchor = target.get("trigger_time_utc") or evolution.get("t0_utc") or row_anchor
    anchor_source = "target_trigger" if target.get("trigger_time_utc") else "evolution"
    if anchor is None and optical:
        first = Time(min(item.time for item in optical), copy=True).utc
        first.precision = 9
        anchor, anchor_source = first.utc.isot, "earliest_optical_observation"
    rows = [_xray_row(row, anchor) for row in xray_rows if row.get("source_status") != "T100_calibration_support"]
    rows.extend(item.to_flux_row(anchor, correct_galactic_extinction=correct_galactic_extinction) for item in optical)
    rows.sort(key=lambda row: (row.get("time_s") is None, row.get("time_s") or 0, row.get("instrument") or "",
                               row.get("band") or "", row.get("obsid") or "", row.get("segment") or ""))
    table = output / "flux_density.ecsv"
    _write_density_table(rows, table, anchor, anchor_source if anchor else None,
                         active_counterpart=active_counterpart)
    plot = _plot_density(rows, output / "flux_density.png", target["name"], active_counterpart=active_counterpart)
    available = sum(1 for row in rows if row.get("fnu_uJy") is not None and row["fnu_uJy"] > 0)
    return {"table": str(table), "plot": str(plot), "rows": len(rows), "available_rows": available,
            "status": "completed" if available else "pending", "t0_utc": anchor}
