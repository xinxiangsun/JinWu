"""Readable XSPEC results from saved mappings. No PyXspec session or I/O."""

from __future__ import annotations

from collections.abc import Mapping
from math import isfinite
from typing import Any

from .values import _fit_errors, format_fit_statistic, format_flux, format_parameter


def _fit_point(fit):
    """Resolve a BXA maximum-likelihood point without substituting marginal quantiles."""
    point = fit.get("best_fit")
    if not isinstance(point, Mapping):
        return fit
    bxa = point.get("bxa") or {k: fit.get(k) for k in ("sampler", "logz", "logzerr")}
    return {**fit, **point, "bxa": bxa}


def _profile_errors_available(fit):
    settings = fit.get("xspec_settings") or {}
    return (
        not fit.get("bxa")
        and settings.get("calculate_errors") is not False
        and settings.get("profile_errors_succeeded") is not False
        and not any("error calculation failed" in str(w).lower() for w in fit.get("warnings") or ())
    )


def _interval(record, fit):
    """Accept only validated two-sided distances, never hard limits or stale errors."""
    return _fit_errors(record, strict=False) if _profile_errors_available(fit) else None


def _ordered_parameters(fit):
    """Retain XSPEC component order across alphabetically sorted JSON round trips."""
    items = (fit.get("parameters") or {}).items()
    return sorted(items, key=lambda item: (item[1].get("index") or 0, item[0].lower()))


def _parameter_text(name, parameter, fit):
    value = parameter.get("value")
    if value is None or not isfinite(value):
        return f"{name}: unavailable"
    errors = _interval(parameter, fit)
    text = f"{name}: " + format_parameter(None, value, errors, digits=6, error_digits=4)
    if link := parameter.get("link"):
        return f"{text} (linked to {link})"
    if parameter.get("frozen"):
        return text + " (fixed)"
    if fit.get("bxa"):
        return text
    if errors is not None:
        return text + " (profile interval)"
    status = parameter.get("error_status")
    if not _profile_errors_available(fit):
        status = "uncomputed"
    if status in (None, "ok"):
        status = "unavailable"
    reasons = parameter.get("error_reasons") or []
    return f"{text} (profile error {status}" + (": " + ", ".join(reasons) if reasons else "") + ")"


def _flux_lines(fit):
    for field, title in (("flux_abs", "Absorbed"), ("flux_unabs", "Unabsorbed")):
        record = fit.get(field) or {}
        band = record.get("energy_range_keV")
        label = f" ({band[0]:g}-{band[1]:g} keV)" if band else ""
        if record.get("erg_cm2_s") is not None and isfinite(record["erg_cm2_s"]):
            errors = _interval(record, fit)
            text = format_flux(record["erg_cm2_s"], errors, digits=5, frame=record.get("frame"))
            if record.get("error_status") == "fixed":
                text += " (fixed)"
            elif not fit.get("bxa") and record.get("error_status") and errors is None:
                text += " (interval unavailable)"
            yield f"{title} Flux{label}: {text}"
        if record.get("photons_cm2_s") is not None:
            yield f"{title} Photon Flux{label}: {record['photons_cm2_s']:.4e} photons/cm²/s"


def render_xspec_summary(result: Mapping[str, Any]) -> str:
    """Render the plain-text fit summary from a JinWu XSPEC result.

    Use linear erg cm^-2 s^-1 fluxes in their own recorded bands and
    profile-error distances in each parameter's native units. Report the
    effective statistic separately from the command requested in XSPEC.
    The input mapping and any previous text field are left untouched.
    """
    result = _fit_point(result)
    lines = [f"Model: {result.get('model', 'N/A')}"]
    settings = result.get("xspec_settings") or {}
    if bxa := result.get("bxa"):
        lines.append(f"BXA maximum-likelihood point (sampler: {bxa.get('sampler') or 'unspecified'})")
        if bxa.get("logz") is not None:
            lines.append(format_parameter("logZ", bxa["logz"], bxa.get("logzerr"), digits=6))
    elif settings.get("calculate_errors") is False:
        lines.append("Profile errors: disabled")
    elif not _profile_errors_available(result):
        lines.append("Profile errors: failed")
    elif settings.get("profile_error_label"):
        lines.append(f"Profile errors: {settings['profile_error_label']}")
    if len(result.get("per_group") or ()) > 1:
        lines.append("Reference group (individual spectra and groups below):")
    for name, parameter in _ordered_parameters(result):
        lines.append(_parameter_text(name, parameter, result))
    lines.extend(_flux_lines(result))
    rate = result.get("rate") or {}
    if rate.get("value") is not None and isfinite(rate["value"]):
        error = rate.get("error")
        if error is not None and (not isfinite(error) or error < 0):
            lines.append(f"Rate: {rate['value']:.5g} cts/s (invalid uncertainty)")
        else:
            lines.append("Rate: " + format_parameter(None, rate["value"], error, digits=5) + " cts/s")
    conversion = result.get("conversion") or {}
    if conversion.get("exposure_s") is not None:
        lines.append(f"Exposure: {conversion['exposure_s']:.1f} s")
    if conversion.get("erg_per_count") is not None:
        lines.append(f"Conversion factor: {conversion['erg_per_count']:.4e} erg/cm²/s per cts/s")
    if conversion.get("counts") is not None:
        lines.append(f"Rate × exposure: {conversion['counts']:.4g} counts")
    stats = result.get("statistics") or {}
    requested = stats.get("method")
    effective = result.get("effective_statistic") or requested
    if effective and stats.get("value") is not None and isfinite(stats["value"]):
        stat = format_fit_statistic(effective, stats["value"], stats.get("dof"), digits=6)
        if requested and effective != requested:
            stat += f" (XSPEC setting: {requested})"
        if result.get("effective_statistic_verified") is False:
            stat += " (unverified, check background)"
        lines.append(stat)
    probability = stats.get("null_hypothesis_probability")
    if probability is not None:
        lines.append(f"XSPEC null hypothesis probability: {probability:.5g}")
    return "\n".join(lines)


def render_xspec_report(
    result: Mapping[str, Any],
    *,
    prepared_inputs=None,
    data_groups=None,
    per_group=None,
    show_text="",
    error_command=None,
    error_text="",
    warnings_list=None,
) -> str:
    """Rebuild a full text report, optionally including live XSPEC transcripts.

    The result may be a saved fit JSON mapping. Explicit inputs, groups and
    warnings override their saved counterparts. Transcripts are included only
    when supplied. The function returns text and never runs XSPEC.
    """
    result = _fit_point(result)
    prepared_inputs = result.get("input_files") if prepared_inputs is None else prepared_inputs
    data_groups = result.get("data_groups") if data_groups is None else data_groups
    per_group = result.get("per_group") if per_group is None else per_group
    warnings_list = result.get("warnings") if warnings_list is None else warnings_list
    error_command = error_command or (result.get("xspec_settings") or {}).get("error_command")
    lines = ["[prepared_inputs]"]
    for index, item in enumerate(prepared_inputs or (), start=1):
        lines.append(f"Spectrum {index}")
        lines.extend(f"{key}: {value}" for key, value in item.items())
    if data_groups:
        lines.extend(["", "[data_groups]"])
        for group in data_groups:
            lines.append(f"Group {group['group_index']}")
            for key in ("instrument", "energy_range", "spectrum_indices", "spectrum_keys"):
                lines.append(f"{key}: {group.get(key)}")
    if per_group:
        lines.extend(["", "[per_group]"])
        for group in per_group:
            lines.append(f"Group {group['group_index']}")
            for key in ("instrument", "energy_range", "flux_abs", "flux_unabs", "cflux", "member_spectra"):
                lines.append(f"{key}: {group.get(key)}")
            if len(per_group) > 1:
                for name, parameter in _ordered_parameters(group):
                    lines.append(_parameter_text(name, parameter, result))
    lines.extend(["", "[fit_summary]", render_xspec_summary(result)])
    if result.get("cflux_extrapolated_spectra"):
        lines.append(f"cflux extrapolated beyond noticed band: {result['cflux_extrapolated_spectra']}")
    statistics = (result.get("statistics") or {}).get("per_spectrum")
    if statistics:
        lines.extend(["", "[statistics_per_spectrum]"])
        lines.extend(f"{key} {row}" for key, row in statistics.items())
    if result.get("model_energy_grid") is not None:
        lines.extend(["", "[model_energy_grid]", str(result["model_energy_grid"])])
    if error_command:
        lines.extend(["", "[xspec.Fit.error]", f"command: {error_command}", error_text])
    if show_text:
        lines.extend(["", "[xspec.AllModels.show / xspec.Fit.show]", show_text])
    if warnings_list:
        lines.extend(["", "[warnings]", *warnings_list])
    return "\n".join(lines)
