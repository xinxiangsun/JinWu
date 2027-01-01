"""Spectral bands and parameter values shared by fitting, products and reports."""
from __future__ import annotations

import math
from typing import Any, Mapping


def _validate_energy_band(band: tuple[float, float]) -> tuple[float, float]:
    emin, emax = (float(value) for value in band)
    if not (math.isfinite(emin) and math.isfinite(emax) and 0 < emin < emax):
        raise ValueError("energy_band must be finite, positive and increasing")
    return emin, emax


def _requested_fit_band(options: Mapping[str, Any]):
    """Forward a partial or full XSPEC energy cut to spectrum preparation."""
    limits = (options.get("emin"), options.get("emax"))
    return None if limits == (None, None) else limits


def _prepared_spectrum_key(prepared, *, instrument_name: str | None = None) -> str:
    """Use the same identifier before grouping a scanned bundle and at fit time."""
    key = getattr(prepared, "spectrum_key", None)
    if key is not None:
        if not key.strip():
            raise ValueError("A prepared spectrum key must be nonempty")
        return key
    if prepared.module:
        return f"{prepared.obsid}:{prepared.module}"
    if prepared.detector:
        suffix = f":{prepared.source_id}" if prepared.source_id else ""
        return f"{prepared.obsid}:{prepared.detector}{suffix}"
    return f"{prepared.obsid}:{instrument_name or prepared.instrument}"


def _fit_point(fit):
    """Resolve a BXA maximum-likelihood point without substituting marginal quantiles."""
    point = fit.get("best_fit")
    if not isinstance(point, Mapping):
        return fit
    bxa = point.get("bxa") or {k: fit.get(k) for k in ("sampler", "logz", "logzerr")}
    return {**fit, **point, "bxa": bxa}


def _ordered_parameters(fit):
    """Retain XSPEC component order across alphabetically sorted JSON round trips."""
    items = (fit.get("parameters") or {}).items()
    return sorted(items, key=lambda item: (item[1].get("index") or 0, item[0].lower()))


def _parameter(parameters: Mapping[str, Any], suffix: str) -> Mapping[str, Any] | None:
    target = suffix.lower()
    for key, value in parameters.items():
        if str(key).lower().endswith(target):
            return value if isinstance(value, Mapping) else None
    return None


def _log_flux_errors(lgflux, log_err_low, log_err_high):
    """Convert log10 distances to linear flux distances, retaining missing values."""
    try:
        if lgflux is None or log_err_low is None or log_err_high is None:
            return None, None
        err_low = 10.0 ** lgflux - 10.0 ** (lgflux - float(log_err_low))
        err_high = 10.0 ** (lgflux + float(log_err_high)) - 10.0 ** lgflux
        return err_low, err_high
    except (ValueError, TypeError, OverflowError):
        return None, None
