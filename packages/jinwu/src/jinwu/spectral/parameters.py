"""Lookup of named model parameters in saved fits."""
from __future__ import annotations

from typing import Any, Mapping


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
