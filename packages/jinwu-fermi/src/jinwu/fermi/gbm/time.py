"""Shared GBM time-quantity normalization."""

from __future__ import annotations

import astropy.units as u
import numpy as np


def time_quantity_to_seconds(
    value: u.Quantity,
    *,
    type_error: str,
    finite_error: str,
) -> np.ndarray:
    """Return a finite float array in seconds, preserving scalar/array shape."""
    if not isinstance(value, u.Quantity):
        raise TypeError(type_error)
    result = np.asarray(value.to_value(u.s), dtype=float)
    if not np.isfinite(result).all():
        raise ValueError(finite_error)
    return result
