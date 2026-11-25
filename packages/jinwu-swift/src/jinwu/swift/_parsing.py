"""Small scalar parsers shared by Swift BAT and GRB workflows."""

from __future__ import annotations

import math
from typing import Any


_NON_FINITE_MARKERS = frozenset({"NONE", "NULL", "N/A", "NA", "INDEF"})


def coerce_float(value: Any) -> float | None:
    """Return a finite float, or ``None`` for missing/invalid scalar text."""
    if value is None:
        return None
    text = str(value).strip()
    if not text or text.upper() in _NON_FINITE_MARKERS:
        return None
    try:
        number = float(text)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None
