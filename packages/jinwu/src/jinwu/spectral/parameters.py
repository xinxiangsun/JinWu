"""Lookup of named model parameters in saved fits."""
from __future__ import annotations

from typing import Any, Mapping


def _parameter(parameters: Mapping[str, Any], suffix: str) -> Mapping[str, Any] | None:
    target = suffix.lower()
    for key, value in parameters.items():
        if str(key).lower().endswith(target):
            return value if isinstance(value, Mapping) else None
    return None
