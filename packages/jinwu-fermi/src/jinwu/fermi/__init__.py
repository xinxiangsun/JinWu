"""Fermi mission utilities.

This module provides mission-specific helpers for Fermi observations,
including GBM (Gamma-ray Burst Monitor) support.

Submodules:
    - gbm: GBM-specific observation handling
"""

from __future__ import annotations

from importlib import import_module


def __getattr__(name: str):
    if name == "gbm":
        module = import_module(".gbm", __name__)
        globals()[name] = module
        return module
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = ['gbm']
