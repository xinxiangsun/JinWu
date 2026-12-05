"""Spectrum generation and synthesis utilities.

This module provides:
- XspecKFactory: XSPEC-based spectrum synthesis factory
- XspecSession: XSPEC wrapper for fakeit and model evaluation
- KConfig: Configuration for spectral K (rate/flux) calculations

Example:
    >>> from jinwu.spectrum import XspecKFactory
    >>> factory = XspecKFactory()
"""

from __future__ import annotations

import warnings

from jinwu._lf_compat import lf_module

warnings.warn(
    "jinwu.spectrum is deprecated and will be removed in 1.0; import from "
    "jinwu.lf.specfake instead",
    DeprecationWarning,
    stacklevel=2,
)

__all__ = [
    "KConfig",
    "XspecSession",
    "XspecKFactory",
    "prepare_background_for_fakeit",
]


def __getattr__(name):
    if name in __all__:
        return getattr(lf_module("specfake"), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(set(globals()) | set(__all__))
