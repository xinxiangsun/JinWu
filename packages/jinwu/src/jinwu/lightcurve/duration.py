"""Compatibility wrapper for SNR and lightcurve evaluation utilities.

Import the evaluator and significance function from their owning modules:

    >>> from jinwu.statistics.significance import li_ma_snr
    >>> from jinwu.lf.trigger import LightcurveSNREvaluator
"""

from __future__ import annotations

from jinwu._lf_compat import lf_installed, lf_module
from jinwu.statistics.significance import li_ma_snr

__all__ = ["li_ma_snr"]
if lf_installed():
    __all__.append("LightcurveSNREvaluator")


def __getattr__(name):
    if name == "LightcurveSNREvaluator":
        return lf_module("trigger").LightcurveSNREvaluator
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(set(globals()) | set(__all__))
