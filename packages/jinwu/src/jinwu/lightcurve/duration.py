"""Compatibility wrapper for SNR and lightcurve evaluation utilities.

Import the evaluator and significance function from their owning modules:

    >>> from jinwu.core.significance import li_ma_snr
    >>> from jinwu.timing.trigger import LightcurveSNREvaluator
"""

from __future__ import annotations

from jinwu.core.significance import li_ma_snr
from jinwu.timing.trigger import LightcurveSNREvaluator  # noqa: F401

__all__ = ["li_ma_snr", "LightcurveSNREvaluator"]
