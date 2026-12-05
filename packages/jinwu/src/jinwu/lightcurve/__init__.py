"""Light-curve evaluation and trigger decision utilities.

This module provides tools for light-curve analysis including:
- SNR evaluation using Li & Ma statistics
- Bayesian blocks and peak detection
- Trigger decision logic (sliding, head, cumulative)

Main Classes:
    - LightcurveSNREvaluator: Compute SNR against time windows
    - TriggerDecider: Determine trigger decisions

Functions:
    - li_ma_snr: Compute Li & Ma SNR statistic

Example:
    >>> from jinwu.lightcurve import LightcurveSNREvaluator, li_ma_snr
    >>> evaluator = LightcurveSNREvaluator(lightcurve, background_prior)
    >>> snr = li_ma_snr(n_on=100, n_off=50, alpha=1.0)
"""

from __future__ import annotations

import warnings

from jinwu._lf_compat import lf_installed, lf_module
from jinwu.statistics.significance import li_ma_snr

warnings.warn(
    "jinwu.lightcurve is deprecated and will be removed in 1.0; import from "
    "jinwu.statistics.significance or jinwu.lf.trigger instead",
    DeprecationWarning,
    stacklevel=2,
)

LightcurveFaker = None

_TRIGGER_EXPORTS = ("LightcurveSNREvaluator", "BackgroundSimple", "TriggerDecider")

__all__ = ["li_ma_snr", "LightcurveFaker"]
if lf_installed():
    __all__.extend(_TRIGGER_EXPORTS)


def __getattr__(name):
    if name in _TRIGGER_EXPORTS:
        return getattr(lf_module("trigger"), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(set(globals()) | set(__all__))
