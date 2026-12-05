"""Compatibility exports for fitting binned temporal measurements."""

from jinwu.timing.temporal_fit import (
    LIGHTCURVE_MODELS,
    BinnedLightcurveFit,
    _model_fit,
    _power_mean,
    fit_binned_lightcurve,
    save_binned_lightcurve_fit,
)

__all__ = [
    "LIGHTCURVE_MODELS",
    "BinnedLightcurveFit",
    "fit_binned_lightcurve",
    "save_binned_lightcurve_fit",
]
