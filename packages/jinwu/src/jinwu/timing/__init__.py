"""Lightcurve models, exposure-aware binning and duration estimation."""

from importlib import import_module

_EXPORTS = {
    "spectral_lags": "lags",
    "SpectralLagResult": "lags",
    "infer_spectral_lags": "lag_inference",
    "LagInference": "lag_inference",
    "mccf": "lag_mccf",
    "MCCFResult": "lag_mccf",
    "calibrate_lags": "lag_calibration",
    "LagCalibration": "lag_calibration",
    "hardness_ratio": "hardness",
    "hardness_curve": "hardness",
    "FitResult": "fit",
    "LightcurveFitter": "fit",
    "ModelRegistry": "fit",
    "BinnedLightcurveFit": "temporal_fit",
    "fit_binned_lightcurve": "temporal_fit",
    "rebin_lightcurve": "binning",
    "rebin_events_to_lightcurve": "binning",
    "bin_bblocks": "binning",
    "txx": "timescale",
    "txx_iterbkg": "timescale",
}

__all__ = list(_EXPORTS)


def __getattr__(name: str):
    if name not in _EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(f".{_EXPORTS[name]}", __name__), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
