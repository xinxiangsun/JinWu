"""Lightcurve models, exposure-aware binning and duration estimation."""

from jinwu._exports import _lazy_exports

_EXPORTS = {
    "PulseShape": "morphology",
    "pulse_shape": "morphology",
    "SpectralEvolution": "morphology",
    "classify_spectral_evolution": "morphology",
    "background_stability": "background",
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
__getattr__, __dir__ = _lazy_exports(globals(), _EXPORTS)
