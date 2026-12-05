"""Lightcurve models, exposure-aware binning and duration estimation."""

from importlib import import_module

from jinwu._lf_compat import lf_installed

_EXPORTS = {
    "FitResult": "fit",
    "LightcurveFitter": "fit",
    "ModelRegistry": "fit",
    "BinnedLightcurveFit": "temporal_fit",
    "fit_binned_lightcurve": "temporal_fit",
    "rebin_lightcurve": "binning",
    "bin_bblocks": "binning",
    "txx": "timescale",
    "txx_iterbkg": "timescale",
    "TriggerDecider": "trigger",
    "LightcurveSNREvaluator": "trigger",
}

__all__ = [name for name, module in _EXPORTS.items() if module != "trigger" or lf_installed()]


def __getattr__(name: str):
    if name not in _EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(f".{_EXPORTS[name]}", __name__), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
