"""
Luminosity-function and high-redshift detectability utilities.

This package groups LF-facing calculations separately from low-level core I/O
and light-curve helpers.  New code should import redshift extrapolation and
high-z detectability tools from ``jinwu.lf``.
"""

from importlib import import_module

_EXPORTS = {
    "DetectabilityResult": "detectability",
    "HighZDetectabilityEstimator": "detectability",
    "RedshiftTriggerExtrapolator": "redshift",
    "RedshiftExtrapolator": "legacy_redshift",
    "XspecConfig": "lcfake",
    "LCSimResult": "lcfake",
    "LCSimPairResult": "lcfake",
    "build_fake_from_npz": "lcfake",
    "build_fake_on_off_from_npz": "lcfake",
    "generate_redshift_lightcurves": "lcfake",
    "load_counts_npz": "lcfake",
    "save_on_off_lightcurve": "lcfake",
    "load_on_off_lightcurve": "lcfake",
    "KConfig": "specfake",
    "XspecSession": "specfake",
    "XspecKFactory": "specfake",
    "prepare_background_for_fakeit": "specfake",
    "BackgroundPrior": "backprior",
    "BackgroundCountsPosterior": "backprior",
    "BackgroundSpectralPrior": "backprior",
    "BackgroundSimple": "trigger",
    "LightcurveSNREvaluator": "trigger",
    "TriggerDecider": "trigger",
}

__all__ = list(_EXPORTS)


def __getattr__(name):
    if name not in _EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    return getattr(import_module(f".{_EXPORTS[name]}", __name__), name)


def __dir__():
    return sorted(set(globals()) | set(__all__))
