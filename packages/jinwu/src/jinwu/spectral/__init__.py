"""Prepare and fit spectra and resolve Galactic absorption."""

from importlib import import_module

_EXPORTS = {
    "fit_prepared": "fit",
    "fit_spectral": "fit",
    "posterior_predictive_counts": "predictive",
    "fit_xray_models": "fit",
    "run_xspec_chain": "fit",
    "PreparedCatalog": "spectrum_prep",
    "PreparedJointSpectrum": "spectrum_prep",
    "PreparedSpectrum": "spectrum_prep",
    "prepare_ogip_spectrum": "spectrum_prep",
    "prepare_spectra": "spectrum_prep",
    "GalacticAbsorptionResult": "galactic",
    "load_galactic_absorption_cache": "galactic",
    "resolve_galactic_absorption": "galactic",
    "BXAFitResult": "bxa_fit",
    "BXAPriorSpec": "bxa_fit",
    "fit_prepared_bxa": "bxa_fit",
    "fit_xray_models_bxa": "bxa_fit",
    "bxa_fit": "bxa_fit",
}

__all__ = list(_EXPORTS)


def __getattr__(name: str):
    module_name = _EXPORTS.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module = import_module(f".{module_name}", __name__)
    value = module if name == module_name else getattr(module, name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
