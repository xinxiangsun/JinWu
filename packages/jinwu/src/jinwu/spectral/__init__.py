"""Prepare and fit spectra and resolve Galactic absorption."""

from jinwu._exports import _lazy_exports

_EXPORTS = {
    "fit_prepared": "fit",
    "fit_spectral": "fit",
    "source_flux_likelihood": "likelihood",
    "profile_scan": "profiles",
    "ProfileScan": "profiles",
    "ScanSpectrum": "scan_inputs",
    "profile_source_amplitude": "likelihood",
    "UpperLimitObservation": "prepared",
    "CountTemplateModel": "count_models",
    "prepare_response": "folding",
    "PreparedResponse": "folding",
    "CallablePhotonModelPredictor": "count_models",
    "posterior_predictive_counts": "predictive",
    "fit_xray_models": "fit",
    "run_xspec_chain": "fit",
    "PreparedCatalog": "prepared",
    "PreparedJointSpectrum": "prepared",
    "PreparedSpectrum": "prepared",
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
__getattr__, __dir__ = _lazy_exports(globals(), _EXPORTS)
