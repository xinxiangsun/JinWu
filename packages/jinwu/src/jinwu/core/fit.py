"""Compatibility import for the former mixed timing and spectral fitting module."""

from importlib import import_module
import sys
from types import ModuleType

_SPECTRAL_FIT = import_module("jinwu.spectral.fit")
_TIMING_PUBLIC = ["FitResult", "LightcurveFitter", "ModelRegistry"]
_LEGACY_MODULES = {
    "jinwu.timing.fit": {
        *_TIMING_PUBLIC,
        "PowerLawModel",
        "BrokenPowerLawModel",
        "SmoothlyBrokenPowerLawModel",
        "DoubleBrokenPowerLawModel",
        "SmoothlyDoubleBrokenPowerLawModel",
        "ExponentialModel",
        "GaussianModel",
        "ConstantModel",
        "LinearModel",
        "_default_registry",
    },
    "jinwu.integrations.xspec.fit": {
        "_default_xspec_parallel_processes",
        "_xspec_chain_models",
        "_xspec_chain_parameters",
        "_xspec_chain_spectra",
        "_xspec_parameter_value",
    },
    "jinwu.integrations.xspec.prepare": {
        "_cflux_source_components",
        "_checked_prepared_parameter_value",
        "_configure_prepared_model",
        "_freeze_prepared_parameters",
        "_link_default_prepared_model_groups",
        "_link_parameter",
        "_load_prepared_xspec_spectrum",
        "_prepare_xspec_fit",
        "_prepared_components",
        "_prepared_data_groups",
        "_prepared_energy_ranges",
        "_prepared_input_dict",
        "_prepared_spectrum_key",
        "_prepared_ztbabs_components",
        "_resolve_prepared_spectra",
        "_set_prepared_parameter_bounds",
        "_set_prepared_xspec_links",
        "_xspec_model_for_group",
    },
    "jinwu.integrations.xspec.results": {
        "_XSPEC_ERROR_STATUS_FLAGS",
        "_capture_xspec_log",
        "_classify_parameter_error",
        "_count_free_xspec_parameters",
        "_decode_xspec_error_status",
        "_generate_xspec_result",
        "_model_parameter_index",
        "_prepared_error_parameters",
        "_prepared_poisson_flags",
        "_write_prepared_report",
        "_xspec_fit_dof",
        "_xspec_fit_value",
        "_xspec_show_text",
        "_xspec_spectrum_counts",
    },
    "jinwu.integrations.xspec.session": {"_require_xspec"},
    "jinwu.spectral.model_comparison": {
        "_EXPLICIT_XRAY_MODEL_SPECS",
        "_XRAY_MODEL_SPECS",
        "_candidate_is_well_constrained",
        "_compact_xray_fit",
        "_metric_value",
        "_nh_interval_touches_zero",
    },
}

_LEGACY_ATTRIBUTES = {
    name: module for module, names in _LEGACY_MODULES.items() for name in names
}


__all__ = [*_TIMING_PUBLIC, *_SPECTRAL_FIT.__all__]
globals().update({name: getattr(_SPECTRAL_FIT, name) for name in _SPECTRAL_FIT.__all__})


def __getattr__(name: str):
    owner = _LEGACY_ATTRIBUTES.get(name)
    if owner is not None:
        return getattr(import_module(owner), name)
    return getattr(_SPECTRAL_FIT, name)


def __dir__():
    return sorted(set(globals()) | set(dir(_SPECTRAL_FIT)) | _LEGACY_ATTRIBUTES.keys())


class _LegacyFitModule(ModuleType):
    # Legacy callers patch these dispatch operations while exercising the
    # public fit workflow. Both import paths must then call the replacement.
    def __setattr__(self, name, value):
        if name in _SPECTRAL_FIT.__all__:
            setattr(_SPECTRAL_FIT, name, value)
        super().__setattr__(name, value)


sys.modules[__name__].__class__ = _LegacyFitModule
