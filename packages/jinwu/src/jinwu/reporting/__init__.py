"""Compose measurements, observing notes and fit reports without running a fit."""

from jinwu._exports import _lazy_exports

_EXPORTS = {
    "export_parameter_table": "tables",
    "parameter_table": "tables",
    "format_column_density": "values",
    "format_duration": "values",
    "format_fit_statistic": "values",
    "format_flux": "values",
    "format_luminosity": "values",
    "format_optical": "ta",
    "format_parameter": "values",
    "format_photon_index": "values",
    "format_position": "ta",
    "format_spectrum": "spectral",
    "needs_sci": "values",
    "render_duration_summary": "timing",
    "render_ep_alert": "ta",
    "render_lightcurve_fit": "timing",
    "render_model_comparison": "spectral",
    "render_observation_summary": "ep",
    "render_ta_report": "ta",
    "render_upper_limit": "spectral",
    "render_wechat_fit_messages": "ep",
    "render_wxt_report": "ep",
    "render_xray_candidate": "spectral",
    "render_xspec_report": "xspec",
    "render_xspec_summary": "xspec",
}

__all__ = list(_EXPORTS)
_modules = {name: name for name in _EXPORTS.values()}
__getattr__, __dir__ = _lazy_exports(globals(), _EXPORTS | _modules)
