"""Regression checks for the daily XSPEC comparison without PyXspec."""

from jinwu.spectral.model_comparison import (
    _candidate_is_well_constrained,
    _choose_xray_model,
    calculate_model_fit_metrics,
    resolve_xray_model_specs,
)


def test_free_single_absorption_is_compared_to_both_other_powerlaws():
    keys = ("powerlaw_free_single", "powerlaw_free_nh", "powerlaw_fixed_gal")
    specs = {spec.key: spec for spec in resolve_xray_model_specs(candidate_keys=keys)}
    metrics = {
        key: calculate_model_fit_metrics(wstat, 40 - k, k)
        for key, wstat, k in zip(keys, (50.0, 100.0, 103.0), (3, 3, 2))
    }
    parameters = {
        name: {"value": value, "error_lo": 0.1, "error_hi": 0.1}
        for name, value in (("powerlaw.PhoIndex", 2.0), ("TBabs.nH", 0.5), ("zTBabs.nH", 0.5))
    }
    candidates = {
        key: {"parameters": parameters, "shape_status": {"status": "constrained"}} for key in keys
    }
    adopted, _, _ = _choose_xray_model(specs, candidates, metrics, keys, "aic", prefer_constrained=True)
    assert adopted == "powerlaw_free_single"


def test_lower_profile_minimum_requires_review_with_finite_reported_errors():
    spec, = resolve_xray_model_specs(candidate_keys=("powerlaw_fixed_gal",))
    fit = {"parameters": {"powerlaw.PhoIndex": {
        "value": 2.0, "error_lo": 0.1, "error_hi": 0.1, "min": 0.0, "max": 9.0,
        "error_status": "boundary", "error_reasons": ["new minimum found"],
    }}}
    constrained, reasons = _candidate_is_well_constrained(spec, fit)
    assert not constrained
    assert any("new minimum found" in problem for problem in reasons)
