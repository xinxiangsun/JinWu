"""Spectral fits for daily Einstein Probe analysis."""

from __future__ import annotations

from jinwu.spectral.fit import fit_xray_models
from jinwu.spectral.model_comparison import resolve_xray_model_specs

DAILY_MODEL_KEYS = (
    "powerlaw_free_nh", "bknpower_free_nh",
    "powerlaw_fixed_gal", "bknpower_fixed_gal",
    "powerlaw_free_single", "bknpower_free_single",
)
DEFAULT_REFERENCE_MODEL = "powerlaw_fixed_gal"


def resolve_daily_fit_options(models=None, reference_model=None, selection_metric="aic"):
    """Resolve requested EP candidate keys, reference and information criterion."""
    if models is None:
        models = DAILY_MODEL_KEYS
    elif isinstance(models, str):
        models = (models,)
    else:
        models = tuple(models)
    if any(not isinstance(model, str) for model in models):
        raise ValueError("models must be a model key or a list of model keys")
    candidates = tuple(spec.key for spec in resolve_xray_model_specs(candidate_keys=models))
    if len(set(candidates)) != len(candidates):
        raise ValueError("models must not contain duplicate model keys")
    if reference_model is None:
        reference_model = DEFAULT_REFERENCE_MODEL if DEFAULT_REFERENCE_MODEL in candidates else candidates[0]
    if reference_model not in candidates:
        raise ValueError("reference_model must be among the requested models")
    if not isinstance(selection_metric, str) or selection_metric.lower() not in {"aic", "aicc", "bic"}:
        raise ValueError("selection_metric must be 'aic', 'aicc', or 'bic'")
    return candidates, reference_model, selection_metric.lower()


def fit_daily_models(
    prepared, *, outdir, galactic_nh_1e22, redshift=None,
    models=None, reference_model=None, selection_metric="aic", **fit_kwargs,
):
    """Fit the requested XSPEC candidates on one prepared EP dataset.

    The supplied Galactic NH is fixed in two absorption cases and initializes
    the single free observer-frame column. Unknown redshift fixes the additional
    absorber at z=0. The reference defaults to the fixed Galactic power law
    when selected and to the first requested model otherwise.
    """
    models, reference_model, selection_metric = resolve_daily_fit_options(models, reference_model, selection_metric)
    return fit_xray_models(
        prepared, outdir=outdir, candidate_keys=models,
        selection_metric=selection_metric, reference_model=reference_model,
        galactic_nh_1e22=galactic_nh_1e22,
        redshift=0.0 if redshift is None else redshift, **fit_kwargs,
    )
