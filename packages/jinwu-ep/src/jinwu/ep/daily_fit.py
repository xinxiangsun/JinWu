"""Spectral fits for daily Einstein Probe analysis."""

from __future__ import annotations

from jinwu.core.fit import fit_xray_models

DAILY_MODEL_KEYS = (
    "powerlaw_free_nh", "bknpower_free_nh",
    "powerlaw_fixed_gal", "bknpower_fixed_gal",
    "powerlaw_free_single", "bknpower_free_single",
)
DEFAULT_REFERENCE_MODEL = "powerlaw_fixed_gal"


def fit_daily_models(
    prepared, *, outdir, galactic_nh_1e22, redshift=None,
    reference_model=DEFAULT_REFERENCE_MODEL, **fit_kwargs,
):
    """Compare six XSPEC shapes and absorption assumptions on one prepared dataset.

    The supplied Galactic NH is fixed in two absorption cases and initializes
    the single free observer-frame column. Unknown redshift fixes the additional
    absorber at z=0. The returned reference and adopted fits are independent.
    """
    return fit_xray_models(
        prepared, outdir=outdir, candidate_keys=DAILY_MODEL_KEYS,
        selection_metric="aic", reference_model=reference_model,
        galactic_nh_1e22=galactic_nh_1e22,
        redshift=0.0 if redshift is None else redshift, **fit_kwargs,
    )
