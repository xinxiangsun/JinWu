"""Shared significance, model comparison and upper-bound calculations."""

from jinwu._exports import _lazy_exports

_EXPORTS = {
    "coincidence_ratio": "coincidence",
    "time_slide_test": "coincidence",
    "fraction_upper_limit": "coincidence",
    "FluxLikelihood": "stacking",
    "FluxRatioEvent": "stacking",
    "RatioStack": "stacking",
    "stack_flux_ratio": "stacking",
    "RelationSource": "relations",
    "LinearRelation": "relations",
    "LineFit": "relations",
    "RelationPosterior": "relations",
    "partial_correlation": "correlation",
    "efron_petrosian": "correlation",
    "EfronPetrosianResult": "correlation",
    "profile_intervals": "profiles",
    "snr": "significance",
    "li_ma_snr": "significance",
    "OneSidedLevel": "upperlimit",
    "GaussianNetRateObservation": "upperlimit",
    "GaussianNetRateProfileResult": "upperlimit",
    "profile_gaussian_upper_bound": "upperlimit",
    "rapid_xmm_upper_limit": "upperlimit",
}

__all__ = list(_EXPORTS)
__getattr__, __dir__ = _lazy_exports(globals(), _EXPORTS)
