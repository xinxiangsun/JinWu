"""Shared significance, model comparison and upper-bound calculations."""

from importlib import import_module

_EXPORTS = {
    "coincidence_ratio": "coincidence",
    "time_slide_test": "coincidence",
    "fraction_upper_limit": "coincidence",
    "snr": "significance",
    "li_ma_snr": "significance",
    "OneSidedLevel": "upperlimit",
    "GaussianNetRateObservation": "upperlimit",
    "GaussianNetRateProfileResult": "upperlimit",
    "profile_gaussian_upper_bound": "upperlimit",
    "rapid_xmm_upper_limit": "upperlimit",
}

__all__ = list(_EXPORTS)


def __getattr__(name: str):
    if name not in _EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(f".{_EXPORTS[name]}", __name__), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
