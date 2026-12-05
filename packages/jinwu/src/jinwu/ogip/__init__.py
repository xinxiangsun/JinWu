"""Read and validate OGIP events, lightcurves, spectra and responses."""

from importlib import import_module

_EXPORTS = {
    "readfits": "io",
    "read_pha": "io",
    "read_rmf": "io",
    "read_arf": "io",
    "read_lc": "io",
    "read_evt": "io",
    "writefits": "io",
    "write_pha": "io",
    "write_rmf": "io",
    "write_arf": "io",
    "write_lc": "io",
    "write_evt": "io",
    "EventData": "data",
    "LightcurveData": "data",
    "PhaData": "data",
    "RmfData": "data",
    "ArfData": "data",
    "check_response_compatibility": "validation",
    "ValidationReport": "validation",
    "LightcurveDataset": "datasets",
    "SpectrumDataset": "datasets",
    "JointDataset": "datasets",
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
