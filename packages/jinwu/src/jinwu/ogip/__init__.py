"""Read and validate OGIP events, lightcurves, spectra and responses."""

from importlib import import_module

_EXPORTS = {
    "readfits": "jinwu.io",
    "read_pha": "jinwu.io",
    "read_rmf": "jinwu.io",
    "read_rsp": "jinwu.io",
    "read_rsp2": "jinwu.io",
    "read_arf": "jinwu.io",
    "read_lc": "jinwu.io",
    "read_evt": "jinwu.io",
    "writefits": "jinwu.io",
    "write_pha": "jinwu.io",
    "write_rmf": "jinwu.io",
    "write_rsp": "jinwu.io",
    "write_rsp2": "jinwu.io",
    "write_arf": "jinwu.io",
    "write_lc": "jinwu.io",
    "write_evt": "jinwu.io",
    "EventData": "events",
    "LightcurveData": "lightcurve",
    "PhaData": "spectrum",
    "RmfData": "response",
    "RspData": "response",
    "Rsp2Data": "response",
    "ArfData": "response",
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
    module = _EXPORTS[name]
    value = getattr(import_module(module if module.startswith("jinwu.") else f".{module}", __name__), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
