"""Read and validate OGIP events, lightcurves, spectra and responses."""

from jinwu._exports import _lazy_exports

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
__getattr__, __dir__ = _lazy_exports(globals(), _EXPORTS)
