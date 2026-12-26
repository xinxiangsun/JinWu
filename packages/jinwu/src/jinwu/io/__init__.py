"""Read and write astronomical FITS products."""

from importlib import import_module

_EXPORTS = {
    'read_gti': 'gti',
    'OgipArfReader': 'response',
    'OgipRmfReader': 'response',
    'OgipPhaReader': 'api',
    'OgipLightcurveReader': 'api',
    'OgipEventReader': 'api',
    'ArfReader': 'response',
    'RmfReader': 'response',
    'RspReader': 'response',
    'LightcurveReader': 'api',
    'OgipData': 'api',
    'band_from_arf_bins': 'response',
    'channel_mask_from_ebounds': 'spectrum',
    'guess_ogip_kind': 'fits',
    'readfits': 'api',
    'read_arf': 'response',
    'read_rmf': 'response',
    'read_rsp': 'response',
    'read_rsp2': 'response',
    'read_pha': 'api',
    'read_lc': 'api',
    'read_evt': 'api',
    'PhaWriter': 'spectrum',
    'ArfWriter': 'response',
    'RmfWriter': 'response',
    'LightcurveWriter': 'lightcurve',
    'EventWriter': 'events',
    'write_arf': 'response',
    'write_rmf': 'response',
    'write_rsp': 'response',
    'write_rsp2': 'response',
    'write_lc': 'lightcurve',
    'write_evt': 'events',
    'write_pha': 'spectrum',
    'writefits': 'api',
    'write_image': 'product',
    'OgipWritableData': 'api',
    'OgipKind': 'fits',
}

__all__ = list(_EXPORTS)


def __getattr__(name: str):
    module = _EXPORTS.get(name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(f".{module}", __name__), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(_EXPORTS))
