"""Compatibility imports for the original OGIP FITS entry points."""

from importlib import import_module

from jinwu import io as _io

__all__ = [name for name in _io.__all__ if name not in {"OgipWritableData", "OgipKind"}]


def __getattr__(name: str):
    if name.startswith("__") or name in {"readers", "writers", "libapi", "product"}:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    try:
        value = getattr(_io, name)
    except AttributeError:
        value = getattr(import_module(".libapi", __name__), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(_io.__all__) | {"_OgipWriter", "_combine_mjdref", "_write_pha_fits"})
