"""Output paths and unchanged native FITS products held in memory."""

from dataclasses import fields
from hashlib import sha256
from pathlib import Path
import pickle
from typing import Any

from astropy.io import fits
import numpy as np

from jinwu.integrations.libxselect import XSelectProductKind, build_xselect_output_paths

from .fits import _reject_existing_file


def product_path(
    kind: XSelectProductKind,
    outpath: str | Path | None,
    *,
    source: str | Path | None,
    directory: str | Path | None = None,
    prefix: str | None = None,
    label: str | None = None,
    role: str = "all",
    binsize: float | None = None,
) -> Path:
    """Use an explicit filename, or build one in the requested/existing directory."""
    if outpath is not None:
        candidate = Path(outpath).expanduser()
        if not candidate.is_dir():
            return candidate
        directory = candidate
    target = build_xselect_output_paths(
        source or "jinwu", Path(directory or "."), products=kind, prefix=prefix, label=label, role=role,
    ).selected()[kind]
    if kind == "lightcurve" and binsize is not None and np.isfinite(binsize):
        width = np.format_float_positional(binsize, trim="-").replace(".", "p")
        target = target.with_stem(f"{target.stem}_{width}s")
    return target


def _state(data: Any) -> bytes:
    parts = tuple(
        getattr(data, field.name, None)
        for field in fields(data)
        if not field.name.startswith("_") and field.name not in {"path", "event_source"}
    )
    return sha256(pickle.dumps(parts, protocol=5)).digest()


class NativeImage(np.ndarray):
    """An image array that can carry FITS grid metadata."""

    _native_header: Any
    _native_edges: tuple[np.ndarray, np.ndarray] | None
    _extraction_source: str | Path | None

    def __array_finalize__(self, parent: np.ndarray | None) -> None:
        self._native_header = getattr(parent, "_native_header", None)
        self._native_edges = getattr(parent, "_native_edges", None)
        self._extraction_source = getattr(parent, "_extraction_source", None)


def retain_native(data: Any, path: Path) -> None:
    """Keep native HDUs for subsequent writes of an unchanged product."""
    state = _state(data)
    data._native_fits = (state, path.read_bytes())


def save_native(data: Any, path: Path, *, overwrite: bool) -> bool:
    native = getattr(data, "_native_fits", None)
    if native is None:
        return False
    state = _state(data)
    if state != native[0]:
        return False
    with path.open("wb" if overwrite else "xb") as stream:
        stream.write(native[1])
    return True


def write_image(
    img: np.ndarray, xedges: np.ndarray, yedges: np.ndarray, outpath: str | Path | None = None,
    *, overwrite: bool = False, directory: str | Path | None = None,
    prefix: str | None = None, label: str | None = None, role: str = "all",
) -> Path:
    """Write an extracted count image without changing its orientation."""
    path = product_path("image", outpath, source=getattr(img, "_extraction_source", None),
                        directory=directory, prefix=prefix, label=label, role=role)
    _reject_existing_file(path, overwrite)
    native_edges = getattr(img, "_native_edges", None)
    native_header = getattr(img, "_native_header", None)
    if (native_header is not None and native_edges is not None
            and img.shape == (len(yedges) - 1, len(xedges) - 1)
            and np.array_equal(native_edges[0], xedges) and np.array_equal(native_edges[1], yedges)):
        fits.PrimaryHDU(data=np.asarray(img), header=native_header).writeto(path, overwrite=overwrite, checksum=True)
        return path
    data = np.asarray(img, dtype=np.float32)
    hdu = fits.PrimaryHDU(data=data)
    hdu.header.update(BUNIT="COUNT", NXPIX=data.shape[1], NYPIX=data.shape[0],
                      XMIN=float(xedges[0]), XMAX=float(xedges[-1]),
                      YMIN=float(yedges[0]), YMAX=float(yedges[-1]))
    hdu.writeto(path, overwrite=overwrite)
    return path
