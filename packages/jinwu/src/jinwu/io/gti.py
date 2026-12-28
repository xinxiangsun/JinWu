"""Good-time intervals from high-energy FITS products."""

from contextlib import nullcontext
from pathlib import Path

import astropy.units as u
from astropy.io import fits
import numpy as np

from jinwu.io.fits import inherit_time_header, mjdref_components
from jinwu.time import Time, TimeDelta


class MissingGTI(ValueError):
    """No usable GTI extension was supplied in a readable FITS file."""


def _time_unit(value):
    # WXTDAS STDGTI files use the legacy "sec" spelling in TUNITn.
    return u.s if str(value).strip().lower() == "sec" else u.Unit(value)


def read_gti(
    path: str | Path | fits.HDUList,
    *,
    ext: int | str | tuple[str, int] | None = None,
    time_format: str | None = None,
) -> list[tuple[Time, Time]]:
    """Read the GTI from a FITS product as absolute time pairs.

    WXT, BAT and GBM products can supply their reference via FITS keywords.
    For GRM products lacking an epoch, pass ``time_format="svom"`` after
    confirming that the columns contain native SVOM MET.

    Parameters
    ----------
    path
        FITS path or open HDUList. An existing handle remains open.
    ext
        Extension index, name, or (name, version). By default the file must
        contain exactly one GTI, STDGTI, or HDUCLAS1=GTI table.
    time_format
        JinWu mission-time format for native elapsed seconds when MJDREF is
        absent. An explicit FITS epoch takes precedence for standard FITS times.

    Returns
    -------
    list of tuple of Time
        Absolute (start, stop) pairs in file order. A valid empty table yields
        an empty list. Pass these pairs to `plot_coverage_timeline` with a
        common absolute trigger time.

    Notes
    -----
    Uncorrected Swift MET (``CLOCKAPP=False``) is converted through JinWu's
    existing ``swiftmet`` format, which uses the optional ``swiftbat`` package.
    The GTI describes the supplied product's usable time at its recorded
    time-reference position.
    """
    return read_gti_with_header(path, ext=ext, time_format=time_format)[0]


def read_gti_with_header(path, *, ext=None, time_format=None):
    """Return absolute good time pairs plus their inherited FITS clock metadata."""
    opened = isinstance(path, fits.HDUList)
    with nullcontext(path) if opened else fits.open(Path(path).expanduser()) as hdus:
        if opened:
            path = hdus.filename() or "<open FITS>"
        if ext is None:
            candidates = [
                index for index, hdu in enumerate(hdus)
                if isinstance(hdu, (fits.BinTableHDU, fits.TableHDU))
                and (hdu.name.upper() in {"GTI", "STDGTI"}
                     or hdu.header.get("HDUCLAS1", "").strip().upper() == "GTI")
                and hdu.name.upper() != "BTI"
                and hdu.header.get("HDUCLAS2", "").strip().upper() != "BAD"
            ]
            if not candidates:
                raise MissingGTI(f"{path}: no GTI table found")
            if len(candidates) != 1:
                raise ValueError(f"{path}: multiple GTI extensions {candidates}; select ext explicitly")
            ext = candidates[0]
        elif isinstance(ext, str) and sum(hdu.name.upper() == ext.upper() for hdu in hdus) > 1:
            raise ValueError(f"{path}: multiple {ext} extensions; select ext by index or version")
        hdu = hdus[ext]
        source = f"{path}[{ext}]"
        if not isinstance(hdu, (fits.BinTableHDU, fits.TableHDU)):
            raise ValueError(f"{source}: GTI must be a FITS table")
        if hdu.name.upper() == "BTI" or hdu.header.get("HDUCLAS2", "").strip().upper() == "BAD":
            raise ValueError(f"{source}: bad-time intervals cannot be used as a GTI")
        columns = {name.upper(): name for name in hdu.columns.names}
        pair = next(
            (names for names in (("START", "STOP"), ("TSTART", "TSTOP"))
             if all(name in columns for name in names)),
            None,
        )
        if pair is None:
            raise ValueError(f"{source}: missing START/STOP columns")
        primary = hdus[0].header
        header = inherit_time_header(primary, hdu.header)
        if not len(hdu.data):
            return [], header
        default_unit = header.get("TIMEUNIT", "s")
        try:
            seconds = []
            for key in pair:
                name = columns[key]
                values = np.asarray(hdu.data[name], dtype=float)
                if values.ndim != 1 or not np.isfinite(values).all():
                    raise ValueError(f"{name} must contain finite scalar values")
                unit = _time_unit(hdu.columns[name].unit or default_unit)
                seconds.append((values * unit).to_value(u.s))
            starts, stops = seconds
            if np.any(stops <= starts):
                raise ValueError("STOP must be later than START in every row")

            time_unit = _time_unit(default_unit)
            offset_keys = ("TIMEOFFS", "TIMEZERO", "TIMEZERI", "TIMEZERF")
            offset_header = hdu.header if any(key in hdu.header for key in offset_keys) else primary
            if "TIMEOFFS" in offset_header:
                zero = (offset_header["TIMEOFFS"], 0)
            elif "TIMEZERI" in offset_header or "TIMEZERF" in offset_header:
                zero = (offset_header.get("TIMEZERI", 0), offset_header.get("TIMEZERF", 0))
            else:
                zero = (offset_header.get("TIMEZERO", 0), 0)
            zero_seconds = time_unit.to(u.s, np.asarray(zero, dtype=float))
            shift = TimeDelta(*zero_seconds, format="sec")
            bounds = np.array(seconds).T
            is_swift = header.get("TELESCOP", "").strip().upper() == "SWIFT"
            if is_swift and header.get("CLOCKAPP") is False:
                times = Time(bounds, shift.sec, format="swiftmet")
            elif any(key in header for key in ("MJDREF", "MJDREFI", "MJDREFF")):
                epoch = Time(*mjdref_components(header), format="mjd",
                             scale=header.get("TIMESYS", "UTC").strip().lower())
                times = (epoch + shift) + bounds * u.s
            elif time_format is not None:
                times = Time(bounds, shift.sec, format=time_format)
            else:
                raise ValueError("missing MJDREF; supply a verified mission time_format")
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{source}: {exc}") from exc
    return list(zip(times[:, 0], times[:, 1])), header
