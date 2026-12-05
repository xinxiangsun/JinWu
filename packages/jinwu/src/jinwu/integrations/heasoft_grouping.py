"""File-level PHA grouping with the HEASoft ftgrouppha executable."""

from __future__ import annotations

import math
import os
from numbers import Integral
from pathlib import Path
import re
import shutil
import subprocess
from tempfile import TemporaryDirectory

from astropy.io import fits
import numpy as np

from jinwu.integrations.heasoft import heasoft_tool_environment

__all__ = ["ftgrouppha"]


def _write_grouping(source, tool_output, destination, min_counts, channel_range, links):
    """Apply only HEASoft grouping and quality to the original FITS structure."""
    with fits.open(source, memmap=False) as original, fits.open(tool_output, memmap=False) as grouped:
        for hdu in original:
            # Output is checksummed after any header/column modifications.
            hdu.header.pop("CHECKSUM", None)
            hdu.header.pop("DATASUM", None)
        index = original.index_of("SPECTRUM")
        spectrum = original[index]
        result = grouped["SPECTRUM"].data
        channels = spectrum.data["CHANNEL"]
        if channels.ndim != 1 or not len(channels) or not np.array_equal(channels, result["CHANNEL"]):
            raise ValueError("ftgrouppha did not preserve the Type I PHA channel grid")
        flags = np.asarray(result["GROUPING"], dtype=np.int16)
        if not np.all(np.isin(flags, (-1, 0, 1))):
            raise ValueError("ftgrouppha returned invalid OGIP grouping flags")

        quality = (np.array(result["QUALITY"], dtype=np.int16) if "QUALITY" in result.names
                   else np.full(len(channels), grouped["SPECTRUM"].header.get("QUALITY", 0), dtype=np.int16))
        native = (spectrum.data["QUALITY"] if "QUALITY" in spectrum.columns.names
                  else spectrum.header.get("QUALITY", 0))
        quality = np.where(np.asarray(native) != 0, native, quality).astype(np.int16)
        if channel_range is not None:
            lo, hi = channel_range
            outside = (channels < lo) | (channels > hi)
            quality[outside & (quality == 0)] = 5

        additions = []
        for name, data in (("GROUPING", flags), ("QUALITY", quality)):
            spectrum.header.pop(name, None)
            if name in spectrum.columns.names:
                spectrum.data[name] = data
            else:
                additions.append(fits.Column(name=name, format="I", array=data))
        if additions:
            # Use a writable copy, keeping original column definitions and headers.
            spectrum = fits.BinTableHDU.from_columns(spectrum.columns + fits.ColDefs(additions),
                                                     header=spectrum.header, name=spectrum.name)
            original[index] = spectrum
        for keyword, value in links.items():
            if value is not None:
                spectrum.header[keyword] = Path(value).name
        spectrum.header.add_history(f"JinWu HEASoft ftgrouppha: grouptype=min, groupscale={min_counts}")
        if channel_range is not None:
            spectrum.header.add_history(f"JinWu grouping channel range {channel_range[0]}:{channel_range[1]}")
        original.writeto(destination, checksum=True)


def ftgrouppha(
    infile: str | Path,
    outfile: str | Path,
    min_counts: float = 1,
    *,
    channel_range: tuple[int, int] | None = None,
    rmf: str | Path | None = None,
    arf: str | Path | None = None,
    bkg: str | Path | None = None,
    clobber: bool = True,
    timeout: float = 60,
) -> dict[str, str | bool]:
    """Group a Type I OGIP PHA by minimum counts with the HEASoft executable.

    The inclusive channel range is in native PHA channels. When specified,
    previously good channels outside the range are written with QUALITY=5.
    Output keeps the input data and extensions, applies HEASoft GROUPING and
    tail QUALITY, and writes supplied response/background names as basenames.
    Returns success, outfile, message and backend, plus error on task failure.
    Invalid arguments raise ValueError.
    """
    source = Path(infile).expanduser().resolve()
    target = Path(outfile).expanduser().resolve()
    if source == target:
        raise ValueError("ftgrouppha requires a separate output PHA")
    if not math.isfinite(min_counts) or min_counts < 1:
        raise ValueError("min_counts must be finite and at least 1")
    if channel_range is not None:
        low, high = channel_range
        if not all(isinstance(value, Integral) for value in channel_range) or not 0 <= low <= high:
            raise ValueError("channel_range requires nonnegative integer channel limits")

    def failed(error):
        return {"success": False, "outfile": str(target), "message": "Failed",
                "error": str(error), "backend": "ftgrouppha"}

    if not source.is_file():
        return failed(f"Input PHA does not exist: {source}")
    if target.exists() and not clobber:
        return failed(f"Output PHA already exists: {target}")
    executable = shutil.which("ftgrouppha")
    if executable is None:
        return failed("HEASoft ftgrouppha executable not found; activate your HEASoft environment")

    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        with TemporaryDirectory(prefix=".ftgrouppha-", dir=target.parent) as directory:
            work = Path(directory)
            raw = work / "grouped-tool.pha"
            final = work / "grouped.pha"
            args = [executable, f"infile={source}", f"outfile={raw}", "grouptype=min",
                    f"groupscale={min_counts}", "backfile=none", "respfile=none", "clobber=no"]
            if channel_range is not None:
                args.extend((f"minchannel={low}", f"maxchannel={high}"))
            env = heasoft_tool_environment(work / "pfiles")
            process = subprocess.run(args, cwd=source.parent, env=env, timeout=timeout,
                                     capture_output=True, text=True, stdin=subprocess.DEVNULL)
            transcript = "\n".join((process.stdout, process.stderr)).strip()
            if process.returncode or re.search(r"\bfatal\b|incomplete execution", transcript, re.IGNORECASE):
                return failed(transcript or f"ftgrouppha exited with status {process.returncode}")
            _write_grouping(
                source, raw, final, min_counts, channel_range,
                {"RESPFILE": rmf, "ANCRFILE": arf, "BACKFILE": bkg},
            )
            if clobber:
                final.replace(target)
            else:
                os.link(final, target)
    except (OSError, ValueError, KeyError, subprocess.TimeoutExpired) as exc:
        return failed(exc)
    return {"success": True, "outfile": str(target), "message": "Success: ftgrouppha completed",
            "backend": "ftgrouppha"}
