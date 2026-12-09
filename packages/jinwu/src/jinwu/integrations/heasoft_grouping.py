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
from typing import Literal, cast

from astropy.io import fits
import numpy as np

from jinwu.integrations.heasoft import heasoft_tool_environment

GroupingMode = Literal["min", "constant", "bmin", "snmin", "opt", "optmin", "optsnmin", "file"]

__all__ = ["GroupingMode", "ftgrouppha", "group_pha_file"]

_MODES = ("min", "constant", "bmin", "snmin", "opt", "optmin", "optsnmin", "file")
_BACKGROUND_MODES = {"bmin", "snmin", "optsnmin"}
_RESPONSE_MODES = {"opt", "optmin", "optsnmin"}


def _grouping_mode(grouptype: str) -> GroupingMode:
    mode = grouptype.strip().casefold()
    if mode == "const":
        mode = "constant"
    if mode not in _MODES:
        raise ValueError(f"Unknown grouptype {grouptype!r}; choose {', '.join(_MODES)}")
    return cast(GroupingMode, mode)


def _grouping_scale(grouptype: GroupingMode, groupscale: float | None) -> float:
    if grouptype in {"opt", "file"}:
        if groupscale is not None:
            raise ValueError(f"{grouptype} does not use groupscale")
        return 1.0  # HEASoft declares groupscale as a required task parameter.
    if groupscale is None or isinstance(groupscale, bool) or not math.isfinite(groupscale) or groupscale <= 0:
        raise ValueError(f"{grouptype} requires a positive finite groupscale")
    if grouptype == "constant" and groupscale != int(groupscale):
        raise ValueError("constant grouping requires an integer groupscale")
    if grouptype in {"min", "bmin", "optmin"} and groupscale < 1:
        raise ValueError(f"{grouptype} requires groupscale of at least 1 count")
    return groupscale


def _type_i_channels(spectrum) -> np.ndarray:
    if spectrum.data is None or "CHANNEL" not in spectrum.columns.names:
        raise ValueError("ftgrouppha requires a nonempty Type I PHA with CHANNEL")
    channels = spectrum.data["CHANNEL"]
    if (channels.ndim != 1 or not len(channels) or channels.dtype.kind not in {"i", "u"}
            or "SPEC_NUM" in spectrum.columns.names
            or str(spectrum.header.get("HDUCLAS4", "")).strip().upper() == "TYPE:II"):
        raise ValueError("ftgrouppha requires a nonempty Type I PHA")
    return channels


def _write_grouping(source, tool_output, destination, mode, scale, channel_range, inputs, links, mask_outside):
    """Apply only HEASoft grouping and quality to the original FITS structure."""
    with fits.open(source, memmap=False) as original, fits.open(tool_output, memmap=False) as grouped:
        for hdu in original:
            # Output is checksummed after any header/column modifications.
            hdu.header.pop("CHECKSUM", None)
            hdu.header.pop("DATASUM", None)
        index = original.index_of("SPECTRUM")
        spectrum = original[index]
        result = grouped["SPECTRUM"].data
        channels = _type_i_channels(spectrum)
        if not np.array_equal(channels, result["CHANNEL"]):
            raise ValueError("ftgrouppha did not preserve the Type I PHA channel grid")
        flags = np.asarray(result["GROUPING"])
        if flags.shape != channels.shape or not np.all(np.isin(flags, (-1, 0, 1))):
            raise ValueError("ftgrouppha returned invalid OGIP grouping flags")

        quality = (np.array(result["QUALITY"], dtype=np.int16) if "QUALITY" in result.names
                   else np.full(len(channels), grouped["SPECTRUM"].header.get("QUALITY", 0), dtype=np.int16))
        native = (spectrum.data["QUALITY"] if "QUALITY" in spectrum.columns.names
                  else spectrum.header.get("QUALITY", 0))
        quality = np.where(np.asarray(native) != 0, native, quality).astype(np.int16)
        if mask_outside and channel_range is not None:
            lo, hi = channel_range
            outside = (channels < lo) | (channels > hi)
            quality[outside & (quality == 0)] = 5

        additions = []
        for name, data in (("GROUPING", flags.astype(np.int16)), ("QUALITY", quality)):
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
        history = f"JinWu HEASoft ftgrouppha: grouptype={mode}"
        if mode not in {"opt", "file"}:
            history += f", groupscale={scale}"
        spectrum.header.add_history(history)
        for input_name, path in inputs.items():
            if path is not None:
                spectrum.header.add_history(f"JinWu grouping {input_name}={path}")
        if channel_range is not None:
            spectrum.header.add_history(f"JinWu grouping channel range {channel_range[0]}:{channel_range[1]}")
        original.writeto(destination, checksum=True)


def group_pha_file(
    infile: str | Path,
    outfile: str | Path,
    grouptype: str,
    groupscale: float | None = None,
    *,
    channel_range: tuple[int, int] | None = None,
    background: str | Path | None = None,
    response: str | Path | None = None,
    template: str | Path | None = None,
    clobber: bool = False,
    timeout: float = 60,
    _links: dict[str, str | Path | None] | None = None,
    _mask_outside: bool = False,
) -> dict[str, str | bool]:
    """Run one Type I ftgrouppha mode and preserve the original FITS structure."""
    mode = _grouping_mode(grouptype)
    scale = _grouping_scale(mode, groupscale)
    for path, modes, keyword in (
        (background, _BACKGROUND_MODES, "background"),
        (response, _RESPONSE_MODES, "response"),
        (template, {"file"}, "template"),
    ):
        if path is not None and mode not in modes:
            raise ValueError(f"{mode} does not use {keyword}")
    if mode == "bmin" and background is None:
        raise ValueError("bmin requires background")
    if mode in _RESPONSE_MODES and response is None:
        raise ValueError(f"{mode} requires response")
    if mode == "file" and template is None:
        raise ValueError("file grouping requires a template PHA")

    source = Path(infile).expanduser().resolve()
    target = Path(outfile).expanduser().resolve()
    if source == target:
        raise ValueError("ftgrouppha requires a separate output PHA")
    if channel_range is not None:
        low, high = channel_range
        if not all(isinstance(value, Integral) and not isinstance(value, bool)
                   for value in channel_range) or not 0 <= low <= high:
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

    inputs = {
        name: Path(path).expanduser().resolve() if path is not None else None
        for name, path in (("backfile", background), ("respfile", response), ("templatefile", template))
    }
    try:
        with fits.open(source, memmap=False) as hdus:
            channels = _type_i_channels(hdus["SPECTRUM"]).copy()
        for name, path in inputs.items():
            if path is None:
                continue
            if not path.is_file():
                raise FileNotFoundError(f"Grouping {name} does not exist: {path}")
            if name in {"backfile", "templatefile"}:
                with fits.open(path, memmap=False) as hdus:
                    spectrum = hdus["SPECTRUM"]
                    other = _type_i_channels(spectrum)
                    if not np.array_equal(channels, other):
                        raise ValueError(f"Grouping {name} does not match the source CHANNEL grid")
                    if name == "templatefile" and "GROUPING" not in spectrum.columns.names:
                        raise ValueError("Grouping template lacks a GROUPING column")

        target.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix=".ftgrouppha-", dir=target.parent) as directory:
            work = Path(directory)
            raw = work / "grouped-tool.pha"
            final = work / "grouped.pha"
            args = [executable, f"infile={source}", f"outfile={raw}", f"grouptype={mode}",
                    f"groupscale={scale}", "clobber=no"]
            args.extend(f"{name}={path if path is not None else 'none'}" for name, path in inputs.items())
            if channel_range is not None:
                low, high = channel_range
                args.extend((f"minchannel={low}", f"maxchannel={high}"))
            env = heasoft_tool_environment(work / "pfiles")
            process = subprocess.run(args, cwd=source.parent, env=env, timeout=timeout,
                                     capture_output=True, text=True, stdin=subprocess.DEVNULL)
            transcript = "\n".join((process.stdout, process.stderr)).strip()
            if process.returncode or re.search(
                r"\bfatal\b|incomplete execution|grouping operation failed", transcript, re.IGNORECASE,
            ):
                return failed(transcript or f"ftgrouppha exited with status {process.returncode}")
            _write_grouping(source, raw, final, mode, scale, channel_range, inputs, _links or {}, _mask_outside)
            if clobber:
                final.replace(target)
            else:
                os.link(final, target)
    except (OSError, ValueError, KeyError, subprocess.TimeoutExpired) as exc:
        return failed(exc)
    return {"success": True, "outfile": str(target), "message": "Success: ftgrouppha completed",
            "backend": "ftgrouppha"}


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
    """Compatibility entry point for minimum-count grouping and staged links.

    As in spectrum preparation, channels outside the inclusive range receive
    QUALITY=5 if previously good. Supplied ancillary paths are written as
    basenames for use with the caller's staged files.
    """
    return group_pha_file(
        infile, outfile, "min", min_counts, channel_range=channel_range,
        clobber=clobber, timeout=timeout, _mask_outside=True,
        _links={"RESPFILE": rmf, "ANCRFILE": arf, "BACKFILE": bkg},
    )
