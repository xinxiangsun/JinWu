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
from jinwu.ogip.binning import minimum_for_target_bins

GroupingMode = Literal["min", "constant", "bmin", "snmin", "opt", "optmin", "optsnmin", "file"]

__all__ = ["GroupingMode", "ftgrouppha", "group_pha_file", "mask_grouping_input"]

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


def _quality(spectrum):
    if "QUALITY" in spectrum.columns.names:
        return np.array(spectrum.data["QUALITY"], dtype=np.int16)
    return np.full(len(spectrum.data), spectrum.header.get("QUALITY", 0), dtype=np.int16)


def mask_grouping_input(
    source: str | Path, destination: str | Path, channel_range: tuple[int, int], *,
    background: str | Path | None = None,
) -> tuple[tuple[int, int], ...]:
    """Write a private Type I PHA with out-of-range channels marked bad before grouping.

    Limits are inclusive CHANNEL values. Keep native source quality and
    exclude bad background channels on the same grid. Return the inclusive
    limits of each contiguous good run. Never edit either input.
    """
    with fits.open(source, memmap=False) as hdus:
        spectrum = hdus["SPECTRUM"]
        channels = _type_i_channels(spectrum)
        lo, hi = channel_range
        selected = (channels >= lo) & (channels <= hi)
        if (not 0 <= lo <= hi or hi - lo + 1 != np.count_nonzero(selected)
                or np.any(np.diff(channels.astype(int)) != 1)):
            raise ValueError("Grouping channels must be present and contiguous in the PHA")
        quality = _quality(spectrum)
        if background is not None:
            with fits.open(background, memmap=False) as bg:
                if not np.array_equal(channels, _type_i_channels(bg["SPECTRUM"])):
                    raise ValueError("Grouping background does not match the source CHANNEL grid")
                types = {str(hdu.header["CHANTYPE"]).strip().upper()
                         for hdu in (spectrum, bg["SPECTRUM"]) if hdu.header.get("CHANTYPE")}
                if len(types) > 1:
                    raise ValueError("Source and background PHA CHANTYPE differ")
                quality = np.where(quality != 0, quality, _quality(bg["SPECTRUM"]))
        quality[~selected & (quality == 0)] = 5
        good = channels[quality == 0]
        if not len(good):
            raise ValueError("No good channels in the requested grouping range")
        spectrum.header.pop("QUALITY", None)
        if "QUALITY" in spectrum.columns.names:
            spectrum.data["QUALITY"] = quality
        else:
            column = fits.Column(name="QUALITY", format="I", array=quality)
            spectrum = fits.BinTableHDU.from_columns(spectrum.columns + fits.ColDefs([column]),
                                                     header=spectrum.header, name="SPECTRUM")
            hdus[hdus.index_of("SPECTRUM")] = spectrum
        if "GROUPING" in spectrum.columns.names:
            spectrum.header.pop("GROUPING", None)
            spectrum.data["GROUPING"] = 1
        else:
            spectrum.header["GROUPING"] = 0
        spectrum.header.add_history(f"JinWu: mask outside CHANNEL {lo}:{hi} before grouping")
        hdus.writeto(destination, checksum=True)
    runs = np.split(good, np.flatnonzero(np.diff(good) != 1) + 1)
    return tuple((int(run[0]), int(run[-1])) for run in runs)


def _tool_grouping(path, channels):
    """Read native flags, including the scalar GROUPING=0 used for singleton groups."""
    with fits.open(path, memmap=False) as hdus:
        spectrum = hdus["SPECTRUM"]
        if not np.array_equal(channels, _type_i_channels(spectrum)):
            raise ValueError("ftgrouppha did not preserve the Type I PHA channel grid")
        if "GROUPING" in spectrum.columns.names:
            flags = np.asarray(spectrum.data["GROUPING"])
            if flags.shape != channels.shape or not np.all(np.isin(flags, (-1, 0, 1))):
                raise ValueError("ftgrouppha returned invalid OGIP grouping flags")
        elif spectrum.header.get("GROUPING") == 0:
            flags = np.ones(channels.shape, dtype=np.int16)
        else:
            raise ValueError("ftgrouppha did not return grouping information")
        return flags, _quality(spectrum)


def _write_grouping(source, flags, tool_quality, destination, mode, scale, channel_range, inputs, links,
                    target_bins=None):
    """Apply only HEASoft grouping and quality to the original FITS structure."""
    with fits.open(source, memmap=False) as original:
        for hdu in original:
            # Output is checksummed after any header/column modifications.
            hdu.header.pop("CHECKSUM", None)
            hdu.header.pop("DATASUM", None)
        index = original.index_of("SPECTRUM")
        spectrum = original[index]
        native = _quality(spectrum)
        quality = np.where(native != 0, native, tool_quality)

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
        if target_bins is not None:
            spectrum.header.add_history(f"JinWu target bins {target_bins}, merge short tail within each good run")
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
    target_bins: tuple[int, int] | None = None,
) -> dict[str, str | bool | int]:
    """Run one Type I ftgrouppha mode and preserve the original FITS structure."""
    mode = _grouping_mode(grouptype)
    if target_bins is not None:
        if mode != "min" or channel_range is None:
            raise ValueError("Adaptive grouping requires min mode and a selected channel_range")
        _mask_outside = True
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
            final = work / "grouped.pha"
            tool_input = source
            ranges = (channel_range,)
            masked = _mask_outside and channel_range is not None
            if masked:
                tool_input = work / "masked.pha"
                bkg = (_links or {}).get("BACKFILE")
                if str(bkg).strip().upper() in {"", "NONE", "NULL"}:
                    bkg = None
                ranges = mask_grouping_input(source, tool_input, channel_range, background=bkg)
                if target_bins is not None:
                    with fits.open(tool_input, memmap=False) as masked_pha:
                        counts = masked_pha["SPECTRUM"].data["COUNTS"]
                        runs = [counts[(channels >= lo) & (channels <= hi)] for lo, hi in ranges]
                    scale, predicted = minimum_for_target_bins(runs, target_bins)

            env = heasoft_tool_environment(work / "pfiles")
            flags = np.ones(channels.shape, dtype=np.int16)
            quality = np.zeros(channels.shape, dtype=np.int16)
            # ftgrouppha can continue a group through a QUALITY gap. Give each
            # good run its own bounds. Fixed thresholds retain native tails.
            for i, limits in enumerate(ranges):
                raw = work / f"grouped-tool-{i}.pha"
                args = [executable, f"infile={tool_input}", f"outfile={raw}", f"grouptype={mode}",
                        f"groupscale={scale}", "clobber=no"]
                args.extend(f"{name}={path if path is not None else 'none'}" for name, path in inputs.items())
                if limits is not None:
                    args.extend((f"minchannel={limits[0]}", f"maxchannel={limits[1]}"))
                process = subprocess.run(args, cwd=source.parent, env=env, timeout=timeout,
                                         capture_output=True, text=True, stdin=subprocess.DEVNULL)
                transcript = "\n".join((process.stdout, process.stderr)).strip()
                if process.returncode or re.search(
                    r"\bfatal\b|incomplete execution|grouping operation failed", transcript, re.IGNORECASE,
                ):
                    return failed(transcript or f"ftgrouppha exited with status {process.returncode}")
                run_flags, run_quality = _tool_grouping(raw, channels)
                if not masked:
                    flags, quality = run_flags, run_quality
                else:
                    selected = (channels >= limits[0]) & (channels <= limits[1])
                    flags[selected], quality[selected] = run_flags[selected], run_quality[selected]
                    if target_bins is not None:
                        # These channels were all good before the tool ran. Only
                        # recover the tool's incomplete tail, never native flags.
                        tail = np.flatnonzero(selected & (quality == 2))
                        if tail.size:
                            if len(tail) != np.count_nonzero(selected[tail[0]:]):
                                raise ValueError("Unexpected interior QUALITY=2 from ftgrouppha")
                            flags[tail] = -1
                            if channels[tail[0]] == limits[0]:
                                flags[tail[0]] = 1
                            quality[tail] = 0
                        if np.any(quality[selected]):
                            raise ValueError("ftgrouppha changed good channel quality unexpectedly")
                    good = selected & (quality == 0)
                    if good.any() and flags[good][0] != 1:
                        raise ValueError(f"ftgrouppha continued a group across the boundary at {limits[0]}")
            summary = {}
            if target_bins is not None:
                actual = sum(np.count_nonzero((channels >= lo) & (channels <= hi) & (flags != -1))
                             for lo, hi in ranges)
                if actual != predicted:
                    raise ValueError(f"Expected {predicted} bins, got {actual} from ftgrouppha")
                summary = {"group_min": int(scale), "groups": int(actual)}
            _write_grouping(tool_input, flags, quality, final, mode, scale, channel_range, inputs, _links or {},
                            target_bins)
            if clobber:
                final.replace(target)
            else:
                os.link(final, target)
    except (OSError, ValueError, KeyError, subprocess.TimeoutExpired) as exc:
        return failed(exc)
    return {"success": True, "outfile": str(target), "message": "Success: ftgrouppha completed",
            "backend": "ftgrouppha", **summary}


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
    target_bins: tuple[int, int] | None = None,
) -> dict[str, str | bool | int]:
    """Compatibility entry point for minimum-count grouping and staged links.

    Before grouping, channels outside the inclusive range receive
    QUALITY=5 if previously good. Supplied ancillary paths are written as
    basenames for use with the caller's staged files. With target_bins, derive
    the minimum from selected ON counts and fold short tails into the last
    group of each good run. Return the chosen group_min and actual groups.
    """
    return group_pha_file(
        infile, outfile, "min", min_counts, channel_range=channel_range,
        clobber=clobber, timeout=timeout, _mask_outside=True, target_bins=target_bins,
        _links={"RESPFILE": rmf, "ANCRFILE": arf, "BACKFILE": bkg},
    )
