"""Select and exposure-weight GBM response matrices on good time intervals."""

from __future__ import annotations

import math
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Sequence
import warnings

import numpy as np

from jinwu.instruments.config import GBM
from jinwu.ogip.channels import ChannelRule, energy_channel_mask


def single_response(
    rsp_path: str | Path,
    mid_met: float,
    out_dir: str | Path,
    detector: str,
    *,
    time_intervals: Sequence[tuple[float, float]] | None = None,
    energy_band_keV: tuple[float, float] | None = None,
    channel_rule: ChannelRule = GBM.default_spectrum.channel_rule,
    photon_index: float = 2.0,
    midpoint_tolerance: float = 0.01,
    return_metadata: bool = False,
) -> Path | tuple[Path, dict[str, Any]]:
    """Return an OGIP single-matrix RSP covering one source segment.

    For inputs with multiple matrix HDUs, the default is midpoint
    interpolation. When ``time_intervals`` are supplied (normally the TTE GTI
    overlap), the matrices are exposure weighted across those intervals.
    A midpoint approximation is retained only when its folded power-law rate
    differs from the exposure-weighted rate by at most ``midpoint_tolerance``.
    The choice and comparison are returned when ``return_metadata=True`` and
    are also persisted by the pipeline report.

    The output uses the MATRIX extension name and one-based channel labels
    for the existing XSPEC and JinWu consumers. Input files are treated as
    read-only, regardless of suffix.
    """
    from astropy.io import fits

    rsp_path = Path(rsp_path)
    out_dir = Path(out_dir)
    out = out_dir / f"gbm_{detector}_response.rsp"
    if rsp_path.resolve() == out.resolve():
        raise ValueError(
            "single_response output must be separate from the input response; "
            "reference RSP files are read-only"
        )
    metadata: dict[str, Any] = {
        "input": str(rsp_path.resolve()),
        "detector": str(detector).lower(),
        "time_weighting": "single_matrix_input",
        "midpoint_relative_difference": None,
        "midpoint_tolerance": float(midpoint_tolerance),
        "gti_intervals_met": None,
    }
    if not math.isfinite(float(midpoint_tolerance)) or not 0.0 <= float(midpoint_tolerance) < 1.0:
        raise ValueError("midpoint_tolerance must be finite and in [0, 1)")

    out_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".gbm-rsp-", dir=out_dir) as staging_dir:
        staged_output = Path(staging_dir) / out.name
        with fits.open(rsp_path, memmap=False) as hdul:
            matrices = _gbm_response_matrices(hdul)
            if not matrices or "EBOUNDS" not in hdul:
                raise ValueError(f"{rsp_path} lacks EBOUNDS/MATRIX extensions")
            # Preserve time selection for a valid one-window RSP2. Actual
            # matrix count decides multi-matrix routing, irrespective of suffix.
            single_window_rsp2 = (
                len(matrices) == 1
                and rsp_path.name.lower().endswith((".rsp2", ".rsp2.gz"))
                and hdul[0].header.get("DRM_NUM") == 1
                and all(key in matrices[0].header for key in ("TSTART", "TSTOP", "TRIGTIME"))
            )
            if len(matrices) > 1 or single_window_rsp2:
                from gdt.missions.fermi.gbm.response import GbmRsp2

                # GDT takes the declared count, assumes positional HDUs,
                # and decodes F_CHAN as one-based.
                ordered_hdus = [hdul[0], hdul["EBOUNDS"], *matrices]
                rsp2_input = rsp_path
                if (
                    rsp_path.suffix.lower() != ".rsp2"
                    or hdul[0].header.get("DRM_NUM") != len(matrices)
                    or list(hdul) != ordered_hdus
                    or any(
                        hdu.name != "SPECRESP MATRIX" or _gbm_f_chan_origin(hdu) != 1
                        for hdu in matrices
                    )
                ):
                    rsp2_input = Path(staging_dir) / "input.rsp2"
                    hdul[0].header["DRM_NUM"] = len(matrices)
                    for matrix in matrices:
                        matrix.name = "SPECRESP MATRIX"
                        _rebase_gbm_f_chan(matrix)
                    fits.HDUList(ordered_hdus).writeto(rsp2_input, checksum=True)

                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    rsp2 = GbmRsp2.open(str(rsp2_input))
                rsp, response_meta = _select_rsp2_response(
                    rsp2,
                    mid_met=float(mid_met),
                    time_intervals=time_intervals,
                    energy_band_keV=energy_band_keV, channel_rule=channel_rule,
                    photon_index=float(photon_index),
                    midpoint_tolerance=float(midpoint_tolerance),
                )
                metadata.update(response_meta)

                # GDT writes the selected dense matrix as-is, so the inherited
                # sparse group descriptors would mis-index some rows.
                photon_bins, channels = rsp.drm.matrix.shape
                rsp._ngrp = np.ones(photon_bins, dtype=np.int16)
                rsp._fchan = np.ones((photon_bins, 1), dtype=np.int16)
                rsp._nchan = np.full((photon_bins, 1), channels, dtype=np.int16)
                rsp.write(staging_dir, filename=out.name)
                with fits.open(staged_output, mode="update", memmap=False) as generated:
                    _normalize_single_gbm_response(generated, generated["SPECRESP MATRIX"])
            else:
                _normalize_single_gbm_response(hdul, matrices[0])
                hdul.writeto(staged_output, checksum=True)
        staged_output.replace(out)

    if return_metadata:
        return out, metadata
    return out


def _gbm_response_matrices(hdul: Any) -> list[Any]:
    """Find matrix HDUs by columns and accept legacy dense extension names."""
    from astropy.io import fits

    matrices = []
    for hdu in hdul:
        if isinstance(hdu, (fits.BinTableHDU, fits.TableHDU)):
            columns = {name.upper() for name in hdu.columns.names or ()}
            if "MATRIX" in columns and (
                {"ENERG_LO", "ENERG_HI"}.issubset(columns)
                or hdu.name.upper() in ("MATRIX", "SPECRESP MATRIX", "SPECRESP")
            ):
                matrices.append(hdu)
    return matrices


def _gbm_f_chan_origin(matrix: Any) -> int:
    column = matrix.columns.names.index("F_CHAN") + 1
    key = f"TLMIN{column}"
    value = matrix.header.get(key, 1)
    try:
        origin = int(value)
        if isinstance(value, bool) or float(value) != origin:
            raise ValueError
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"GBM response {key} for F_CHAN must be an integer") from exc
    return origin


def _rebase_gbm_f_chan(matrix: Any) -> None:
    """Use GBM's one-based F_CHAN independently of EBOUNDS labels."""
    if "F_CHAN" not in matrix.columns.names:
        return  # Legacy, already-dense single-matrix input.
    column = matrix.columns.names.index("F_CHAN") + 1
    origin = _gbm_f_chan_origin(matrix)
    shift = 1 - origin
    if shift:
        # Materialize all variable-length columns before editing one so
        # Astropy rebuilds their shared FITS heap consistently.
        for field in matrix.columns:
            if field.format.format in ("P", "Q"):
                matrix.data.field(field.name)
        starts = matrix.data["F_CHAN"]
        channel_count = int(matrix.header["DETCHANS"])
        scalar_starts = starts.ndim == 1 and starts.dtype.kind != "O"
        for row, groups in enumerate(matrix.data["N_GRP"]):
            if not groups:
                continue
            first = np.atleast_1d(starts[row])[:int(groups)]
            offsets = np.asarray([int(value) - origin for value in first])
            if np.any((offsets < 0) | (offsets >= channel_count)):
                raise ValueError("GBM F_CHAN lies outside the declared channel origin and range")
            if scalar_starts:
                starts[row] = offsets[0] + 1
            else:
                starts[row][:int(groups)] = offsets + 1
        if f"TLMAX{column}" in matrix.header:
            matrix.header[f"TLMAX{column}"] += shift
    matrix.header[f"TLMIN{column}"] = 1


def _normalize_single_gbm_response(hdul: Any, matrix: Any) -> None:
    hdul[0].header["DRM_NUM"] = 1
    matrix.name = "MATRIX"
    _rebase_gbm_f_chan(matrix)
    ebounds = hdul["EBOUNDS"]
    column = ebounds.columns.names.index("CHANNEL") + 1
    channel = ebounds.data["CHANNEL"]
    channel[:] = channel - int(channel[0]) + 1
    ebounds.header[f"TLMIN{column}"] = 1
    ebounds.header[f"TLMAX{column}"] = int(channel[-1])


def _rsp2_time_coordinate(rsp2: Any, value: float) -> float:
    """Map absolute or trigger-relative MET to the RSP2 time coordinate."""
    numeric = float(value)
    if not math.isfinite(numeric):
        raise ValueError("response time must be finite")
    low = float(np.min(np.asarray(rsp2.tstart, dtype=float)))
    high = float(np.max(np.asarray(rsp2.tstop, dtype=float)))
    candidates = [numeric]
    trigger = getattr(rsp2, "trigtime", None)
    if trigger is not None and math.isfinite(float(trigger)):
        relative = numeric - float(trigger)
        # Continuous GBM TTE/GTI times are absolute MET (~1e8--1e9 s),
        # whereas GbmRsp2 stores its DRM grid relative to TRIGTIME.  FITS
        # round-off at a response edge can be a few milliseconds, so retain
        # the relative value and let the interval caller clip it safely.
        if abs(numeric) > 1.0e6:
            return float(relative)
        candidates.append(relative)
    inside = [candidate for candidate in candidates if low <= candidate <= high]
    if inside:
        # Prefer the value already expressed in the compact RSP2 coordinate
        # when both candidates happen to lie in range.
        return float(inside[0])
    # A boundary can fall just outside a response due to FITS round-off.  Do
    # not silently select the first/last DRM for a wholly disjoint interval.
    nearest = min(candidates, key=lambda candidate: min(abs(candidate - low), abs(candidate - high)))
    if nearest < low - 1e-6 or nearest > high + 1e-6:
        raise ValueError(
            f"time {numeric} does not overlap RSP2 range [{low}, {high}]"
        )
    return float(np.clip(nearest, low, high))


def _rsp2_exposure_intervals(
    rsp2: Any,
    intervals: Sequence[tuple[float, float]],
) -> tuple[tuple[float, float], ...]:
    """Convert and clip absolute/relative intervals to the RSP2 coordinate."""
    if not intervals:
        return ()
    low = float(np.min(np.asarray(rsp2.tstart, dtype=float)))
    high = float(np.max(np.asarray(rsp2.tstop, dtype=float)))
    result: list[tuple[float, float]] = []
    for left, right in intervals:
        if not math.isfinite(float(left)) or not math.isfinite(float(right)) or float(right) <= float(left):
            raise ValueError("response time_intervals must contain increasing finite pairs")
        start = _rsp2_time_coordinate(rsp2, float(left))
        stop = _rsp2_time_coordinate(rsp2, float(right))
        if stop < start:
            raise ValueError("response time interval changes ordering after time conversion")
        start = max(low, start)
        stop = min(high, stop)
        if stop > start:
            result.append((start, stop))
    result.sort()
    merged: list[list[float]] = []
    for left, right in result:
        if merged and left <= merged[-1][1] + 1e-9:
            merged[-1][1] = max(merged[-1][1], right)
        else:
            merged.append([left, right])
    return tuple((float(left), float(right)) for left, right in merged)


def _rsp2_folded_rate(
    rsp: Any, *, photon_index: float, energy_band_keV: tuple[float, float] | None,
    channel_rule: ChannelRule,
) -> float:
    """Fold a unit-normalized power law through a GDT response for comparison."""
    emin, emax = (0.0, math.inf) if energy_band_keV is None else tuple(float(v) for v in energy_band_keV)
    if not 0.0 <= emin < emax:
        raise ValueError("energy_band_keV must be increasing and non-negative")
    channel_low = np.asarray(rsp.ebounds.low_edges(), dtype=float)
    channel_high = np.asarray(rsp.ebounds.high_edges(), dtype=float)
    mask = (np.ones(channel_low.shape, dtype=bool) if energy_band_keV is None
            else energy_channel_mask(channel_low, channel_high, (emin, emax), rule=channel_rule))
    if not np.any(mask):
        raise ValueError("energy_band_keV does not overlap response channels")

    def powerlaw(params: Sequence[float], energy: np.ndarray) -> np.ndarray:
        return float(params[0]) * np.power(np.asarray(energy, dtype=float), -float(params[1]))

    values = np.asarray(rsp.drm.fold_spectrum(powerlaw, [1.0, photon_index], channel_mask=mask), dtype=float)
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        raise ValueError("response folded rate is non-finite")
    return float(np.sum(finite))


def _exposure_weighted_rsp2(rsp2: Any, intervals: Sequence[tuple[float, float]]) -> Any:
    """Construct an exposure-weighted single DRM from an RSP2 object."""
    from gdt.core.data_primitives import ResponseMatrix

    if not intervals:
        raise ValueError("at least one interval is required for a weighted RSP2")
    reference = rsp2[0]
    boundaries = {float(value) for interval in intervals for value in interval}
    boundaries.update(float(value) for value in np.asarray(rsp2.tstart, dtype=float))
    boundaries.update(float(value) for value in np.asarray(rsp2.tstop, dtype=float))
    ordered = sorted(boundaries)
    weighted = np.zeros_like(np.asarray(reference.drm.matrix, dtype=float))
    total = 0.0
    for left, right in zip(ordered[:-1], ordered[1:], strict=True):
        overlap = sum(
            max(0.0, min(right, stop) - max(left, start))
            for start, stop in intervals
        )
        if overlap <= 0:
            continue
        center = 0.5 * (left + right)
        if getattr(rsp2, "num_drms", 1) == 1:
            matrix = np.asarray(reference.drm.matrix, dtype=float)
        else:
            matrix = np.asarray(rsp2.interpolate(center).drm.matrix, dtype=float)
        weighted += matrix * overlap
        total += overlap
    if total <= 0:
        raise ValueError("RSP2 intervals have no overlap with response DRMs")
    weighted /= total
    drm = ResponseMatrix(
        weighted,
        reference.drm.photon_bins.low_edges(),
        reference.drm.photon_bins.high_edges(),
        rsp2.ebounds.low_edges(),
        rsp2.ebounds.high_edges(),
    )
    cls = type(reference)
    trigger = getattr(reference, "trigtime", None)
    start = intervals[0][0] + trigger if trigger is not None else intervals[0][0]
    stop = intervals[-1][1] + trigger if trigger is not None else intervals[-1][1]
    headers = reference.headers.copy() if getattr(reference, "headers", None) is not None else None
    return cls.from_data(
        drm,
        start_time=float(start),
        stop_time=float(stop),
        trigger_time=trigger,
        headers=headers,
        detector=getattr(reference, "detector", None),
    )


def _select_rsp2_response(
    rsp2: Any,
    *,
    mid_met: float,
    time_intervals: Sequence[tuple[float, float]] | None,
    energy_band_keV: tuple[float, float] | None,
    channel_rule: ChannelRule,
    photon_index: float,
    midpoint_tolerance: float,
) -> tuple[Any, dict[str, Any]]:
    """Select midpoint or exposure-weighted response and report the gate."""
    midpoint_time = _rsp2_time_coordinate(rsp2, mid_met)
    rsp_low = float(np.min(np.asarray(rsp2.tstart, dtype=float)))
    rsp_high = float(np.max(np.asarray(rsp2.tstop, dtype=float)))
    if midpoint_time < rsp_low - 1e-6 or midpoint_time > rsp_high + 1e-6:
        raise ValueError(
            f"midpoint {mid_met} does not overlap RSP2 range "
            f"[{rsp_low}, {rsp_high}]"
        )
    midpoint_time = float(np.clip(midpoint_time, rsp_low, rsp_high))
    midpoint = rsp2[0] if getattr(rsp2, "num_drms", 1) == 1 else rsp2.interpolate(midpoint_time)
    metadata: dict[str, Any] = {
        "rsp2_time_coordinate": midpoint_time,
        "rsp2_trigger_time": getattr(rsp2, "trigtime", None),
        "rsp2_num_drms": int(getattr(rsp2, "num_drms", 1)),
        "gti_intervals_relative": None,
        "time_weighting": "midpoint_no_gti",
        "midpoint_relative_difference": None,
        "midpoint_approximation_allowed": False,
    }
    if not time_intervals:
        return midpoint, metadata
    intervals = _rsp2_exposure_intervals(rsp2, time_intervals)
    if not intervals:
        raise ValueError("time_intervals do not overlap the RSP2 response")
    weighted = _exposure_weighted_rsp2(rsp2, intervals)
    midpoint_rate, weighted_rate = (
        _rsp2_folded_rate(rsp, photon_index=photon_index, energy_band_keV=energy_band_keV,
                          channel_rule=channel_rule)
        for rsp in (midpoint, weighted)
    )
    relative_difference = abs(midpoint_rate - weighted_rate) / max(abs(weighted_rate), 1e-30)
    use_midpoint = relative_difference <= midpoint_tolerance
    metadata.update(
        {
            "gti_intervals_relative": [list(item) for item in intervals],
            "gti_exposure_s": float(sum(stop - start for start, stop in intervals)),
            "midpoint_folded_rate": midpoint_rate,
            "weighted_folded_rate": weighted_rate,
            "midpoint_relative_difference": float(relative_difference),
            "midpoint_approximation_allowed": bool(use_midpoint),
            "time_weighting": "midpoint_within_tolerance" if use_midpoint else "exposure_weighted",
        }
    )
    return (midpoint if use_midpoint else weighted), metadata
