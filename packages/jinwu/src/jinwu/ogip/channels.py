"""Detector channel selection shared by grouping, native spectra and responses."""

from __future__ import annotations

from typing import Literal, get_args

import numpy as np

ChannelRule = Literal["contained", "overlap"]
CHANNEL_RULES = get_args(ChannelRule)


def energy_channel_mask(
    low: np.ndarray, high: np.ndarray, band: tuple[float, float], *,
    rule: ChannelRule,
) -> np.ndarray:
    """Select detector bins at stored precision. All energies must use the same unit."""
    lo, hi = band
    if not np.isfinite(hi) or not 0 <= lo < hi:
        raise ValueError("Expected finite, increasing energy limits")
    low, high = np.asarray(low), np.asarray(high)
    if low.shape != high.shape:
        raise ValueError("Energy bounds must have the same shape")
    if rule not in CHANNEL_RULES:
        raise ValueError(f"Unsupported spectral channel rule: {rule!r}")
    # Round each limit to the precision of the edge it is compared with.
    # A tabulated float32 edge such as 0.7 must match a request for 0.7.
    left, right = (low, high) if rule == "contained" else (high, low)
    if left.dtype.kind == "f":
        lo = left.dtype.type(lo)
    if right.dtype.kind == "f":
        hi = right.dtype.type(hi)
    valid = np.isfinite(low) & np.isfinite(high) & (high > low)
    if rule == "contained":
        return valid & (low >= lo) & (high <= hi)
    return valid & (high > lo) & (low < hi)


def channel_mask_for_band(
    ebounds, band_keV: tuple[float, float], *, rule: ChannelRule = "contained",
) -> np.ndarray:
    """Select complete or overlapping channels on an OGIP EBOUNDS HDU, in keV.

    Compare at the precision of the stored energy columns. The boolean mask
    follows CHANNEL order and must identify one nonempty consecutive range.
    """
    if any((ebounds.columns[k].unit or "").lower() != "kev" for k in ("E_MIN", "E_MAX")):
        raise ValueError("Expected RMF EBOUNDS in keV")
    data = ebounds.data
    channels, low, high = data["CHANNEL"], data["E_MIN"], data["E_MAX"]
    if (channels.ndim != 1 or not len(channels) or channels.dtype.kind not in "iu"
            or low.shape != channels.shape or high.shape != channels.shape
            or np.any(np.diff(channels.astype(int)) != 1)
            or not np.all(np.isfinite(low) & np.isfinite(high) & (high > low))
            or np.any(low[1:] < high[:-1])):
        raise ValueError("Invalid RMF EBOUNDS channel grid")
    selected = energy_channel_mask(low, high, band_keV, rule=rule)
    channel_column = ebounds.columns.names.index("CHANNEL") + 1
    if (ebounds.header.get("DETCHANS", len(channels)) != len(channels)
            or ebounds.header.get(f"TLMIN{channel_column}", channels[0]) != channels[0]):
        raise ValueError("RMF EBOUNDS CHANNEL values disagree with DETCHANS or TLMIN")
    if not selected.any():
        kind = "complete" if rule == "contained" else "overlapping"
        raise ValueError(f"No {kind} response channels in {band_keV} keV")
    return selected


def _quality(spectrum):
    if "QUALITY" in spectrum.columns.names:
        return np.array(spectrum.data["QUALITY"], dtype=np.int16)
    return np.full(len(spectrum.data), spectrum.header.get("QUALITY", 0), dtype=np.int16)


def _set_quality(hdus, quality):
    """Update a Type I PHA in memory without changing grouping or counts."""
    from astropy.io import fits

    spectrum = hdus["SPECTRUM"]
    spectrum.header.pop("QUALITY", None)
    if "QUALITY" in spectrum.columns.names:
        spectrum.data["QUALITY"] = quality
    else:
        column = fits.Column(name="QUALITY", format="I", array=quality)
        spectrum = fits.BinTableHDU.from_columns(spectrum.columns + fits.ColDefs([column]),
                                                 header=spectrum.header, name="SPECTRUM")
        hdus[hdus.index_of("SPECTRUM")] = spectrum
    return spectrum
