"""Detector inputs for a shape scan, with no upper-limit or mission policy."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import astropy.units as u
import numpy as np

from jinwu.ogip.channels import energy_channel_mask
from jinwu.statistics._counts import _as_count_array
from jinwu.utils._units import _values

from .count_data import _path_provenance
from .folding import _prepare_response, _read_matrix
from .parameters import _prepared_spectrum_key, _validate_energy_band
from .prepared import UpperLimitObservation, _resolve_prepared_spectra


@dataclass(frozen=True, slots=True)
class ScanSpectrum:
    """A selected, ungrouped count spectrum with an explicit background model.

    Use this for arrays, including detectors with different fit bands.
    For files you can pass a PreparedSpectrum directly to profile_scan.

    observation
        Raw source-region counts in the selected response channels, positive
        exposure (s), response path and optionally a full-grid channel_mask in
        metadata. Omit unit_source_counts. Supply raw OFF counts and alpha
        (ON/OFF exposure-area ratio), a fixed background expectation, or
        a Gaussian background measurement with sigma or covariance in ON counts.
    energy_band
        Detector energy band as a Quantity or pair in keV. The explicit
        channel mask, when supplied, is authoritative.
    background_likelihood
        poisson_onoff, known_background or poisson_gaussian_profile.
    matrix_includes_area
        True for a full RSP. Otherwise supply a separate ARF.
    fractional_background_systematic
        Optional independent fractional error on each Gaussian background bin.
    """

    observation: UpperLimitObservation
    energy_band: tuple[float, float] | u.Quantity
    background_likelihood: Literal["poisson_onoff", "known_background", "poisson_gaussian_profile"]
    matrix_includes_area: bool = False
    fractional_background_systematic: float | None = None

    def __post_init__(self):
        obs = self.observation
        if not str(obs.name).strip() or obs.response_path is None:
            raise ValueError("A count spectrum requires a name and response_path")
        if obs.unit_source_counts is not None:
            raise ValueError("A shape scan must refold the model. Omit fixed unit_source_counts")
        if self.matrix_includes_area == (obs.arf_path is not None):
            raise ValueError("Choose one full RSP or an RMF plus ARF")
        _as_count_array(obs.source_counts, "source_counts")
        errors = (obs.background_sigma is not None) + (obs.background_covariance is not None)
        if self.background_likelihood == "poisson_onoff":
            if obs.background_counts is None or obs.alpha is None or obs.background_model is not None:
                raise ValueError("poisson_onoff requires raw background_counts and alpha only")
            _as_count_array(obs.background_counts, "background_counts")
        elif self.background_likelihood in {"known_background", "poisson_gaussian_profile"}:
            if obs.background_model is None or obs.background_counts is not None or obs.alpha is not None:
                raise ValueError("Supply background_model in ON counts, without OFF counts or alpha")
        else:
            raise ValueError("Unsupported count background likelihood. Net rates are not Poisson data")
        fractional = self.fractional_background_systematic
        if self.background_likelihood == "poisson_gaussian_profile":
            if errors != 1:
                raise ValueError("Supply exactly one background_sigma or background_covariance")
            if fractional is not None and not 0 <= fractional < np.inf:
                raise ValueError("The fractional background uncertainty must be finite and nonnegative")
        elif errors or fractional not in (None, 0):
            raise ValueError("Only a Gaussian background accepts errors or systematic uncertainty")


def _check_pha(pha):
    """Reject corrections that cannot be inferred from one scalar live exposure."""
    if not 0 < (pha.exposure or 0) < np.inf or not 0 < (pha.backscal or 0) < np.inf:
        raise ValueError(f"{pha.path} requires positive EXPOSURE and BACKSCAL")
    if pha.areascal not in (None, 1) or {"AREASCAL", "BACKSCAL"} & set(pha.columns):
        raise ValueError("A scan requires unit AREASCAL and scalar BACKSCAL")
    sys_err = (pha.raw_spectrum_columns or {}).get("SYS_ERR", pha.header.get("SYS_ERR", 0))
    if np.any(np.asarray(sys_err) != 0) or str(pha.header.get("CORRFILE", "")).lower() not in ("", "none"):
        raise ValueError("Explicitly handle SYS_ERR and correction files before scanning")
    if "POISSERR" not in pha.header:
        raise ValueError(f"Missing POISSERR in {pha.path}. Use prepare_ogip_spectrum to declare it")


def _groups(spectrum, response, source, background):
    """Apply QUALITY to whole source groups, selecting the same response columns."""
    channel = source.channels
    if (channel.ndim != 1 or not channel.size or np.any(np.diff(channel) <= 0)
            or not np.array_equal(channel, background.channels)):
        raise ValueError("Expected aligned increasing source and background PHA channels")
    labels = response.channel
    if labels is None or not labels.size or np.any(np.diff(labels) != 1):
        raise ValueError("A prepared spectrum requires consecutive response EBOUNDS channels")
    indices = channel - labels[0]
    if indices[0] < 0 or indices[-1] >= labels.size:
        raise ValueError("PHA channels outside response EBOUNDS")
    flags = source.grouping
    if flags is None:
        flags = np.ones(channel.size, dtype=int)
    if flags[0] == -1 or not np.all(np.isin(flags, [-1, 0, 1])):
        raise ValueError("Invalid OGIP GROUPING flags")
    starts = np.flatnonzero(flags != -1)
    ends = np.r_[starts[1:], channel.size] - 1
    good = np.ones(channel.size, dtype=bool)
    for pha in source, background:
        if pha.quality is not None:
            good &= pha.quality == 0
        elif pha.header.get("QUALITY", 0) != 0:
            raise ValueError(f"No good channels in {pha.path}")
    keep = np.logical_and.reduceat(good, starts)
    if spectrum.group_channel_range is not None:
        left, right = spectrum.group_channel_range
        keep &= (channel[starts] >= left) & (channel[ends] <= right)
    if spectrum.group_channel_range is None or spectrum.channel_rule is None:
        keep &= energy_channel_mask(
            response.e_min[indices[starts]], response.e_max[indices[ends]],
            spectrum.energy_range_keV, rule=spectrum.channel_rule or "overlap",
        )
    if not keep.any():
        raise ValueError("No good PHA groups in the selected energy band")
    if (spectrum.group_channel_range is not None and spectrum.channel_rule is not None
            and spectrum.grouped_bins is not None and keep.sum() != spectrum.grouped_bins):
        raise ValueError("Number of selected groups differs from the prepared spectrum")
    sizes = ends - starts + 1
    selected = np.repeat(keep, sizes)
    mask = np.zeros(labels.size, dtype=bool)
    mask[indices[selected]] = True
    return mask, selected, np.cumsum(sizes[keep]) - sizes[keep]


def _from_prepared(spectrum):
    from jinwu.io import read_pha

    if spectrum.background_pha is None or spectrum.rmf is None:
        raise ValueError("A prepared scan needs a background PHA and response")
    source = read_pha(spectrum.grouped_pha)
    background = read_pha(spectrum.background_pha)
    _check_pha(source)
    _check_pha(background)
    if not source.header["POISSERR"]:
        raise ValueError("A count scan requires a Poisson source spectrum, not net rates")
    full = spectrum.rsp is not None
    matrix = _read_matrix(spectrum.rmf, full)
    mask, selected, starts = _groups(spectrum, matrix, source, background)
    on = _as_count_array(source.counts[selected], "source_counts")
    scale = source.exposure * source.backscal / (background.exposure * background.backscal)
    if background.header["POISSERR"]:
        likelihood = "poisson_onoff"
        off = _as_count_array(background.counts[selected], "background_counts")
        fields = dict(background_counts=np.add.reduceat(off, starts), alpha=scale)
    else:
        likelihood = "poisson_gaussian_profile"
        if background.stat_err is None:
            raise ValueError("Expected STAT_ERR on a Gaussian background")
        sigma = background.stat_err[selected]
        if background.rate is not None:
            sigma = sigma * background.exposure
        if np.any(sigma <= 0) or not np.all(np.isfinite(sigma)):
            raise ValueError("Each selected Gaussian background STAT_ERR must be positive and finite")
        fields = dict(
            background_model=scale * np.add.reduceat(background.counts[selected], starts),
            background_sigma=scale * np.sqrt(np.add.reduceat(sigma**2, starts)),
        )
    obs = UpperLimitObservation(
        _prepared_spectrum_key(spectrum), source_counts=np.add.reduceat(on, starts),
        response_path=spectrum.rmf, arf_path=spectrum.arf, exposure_s=source.exposure,
        metadata={
            "instrument": spectrum.instrument, "channel_mask": mask, "group_starts": starts,
            "preparation": list(spectrum.diagnostics),
            "channel_rule": spectrum.channel_rule or "overlap",
            "group_channel_range": spectrum.group_channel_range,
            "source_pha": _path_provenance(str(spectrum.grouped_pha)),
            "background_pha": _path_provenance(str(spectrum.background_pha)),
            "background_scale": scale, "background_exposure_s": background.exposure,
            "time": {k: source.header.get(k) for k in ("TIMESYS", "TSTART", "TSTOP", "TIMEUNIT")},
        }, **fields,
    )
    return ScanSpectrum(obs, spectrum.energy_range_keV, likelihood, full), matrix, starts


def _scan_spectra(spectra, order, *, arf_mode="bin", transmission=None, bin_transmission=None):
    """Read each response once, keeping group boundaries on selected channels."""
    if not isinstance(spectra, Sequence) or isinstance(spectra, (bytes, str)):
        spectra = [spectra]
    if not spectra:
        raise ValueError("A scan needs at least one spectrum")
    seen = set()
    for item in spectra:
        group = [item] if isinstance(item, ScanSpectrum) else _resolve_prepared_spectra(
            item, caller="profile_scan",
        )
        for entry in group:
            if isinstance(entry, ScanSpectrum):
                spec, starts = entry, None
                matrix = _read_matrix(spec.observation.response_path, spec.matrix_includes_area)
            else:
                spec, matrix, starts = _from_prepared(entry)
            obs = spec.observation
            if obs.name in seen:
                raise ValueError("Spectrum names must be unique. Set a spectrum_key for each input")
            seen.add(obs.name)
            band = _validate_energy_band(_values(spec.energy_band, u.keV, "energy_band"))
            response = _prepare_response(
                obs, matrix, band, spec.matrix_includes_area, order, arf_mode=arf_mode,
                transmission=transmission, bin_transmission=bin_transmission, group_starts=starts,
            )
            yield spec, response, band
