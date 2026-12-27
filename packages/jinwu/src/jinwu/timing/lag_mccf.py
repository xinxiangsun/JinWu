"""Modified cross-correlation on overlapping complete windows of native counts."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from astropy import units as u
from astropy.table import Table

from ._lag_counts import NativeCounts
from ._lag_profile import PeakProfile
from ._lag_stability import _summarize_scales, _variability
from .lags import SpectralLagResult, _bands_keV, _ccf, _lag_status, _peak_diagnostics


@dataclass(frozen=True, slots=True)
class MCCFResult:
    """Native measurement, selected pairs, all widths and MCCF curves.

    Columns of ccf['ccf'] follow the rows of scales, in pair then width
    order. Each pairs row gives the width chosen before quality screening,
    with the range of measured lags across widths. The range describes
    sensitivity to the integration scale, not a confidence interval.
    """

    source: SpectralLagResult
    bands: Table
    pairs: Table
    scales: Table
    ccf: Table


def _steps(value, dt, name):
    ratio = u.Quantity(value).to_value(u.s) / dt
    if (
        not np.all(np.isfinite(ratio))
        or np.any(ratio < 0.5)
        or np.any(ratio >= 2**63)
        or not np.allclose(ratio, np.rint(ratio), rtol=0, atol=1e-7)
    ):
        raise ValueError(f"{name} must be a positive integer multiple of the native time bin")
    return np.rint(ratio).astype(np.int64)


def _prefix(x):
    sums = np.empty((*x.shape[:-1], x.shape[-1] + 1))
    sums[..., 0] = 0.0
    np.cumsum(x, axis=-1, out=sums[..., 1:])
    return sums


def _phase_series(rates, width, subtract_mean):
    """Interleave equal-weight, unit-norm phases for one zero-padded FFT.

    Phase r contains starts r, r+width, ... . Only the last *row* of
    the reshape may be incomplete. Its padded entries have zero weight.
    """
    n = rates.shape[-1]
    pad = -n % width
    values = np.zeros((*rates.shape[:-1], n + pad))
    values[..., :n] = rates
    phases = values.reshape(*values.shape[:-1], -1, width)
    raw_norm = np.linalg.norm(phases, axis=-2, keepdims=True)
    if subtract_mean:
        size = phases.shape[-2] - (np.arange(width) >= width - pad)
        phases -= phases.sum(axis=-2, keepdims=True) / size
        values[..., n:] = 0.0
    norms = np.linalg.norm(phases, axis=-2, keepdims=True) if subtract_mean else raw_norm
    # Dropping a flat phase would silently change the phase weights.
    valid = np.all(norms > 1e-12 * raw_norm, axis=(-2, -1))
    np.divide(phases, norms, out=phases, where=norms > 0)
    values[~valid] = 0.0
    return values[..., :n]


@dataclass(frozen=True, slots=True)
class _Grid:
    """Fixed observing geometry shared by the measurement and all draws."""

    live: np.ndarray
    widths: np.ndarray
    shifts: np.ndarray
    ref: np.ndarray
    band: np.ndarray
    subtract_mean: bool

    def windows(self, net):
        """Complete-window net rates, preserving every native start."""
        total, exposure = _prefix(net), _prefix(self.live)
        for m in self.widths:
            yield m, (total[..., m:] - total[..., :-m]) / (exposure[m:] - exposure[:-m])

    def curves(self, net):
        """Map (..., bands, native bins) to (..., pairs, widths, lags)."""
        rows = []
        for m, rates in self.windows(net):
            values = _phase_series(rates, m, self.subtract_mean)
            rows.append(_ccf(values, self.ref, self.band, self.shifts))
        return np.stack(rows, axis=-2)


def _grid(source, widths, lag_step, subtract_mean):
    dt = source.pairs.meta["dt_s"]
    live = source.lightcurves["exposure"].quantity.to_value(u.s)
    start, stop = (source.lightcurves[k].quantity.to_value(u.s) for k in ("start", "stop"))
    if not isinstance(subtract_mean, (bool, np.bool_)):
        raise ValueError("subtract_mean must be a boolean")
    if (
        not np.isfinite(dt)
        or dt <= 0
        or np.any(live > dt * (1 + 1e-8))
        or not np.allclose(stop - start, dt, rtol=1e-8, atol=0)
        or not np.allclose(np.diff(start), dt, rtol=1e-8, atol=0)
    ):
        raise ValueError("Expected a continuous uniform native time grid")
    m = np.sort(np.atleast_1d(_steps(widths, dt, "widths")))
    if m.ndim != 1 or not len(m) or len(np.unique(m)) != len(m):
        raise ValueError("Supply one or more distinct integration widths")
    stride = _steps(lag_step, dt, "lag_step")
    if np.ndim(stride):
        raise ValueError("lag_step must be a scalar")
    radius = int(np.floor(source.pairs.meta["max_lag_s"] / (dt * stride) + 1e-10))
    if radius < 1 or len(live) - m[-1] + 1 - radius * stride < 2 * m[-1]:
        raise ValueError("Cover a lag step and leave two overlapping windows per phase at the search limit")
    shifts = np.arange(-radius, radius + 1) * stride
    ref, band = (source.pairs[k].value for k in ("reference", "band"))
    if (
        not len(ref)
        or len(ref) != source.ccf["ccf"].shape[-1]
        or not np.array_equal(source.bands["band"], np.arange(len(source.bands)))
        or np.any(ref == band)
        or min(ref.min(), band.min()) < 0
        or max(ref.max(), band.max()) >= len(source.bands)
        or len(np.unique(np.sort(np.stack([ref, band], axis=1)), axis=0)) != len(ref)
    ):
        raise ValueError("Expected distinct pairs of valid band indices")
    _bands_keV(np.column_stack([source.bands[k].quantity.to_value(u.keV) for k in ("emin", "emax")]) * u.keV)
    return _Grid(live, m, shifts, ref, band, bool(subtract_mean))


def mccf(
    result: SpectralLagResult,
    *,
    widths: u.Quantity,
    lag_step: u.Quantity | None = None,
    subtract_mean: bool = True,
) -> MCCFResult:
    """Measure spectral lags at one or more integration widths.

    Parameters
    ----------
    result : SpectralLagResult
        Native disjoint ON/OFF bins from spectral_lags or an instrument
        adapter. Uses its search window, pairs and resampling settings.
        Rechecks variability jointly over the requested widths.
    widths : Quantity
        Integration times, each a positive multiple of the native bin.
        At each width use every possible start on the native time grid.
    lag_step : Quantity, optional
        Search increment. Defaults to the native bin. Coarser integer
        multiples are allowed independently of the integration widths.
    subtract_mean : bool
        Subtract each phase mean (Li et al., astro-ph/0407458, Eq. 11).
        For a finite burst window this can pull a peak towards zero,
        even for two identical pulses separated by a constant delay.
        False retains the transient baseline convention of spectral_lags.

    Returns
    -------
    MCCFResult
        Observer-frame lags in seconds, positive if the reference is later.
        Each phase uses complete windows, net counts divided by summed
        live time, a full-phase norm and linear zero padding. The phase
        average is evaluated before finding the peak. Selection maximizes
        peak minus zero-lag MCCF over widths. Use calibrate_lags for
        uncertainty and for tests accounting for this search.
    """
    dt = result.pairs.meta["dt_s"]
    step = dt * u.s if lag_step is None else lag_step
    grid = _grid(result, widths, step, subtract_mean)
    data = NativeCounts.from_result(result)
    bands = result.bands.copy()
    bands["multiscale_tail"] = _variability(data, grid, result.pairs.meta)
    return _measure(result, bands, grid, data)


def _measure(result, bands, grid, data):
    dt = result.pairs.meta["dt_s"]
    cube = grid.curves(data.net)
    shifts = grid.shifts
    step = float(dt * shifts[len(shifts) // 2 + 1])
    corr = cube.reshape(-1, len(shifts))
    profile = PeakProfile.fit(corr)
    lag = profile.lag * step
    second, secondary, _ = _peak_diagnostics(corr, shifts * dt, None)
    ref, band = (np.repeat(indices, len(grid.widths)) for indices in (grid.ref, grid.band))
    status = _lag_status(
        bands, ref, band, profile.height, profile.edge, profile.tied, tail=bands["multiscale_tail"].value
    )
    at_zero = corr[:, len(shifts) // 2]
    scales = Table(
        dict(
            reference=ref,
            band=band,
            width=np.tile(grid.widths, len(grid.ref)) * dt * u.s,
            status=status,
            lag=np.where(status == "ok", lag, np.nan) * u.s,
            peak_ccf=profile.height,
            zero_ccf=at_zero,
            gain=profile.gain,
            second_shift=second * u.s,
            second_ccf=secondary,
        )
    )
    scales.meta = result.pairs.meta.copy()
    scales.meta.update(
        ccf="phase-averaged MCCF",
        subtract_mean=grid.subtract_mean,
        estimand="interpolated peak of the noiseless MCCF at each width",
        lag_step_s=step,
        widths_s=(grid.widths * dt).tolist(),
        selection="largest interpolated peak minus zero, shortest width on a tie",
        uncertainty="uncalibrated",
    )
    summary = _summarize_scales(scales, len(grid.widths))
    table = Table(dict(shift=shifts * dt * u.s, ccf=corr.T))
    return MCCFResult(result, bands, summary, scales, table)


def _checked_inputs(scan):
    """Reconstruct the deterministic search before using mutable result tables."""
    meta = scan.scales.meta
    grid = _grid(scan.source, meta["widths_s"] * u.s, meta["lag_step_s"] * u.s, meta["subtract_mean"])
    data = NativeCounts.from_result(scan.source)
    measured = _measure(scan.source, scan.bands, grid, data)
    for actual, expected in (
        (scan.bands, scan.source.bands),
        (scan.pairs, measured.pairs),
        (scan.scales, measured.scales),
        (scan.ccf, measured.ccf),
    ):
        for col in expected.colnames:
            if (
                col not in actual.colnames
                or actual[col].unit != expected[col].unit
                or not np.array_equal(
                    actual[col].value, expected[col].value, equal_nan=expected[col].dtype.kind == "f"
                )
            ):
                raise ValueError("Calibrate the complete unmodified MCCF search and native counts")
    return grid, data
