"""Observer-frame spectral lags of an isolated transient on a common time grid."""

from __future__ import annotations

from dataclasses import dataclass, fields
from itertools import combinations
from numbers import Integral
from pathlib import Path

import numpy as np
from astropy import units as u
from astropy.table import Table
from jinwu.statistics.model_comparison import (
    _as_count_array,
    empirical_tail_probability,
)
from scipy.fft import irfft, next_fast_len, rfft
from scipy.signal import find_peaks

_MIN_NET_SNR = 3.0
_MAX_CONSTANT_TAIL = 0.01
_MIN_VALID = 0.8


@dataclass(frozen=True, slots=True)
class SpectralLagResult:
    """Lag estimates and the data needed to inspect them.

    Each row of pairs identifies a reference and comparison band by their
    zero-based indices in bands. Columns of the CCF and simulation matrices
    follow that same pair order. A simulation row shares a single draw of
    each band across all pairs. Only status='ok' rows report a lag.
    The Monte Carlo quantiles describe peak scatter conditional on the
    chosen binning, background, exposure and search window.
    """

    bands: Table
    lightcurves: Table
    pairs: Table
    ccf: Table
    simulations: Table

    def write(self, directory: str | Path, *, overwrite: bool = False) -> None:
        """Write the five tables as ECSV with units and analysis metadata."""
        root = Path(directory)
        root.mkdir(parents=True, exist_ok=True)
        paths = {f.name: root / f"{f.name}.ecsv" for f in fields(self)}
        for path in paths.values():
            if path.exists() and not overwrite:
                raise FileExistsError(path)
        for name, path in paths.items():
            getattr(self, name).write(path, overwrite=overwrite)

    @classmethod
    def read(cls, directory: str | Path) -> SpectralLagResult:
        """Reload the saved tables, preserving column units and the shared draws."""
        return cls(**{f.name: Table.read(Path(directory) / f"{f.name}.ecsv") for f in fields(cls)})


def _time_grid(time_edges):
    edges = u.Quantity(time_edges).to_value(u.s)
    if edges.ndim != 1 or edges.size < 5 or not np.isfinite(edges).all():
        raise ValueError("Expected finite edges for at least four time bins")
    step = (edges[-1] - edges[0]) / (edges.size - 1)
    if step <= 0 or not np.allclose(np.diff(edges), step, rtol=1e-8, atol=0):
        raise ValueError("Use a uniform increasing time grid in seconds relative to one T0")
    return edges, step


def _bands_keV(bands):
    limits = u.Quantity(bands).to_value(u.keV)
    if (limits.ndim != 2 or limits.shape[0] < 2 or limits.shape[1] != 2
            or not np.isfinite(limits).all() or np.any(limits < 0)
            or np.any(limits[:, 0] >= limits[:, 1])):
        raise ValueError("Expected at least two finite energy bands with increasing bounds")
    ordered = limits[np.argsort(limits[:, 0])]
    if np.any(ordered[1:, 0] < ordered[:-1, 1]):
        raise ValueError("Energy bands must be disjoint, including the reference band")
    return limits


def _counts(values, name):
    if np.any(getattr(values, "mask", False)):
        raise ValueError(f"Masked {name} are not observed counts")
    if getattr(values, "unit", None) is not None:
        values = u.Quantity(values).to_value(u.ct)
    return _as_count_array(values, name).reshape(np.shape(values))


def _lightcurves(counts, off_counts, alpha, off_weights, edges, energy, live):
    """Align raw inputs and preserve the OFF-to-ON projection for resampling."""
    nb, nt = len(energy), len(live)
    if np.shape(counts) != (nb, nt) or np.ndim(off_counts) != 2 or np.shape(off_counts)[0] != nb:
        raise ValueError("Expected raw ON and OFF arrays with one row per band")
    on = _counts(counts, "counts")
    off = _counts(off_counts, "off_counts")
    if (alpha is None) == (off_weights is None):
        raise ValueError("Supply either spatial alpha or temporal off_weights")
    if alpha is not None:
        scale = np.broadcast_to(u.Quantity(alpha).to_value(u.one), (nb,))
        if off.shape != on.shape or not np.isfinite(scale).all() or np.any(scale <= 0):
            raise ValueError("Expected aligned OFF counts with positive, finite ON/OFF scaling")

        def project(values):
            return values * scale[:, None]

        variance = off.sum(axis=1) * scale**2
    else:
        weights = u.Quantity(off_weights).to_value(u.one)
        if (weights.shape != (off.shape[1], nt) or not np.isfinite(weights).all()
                or np.any(weights < 0) or np.any(weights.sum(axis=0) <= 0)):
            raise ValueError("Expected nonnegative OFF weights mapping control windows to every bin")

        def project(values):
            return values @ weights

        # A temporal OFF observation is shared. Sum its coefficients before
        # squaring to include the covariance of the predicted background.
        variance = off @ weights.sum(axis=1)**2

    background = project(off)
    rates = (on - background) / live
    on_sum = on.sum(axis=1)
    net = on_sum - background.sum(axis=1)
    noise = np.sqrt(on_sum + variance)
    contrast = np.divide(net, noise, out=np.zeros(nb), where=noise > 0)
    info = Table(dict(band=np.arange(nb), emin=energy[:, 0] * u.keV, emax=energy[:, 1] * u.keV,
                      on=on_sum, off=off.sum(axis=1), net=net, noise=noise, net_snr=contrast))
    curves = Table(dict(start=edges[:-1] * u.s, stop=edges[1:] * u.s, exposure=live * u.s,
                        on=on.T, expected_background=background.T, net_rate=rates.T * u.ct / u.s))
    if alpha is not None:
        curves["off"] = off.T
        info["alpha"] = scale
    else:
        curves["off_weights"] = weights.T
        info["off_by_window"] = off
    return on, off, project, info, curves


def _ccf(rates, ref, band, shifts):
    """Band (1997) non-mean-subtracted linear CCF, with full-window norms."""
    # The zero padding prevents the last time bin wrapping into the first.
    size = next_fast_len(2 * rates.shape[-1] - 1, real=True)
    norm = np.linalg.norm(rates, axis=-1, keepdims=True)
    unit = np.divide(rates, norm, out=np.zeros_like(rates), where=norm > 0)
    fft = rfft(unit, size)
    product = fft[..., ref, :] * fft[..., band, :].conj()
    result = irfft(product, size)[..., shifts]
    variable = np.ptp(rates, axis=-1) > 1e-12 * norm[..., 0]
    result[~(variable[..., ref] & variable[..., band])] = np.nan
    return result


def _peaks(ccf, shifts, step):
    """Locate unique positive maxima and interpolate only inside the grid."""
    index = np.argmax(ccf, axis=-1)
    boundary = (index == 0) | (index == len(shifts) - 1)
    peak = np.max(ccf, axis=-1)
    tied = np.sum(np.isclose(ccf, peak[..., None], rtol=1e-12, atol=1e-14), axis=-1) > 1
    unique = (peak > 0) & ~tied
    valid = unique & ~boundary
    # Offset of a parabola through the largest sample and its two neighbours.
    ix = index[valid]
    rows = ccf[valid]
    ii = np.arange(len(ix))
    left, right = rows[ii, ix - 1], rows[ii, ix + 1]
    offset = (right - left) / (2 * (2 * peak[valid] - left - right))
    lag = np.full(peak.shape, np.nan)
    lag[valid] = (shifts[ix] + offset) * step
    return lag, peak, unique & boundary, tied


def _peak_diagnostics(ccf, grid, draws):
    """Compare distinct local maxima and count trials within one grid step."""
    second = np.full(len(ccf), np.nan)
    height = np.full(len(ccf), np.nan)
    near = np.full(len(ccf), np.nan)
    for i, row in enumerate(ccf):
        peaks, _ = find_peaks(row)
        peaks = peaks[row[peaks] > 0]
        if not len(peaks) or row[peaks].max() != row.max():
            continue
        best, *others = peaks[np.argsort(row[peaks])[::-1]]
        if others:
            second[i] = grid[others[0]]
            height[i] = row[others[0]]
        if np.count_nonzero(np.isclose(row, row[best], rtol=1e-12, atol=1e-14)) == 1:
            # Rounding the interpolated peak to its nearest bin recovers
            # the winning discrete sample. Invalid trials do not count.
            near[i] = np.mean(np.abs(draws[:, i] - grid[best]) < 1.5 * (grid[1] - grid[0]))
    return second, height, near


def _simulate(on, off, project, live, ref, band, shifts, step, n, seed):
    """Resample the data and a constant source at the observed mean net rate.

    Retain the measured background time dependence under the constant-source
    null. Each trial uses the same projected OFF noise for both comparisons.
    """
    # Separate streams keep ON draws identical across background choices.
    on_rng, off_rng, null_rng = map(np.random.default_rng, np.random.SeedSequence(seed).spawn(3))
    mean_off = project(off)
    net = on - mean_off
    constant = np.maximum(net.sum(axis=1, keepdims=True), 0) * (live / live.sum()) + mean_off
    observed = np.var(net / live, axis=1)
    null_variance = np.empty((n, len(on)))
    samples = np.empty((n, len(ref)))
    hits = np.zeros(len(ref), dtype=int)
    # Limit working memory independently of the number of bootstrap trials.
    batch = max(1, min(128, 500_000 // ((len(on) + len(ref)) * len(live))))
    for start in range(0, n, batch):
        part = samples[start:start + batch]
        trial = on_rng.poisson(on, (len(part), *on.shape))
        background = project(off_rng.poisson(off, (len(part), *off.shape)))
        corr = _ccf((trial - background) / live, ref, band, shifts)
        part[:], _, edge, _ = _peaks(corr, shifts, step)
        simulated = null_rng.poisson(constant, trial.shape)
        null_variance[start:start + batch] = np.var((simulated - background) / live, axis=-1)
        hits += edge.sum(axis=0)
    tail = [empirical_tail_probability(values, v).p_hat
            for values, v in zip(null_variance.T, observed, strict=True)]
    return samples, hits / n, np.asarray(tail)


def spectral_lags(
    counts, *, time_edges: u.Quantity, bands: u.Quantity, exposure: u.Quantity,
    off_counts, max_lag: u.Quantity, alpha=None, off_weights=None, reference: int | None = 0,
    n_simulations: int = 1000, seed: int = 0,
) -> SpectralLagResult:
    """Measure count-rate delays with a non-mean-subtracted cross-correlation.

    Positive lag means the reference is later: CCF(k) is proportional to
    sum_i rate[band, i] * rate[reference, i+k]. Use a single transient,
    a common clock, disjoint channels and a continuous, uniformly binned
    window. No lag or energy is transformed to the source frame.

    Parameters
    ----------
    counts : array-like
        Raw ON counts of shape (bands, bins), including the background.
    time_edges, bands, exposure : Quantity
        Common bin edges relative to T0, measured energy limits (bands, 2)
        and live times (bins,). Use time and energy units, e.g. s and keV.
    off_counts : array-like
        Raw independent OFF counts. Supply one per ON bin for simultaneous
        OFF, or one per independent control window for temporal OFF.
    alpha : float or array-like, optional
        Spatial OFF-to-ON ratio including exposure and area, scalar or per
        band. It must hold in every time bin. Supply alpha or off_weights.
    off_weights : array-like, optional
        Temporal background weights (control windows, time bins). The
        expected background in the ON window is off_counts @ off_weights.
        A single OFF realization is projected across all bins in each trial.
    max_lag : Quantity
        Symmetric search radius. Only integer shifts within it are scanned.
    reference : int or None
        Zero-based band index. None compares all i < j with i as reference.
    n_simulations, seed : int
        Number of Poisson resamples of observed ON and OFF, and RNG seed.

    Returns
    -------
    SpectralLagResult
        A three-point quadratic interpolation of each interior peak and
        diagnostic 16/50/84 percentiles of the resampled peak positions.
        Weak bands (net counts / propagated counting noise below 3), tied,
        nonpositive, flat or edge peaks, and fewer than 80% valid simulations
        have no reported lag. Also require each net rate variance to exceed
        that of a constant source (add-one simulation tail at most 0.01).
        This diagnostic uses plug-in Poisson means. It is not a calibrated
        detection probability. The secondary peak is a grid location.
        near_fraction counts all trials peaking within one grid bin of
        the observed maximum. These checks do not test zero lag. See
        Bernardini et al. (2015), arXiv:1410.5216, Eq. 1 for the CCF.
    """
    edges, step = _time_grid(time_edges)
    energy = _bands_keV(bands)
    nb, nt = len(energy), len(edges) - 1
    live = u.Quantity(exposure).to_value(u.s)
    if (live.shape != (nt,) or not np.isfinite(live).all()
            or np.any(live <= 0) or np.any(live > step * (1 + 1e-8))):
        raise ValueError("Supply positive exposure up to the bin width for every bin, without gaps")
    for value, name in ((n_simulations, "n_simulations"), (seed, "seed"), (reference, "reference")):
        if name == "reference" and value is None:
            continue
        if not isinstance(value, Integral) or isinstance(value, bool) or value < 0:
            raise ValueError(f"{name} must be a nonnegative integer")
    if n_simulations < 100:
        raise ValueError("Use at least 100 Poisson simulations")
    if reference is None:
        ref, band = np.array(list(combinations(range(nb), 2))).T
    elif reference < nb:
        band = np.delete(np.arange(nb), reference)
        ref = np.full_like(band, reference)
    else:
        raise ValueError("Invalid reference band index")
    radius = u.Quantity(max_lag).to_value(u.s)
    if np.ndim(radius) or not np.isfinite(radius) or radius <= 0:
        raise ValueError("max_lag must be a positive finite time")
    limit = int(np.floor(radius / step + 1e-10))
    if not 1 <= limit <= nt - 2:
        raise ValueError("max_lag must cover a bin and leave at least two overlapping bins")
    shifts = np.arange(-limit, limit + 1)

    on, off, project, info, curves = _lightcurves(counts, off_counts, alpha, off_weights, edges, energy, live)
    rates = curves["net_rate"].value.T
    ccf = _ccf(rates, ref, band, shifts)
    peak, height, edge, tied = _peaks(ccf, shifts, step)
    draws, edge_fraction, tail = _simulate(on, off, project, live, ref, band, shifts, step, n_simulations, seed)
    info["constant_tail"] = tail
    second, secondary_height, near = _peak_diagnostics(ccf, shifts * step, draws)
    valid = np.isfinite(draws).mean(axis=0)
    weak = np.minimum(info["net_snr"][ref], info["net_snr"][band]) < _MIN_NET_SNR
    steady = np.maximum(tail[ref], tail[band]) > _MAX_CONSTANT_TAIL
    status = np.select(
        [weak, ~np.isfinite(height), height <= 0, tied, edge, steady, valid < _MIN_VALID],
        ["weak_signal", "flat", "nonpositive", "tied_peak", "edge_peak", "no_variability", "unstable"],
        default="ok",
    )
    ok = status == "ok"
    quantiles = np.full((3, len(ref)), np.nan)
    if ok.any():
        quantiles[:, ok] = np.nanquantile(draws[:, ok], [0.16, 0.5, 0.84], axis=0)
    pairs = Table(dict(reference=ref, band=band, status=status, lag=np.where(ok, peak, np.nan) * u.s,
                       mc_q16=quantiles[0] * u.s, mc_q50=quantiles[1] * u.s, mc_q84=quantiles[2] * u.s,
                       peak_ccf=height, second_shift=second * u.s, second_ccf=secondary_height,
                       near_fraction=near, valid_fraction=valid, edge_fraction=edge_fraction))
    pairs.meta.update(frame="observer", sign="positive when reference is later",
                      ccf="linear, full norms, no mean subtraction, quadratic peak",
                      background="temporal OFF" if alpha is None else "simultaneous spatial OFF",
                      dt_s=float(step), max_lag_s=float(radius), n_simulations=int(n_simulations),
                      seed=int(seed), uncertainty="Poisson resampling of observed ON and OFF, fixed exposures",
                      minimum_net_snr=_MIN_NET_SNR, maximum_constant_tail=_MAX_CONSTANT_TAIL,
                      minimum_valid_fraction=_MIN_VALID)
    grid = Table(dict(shift=shifts * step * u.s, overlap_bins=nt - abs(shifts), ccf=ccf.T))
    return SpectralLagResult(info, curves, pairs, grid, Table(dict(lag=draws * u.s)))
