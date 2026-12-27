"""Joint Poisson calibration of peak loss across MCCF integration widths."""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from numbers import Integral

import numpy as np
from astropy import units as u
from astropy.table import MaskedColumn, Table
from jinwu.statistics.model_comparison import empirical_tail_probability

from ._lag_profile import PeakProfile, profile_regions
from ._lag_simulation import simulate, templates
from ._lag_stability import _calibrated_pairs
from .lag_mccf import MCCFResult, _checked_inputs
from .lags import _MIN_VALID, _family_size


@dataclass(frozen=True, slots=True)
class LagCalibration:
    """Selected pairs, all tested widths, interval components and shared draws.

    Columns of the simulation matrices follow scales rows. One row contains
    all widths and pairs from one native draw per model. The selected
    flags give the signal model's winning widths, before quality screening.
    Rates have shape (bands, native bins).
    The OFF means have the original spatial or temporal OFF dimensions.
    """

    bands: Table
    pairs: Table
    scales: Table
    intervals: Table
    simulations: Table
    source_rate: u.Quantity
    null_rate: u.Quantity
    off_mean: u.Quantity


def _tail(samples, loss):
    """Inclusive add-one tail before width selection."""
    return (1 + np.count_nonzero(samples >= loss)) / (len(samples) + 1)


def _rank_limit(n, confidence, factor):
    """Largest add-one rank satisfying factor * rank / (n + 1) <= alpha."""
    # Keep decimal levels such as 68%, 90% and 95% exact at the boundary.
    alpha = 1 - Fraction(str(confidence))
    return (n + 1) * alpha // factor


def _cutoff(samples, confidence, factor):
    """Largest accepted loss with an inclusive add-one Monte Carlo test."""
    n = len(samples)
    k = _rank_limit(n, confidence, factor)
    if not k:
        return np.full(samples.shape[1:], np.inf)
    return np.partition(samples, n - k, axis=0)[n - k]


def _joint_losses(scan, data, grid, rate, null, off, n, seed, paired):
    """Use interpolated maxima for the signal model and zero for the null."""
    dt = scan.source.pairs.meta["dt_s"]
    shape = len(grid.ref), len(grid.widths)
    location = PeakProfile.fit(grid.curves(rate * data.live)).lag
    target = np.nan_to_num(location)
    zero = np.zeros(shape)
    aligned = PeakProfile.fit(grid.curves(null * data.live)).lag
    testable = (scan.scales["status"].value == "ok").reshape(shape)
    if np.any(testable.any(axis=1, keepdims=True) & ~np.isclose(aligned, 0.0, atol=1.0e-7)):
        raise ValueError("null_rate must have a zero MCCF peak at every tested width")
    if not testable.any():
        n = 0
    a, b = np.random.SeedSequence(seed).spawn(2)
    loss, draws, selected = simulate(grid, data, rate, off, target, n, a, dt, paired=paired)
    if not paired and np.array_equal(rate, null):
        null_loss = loss
    else:
        null_loss, _, _ = simulate(grid, data, null, off, zero, n, b, dt)
    return loss, null_loss, draws, selected, location.ravel() * scan.scales.meta["lag_step_s"]


def _inference_tables(scan, loss, null_loss, draws, selected, model_lag, size, confidence):
    """Invert the two simultaneous peak-loss tests at every candidate lag."""
    n, _, nw = loss.shape
    offsets = scan.ccf["shift"].value
    summary = scan.scales.copy()
    summary["status"] = summary["status"].astype("U24")
    summary["model_lag"] = model_lag * u.s
    summary["reject_zero"] = MaskedColumn(np.zeros(len(summary), dtype=bool), mask=True)
    for name in (
        "p_fixed",
        "p_null",
        "p_null_family",
        "p_profile",
        "p_zero",
        "p_family",
        "p_mc_low",
        "p_mc_high",
        "selection_fraction",
        "valid_fraction",
    ):
        summary[name] = np.full(len(summary), np.nan)
    for prefix in ("ci", "family"):
        for suffix in ("low", "high"):
            summary[f"{prefix}_{suffix}"] = np.full(len(summary), np.nan) * u.s
        summary[f"{prefix}_parts"] = np.zeros(len(summary), dtype=int)
        summary[f"{prefix}_limited"] = np.zeros(len(summary), dtype=bool)
    components = []
    family_sets = [None] * len(summary)
    # Compare every candidate to a maximum over the complete width scan.
    # Keep the less favorable of the fitted-profile and zero-lag calibrations.
    maxima = [x.max(axis=-1) for x in (loss, null_loss)]
    cutoffs = {
        prefix: np.maximum.reduce([_cutoff(x, confidence, factor) for x in maxima])
        for prefix, factor in (("ci", 1), ("family", size))
    }
    for i, row in enumerate(summary):
        j, w = divmod(i, nw)
        if n:
            row["selection_fraction"] = np.mean(selected[:, j] == w)
        if row["status"] != "ok":
            continue
        row["valid_fraction"] = np.isfinite(draws[:, j, w]).mean()
        if not np.isfinite(model_lag[i]):
            row["status"] = "unresolved_model"
            continue
        if row["valid_fraction"] < _MIN_VALID:
            row["status"] = "unstable"
            continue
        if np.nanmax(draws[:, j, w]) == np.nanmin(draws[:, j, w]):
            row["status"] = "zero_variance"
            continue
        row["p_fixed"] = max(_tail(x[:, j, w], row["gain"]) for x in (loss, null_loss))
        # Two 97.5% binomial intervals give a joint Monte Carlo uncertainty
        # band of at least 95% for the maximum tail, conditional on the models.
        tails = [
            empirical_tail_probability(x[:, j], row["gain"], confidence=0.975, sided="two") for x in maxima
        ]
        row["p_profile"], row["p_null"] = (tail.p_hat for tail in tails)
        row["p_null_family"] = min(1.0, row["p_null"] * size)
        row["p_mc_low"] = max(t.p_low for t in tails)
        row["p_mc_high"] = max(t.p_high for t in tails)
        row["p_zero"] = max(row["p_profile"], row["p_null"])
        row["p_family"] = min(1.0, row["p_zero"] * size)
        # Exactly the same inclusive rank test as the confidence set at zero.
        row["reject_zero"] = row["gain"] > cutoffs["family"][j]
        for prefix, limits in cutoffs.items():
            parts = profile_regions(
                scan.ccf["ccf"].value[:, i], row["lag"], scan.scales.meta["lag_step_s"], limits[j]
            )
            if prefix == "family":
                family_sets[i] = parts
            row[f"{prefix}_low"], row[f"{prefix}_high"] = parts[0, 0], parts[-1, 1]
            row[f"{prefix}_parts"] = len(parts)
            row[f"{prefix}_limited"] = np.any(abs(parts) >= offsets[-1] * (1 - 1e-10))
            for lo, hi in parts:
                components.append(
                    (
                        row["reference"],
                        row["band"],
                        row["width"],
                        row["selected"],
                        "pair" if prefix == "ci" else "family",
                        lo,
                        hi,
                    )
                )
    intervals = Table(
        rows=components or None,
        names=["reference", "band", "width", "selected", "scope", "low", "high"],
        dtype=[int, int, float, bool, "U6", float, float],
    )
    for col in ("width", "low", "high"):
        intervals[col].unit = u.s
    pairs = _calibrated_pairs(scan, summary, nw, family_sets)
    return pairs, summary, intervals


def calibrate_lags(
    scan: MCCFResult,
    *,
    smoothing: u.Quantity | None = None,
    source_rate: u.Quantity | None = None,
    null_rate: u.Quantity | None = None,
    off_mean: u.Quantity | None = None,
    n_simulations: int = 2000,
    seed: int = 0,
    confidence: float = 0.95,
    family_size: int | None = None,
) -> LagCalibration:
    """Calibrate the full lag and width search from native Poisson counts.

    Supply a pre-specified smoothing time or independent expected source
    rates. Means estimated from these data give approximate, model-dependent
    bootstrap inference. When fitting rates, a second independent realization
    protects against competing peaks outside the local interpolation window.
    This extra guard can be conservative. Exposure, smoothing time and the
    background projection stay fixed.

    Parameters
    ----------
    scan : MCCFResult
        Complete output of mccf, before any selection or filtering.
    smoothing : Quantity, optional
        Gaussian standard deviation in time. Smooth net counts and live
        time separately, clip negative rates and preserve band totals.
    source_rate : Quantity, optional
        Alternative to smoothing. Expected net rates (bands, native bins)
        in counts per second for confidence-set calibration.
    null_rate : Quantity, optional
        Expected zero-lag rates in the same format. Defaults to a common
        pooled profile scaled to each band's expected net counts.
    off_mean : Quantity, optional
        Expected raw counts in the original OFF cells. Defaults to the
        measured controls, smoothed for spatial OFF when fitting rates.
    n_simulations, seed : int
        Joint trials per model and nonnegative random seed.
    confidence : float
        Nominal coverage of the peak locations across all supplied widths.
    family_size : int, optional
        Bonferroni comparison count, including failed pairs across runs.

    Returns
    -------
    LagCalibration
        Confidence sets for the interpolated peak of the noiseless MCCF.
        span_low and span_high bound the peak range across widths using
        all simultaneous components. A lower bound of zero allows a
        common peak but does not establish equality.
        The winning sample and neighbors define a local parabola. Other
        adjacent grid values are joined linearly. p_zero uses
        the larger of two add-one tails for peak loss across all widths.
        p_family also corrects for pairs. Reject at p_family <= 1 - confidence.
        p_fixed ignores width selection.
        p_null_family uses the specified null only. A common shape is a
        stronger assumption than a zero lag between arbitrary profiles.
        p_mc_low/high describe simulation error in p_zero only.
    """
    size = _family_size(scan.pairs, confidence, family_size)
    for name, x, lower in (("n_simulations", n_simulations, 100), ("seed", seed, 0)):
        if not isinstance(x, Integral) or isinstance(x, bool) or x < lower:
            raise ValueError(f"{name} must be an integer >= {lower}")
    grid, data = _checked_inputs(scan)
    meta = scan.scales.meta
    rate, null, off = templates(data, meta["dt_s"], smoothing, source_rate, null_rate, off_mean)
    loss, null_loss, draws, selected, lag = _joint_losses(
        scan, data, grid, rate, null, off, n_simulations, seed, smoothing is not None
    )
    pairs, scales, intervals = _inference_tables(
        scan, loss, null_loss, draws, selected, lag, size, float(confidence)
    )
    winners = selected[..., None] == np.arange(len(grid.widths))
    simulations = Table(
        dict(
            lag=draws.reshape(len(draws), len(scales)) * u.s,
            selected=winners.reshape(len(draws), len(scales)),
            profile_loss=loss.reshape(len(draws), len(scales)),
            null_loss=null_loss.reshape(len(draws), len(scales)),
        )
    )
    for table in (pairs, scales, intervals, simulations):
        table.meta = meta.copy()
        table.meta.update(
            confidence=float(confidence),
            family_size=size,
            uncertainty="simultaneous Poisson peak loss over widths, Bonferroni over pairs",
            grid_limit_s=float(scan.ccf["shift"][-1]),
            smoothing_s=None if smoothing is None else float(smoothing.to_value(u.s)),
            profile_model="paired bootstrap" if smoothing is not None else "supplied",
            null_model="pooled" if null_rate is None else "supplied",
            off_model=(
                "supplied"
                if off_mean is not None
                else "smoothed"
                if smoothing is not None and data.alpha is not None
                else "observed"
            ),
            calibration_trials=len(draws),
            calibration_seed=int(seed),
            resolution_limited=_rank_limit(len(draws), float(confidence), size) == 0,
            p_floor=1.0 / (len(draws) + 1) if len(draws) else None,
        )
    return LagCalibration(
        scan.bands.copy(),
        pairs,
        scales,
        intervals,
        simulations,
        rate * u.ct / u.s,
        null * u.ct / u.s,
        off * u.ct,
    )
