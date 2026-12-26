"""Count-space posterior predictive diagnostics for response-folded spectra."""

from __future__ import annotations

import numpy as np

from jinwu.statistics.count_profile import _onoff_profile_background
from jinwu.statistics.model_comparison import _as_count_array


def posterior_predictive_counts(signal_counts, on, *, off=None, alpha=None, known_background=None,
                                rng: np.random.Generator) -> dict:
    """Replicate raw ON spectra from posterior predictions in detector counts.

    signal_counts has shape (draws, groups) after folding and exposure.
    Supply either (off, alpha) for Poisson W-stat, known_background in ON
    counts for P-stat, or neither for a source-only C-stat fit. W-stat
    replicates condition on a new profile estimate at each source draw,
    without a Bayesian posterior for the nuisance background. The grouping,
    noticed channels, exposure, calibrated responses and scales remain fixed.

    Returns the means and simulated count arrays, plus a compact summary.
    The discrepancy is sum((sqrt(ON)-sqrt(mean))**2). The tail fraction
    compares paired observed and replicated discrepancies, without refitting.
    It is a descriptive check, not a calibrated goodness-of-fit probability.
    """
    signal = np.asarray(signal_counts, dtype=float)
    observed = _as_count_array(on, "on")
    if (signal.ndim != 2 or not len(signal) or signal.shape[1] != len(observed)
            or np.shape(on) != observed.shape or not np.isfinite(signal).all() or np.any(signal < 0)):
        raise ValueError("Expected nonnegative finite signal counts per draw and observed group")
    if (off is None) != (alpha is None) or (off is not None and known_background is not None):
        raise ValueError("Choose one background model and supply OFF with alpha")
    arrays = {"on": observed, "signal": signal}
    if off is not None:
        background = _as_count_array(off, "off")
        scale = np.broadcast_to(np.asarray(alpha, dtype=float), observed.shape)
        if np.shape(off) != observed.shape or not np.isfinite(scale).all() or np.any(scale <= 0):
            raise ValueError("Expected aligned OFF counts and positive finite alpha")
        profiled = _onoff_profile_background(observed, background, scale, signal)
        mean = signal + scale * profiled
        arrays.update(off=background, alpha=scale, expected_off=profiled, replicated_off=rng.poisson(profiled))
        method = "wstat_conditional_profile"
    elif known_background is not None:
        background = np.broadcast_to(np.asarray(known_background, dtype=float), observed.shape)
        if not np.isfinite(background).all() or np.any(background < 0):
            raise ValueError("Known background must be finite and nonnegative")
        mean = signal + background
        arrays["known_background"] = background
        method = "pstat_known_background"
    else:
        mean = signal
        method = "cstat_source_only"
    replicated = rng.poisson(mean)
    observed_distance = np.sum((np.sqrt(observed) - np.sqrt(mean))**2, axis=1)
    simulated_distance = np.sum((np.sqrt(replicated) - np.sqrt(mean))**2, axis=1)
    arrays.update(expected_on=mean, replicated_on=replicated, observed_distance=observed_distance,
                  replicated_distance=simulated_distance)
    summary = {
        "background_treatment": method, "observed_on": int(observed.sum()), "groups": len(observed),
        "observed_off": None if off is None else int(arrays["off"].sum()),
        "replicated_on_total_q05_q50_q95": np.quantile(
            replicated.sum(axis=1), [0.05, 0.50, 0.95], method="inverted_cdf").tolist(),
        "sqrt_discrepancy_tail_fraction": float(np.mean(simulated_distance >= observed_distance)),
    }
    return {"summary": summary, "arrays": arrays}
