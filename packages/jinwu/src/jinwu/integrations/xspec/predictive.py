"""Posterior replication through the same live XSPEC responses as the fit."""

from pathlib import Path

import numpy as np

from jinwu.spectral.predictive import posterior_predictive_counts
from jinwu.statistics.model_comparison import recover_raw_off_counts
from jinwu.utils.provenance import write_json
from .results import _prepared_poisson_flags, _xspec_off_counts


def _observations(spectrum, statistic):
    flags = _prepared_poisson_flags(spectrum)
    if not flags["source_is_poisson"] or not spectrum.noticed:
        raise ValueError("Posterior prediction requires noticed Poisson source channels")
    on = recover_raw_off_counts(spectrum.values, spectrum.exposure, 1.0, tolerance=1e-4)
    if not flags["has_background"]:
        return {"on": on}
    background = spectrum.background
    if statistic == "pstat":
        return {"on": on, "known_background": np.asarray(background.values) * spectrum.exposure}
    if not flags["background_is_poisson"]:
        raise ValueError("W-stat prediction requires a Poisson OFF product")
    off, alpha = _xspec_off_counts(spectrum, background)
    return {"on": on, "off": off, "alpha": alpha}


def bxa_predictive(solver, samples, spectra, group_models, keys, *, statistic, draws, seed, output: Path, plot):
    """Predict each member using the same equal-weight parameter draws across spectra.

    The solver restores its maximum-likelihood point even on failure. Save
    absolute group boundaries in keV and raw replicated counts, never a
    plot-rebinned or unfolded spectrum.
    """
    from bxa.xspec.solver import set_parameters

    samples = np.asarray(samples, dtype=float)
    if samples.ndim != 2 or not len(samples) or samples.shape[1] != len(solver.transformations):
        raise ValueError("Missing or inconsistent equal-weight BXA samples")
    rng = np.random.default_rng(seed)
    indices = rng.choice(len(samples), size=draws, replace=draws > len(samples))
    observed = [_observations(s, statistic) for s in spectra]
    signals = [np.empty((draws, len(s.noticed))) for s in spectra]
    try:
        for row, idx in enumerate(indices):
            set_parameters(solver.transformations, samples[idx])
            for signal, spectrum in zip(signals, spectra):
                folded = group_models[spectrum.dataGroup - 1].folded(spectrum.index)
                if len(folded) != signal.shape[1]:
                    raise ValueError("XSPEC folded groups differ from the noticed bins")
                signal[row] = np.asarray(folded) * spectrum.exposure
    finally:
        solver.set_best_fit()

    summary = {"draws": draws, "seed": seed, "posterior_size": len(samples), "spectra": {},
               "conditioned_on": "observed grouping, responses and exposure",
               "interpretation": "Descriptive only. Adaptive bin selection is not repeated on replicates. "
                                 "W-stat uses a profiled background for each draw, not a background posterior.",
               "intervals": "pointwise 90 percent posterior predictive intervals",
               "statistic": statistic, "sampler": "UltraNest", "backend": "XSPEC"}
    files = {}
    plots = []
    arrays = {"sample_indices": indices, "sample_values": samples[indices]}
    for i, (key, signal, data, spectrum) in enumerate(zip(keys, signals, observed, spectra, strict=True), 1):
        result = posterior_predictive_counts(signal, rng=rng, **data)
        record = result["arrays"]
        record["energy_keV"] = np.asarray(spectrum.energies, dtype=float)
        summary["spectra"][key] = dict(result["summary"], array_prefix=f"s{i}_",
                                       exposure_s=float(spectrum.exposure))
        arrays.update({f"s{i}_{name}": value for name, value in record.items()})
        if plot:
            from jinwu.plotting.predictive import plot_count_predictions

            path = output / f"predictive_s{i}.png"
            plot_count_predictions(record, label=key, path=path)
            plots.append(str(path))
    path = output / "predictive.npz"
    np.savez_compressed(path, **arrays)
    files["predictive_draws"] = str(path)
    files["predictive_json"] = str(write_json(output / "predictive.json", summary))
    return summary, files, plots
