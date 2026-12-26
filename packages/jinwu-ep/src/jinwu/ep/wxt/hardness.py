"""WXT count hardness from XSELECT bins, time blocks and duration spectra."""

from pathlib import Path

from astropy.io import fits
import numpy as np

from jinwu.gti import exposure_per_bins, merge_gti
from jinwu.statistics.model_comparison import recover_raw_off_counts
from jinwu.timing.hardness import hardness_curve, hardness_ratio
from jinwu.workflows.pipeline import StageResult
from jinwu.workflows.products import load_net_lightcurve


def _fixed_bins(products, t0, alpha):
    curves = [load_net_lightcurve(products[f"{band}_net_ecsv"]) for band in ("full", "soft", "hard")]
    full = curves[0]
    centers = full.time + (full.timezero - t0)
    width = full.bin_width
    live = width * full.fractional_exposure
    valid = live > 0
    counts = []
    for curve in curves:
        if (curve.time.shape != centers.shape or curve.alpha != alpha
                or not np.allclose(curve.time + (curve.timezero - t0), centers, rtol=0, atol=1e-7)
                or not np.allclose(curve.bin_width, width, rtol=0, atol=1e-7)
                or not np.allclose(curve.fractional_exposure, full.fractional_exposure, rtol=0, atol=1e-7)):
            raise ValueError("Unaligned WXT energy bands, cannot estimate hardness")
        # Both stored rates are raw. Undo the exposure conversion with unit scale.
        values = np.zeros((2, len(live)), dtype=np.int64)
        rates = np.array([curve.source_rate, curve.background_rate])
        if np.any(np.nan_to_num(rates[:, ~valid]) != 0):
            raise ValueError("Nonzero rates in unexposed WXT light-curve bins")
        if valid.any():
            values[:, valid] = recover_raw_off_counts(rates[:, valid], live[valid], 1.0, tolerance=1e-4)
        counts.append(values)
    total, soft, hard = counts
    if not np.array_equal(soft + hard, total):
        raise ValueError("WXT ON/OFF counts do not satisfy soft + hard = full in each time bin")
    return hardness_curve(centers - width / 2, centers + width / 2, *soft, *hard, exposure_s=live, alpha=alpha)


def _blocks(events, edges, ranges, t0, alpha):
    counts = []
    for role in ("source", "background"):
        with fits.open(events[f"{role}_event"]) as hdus:
            data = hdus["EVENTS"].data
            pi, times = data["PI"], data["TIME"]
            gti = hdus["GTI"].data
            intervals = merge_gti(gti["START"], gti["STOP"])
            if role == "source":
                reference = intervals
            elif any(a.shape != b.shape or not np.allclose(a, b, atol=1e-7, rtol=0)
                     for a, b in zip(reference, intervals)):
                raise ValueError("ON/OFF GTIs differ for WXT block hardness")
            soft, hard = (np.histogram(times[(pi >= lo) & (pi <= hi)], edges)[0]
                          for lo, hi in (ranges["soft"], ranges["hard"]))
            if not np.array_equal(soft + hard, np.histogram(times, edges)[0]):
                raise ValueError("WXT soft and hard counts do not partition the full-band events")
            counts.append((soft, hard))
    (soft_on, hard_on), (soft_off, hard_off) = counts
    return hardness_curve(edges[:-1] - t0, edges[1:] - t0, soft_on, soft_off, hard_on, hard_off,
                          exposure_s=exposure_per_bins(*reference, edges), alpha=alpha)


def _interval_hardness(finalized, ranges, alpha):
    """Use the actual T90/T100 PHA including the XSELECT stop event."""
    results = {}
    for label, product in finalized.data["products"].items():
        counts = {}
        for role, key in (("source", "on"), ("background", "off")):
            data = fits.getdata(finalized.outputs[f"{label}_{role}_pha"], "SPECTRUM")
            for band in ("soft", "hard"):
                lo, hi = ranges[band]
                use = (data["CHANNEL"] >= lo) & (data["CHANNEL"] <= hi)
                counts[f"{band}_{key}"] = int(data["COUNTS"][use].sum())
            if counts[f"soft_{key}"] + counts[f"hard_{key}"] != product["count_checks"][f"{role}_pha_counts"]:
                raise ValueError(f"{label}: inconsistent soft/hard {role} PHA counts")
        median, low, high = (hardness_ratio(**counts, alpha=alpha) if counts["soft_on"] + counts["hard_on"]
                             else (None, None, None))
        results[label] = dict(counts, hr=median, hr_low=low, hr_high=high,
                              start_met_s=product["start"], stop_met_s=product["stop"], stop_included=True)
    return results


def _plot(tables, output, target, bands, dpi):
    import matplotlib.pyplot as plt
    from jinwu.plotting.plotstyle import apply_style

    apply_style()
    fig, ax = plt.subplots(figsize=(9, 4.2), layout="constrained")
    for name, table in tables.items():
        fixed = name == "fixed"
        rows = table[table["status"] == "ok"]
        if not len(rows):
            continue
        x = (rows["start_s"] + rows["stop_s"]) / 2
        y = rows["hr"]
        ax.errorbar(x, y, xerr=(rows["stop_s"] - rows["start_s"]) / 2,
                    yerr=(y - rows["hr_low"], rows["hr_high"] - y),
                    fmt="o", ms=3 if fixed else 6, lw=1 if fixed else 2,
                    color="#8997a5" if fixed else "#00685b", alpha=0.55 if fixed else 1,
                    label=f'{np.median(rows["stop_s"] - rows["start_s"]):g} s bins' if fixed else "Bayesian blocks")
    labels = [f"{a:g}–{b:g}" for a, b in (bands[k].energy_range_keV for k in ("hard", "soft"))]
    ax.set(title=f"{target}   WXT    H {labels[0]} keV    S {labels[1]} keV",
           xlabel="Time since T0 (s)", ylabel="(H − S) / (H + S)", ylim=(-1.07, 1.07))
    ax.axhline(0, color="0.8", lw=0.8, zorder=0)
    if ax.get_legend_handles_labels()[0]:
        ax.legend(loc="upper center", ncol=2, frameon=True)
    fig.savefig(output, dpi=dpi)
    plt.close(fig)


def write_hardness(context, *, config, workspace: Path, target: str) -> StageResult:
    """Write 68% equal-tail count hardness conditional on the WXT time bins."""
    events = context["final_events"]
    ranges = events.data["pi_ranges"]
    if not {"soft", "hard"} <= ranges.keys():
        return StageResult(data={"status": "no_soft_hard_bands"})
    duration = context["duration"].data
    t0, alpha = float(duration["t0"]["mission_time_s"]), float(events.data["alpha"])
    tables = {"fixed": _fixed_bins(context["standard_products"].outputs, t0, alpha)}
    edges = np.asarray(duration.get("bb_edges_time", []), dtype=float)
    if edges.size > 1:
        tables["blocks"] = _blocks(events.outputs, edges, ranges, t0, alpha)
        tables["blocks"].meta["endpoints"] = "left closed, right open, final stop included"
    out = workspace / "hardness"
    out.mkdir(parents=True, exist_ok=True)
    bands = config.extraction.bands
    info = {"t0_met_s": t0, "pi_ranges": ranges, "bands_keV": {k: list(v.energy_range_keV) for k, v in bands.items()},
            "time_axis": "seconds relative to T0", "binning": "conditional on supplied time boundaries"}
    outputs = {}
    for key, table in tables.items():
        table.meta.update(info)
        path = out / f"{key}.ecsv"
        table.write(path, overwrite=True)
        outputs[key] = str(path)
    if config.plotting.enabled:
        path = out / "hardness.png"
        _plot(tables, path, target, bands, config.plotting.dpi)
        outputs["plot_png"] = str(path)
    return StageResult(outputs=outputs, data={**tables["fixed"].meta, "count_conservation": True,
                       "intervals": _interval_hardness(context["ogip_finalize"], ranges, alpha),
                       "measured_bins": {k: int(np.sum(t["status"] == "ok")) for k, t in tables.items()}})
