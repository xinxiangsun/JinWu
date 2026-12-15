"""Independent diagnostic figures without process-wide plotting settings."""
import json
from pathlib import Path
import numpy as np
import matplotlib as mpl
from matplotlib.colors import to_rgba
from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg
from jinwu.plotting.plotstyle import (
    fit_panel_aspect, format_log_axis, get_style, resolve_layout, save_figure, series_style, set_plot_title,
    style_context,
)
from .engine import load_validation_curve


@style_context()
def make_mvt_plots(summary, workspace, *, figsize=None):
    """Save diagnostic panels; optional figsize overrides both export canvases (inches)."""
    palette = get_style()["palette"]
    data = series_style(0)
    layout = resolve_layout("grid", nrows=2, ncols=2, figsize=figsize, fallback=(10, 8))
    fig = Figure(**layout["figure_kwargs"])
    FigureCanvasAgg(fig)
    ax_lc, ax_haar, ax_stable, ax_curve = fig.subplots(2, 2, gridspec_kw=layout["gridspec_kw"]).ravel()
    rows = summary["resolutions"]
    last = rows[-1]
    source = summary["source_interval_s"]
    rate = sum(summary["background"][d]["source_average_rate_cps"] for d in summary["selected_detectors"])
    with np.load(last["products"]["lightcurve"], allow_pickle=False) as lc:
        counts, edges = lc["counts"], lc["edges_s"]
        factor = max(1, len(counts) // 600)
        n = len(counts) // factor
        grouped = counts[:n * factor].reshape(n, factor).sum(axis=1)
        dt = last["bin_width_s"] * factor
        ax_lc.stairs(grouped / dt, edges[::factor][:n + 1], color=palette["data"], label="Observed")
    ax_lc.axhline(rate, color=palette["background"], ls="--", label="Mean background")
    ax_lc.set(xlabel="Time since trigger (s)", ylabel="Counts s$^{-1}$", xlim=source)
    ax_lc.tick_params(axis="x", pad=.75 * mpl.rcParams["font.size"])
    ax_lc.legend(loc="lower center", bbox_to_anchor=(.5, 1), borderaxespad=.35,
                 handlelength=1.4, handletextpad=.5, borderpad=0)
    with np.load(last["products"]["haar"], allow_pickle=False) as haar:
        if "tau" in haar:
            tau, power, error = haar["tau"] * 1000, haar["power"], haar["power_error"]
            good = (power > 0) & np.isfinite(power) & np.isfinite(error)
            ax_haar.errorbar(tau[good], power[good], yerr=error[good], fmt=data["marker"],
                             color=palette["data"], label="Single observed realization")
            ax_haar.set(xscale="log", yscale="log")
    estimator_status = last["base"]["estimator_status"].replace("_", " ")
    ax_haar.set(xlabel="Haar timescale (ms)", ylabel="Original\nnormalized power")
    if set_plot_title(ax_haar, f"Single-realization state\n{estimator_status}") is None:
        ax_haar.set_xlabel(f"Haar timescale (ms)\n{estimator_status}")
    for row in rows:
        q = row["resampling"]["percentiles_s"]
        if q is not None:
            p16, median, p84 = np.array(q) * 1000
            ax_stable.errorbar(row["bin_width_s"] * 1000, median,
                              yerr=[[median - p16], [p84 - median]], fmt=data["marker"], color=palette["data"])
    ax_stable.set(xscale="log", yscale="log", xlabel="Analysis bin width (ms)", ylabel="Conditional median\nMVT (ms)")
    stability = f"Stability: {summary['stability_passed']}"
    if set_plot_title(ax_stable, stability) is None:
        ax_stable.set_xlabel(f"Analysis bin width (ms)\n{stability}")
    model = load_validation_curve()
    mvt = 10 ** model["mvt_grid_log"]
    ax_curve.fill_betweenx(mvt, 10 ** model["snr_lower_log"], 10 ** model["snr_upper_log"],
                           facecolor=to_rgba(palette["band"], .25), edgecolor=palette["band"],
                           linewidth=mpl.rcParams["lines.linewidth"], hatch=series_style(1)["hatch"],
                           label="Paper bootstrap 95% band")
    ax_curve.plot(10 ** model["snr_median_log"], mvt, color=palette["model"])
    if "validation" in last:
        v = last["validation"]
        ax_curve.plot(v["snr_mvt"], v["mvt_ms"], marker=data["marker"], ls="none",
                      color=palette["data"], label=summary["interpretation"].replace("_", " "))
    ax_curve.set(xscale="log", yscale="log", xlabel="Frozen helper SNR$_{MVT}$\n(total counts)", ylabel="MVT (ms)")
    handles, labels = ax_curve.get_legend_handles_labels()
    ax_curve.legend(handles, ["95% band", *labels[1:]], loc="lower right",
                    bbox_to_anchor=(1, 1), borderaxespad=.35,
                    handlelength=1.4, handletextpad=.5, borderpad=0)
    for axis in (ax_haar, ax_stable, ax_curve):
        if axis.get_xscale() == "log":
            format_log_axis(axis, "x")
            # The native minor labels keep the stability scale readable when
            # its interval contains no integer power of ten in milliseconds.
            if axis is not ax_stable:
                format_log_axis(axis, "y")
    energy_min, energy_max = summary["energy_range_keV"]
    set_plot_title(fig, f"GBM MVT: observer frame, {energy_min:g}–{energy_max:g} keV"
                 f"\nDetectors: {', '.join(summary['selected_detectors'])}")
    fit_panel_aspect(ax_lc, figsize=figsize)
    path = save_figure(fig, Path(workspace) / "mvt_diagnostics", **layout["savefig_kwargs"])["png"]

    layout = resolve_layout("single", figsize=figsize, fallback=(7, 4))
    dist = Figure(**layout["figure_kwargs"])
    FigureCanvasAgg(dist)
    ax = dist.subplots(gridspec_kw=layout["gridspec_kw"])
    samples = json.loads(Path(last["products"]["resamples"]).read_text())["samples"]
    values = [s["mvt_s"] * 1000 for s in samples if s["estimator_status"] == "measurement"]
    if values:
        ax.hist(values, bins="auto", histtype="step", color=palette["data"], linewidth=mpl.rcParams["lines.linewidth"])
    counts = [f"{state.replace('_', ' ')}: {count}" for state, count in last["resampling"]["state_counts"].items()]
    narrow = dist.get_figwidth() * 72 / mpl.rcParams["font.size"] < 35
    title = "\n".join(", ".join(counts[i:i + 2]) for i in range(0, len(counts), 2)) if narrow else ", ".join(counts)
    ax.set(xlabel="MVT (ms): measured samples only", ylabel="Resample count")
    if set_plot_title(ax, title) is None:
        ax.set_xlabel(f"MVT (ms): measured samples only\n{title}")
    fit_panel_aspect(ax, figsize=figsize)
    path_dist = save_figure(dist, Path(workspace) / "mvt_resampling", **layout["savefig_kwargs"])["png"]
    return {"diagnostics_plot": str(path), "resampling_plot": str(path_dist)}
