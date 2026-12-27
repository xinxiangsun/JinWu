"""Diagnostics for measured and unresolved transient spectral lags."""

from __future__ import annotations

from numbers import Integral
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from jinwu.timing import LagInference, SpectralLagResult


def plot_spectral_lags(result: SpectralLagResult, *, title: str | None = None, figsize=None):
    """Return a figure with net rates, linear CCFs and resampled peak positions.

    Each pair is labelled by the band numbers on the left. The vertical
    dashed line is zero lag. Filled and open dots identify the two highest
    positive local maxima. Shading marks the central 68% of valid peak
    draws for accepted measurements. The full search grid is shown in the
    CCF panels. Histograms share a scale covering all finite simulations.
    """
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    from .plotstyle import series_style, style_context

    curves, bands, pairs = result.lightcurves, result.bands, result.pairs
    grid, draws = result.ccf["shift"].value, result.simulations["lag"].value
    edges = np.r_[curves["start"].value, curves["stop"][-1]]
    finite = draws[np.isfinite(draws)]
    obs = pairs["lag"].value
    limits = np.r_[0., finite, obs[np.isfinite(obs)]]
    padding = max(0.04 * np.ptp(limits), pairs.meta["dt_s"])
    bins = np.linspace(limits.min() - padding, limits.max() + padding, 65)
    size = figsize or (12, max(4.8, 1.2 * max(len(bands), len(pairs)) + 1.1))
    with style_context():
        fig = plt.figure(figsize=size, layout="constrained")
        panels = fig.add_gridspec(1, 3, width_ratios=(1.25, 1, 1))
        series = panels[0].subgridspec(len(bands), 1)
        corr = panels[1].subgridspec(len(pairs), 1)
        hist = panels[2].subgridspec(len(pairs), 1)
        if title:
            fig.suptitle(title, fontweight="bold")

        def axes(panel, index, heading, xlabel):
            ax = fig.add_subplot(panel[index])
            ax.tick_params(which="both", top=False, right=False, direction="out")
            ax.spines[["top", "right"]].set_visible(False)
            ax.yaxis.set_major_locator(MaxNLocator(3, min_n_ticks=2))
            ax.minorticks_off()
            if index == 0:
                ax.set_title(heading, loc="left")
            if index + 1 == panel.nrows:
                ax.set_xlabel(xlabel)
            else:
                ax.tick_params(labelbottom=False)
            return ax

        for i, row in enumerate(bands):
            ax = axes(series, i, "Net rate (counts/s)", "Time since T0 (s)")
            color = series_style(i)["color"]
            ax.axhline(0, lw=.6, color="0.7")
            ax.stairs(curves["net_rate"][:, i], edges, color=color, lw=1, baseline=None)
            ax.set_xlim(edges[0], edges[-1])
            ax.set_ylim(top=ax.get_ylim()[1] + .37 * np.ptp(ax.get_ylim()))
            ax.text(.02, .95, f'B{i}   {row["emin"]:.3g}–{row["emax"]:.3g} keV',
                    transform=ax.transAxes, va="top", color=color, fontweight="bold")

        for i, row in enumerate(pairs):
            ref, band = int(row["reference"]), int(row["band"])
            color = series_style(band)["color"]
            ax = axes(corr, i, "Cross-correlation", "Delay (s)")
            bx = axes(hist, i, "Peak lag   [16–84% of trials]", "Lag (s)   ·   positive if first band is later")
            for panel in (ax, bx):
                panel.axvline(0, ymax=.75, color="0.48", lw=.8, ls="--")
            ax.plot(grid, result.ccf["ccf"][:, i], color=color, lw=1.2)
            ax.set_xlim(grid[0], grid[-1])
            ax.set_ylim(top=ax.get_ylim()[1] + .42 * np.ptp(ax.get_ylim()))
            ax.text(.02, .95, f"B{ref} − B{band}", transform=ax.transAxes, va="top", color=color)
            sample = draws[:, i]
            bx.hist(sample[np.isfinite(sample)], bins=bins, color=color, alpha=.65)
            bx.set_xlim(bins[0], bins[-1])
            bx.set_ylim(top=1.46 * bx.get_ylim()[1])
            bx.set_yticks([])
            bx.spines["left"].set_visible(False)
            if row["status"] == "ok":
                ax.scatter(row["lag"], row["peak_ccf"], s=28, color=color, edgecolor="white", zorder=3)
                if np.isfinite(row["second_shift"]):
                    ax.scatter(row["second_shift"], row["second_ccf"], s=24,
                               facecolor=ax.get_facecolor(), edgecolor=color, zorder=3)
                bx.axvspan(row["mc_q16"], row["mc_q84"], ymax=.74, color=color, alpha=.13)
                bx.axvline(row["lag"], ymax=.74, color=color, lw=1.5)
                text = f'{row["lag"]:+.3g} s   [{row["mc_q16"]:.3g}, {row["mc_q84"]:.3g}]'
            else:
                text = "No estimate · " + row["status"].replace("_", " ")
            bx.text(.02, .95, text, transform=bx.transAxes, va="top")
    return fig


def plot_lag_energy(result: SpectralLagResult | LagInference, *, reference=None, ax=None, color=None):
    """Plot delays relative to one band on a log energy axis and return the axes.

    Horizontal bars give the actual energy range. For SpectralLagResult,
    vertical lines show the 16th to 84th percentiles of the peak trials.
    For LagInference, they show the simultaneous confidence set, retaining
    gaps between components. Triangles indicate bounds limited by the lag
    search. The shaded region is the reference. An unmeasurable band
    is labelled at the top and contributes no point. For all-pair results
    any reference may be chosen without recomputing the correlations.
    """
    import matplotlib.pyplot as plt

    from .plotstyle import series_style, style_context

    bands, pairs = result.bands, result.pairs
    intervals = getattr(result, "intervals", None)
    if reference is None:
        reference = int(pairs["reference"][0])
    if (not isinstance(reference, Integral) or isinstance(reference, bool)
            or not 0 <= reference < len(bands) or np.any(bands["emin"] <= 0)):
        raise ValueError("Expected a valid reference index and positive energies on the log axis")
    rows = pairs[(pairs["reference"] == reference) | (pairs["band"] == reference)]
    if len(rows) != len(bands) - 1:
        raise ValueError("Use the original reference or request all pairs in spectral_lags")
    with style_context():
        if ax is None:
            _, ax = plt.subplots(figsize=(7, 4), layout="constrained")
        if color is None:
            color = series_style(0)["color"]
        ax.set(xscale="log", xlabel="Observed energy (keV)", ylabel="Lag (s)")
        if intervals is not None:
            intervals = intervals[intervals["scope"] == "family"]
            level = pairs.meta["confidence"]
            ax.set_ylabel(f"Lag (s) · {100 * level:g}% simultaneous CI")
        ax.axvspan(bands["emin"][reference], bands["emax"][reference], color=color, alpha=.1)
        ax.axhline(0, color="0.55", ls="--", lw=.9)
        for row in rows:
            forward = row["reference"] == reference
            other = row["band"] if forward else row["reference"]
            lo, hi = bands["emin"][other], bands["emax"][other]
            x = np.sqrt(lo * hi)
            if row["status"] != "ok":
                ax.text(x, .97, "n/a", va="top", ha="center", transform=ax.get_xaxis_transform())
                continue
            sign = 1 if forward else -1
            y = sign * row["lag"]
            ax.hlines(y, lo, hi, color=color, lw=1)
            if intervals is None:
                ax.vlines(x, sign * row["mc_q16"], sign * row["mc_q84"], color=color, lw=2)
            else:
                parts = intervals[(intervals["reference"] == row["reference"])
                                  & (intervals["band"] == row["band"])]
                ax.vlines(np.full(len(parts), x), sign * parts["low"], sign * parts["high"], color=color, lw=2)
                if row["family_limited"]:
                    for end in (row["family_low"], row["family_high"]):
                        if abs(end) == pairs.meta["grid_limit_s"]:
                            ax.scatter(x, sign * end, marker="^" if sign * end > 0 else "v", color=color)
            ax.scatter(x, y, s=30, color=color, edgecolor=ax.get_facecolor(), zorder=3)
        ax.set_xlim(bands["emin"].min() / 1.08, bands["emax"].max() * 1.08)
        ax.margins(y=.16)
    return ax
