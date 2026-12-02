"""Plot normalized, observer-frame X-ray transient measurements."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from math import isfinite
from pathlib import Path
from typing import Any

__all__ = ["plot_transient_evolution"]

# Filled symbols are used only for accepted measurements and explicit limits.
_REVIEW_STATES = {"unconstrained", "error_unavailable", "boundary_limited"}


def _draw_estimate(ax, row, estimate, *, color, marker, arrow_length, review):
    """Draw one value at the interval center, with recognized uncertainty only."""
    value = estimate["value"]
    start, center, stop = (
        estimate.get(key, row[key]) for key in ("t_start", "t_center", "t_stop")
    )
    status = estimate["status"]
    upper = status == "upper_limit"
    lower = status == "lower_limit"
    errors = (estimate.get("error_minus"), estimate.get("error_plus"))
    yerr = None
    if upper or lower:
        yerr = 0.4 * value if ax.get_yscale() == "log" else arrow_length
    elif not review and status in {"measurement", "conditional_flux"} and all(error is not None for error in errors):
        yerr = ([errors[0]], [errors[1]])
    xerr = ([center - start], [stop - center])
    if estimate.get("shared"):
        ax.hlines(value, start, stop, colors=color, linestyles="--", linewidth=0.95)
        xerr = None
    ax.errorbar(
        center, value, xerr=xerr, yerr=yerr,
        fmt=marker, color=color, markerfacecolor="none" if review else color,
        linestyle="none", markersize=4.5, capsize=2, elinewidth=0.95,
        uplims=upper, lolims=lower,
    )


def plot_transient_evolution(
    rows: Sequence[Mapping[str, Any]],
    output: str | Path,
    *,
    title: str | None = None,
) -> Path:
    """Save a three-panel PNG and return its path.

    Rows are one per observing interval. All use seconds since the same
    observer-frame T0. The measurement keys are ``flux``, ``gamma``,
    ``galactic_nh_1e22``, ``additional_nh_1e22`` and
    ``total_effective_nh_1e22``. Each estimate is optional. A plotted
    estimate has ``value`` and ``status`` and may supply absolute
    asymmetric errors ``error_minus`` and ``error_plus``. Explicit limit
    values are the bound itself. An estimate shared across intervals is
    supplied once, with its own time span and ``shared=True``. Times and
    column densities are in seconds and 10^22 cm^-2, respectively.
    Available flux estimates share ``flux_band_keV`` and ``flux_kind``
    and use erg cm^-2 s^-1. ``gamma`` is the single power-law index.
    """
    from matplotlib import pyplot as plt
    from matplotlib.lines import Line2D

    from .plotstyle import PALETTE, SERIES_COLORS, apply_style, paper_figsize, save_figure

    time_zeros = {row.get("t0_utc") for row in rows if row.get("t0_utc")}
    if len(time_zeros) > 1 or any(row.get("time_frame", "observer") != "observer" for row in rows):
        raise ValueError("Evolution rows must share one observer-frame T0.")
    fields = (
        ("flux",), ("gamma",),
        ("galactic_nh_1e22", "additional_nh_1e22", "total_effective_nh_1e22"),
    )
    panels = [
        [(row, key, row[key]) for row in rows for key in keys
         if row.get(key) is not None and row[key].get("value") is not None
         and isfinite(row[key]["value"])]
        for keys in fields
    ]
    band_label = ""
    if panels[0]:
        kinds = {row.get("flux_kind") for row, _, _ in panels[0]}
        bands = {tuple(row.get("flux_band_keV") or ()) for row, _, _ in panels[0]}
        if (len(kinds) != 1 or not next(iter(kinds)) or len(bands) != 1
                or any(row.get("flux_frame") not in (None, "observer") for row, _, _ in panels[0])):
            raise ValueError("Evolution flux estimates must share one flux kind and energy band.")
        band = next(iter(bands))
        if len(band) != 2 or not 0 < band[0] < band[1] < float("inf"):
            raise ValueError("Evolution flux estimates require a valid observer-frame band in keV.")
        band_label = f"{next(iter(kinds)).replace('_', ' ').capitalize()} {band[0]:g}–{band[1]:g} keV "

    instruments = sorted({row["instrument"] for panel in panels for row, _, _ in panel})
    colors = {name: SERIES_COLORS[i % len(SERIES_COLORS)] for i, name in enumerate(instruments)}
    time_spans = [(row["t_start"], row["t_stop"]) for row in rows]
    time_spans.extend(
        (estimate["t_start"], estimate["t_stop"])
        for panel in panels for _, _, estimate in panel
        if "t_start" in estimate and "t_stop" in estimate
    )

    apply_style()
    fig, axes = plt.subplots(3, 1, figsize=paper_figsize((8.0, 7.5)), sharex=True, layout="constrained")
    try:
        if time_spans:
            first = min(start for start, _ in time_spans)
            last = max(stop for _, stop in time_spans)
            if first > 0:
                axes[0].set_xscale("log")
            elif last > 0:
                widths = [stop - start for start, stop in time_spans if stop > start]
                axes[0].set_xscale("symlog", linthresh=max(min(widths, default=2.0) / 2, 1.0))
            axes[0].update_datalim([(first, 0), (last, 0)], updatey=False)
            axes[0].autoscale_view(scaley=False)
        flux_values = [estimate["value"] for _, _, estimate in panels[0]]
        flux_lows = [
            estimate["value"] - (estimate.get("error_minus") or 0)
            for _, _, estimate in panels[0] if estimate["status"] in {"measurement", "conditional_flux"}
        ]
        if flux_values and min(flux_values + flux_lows) > 0:
            axes[0].set_yscale("log")
        elif any(flux_values):
            axes[0].set_yscale("symlog", linthresh=min(abs(value) for value in flux_values if value))

        markers = {
            "flux": "o", "gamma": "o", "galactic_nh_1e22": "s",
            "additional_nh_1e22": "o", "total_effective_nh_1e22": "^",
        }
        additional_styles = {
            "local_stellar_absorption": ("Local stellar absorber", "P"),
            "observer_frame_effective": ("Additional absorber (z = 0 equivalent)", "o"),
            "at_provided_redshift": ("Additional absorber", "D"),
        }
        fixed_galactic = {
            estimate["value"] for _, key, estimate in panels[2]
            if key == "galactic_nh_1e22" and estimate["status"] == "fixed"
        }
        legend = {
            name: Line2D([], [], ls="none", marker="o", color=color, label=name)
            for name, color in colors.items()
        }
        nh_legend = {}
        if len(fixed_galactic) == 1:
            axes[2].axhline(next(iter(fixed_galactic)), color=PALETTE["muted"], linestyle=":", linewidth=1)
            nh_legend["Fixed Galactic"] = Line2D([], [], ls=":", color=PALETTE["muted"])
        seen_review = seen_shared = seen_fixed = False
        status_labels = {
            "upper_limit": ("Upper limit", r"$\downarrow$"),
            "lower_limit": ("Lower limit", r"$\uparrow$"),
        }
        for ax, panel, empty_label in zip(
            axes, panels, ("No comparable flux", "No single power-law index", "No absorption estimates")
        ):
            values = [estimate["value"] for _, _, estimate in panel]
            arrow_length = 0.1 * (max(values) - min(values) or max(abs(values[0]), 1e-12)) if values else 1.0
            for row, key, estimate in panel:
                fixed = estimate["status"] == "fixed"
                if key == "galactic_nh_1e22" and fixed and len(fixed_galactic) == 1:
                    continue
                review = estimate["status"] in _REVIEW_STATES
                seen_review |= review
                seen_shared |= bool(estimate.get("shared"))
                if estimate["status"] in status_labels:
                    label, arrow = status_labels[estimate["status"]]
                    legend[label] = Line2D([], [], ls="none", marker=arrow, color=PALETTE["reference"], label=label)
                marker = "+" if fixed else markers[key]
                if estimate["status"] == "conditional_flux":
                    marker = "x"
                    legend["T100-calibrated flux"] = Line2D(
                        [], [], ls="none", marker=marker, color=PALETTE["reference"],
                        label="T100-calibrated flux",
                    )
                if key == "additional_nh_1e22":
                    interpretation = row.get("extra_nh_interpretation")
                    label, additional_marker = additional_styles.get(interpretation, ("Additional absorber", "v"))
                    redshift = row.get("additional_nh_redshift", row.get("redshift"))
                    if interpretation == "at_provided_redshift" and redshift is not None:
                        label += f" (z = {redshift:g})"
                    if not fixed:
                        marker = additional_marker
                elif key == "total_effective_nh_1e22":
                    label = "Total effective column (z = 0)"
                else:
                    label = "Fitted Galactic"
                if key in fields[2]:
                    if fixed:
                        label = f"{label.removeprefix('Fitted ')} (fixed)"
                    nh_legend[label] = Line2D([], [], ls="none", marker=marker, color=PALETTE["reference"])
                else:
                    seen_fixed |= fixed
                _draw_estimate(
                    ax, row, estimate, color=colors[row["instrument"]],
                    marker=marker, arrow_length=arrow_length, review=review,
                )
            if not panel:
                ax.text(0.5, 0.5, empty_label, color=PALETTE["muted"],
                        transform=ax.transAxes, ha="center", va="center")
                ax.set_yticks([])
            ax.grid(alpha=0.2, which="major")

        axes[0].set_ylabel(f"{band_label}flux\n" + r"(erg cm$^{-2}$ s$^{-1}$)")
        axes[1].set_ylabel(r"Power-law photon index $\Gamma$")
        axes[2].set_ylabel(r"Column density $N_\mathrm{H}$" + "\n" + r"($10^{22}$ cm$^{-2}$)")
        t0_label = f"T0 = {next(iter(time_zeros))} UTC" if time_zeros else ""
        axes[-1].set_xlabel("Observer time since T0 (s)" + (f"   ·   {t0_label}" if t0_label else ""))
        if title:
            fig.suptitle(title)
        if seen_review:
            legend["Fit requires review"] = Line2D(
                [], [], ls="none", marker="o", markerfacecolor="none",
                color=PALETTE["reference"], label="Fit requires review",
            )
        if seen_shared:
            legend["Shared fit span"] = Line2D(
                [], [], ls="--", color=PALETTE["reference"], label="Shared fit span",
            )
        if seen_fixed:
            legend["Fixed value"] = Line2D(
                [], [], ls="none", marker="+", color=PALETTE["reference"], label="Fixed value",
            )
        if legend or nh_legend:
            handles = list(legend.values())
            for label, handle in nh_legend.items():
                handle.set_label(label)
                handles.append(handle)
            fig.legend(handles=handles, loc="outside lower center", ncols=3)
        return save_figure(fig, output, formats=("png",))["png"]
    finally:
        plt.close(fig)
