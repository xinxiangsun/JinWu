"""Fermi ground tracks and POSHIST flags, independent of any source localization."""

from __future__ import annotations

import warnings
from pathlib import Path

import astropy.units as u
import numpy as np
from jinwu.localization import CoverageResult
from jinwu.plotting.plotstyle import apply_style, get_style, paper_figsize
from jinwu.time import scalar_time
from jinwu.utils.provenance import sha256_file


def gbm_saa_boundary(time):
    """GDT SAA boundary at a UTC epoch, or None during a validity gap."""
    from erfa import ErfaWarning
    from gdt.missions.fermi.gbm.saa import GbmSaaCollection

    reference = scalar_time(time)
    with warnings.catch_warnings():
        # GDT uses 2050 as a sentinel end date, beyond known leap seconds.
        warnings.filterwarnings("ignore", message="ERFA function .*dubious year", category=ErfaWarning)
        boundaries = GbmSaaCollection()
    try:
        return boundaries.at(reference)
    except ValueError:
        return None


def _earth_plot(frame, states, reference, *, window, label, target=None, figsize=None, mcilwain=False, return_track=False):
    """Shared by the point-source and sky-map workflows. Always use measured state samples."""
    from cartopy import config
    from cartopy.mpl.feature_artist import FeatureArtist
    from gdt.core.plot.earthplot import EarthPlot
    from gdt.missions.fermi.plot import FermiEarthPlot

    reference = scalar_time(reference)
    start, stop = window.to_value(u.s)
    if not np.isfinite([start, stop]).all() or not start < stop:
        raise ValueError("require increasing finite time offsets")
    seconds = (states.time - reference).to_value(u.s)
    index = np.argmin(abs(seconds))
    inside = (seconds >= start) & (seconds <= stop)
    if not np.any(inside) or not frame.obstime.min() <= reference <= frame.obstime.max():
        raise ValueError("no POSHIST samples for this reference time")
    saa, good = np.asarray(states["saa"], bool), np.asarray(states["good"], bool)
    boundary = gbm_saa_boundary(reference)

    apply_style()
    palette = get_style()["palette"]
    plot = FermiEarthPlot(boundary, mcilwain=mcilwain)
    fig, ax = plot.fig, plot.geoaxes
    # GDT removes its Matplotlib artists when PlotElement is collected.
    # Retain the owner for the lifetime of the returned figure.
    fig._jinwu_gdt_earth = plot
    fig.set_size_inches(paper_figsize((12, 6.2 if mcilwain else 4.7), figsize))
    if mcilwain:
        ax.set_position([0.063, 0.47, 0.90, 0.35])
        plot.mcilwainl.colorbar.ax.set_position([0.21, 0.39, 0.58, 0.022])
    else:
        ax.set_position([0.063, 0.32, 0.90, 0.55])
    # EarthPlot adds a lazy Natural Earth artist. Render even with an
    # empty Cartopy cache, without attempting a network fetch at save time.
    coastline = Path("shapefiles/natural_earth/physical/ne_110m_coastline.shp")
    if not any((Path(config[key]) / coastline).is_file() for key in ("data_dir", "pre_existing_data_dir")):
        for artist in ax.findobj(FeatureArtist):
            artist.set_visible(False)

    # GDT's FermiIcon is incompatible with some EarthPoints versions.
    # The base method uses the same orbit interpolation with a standard marker.
    EarthPlot.add_spacecraft_frame(
        plot,
        frame,
        tstart=max(frame.obstime.min(), reference + start * u.s),
        tstop=min(frame.obstime.max(), reference + stop * u.s),
        trigtime=reference,
        color=palette["data"],
        sizes=95,
        edgecolors="white",
        zorder=8,
    )
    plot.orbit.color = palette["data"]
    plot.orbit.linewidth = 2.5
    plot.orbit.alpha = 0.95
    predicted = target is not None
    epoch = "Reference" if predicted else "Measured"
    title = f"{label}    /    {epoch}  {reference.utc.isot} UTC"
    if predicted:
        title += f"    /    Target  {target.utc.isot} UTC"
    fig.suptitle(title, y=0.955)
    shape = (
        "SAA boundary " + type(boundary).__name__.removeprefix("GbmSaaPolygon")
        if boundary is not None
        else "Boundary unavailable"
    )
    ax.set_title(f"{shape}     ·     SAA = {saa[index]}     ·     good = {good[index]}", pad=9)

    # Plot the samples themselves. No extrapolation across telemetry gaps.
    strip = fig.add_axes([0.063, 0.11 if mcilwain else 0.145, 0.90, 0.065 if mcilwain else 0.082])
    for mask, color, name in (
        (good & ~saa, palette["data"], "Good"),
        (saa, "#B44335", "SAA"),
        (~good & ~saa, palette["muted"], "Other bad state"),
    ):
        strip.scatter(
            seconds[inside & mask],
            np.zeros((inside & mask).sum()),
            marker="|",
            s=225,
            linewidths=1.8,
            color=color,
            label=name,
        )
    strip.axvline(0, color=palette["text"], linewidth=1.3)
    strip.tick_params(which="both", top=False, bottom=True)
    strip.set(xlim=(start, stop), yticks=[], xlabel=f"Time from {epoch.lower()} epoch (s)")
    for key in ("top", "left", "right"):
        strip.spines[key].set_visible(False)
    strip.legend(loc="lower center", bbox_to_anchor=(0.5, 0.94), ncols=3, frameon=False)
    if return_track:
        site = frame[inside].earth_location
        return fig, ax, np.column_stack((seconds[inside], site.lon.deg, site.lat.deg, saa[inside]))
    return fig, ax


def plot_gbm_earth(coverage: CoverageResult, *, window=(-1000, 1000) * u.s, figsize=None, return_track=False):
    """Show the GDT SAA boundary, orbit and measured state flags around the reference epoch.

    Supply a GBM coverage result with an accessible POSHIST path. The angular
    boundary is selected by reference date. For a forecast the displayed
    orbit and flags are historical, not predictions of TTE availability.
    The offsets in window are seconds relative to this reference. Return
    (figure, geographic axis) without saving or closing. With return_track=True
    append the native POSHIST samples (offset s, east longitude deg, latitude
    deg, SAA) used by the combined Earth map, without reopening the file.
    """
    from gdt.missions.fermi.gbm.poshist import GbmPosHist

    if (coverage.instrument != "GBM" or coverage.status not in {"observed", "predicted_30_orbit"}
            or not coverage.source or coverage.reference_time is None):
        raise ValueError("require GBM coverage with a valid POSHIST reference")
    details = coverage.metadata.get("poshist", {})
    if details.get("sha256") and sha256_file(coverage.source) != details["sha256"]:
        raise ValueError("POSHIST file changed since coverage calculation")
    predicted = coverage.status == "predicted_30_orbit"
    label = "Fermi GBM"
    if predicted:
        label += f"   ·   {details.get('orbit_count', 30)}-orbit estimate"
    with GbmPosHist.open(coverage.source) as poshist:
        return _earth_plot(
            poshist.get_spacecraft_frame(),
            poshist.get_spacecraft_states(),
            coverage.reference_time,
            window=window,
            target=coverage.target_time if predicted else None,
            label=label,
            figsize=figsize, return_track=return_track,
        )
