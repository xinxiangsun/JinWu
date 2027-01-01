"""Multi-instrument all-sky footprints and local finding charts."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Literal

import astropy.units as u
import matplotlib.pyplot as plt
import numpy as np
from astropy.coordinates import SkyCoord
from astropy.io import fits
from jinwu.io.fits import celestial_image
from jinwu.localization import Localization, SkyFootprint, SkyMapData, credible_region
from jinwu.plotting.plotstyle import apply_style, get_style, paper_figsize, series_style
from jinwu.plotting.sky import (
    draw_density,
    draw_position,
    draw_region,
    set_coordinate_grid,
    setup_local,
    tangent_wcs,
)
from jinwu.time import Time, scalar_time
from matplotlib.lines import Line2D

from .coverage import ExposureField


def _select_fields(footprints, at):
    when = scalar_time(at) if at is not None else None
    for field in footprints:
        if isinstance(field, ExposureField):
            if when is None or field.active_at(when):
                yield field.footprint
        elif when is not None and field.kind == "integrated_exposure":
            raise ValueError("supply the ExposureField with GTIs when selecting a time")
        elif field.applies_at(when):
            yield field


def _axes(view, ax, figsize, background, center, radius, central_ra):
    image = wcs = None
    if view != "allsky":
        if (center is None) != (radius is None):
            raise ValueError("provide center and radius together")
        if isinstance(background, (str, Path)):
            with fits.open(background, memmap=False) as hdus:
                image, wcs, _ = celestial_image(hdus)
        elif background is not None:
            image, wcs = background
        if ax is None and wcs is None:
            if center is None:
                raise ValueError("local view needs center and radius, a FITS image, or an existing WCS axis")
            wcs = tangent_wcs(center, radius)
    if ax is None:
        default = {"allsky": (10, 5.9), "local": (6.3, 6.2), "both": (12, 5.0)}
        fig = plt.figure(figsize=paper_figsize(default[view], figsize), layout="constrained")
        fig.get_layout_engine().set(h_pad=0.08, w_pad=0.08)
        if view == "both":
            grid = fig.add_gridspec(1, 2, width_ratios=[1.8, 1])
            axes = (
                fig.add_subplot(grid[0], projection="mollweide"),
                fig.add_subplot(grid[1], projection=wcs),
            )
        else:
            axes = (fig.add_subplot(projection="mollweide" if view == "allsky" else wcs),)
    else:
        axes = tuple(ax) if view == "both" else (ax,)
        if len(axes) != (2 if view == "both" else 1) or axes[0].figure is not axes[-1].figure:
            raise ValueError("supply one matching axis per view on the same figure")
        fig = axes[0].figure
        if view != "local" and axes[0].name != "mollweide":
            raise ValueError("all-sky view requires a Mollweide axis")
        if view != "allsky":
            local_wcs = getattr(axes[-1], "wcs", None)
            if local_wcs is None or not local_wcs.has_celestial:
                raise ValueError("local view requires a celestial WCS axis")
            if wcs is not None and not local_wcs.wcs.compare(wcs.wcs):
                raise ValueError("background and local axis have different WCS")
    if view != "allsky":
        setup_local(axes[-1], image=image, center=center, radius=radius)
    if view != "local":
        set_coordinate_grid(axes[0], central_ra=central_ra)
        axes[0].grid(alpha=0.28, linestyle=":")
        axes[0].set(xlabel="Right ascension", ylabel="Declination")
    return fig, axes


def plot_sky_coverage(
    *,
    localizations: Sequence[Localization] = (),
    footprints: Sequence[SkyFootprint | ExposureField] = (),
    skymap: SkyMapData | None = None,
    view: Literal["allsky", "local", "both"] = "allsky",
    central_ra: u.Quantity = 0 * u.deg,
    center: SkyCoord | None = None,
    radius: u.Quantity | None = None,
    background=None,
    at: Time | str | None = None,
    levels: Sequence[float] = (0.5, 0.9),
    colors: Mapping[str, str] | None = None,
    ax=None,
    figsize=None,
    legend: bool = True,
):
    """Compare positions and fields on one or both projections, without saving.

    Parameters
    ----------
    localizations, footprints
        ICRS point/error circles and instrument fields. An ExposureField uses
        half-open GTIs at the optional time *at*, assuming a fixed pointing.
    skymap, levels
        Optional normalized HEALPix sky map and credible levels as fractions.
        Set levels=() to omit contours. Only advanced maps require the sky extra.
    view, central_ra, center, radius
        Mollweide all-sky, local WCS, or both. For a blank local chart give
        a scalar SkyCoord and angular half-width. The all-sky axis is RA-left
        with central_ra at the center (default 0 degrees).
    background
        Local celestial FITS path or (image, WCS) pair. The supplied image
        takes precedence over the local density raster, retaining contours.
    colors
        Instrument name to Matplotlib color, shared with plot_coverage_timeline.
    ax, figsize, legend
        Existing matching axis (or pair), optional new figure size in inches
        and whether to create a shared legend.

    Returns
    -------
    tuple
        The Matplotlib figure and a single axis, or the pair
        ``(allsky_axis, local_axis)`` when ``view="both"``.
    """
    if view not in ("allsky", "local", "both"):
        raise ValueError("view must be allsky, local or both")
    if view == "allsky" and background is not None:
        raise ValueError("a WCS image requires a local view")
    if not central_ra.isscalar or not np.isfinite(central_ra.to_value(u.deg)):
        raise ValueError("central_ra must be a finite scalar angle")
    positions = tuple(localizations)
    fields = tuple(_select_fields(footprints, at))
    if skymap is None and not (positions or fields):
        raise ValueError("no sky layers selected")
    apply_style()
    palette = get_style()["palette"]
    names = [f.instrument for f in fields] + [loc.instrument or loc.name for loc in positions]
    styles = {key: series_style(i) for i, key in enumerate(dict.fromkeys(names))}
    for key, color in (colors or {}).items():
        if key in styles:
            styles[key]["color"] = color

    contours = []
    if skymap is not None:
        if not np.isclose(skymap.total_probability, 1.0):
            raise ValueError("require a normalized probability map")
        for level in levels:
            name = f"{100 * level:g}%"
            contours.append(SkyFootprint(name, credible_region(skymap, level), kind="credible"))
    fig, axes = _axes(view, ax, figsize, background, center, radius, central_ra)
    handles = {}
    density = None
    for panel in axes:
        if skymap is not None and (not hasattr(panel, "wcs") or background is None):
            density = draw_density(panel, skymap, central_ra=central_ra)
        for index, region in enumerate(contours):
            style = dict(color=palette["reference"], linestyle=series_style(index)["linestyle"])
            draw_region(panel, region, central_ra=central_ra, **style)
            handles[region.name] = Line2D([], [], **style)
        for field in fields:
            series = styles[field.instrument]
            style = dict(color=series["color"], linestyle=series["linestyle"])
            label = f"{field.name} FoV" if field.kind in ("footprint", "circle", "polygon") else field.name
            draw_region(panel, field, label=label, central_ra=central_ra, **style)
            handles[label] = Line2D([], [], **style)
        for loc in positions:
            series = styles[loc.instrument or loc.name]
            label = loc.name if loc.confidence is None else f"{loc.name} ({100 * loc.confidence:g}%)"
            handles[label] = draw_position(
                panel, loc, central_ra=central_ra, color=series["color"], marker=series["marker"], label=label
            )
    if density is not None:
        bar = fig.colorbar(density, ax=list(axes), orientation="horizontal", shrink=0.62, pad=0.07, aspect=40)
        bar.set_label(r"Probability density (sr$^{-1}$)")
    if legend and handles:
        cols = 3 if fig.get_figwidth() * 72 / plt.rcParams["font.size"] >= 42 else 2
        if len(handles) == 4:
            cols = 2
        fig.legend(
            handles.values(),
            handles.keys(),
            loc="outside lower center",
            ncols=min(len(handles), cols),
            frameon=False,
        )
    return fig, axes if view == "both" else axes[0]


def plot_cumulative_coverage(table, *, ax=None, figsize=None):
    """Plot a completed-pointing history in seconds, using deg² when no map was supplied."""
    apply_style()
    if ax is None:
        fig, ax = plt.subplots(figsize=paper_figsize((8, 4), figsize), layout="constrained")
    else:
        fig = ax.figure
    by_area = table.meta.get("skymap") is None
    values = table["cumulative_area_deg2" if by_area else "cumulative"]
    ax.step(np.r_[min(0, min(table["start_s"])), table["stop_s"]], np.r_[0, values], where="post")
    ax.scatter(table["stop_s"], values, s=28, zorder=3)
    ax.grid(alpha=0.2)
    ax.set(
        xlabel="Time since trigger (s)",
        ylim=(0, None),
        ylabel=r"Cumulative area (deg$^2$)" if by_area else "Cumulative sky probability",
    )
    return fig, ax
