"""Static all-sky and GBM diagnostic plots."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable
import warnings

import astropy.units as u
from astropy.coordinates import SkyCoord
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import numpy as np

from jinwu.plotting.plotstyle import (
    apply_style, get_style, paper_figsize, place_legend, save_figure, series_style, set_plot_title,
)

from .models import CoverageResult, Localization, SkyFootprint, SkyMap


def _xy(coords: SkyCoord) -> tuple[np.ndarray, np.ndarray]:
    # Negative longitude makes RA increase toward the left, as in standard
    # astronomical all-sky plots.
    ra = coords.ra.wrap_at(180 * u.deg).radian
    return -np.asarray(ra), np.asarray(coords.dec.radian)


def _set_coordinate_grid(ax, *, wrap_ra=False) -> None:
    def longitude(angle, _position):
        degrees = round(np.rad2deg(angle))
        return rf"{(-degrees % 360) if wrap_ra else degrees}$^\circ$"

    ax.set_longitude_grid(60)
    ax.set_latitude_grid(30)
    ax.xaxis.set_major_formatter(FuncFormatter(longitude))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda angle, _: rf"{round(np.rad2deg(angle))}$^\circ$"))
    ax.grid(True)


def _draw_moc(ax, moc, *, color: str, label: str, linestyle: str = "-", alpha: float = 0.9) -> None:
    # Geometry products retain their converged order (up to 13) for
    # integration, but expanding every boundary cell at that order can turn a
    # static plot into millions of Matplotlib paths.  A display-only degraded
    # copy preserves the visible region without changing any reported MOC.
    try:
        order = int(getattr(moc, "max_order"))
        if order > 7:
            moc = moc.degrade_to_order(7)
    except (AttributeError, TypeError, ValueError):
        pass
    try:
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="invalid value encountered in neighbours_nested")
            warnings.filterwarnings("ignore", message="This method is not stable")
            boundaries = moc.get_boundaries()
    except (AttributeError, ValueError):
        return
    first = True
    for boundary in boundaries:
        x, y = _xy(boundary)
        jumps = np.flatnonzero(np.abs(np.diff(x)) > np.pi)
        starts = np.r_[0, jumps + 1]
        stops = np.r_[jumps + 1, x.size]
        for start, stop in zip(starts, stops):
            if stop - start < 2:
                continue
            ax.plot(
                x[start:stop],
                y[start:stop],
                color=color,
                ls=linestyle,
                alpha=alpha,
                label=label if first else None,
            )
            first = False


def plot_allsky(
    skymap: SkyMap,
    *,
    output: str | Path,
    event_label: str = "GW event",
    footprints: Iterable[SkyFootprint] = (),
    localizations: Iterable[Localization] = (),
    coverages: Iterable[CoverageResult] = (),
    title_suffix: str = "",
    dpi: int = 300,
) -> dict[str, str]:
    """Write an RA-left Mollweide probability map as PNG and PDF."""
    apply_style()
    palette = get_style()["palette"]
    marker_area = plt.rcParams["lines.markersize"] ** 2
    output = Path(output).expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    coords = skymap.skycoord
    x, y = _xy(coords)
    density = np.asarray(skymap.prob_density_sr, dtype=float)
    positive = density[np.isfinite(density) & (density > 0)]
    floor = float(np.percentile(positive, 0.5)) if positive.size else np.finfo(float).tiny
    color = np.ma.masked_where(density <= 0, np.log10(np.maximum(density, floor)))
    fig = plt.figure(figsize=paper_figsize((12, 6.8)), constrained_layout=True)
    ax = fig.add_subplot(111, projection="mollweide")
    points = ax.scatter(x, y, c=color, s=marker_area / 18, linewidths=0, rasterized=True)
    cbar = fig.colorbar(points, ax=ax, orientation="horizontal", pad=0.07, fraction=0.05)
    cbar.set_label(r"log$_{10}$ probability density [sr$^{-1}$]")
    for footprint in footprints:
        if footprint.kind == "credible":
            color, linestyle = palette["band"], ("-" if "50" in footprint.name else "-.")
        else:
            color, linestyle = palette["model"], "--"
        _draw_moc(ax, footprint.moc, color=color, label=footprint.name, linestyle=linestyle)
        if footprint.center is not None and footprint.kind.lower() in {"localization", "position", "candidate"}:
            lx, ly = _xy(footprint.center)
            ax.scatter(
                lx,
                ly,
                marker="*",
                s=2.5 * marker_area,
                color=palette["model"],
                edgecolor=palette["reference"],
                linewidths=plt.rcParams["lines.markeredgewidth"],
                zorder=8,
                label=f"{footprint.name} center",
            )
    for index, coverage in enumerate(coverages):
        if coverage.geometry_footprint is not None:
            _draw_moc(
                ax,
                coverage.geometry_footprint.moc,
                color=palette["background"],
                label=f"{coverage.instrument} geometric",
                linestyle=":",
                alpha=0.75,
            )
        if coverage.state_footprint is not None:
            _draw_moc(
                ax,
                coverage.state_footprint.moc,
                color=palette["band"],
                label=f"{coverage.instrument} state",
                linestyle="--",
                alpha=0.8,
            )
        if coverage.footprint is not None:
            series = series_style(index)
            _draw_moc(ax, coverage.footprint.moc, color=series["color"], linestyle=series["linestyle"],
                      label=f"{coverage.instrument} ({coverage.status})")
    for localization in localizations:
        lx, ly = _xy(localization.center)
        ax.scatter(lx, ly, marker="*", s=3 * marker_area, color=plt.rcParams["axes.facecolor"],
                   edgecolor=palette["reference"], linewidths=plt.rcParams["lines.markeredgewidth"],
                   zorder=8, label=localization.name)
        if localization.radius is not None:
            circle = _circle_points(localization.center, localization.radius)
            cx, cy = _xy(circle)
            jumps = np.flatnonzero(np.abs(np.diff(cx)) > np.pi)
            for start, stop in zip(np.r_[0, jumps + 1], np.r_[jumps + 1, cx.size]):
                if stop - start >= 2:
                    ax.plot(cx[start:stop], cy[start:stop], color=palette["reference"], ls=":")
    _set_coordinate_grid(ax, wrap_ra=True)
    ax.set_xlabel("Right ascension")
    ax.set_ylabel("Declination")
    set_plot_title(ax, f"{event_label}{title_suffix}")
    handles, labels = ax.get_legend_handles_labels()
    if handles:
        place_legend(fig, handles, labels, ncols=3, framealpha=0.9)
    paths = save_figure(fig, output, formats=("png", "pdf"), dpi=dpi)
    png, pdf = paths["png"], paths["pdf"]
    plt.close(fig)
    return {"allsky_png": str(png), "allsky_pdf": str(pdf)}


def _circle_points(center: SkyCoord, radius: u.Quantity, n: int = 180) -> SkyCoord:
    position = np.linspace(0.0, 360.0, n) * u.deg
    return SkyCoord(
        ra=np.repeat(center.ra, n),
        dec=np.repeat(center.dec, n),
        frame="icrs",
    ).directional_offset_by(position, np.repeat(radius, n))


def plot_gbm_diagnostic(
    skymap: SkyMap,
    coverage: CoverageResult,
    *,
    output: str | Path,
    event_label: str = "GW event",
    dpi: int = 300,
) -> dict[str, str]:
    """Write a compact GBM geometry diagnostic with detector directions."""
    apply_style()
    palette = get_style()["palette"]
    marker_area = plt.rcParams["lines.markersize"] ** 2
    output = Path(output).expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    fig = plt.figure(figsize=paper_figsize((12, 6.8)), constrained_layout=True)
    ax = fig.add_subplot(111, projection="mollweide")
    coords = skymap.skycoord
    x, y = _xy(coords)
    ax.scatter(x, y, c=np.asarray(skymap.pixel_probability), s=marker_area / 30, cmap="Greys", alpha=0.55, rasterized=True)
    if coverage.geometry_footprint is not None:
        _draw_moc(ax, coverage.geometry_footprint.moc, color=palette["background"], label="Earth-visible geometry", linestyle=":", alpha=0.75)
    if coverage.state_footprint is not None:
        _draw_moc(ax, coverage.state_footprint.moc, color=palette["band"], label="POSHIST state", linestyle="--", alpha=0.8)
    if coverage.footprint is not None:
        _draw_moc(ax, coverage.footprint.moc, color=series_style(0)["color"], label=f"GBM ({coverage.status})", linestyle="-")
    # Detector identifiers are already next to their pointing directions.
    # Use one marker per family in the legend, keeping individual artist IDs.
    handles, labels = ax.get_legend_handles_labels()
    detector_centers = coverage.metadata.get("detector_centers", {})
    for name, value in detector_centers.items():
        try:
            center = SkyCoord(value[0] * u.deg, value[1] * u.deg)
            dx, dy = _xy(center)
            nai = name.startswith("n")
            family = "NaI" if nai else "BGO"
            point = ax.scatter(dx, dy, marker="^" if nai else "s", s=1.25 * marker_area,
                               color=series_style(0 if nai else 1)["color"],
                               linewidths=plt.rcParams["lines.markeredgewidth"], label=name)
            if family not in labels:
                handles.append(point)
                labels.append(family)
            label_offset = 0.6 * plt.rcParams["font.size"]
            above_equator = float(dy) >= 0
            ax.annotate(name, xy=(float(dx), float(dy)),
                        xytext=(label_offset, label_offset if above_equator else -label_offset),
                        textcoords="offset points", color=palette["text"], ha="left",
                        va="bottom" if above_equator else "top")
        except (TypeError, ValueError, IndexError):
            continue
    _set_coordinate_grid(ax)
    status_label = (
        "30-orbit prediction"
        if coverage.status == "predicted_30_orbit"
        else coverage.status
    )
    set_plot_title(ax, f"{event_label} — GBM geometry ({status_label})")
    geometry_state = coverage.metadata.get("geometry_state", {})
    if isinstance(geometry_state, dict):
        saa = geometry_state.get("saa")
        good = geometry_state.get("good")
        reference = coverage.reference_time.utc.isot if coverage.reference_time is not None else "unknown"
        ax.text(
            0.99,
            0.02,
            f"SAA={saa}  good={good}\nreference={reference}",
            transform=ax.transAxes,
            ha="right",
            va="bottom",
            bbox={"facecolor": plt.rcParams["axes.facecolor"], "alpha": 0.8,
                  "edgecolor": palette["reference"], "linewidth": plt.rcParams["axes.linewidth"]},
        )
    if handles:
        place_legend(fig, handles, labels, ncols=4, framealpha=0.9)
    paths = save_figure(fig, output, formats=("png", "pdf"), dpi=dpi)
    png, pdf = paths["png"], paths["pdf"]
    plt.close(fig)
    return {"gbm_png": str(png), "gbm_pdf": str(pdf)}
