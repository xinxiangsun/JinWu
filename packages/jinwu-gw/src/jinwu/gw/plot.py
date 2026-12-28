"""ICRS probability density and GBM diagnostics on a common LIGO WCS."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Iterable, Mapping

import astropy.units as u
import matplotlib.patheffects as effects
import matplotlib.pyplot as plt
import numpy as np
from astropy.coordinates import SkyCoord, UnitSphericalRepresentation, get_body, get_sun
from astropy.table import Table
from jinwu.localization import instrument_unions
from jinwu.localization.skymap import pixel_indices
from jinwu.plotting.plotstyle import (
    _available_cjk_fonts,
    apply_style,
    get_style,
    paper_figsize,
    place_legend,
    save_figure,
    series_style,
    set_plot_title,
)
from jinwu.plotting.sky import draw_position, draw_sky_path
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.text import Text

from .instruments import format_probability
from .models import CoverageResult, Localization, SkyFootprint, SkyMap


def _density(ax, sky, diagnostic):
    """Reproject native cells, leaving holes and zero-probability pixels blank."""
    density = np.asarray(sky.prob_density_sr, float)
    peak = np.log10(density.max())
    low = max(peak - 5, np.log10(density[density > 0].min()))
    if low >= peak:
        low = peak - 1
    base = plt.get_cmap("Greys" if diagnostic else get_style()["cmap"])
    colors = base(np.linspace(0, 1, 256))
    # Keep low-density tails legible without drawing a sharp artificial edge.
    colors[:, 3] = np.clip(np.linspace(0, 3, 256), 0, 1)
    cmap = ListedColormap(colors, name=base.name)
    options = dict(cmap=cmap, vmin=low, vmax=peak, interpolation="nearest", rasterized=True)
    # Test for a full partition in integer order-29 cell units. A small
    # missing fine cell is not detectable via a rounded solid-angle sum.
    units = np.left_shift(np.int64(1), 2 * (29 - sky.levels))
    if units.sum() == 12 * 4**29:
        # ligo.skymap expects signed UNIQ. Do not modify the caller's FITS table.
        table = Table({"UNIQ": np.asarray(sky.uniq, dtype=np.int64), "PROBDENSITY": density}, copy=False)
        image = ax.imshow_hpx((table, "ICRS"), order="nearest-neighbor", **options)
    else:
        # The LIGO multi-order reprojection assumes complete, disjoint coverage.
        y, x = np.indices(ax.wcs.array_shape)
        coords = ax.wcs.pixel_to_world(x, y)
        valid = np.isfinite(coords.ra.deg)
        indices = pixel_indices(sky.levels, sky.ipix, coords[valid])
        values = np.full(x.shape, np.nan)
        values[valid] = np.where(indices >= 0, density[indices], np.nan)
        image = ax.imshow(values, origin="lower", **options)
    image.set_data(np.ma.log10(np.ma.masked_less_equal(image.get_array(), 0)))
    return image


def _outline(ax, grid, moc, color, style, *, shade=False, fill=False):
    """Sample the final MOC on the viewport. A null style requests fill only."""
    x, y, valid, ra, dec = grid
    mask = np.zeros(valid.shape, dtype=float)
    mask[valid] = moc.contains_lonlat(ra, dec)
    mask = np.ma.array(mask, mask=~valid)
    if shade or fill:
        ax.contourf(x, y, mask, levels=[-.5, .5] if shade else [.5, 1.5], colors=[color],
                    alpha=.19 if shade else .23, zorder=1)
    if style is None or mask.max() == mask.min():
        return
    line = ax.contour(x, y, mask, levels=[.5], colors=[color], linestyles=[style],
                      linewidths=plt.rcParams["lines.linewidth"], zorder=3)
    line.set_path_effects([effects.withStroke(linewidth=plt.rcParams["lines.linewidth"] + 1.,
                                             foreground=plt.rcParams["axes.facecolor"], alpha=.72)])


def _sky_grid(ax):
    x = np.linspace(*ax.get_xlim(), 1601)
    y = np.linspace(*ax.get_ylim(), 801)
    ra, dec = ax.wcs.pixel_to_world_values(*np.meshgrid(x, y))
    valid = np.isfinite(ra) & np.isfinite(dec)
    return x, y, valid, ra[valid] * u.deg, dec[valid] * u.deg


def _wxt_overlay(ax, grid, chips, palette, legend):
    """Shade the final union once. Trace the physical edges, including narrow gaps."""
    color = palette["net"]
    union = instrument_unions(chips, uppercase=True)["WXT"]
    _outline(ax, grid, union, color, None, fill=True)
    for chip in chips:
        draw_sky_path(ax, chip.vertices, closed=True, color=color, lw=.95, zorder=2.5,
                      gid=f"wxt-cmos-{chip.metadata['cmos']}", solid_joinstyle="round",
                      path_effects=[effects.withStroke(linewidth=1.45, foreground=plt.rcParams["axes.facecolor"])])
    visible = all(chip.metadata.get("visible_only") for chip in chips)
    legend["WXT visible" if visible else "WXT FoV (unfiltered)"] = Patch(facecolor=color, alpha=.23)
    legend["CMOS edges"] = Line2D([], [], color=color, lw=1.1)


def _axis_label(ax, name, point, dec, *, highlight=False, detector=False):
    size = plt.rcParams["font.size"]
    gap = (1.1 if highlight else .8 if detector else .6) * size
    # Move labels inwards at the limb. Keep the marker at its true sky coordinate.
    offset = (-gap if point[0] > .82 * ax.get_xlim()[1] else gap, gap if dec >= 0 else -gap)
    palette = get_style()["palette"]
    leader = dict(arrowstyle="-", color=palette["text"], lw=.6 if detector else .8,
                  shrinkB=(.45 if detector else .75) * size)
    return ax.annotate(name, xy=point, xytext=offset, textcoords="offset points",
                       color=palette["text"], zorder=7, weight="bold" if highlight else "normal",
                       arrowprops=leader if highlight or detector else None, fontsize="medium",
                       ha="left", va="bottom" if dec >= 0 else "top",
                       path_effects=[effects.withStroke(linewidth=2.6, foreground=plt.rcParams["axes.facecolor"])])


def _detectors(ax, centers, legend, *, overlay=False):
    labels = []
    size = 1.25 * plt.rcParams["lines.markersize"]**2
    if overlay:
        # BGO and nearby NaI axes can be only a few degrees apart.
        size = min(.8 * plt.rcParams["font.size"], .68 * ax.figure.get_figwidth()) ** 2
    for name, (ra, dec) in centers.items():
        nai = name.startswith("n")
        family = "NaI" if nai else "BGO"
        point = tuple(map(float, ax.wcs.world_to_pixel_values(ra, dec)))
        marker = ax.scatter(*point, marker="^" if nai else "s", s=size, gid=f"gbm-{name}", clip_on=False,
                            color=series_style(0 if nai else 1)["color"], label=name,
                            edgecolor=plt.rcParams["axes.facecolor"], linewidths=.75, zorder=6)
        legend.setdefault(f"GBM {family}" if overlay else family, marker)
        labels.append(_axis_label(ax, name, point, dec, detector=overlay))
    return labels


def _separate_labels(ax, labels):
    if not labels:
        return
    fig = ax.figure
    fig.draw_without_rendering()
    from matplotlib.transforms import Bbox

    occupied = [t.get_window_extent() for t in ax.texts if t not in labels]
    for coord in ax.coords:
        occupied.extend(getattr(getattr(coord, "_ticklabels", None), "_all_bboxes", ()))
    for marker in ax.collections:
        if hasattr(marker, "get_sizes") and len(marker.get_sizes()):
            radius = .6 * np.sqrt(np.max(marker.get_sizes())) * fig.dpi / 72
            for x, y in marker.get_offset_transform().transform(marker.get_offsets()):
                occupied.append(Bbox.from_extents(x-radius, y-radius, x+radius, y+radius))
    bounds = ax.get_window_extent()
    center = np.array([bounds.x0 + bounds.width / 2, bounds.y0 + bounds.height / 2])
    scales = np.array([bounds.width / 2, bounds.height / 2])
    # A label on a dense GW arc can obscure an entire mode.
    density = np.ma.asarray(ax.images[0].get_array()) if ax.images else None

    def position(label, dx, dy):
        label.set_position((dx, dy))
        label.set_ha("left" if dx > 0 else "right")
        label.set_va("bottom" if dy > 0 else "top")
        # Update the annotation transform, then measure text alone. The
        # leader necessarily intersects the marker it points at.
        label.get_window_extent()
        return Text.get_window_extent(label).padded(1.5 * fig.dpi / 72)

    for label in labels:
        x, y = label.get_position()
        best, score = (x, y), np.inf
        offsets = ((i*x, j*y) for a, b in ((1, 1), (1, 2), (2, 1), (1, 3), (3, 1), (2, 2))
                   for i, j in ((a, b), (-a, b), (a, -b), (-a, -b)))
        for dx, dy in offsets:
            box = position(label, dx, dy)
            outside = np.max(np.linalg.norm((box.corners() - center) / scales, axis=1)) > .99
            penalty = 10 * outside + box.count_overlaps(occupied)
            if not penalty and density is not None and label.arrow_patch is not None:
                x0, y0, x1, y1 = np.rint(box.transformed(ax.transData.inverted()).extents).astype(int)
                patch = density[max(0, y0):y1+1, max(0, x0):x1+1]
                if patch.size and patch.count():
                    penalty += .5 * np.clip(ax.images[0].norm(patch.max()), 0., 1.)
            if penalty < score:
                best, score = (dx, dy), penalty
            if penalty == 0:
                break
        occupied.append(position(label, *best))


def _coverage_strip(ax, names, probabilities, gbm, palette):
    """Place posterior integrals outside the map. A missing instrument invalidates its joint cell."""
    ax.set_axis_off()
    columns = list(names)
    if len(names) > 1:
        columns.append("_and_".join(names))
    for i, key in enumerate(columns):
        x = (i + .5) / len(columns)
        if i:
            ax.axvline(i / len(columns), .12, .87, color=palette["muted"], alpha=.45, lw=.7)
        value = format_probability(probabilities.get(key), unknown="Unknown")
        label = key
        if "_and_" in key:
            label = "Joint geometry"
        elif key == "GBM" and gbm is not None:
            if gbm.status == "observed":
                label = "GBM  ·  POSHIST"
            elif gbm.status == "predicted_30_orbit":
                label = "GBM  ·  Forecast"
        elif key in ("GRM", "ECLAIRs"):
            label += "  ·  Model"
        ax.text(x, .74, label, ha="center", va="center", transform=ax.transAxes, color=palette["text"])
        ax.text(x, .27, value, ha="center", va="center", transform=ax.transAxes, weight="bold",
                fontsize="large", color=palette["data"] if "_and_" in key else palette["text"])


def _render(sky, output, event_label, fields, locations, coverages, suffix, dpi, formats,
            diagnostic, probabilities=None, instruments=None, gbm_detectors=()):
    from ligo.skymap.plot import marker as sky_marker  # registers the ICRS projection

    apply_style()
    palette = get_style()["palette"]
    strip = bool(instruments) and not diagnostic
    fig = plt.figure(figsize=paper_figsize((12, 7.8 if strip else 6.8)), constrained_layout=True)
    try:
        grid_spec = fig.add_gridspec(2, 1, height_ratios=(8, 1)) if strip else None
        ax = fig.add_subplot(grid_spec[0] if strip else 111, projection="astro degrees mollweide",
                             center=SkyCoord(0, 0, unit="deg"))
        ax.set_autoscale_on(False)
        image = _density(ax, sky, diagnostic)
        if not diagnostic:
            cbar = fig.colorbar(image, ax=ax, orientation="horizontal", pad=.06, shrink=.68, fraction=.05)
            cbar.set_label(r"$\log_{10}$ probability density $[\mathrm{sr}^{-1}]$")
        # The two edges represent the same meridian. Avoid duplicate 180° labels
        # on top of real sources or solar-system markers near the seam.
        ax.coords[0].set_ticks(values=[0, 60, 120, 240, 300] * u.deg)
        ax.coords[1].set_ticks(spacing=30 * u.deg)
        for coord in ax.coords:
            coord.set_major_formatter("d")
            coord.set_ticklabel(exclude_overlapping=True, color=palette["text"])
        ax.coords.grid(color=palette["muted"], linestyle=":", alpha=.52, linewidth=.7)
        ax.set_xlabel("")
        ax.text(.01, .99, r"ICRS   $\alpha$  $\leftarrow$", ha="left", va="top",
                transform=ax.transAxes, color=palette["muted"])
        ax.set_ylabel("Declination")
        grid = _sky_grid(ax)
        legend = {}
        gbm = next((c for c in coverages if c.instrument == "GBM"), None)
        predicted = gbm is not None and gbm.status == "predicted_30_orbit"
        when = gbm.target_time if gbm else None
        heading = "GBM pointing" if diagnostic else "GW sky localization"
        title = f"{event_label}   /   {heading}{suffix}"
        if when is not None:
            title += f"     ·     {when.utc.isot} UTC"
        set_plot_title(ax, title, pad=12)

        for index, item in enumerate(coverages):
            region = item.geometry_footprint
            if item.instrument == "GBM" and region is not None:
                _outline(ax, grid, region.as_moc(), palette["data"], "-", shade=True)
                label = "Earth occultation" if diagnostic else "Fermi Earth occultation"
                legend[label] = Patch(facecolor=palette["data"], alpha=.25, edgecolor=palette["data"])
            if item.footprint is None:
                continue
            style = series_style(index)
            color, ls = style["color"], style["linestyle"]
            if region is not None and item.footprint.as_moc() == region.as_moc():
                continue
            _outline(ax, grid, item.footprint.as_moc(), color, ls)
            label = f"{item.instrument} ({'estimated' if predicted else item.status})"
            legend[label] = Line2D([], [], color=color, ls=ls)

        labels, chips = [], []
        for field in fields:
            if (field.kind == "wxt_geometry" and field.vertices is not None and "cmos" in field.metadata
                    and field.instrument.upper() == "WXT" and not field.metadata.get("predicted")):
                chips.append(field)
                continue
            if (field.kind == "display_only" and field.metadata.get("kind") == "pointing"
                    and field.center is not None and field.as_moc().sky_fraction == 0):
                point = tuple(map(float, ax.wcs.world_to_pixel(field.center)))
                name = field.name.removesuffix(" (display only)")
                grd = name.startswith("GRD")
                marker = ax.scatter(
                    *point, marker="D" if grd else "P", color=palette["text"], zorder=6,
                    s=(1.02 * plt.rcParams["font.size"])**2, edgecolor=plt.rcParams["axes.facecolor"],
                    linewidths=1.25, gid=f"pointing-{name}", clip_on=False,
                )
                key = "GRM axes" if grd else ("SVOM axis" if name == "SVOM" else "Pointing only")
                legend.setdefault(key, marker)
                labels.append(_axis_label(ax, name, point, field.center.dec.deg, highlight=True))
                continue
            credible = field.kind == "credible"
            half = "50" in field.name
            if credible:
                color = palette["model"] if half else palette["band"]
            elif field.instrument.upper() == "FXT" or not field.is_coverage:
                color = palette["secondary"]
            else:
                color = palette["net"]
            style = ("-" if half else "--") if credible else ("-" if field.is_coverage else ":")
            if field.kind == "planned":
                color, style = palette["net"], "--"
            if field.kind == "display_only":
                color, style = palette["muted"], ":"
                if field.instrument.upper() == "ECLAIRS":
                    color = palette["secondary"]
                    style = "--" if field.metadata.get("fully_coded") else ":"
                    if field.metadata.get("earth_removed"):
                        color, style = palette["block_sig_edge"], "-."
            _outline(ax, grid, field.as_moc(), color, style, fill=field.is_coverage)
            if field.is_coverage and field.moc is not None and 0. < field.moc.sky_fraction < 2e-4:
                # A sub-degree field can otherwise disappear between display samples.
                center = field.center if field.center is not None else field.moc.barycenter()
                ax.scatter(*ax.wcs.world_to_pixel(center), marker="+", s=75, color=color, zorder=5)
            confidence = field.metadata.get("confidence", field.metadata.get("confidence_level",
                                             field.metadata.get("credible_level")))
            label = field.name if confidence is None else f"{field.name} ({float(confidence):.0%})"
            legend[label] = Line2D([], [], color=color, ls=style)
            if field.center is not None and not field.is_coverage and not credible:
                marker = "D" if field.metadata.get("kind") == "pointing" else "*"
                ax.scatter(*ax.wcs.world_to_pixel(field.center), color=color, marker=marker, zorder=5,
                           s=3 * plt.rcParams["lines.markersize"]**2, edgecolor=palette["reference"])
        if chips:
            _wxt_overlay(ax, grid, chips, palette, legend)
        for loc in locations:
            legend[loc.name] = draw_position(ax, loc, color=palette["model"], marker="*", label=loc.name)

        if when is not None:
            for name, obj, symbol, color in (("Sun", get_sun(when), sky_marker.sun, palette["model"]),
                                             ("Moon", get_body("moon", when), sky_marker.moon(-130), palette["text"])):
                direction = obj.frame.realize_frame(obj.represent_as(UnitSphericalRepresentation))
                coord = SkyCoord(direction).icrs
                xy = tuple(map(float, ax.wcs.world_to_pixel(coord)))
                # Symbols denote directions only, without physical sizes or lunar phase.
                body = ax.scatter(*xy, marker=symbol, color=color, linewidths=1.8, clip_on=False,
                                  s=(1.8 * plt.rcParams["font.size"])**2, zorder=6, gid=name)
                body.set_path_effects([effects.withStroke(linewidth=3.8, foreground=plt.rcParams["axes.facecolor"])])
                labels.append(_axis_label(ax, name, xy, coord.dec.deg, highlight=True))
        if gbm is not None:
            centers = gbm.metadata.get("detector_centers", {})
            if diagnostic:
                labels.extend(_detectors(ax, centers, legend))
            elif gbm_detectors:
                selected = {k: centers[k] for k in gbm_detectors if k in centers}
                labels.extend(_detectors(ax, selected, legend, overlay=True))
            state = gbm.metadata.get("geometry_state", {})
            flags = f"SAA={state.get('saa')}   good={state.get('good')}" if state else ""
            if flags and not diagnostic:
                flags = "GBM   " + flags
            status = ("GBM coverage unknown" if gbm.probability is None
                      else f"GBM   {format_probability(gbm.probability)}")
            if gbm.status == "observed":
                status += "  ·  POSHIST"
            if predicted:
                font = next(iter(_available_cjk_fonts()), None)
                text = "30 轨预测" if font else "30-orbit prediction"
                ax.text(.01, .925, text, transform=ax.transAxes, ha="left", va="top", fontfamily=font,
                        color=palette["model"], weight="bold")
                flags += f"\nRef.  {gbm.reference_time.utc.isot} UTC"
            ax.text(.99, .01, flags.strip(), transform=ax.transAxes, ha="right", va="bottom",
                    color=palette["text"], bbox=dict(facecolor=plt.rcParams["axes.facecolor"],
                                                    alpha=.86, edgecolor="none", pad=1.5))
            if probabilities and probabilities.get("EP") is not None:
                joint = probabilities.get("GBM_and_EP")
                status += (f"\nEP  {format_probability(probabilities['EP'])}    ·    "
                           f"EP ∩ GBM  {format_probability(joint, unknown='unknown')}")
            if instruments is None:
                ax.text(.01, .01, status, ha="left", va="bottom", transform=ax.transAxes,
                        color=palette["text"], weight="bold")
        if strip:
            _coverage_strip(fig.add_subplot(grid_spec[1]), instruments, probabilities or {}, gbm, palette)
        if legend:
            place_legend(fig, list(legend.values()), list(legend), placement="bottom", ncols=6)
        _separate_labels(ax, labels)
        paths = save_figure(fig, output, formats=formats, dpi=dpi)
        prefix = "gbm" if diagnostic else "allsky"
        return {f"{prefix}_{fmt}": str(paths[fmt]) for fmt in formats}
    finally:
        plt.close(fig)


def plot_allsky(
    skymap: SkyMap, *, output: str | Path, event_label: str = "GW event",
    footprints: Iterable[SkyFootprint] = (), localizations: Iterable[Localization] = (),
    coverages: Iterable[CoverageResult] = (), title_suffix: str = "", dpi: int = 300,
    probabilities: Mapping[str, float | None] | None = None,
    instruments: tuple[str, ...] | None = None,
    formats: tuple[str, ...] = ("png", "pdf"),
    gbm_detectors: bool | str | Iterable[str] = False,
) -> dict[str, str]:
    """Export ICRS density (sr⁻¹), credible MOCs, coverage and candidates.

    Set gbm_detectors to True, "NaI", "BGO" or detector names (e.g. ["n0", "b1"])
    to label recorded axes. This never filters the detector union or probabilities.
    """
    from jinwu.fermi.detectors import gbm_detector_names

    return _render(skymap, output, event_label, tuple(footprints), localizations, tuple(coverages),
                   title_suffix, dpi, formats, False, probabilities, instruments, gbm_detector_names(gbm_detectors))


def _report_overlays(result, masks=None):
    """Use the same layers for the pipeline and a later plot of a saved result."""
    event = result.event
    label = event.superevent_id
    if event.alert_type == "GWTC":
        label += f"  ·  {event.metadata['catalog']}"
    elif event.alert_type != "LOCAL":
        label += f"  ·  {event.alert_type}"
    info = result.provenance
    levels = sorted(round(100 * float(key)) for key in result.credible_regions)
    if masks is None:
        from mocpy import MOC

        directory = Path(result.output_paths["coverage_json"]).parent
        keys = [f"GW_{level}" for level in levels]
        keys.extend(("ECLAIRs_fov", "ECLAIRs_fully_coded_fov", "ECLAIRs", "WXT_plan"))
        paths = info["masks"]
        masks = {key: MOC.from_fits(directory / paths[key]) for key in keys if key in paths}
    layers = [SkyFootprint(f"GW {level}% credible", masks[f"GW_{level}"], kind="credible")
              for level in levels]
    fields = result.coverages[1:]
    if info.get("ep_plan", {}).get("status") == "planned":
        plan = info["ep_plan"]
        layers.append(SkyFootprint(
            "WXT plan only · " + format_probability(plan["probability"]), masks["WXT_plan"],
            kind="planned", source=plan["source"], valid_from=plan["start_utc"], valid_to=plan["end_utc"],
            metadata={"instrument": "WXT", "predicted": True},
        ))
    layers.extend(c.footprint for c in fields if c.status == "provided" and c.footprint.kind == "wxt_geometry")
    if info.get("svom"):
        from ._svom import display_fields

        layers.extend(display_fields(info["svom"], masks))
    layers.extend(
        replace(c.footprint, kind="display_only", name=f"{c.instrument} (display only)")
        if c.status == "display_only" else c.footprint
        for c in fields if c.status != "inactive" and c.footprint.kind != "wxt_geometry"
    )
    simulated = any(c.footprint.metadata.get("simulated") is True for c in fields)
    return dict(event_label=label, footprints=layers, coverages=result.coverages[:1],
                title_suffix="  ·  Simulation" if simulated else "", probabilities=result.probabilities,
                instruments=info["settings"].get("instruments"))


def plot_gbm_diagnostic(
    skymap: SkyMap, coverage: CoverageResult, *, output: str | Path, event_label: str = "GW event",
    footprints: Iterable[SkyFootprint] = (), dpi: int = 300, formats: tuple[str, ...] = ("png", "pdf"),
) -> dict[str, str]:
    """Export the GBM detector directions and state at the reference epoch."""
    return _render(skymap, output, event_label, tuple(footprints), (), (coverage,), "", dpi, formats, True)
