"""Draw the same sky positions on the optical, FXT detail and ROSAT maps."""

import json
from pathlib import Path

import astropy.units as u
import numpy as np
from astropy.coordinates import SkyCoord

from jinwu.localization.catalogs import DR11, DR11_PIXEL_SCALE, NoImageCoverage
from jinwu.localization.images import SkyImage, _SURVEY_LABELS, _position, download_cutout
from jinwu.utils.provenance import sha256_file, write_json

from ._aladin import image_layer

MAX_MARKERS = 5
_MARKERS = {
    "host_candidates": ("s", "Host candidate"),
    "nearby_stars": ("o", "Catalog star candidate"),
    "counterparts": ("o", "Candidate"),
    "rosat": ("o", "Candidate"),
}
_XRAY = {"rosat": ("2RXS", "s", "#fc806d"), "erass": ("eRASS1", "D", "#69dfcb")}


def _chart(field, folder, kind, image, markers, *, title, zoom=None, detail=None, sources=None):
    import matplotlib.patheffects as effects
    import matplotlib.pyplot as plt
    from astropy.visualization.wcsaxes import SphericalCircle
    from jinwu.plotting.plotstyle import (
        apply_style, paper_figsize, place_legend, resolve_layout, save_figure, set_plot_title,
    )

    output = folder / f"{kind}.png"
    marker, label = _MARKERS[kind]
    color = "#f9ce52"
    apply_style()
    panels = 2 if zoom else 1
    if zoom:
        zoom_center, half_width = zoom
        detail = detail or image
        x, y = detail.wcs.world_to_pixel(zoom_center)
        scales = [v.to_value(u.arcsec) for v in detail.wcs.proj_plane_pixel_scales()]
        dx, dy = half_width / np.asarray(scales)
    # WCSAxes computes projected tick boxes during drawing. Keep the two
    # equal-scale viewports independent of the zoomed-out circle extents.
    scale = plt.rcParams["font.size"] / 10
    width = paper_figsize((5.6 * panels, 5))[0]
    rows = panels if width / scale < 5.3 else 1
    cols = panels // rows
    layout = resolve_layout("image", nrows=rows, ncols=cols)
    width, height = layout["figure_kwargs"]["figsize"]
    fig = plt.figure(figsize=(width, height), layout="none")
    try:
        for panel in range(panels):
            view = detail if panel else image
            ax = fig.add_subplot(rows, cols, panel + 1, projection=view.wcs)
            pixels = view.pixels
            ax.imshow(pixels, origin="lower", cmap="gray" if pixels.ndim == 2 else None)
            ax.set_autoscale_on(False)
            transform = ax.get_transform("icrs")
            for key, (name, shape, edge) in _XRAY.items():
                if sources and (points := sources[key]):
                    ax.scatter([s["ra_deg"] for s in points], [s["dec_deg"] for s in points],
                               transform=transform, s=145 * scale**2, facecolors="none",
                               edgecolors=edge, marker=shape, lw=1.3 * scale, label=name)
            for index, circle in enumerate(field.circles):
                instrument, _, origin = circle["kind"].partition("_")
                coord = field.positions[index]
                radius = circle["radius_arcsec"]
                size = f"{radius/60:g}′" if radius >= 60 else f"{radius:g}″"
                origin = " " + origin if origin else ""
                ax.add_patch(SphericalCircle((coord.ra, coord.dec), radius * u.arcsec,
                             transform=transform, fill=False, color=f"C{index % 10}",
                             lw=plt.rcParams["lines.linewidth"], label=f"{instrument.upper()}{origin} · {size}"))
            if panel:
                ax.set(xlim=(x-dx, x+dx), ylim=(y-dy, y+dy))
                set_plot_title(ax, "Candidate detail" if kind == "counterparts" else "FXT detail")
            if markers:
                ax.scatter([row["ra_deg"] for row in markers], [row["dec_deg"] for row in markers],
                           transform=transform, marker=marker, s=40 * scale**2, facecolors="none",
                           edgecolors=color, label=label)
                offsets = ((6, -8), (8, -3), (7, 9), (-8, -2), (-6, 12))
                if kind in ("counterparts", "rosat"):
                    offsets = ((-10, -17), (11, -16), (13, 6), (-12, 4), (-8, 13))
                for row, (dx_label, dy_label) in zip(markers, offsets):
                    position = (row["ra_deg"], row["dec_deg"])
                    if panels == 2:
                        px, py = detail.wcs.world_to_pixel(_position(row))
                        # Label each object once, in the most detailed panel containing it.
                        if bool(panel) != (abs(px - x) <= dx and abs(py - y) <= dy):
                            continue
                    ax.annotate(
                        row["label"], position, xycoords=transform, xytext=(dx_label * scale, dy_label * scale),
                        textcoords="offset points", color=color, clip_on=True,
                        ha="left" if dx_label > 0 else "right", va="center",
                        path_effects=[effects.withStroke(linewidth=1.6 * scale, foreground="#191920")],
                        arrowprops=dict(arrowstyle="-", color=color, lw=.5 * scale, shrinkB=3 * scale),
                    )
            for source in field.counterparts:
                coord = _position(source)
                ax.scatter(coord.ra.deg, coord.dec.deg, transform=transform, marker="+",
                           color="cyan", s=80 * scale**2, label=source["name"])
            if not panel:
                set_plot_title(ax, title)
            ax.set(xlabel="RA (ICRS)", ylabel="Dec (ICRS)")
            for coord in ax.coords:
                coord.set_major_formatter("d.ddd")
                coord.set_ticks(number=3 if width / (cols * scale) < 4 else 5)
                coord.set_ticklabel(exclude_overlapping=True)
        fig.subplots_adjust(left=.78 * scale / width, right=.98, bottom=.56 * scale / height,
                            top=1 - .34 * scale / height, wspace=.38, hspace=.34)
        handles, labels = fig.axes[0].get_legend_handles_labels()
        key = place_legend(fig, handles, labels, placement="bottom", ncols=4 if panels == 2 else 3,
                           frameon=False, borderaxespad=.5)
        if layout["savefig_kwargs"]["bbox_inches"] is None:
            key_height = key.get_window_extent().height / fig.dpi
            fig.subplots_adjust(bottom=(.7 * scale + key_height) / height)
        save_figure(fig, output, **layout["savefig_kwargs"])
    finally:
        plt.close(fig)
    return {"path": str(output), "markers": markers}


def _markers(rows, anchor, flag, prefix):
    """Select a short display list near the most precise X-ray position."""
    unique = {(row["catalog"], row["source_id"]): row for row in rows if row[flag]}
    if not unique:
        return []
    sources = list(unique.values())
    positions = SkyCoord([row["ra_deg"] for row in sources], [row["dec_deg"] for row in sources], unit="deg")
    distances = anchor.separation(positions).arcsec
    selected = []
    for index in np.argsort(distances, kind="stable"):
        # Suppress nearly coincident marks across catalogs for display only.
        if any(sources[index]["catalog"] != sources[other]["catalog"]
               and positions[index].separation(positions[other]).arcsec < 1 for other in selected):
            continue
        selected.append(index)
        if len(selected) == MAX_MARKERS:
            break
    return [dict(label=f"{prefix}{number}", **{key: sources[index][key]
                 for key in ("ra_deg", "dec_deg", "catalog", "source_id")},
                 separation_arcsec=float(distances[index])) for number, index in enumerate(selected, 1)]


def _cutout(field, path, metadata, *, supplied, surveys, online):
    """Use a local FITS or a successful prior download before contacting a survey."""
    if supplied:
        return Path(supplied), None
    if path.is_file() and metadata.is_file():
        return path, json.loads(metadata.read_text())
    if not online:
        return None, {"status": "offline"}
    query = download_cutout(field.center, field.extent_arcsec*u.arcsec, path, surveys=surveys,
                            localizations=field.circles, counterparts=field.counterparts)
    write_json(metadata, query)
    return (path if path.is_file() else None), query


def _detail_image(field, folder, query, *, path, online):
    """Preserve native DR11 sampling at the FXT position when the overview was resampled."""
    fxt = [(c, pos) for c, pos in zip(field.circles, field.positions) if c["kind"].split("_")[0] == "fxt"]
    if not fxt:
        return None, None, {}
    center = min(fxt, key=lambda pair: pair[0]["radius_arcsec"])[1]
    radius = max(center.separation(pos).arcsec + c["radius_arcsec"] for c, pos in fxt)
    if max(c["radius_arcsec"] for c in field.circles) < 3 * radius:
        return None, None, {}
    zoom = center, 1.4 * radius
    circles = [c for c, _ in fxt]
    if not path and query and query["survey"] == DR11 and query["parameters"]["pixscale"] > DR11_PIXEL_SCALE:
        native = folder / "detail.fits"
        if online and (not native.is_file() or "detail" not in query):
            query["detail"] = download_cutout(center, zoom[1]*u.arcsec, native, surveys=(DR11,), localizations=circles)
            write_json(folder / "image_query.json", query)
        if query.get("detail", {}).get("status") == "completed":
            path = native
    if not path:
        return zoom, None, {}
    try:
        image = SkyImage.read(path, localizations=circles)
        if image.status != "completed":
            raise NoImageCoverage("Partial FXT coverage in the detail image")
        return zoom, image, dict(detail_image_fits=str(path), detail_image_sha256=sha256_file(path))
    except (OSError, ValueError, KeyError, IndexError) as exc:
        return zoom, None, {"detail_error": str(exc)}


def _rosat_chart(field, folder, sources, layers, *, supplied, online):
    path, query = _cutout(field, folder / "rass.fits", folder / "rass_query.json",
                          supplied=supplied, surveys=("RASS",), online=online)
    if not path and query["status"] == "offline":
        return {"status": "offline"}
    result = {"query": query} if query else {}
    if not path:
        return dict(result, status=query["status"])
    image = SkyImage.read(path, localizations=field.circles, counterparts=field.counterparts)
    if image.data.ndim != 2:
        raise ValueError("Supply a ROSAT RASS 2D FITS image")
    if layers is not None:
        layers["RASS"] = image_layer(image, "ROSAT / RASS")
    title = "ROSAT / RASS" + (" · 0.1–2.4 keV" if image.survey == "RASS bbC" else "")
    figure = _chart(field, folder, "rosat", image, sources["objects"][:1], title=title, sources=sources)
    return dict(result, status=image.status, image_fits=str(path), image_sha256=sha256_file(path), path=figure["path"])


def save_charts(field, folder, config, *, surveys, rows, sources):
    """Build chart products and Aladin layers without changing the catalog results."""
    mode = config["mode"]
    layers = {} if mode != "host" and config.get("aladin", True) else None
    figures = {}
    result = {"figures": figures}
    markers = {}
    if mode != "host":
        markers["counterparts"] = sources["objects"][:MAX_MARKERS]
        if config.get("rosat", True):
            try:
                rosat = _rosat_chart(field, folder, sources, layers, supplied=config.get("rosat_image_fits"),
                                     online=config["online"])
            except (OSError, ValueError, RuntimeError) as exc:
                rosat = dict(status="failed", error=str(exc))
            result["rosat"] = rosat
            if rosat.get("path"):
                figures["rosat"] = dict(path=rosat["path"], markers=sources["objects"][:1])
    if mode != "counterpart":
        markers["host_candidates"] = _markers(rows, field.anchor_position, "host_candidate", "G")
        markers["nearby_stars"] = _markers(rows, field.anchor_position, "stellar_candidate", "S")

    try:
        path, query = _cutout(field, folder / "survey.fits", folder / "image_query.json",
                              supplied=config.get("image_fits"), surveys=surveys, online=config["online"])
        if query and query["status"] == "offline":
            raise RuntimeError("Offline: supply sky.image_fits for the optical chart")
        if query:
            result["image_query"] = query
        if not path:
            if query["status"] == "no_coverage":
                raise NoImageCoverage("No requested survey covers this field")
            raise RuntimeError("No configured survey returned a usable cutout")
        survey = query["survey"] if query else config.get("survey") or "Local image"
        label = _SURVEY_LABELS.get(survey, survey)
        zoom, detail, info = _detail_image(field, folder, query, path=config.get("detail_image_fits"),
                                           online=config["online"])
        result.update(info, survey=survey)
        image = SkyImage.read(path, localizations=field.circles, counterparts=field.counterparts)
        if layers is not None:
            layers["optical"] = image_layer(image, label)
            if detail:
                layers["detail"] = image_layer(detail, "FXT · " + label)
            elif zoom and image.status == "completed":
                crop = image.crop(zoom[0], 2*zoom[1]*u.arcsec)
                layers["detail"] = image_layer(crop, "FXT · " + label)
        for kind, group in markers.items():
            panel = zoom
            if kind == "counterparts" and not panel and group and max(c["radius_arcsec"] for c in field.circles) >= 90:
                panel = (_position(group[0]), 35.)
            figures[kind] = _chart(
                field, folder, kind, image, group, title=f"{kind.replace('_', ' ').capitalize()} · {label}",
                zoom=panel, detail=detail, sources=sources if kind == "counterparts" else None,
            )
        primary = "counterparts" if mode == "counterpart" else "host_candidates"
        result.update(image_status=image.status, image_fits=str(path), image_sha256=sha256_file(path),
                      figure=figures[primary]["path"])
    except NoImageCoverage as exc:
        result.update(image_status="no_coverage", image_error=str(exc))
    except Exception as exc:
        result.update(image_status="failed", image_error=str(exc))
    return result, layers
