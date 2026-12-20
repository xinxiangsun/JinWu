"""Optical finding charts and positional host candidates for EP localizations."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory

import astropy.units as u
import numpy as np
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.table import Table
from astropy.wcs import WCS

from jinwu.localization.catalogs import DR11, DR11_PIXEL_SCALE, dr11_cutout_request, dr11_rgb, match_desi_dr11
from jinwu.localization.host import HostGalaxyFinder
from jinwu.utils.provenance import sha256_file, write_json

_RADII = {"wxt_ground": 180.0, "fxt_beidou": 20.0, "fxt_ground": 10.0}
_CATALOGS = {
    DR11: ("RA", "DEC", "LS_ID_DR11"),
    "NED": ("RA", "DEC", "Object Name"),
    "VII/291/gladep": ("RAJ2000", "DEJ2000", "GLADE+"),
    "II/349/ps1": ("RAJ2000", "DEJ2000", "objID"),
    "I/355/gaiadr3": ("RA_ICRS", "DE_ICRS", "Source"),
}
_MAX_MARKERS = 5
_DEFAULT_SURVEYS = (
    "CDS/P/PanSTARRS/DR1/color-i-r-g",
    "CDS/P/SDSS9/color",
    "CDS/P/DSS2/red",
)
_SURVEY_LABELS = dict(zip(_DEFAULT_SURVEYS, ("Pan-STARRS DR1 i/r/g", "SDSS DR9 color", "DSS2 red"), strict=True))
_SURVEY_LABELS[DR11] = "DESI Legacy Surveys DR11 grz"
_CUTOUT_URL = "https://alasky.cds.unistra.fr/hips-image-services/hips2fits"
_MAG_COLUMNS = tuple(f"{prefix}{band}mag" for band in "griz" for prefix in ("", "e_"))


def _position(row):
    ra, dec = float(row["ra_deg"]), float(row["dec_deg"])
    if not np.isfinite([ra, dec]).all() or not 0 <= ra < 360 or not -90 <= dec <= 90:
        raise ValueError("Expected finite ICRS ra_deg in [0, 360) and dec_deg in [-90, 90]")
    return SkyCoord(ra, dec, unit="deg", frame="icrs")


def _fxt_detail(circles):
    """Center and half-width (arcsec) of the optional FXT detail panel."""
    fxt = [row for row in circles if row["kind"].startswith("fxt_")]
    if not fxt:
        return None
    center = _position(min(fxt, key=lambda row: row["radius_arcsec"]))
    radius = max(center.separation(_position(row)).arcsec + row["radius_arcsec"] for row in fxt)
    if max(c["radius_arcsec"] for c in circles) >= 3 * radius:
        return center, 1.4 * radius
    return None


def _chart(data, wcs, output, circles, counterparts, markers, *, zoom, detail, title, marker, color, label):
    import matplotlib.patheffects as effects
    import matplotlib.pyplot as plt
    from astropy.visualization.wcsaxes import SphericalCircle
    from jinwu.plotting.plotstyle import (
        apply_style, paper_figsize, place_legend, resolve_layout, save_figure, set_plot_title,
    )

    apply_style()
    image_style = {}
    if data.ndim == 2:
        low, high = np.percentile(data[np.isfinite(data)], (2, 99.5))
        image_style = dict(cmap="gray", vmin=low, vmax=high)
    panels = 2 if zoom else 1
    if zoom:
        zoom_center, half_width = zoom
        detail_data, detail_wcs = detail or (data, wcs)
        x, y = detail_wcs.world_to_pixel(zoom_center)
        scales = [v.to_value(u.arcsec) for v in detail_wcs.proj_plane_pixel_scales()]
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
            ax = fig.add_subplot(rows, cols, panel + 1, projection=detail_wcs if panel else wcs)
            ax.imshow(detail_data if panel else data, origin="lower", **image_style)
            ax.set_autoscale_on(False)
            transform = ax.get_transform("icrs")
            for index, circle in enumerate(circles):
                instrument, _, origin = circle["kind"].partition("_")
                coord = _position(circle)
                ax.add_patch(SphericalCircle((coord.ra, coord.dec), circle["radius_arcsec"] * u.arcsec,
                             transform=transform, fill=False, color=f"C{index % 10}",
                             lw=plt.rcParams["lines.linewidth"], label=f"{instrument.upper()} {origin}"))
            if panel:
                ax.set(xlim=(x-dx, x+dx), ylim=(y-dy, y+dy))
                set_plot_title(ax, "FXT detail")
            if markers:
                ax.scatter([row["ra_deg"] for row in markers], [row["dec_deg"] for row in markers],
                           transform=transform, marker=marker, s=40 * scale**2, facecolors="none",
                           edgecolors=color, label=label)
                offsets = ((6, -8), (8, -3), (7, 9), (-8, -2), (-6, 12))
                for row, (dx_label, dy_label) in zip(markers, offsets):
                    position = (row["ra_deg"], row["dec_deg"])
                    if panels == 2:
                        px, py = detail_wcs.world_to_pixel(_position(row))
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
            for source in counterparts:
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


def _markers(rows, circles, field, prefix):
    """Select a short display list near the most precise X-ray position."""
    anchor = _position(min(circles, key=lambda circle: circle["radius_arcsec"]))
    unique = {(row["catalog"], row["source_id"]): row for row in rows if row[field]}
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
        if len(selected) == _MAX_MARKERS:
            break
    return [dict(label=f"{prefix}{number}", **{key: sources[index][key]
                 for key in ("ra_deg", "dec_deg", "catalog", "source_id")},
                 separation_arcsec=float(distances[index])) for number, index in enumerate(selected, 1)]


def _cutout_image(hdus):
    """Read celestial FITS images with grayscale, CDS RGB(A) or DR11 grz axes."""
    if hdus[0].header.get("VERSION") == "DR11" and hdus[0].header.get("NAXIS") == 3:
        return dr11_rgb(hdus)
    for hdu in hdus:
        data = hdu.data
        if data is None:
            continue
        grayscale = data.ndim == 2
        rgb = data.ndim == 3 and data.shape[0] in (3, 4) and data.dtype == np.uint8 and "CTYPE3" not in hdu.header
        if not (grayscale or rgb):
            continue
        wcs = WCS(hdu.header)
        if not wcs.has_celestial:
            continue
        if grayscale:
            usable = np.isfinite(data)
        else:
            data = np.moveaxis(data, 0, -1)
            usable = data[..., 3] > 0 if data.shape[-1] == 4 else np.any(data != 0, axis=-1)
        if not usable.any():
            raise ValueError("No usable survey pixels cover this field")
        return data, wcs.celestial, usable
    raise ValueError("Finding chart requires a celestial WCS FITS image")


def _image_status(wcs, usable, circles, counterparts):
    for circle in circles:
        angles, radii = np.meshgrid(np.arange(0, 360, 10), [0, 0.5, 1])
        points = _position(circle).directional_offset_by(angles*u.deg, radii*circle["radius_arcsec"]*u.arcsec)
        # Astropy 5 returns nested lists for a grid of sky coordinates.
        y, x = np.asarray(wcs.world_to_array_index(points))
        inside = (y >= 0) & (x >= 0) & (y < usable.shape[0]) & (x < usable.shape[1])
        if not inside.all() or not usable[y, x].all():
            return "partial_coverage"
    for counterpart in counterparts:
        y, x = wcs.world_to_array_index(_position(counterpart))
        if not (0 <= y < usable.shape[0] and 0 <= x < usable.shape[1] and usable[y, x]):
            return "partial_coverage"
    return "completed"


def _finding_charts(image_path, folder, circles, counterparts, rows, survey, zoom, detail_path):
    detail = None
    if zoom and detail_path:
        with fits.open(detail_path) as hdus:
            detail = dr11_rgb(hdus)[:2]
    with fits.open(image_path) as hdus:
        data, wcs, usable = _cutout_image(hdus)
        figures = {}
        for name, field, prefix, marker, color, label in (
            ("host_candidates", "host_candidate", "G", "s", "#f9ce52", "Host candidate"),
            ("nearby_stars", "stellar_candidate", "S", "o", "#f9ce52", "Catalog star candidate"),
        ):
            markers = _markers(rows, circles, field, prefix)
            path = folder / f"{name}.png"
            title = f"{name.replace('_', ' ').capitalize()} · {_SURVEY_LABELS.get(survey, survey)}"
            _chart(data, wcs, path, circles, counterparts, markers, zoom=zoom, detail=detail, title=title,
                   marker=marker, color=color, label=label)
            figures[name] = {"path": str(path), "markers": markers}
        return _image_status(wcs, usable, circles, counterparts), figures


def _download_cutout(path, surveys, center, extent, circles, counterparts):
    import requests

    attempts = []
    selected = None
    for survey in surveys:
        if survey == DR11:
            url, params = dr11_cutout_request(center, 1.25 * extent * u.arcsec)
        else:
            url = _CUTOUT_URL
            params = dict(hips=survey, ra=center.ra.deg, dec=center.dec.deg, fov=2.5*extent/3600,
                          width=900, height=900, projection="TAN", coordsys="icrs", format="fits")
        try:
            response = requests.get(url, params=params, timeout=30)
            response.raise_for_status()
            with fits.open(BytesIO(response.content)) as hdus:
                data, wcs, usable = dr11_rgb(hdus) if survey == DR11 else _cutout_image(hdus)
                if survey.endswith(("/color", "/color-i-r-g")) and data.ndim != 3:
                    raise ValueError("Color survey returned a grayscale image")
                status = _image_status(wcs, usable, circles, counterparts)
            entry = {"survey": survey, "status": status, "endpoint": response.url,
                     "query_utc": datetime.now(timezone.utc).isoformat(), "parameters": params}
            attempts.append(entry)
            if selected is None or status == "completed":
                selected = (response.content, entry)
            if status == "completed":
                break
        except (OSError, ValueError) as exc:
            attempts.append({"survey": survey, "status": "failed", "error": str(exc)})
    if selected is None:
        return {"attempts": attempts}
    content, choice = selected
    with TemporaryDirectory(dir=path.parent) as temporary:
        temp_path = Path(temporary) / path.name
        temp_path.write_bytes(content)
        temp_path.replace(path)
    return {**choice, "attempts": attempts}


def _catalog_rows(catalog, table, circles):
    ra, dec, id_col = _CATALOGS[catalog]
    rows = []
    if not len(table):
        return rows
    if not {ra, dec}.issubset(table.colnames):
        raise ValueError(f"Catalog {catalog} lacks {ra} or {dec}")
    # All configured coordinate columns are in degrees. NED labels them
    # "degrees", which Astropy cannot parse as a VOUnit.
    ras, decs = np.asarray(table[ra], dtype=float), np.asarray(table[dec], dtype=float)
    if (np.ma.is_masked(table[ra]) or np.ma.is_masked(table[dec])
            or not np.all((ras >= 0) & (ras < 360) & (np.abs(decs) <= 90))):
        raise ValueError(f"Invalid ICRS coordinates in {catalog}")
    positions = SkyCoord(ras, decs, unit=u.deg)
    distances = [_position(circle).separation(positions).arcsec for circle in circles]
    for i, source in enumerate(table):
        def value(*keys, default=None):
            for key in keys:
                if key in source.colnames and not np.ma.is_masked(source[key]):
                    return source[key]
            return default
        stellar = False
        redshift_key = "zhelio" if catalog == "VII/291/gladep" else "Redshift"
        if catalog == DR11:
            kind, evidence = source["classification"], [source["evidence"]]
            stellar = kind == "Star"
            redshift_key = value("redshift_field", default="")
        elif catalog == "II/349/ps1":
            kind, _, evidence = HostGalaxyFinder._classify_ps1_source(source)
            stellar = kind == "Star"
        elif catalog == "I/355/gaiadr3":
            kind, _, evidence = HostGalaxyFinder._classify_gaia_source(source, table)
            star_probability = float(value("PSS", "classprob_dsc_combmod_star", default=np.nan))
            stellar = kind == "Star" and 0.9 <= star_probability <= 1
            if stellar:
                evidence.append(f"Gaia DSC-Combmod stellar probability {star_probability:.3g}")
        else:
            kind = str(value("Type", default="Unknown")).strip()
            evidence = [f"{catalog} object type {kind}"]
            stellar = catalog == "NED" and kind.casefold() in {"*", "**", "star", "v*", "wd*"}
        for index, circle in enumerate(circles):
            distance = distances[index][i]
            if distance <= circle["radius_arcsec"]:
                ra_deg, dec_deg = ras[i], decs[i]
                identifier = str(value(id_col, default=f"J{ra_deg:.7f}{dec_deg:+.7f}"))
                rows.append(dict(catalog=catalog, source_id=identifier, ra_deg=ra_deg, dec_deg=dec_deg,
                                 circle=index, localization=circle["kind"], separation_arcsec=distance,
                                 host_candidate=kind.casefold() in {"g", "galaxy", "ginp", "ging", "ginc"},
                                 stellar_candidate=stellar, classification=kind, evidence="|".join(evidence),
                                 redshift=float(value(redshift_key, default=np.nan)),
                                 redshift_field=redshift_key if value(redshift_key) is not None else "",
                                 redshift_std=float(value("redshift_std", default=np.nan)),
                                 redshift_survey=value("SURVEY", default="") if redshift_key == "Z_SPEC" else "",
                                 morphology=value("TYPE", default="") if catalog == DR11 else "",
                                 **{key: float(value(key, default=np.nan)) for key in _MAG_COLUMNS}))
    return rows


def _save_ecsv(table: Table, path: Path) -> None:
    with TemporaryDirectory(dir=path.parent) as temporary:
        temp_path = Path(temporary) / path.name
        table.write(temp_path, format="ascii.ecsv")
        temp_path.replace(path)


def run_sky(config, output, *, base=None):
    """Make host and stellar charts and an ECSV from ICRS circles and catalog results.

    Radii are arcseconds. Local paths resolve against the input configuration. Failed services
    can be retried independently by calling this function again with the same inputs.
    """
    config = dict(config or {})
    if config.get("enabled") is False:
        return {"status": "disabled"}
    base = Path(base or Path.cwd())
    circles = []
    for item in config.get("localizations", ()):
        circle = dict(item)
        kind = circle["kind"]
        radius = circle.get("radius_arcsec", _RADII.get(kind))
        if radius is None or not np.isfinite(float(radius)) or not 0 < float(radius) < 180 * 3600:
            raise ValueError(f"Provide a positive localization radius in arcseconds for {kind}")
        _position(circle)
        confidence = circle.get("confidence")
        if confidence is not None and not 0 < float(confidence) <= 1:
            raise ValueError("Localization confidence must be a fraction in (0, 1]")
        circle.update(radius_source="provided" if "radius_arcsec" in item else "workflow_default",
                      radius_arcsec=float(radius), confidence=None if confidence is None else float(confidence))
        circles.append(circle)
    if not circles:
        return {"status": "missing_localization", "reason": "Supply sky.localizations with coordinate origin"}
    center = _position(circles[0])
    radius = max(center.separation(_position(c)).arcsec + c["radius_arcsec"] for c in circles)
    counterparts = config.get("counterparts", [])
    extent = max([radius, *(center.separation(_position(c)).arcsec for c in counterparts)])
    local = config.get("catalog_files", {})
    catalogs = config.get("catalogs", list(_CATALOGS))
    if set(catalogs) - _CATALOGS.keys():
        raise ValueError("Unknown sky catalog ID")
    surveys = (DR11, *_DEFAULT_SURVEYS) if DR11 in catalogs else (*_DEFAULT_SURVEYS, DR11)
    if config.get("survey"):
        surveys = (config["survey"],)
    inputs = [*local.values(), *(config[key] for key in ("image_fits", "detail_image_fits") if config.get(key))]
    inputs = [(base / p).resolve() for p in inputs]
    local_hashes = {str(p): sha256_file(p) if p.is_file() else None for p in inputs}
    signature = json.dumps([config, circles, surveys, local_hashes],
                           sort_keys=True, default=str).encode()
    folder = Path(output) / hashlib.sha256(signature).hexdigest()[:16]
    folder.mkdir(parents=True, exist_ok=True)
    result = dict(localizations=circles, counterparts=counterparts, catalogs={},
                  query_center_deg=[center.ra.deg, center.dec.deg], query_radius_arcsec=radius,
                  local_input_sha256=local_hashes)
    rows = []
    for catalog in catalogs:
        slug = catalog.replace("/", "_")
        supplied = catalog in local
        path = (base / local[catalog]).resolve() if supplied else folder / f"{slug}.ecsv"
        coverage = "unverified"
        # Nominal PS1 3π footprint. There are isolated observations south of -30°.
        if catalog == "II/349/ps1":
            if all(_position(c).dec.deg + c["radius_arcsec"]/3600 < -30 for c in circles) and not supplied:
                result["catalogs"][catalog] = dict(status="outside_nominal_coverage", coverage="insufficient")
                continue
            if any(_position(c).dec.deg - c["radius_arcsec"]/3600 < -30 for c in circles):
                coverage = "partial_nominal_coverage"
        try:
            table = Table.read(path) if supplied or path.is_file() else None
            if table is None:
                table = HostGalaxyFinder.query_catalog(center, radius*u.arcsec, catalog,
                                                       vizier_server=config.get("vizier_server"))
            elif supplied and catalog == DR11:
                table = match_desi_dr11(table, center, radius * u.arcsec)
            matches = _catalog_rows(catalog, table, circles)
            if not supplied and not path.exists():
                _save_ecsv(table, path)
            rows.extend(matches)
            result["catalogs"][catalog] = dict(status="matched" if matches else "empty", coverage=coverage,
                                               query_rows=len(table), matches=len(matches), raw=str(path),
                                               input="provided" if supplied else "cone_search",
                                               query_utc=table.meta.get("query_utc"), endpoint=table.meta.get("endpoint"))
            if catalog == DR11:
                result["catalogs"][catalog].update(
                    service=table.meta.get("service"), fallback_reason=table.meta.get("fallback_reason"),
                    photo_z_available=table.meta["photo_z_available"])
        except Exception as exc:
            result["catalogs"][catalog] = dict(status="failed", error=str(exc))
    columns = ("catalog", "source_id", "ra_deg", "dec_deg", "circle", "localization", "separation_arcsec",
               "host_candidate", "stellar_candidate", "classification", "evidence", "redshift", "redshift_field",
               "redshift_std", "redshift_survey", "morphology", *_MAG_COLUMNS)
    table = Table(rows=rows, names=columns) if rows else Table(names=columns, dtype=(
        "U1", "U1", float, float, int, "U1", float, bool, bool, "U1", "U1", float, "U1",
        float, "U1", "U1", *([float] * len(_MAG_COLUMNS))))
    for column in _MAG_COLUMNS:
        table[column].unit = "mag"
    for column in ("ra_deg", "dec_deg", "separation_arcsec"):
        table[column].unit = "arcsec" if column == "separation_arcsec" else "deg"
    if counterparts:
        # Keep the localization distance separate from the angular offset to
        # an optical candidate. A nearest neighbor is not an identification.
        optical = SkyCoord([_position(item) for item in counterparts])
        positions = SkyCoord(table["ra_deg"], table["dec_deg"])
        nearest, offsets, _ = positions.match_to_catalog_sky(optical)
        table["nearest_counterpart"] = np.array([item["name"] for item in counterparts])[nearest]
        table["counterpart_separation_arcsec"] = offsets.to(u.arcsec)
    table.sort(["circle", "separation_arcsec"])
    candidates = folder / "candidates.ecsv"
    _save_ecsv(table, candidates)
    result["candidates"] = str(candidates)
    result["stellar_candidates"] = [
        {key: row[key] for key in ("circle", "catalog", "source_id", "separation_arcsec")}
        for row in sorted(rows, key=lambda item: item["separation_arcsec"]) if row["stellar_candidate"]
    ]
    try:
        image_source = config.get("image_fits")
        path = (base / image_source).resolve() if image_source else folder / "survey.fits"
        survey = config.get("survey") or "Local image"
        zoom = _fxt_detail(circles)
        detail = (base / config["detail_image_fits"]).resolve() if config.get("detail_image_fits") else None
        query_path = folder / "image_query.json"
        if not image_source:
            if not path.is_file() or not query_path.is_file():
                write_json(query_path, _download_cutout(path, surveys, center, extent, circles, counterparts))
            query = json.loads(query_path.read_text())
            result["image_query"] = query
            if not path.is_file():
                raise RuntimeError("No configured survey returned a usable cutout")
            survey = query["survey"]
            # A wide WXT cutout is downsampled by the Viewer. Preserve the
            # native resolution at the FXT position with its own WCS.
            if survey == DR11 and zoom and not detail and query["parameters"]["pixscale"] > DR11_PIXEL_SCALE:
                detail_path = folder / "detail.fits"
                if not detail_path.is_file() or "detail" not in query:
                    fxt = [c for c in circles if c["kind"].startswith("fxt_")]
                    query["detail"] = _download_cutout(detail_path, (DR11,), *zoom, fxt, [])
                    write_json(query_path, query)
                if query["detail"].get("status") == "completed":
                    detail = detail_path
        result["survey"] = survey
        result["image_status"], figures = _finding_charts(path, folder, circles, counterparts, rows, survey,
                                                          zoom, detail)
        if detail:
            result.update(detail_image_fits=str(detail), detail_image_sha256=sha256_file(detail))
        result.update(image_fits=str(path), image_sha256=sha256_file(path), figures=figures,
                      figure=figures["host_candidates"]["path"])
    except Exception as exc:
        result.update(image_status="failed", image_error=str(exc))
    complete = result["image_status"] == "completed" and all(
        v["status"] in {"matched", "empty"} and v["coverage"] != "partial_nominal_coverage"
        for v in result["catalogs"].values()
    )
    result["status"] = "completed" if complete else "partial"
    result["report"] = str(folder / "sky.json")
    write_json(result["report"], result)
    return result
