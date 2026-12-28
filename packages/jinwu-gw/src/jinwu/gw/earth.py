"""Geographic SAA diagnostics from an already resolved multi-mission snapshot."""

from __future__ import annotations

import astropy.units as u
import numpy as np
from jinwu.plotting.plotstyle import apply_style, get_style, paper_figsize, series_style

from .instruments import INSTRUMENTS


def _epedge(path, when):
    """Snapshot only explicitly supplied coordinates, without the local file path."""
    from jinwu.ep import saaline

    line = saaline(path, at=when)
    if line is not None:
        return dict(source="EP user reference", closed=False, degrees=line.to_value(u.deg).tolist())
    return None


def saa_status(result):
    """Return per-instrument SAA flags, provenance and east longitude/latitude in degrees.

    Missing flags remain None. Forecast flags refer to the historical POSHIST.
    The WXT edge is a visual reference only. The SVOM tests use planning
    polygons. No probability is modified here.
    """
    if result.event.status != "active":
        return {}
    info = result.provenance
    if "saa" in info:
        return info["saa"]
    names = info.get("settings", {}).get("instruments")
    if names is None:
        names = [k for k in INSTRUMENTS if k in result.probabilities]
    rows = {k: dict(in_saa=None, basis="unknown", source=None, reference_utc=None,
                    lon_deg=None, lat_deg=None) for k in names}
    gbm = next((c for c in result.coverages if c.instrument == "GBM"), None)
    state = gbm.metadata.get("geometry_state") if gbm else None
    if "GBM" in rows and state and gbm.reference_time is not None:
        rows["GBM"].update(
            in_saa=state.get("saa"), source="POSHIST",
            basis="predicted_30_orbit" if gbm.status == "predicted_30_orbit" else "observed",
            reference_utc=gbm.reference_time.utc.isot, lon_deg=state.get("subpoint_lon_deg"),
            lat_deg=state.get("subpoint_lat_deg"), sample_utc=state.get("saa_sample_utc"),
            offset_s=state.get("saa_offset_s"),
        )
    if "WXT" in rows:
        ep = info.get("ep", {})
        rows["WXT"]["edge"] = info.get("settings", {}).get("edge")
        frame = _wxt_frame(result)
        if frame:
            mkf = frame.get("sources", {}).get("mkf", {})
            value = frame.get("in_saa", frame.get("flags", {}).get("SAA"))
        else:
            mkf = ep.get("mkf_sample", {})
            value = ep.get("flags", {}).get("SAA")
        if value in (0, 1) or "sample_utc" in mkf:
            rows["WXT"].update(
                in_saa=bool(value) if value in (0, 1) else None, source="MKF.SAA",
                basis="observed" if value in (0, 1) else "unknown",
                reference_utc=info["display_time_utc"], sample_utc=mkf.get("sample_utc"),
                offset_s=mkf.get("offset_s"), lon_deg=mkf.get("lon_deg"), lat_deg=mkf.get("lat_deg"),
            )
    earth = info.get("svom", {}).get("earth")
    if earth and {"lon_deg", "lat_deg"} <= earth.keys() and rows.keys() & {"GRM", "ECLAIRs"}:
        from jinwu.coordination.svom import SAA_SOURCE, svom_saa

        lon, lat = earth["lon_deg"], earth["lat_deg"]
        for key, flag in svom_saa(lon * u.deg, lat * u.deg).items():
            if key in rows:
                rows[key].update(in_saa=flag, basis="modeled", source="TLE + SSTOMP v1.1",
                                 boundary_url=SAA_SOURCE, tle_epoch_utc=earth["epoch_utc"],
                                 reference_utc=info["display_time_utc"], lon_deg=lon, lat_deg=lat)
    return rows


def _wxt_frame(result):
    frames = {c.source: c.footprint.metadata["frame"] for c in result.coverages
              if c.status == "provided" and c.footprint and c.footprint.kind == "wxt_geometry"
              and not c.footprint.metadata.get("simulated") and "frame" in c.footprint.metadata}
    return next(iter(frames.values())) if len(frames) == 1 else None


def plot_earthmap(result, *, figsize=None, tracks=None, edge=None):
    """Plot subpoints and instrument-specific SAA evidence. Return (figure, axis).

    The background uses Cartopy's bundled Natural Earth raster without fetching
    coastlines. A POSHIST reference in a 30-orbit forecast is a historical point.
    Use archived tracks by default or supply matching instrument arrays with
    columns offset s, east longitude deg, latitude deg, SAA (0/1/NaN).
    edge optionally overrides the archived EP reference with a local CSV of
    longitude,latitude (degrees) for this figure only. It never sets the flag.
    """
    import matplotlib.pyplot as plt
    from matplotlib import patheffects
    from cartopy import crs
    from jinwu.coordination.svom import SAA_BOUNDARIES
    from jinwu.fermi.gbm.plot import gbm_saa_boundary

    rows = saa_status(result)
    if edge is not None and "WXT" not in rows:
        raise ValueError("an EP reference requires WXT in the instrument selection")
    edge = (rows.get("WXT", {}).get("edge") if edge is None
            else _epedge(edge, result.provenance["display_time_utc"]))
    if tracks is None and (path := result.output_paths.get("ground_tracks")):
        with np.load(path, allow_pickle=False) as stored:
            tracks = dict(stored)
    tracks = tracks or {}
    if not rows:
        raise ValueError("no requested instruments for an Earth map")
    apply_style()
    palette = get_style()["palette"]
    fig = plt.figure(figsize=paper_figsize((12, 4.9 + .30 * len(rows)), figsize), layout="constrained")
    grid = fig.add_gridspec(2, 1, height_ratios=(3.8, .38 * (len(rows) + 1)))
    ax = fig.add_subplot(grid[0], projection=crs.PlateCarree())
    ax.stock_img().set_alpha(.6)
    ax.set_extent((-180, 180, -42, 42), crs=crs.PlateCarree())
    ax.set_xticks(np.arange(-150, 151, 30))
    ax.set_yticks(np.arange(-30, 31, 15))
    ax.grid(alpha=.3, ls=":")
    ax.set(xlabel="East longitude (deg)", ylabel="Latitude (deg)")
    title = f"{result.event.superevent_id}    /    South Atlantic Anomaly    ·    {result.provenance['display_time_utc']} UTC"
    ax.set_title(title, pad=12)
    table = fig.add_subplot(grid[1])
    table.set_axis_off()
    columns = (.06, .19, .30, .53, .71, .90)
    height = 1 / (len(rows) + 1)
    for x, label in zip(columns, ("Instrument", "SAA", "Source", "Lon, lat", "UTC flag / model", "±1 ks")):
        table.text(x, 1 - .5 * height, label, weight="bold", va="center", transform=table.transAxes)
    seen = set()
    for i, name in enumerate(n for n in INSTRUMENTS if n in rows):
        row = rows[name]
        y = 1 - (1.5 + i) * height
        lon, lat, when = row["lon_deg"], row["lat_deg"], row["reference_utc"]
        flag = row["in_saa"]
        color = series_style({"GBM": 0, "WXT": 2, "GRM": 4, "ECLAIRs": 5}[name])["color"]
        sat = "SVOM" if name in SAA_BOUNDARIES else name
        track = tracks.get(name)
        if track is not None and len(track):
            offsets, x, latitudes, flags = track.T
            # Sample marks leave gaps and do not join points across ±180°.
            inside = flags == 1
            outside = flags == 0
            for keep, shade in ((outside, palette["muted"]), (inside, "#C44932")):
                table.scatter(.925 + .062 * offsets[keep] / 1000, np.full(keep.sum(), y),
                              color=shade, marker="|", s=78, linewidths=.9, transform=table.transAxes)
            table.plot([.925, .925], [y - .31 * height, y + .31 * height], transform=table.transAxes,
                       color=palette["text"], lw=1.1)
            if sat not in seen:
                track_color = series_style({"GBM": 0, "WXT": 2, "SVOM": 1}[sat])["color"]
                ax.scatter(x, latitudes, color=track_color, s=3, linewidths=0, zorder=3)
                future = np.flatnonzero(offsets > 0)
                if len(future) > 1:
                    j = future[int(len(future) * .75)]
                    if abs(x[j] - x[j-1]) < 1:
                        angle = np.degrees(np.arctan2(latitudes[j] - latitudes[j-1], x[j] - x[j-1]))
                        ax.scatter(x[j], latitudes[j], marker=(3, 0, angle - 90), s=57, color=track_color,
                                   edgecolors="white", linewidths=.5, zorder=4)
        forecast = row["basis"] == "predicted_30_orbit"
        site = "—"
        if lon is not None and lat is not None and np.isfinite([lon, lat]).all():
            site = f"{lon:+.2f}°, {lat:+.2f}°"
            if sat not in seen:
                marker = {"WXT": "s", "SVOM": "D", "GBM": "^"}[sat]
                ax.scatter(lon, lat, marker=marker, s=89, c=palette["text"], edgecolors="white", zorder=6)
                left = lon > 125
                ax.annotate(sat + (" (ref.)" if forecast else ""), (lon, lat),
                            xytext=(-8 if left else 8, -16 if lat > 22 else 7), textcoords="offset points",
                            ha="right" if left else "left", weight="bold",
                            bbox=dict(boxstyle="round,pad=.23", fc=fig.get_facecolor(), alpha=.9, ec="none"))
                seen.add(sat)
        coords = None
        if name == "GBM" and when:
            boundary = gbm_saa_boundary(when)
            if boundary is not None:
                coords = np.column_stack((boundary.longitude, boundary.latitude))
        elif name == "WXT" and edge:
            coords = np.asarray(edge["degrees"])
        elif name in SAA_BOUNDARIES:
            coords = np.array(SAA_BOUNDARIES[name])
        if coords is not None:
            style = {"GBM": "-", "WXT": (0, (1.4, 1.1)), "GRM": "--", "ECLAIRs": "-."}[name]
            if name == "WXT":
                # An open reference does not define an interior.
                ax.plot(*coords.T, color=color, lw=2.5, ls=style, zorder=2.8, label=edge["source"],
                        path_effects=[patheffects.withStroke(linewidth=4, foreground=fig.get_facecolor())])
            else:
                ax.fill(*coords.T, facecolor=color, alpha=.13)
                ax.plot(*np.vstack((coords, coords[0])).T, color=color, lw=1.9, ls=style)
            table.plot([.01, .05], [y, y], color=color, lw=2, ls=style, transform=table.transAxes)
        state = {True: "Inside", False: "Outside", None: "Unknown"}[flag]
        origin = "30-orbit ref. / POSHIST" if forecast else row["source"] or "No status information"
        sample = row.get("sample_utc") or when
        stamp = sample.split("T")[-1][:12] if sample else "—"
        if sample and sample[:10] != result.provenance["display_time_utc"][:10]:
            stamp = sample[:10] + "\n" + stamp[:8]
        for col, (x, value) in enumerate(zip(columns, (name, state, origin, site, stamp))):
            table.text(x, y, value, color="#C44932" if col == 1 and flag else palette["text"],
                       va="center", weight="bold" if col < 2 else "normal", transform=table.transAxes)
    note = "SAA indicators only. No exposure inferred."
    if any(k in rows for k in SAA_BOUNDARIES):
        note = "SVOM uses planning models. " + note
    if edge:
        note = f"Dotted line = {edge['source']}. " + note
    if tracks:
        note = "Red = inside, grey = outside, gaps = unknown. Centre tick = reference time.\n" + note
    fig.supxlabel(note, fontsize="small")
    return fig, ax
