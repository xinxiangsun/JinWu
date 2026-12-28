"""EM-triggered candidate discovery and LVK sky-map crossmatching."""

from pathlib import Path

import astropy.units as u
import numpy as np
from astropy.coordinates import SkyCoord
from astropy.table import Table
from jinwu.time import scalar_time
from jinwu.utils.provenance import sha256_file

from .catalog import candidate_table
from .events import event_history
from .skymap import match_positions


def search_counterparts(
    *,
    time,
    ra,
    dec,
    window,
    catalog="gracedb",
    maps=None,
    name="target",
    distance=None,
    redshift=None,
    cosmology=None,
    client=None,
    cache=None,
):
    """Search inclusive GW minus EM offsets (Quantity), ICRS degrees, scalar UTC or GPS.

    catalog accepts read_gwtc output, a summary path, 'gracedb' or 'gwosc'.
    maps is an extracted archive root or explicit event ID to local FITS mapping.
    No sky cut is applied. Missing maps retain a temporal match.
    """
    t0 = scalar_time(time)
    lo, hi = u.Quantity(window).to_value(u.s)
    if not np.isfinite([lo, hi]).all() or lo >= hi:
        raise ValueError("expected increasing finite time window")
    if redshift is not None:
        if cosmology is None or distance is not None or not np.isfinite(redshift) or redshift <= 0:
            raise ValueError("positive redshift and explicit cosmology required instead of distance")
        distance = cosmology.luminosity_distance(redshift)
    coord = SkyCoord(ra, dec, unit=(u.deg, u.deg), distance=distance)
    if not np.isfinite([coord.ra.deg, coord.dec.deg, t0.gps]).all():
        raise ValueError("nonfinite target")
    table = candidate_table(catalog, t0.gps + lo, t0.gps + hi, client=client)
    dt = np.asarray(table["gps_time"], float) - t0.gps
    keep = (dt >= lo) & (dt <= hi)
    out = table[keep]
    out["target"] = np.full(len(out), name)
    out["ra_deg"] = np.full(len(out), coord.ra.deg)
    out["dec_deg"] = np.full(len(out), coord.dec.deg)
    if distance is not None:
        out["distance_mpc"] = np.full(len(out), distance.to_value(u.Mpc))
    if redshift is not None:
        out.meta.update(redshift=float(redshift), cosmology=str(cosmology))
    out["trigger_gps"] = np.full(len(out), t0.gps)
    out["dt_s"] = dt[keep]
    if "labels" in out.colnames:
        out["retracted"] = np.array(
            [
                bool(set(str(label).upper().split(",")) & {"RETRACTED", "RETRACTION", "WITHDRAWN"})
                for label in out["labels"]
            ],
            dtype=bool,
        )
    if "far" in out.colnames:
        out["far"].unit = u.Hz
    out["dt_s"].unit = u.s
    out.meta.update(window_s=[float(lo), float(hi)], offset="GW minus EM")
    if cache is not None:
        if not isinstance(catalog, str) or catalog != "gracedb" or maps is not None:
            raise ValueError("cache resolves GraceDB notices only, use maps for local sky maps")
        maps = {}
        details = []
        for row in out:
            sid = row["superevent_id"]
            e = event_history(sid, cache=cache, client=client)[-1]
            if e.status == "retracted":
                row["retracted"] = True
            if not row["retracted"]:
                maps[sid] = e.skymap_source
            details.append(dict(e.metadata, notice=e.notice_version))
        out["notice"] = np.asarray([d["notice"] for d in details], dtype=str)
        for group, keys in [
            ("classification", ["BNS", "NSBH", "BBH", "Terrestrial"]),
            ("properties", ["HasNS", "HasRemnant"]),
        ]:
            for key in keys:
                out[key] = np.asarray([(d.get(group) or {}).get(key, np.nan) for d in details], float)
    paths = []
    for row in out:
        if "retracted" in out.colnames and row["retracted"]:
            paths.append("")
            continue
        path = None
        if isinstance(maps, dict):
            path = maps.get(row["superevent_id"])
        elif maps is not None and "skymap_file" in out.colnames:
            root = Path(maps).resolve()
            path = (root / row["skymap_file"]).resolve()
            if not path.is_relative_to(root):
                raise ValueError("sky map outside archive")
        paths.append(str(Path(path).resolve()) if path and Path(path).is_file() else "")
    out["map_path"] = np.asarray(paths, dtype=str)
    out["map_status"] = np.where(out["map_path"] != "", "available", "missing")
    if "retracted" in out.colnames:
        out["map_status"][out["retracted"]] = "retracted"
    if maps is not None:
        out["map_sha256"] = np.asarray([sha256_file(path) if path else "" for path in paths], dtype=str)
    for i, path in enumerate(paths):
        if path:
            ranks = match_positions(path, coord)
            for key, col in ranks.items():
                if key not in out.colnames:
                    out[key] = np.full(len(out), np.nan)
                    out[key].unit = getattr(col, "unit", None)
                out[key][i] = getattr(col[0], "value", col[0])
    out.sort("dt_s")
    return out


def match_catalog(targets, *, catalog, window, time_column="T0_GCN", maps=None):
    """Batch CSV or Table with name (or first column), ra/dec degrees and UTC time column."""
    from astropy.table import vstack

    if not isinstance(catalog, Table) and catalog != "gracedb":
        catalog = candidate_table(catalog)
    if not isinstance(targets, Table):
        targets = Table.read(targets, format="ascii.csv")
    parts = []
    for row in targets:
        name = str(row["name"] if "name" in targets.colnames else row[0])
        # T100 in WXT results is an absolute end timestamp, not a duration.
        offsets = window
        if isinstance(window, tuple) and len(window) == 2 and isinstance(window[1], str):
            offsets = u.Quantity(
                [window[0], (scalar_time(str(row[window[1]])) - scalar_time(str(row[time_column]))).to(u.s)]
            )
        part = search_counterparts(
            time=str(row[time_column]),
            ra=row["ra"],
            dec=row["dec"],
            name=name,
            catalog=catalog,
            window=offsets,
            maps=maps,
        )
        if isinstance(window, tuple):
            part["start_offset_s"] = np.full(len(part), offsets[0].to_value(u.s))
            part["end_offset_s"] = np.full(len(part), offsets[1].to_value(u.s))
            part.meta.pop("window_s")
        parts.append(part)
    if not parts:
        raise ValueError("empty target table")
    out = vstack(parts, metadata_conflicts="error")
    out.meta = dict(
        parts[0].meta,
        time_column=time_column,
        n_targets=len(parts),
        unmatched=[
            str(r["name"] if "name" in targets.colnames else r[0])
            for r, t in zip(targets, parts)
            if not len(t)
        ],
    )
    return out


def match_target(target, **options):
    """Use an EPTA target mapping with name, ra_deg, dec_deg and trigger_time_utc."""
    return search_counterparts(
        name=target["name"],
        time=target["trigger_time_utc"],
        ra=target["ra_deg"],
        dec=target["dec_deg"],
        **options,
    )
