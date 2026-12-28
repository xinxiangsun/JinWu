"""Find hosts and candidate counterparts in EP error circles."""

from __future__ import annotations

import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import astropy.units as u
import numpy as np
from astropy.coordinates import SkyCoord
from astropy.table import Table

from jinwu.localization import catalogs
from jinwu.localization.catalogs import CATALOG_FIELDS, DISTANCES, DR11, ERASS, GAIA, GLADE, PS1, ROSAT, STONKS
from jinwu.localization.counterparts import COUNTERPART_CATALOGS, ERASS_MATCH, GAIA_MATCH, ROSAT_MATCH, rank_counterparts
from jinwu.localization.images import SkyImage, _optical_surveys, _position
from jinwu.utils.provenance import jsonable, sha256_file, write_ecsv, write_json

from ..daily_common import resolve_path
from ._aladin import save_aladin
from ._charts import MAX_MARKERS, save_charts
from .history import run_lightcurves

_RADII = {"wxt": 180., "wxt_ground": 180., "fxt": 10., "fxt_beidou": 20., "fxt_ground": 10.}
_HOST_CATALOGS = (DR11, "NED", GLADE, PS1, GAIA)
_MAG_COLUMNS = tuple(f"{prefix}{band}mag" for band in "griz" for prefix in ("", "e_"))
_IMAGE_FILES = ("image_fits", "detail_image_fits", "rosat_image_fits")


class _Field:
    """Geometry shared by the cone search, source ranking and finding charts."""

    def __init__(self, localizations, counterparts):
        self.circles = []
        self.positions = []
        self.counterparts = counterparts
        for item in localizations:
            kind = item["kind"].lower()
            radius = item.get("radius_arcsec", _RADII.get(kind))
            if radius is None or not 0 < float(radius) < 180 * 3600:
                raise ValueError(f"Provide a positive localization radius in arcseconds for {kind}")
            confidence = item.get("confidence")
            if confidence is not None and not 0 < float(confidence) <= 1:
                raise ValueError("Localization confidence must be a fraction in (0, 1]")
            self.positions.append(_position(item))
            self.circles.append(dict(item, kind=kind, radius_arcsec=float(radius),
                                     radius_source="provided" if "radius_arcsec" in item else "workflow_default",
                                     confidence=None if confidence is None else float(confidence)))

        self.center = self.positions[0]
        self.anchor = min(range(len(self.circles)), key=lambda i: self.circles[i]["radius_arcsec"])
        self.anchor_position = self.positions[self.anchor]
        self.radius_arcsec = max(self.center.separation(pos).arcsec + c["radius_arcsec"]
                                 for pos, c in zip(self.positions, self.circles))
        offsets = [self.center.separation(_position(c)).arcsec for c in counterparts]
        self.extent_arcsec = max([self.radius_arcsec, *offsets])


def resolve_sky_inputs(config, base):
    """Resolve the paths owned by sky analysis before running or storing a revision."""
    sky = dict(config)
    for key in _IMAGE_FILES:
        if sky.get(key):
            sky[key] = str(resolve_path(sky[key], base))
    if files := sky.get("catalog_files"):
        sky["catalog_files"] = {key: str(resolve_path(path, base)) for key, path in files.items()}
    value = sky.get("lightcurves")
    if value is None or value is False:
        return sky
    curves = {"hiligt": ["RosatSurvey"]} if value is True else dict(value)
    allowed = {"target", "atlas", "atlas_file", "wait_seconds", "ztf", "ztf_file",
               "mjd_min", "mjd_max", "hiligt", "hiligt_files"}
    if curves.keys() - allowed or any(type(curves.get(k, False)) is not bool for k in ("atlas", "ztf")):
        raise ValueError("Unknown sky.lightcurves options. Use booleans for atlas/ztf and ATLAS_TOKEN for credentials")
    for key in ("atlas_file", "ztf_file"):
        if curves.get(key):
            curves[key] = str(resolve_path(curves[key], base))
    if files := curves.get("hiligt_files"):
        curves["hiligt_files"] = {key: str(resolve_path(path, base)) for key, path in files.items()}
    sky["lightcurves"] = curves
    return sky


def reuse_sky_inputs(config, old_config, old):
    """Reuse compatible catalogs and images without running a pipeline."""
    config = dict(config or {})
    if any(config.get(k) != (old_config or {}).get(k) for k in
           ("localizations", "mode", "margin_arcsec", "vizier_server", "survey", "fallback")):
        return config
    if (old.get("rosat") or {}).get("status") == "completed" and Path(old["rosat"]["image_fits"]).is_file():
        config.setdefault("rosat_image_fits", old["rosat"]["image_fits"])
    if old.get("image_status") == "completed" and old.get("image_fits") and not config.get("image_fits"):
        try:
            status = SkyImage.read(old["image_fits"], localizations=old["localizations"],
                                   counterparts=config.get("counterparts", [])).status
        except (OSError, ValueError):
            status = "unavailable"
        if status == "completed":
            config["image_fits"] = old["image_fits"]
            # The requested survey may have failed and been replaced by a backup.
            config["survey"] = old.get("survey")
            if old.get("detail_image_fits") and Path(old["detail_image_fits"]).is_file():
                config.setdefault("detail_image_fits", old["detail_image_fits"])
    files = dict(config.get("catalog_files", {}))
    for catalog, item in old.get("catalogs", {}).items():
        if item.get("status") in {"matched", "empty"} and item.get("raw") and Path(item["raw"]).is_file():
            files.setdefault(catalog, item["raw"])
    if files:
        config["catalog_files"] = files
    return config


def _catalog_rows(catalog, table, field):
    id_col = CATALOG_FIELDS[catalog][2]
    rows = []
    if not len(table):
        return rows
    positions = catalogs.catalog_positions(catalog, table)
    ras, decs = positions.ra.deg, positions.dec.deg
    distances = [p.separation(positions).arcsec for p in field.positions]
    for i, source in enumerate(table):
        def value(*keys, default=None):
            for key in keys:
                if key in source.colnames and not np.ma.is_masked(source[key]):
                    return source[key]
            return default
        stellar = False
        redshift_key = "zhelio" if catalog == GLADE else "Redshift"
        if catalog == "SIMBAD":
            kind = str(value("otype", default="Unknown")).strip()
            evidence = [f"SIMBAD {kind}"]
            stellar = "*" in kind
            redshift_key = "rvz_redshift"
        elif catalog in (ROSAT, ERASS, STONKS):
            kind, evidence = "X-ray source", [catalog]
        elif catalog == DR11:
            kind, evidence = source["classification"], [source["evidence"]]
            stellar = kind == "Star"
            redshift_key = value("redshift_field", default="")
        elif catalog == PS1:
            kind, _, evidence = catalogs.classify_ps1_source(source)
            stellar = kind == "Star"
        elif catalog == GAIA:
            kind, _, evidence = catalogs.classify_gaia_source(source)
            star_probability = float(value("PSS", "classprob_dsc_combmod_star", default=np.nan))
            stellar = kind == "Star" and 0.9 <= star_probability <= 1
            if stellar:
                evidence.append(f"Gaia DSC-Combmod stellar probability {star_probability:.3g}")
        else:
            kind = str(value("Type", default="Unknown")).strip()
            evidence = [f"{catalog} object type {kind}"]
            stellar = catalog == "NED" and kind.casefold() in {"*", "**", "star", "v*", "wd*"}
        for index, circle in enumerate(field.circles):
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


def _catalog_search(field, folder, names, config):
    """Cache successful cone searches and keep all per-circle matches."""
    mode = config["mode"]
    online = config["online"]
    center, radius = field.center, field.radius_arcsec
    reports = {}
    local = config.get("catalog_files", {})
    tables = {}
    rows = []
    padding = float(config.get("margin_arcsec", 30)) if mode != "host" else 0
    if not np.isfinite(padding) or padding < 0:
        raise ValueError("sky.margin_arcsec must be finite and nonnegative")

    def raw_path(catalog):
        if catalog in local:
            return Path(local[catalog])
        return folder / (catalog.replace("/", "_") + ".ecsv")

    def query(catalog):
        extra = padding if catalog not in _HOST_CATALOGS or catalog == GAIA else 0.
        return catalogs.query_catalog(center, (radius + extra) * u.arcsec, catalog,
                                      vizier_server=config.get("vizier_server"))

    # Independent TAP services can take tens of seconds to time out. Keep
    # requests to the same VizieR server serial while those two are in flight.
    with ThreadPoolExecutor(max_workers=2) as pool:
        pending = {}
        if online and mode != "host":
            for catalog in ("SIMBAD", DR11):
                if catalog in names and catalog not in local and not raw_path(catalog).is_file():
                    pending[catalog] = pool.submit(query, catalog)
        order = [key for key in names if key not in pending] + list(pending)
        for catalog in order:
            supplied = catalog in local
            path = raw_path(catalog)
            coverage = "unverified"
            # Nominal PS1 3π footprint. There are isolated observations south of -30°.
            if catalog == PS1:
                if all(float(c["dec_deg"]) + c["radius_arcsec"]/3600 < -30 for c in field.circles) and not supplied:
                    reports[catalog] = dict(status="outside_nominal_coverage", coverage="insufficient")
                    continue
                if any(float(c["dec_deg"]) - c["radius_arcsec"]/3600 < -30 for c in field.circles):
                    coverage = "partial_nominal_coverage"
            try:
                table = Table.read(path) if supplied or path.is_file() else None
                if table is None:
                    if not online:
                        reports[catalog] = dict(status="offline", coverage="unverified")
                        continue
                    table = pending[catalog].result() if catalog in pending else query(catalog)
                elif supplied and catalog == DR11:
                    table = catalogs.match_desi_dr11(table, center, radius * u.arcsec)
                if mode != "host" and len(table):
                    if catalog in (GAIA, DISTANCES):
                        if len({catalogs.gaia_source_id(r) for r in table}) != len(table):
                            raise ValueError(f"Duplicate Source in {catalog}")
                    elif catalog in ("SIMBAD", ROSAT, ERASS, STONKS, PS1):
                        identifier = CATALOG_FIELDS[catalog][2]
                        if identifier not in table.colnames or np.ma.is_masked(table[identifier]):
                            raise ValueError(f"Missing {identifier} in {catalog}")
                matches = _catalog_rows(catalog, table, field) if catalog != DISTANCES else []
                if not supplied and not path.exists():
                    write_ecsv(path, table)
                rows.extend(matches)
                tables[catalog] = table
                reports[catalog] = dict(
                    status="matched" if len(table) else "empty", coverage=coverage,
                    query_rows=len(table), matches=len(matches), raw=str(path),
                    input="provided" if supplied else "cone_search", query_utc=table.meta.get("query_utc"),
                    endpoint=table.meta.get("endpoint"), query_radius_arcsec=table.meta.get("query_radius_arcsec"),
                )
                if catalog == DR11:
                    reports[catalog].update(
                        service=table.meta.get("service"), fallback_reason=table.meta.get("fallback_reason"),
                        photo_z_available=table.meta["photo_z_available"])
            except Exception as exc:
                reports[catalog] = dict(status="failed", error=str(exc))
                if catalog == "SIMBAD" and mode != "host" and "catalogs" not in config:
                    order.append(STONKS)
    return tables, rows, reports


def _save_candidates(rows, counterparts, folder):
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
    candidates = write_ecsv(folder / "candidates.ecsv", table)
    stars = [
        {key: row[key] for key in ("circle", "catalog", "source_id", "separation_arcsec")}
        for row in sorted(rows, key=lambda item: item["separation_arcsec"]) if row["stellar_candidate"]
    ]
    return str(candidates), stars


def _counterparts(field, tables, folder, options, *, trigger, erass_match):
    """Rank in the smallest circle and prepare the named overlays shared by both renderers."""
    reported = [dict(catalog="Reported", source_id=c["name"], classification="Reported candidate",
                     ra_deg=c["ra_deg"], dec_deg=c["dec_deg"], reference=c.get("source", ""))
                for c in field.counterparts]
    anchor = field.circles[field.anchor]
    ranked = rank_counterparts(
        tables, field.anchor_position, anchor["radius_arcsec"]*u.arcsec, time_utc=trigger, extra=reported,
        gaia_match=float(options.get("gaia_match_arcsec", GAIA_MATCH.value))*u.arcsec,
        rosat_match=float(options.get("rosat_match_arcsec", ROSAT_MATCH.value))*u.arcsec, erass_match=erass_match,
    )
    ranked_path = write_ecsv(folder / "counterparts.ecsv", ranked)
    objects = [dict(jsonable({k: row[k] for k in row.colnames if not np.ma.is_masked(row[k])}),
                    label=f"C{row['rank']}") for row in ranked]
    summary = dict(table=str(ranked_path), count=len(ranked), top=objects[:MAX_MARKERS],
                   anchor=field.anchor, ranking=ranked.meta["ranking"])
    sources = {"objects": objects, "known": field.counterparts}
    for key, catalog in (("rosat", ROSAT), ("erass", ERASS)):
        ra, dec, ident = CATALOG_FIELDS[catalog]
        sources[key] = [dict(ra_deg=float(r[ra]), dec_deg=float(r[dec]), source_id=str(r[ident]))
                        for r in tables.get(catalog, ())]
    return summary, sources


def _select_target(label, counterparts, objects):
    """Choose a single reported position or ranked record without starting a query."""
    if label is None:
        label = counterparts[0]["name"] if len(counterparts) == 1 else "C1" if not counterparts else None
    matches = [c for c in counterparts if c["name"] == label]
    if not matches:
        matches = [c for c in objects if label in (c["label"], c["source_id"])]
    if len(matches) != 1:
        return None
    candidate = matches[0]
    name = candidate.get("name") or f"{label} · {candidate['source_id']}"
    erass_center = None
    if "erass_search_ra_deg" in candidate:
        erass_center = SkyCoord(candidate["erass_search_ra_deg"], candidate["erass_search_dec_deg"], unit=u.deg)
    return _position(candidate), name, erass_center


def run_sky(config, output, *, base=None, target=None, xray_rows=(), online=True, cache=None):
    """Search ICRS circles for hosts, counterparts or both, with optional survey light curves.

    Radii are arcseconds. Local paths resolve against the input configuration.
    Set mode to 'counterpart' to rank sources regardless of morphology. Supply
    target metadata (name and trigger_time_utc) and EP spectral evolution rows
    for the time comparison. The returned dict includes ECSV and chart paths
    and individual service states. Failed services can be retried independently.
    """
    config = config or {}
    if config.get("enabled") is False:
        return {"status": "disabled"}
    mode = config.get("mode", "host")
    if mode not in ("host", "counterpart", "both"):
        raise ValueError("sky.mode must be host, counterpart or both")
    online = config.get("online", online)
    if not isinstance(online, bool):
        raise TypeError("sky.online must be a boolean")
    target = target or {}
    trigger = target.get("trigger_time_utc") or config.get("trigger_time_utc")
    options = resolve_sky_inputs(config, Path(base or Path.cwd()))
    options.update(mode=mode, online=online)
    if not options.get("localizations"):
        return {"status": "missing_localization", "reason": "Supply sky.localizations with coordinate origin"}
    field = _Field(options["localizations"], options.get("counterparts", []))

    defaults = _HOST_CATALOGS if mode == "host" else COUNTERPART_CATALOGS
    if mode == "both":
        defaults = tuple(dict.fromkeys((*defaults, *_HOST_CATALOGS)))
    names = options.get("catalogs", defaults)
    if set(names) - CATALOG_FIELDS.keys() - {DISTANCES}:
        raise ValueError("Unknown sky catalog ID")
    surveys = _optical_surveys(field.center, field.extent_arcsec, dr11_first=DR11 in names)
    if preferred := options.get("survey"):
        backups = surveys if options.get("fallback", mode != "host") else ()
        surveys = (preferred, *(s for s in backups if s != preferred))

    paths = [*options.get("catalog_files", {}).values(), *(options[k] for k in _IMAGE_FILES if options.get(k))]
    hashes = {p: sha256_file(p) if Path(p).is_file() else None for p in paths}
    signature = json.dumps([config, field.circles, surveys, hashes, trigger if mode != "host" else None],
                           sort_keys=True, default=str).encode()
    folder = Path(output) / hashlib.sha256(signature).hexdigest()[:16]
    folder.mkdir(parents=True, exist_ok=True)

    tables, rows, reports = _catalog_search(field, folder, names, options)
    candidates, stars = _save_candidates(rows, field.counterparts, folder)
    result = dict(mode=mode, localizations=field.circles, counterparts=field.counterparts, catalogs=reports,
                  query_center_deg=[field.center.ra.deg, field.center.dec.deg], query_radius_arcsec=field.radius_arcsec,
                  local_input_sha256=hashes, candidates=candidates, stellar_candidates=stars)

    erass_match = float(options.get("erass_match_arcsec", ERASS_MATCH.value)) * u.arcsec
    sources = {"objects": [], "known": field.counterparts}
    if mode != "host":
        result["counterpart_search"], sources = _counterparts(
            field, tables, folder, options, trigger=trigger, erass_match=erass_match,
        )
    charts, layers = save_charts(field, folder, options, surveys=surveys, rows=rows, sources=sources)
    result.update(charts)
    curves = options.get("lightcurves")
    if curves is not None and curves is not False:
        selection = _select_target(curves.pop("target", None), field.counterparts, sources["objects"])
        if selection is None:
            result["lightcurves"] = dict(status="needs_target",
                                         reason="Select one reported name or ranked candidate (e.g. C1)")
        else:
            position, name, erass_center = selection
            result["lightcurves"] = run_lightcurves(
                position, folder / "lightcurves", name=name, trigger_time_utc=trigger, online=online, cache=cache,
                xray_rows=xray_rows, erass1=tables.get(ERASS, False), erass_match=erass_match,
                erass_center=erass_center, **curves,
            )
    if layers is not None:
        result["aladin"] = save_aladin(folder, result, layers, target.get("name", "JinWu"), sources, online)

    complete = (
        result["image_status"] == "completed"
        and result.get("rosat", {}).get("status", "completed") == "completed"
        and result.get("lightcurves", {}).get("status", "completed") in {"completed", "empty"}
        and all(
            v["status"] in {"matched", "empty"} and v["coverage"] != "partial_nominal_coverage"
            or mode == "counterpart" and k == PS1 and v["status"] == "outside_nominal_coverage"
            for k, v in reports.items()
        )
    )
    result["status"] = "completed" if complete else "partial"
    result["report"] = str(folder / "sky.json")
    write_json(result["report"], result)
    return result
