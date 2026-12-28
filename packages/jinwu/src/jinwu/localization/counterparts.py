"""Cross-identification evidence for transient duty, independent of host morphology."""

from __future__ import annotations

import re

import astropy.units as u
import numpy as np
from astropy.coordinates import SkyCoord, search_around_sky
from astropy.table import Table
from astropy.time import Time

from .catalogs import CATALOG_FIELDS, DISTANCES, DR11, ERASS, GAIA, PS1, ROSAT, STONKS, _cone, gaia_source_id

GAIA_MATCH = 1*u.arcsec
ROSAT_MATCH = 30*u.arcsec
ERASS_MATCH = 5*u.arcsec
COUNTERPART_CATALOGS = ("SIMBAD", GAIA, DISTANCES, ROSAT, ERASS, DR11, PS1)


def _value(row, key, default=np.nan):
    if row is None or key not in row.colnames or np.ma.is_masked(row[key]):
        return default
    return row[key]


def _positions(rows, year=None):
    """Project catalog tangent-plane proper motions over the short epoch baseline."""
    positions = SkyCoord([r["ra_deg"] for r in rows], [r["dec_deg"] for r in rows], unit=u.deg)
    if year is None:
        return positions
    east, north = np.array([[r.get(k, np.nan) for r in rows] for k in ("pmra", "pmdec")])
    dt = year - np.array([r["epoch"] for r in rows])
    good = np.isfinite(east) & np.isfinite(north)
    if good.any():
        positions[good] = positions[good].directional_offset_by(
            np.arctan2(east[good], north[good]) * u.rad,
            np.hypot(east[good], north[good]) * dt[good] * u.mas,
        )
    return positions


def _simbad_objects(table):
    objects = {}
    for row in table:
        name = str(row["main_id"]).strip()
        if name not in objects:
            objects[name] = dict(
                catalog="SIMBAD", source_id=name, classification=str(_value(row, "otype", "")).strip(),
                ra_deg=float(row["ra"]), dec_deg=float(row["dec"]), epoch=2000.,
                pmra=_value(row, "pmra"), pmdec=_value(row, "pmdec"), ids=str(_value(row, "ids", "")),
                spectrum=str(_value(row, "sp_type", "")), redshift=_value(row, "rvz_redshift"),
                simbad_plx_mas=_value(row, "plx_value"), simbad_plx_error_mas=_value(row, "plx_err"),
                **{f"simbad_{band}mag": _value(row, band) for band in "BVGRJHK"},
                distances=[],
            )
        if np.isfinite(_value(row, "dist")):
            unit = _value(row, "unit", _value(row, "dist_unit", ""))
            ref = _value(row, "bibcode", "")
            objects[name]["distances"].append(f"{row['dist']} {unit} {ref}".strip())
    return [dict(obj, distances=" | ".join(obj["distances"])) for obj in objects.values()]


def _match_gaia(objects, gaia, distances, tolerance):
    """Exact DR3 identifiers take precedence. Positional matches must be one-to-one."""
    by_id = {gaia_source_id(r): i for i, r in enumerate(gaia)}
    if len(by_id) != len(gaia):
        raise ValueError("Duplicate Gaia DR3 Source")
    geo = {gaia_source_id(r): r for r in distances}
    stars = []
    for row in gaia:
        key = gaia_source_id(row)
        dist = geo.get(key)
        stars.append(dict(
            gaia_id=key, ra_deg=float(row["RA_ICRS"]), dec_deg=float(row["DE_ICRS"]), epoch=2016.,
            pmra=_value(row, "pmRA"), pmdec=_value(row, "pmDE"), gaia_Gmag=_value(row, "Gmag"),
            gaia_Gmag_error=_value(row, "e_Gmag"), bp_rp=_value(row, "BP-RP"),
            parallax_mas=_value(row, "Plx"), parallax_error_mas=_value(row, "e_Plx"),
            ruwe=_value(row, "RUWE"), variability=str(_value(row, "VarFlag", "")), star_probability=_value(row, "PSS"),
            rgeo_pc=_value(dist, "rgeo"), rgeo_lo_pc=_value(dist, "b_rgeo"), rgeo_hi_pc=_value(dist, "B_rgeo"),
            gspphot_pc=_value(row, "Dist"), gspphot_lo_pc=_value(row, "b_Dist"), gspphot_hi_pc=_value(row, "B_Dist"),
        ))
    used = set()
    if objects and stars:
        # SIMBAD positions are at J2000. A reported transient position can
        # instead be at the trigger epoch. Compare Gaia at each input epoch.
        positions = _positions(objects)
        epochs = np.array([obj["epoch"] for obj in objects])
        gaia_at = {epoch: _positions(stars, epoch) for epoch in np.unique(epochs)}
        neighbors = [[] for _ in objects]
        counts = np.zeros(len(stars), dtype=int)
        for epoch, projected in gaia_at.items():
            indices = np.flatnonzero(epochs == epoch)
            left, right, _, _ = search_around_sky(positions[indices], projected, tolerance)
            for i, j in zip(indices[left], right):
                neighbors[i].append(j)
                counts[j] += 1
        dr3_ids = [set(re.findall(r"\bGaia E?DR3 (\d+)\b", obj.get("ids", ""))) for obj in objects]
        claimed = {by_id[k] for ids in dr3_ids for k in ids if k in by_id}
        for i, (obj, ids) in enumerate(zip(objects, dr3_ids)):
            if ids:
                index = by_id.get(next(iter(ids))) if len(ids) == 1 else None
                if index is None:
                    obj["gaia_match"] = "id_unavailable"
                    continue
                method = "identifier"
            elif (len(neighbors[i]) == 1 and counts[neighbors[i][0]] == 1
                  and neighbors[i][0] not in claimed):
                index, method = neighbors[i][0], "position"
            else:
                obj["gaia_match"] = "ambiguous" if neighbors[i] else "none"
                continue
            used.add(index)
            offset = positions[i].separation(gaia_at[epochs[i]][index]).arcsec
            # Retain the catalog coordinates so the epoch correction and
            # identifier association can be checked against the input object.
            obj.update(input_ra_deg=obj["ra_deg"], input_dec_deg=obj["dec_deg"], input_epoch=obj["epoch"])
            star = stars[index]
            if obj["catalog"] == "Reported":
                # A neighbor's astrometry must not move a supplied optical position.
                star = {k: v for k, v in star.items() if k not in ("ra_deg", "dec_deg", "epoch", "pmra", "pmdec")}
            obj.update(star, gaia_match=method, gaia_offset_arcsec=offset)
    for i, star in enumerate(stars):
        if i not in used:
            kind = "Star candidate" if _value(gaia[i], "PSS") >= .9 else "Gaia source"
            objects.append(dict(star, catalog=GAIA, source_id=star["gaia_id"], classification=kind, gaia_match="self"))


def rank_counterparts(catalogs, coord: SkyCoord, radius: u.Quantity, *, time_utc=None, extra=(),
                      gaia_match=GAIA_MATCH, rosat_match=ROSAT_MATCH, erass_match=ERASS_MATCH) -> Table:
    """Rank objects inside one localization for manual inspection.

    Supply a mapping of SIMBAD and VizieR tables (see COUNTERPART_CATALOGS),
    a scalar sky position, angular search radius and optional UTC epoch.
    Extra optical candidates carry ICRS ra_deg, dec_deg, catalog, source_id
    and classification. Match radii are search tolerances, not error estimates.

    The returned table lists candidate records, catalog offsets, apparent
    magnitudes, Gaia parallax and stellar distance estimates. Historical X-ray
    neighbors can be shared. Neither the rank nor their number is a probability.
    Geometric distance quantiles are from Bailer-Jones et al. (2021),
    https://doi.org/10.3847/1538-3881/abd806.
    """
    center, degrees = _cone(coord, radius)
    for limit in (gaia_match, rosat_match, erass_match):
        _cone(center, limit)
    year = float(Time(time_utc, scale="utc").jyear) if time_utc else None
    objects = _simbad_objects(catalogs.get("SIMBAD", ()))
    for row in catalogs.get(STONKS, ()):
        objects.append(dict(catalog=STONKS, source_id=str(_value(row, "SimbadName", row["MS-ID"])),
                            classification=str(_value(row, "MainType", "X-ray source")),
                            ra_deg=float(row["RAJ2000"]), dec_deg=float(row["DEJ2000"]), epoch=2000.))
    for row in extra:
        if row["classification"] != "Duplicate":
            objects.append(dict(row, epoch=year or 2000.))
    _match_gaia(objects, catalogs.get(GAIA, ()), catalogs.get(DISTANCES, ()), gaia_match)
    rosat = {str(row["2RXS"]): row for row in catalogs.get(ROSAT, ())}
    # Never assign an X-ray measurement exclusively to the closest optical object.
    for key, prefix, limit, epoch in ((ERASS, "erass", erass_match, 2020.), (ROSAT, "rosat", rosat_match, 1991.)):
        sources = catalogs.get(key, ())
        if not len(sources):
            continue
        ra, dec, name = CATALOG_FIELDS[key]
        sky = SkyCoord(sources[ra], sources[dec], unit=u.deg)
        unmatched = set(range(len(sky)))
        if objects:
            current = _positions(objects, year)
            inside = current.separation(center).deg <= degrees
            projected = _positions(objects, epoch)
            if key == ERASS:
                # The light curve must search the same cone, even for zero matches.
                moved = (current.ra != projected.ra) | (current.dec != projected.dec)
                for i in np.flatnonzero(inside & moved):
                    objects[i].update(erass_search_ra_deg=projected.ra.deg[i],
                                      erass_search_dec_deg=projected.dec.deg[i])
            a, b, offsets, _ = search_around_sky(projected, sky, limit)
            sharing = np.bincount(b, minlength=len(sky))
            for i, j, distance in zip(a, b, offsets.arcsec):
                if not inside[i]:
                    continue
                unmatched.discard(j)
                obj = objects[i]
                obj[f"{prefix}_matches"] = obj.get(f"{prefix}_matches", 0) + 1
                if distance < obj.get(f"{prefix}_offset_arcsec", np.inf):
                    obj[f"{prefix}_id"] = str(sources[name][j])
                    obj[f"{prefix}_offset_arcsec"] = float(distance)
                    obj[f"{prefix}_neighbors"] = int(sharing[j])
        for j in sorted(unmatched):
            objects.append(dict(catalog=key, source_id=str(sources[name][j]), classification="X-ray source",
                                ra_deg=sky[j].ra.deg, dec_deg=sky[j].dec.deg, epoch=epoch,
                                **{f"{prefix}_id": str(sources[name][j]), f"{prefix}_offset_arcsec": 0.,
                                   f"{prefix}_neighbors": 0, f"{prefix}_matches": 1}))
    rows = []
    if objects:
        coords = _positions(objects, year)
        for obj, position, sep in zip(objects, coords, coords.separation(center)):
            if not np.isfinite(sep.deg) or sep.deg > degrees:
                continue
            moving = np.isfinite([obj.get(k, np.nan) for k in ("pmra", "pmdec")]).all()
            obj.update(ra_deg=position.ra.deg, dec_deg=position.dec.deg,
                       epoch=year if moving and year else obj["epoch"], separation_arcsec=sep.arcsec)
            if "rosat_id" in obj:
                detection = rosat[obj["rosat_id"]]
                obj.update(rosat_rate=_value(detection, "CRate"), rosat_rate_error=_value(detection, "e_CRate"),
                           rosat_exposure_s=_value(detection, "ExpTime"), rosat_likelihood=_value(detection, "ExiML"),
                           rosat_flag=_value(detection, "Sflag"))
            support = [key for key in ("rosat", "erass") if obj.get(f"{key}_id")]
            if obj["catalog"] == STONKS:
                support.append("stonks")
            obj["evidence"] = "+".join(support) if support else "position"
            obj["shared_xray"] = any(obj.get(f"{k}_neighbors", 0) > 1 or obj.get(f"{k}_matches", 0) > 1
                                     for k in support)
            if "gaia_id" in obj:
                plx, error = obj["parallax_mas"], obj["parallax_error_mas"]
                obj["parallax_snr"] = plx / error if np.isfinite(error) and error > 0 else np.nan
                # Only highlight well-constrained stellar distances. Preserve the
                # published posterior and measured parallax even for poor fits.
                stellar = ("*" in obj["classification"] or obj["classification"] == "Star"
                           if obj["catalog"] == "SIMBAD" else
                           obj["catalog"] in (GAIA, "Reported") and obj["star_probability"] >= .9)
                obj["distance_review"] = not (stellar and obj["parallax_snr"] >= 5 and 0 < obj["ruwe"] <= 1.4)
            obj["rank"] = 0
            rows.append(obj)

    def priority(row):
        evidence = int("erass_id" in row) + int(row.get("rosat_flag") == 0)
        return (-evidence, row["catalog"] != "SIMBAD", row["catalog"] != "Reported",
                row["separation_arcsec"], row["source_id"])

    rows.sort(key=priority)
    # The optical surveys annotate the list after ranking, never seed it.
    for catalog, prefix, ra, dec, identifier in (
        (DR11, "dr11", "RA", "DEC", "LS_ID_DR11"), (PS1, "ps1", "RAJ2000", "DEJ2000", "objID")
    ):
        data = catalogs.get(catalog, ())
        if catalog == DR11 and len(data):
            data = data[np.asarray(data["TYPE"], str) != "DUP"]
        if not rows or not len(data):
            continue
        positions = SkyCoord(data[ra], data[dec], unit=u.deg)
        a, b, offsets, _ = search_around_sky(_positions(rows), positions, gaia_match)
        for i, j, offset in zip(a, b, offsets.arcsec):
            obj = rows[i]
            obj[f"{prefix}_matches"] = obj.get(f"{prefix}_matches", 0) + 1
            if offset < obj.get(f"{prefix}_offset_arcsec", np.inf):
                match = data[j]
                obj[f"{prefix}_id"] = str(match[identifier])
                obj[f"{prefix}_offset_arcsec"] = offset
                for band in "griz":
                    obj[f"{prefix}_{band}mag"] = _value(match, f"{band}mag")
                    obj[f"{prefix}_e_{band}mag"] = _value(match, f"e_{band}mag")
                if catalog == DR11:
                    obj.update(dr11_type=match["TYPE"], dr11_flags=match["evidence"])
                else:
                    obj.update(ps1_quality=_value(match, "Qual"), ps1_flags=_value(match, "f_objID"))
    for i, row in enumerate(rows, 1):
        row["rank"] = i
    fields = ("rank", "source_id", "catalog", "classification", "ra_deg", "dec_deg", "separation_arcsec",
              "evidence", "shared_xray", "simbad_Vmag", "gaia_Gmag", "parallax_mas", "parallax_error_mas",
              "ruwe", "rgeo_pc", "rgeo_lo_pc", "rgeo_hi_pc", "gaia_id", "gaia_match", "rosat_id",
              "rosat_offset_arcsec", "erass_id", "erass_offset_arcsec")
    result = Table(rows=rows) if rows else Table()
    strings = {"source_id", "catalog", "classification", "evidence", "gaia_id", "gaia_match", "rosat_id", "erass_id"}
    for k in fields:
        if k not in result.colnames:
            dtype = {"rank": int, "shared_xray": bool}.get(k, "U1" if k in strings else float)
            result[k] = np.ma.masked_all(len(rows), dtype=dtype)
    result = result[[*fields, *[k for k in result.colnames if k not in fields]]]
    for key in result.colnames:
        for suffix, unit in (("_deg", u.deg), ("_arcsec", u.arcsec), ("mag", u.mag), ("_mas", u.mas), ("_pc", u.pc)):
            if key.endswith(suffix):
                result[key].unit = unit
        if key in {"bp_rp", "gaia_Gmag_error"}:
            result[key].unit = u.mag
        if key in {"pmra", "pmdec"}:
            result[key].unit = u.mas / u.yr
        if key in {"rosat_rate", "rosat_rate_error"}:
            result[key].unit = u.ct / u.s
        if key == "rosat_exposure_s":
            result[key].unit = u.s
    result.meta.update(time_utc=time_utc, gaia_match_arcsec=gaia_match.to_value(u.arcsec),
                       rosat_match_arcsec=rosat_match.to_value(u.arcsec), erass_match_arcsec=erass_match.to_value(u.arcsec),
                       ranking="nearby surveys (eRASS1, 2RXS Sflag=0), SIMBAD, reported candidate, angular separation")
    return result
