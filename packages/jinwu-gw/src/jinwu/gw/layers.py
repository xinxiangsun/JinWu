"""Load sourced fields, select them at one epoch, and integrate joint coverage."""

from __future__ import annotations

import json
from dataclasses import replace
from functools import reduce
from pathlib import Path
from typing import Any

import astropy.units as u
from jinwu.localization import (
    SkyFootprint,
    footprint_from_circle,
    footprint_from_polygon,
    refined_probabilities,
    spherical_cap_moc,
)
from jinwu.time import scalar_time

__all__ = ["layer_role", "integrate_layers", "load_layers", "footprint_from_circle", "footprint_from_polygon", "spherical_cap_moc"]


def _isot(value):
    utc = value.utc.replicate()
    utc.precision = 9
    return utc.isot


def _footprint_from_record(record: dict[str, Any], *, base: Path, max_depth: int) -> SkyFootprint:
    name = str(record.get("name") or record.get("instrument") or "layer")
    source = record.get("source")
    valid_at = record.get("time") or record.get("valid_at") or record.get("observation_time")
    valid_from = record.get("valid_from") or record.get("start_time") or record.get("valid_start")
    valid_to = record.get("valid_to") or record.get("stop_time") or record.get("valid_end")
    ra_value = record.get("ra_deg", record.get("ra"))
    dec_value = record.get("dec_deg", record.get("dec"))
    radius_value = record.get(
        "radius_deg",
        record.get("error_radius_deg", record.get("error_radius", record.get("radius"))),
    )
    default_kind = (
        "localization"
        if any(
            key in record for key in ("error_radius", "error_radius_deg", "confidence", "confidence_level")
        )
        else "footprint"
    )
    kind = str(record.get("kind", default_kind)).strip().lower()
    if kind == "wxt_geometry":
        raise ValueError("use kind=wxt_attitude with measured attitude and CALDB")
    if record.get("frame", "icrs").lower() != "icrs":
        raise ValueError("input coordinates must be ICRS")
    confidence = record.get("confidence", record.get("confidence_level", record.get("credible_level")))
    if confidence is not None and not 0 < float(confidence) <= 1:
        raise ValueError("confidence must be in (0, 1]")
    if default_kind == "localization" or "credible_level" in record:
        kind = "localization"
        radius_value = record.get("error_radius_deg", record.get("error_radius", radius_value))
    if "exposure" in record:
        from jinwu.coordination import ExposureField

        if not record.get("events") or not record.get("instrument"):
            raise ValueError("exposure layers require a matching events file and instrument")
        field = ExposureField.from_fits(
            record["instrument"], base / record["exposure"], base / record["events"],
            threshold=float(record.get("threshold_s", 0)) * u.s, order=int(record.get("order", 11)),
            gti_ext=record.get("gti_ext"),
        )
        return replace(field.footprint, name=name, source=source, metadata={
            **record, **field.footprint.metadata, "exposure": str(base / record["exposure"]),
            "gti_utc": [[_isot(a), _isot(b)]
                        for a, b in field.intervals],
            "native_moc_order": int(field.footprint.moc.max_order),
        })
    if "skymap" in record or "probability_map" in record:
        map_path = Path(record.get("skymap") or record.get("probability_map"))
        if not map_path.is_absolute():
            map_path = base / map_path
        from .skymap import credible_region, load_skymap, sky_map_footprint

        localization_map = load_skymap(map_path)
        confidence = 0.9 if confidence is None else float(confidence)
        moc = (
            credible_region(localization_map, confidence, max_depth=max_depth)
            if confidence < 1.0
            else sky_map_footprint(localization_map)
        )
        return SkyFootprint(
            name=name,
            moc=moc,
            kind="localization",
            source=source or str(map_path),
            valid_at=scalar_time(valid_at) if valid_at else None,
            valid_from=scalar_time(valid_from) if valid_from else None,
            valid_to=scalar_time(valid_to) if valid_to else None,
            metadata={**record, "skymap_source": str(map_path), "credible_level": confidence},
        )
    if "moc" in record or "path" in record or "moc_path" in record:
        path = Path(record.get("moc") or record.get("path") or record.get("moc_path"))
        if not path.is_absolute():
            path = base / path
        from mocpy import MOC

        moc = MOC.from_fits(path)
        return SkyFootprint(
            name=name,
            moc=moc,
            kind=kind,
            source=source,
            valid_at=scalar_time(valid_at) if valid_at else None,
            valid_from=scalar_time(valid_from) if valid_from else None,
            valid_to=scalar_time(valid_to) if valid_to else None,
            metadata={**record, "native_moc_order": int(moc.max_order)},
        )
    if not (record.get("vertices") or record.get("polygon")) and (
        any(key in record for key in ("radius_deg", "error_radius_deg", "error_radius", "radius"))
        or record.get("shape") == "circle"
    ):
        return footprint_from_circle(
            name,
            ra_deg=ra_value,
            dec_deg=dec_value,
            radius=float(radius_value or 0.0),
            source=source,
            valid_at=valid_at,
            valid_from=valid_from,
            valid_to=valid_to,
            kind=kind,
            max_depth=max_depth,
            metadata=record,
        )
    if kind in {"position", "pointing", "candidate", "localization"} and ra_value is not None and dec_value is not None:
        from astropy.coordinates import SkyCoord
        from mocpy import MOC

        # A direction by itself supplies no aperture or uncertainty area.
        return SkyFootprint(
            name, MOC.new_empty(max_depth=max_depth), kind=kind,
            center=SkyCoord(ra_value, dec_value, unit=u.deg), source=source, metadata=record,
            valid_at=valid_at, valid_from=valid_from, valid_to=valid_to,
        )
    vertices = record.get("vertices") or record.get("polygon")
    if vertices and isinstance(vertices, list) and isinstance(vertices[0], (list, tuple)):
        ra_values = [pair[0] for pair in vertices]
        dec_values = [pair[1] for pair in vertices]
        return footprint_from_polygon(
            name,
            ra_deg=ra_values,
            dec_deg=dec_values,
            source=source,
            valid_at=valid_at,
            valid_from=valid_from,
            valid_to=valid_to,
            kind=kind,
            max_depth=max_depth,
            metadata=record,
        )
    if (
        ra_value is not None
        and dec_value is not None
        and isinstance(ra_value, list)
        and isinstance(dec_value, list)
    ):
        return footprint_from_polygon(
            name,
            ra_deg=ra_value,
            dec_deg=dec_value,
            source=source,
            valid_at=valid_at,
            valid_from=valid_from,
            valid_to=valid_to,
            kind=kind,
            max_depth=max_depth,
            metadata=record,
        )
    raise ValueError(f"unsupported footprint record for {name!r}")


def _wxt_files(record, base, when):
    """Resolve the exact auxiliary files and calibration versions used by this epoch."""
    try:
        from jinwu.ep.wxt import wxt_teldefs
    except ImportError as exc:
        raise ImportError("WXT attitude layers require jinwu-gw[ep]") from exc
    if not record.get("attitude") or not record.get("caldb"):
        raise ValueError("wxt_attitude requires attitude and caldb")
    if str(record.get("instrument", "WXT")).upper() != "WXT":
        raise ValueError("wxt_attitude is a WXT geometry layer")
    if set(record) & {"skymap", "error_radius", "error_radius_deg", "confidence", "moc", "exposure", "vertices"}:
        raise ValueError("supply localizations and other fields in separate layers")
    files = {key: (base / Path(record[key]).expanduser()).resolve(strict=True)
             for key in ("attitude", "orbit", "mkf", "caldb") if record.get(key)}
    root = files.pop("caldb")
    index, detectors = wxt_teldefs(root, time=when, cmos=record.get("cmos"))
    return files, index, detectors


def _wxt_layers(record, base, when):
    from jinwu.ep import EPAttitude
    from jinwu.ep.wxt import WXTGeometry

    files, index, paths = _wxt_files(record, base, when)
    att = files.pop("attitude")
    attitude = EPAttitude.open(att, **files, max_gap=float(record.get("max_gap_s", 2.0)) * u.s)
    frame = attitude.at(when)
    geometry = WXTGeometry.from_files(index, paths)
    prefix = record.get("name", "WXT")
    fields = geometry.fields(frame, visible_only=frame.position is not None)
    return [replace(f, name=f"{prefix} {f.name}",
                    metadata=dict(f.metadata, simulated=bool(record.get("simulated", False))))
            for f in fields]


def load_layers(path: str | Path, *, max_depth: int = 10, at=None, warnings=None) -> list[SkyFootprint]:
    """Load a JSON layer list.

    Records may point to a MOC FITS file, describe a circle using
    ``ra_deg/dec_deg/radius_deg``, or describe a polygon using coordinate
    lists. WXT attitude records require a target epoch (at or time in the record).
    Pass a list as warnings to omit out-of-range WXT telemetry with a diagnostic.
    A top-level ``{"layers": [...]}`` wrapper is also accepted.
    """
    path = Path(path).expanduser().resolve()
    with path.open(encoding="utf-8") as handle:
        payload = json.load(handle)
    records = payload.get("layers", payload) if isinstance(payload, dict) else payload
    if not isinstance(records, list):
        raise ValueError("layers JSON must be a list or contain a 'layers' list")
    fields = []
    for record in records:
        if record.get("kind") == "wxt_attitude":
            when = at if at is not None else record.get("time")
            if when is None:
                raise ValueError("supply at= or time for a WXT attitude layer")
            try:
                from jinwu.ep import EPTimeError
            except ImportError as exc:
                raise ImportError("WXT attitude layers require jinwu-gw[ep]") from exc
            try:
                fields.extend(_wxt_layers(record, path.parent, when))
            except EPTimeError as exc:
                if warnings is None:
                    raise
                warnings.append(f"WXT pointing unavailable at {when}: {exc}")
            continue
        field = _footprint_from_record(dict(record), base=path.parent, max_depth=max_depth)
        if any(item.name == field.name for item in fields):
            if record.get("name"):
                raise ValueError(f"duplicate layer name {field.name!r}")
            # Unnamed multiple fields from the same instrument are common.
            field = replace(field, name=f"{field.name} #{len(fields) + 1}")
        fields.append(field)
    if len({f.name for f in fields}) != len(fields):
        raise ValueError("duplicate layer names; supply distinct names for WXT observations")
    if warnings is not None:
        wxt = [f for f in fields if f.kind == "wxt_geometry"]
        if wxt:
            warnings.append("WXT attitude yields geometry only; per-CMOS live exposure is unknown.")
            if any(not f.metadata["visible_only"] for f in wxt):
                warnings.append("WXT orbit unavailable: Earth occultation was not applied to those fields.")
    return fields


def layer_role(field, when):
    """Classify a field once for the brief, history and full report."""
    if field.kind in {"localization", "localisation", "candidate", "position", "credible", "credible_region"}:
        return "localization", "excluded_from_instrument_coverage"
    # A time-tagged direction or model outline must not follow a new --at.
    if field.kind in {"pointing", "display_only", "planned", "prediction"} and not field.applies_at(when):
        return "inactive", "outside_interval"
    if field.kind == "pointing" and field.radius is None and field.vertices is None and field.moc.sky_fraction == 0:
        return "display_only", "pointing_without_boundary"
    if not field.is_coverage or field.metadata.get("predicted"):
        return "display_only", "not_observed"
    if not str(field.source or "").strip():
        return "display_only", "missing_source"
    if field.kind == "integrated_exposure":
        if field.metadata.get("fixed_pointing") is not True or not field.metadata.get("gti_utc"):
            return "display_only", "requires_fixed_pointing_and_gti"
        from jinwu.coordination import ExposureField

        intervals = tuple((scalar_time(a), scalar_time(b)) for a, b in field.metadata["gti_utc"])
        if not ExposureField(field, intervals).active_at(scalar_time(when)):
            return "inactive", "outside_gti"
    elif field.valid_at is None and (field.valid_from is None or field.valid_to is None):
        return "display_only", "incomplete_time"
    if not field.applies_at(when):
        return "inactive", "outside_interval"
    return "provided", None


def integrate_layers(skymap, fields, gbm=None, *, order_start=10, order_max=13, tolerance=1e-3):
    """Integrate selected fields, instrument unions and joint GBM masks at a common order.

    Pass fields already selected with layer_role(field, when) == ("provided", None).
    Native MOCs remain at input precision. Return final MOCs keyed by field
    (field:name), instrument and intersection, integrals and the updated GBM result.
    """
    fields = tuple(fields)
    if len({item.name for item in fields}) != len(fields):
        raise ValueError("use distinct field names for integration")
    if any(not item.is_coverage or item.metadata.get("predicted") for item in fields):
        raise ValueError("only observed field boundaries can enter an instrument union")
    groups = {}
    native = set()
    for field in fields:
        name = field.instrument.upper()
        if name in {"GBM", "GBM_GEOMETRIC", "GBM_STATE"} or name.startswith("GBM_AND_"):
            raise ValueError("supply GBM localization as a localization layer, not an instrument field")
        groups.setdefault(name, []).append(field)
        if field.radius is None and field.vertices is None:
            native.add("field:" + field.name)
    if any(k in {"WXT", "FXT"} for k in groups):
        groups["EP"] = [f for k in ("WXT", "FXT", "EP") for f in groups.get(k, ())]
    for key, members in groups.items():
        if all("field:" + f.name in native for f in members):
            native.add(key)

    have_gbm = gbm is not None and gbm.footprint is not None
    methods = {}
    field_methods = {}

    def build(order):
        masks = {}
        for item in fields:
            key = "field:" + item.name
            if item.radius is not None:
                masks[key], field_methods[key] = spherical_cap_moc(item.center, item.radius, max_depth=order)
            else:
                masks[key] = item.as_moc() if key in native else item.as_moc(order)
        for name, members in groups.items():
            masks[name] = reduce(lambda x, y: x.union(y), (masks["field:" + f.name] for f in members))
        if have_gbm:
            from jinwu.fermi.gbm.coverage import gbm_regions_at

            state = gbm.metadata["geometry_state"]
            regions, current = gbm_regions_at(state, order, max_nai_angle=gbm.metadata["max_nai_angle_deg"],
                                               max_bgo_angle=gbm.metadata["max_bgo_angle_deg"])
            methods.update(current)
            masks.update(regions)
            for name in groups:
                masks[f"GBM_and_{name}"] = regions["GBM"].intersection(masks[name])
            if groups:
                combined = reduce(lambda x, y: x.union(y), (masks[k] for k in groups))
                masks["GBM_and_layers"] = regions["GBM"].intersection(combined)
        return masks

    masks, integrals = refined_probabilities(skymap, build, native=native, order_start=order_start,
                                            order_max=order_max, tolerance=tolerance)
    for key, method in field_methods.items():
        integrals[key] = replace(integrals[key], geometry_method=method)
    if have_gbm:
        from jinwu.fermi.gbm.coverage import with_gbm_integrals

        gbm = with_gbm_integrals(gbm, masks, integrals, methods)
    return masks, integrals, gbm
