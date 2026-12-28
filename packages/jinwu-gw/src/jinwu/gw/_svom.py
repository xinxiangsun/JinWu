"""Bind a single SVOM geometry snapshot to a GW report.

All spacecraft conventions, orbit propagation and detector models live in
jinwu.coordination.svom. Here their MOCs are conditional geometries, never
members of the measured exposure union.
"""

from __future__ import annotations

import hashlib
import json
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path

import astropy.units as u
from astropy.utils import iers
from jinwu.coordination.svom import (
    ECLAIRS_FULLY_CODED_WIDTH,
    ECLAIRS_WIDTH,
    GRM_RADIUS,
    SVOMPointing,
    svom_earth,
    svom_ground_track,
    svom_pointing,
)
from jinwu.localization import SkyFootprint, refined_probabilities
from jinwu.utils.provenance import sha256_file, write_json
from jinwu.workflows.pipeline import _fingerprint

from .instruments import intersections


def _input(value, name, supplied):
    """Remember the full source separately from the selected observation."""
    if value is None:
        return None
    if isinstance(value, dict):
        supplied[name] = {"content_sha256": _fingerprint(value)}
        return value
    path = Path(value).expanduser().resolve()
    raw = path.read_bytes()
    supplied[name] = {"path": str(path), "sha256": hashlib.sha256(raw).hexdigest()}
    return json.loads(raw)


def _direction(c):
    return [float(c.icrs.ra.deg), float(c.icrs.dec.deg)]


@dataclass(frozen=True)
class Snapshot:
    point: SVOMPointing | None
    earth: SkyFootprint | None
    instruments: tuple[str, ...]
    alignment: str
    tracks: dict

    def masks(self, order):
        if self.point is None:
            if self.earth is None:
                return {}
            return {"SVOM_unblocked": self.earth.as_moc(order).complement()}
        model = self.point.masks(self.earth, order=order, alignment=self.alignment,
                                 instruments=self.instruments)
        if "Earth" in model:
            model["SVOM_unblocked"] = model.pop("Earth").complement()
        for key in ("fully_coded", "fully_coded_fov"):
            if key in model:
                model["ECLAIRs_" + key] = model.pop(key)
        return model


def resolve_svom(job, when, requested, directory):
    """Resolve AFST and TLE once per update and snapshot the selected data."""
    names = tuple(n for n in requested if n in ("GRM", "ECLAIRs"))
    info = dict(instruments=list(names), alignment=job.svom_alignment, time_utc=when.utc.isot,
                basis="geometric_model", effective_exposure=None, saa_filter=False)
    notes, supplied = [], {}
    paths = {}
    point = earth = None
    tracks = {}
    if job.offline and job.svom_afst is None:
        notes.append("SVOM: no AFST supplied offline")
    else:
        try:
            point = svom_pointing(when, afst=_input(job.svom_afst, "afst", supplied),
                                  allow_proxy_dns=job.allow_proxy_dns)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            notes.append(f"SVOM AFST unavailable: {exc}")
        else:
            if point is None:
                notes.append("SVOM: no executed AFST interval contains the target time")
    if job.offline and job.svom_tle is None:
        notes.append("SVOM: no TLE supplied offline")
    else:
        try:
            table = nullcontext()
            if job.svom_iers is not None:
                path = Path(job.svom_iers).expanduser().resolve()
                info["iers_sha256"] = sha256_file(path)
                supplied["iers"] = {"path": str(path), "sha256": info["iers_sha256"]}
                table = iers.earth_orientation_table.set(iers.IERS_A.open(str(path)))
            with table:
                earth = svom_earth(when, tle=_input(job.svom_tle, "tle", supplied),
                                   allow_proxy_dns=job.allow_proxy_dns)
                if earth is not None:
                    tracks = svom_ground_track(earth)
        except (OSError, ValueError, TypeError, KeyError, ImportError) as exc:
            product = "ground track" if earth is not None else "orbit"
            notes.append(f"SVOM {product} unavailable: {exc}")
        else:
            if earth is None:
                notes.append("SVOM: no TLE within 24 h of the target time")
    if point is not None:
        info.update(obs_id=point.obs_id, start_utc=point.start.utc.isot, stop_utc=point.stop.utc.isot,
                    boresight_deg=_direction(point.boresight), roll_deg=point.roll.to_value(u.deg),
                    afst_source=point.source)
        # Normalized, directly replayable input. Do not fingerprint unrelated daily records.
        paths["svom-afst.json"] = directory / "svom-afst.json"
        write_json(paths["svom-afst.json"], {"rows": [dict(
            zx_start_date=info["start_utc"], zx_end_date=info["stop_utc"], obs_id_number=point.obs_id,
            ra=info["boresight_deg"][0], dec=info["boresight_deg"][1], roll=info["roll_deg"],
        )]})
        if "GRM" in names:
            centers = point.grm_centers(alignment=job.svom_alignment)
            info.update(grm_axes_deg={k: _direction(c) for k, c in centers.items()}, grm_half_angle_deg=GRM_RADIUS.to_value(u.deg))
        if "ECLAIRs" in names:
            info.update(eclairs_width_deg=ECLAIRS_WIDTH.to_value(u.deg),
                        fully_coded_width_deg=ECLAIRS_FULLY_CODED_WIDTH.to_value(u.deg))
    if earth is not None:
        paths["svom-tle.json"] = directory / "svom-tle.json"
        write_json(paths["svom-tle.json"], {"data": [earth.metadata["tle"]]})
        # Include the propagated limb so changes in Earth orientation invalidate cached results.
        info["earth"] = dict(earth.metadata, source=earth.source, center_deg=_direction(earth.center),
                             vertices_sha256=_fingerprint(earth.to_dict()["vertices"]))
    info["status"] = "no_pointing" if not point else "no_orbit" if not earth else "modeled"
    info["warnings"] = notes
    paths["svom.json"] = directory / "svom.json"
    write_json(paths["svom.json"], info)
    if supplied:
        info["supplied"] = supplied
    return Snapshot(point, earth, names, job.svom_alignment, tracks), info, paths


def integrate_svom(ctx, names, config):
    """Use the already accepted GBM/WXT masks at their actual stored precision."""
    snapshot = ctx.svom
    fixed = {k: ctx.masks[k] for k in ("GBM", "WXT") if k in names and k in ctx.masks}
    pairs = {key: group for key, group in intersections(names) if set(group).intersection(snapshot.instruments)}
    for key in (*snapshot.instruments, *pairs):
        ctx.probabilities[key] = None

    def regions(order):
        model = snapshot.masks(order)
        all_masks = {**fixed, **model}
        for key, group in pairs.items():
            if all(n in all_masks for n in group):
                model[key] = all_masks[group[0]].intersection(*(all_masks[n] for n in group[1:]))
        return model

    masks, sums = refined_probabilities(
        ctx.skymap, regions, order_start=config.moc_order, order_max=config.max_moc_order,
        tolerance=config.probability_tolerance, stop_on_convergence=False,
    )
    duplicate = (masks.keys() | pairs.keys() | set(snapshot.instruments)) & ctx.masks.keys()
    if duplicate:
        raise ValueError(f"conflicting manual and automatic SVOM fields: {sorted(duplicate)}")
    ctx.masks.update(masks)
    ctx.probabilities.update({k: v.value for k, v in sums.items()})
    ctx.moc_refinement.update({k: v.to_dict() for k, v in sums.items()})
    info = ctx.provenance["svom"]
    info["fixed_moc_orders"] = {k: int(mask.max_order) for k, mask in fixed.items()}
    info["model_keys"] = list(dict.fromkeys((*snapshot.instruments, *pairs, *sums)))


def display_fields(info, masks):
    """Plot the recorded axes and integrated MOCs, also for archived runs."""
    from astropy.coordinates import SkyCoord
    from mocpy import MOC

    if "boresight_deg" not in info:
        return []
    source = f"{info['afst_source']} / {info['obs_id']}"
    centers = {"SVOM": info["boresight_deg"], **info.get("grm_axes_deg", {})}
    fields = [
        SkyFootprint(name, MOC.new_empty(max_depth=0), kind="display_only", center=SkyCoord(*center, unit="deg"),
                     valid_at=info["time_utc"], source=source, metadata={"kind": "pointing"})
        for name, center in centers.items()
    ]
    for key, title in (("ECLAIRs_fov", "ECLAIRs FoV"), ("ECLAIRs_fully_coded_fov", "Full coding"),
                       ("ECLAIRs", "ECLAIRs visible")):
        if key not in masks or (key == "ECLAIRs" and masks[key] == masks["ECLAIRs_fov"]):
            continue
        fields.append(SkyFootprint(
            title, masks[key], kind="display_only", source=source, valid_at=info["time_utc"],
            metadata=dict(instrument="ECLAIRs", fully_coded="fully_coded" in key, earth_removed=key == "ECLAIRs"),
        ))
    return fields
