"""Publication policy for immutable GW products. Caller holds the event lock."""

import json
import re
import shutil
from pathlib import Path

from jinwu.utils.provenance import sha256_file, write_json
from jinwu.workflows.pipeline import _fingerprint

from .gracedb import _revision_key
from .instruments import areas_deg2
from .models import CoverageResult, GWEvent, GWRunResult, SkyFootprint, scalar_time


def revision(row):
    return _revision_key(row["notice_created"], row["alert_type"], row.get("notice_version"))


def newer_product(root, event):
    """Short-circuit a stale delivery in update mode under the event lock.

    A pinned historical replay bypasses this check. Only return a complete,
    verified archive matching its own event id, never a partially written run.
    """
    stamp = event.metadata.get("time_created") or event.metadata.get("created")
    entry = _current_entry(root)
    if not entry:
        return None
    if not stamp or not entry.get("notice_created"):
        if event.status == "retracted" or entry["status"] != "retracted":
            return None
    elif (event.metadata.get("sha256") and event.metadata["sha256"] == entry.get("notice_sha256")):
        # Identical JSON from GraceDB and a local copy can use different version labels.
        return None
    elif _revision_key(stamp, event.alert_type, event.notice_version) >= revision(entry):
        return None
    return load_product(root, skipped_older=True)


def _current_entry(root):
    for path in (root / "RETRACTED.json", root / "current.json"):
        try:
            return json.loads(path.read_bytes())
        except FileNotFoundError:
            continue
    return {}


def load_product(root, run_id=None, *, skipped_older=False):
    """Read a sealed current, withdrawn or historical run without calling any providers."""
    entry = _current_entry(root)
    active = entry.get("run_id") if entry.get("status") == "active" else None
    if run_id is None:
        run_id = entry.get("run_id")
        if not run_id:
            raise FileNotFoundError(f"no current or withdrawn GW product under {root}")
    if not re.fullmatch(r"[0-9a-f]{20}(?:-\d+)?", run_id):
        raise ValueError("expected an archived GW run ID")
    folder = root / "runs" / run_id
    if not folder.is_dir():
        raise FileNotFoundError(folder)
    if not sealed(folder):
        raise ValueError(f"GW archive failed validation: {folder}")
    result = json.loads((folder / "coverage.json").read_bytes())
    data = result.pop("event")
    if data["superevent_id"] != root.name or result["provenance"]["run_id"] != run_id:
        raise ValueError("archived GW event or run ID mismatch")
    # Resolve products inside this copy, retaining all original source provenance.
    result["output_paths"] = {k: str(folder / Path(v).name) for k, v in result["output_paths"].items()}
    if data["status"] == "retracted":
        coverages = (CoverageResult("GBM", "not_run", None, reasons=("alert_retracted",)),)
    else:
        from mocpy import MOC

        result["skymap_source"] = data["skymap_source"] = str(folder / "inputs/sky.fits")
        previous = json.loads((folder / ".pipeline/crossmatch.json").read_bytes())["result"]["data"]
        loaded = {}
        coverages = tuple(restore_coverage(row, folder, masks=loaded) for row in previous["coverages"])
        if "area_deg2" not in result:
            # Pre-area archives already saved the actual footprints. No update or new solver required.
            masks = {}
            for key, path in previous["masks"].items():
                if result["probabilities"].get(key) is not None:
                    if path not in loaded:
                        loaded[path] = MOC.from_fits(folder / path)
                    masks[key] = loaded[path]
            result["area_deg2"] = areas_deg2(result["probabilities"], masks)
    event_time = data.pop("event_time_utc")
    if data["alert_type"] == "GWTC" and "catalog" in result["provenance"]:
        # Catalog UTC strings may round away a native strain sample.
        catalog = result["provenance"]["catalog"]
        event_time = catalog.get("trigger_gps", catalog["gps"])
    event = GWEvent(event_time=event_time, **data)
    result.update(event=event, coverages=coverages, reused=True, skipped_older=skipped_older,
                  current_run_id=active, warnings=tuple(result["warnings"]),
                  localizations=tuple(result.get("localizations", ())))
    return GWRunResult(**result)


def _would_lose_data(current, entry):
    """Protect one revision and epoch, including a measured zero-probability result."""
    if (current.get("notice_created") != entry["notice_created"]
            or current.get("display_time_utc") != entry["display_time_utc"]):
        return False
    if (entry["notice_created"] and entry["notice_sha256"] != current.get("notice_sha256")
            and revision(entry) > revision(current)):
        return False
    notice_key = "notice_content" if current.get("notice_content") and entry.get("notice_content") else "notice_sha256"
    for key in ("sky_sha256", notice_key):
        if current.get(key) and current[key] != entry[key]:
            return False
    rank = {"observed": 2, "predicted_30_orbit": 1}
    if current.get("svom_obs_id") and not entry["svom_obs_id"]:
        return True
    previous = current.get("gbm_status")
    if rank.get(previous, 0) > rank.get(entry["gbm_status"], 0):
        return True
    old = current.get("probabilities", {})
    if (current.get("ep_plan_status") == "planned" and entry.get("ep_plan_status") == "unknown"
            and entry["probabilities"].get("WXT") is None and not entry.get("ep_plan_sha256")):
        return True
    if (current.get("saa", {}).get("WXT") is not None and entry.get("saa", {}).get("WXT") is None
            and entry["probabilities"].get("WXT") is None):
        return True
    if any(old.get(k) is not None and entry["probabilities"].get(k) is None
           for k in ("GBM", "WXT", "GRM", "ECLAIRs")):
        return True
    return (current.get("selection") == "latest_public" and entry["selection"] in ("offline_pinned", "local_notice", "pinned")
            and previous == entry["gbm_status"] and old == entry["probabilities"])


def publish(root, report):
    """Append once to history and return (active run id or None, pointer changed)."""
    event = report.event
    info = report.provenance
    entry = dict(superevent_id=event.superevent_id, alert_type=event.alert_type, status=event.status,
                 notice_version=event.notice_version, run_id=info["run_id"],
                 selection=info.get("selection"), notice_sha256=info.get("notice_sha256"),
                 notice_content=info.get("notice_content"), sky_sha256=info.get("sha256"),
                 notice_created=event.metadata.get("time_created") or event.metadata.get("created"),
                 event_time_utc=event.event_time.utc.isot if event.event_time is not None else None,
                 display_time_utc=info["display_time_utc"], gbm_status=report.coverages[0].status,
                 svom_obs_id=info.get("svom", {}).get("obs_id"),
                 saa={name: row["in_saa"] for name, row in info.get("saa", {}).items()},
                 ep_plan_status=info.get("ep_plan", {}).get("status"),
                 ep_plan_sha256=info.get("ep_plan", {}).get("sha256"),
                 coverage_json=report.output_paths["coverage_json"], probabilities=dict(report.probabilities))
    path = root / "runs_history.json"
    history = json.loads(path.read_bytes()) if path.exists() else []
    if not isinstance(history, list):
        raise ValueError("invalid event history")
    if not any(row.get("coverage_json") == entry["coverage_json"] for row in history):
        history.append(entry)
        write_json(path, history)

    pointer, withdrawn = root / "current.json", root / "RETRACTED.json"
    current = json.loads(pointer.read_bytes()) if pointer.is_file() else {}
    unchanged = current.get("run_id"), False
    latest = max((row for row in history if row.get("notice_created")), key=revision, default=None)
    same_notice = latest and entry["notice_sha256"] and latest.get("notice_sha256") == entry["notice_sha256"]
    if latest and not same_notice and (not entry["notice_created"] or revision(entry) < revision(latest)):
        if event.status != "retracted" or entry["notice_created"]:
            return unchanged
    if event.status == "retracted":
        if not current and withdrawn.is_file() and json.loads(withdrawn.read_bytes()) == entry:
            return None, False
        write_json(withdrawn, entry)
        pointer.unlink(missing_ok=True)
        return None, True
    if withdrawn.is_file():
        last = json.loads(withdrawn.read_bytes())
        if not last.get("notice_created") or not entry["notice_created"] or revision(entry) <= revision(last):
            return unchanged
    elif current and (current == entry or _would_lose_data(current, entry)):
        return unchanged
    write_json(pointer, entry)
    withdrawn.unlink(missing_ok=True)
    return entry["run_id"], True


def migrate_flat(workspace, root):
    """Copy only surviving, identifiable legacy products without rewriting the originals."""
    for base in (workspace, root):
        old = base / "coverage.json"
        if not old.is_file():
            continue
        legacy = root / "legacy" / sha256_file(old)[:20]
        if legacy.exists():
            continue
        report = json.loads(old.read_bytes())
        if report.get("event", {}).get("superevent_id") != root.name:
            continue
        legacy.mkdir(parents=True)
        for stem in ("coverage.json", "coverage.ecsv", "sky_map.png", "sky_map.pdf",
                     "gbm_diagnostic.png", "gbm_diagnostic.pdf", "gbm_earth.png", "runs_history.json"):
            if (base / stem).is_file():
                shutil.copy2(base / stem, legacy / stem)
        write_json(legacy / "migration.json", {"source": str(base), "overwritten_versions": "unrecoverable"})


def restore_coverage(row, workspace, *, masks=None):
    """Reopen archived MOCs rather than infer regions from rounded coordinates."""
    import astropy.units as u
    from astropy.coordinates import SkyCoord
    from mocpy import MOC

    if masks is None:
        masks = {}

    def region(data):
        if data is None:
            return None
        center = SkyCoord(data["ra_deg"], data["dec_deg"], unit="deg") if "ra_deg" in data else None
        field_type = SkyFootprint
        if data["kind"] == "wxt_geometry" and "vertices" in data:
            from jinwu.ep.wxt import WXTField

            field_type = WXTField
        path = data["file"]
        if path not in masks:
            masks[path] = MOC.from_fits(workspace / path)
        return field_type(
            data["name"], masks[path], kind=data["kind"], source=data["source"],
            valid_at=data["valid_at_utc"], valid_from=data["valid_from_utc"], valid_to=data["valid_to_utc"],
            center=center, radius=data["radius_deg"] * u.deg if "radius_deg" in data else None,
            vertices=SkyCoord(data["vertices"], unit="deg") if "vertices" in data else None, metadata=data["metadata"],
        )

    return CoverageResult(
        row["instrument"], row["status"], row["probability"], region(row["footprint"]),
        region(row["geometry_footprint"]), region(row["state_footprint"]),
        geometric_probability=row["geometric_probability"], state_probability=row["state_probability"],
        source=row["source"], reasons=tuple(row["reasons"]), metadata=row["metadata"],
        reference_time=scalar_time(row["reference_time_utc"]) if row["reference_time_utc"] else None,
        target_time=scalar_time(row["target_time_utc"]) if row["target_time_utc"] else None,
    )


def sealed(folder):
    """Validate all published bytes before reusing any part of an archive."""
    try:
        sums = json.loads((folder / "checksums.json").read_bytes())
        required = {"coverage.json", "coverage.ecsv", "inputs/sources.json",
                    ".pipeline/gbm_coverage.json", ".pipeline/crossmatch.json", ".pipeline/report.json"}
        if not isinstance(sums, dict) or not required <= sums.keys():
            return False
        for key, value in sums.items():
            path = folder / key
            if (Path(key).is_absolute() or ".." in Path(key).parts
                    or not path.is_file() or sha256_file(path) != value):
                return False
        report = json.loads((folder / "coverage.json").read_bytes())
        products = {Path(p).name for p in report["output_paths"].values()}
        if report["skymap_source"]:
            products.add("inputs/sky.fits")
        products.update(report["provenance"].get("masks", {}).values())
        return products <= sums.keys()
    except (OSError, ValueError, TypeError, KeyError):
        return False


def reusable_geometry(root, identity):
    """Return verified GBM and (if unchanged) joint GBM/layer snapshots.

    Separate the GBM stage from the shared-order refinement with WXT.
    Never load old products just because their event identifier matches.
    """
    pointer = root / "current.json"
    if not pointer.is_file():
        return None, None
    current = json.loads(pointer.read_bytes())
    if not current.get("run_id"):
        return None, None
    folder = root / "runs" / current["run_id"]
    try:
        old = json.loads((folder / "inputs/sources.json").read_bytes())
    except (OSError, ValueError):
        return None, None
    if not isinstance(old, dict) or not {"code", "settings", "files", "versions", "target_gps"} <= old.keys():
        return None, None

    def signatures(data):
        files = data["files"]
        poshist = {k: v for k, v in files.items() if k.startswith("poshist/")}
        settings = {k: v for k, v in data["settings"].items()
                    if k not in ("theme", "formats", "instruments", "gbm_detectors", "ep", "edge")}
        versions = {k: v for k, v in data["versions"].items() if k != "sgp4"}
        code = data["code"]
        gbm = (data["target_gps"], files.get("sky.fits", {}).get("sha256"), poshist,
               data.get("poshist"), settings, versions, code["load_skymap"], code["gbm_coverage"])
        layers = {k: v for k, v in files.items() if k.startswith(("layers", "ep-"))}
        joint = (layers, data.get("ep"), code["crossmatch"])
        return _fingerprint(gbm), _fingerprint(joint)

    old_gbm, old_joint = signatures(old)
    new_gbm, new_joint = signatures(identity)
    if old_gbm != new_gbm or not sealed(folder):
        return None, None
    gbm = folder if identity.get("poshist", {}).get("status") in ("observed", "predicted_30_orbit") else None
    if old_joint != new_joint:
        return gbm, None
    data = json.loads((folder / ".pipeline/crossmatch.json").read_bytes())["result"]["data"]
    return gbm, (folder, data)


def restore_geometry(ctx, previous):
    """Carry over the checked base MOCs, never the old SVOM masks or cross-products."""
    from mocpy import MOC

    folder, data = previous
    excluded = set((data.get("svom") or {}).get("model_keys", ()))
    loaded = {}
    ctx.coverages = [restore_coverage(row, folder, masks=loaded) for row in data["coverages"]]
    ctx.layers = [c.footprint for c in ctx.coverages[1:]]
    ctx.localizations = data["localizations"]
    ctx.probabilities.update({k: v for k, v in data["probabilities"].items() if k not in excluded})
    ctx.moc_refinement.update({k: v for k, v in data["moc_refinement"].items() if k not in excluded})
    for key, file in data["masks"].items():
        if key in excluded or key == "WXT_plan" or key.startswith("GW_"):
            continue
        if file not in loaded:
            loaded[file] = MOC.from_fits(folder / file)
        ctx.masks[key] = loaded[file]
    for warning in data["warnings"]:
        if (warning not in ctx.warnings and not warning.startswith(("SVOM", "WXT plan:", "EP schedule unavailable")) and not any(
                warning.startswith(k + ":") for k in excluded)):
            ctx.warnings.append(warning)
    ctx.provenance["geometry_reused_from"] = folder.name
