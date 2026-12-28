"""Prepare time-matched layers and their exact calibration dependencies."""

import json
from pathlib import Path

from jinwu.utils.provenance import write_json
from jinwu.workflows.pipeline import _fingerprint

from .layers import _wxt_files


def prepare_layers(job, when, directory, root, files, info, warnings, *, automatic, want_wxt):
    layers = []
    if job.layers and job.instruments != ():
        layers.append(Path(job.layers).expanduser().resolve())
    if automatic:
        try:
            from jinwu.ep import WXTDataUnavailable, fetch_wxt_auxiliary
        except ImportError as exc:
            if job.instruments is None:
                raise ImportError("automatic WXT discovery requires jinwu-gw[ep]") from exc
            automatic = False
    if automatic:
        try:
            telemetry = fetch_wxt_auxiliary(
                when, job.ep_cache or root / "ep-cache", archive=job.ep_archive,
                obs_id=job.ep_obs_id, index=job.ep_index,
                offline=job.offline or (job.ep_archive is None and job.ep_cache is not None),
            )
        except (WXTDataUnavailable, ImportError) as exc:
            if isinstance(exc, ImportError) and job.instruments is None:
                raise
            info["ep"] = dict(status="unknown", reason=str(exc))
            warnings.append(f"WXT pointing unavailable: {exc}")
        else:
            calibrated = job.ep_caldb is not None
            info["ep"] = dict(status="observed" if calibrated else "telemetry_only", **telemetry.provenance)
            files["ep-aux.json"] = telemetry.manifest
            if calibrated:
                auto = directory / "ep-layers.json"
                write_json(auto, [telemetry.layer(job.ep_caldb)])
                layers.append(auto)
            else:
                for key in ("attitude", "orbit", "mkf"):
                    files["ep-telemetry/" + key] = getattr(telemetry, key)
                warnings.append("WXT telemetry only: supply ep_caldb for CMOS geometry")
    elif want_wxt and job.ep != "planned" and (job.ep_caldb is not None or not layers):
        reason = ("automatic WXT discovery requires jinwu-gw[ep]" if job.ep_caldb is not None
                  else "WXT requires ep_caldb or an explicit layer")
        info["ep"] = dict(status="unknown", reason=reason)
        warnings.append(reason)
    for path in layers:
        layer_name = "ep-layers.json" if path.parent == directory else "layers.json"
        files[layer_name] = path
        records = json.loads(path.read_bytes())
        if isinstance(records, dict):
            records = records["layers"]
        for i, record in enumerate(records):
            if record.get("kind") == "wxt_attitude":
                if automatic and layer_name == "layers.json":
                    raise ValueError("choose automatic WXT discovery or a manual WXT attitude layer")
                aux, index, selected = _wxt_files(record, path.parent, when)
                files[f"layers/wxt/{i}/caldb.indx"] = index
                files.update({f"layers/wxt/{i}/{key}": src for key, src in aux.items()})
                files.update({f"layers/wxt/{i}/CMOS{n}": src for n, src in selected.items()})
                continue
            for key in ("moc", "moc_path", "path", "skymap", "probability_map", "exposure", "events"):
                if record.get(key):
                    item = (path.parent / record[key]).resolve()
                    files[f"layers/{key}/{item.name}-{_fingerprint(str(item))[:8]}"] = item
    return layers


def prepare_plan(job, when, root, files, info, warnings):
    """Select only the scheduled field at the display time, separately from exposure."""
    from jinwu.time import Time
    from jinwu.utils.provenance import sha256_file

    plan = info["ep_plan"] = {"status": "unknown", "probability": None}
    try:
        from jinwu.ep.wxt.plan import PLAN_URL, fetch_wxt_plan, read_wxt_plan
    except ImportError as exc:
        if job.ep_plan is not None or job.ep == "planned":
            raise ImportError("WXT plans require jinwu-ep[sky] from the same build") from exc
        plan["reason"] = "WXT plans require jinwu-ep[sky] from the same build"
        warnings.append(plan["reason"])
        return None
    if job.ep_plan is not None:
        path = Path(job.ep_plan).expanduser().resolve(strict=True)
    elif job.offline:
        plan["reason"] = "no local plan supplied offline"
        return None
    elif abs((when - Time.now()).sec) > 86400:
        plan["reason"] = "outside the rolling schedule window"
        return None
    else:
        try:
            path = fetch_wxt_plan(Path(job.ep_cache or root / "ep-cache") / "plans")
        except (OSError, ValueError) as exc:
            plan["reason"] = f"EP schedule unavailable ({type(exc).__name__})"
            warnings.append(plan["reason"])
            return None
    fields = read_wxt_plan(path, at=when)
    files["wxt-plan.json"] = path
    plan.update(sha256=sha256_file(path), source=str(path))
    if job.ep_plan is None:
        source = json.loads(path.with_suffix(".source.json").read_bytes())
        plan.update(source=PLAN_URL, downloaded_at=source["downloaded_at"])
    if len(fields) != 1:
        plan["reason"] = "no matching interval" if not fields else "ambiguous schedule"
        warnings.append("WXT plan: " + plan["reason"])
        return None
    field = fields[0]
    plan.update(status="planned", start_utc=field.valid_from.utc.isot, end_utc=field.valid_to.utc.isot,
                order=field.metadata["native_moc_order"], pixels=field.metadata["pixels"])
    return field
