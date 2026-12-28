"""Durable, manually advanced EPTA revisions for a single target."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
from datetime import datetime, timezone
import json
import math
from pathlib import Path

from jinwu.utils.provenance import jsonable, sha256_file, write_json

from ..daily_common import EVENT_INPUT_PATHS, resolve_path
from ..daily_observation import _obsids
from ..daily_state import observation_lock
from .sky import resolve_sky_inputs, reuse_sky_inputs, run_sky

_UNSET = object()


class DutyResult(dict):
    """One saved observation report, with a notebook display method."""

    def plot_flux_density(self):
        """Load the revision's saved PNG as an IPython display object."""
        from IPython.display import Image

        return Image(filename=self["flux_density"]["plot"])

    def plot_lightcurves(self):
        """Display the selected counterpart's survey comparison in a notebook."""
        from IPython.display import Image

        curves = self.get("sky", {}).get("lightcurves", {})
        if not curves.get("plot"):
            raise ValueError("No survey plot available. Check sky.lightcurves and the selected candidate.")
        return Image(filename=curves["plot"])


def _absolute_paths(container, fields):
    for key in fields:
        if container.get(key) is not None:
            container[key] = str(resolve_path(container[key], Path.cwd()))


def _storage_config(config):
    config = deepcopy(config)
    _absolute_paths(config.get("observation", {}), ("data_root", "wxt_data_root", "fxt_data_root"))
    _absolute_paths(config.get("wxt_events", {}), EVENT_INPUT_PATHS)
    if "sky" in config:
        config["sky"] = resolve_sky_inputs(config["sky"], Path.cwd())
    config["target"].pop("output", None)
    return jsonable(config)


def _batch(ids, root, job_id):
    values = [ids] if isinstance(ids, str) else list(ids or ())
    return dict(obsids=sorted(set(_obsids(values, "fxt_obsids"))),
                root=str(resolve_path(root, Path.cwd())) if root is not None else None,
                job_id=job_id)


def _initial_batches(config):
    observation = config["observation"]
    ids = observation.get("fxt_obsids", ())
    if not ids:
        return []
    return [_batch(ids, observation.get("fxt_data_root", observation.get("data_root")),
                   observation.get("jobs", {}).get("fxt"))]


def _missing_fxt_directory(batch):
    root = batch["root"]
    return root is not None and not Path(root).is_dir()


def _validate_fxt_directory(batch):
    if _missing_fxt_directory(batch):
        raise FileNotFoundError(f"Expected an FXT data directory: {batch['root']}")


def _acquisition_target(target):
    return {key: target[key] for key in ("name", "ra_deg", "dec_deg", "trigger_time_utc", "redshift") if key in target}


def _fxt_snapshot(batch):
    """Fingerprint the locally available products for the requested observation IDs."""
    from ..daily_observation import _fxt_products, _RUNNER_FXT_SOURCE

    if batch["root"] is None:
        return {}
    root = Path(batch["root"])
    if not root.is_dir():
        return {}
    directories = set(_fxt_products(root, batch["obsids"]).values())
    directories.update(
        path.parent for path in root.rglob("fxt_*_src_*.pha")
        if (match := _RUNNER_FXT_SOURCE.fullmatch(path.name)) and match["obsid"] in batch["obsids"]
    )
    suffixes = {".pha", ".arf", ".rmf", ".fits", ".evt", ".reg", ".lc"}
    return {str(path): sha256_file(path) for directory in sorted(directories) for path in sorted(directory.iterdir())
            if path.is_file() and path.suffix.lower() in suffixes
            and any(obsid in path.name for obsid in batch["obsids"])}


class DutyTimeline:
    """Persist explicit input updates while keeping previous reports addressable."""

    def __init__(self, pipeline, root):
        self.pipeline = pipeline
        self.root = Path(root).expanduser().resolve()
        self.state_path = self.root / ".epta" / "timeline.json"

    def read(self):
        return json.loads(self.state_path.read_text(encoding="utf-8"))

    def report(self, entry):
        path = self.root / entry["directory"] / "observation_result.json"
        if path.is_file():
            return DutyResult(json.loads(path.read_text(encoding="utf-8")))
        if entry["status"] == "completed":
            raise FileNotFoundError(f"Completed EPTA revision {entry['revision']} is missing its report: {path}")
        return DutyResult(revision=entry["revision"], status=entry["status"], report=None)

    def history(self):
        if not self.state_path.is_file():
            return []
        return [{key: entry.get(key) for key in ("revision", "time_utc", "status", "changes", "report")}
                for entry in self.read()["revisions"]]

    @property
    def latest(self):
        if not self.state_path.is_file():
            return None
        entries = self.read()["revisions"]
        return next((self.report(entry) for entry in reversed(entries) if entry["status"] == "completed"), None)

    def start(self, config, *, resume, **runtime):
        config = _storage_config(config)
        with observation_lock(self.state_path.parent):
            if self.state_path.exists():
                state = self.read()
                first = state["revisions"][0]
                if config != first["config"]:
                    raise ValueError("This workspace is already assigned to a different initial request")
                if resume:
                    return self._resume(state, runtime)
                if first["status"] == "completed" or len(state["revisions"]) > 1:
                    return self.report(first)
                return self._execute(state, first, runtime)
            state = {"version": 1, "revisions": []}
            batches = _initial_batches(config)
            for batch in batches:
                _validate_fxt_directory(batch)
            entry = self._append(state, config, batches, {}, config.get("_optical", []), None)
            return self._execute(state, entry, runtime)

    def _resume(self, state, runtime):
        entry = state["revisions"][-1]
        if entry["status"] == "completed":
            return self.report(entry)
        if fxt := entry["changes"].get("fxt"):
            fxt["files"] = _fxt_snapshot(fxt)
        return self._execute(state, entry, runtime)

    def update(
        self, *, fxt_obsids=(), fxt_data_root=None, fxt_job_id=None, optical=(),
        counterpart=None, counterpart_source=None, counterpart_id=None, localizations=None, sky=None,
        redshift=_UNSET, redshift_source=None, correct_galactic_extinction=_UNSET,
        extraction_position=None, force_revision=False, cloud=False, wait=True,
        remote_config=None, ssh_password=False,
    ):
        from jinwu.photometry import OpticalObservation

        with observation_lock(self.state_path.parent):
            state = self.read()
            previous = state["revisions"][-1]
            config, batches, records = deepcopy((previous["config"], previous["batches"], previous["optical"]))
            changes = {}
            if sky is not None:
                patch = jsonable(resolve_sky_inputs(sky, Path.cwd()))
                config.setdefault("sky", {}).update(patch)
                changes["sky"] = patch
            if redshift is not _UNSET:
                if redshift is not None and (not math.isfinite(redshift) or redshift < 0):
                    raise ValueError("redshift must be finite and nonnegative")
                if not redshift_source:
                    raise ValueError("Supply the source of the redshift update")
                changes["redshift"] = {"value": redshift, "source": redshift_source}
                config["target"]["redshift"] = redshift
                config["target"]["redshift_source"] = redshift_source
            if extraction_position is not None:
                coord = extraction_position.icrs
                position = {"ra_deg": float(coord.ra.deg), "dec_deg": float(coord.dec.deg)}
                changes["extraction_position"] = position
                config["target"].update(position)
            if fxt_obsids:
                batch = _batch(fxt_obsids, fxt_data_root, fxt_job_id)
                _validate_fxt_directory(batch)
                changes["fxt"] = {**batch, "files": _fxt_snapshot(batch)}
                batch["acquisition_target"] = _acquisition_target(config["target"])
                initial_target = _acquisition_target(state["revisions"][0]["config"]["target"])
                if not any({"acquisition_target": initial_target, **saved} == batch for saved in batches):
                    batches.append(batch)
            elif fxt_data_root is not None or fxt_job_id is not None:
                raise ValueError("Supply fxt_obsids with the FXT directory or job ID")
            if counterpart is not None:
                if not counterpart_source:
                    raise ValueError("Supply the source of the optical position")
                coord = counterpart.icrs
                item = {"name": counterpart_id or "Optical candidate", "source": counterpart_source,
                        "ra_deg": float(coord.ra.deg), "dec_deg": float(coord.dec.deg)}
                changes["counterpart"] = item
                config.setdefault("sky", {}).setdefault("counterparts", [])
                others = [row for row in config["sky"]["counterparts"] if row["name"] != item["name"]]
                config["sky"]["counterparts"] = [*others, item]
                config["_active_counterpart"] = item["name"]
            if localizations is not None:
                changes["localizations"] = jsonable(list(localizations))
                config.setdefault("sky", {})["localizations"] = changes["localizations"]
            if isinstance(optical, OpticalObservation):
                optical = [optical]
            if optical:
                changes["optical"] = [item.to_record() for item in optical]
                # An explicit source/time/filter identifies a measurement across revisions.
                by_id = {_photometry_key(record): record for record in records}
                for record in changes["optical"]:
                    by_id[_photometry_key(record)] = record
                records = list(by_id.values())
            if correct_galactic_extinction is not _UNSET:
                if type(correct_galactic_extinction) is not bool:
                    raise TypeError("correct_galactic_extinction must be a boolean")
                changes["correct_galactic_extinction"] = correct_galactic_extinction
                config["_correct_galactic_extinction"] = correct_galactic_extinction
            if not changes:
                raise ValueError("Supply at least one new observation or revision")
            changes = jsonable(changes)
            runtime = dict(cloud=cloud, submit_missing=None, wait=wait, remote_config=remote_config,
                           ssh_password=ssh_password)
            if not force_revision:
                match = next((entry for entry in reversed(state["revisions"]) if entry["changes"] == changes), None)
                if match is not None:
                    if match is previous and match["status"] != "completed":
                        return self._resume(state, runtime)
                    return self.report(match)
            entry = self._append(state, config, batches, changes, records, previous)
            return self._execute(state, entry, runtime)

    def _append(self, state, config, batches, changes, optical, previous):
        revision = len(state["revisions"]) + 1
        directory = "." if revision == 1 else f"revisions/{revision:04d}"
        entry = dict(revision=revision, directory=directory, config=config, batches=batches, changes=changes,
                     optical=optical, status="running", time_utc=datetime.now(timezone.utc).isoformat())
        unchanged_xray = changes.keys() <= {
            "counterpart", "localizations", "sky", "optical", "correct_galactic_extinction",
        }
        if previous and unchanged_xray:
            reusable = previous["status"] == "completed" or (
                previous["status"] == "partial" and changes.keys() == {"sky"}
            )
            if reusable and self.report(previous).get("flux_density"):
                entry["science_revision"] = previous["revision"]
        state["revisions"].append(entry)
        write_json(self.state_path, state)
        return entry

    def _execute(self, state, entry, runtime):
        from ..daily_service import run_config
        from .flux_density import read_xray_rows, save_flux_density
        from jinwu.photometry import OpticalObservation

        output = self.root / entry["directory"]
        options = entry["config"]
        active_counterpart = options.get("_active_counterpart")
        optical = [OpticalObservation.from_record(record) for record in entry["optical"]
                   if active_counterpart is None or record.get("counterpart_id") in {None, active_counterpart}]
        report_path = output / "observation_result.json"
        correct_extinction = options.get("_correct_galactic_extinction", False)
        try:
            if revision := entry.get("science_revision"):
                from ..reporting import _save_briefing, load_ta_report

                parent = state["revisions"][revision - 1]
                saved = self.report(parent)
                if "briefing" not in saved and saved.get("products"):
                    saved = load_ta_report(self.root / parent["directory"] / "observation_result.json")
                report = dict(saved, report=str(report_path))
                evolution = report.get("evolution") or {}
                rows = read_xray_rows(evolution)
                sky, previous_sky = options.get("sky"), parent["config"].get("sky")
                if sky != previous_sky or "sky" in entry["changes"]:
                    inputs = reuse_sky_inputs(sky, previous_sky, report.get("sky", {}))
                    target = dict(report["target"])
                    if not target.get("trigger_time_utc"):
                        target["trigger_time_utc"] = evolution.get("t0_utc")
                    report["sky"] = run_sky(
                        inputs, output / "sky", target=target, xray_rows=rows,
                        online=runtime.get("cloud") is not False, cache=self.root / ".epta" / "cache",
                    )
                    if not evolution and report["sky"].get("counterpart_search"):
                        report["status"] = report["sky"]["status"]
                report["flux_density"] = save_flux_density(
                    output, report["target"], evolution, optical, xray_rows=rows,
                    active_counterpart=active_counterpart, correct_galactic_extinction=correct_extinction,
                )
                _save_briefing(report, output, optical, active_counterpart)
            else:
                duty = dict(root=self.root, batches=entry["batches"],
                            initial_batches=state["revisions"][0]["batches"],
                            initial_target=state["revisions"][0]["config"]["target"])
                report = run_config(options, output=output, source=True, resume=report_path.exists(),
                                    wxt_pipelines=self.pipeline.wxt_pipelines, optical=optical,
                                    duty=duty, correct_galactic_extinction=correct_extinction, **runtime).observation
            if entry["revision"] > 1:
                report["revision"] = entry["revision"]
                report["changes"] = entry["changes"]
            write_json(report_path, report)
            entry.update(status=report["status"], report=str(report_path))
            entry.pop("error", None)
        except Exception as exc:
            entry.update(status="failed", error=f"{type(exc).__name__}: {exc}")
            write_json(self.state_path, state)
            raise
        write_json(self.state_path, state)
        return DutyResult(report)


def _photometry_key(record):
    return tuple(record.get(key) for key in ("source", "time", "telescope", "instrument", "band", "counterpart_id"))


def prepare_duty_observation(config, target, base, output, duty, **acquisition):
    """Acquire each FXT batch separately and combine its verified catalog scopes."""
    import hashlib

    from jinwu.instruments import Catalog
    from ..daily_observation import _scan, prepare_observation

    original_target = duty["initial_target"]
    root = duty["root"]
    observation = dict(config["observation"])
    common = {key: observation[key] for key in ("galactic_nh_1e22", "group_min", "flux_bin_seconds")
              if key in observation}
    wxt = dict(observation)
    wxt.pop("fxt_obsids", None)
    wxt["jobs"] = {kind: job for kind, job in observation.get("jobs", {}).items() if kind == "wxt"}
    local_config = {**config, "observation": wxt}
    if wxt.get("wxt_obsids") or config.get("wxt_events") or config.get("wxt"):
        prepared = prepare_observation(local_config, original_target, base, root, **acquisition)
    else:
        prepared = {"config": local_config, "target": original_target, "pending": (), "larry": None}
    pending = list(prepared["pending"])
    scopes = {}
    # The last successful input for a detector wins. Other detectors in the
    # same observation remain available from earlier acquisition batches.
    for batch in duty["batches"]:
        if _missing_fxt_directory(batch):
            pending.append({"pipeline": "fxt", "state": "missing_local_products", "obsids": batch["obsids"],
                            "message": f"FXT data directory unavailable: {batch['root']}. Supply another directory."})
            continue
        directory = root
        if batch not in duty["initial_batches"]:
            digest = hashlib.sha256(json.dumps(batch, sort_keys=True).encode()).hexdigest()[:20]
            directory = root / ".epta" / "acquisitions" / digest
        fields = {**common, "fxt_obsids": batch["obsids"]}
        if batch["root"] is not None:
            fields["fxt_data_root"] = batch["root"]
        if batch["job_id"] is not None:
            fields["jobs"] = {"fxt": batch["job_id"]}
        acquisition_target = batch.get("acquisition_target", original_target)
        acquired = prepare_observation({**config, "observation": fields}, acquisition_target,
                                       base, directory, allow_partial_fxt=True, **acquisition)
        if values := acquired["config"].get("fxt"):
            catalog = _scan(Path(values["root"]), "fxt")
            for manifest in catalog.manifests:
                for bundle in manifest.bundles:
                    if bundle.obsid in batch["obsids"] and bundle.ready:
                        key = (bundle.obsid, bundle.module)
                        scopes[key] = replace(manifest, bundles=[bundle],
                                              files=[item for item in manifest.files
                                                     if item.obsid in (None, bundle.obsid)
                                                     and (item.module or item.detector) in (None, bundle.module)])
        pending.extend(acquired["pending"])
    resolved = prepared["config"]
    resolved["observation"] = observation
    resolved_target = dict(target, name=prepared["target"]["name"])
    unresolved = []
    resolved_ids = {obsid for obsid, _ in scopes}
    for item in pending:
        if item["pipeline"] == "fxt" and item["state"] == "missing_local_products":
            ids = [obsid for obsid in item["obsids"] if obsid not in resolved_ids]
            if ids:
                unresolved.append(dict(item, obsids=ids))
        else:
            unresolved.append(item)
    result = {"config": resolved, "target": resolved_target, "pending": unresolved, "larry": prepared["larry"]}
    if scopes:
        catalog_root = root / ".epta" / "fxt_catalog"
        catalog_root.mkdir(parents=True, exist_ok=True)
        obsids = sorted({scope[0] for scope in scopes})
        resolved["fxt"] = {"root": catalog_root, "obsids": obsids}
        result["fxt_catalog"] = Catalog(catalog_root, list(scopes.values()))
    return result
