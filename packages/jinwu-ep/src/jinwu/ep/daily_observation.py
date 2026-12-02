"""Resolve requested EP observations to local products or staged eptools jobs."""

from __future__ import annotations

import math
from pathlib import Path
import re

from .daily_remote import _observation_job


def _obsids(value, field):
    if not isinstance(value, (list, tuple)) or any(
        not isinstance(item, str) or not re.fullmatch(r"[0-9]{11}", item) for item in value
    ):
        raise ValueError(f"observation.{field} requires quoted 11-digit observation IDs")
    if len(set(value)) != len(value):
        raise ValueError(f"observation.{field} contains a duplicate ID")
    return tuple(value)


def _cmos(value):
    value = str(value).upper().removeprefix("CMOS")
    if not value.isdecimal() or not 1 <= int(value) <= 48:
        raise ValueError("WXT CMOS number must be between 1 and 48")
    return f"CMOS{int(value)}"


def _scan(root, pipeline):
    from jinwu.core.instruments import scan

    try:
        return scan(root, instrument=pipeline)
    except ValueError as exc:
        if not str(exc).startswith("No supported EP data directories found under "):
            raise
        return None


def _header_obsid(header):
    return str(header.get("OBS_ID", "")).strip()


def _wxt_pointings(root, obsids, detectors):
    catalog = _scan(root, "wxt")
    selected = []
    for obsid in obsids:
        candidates = [
            item for item in catalog.manifests
            if item.obsid == obsid and item.detector
            and (obsid not in detectors or _cmos(item.detector) == detectors[obsid])
            and _usable_pointing(item)
        ] if catalog else []
        if len(candidates) > 1:
            labels = ", ".join(f"{item.detector} at {item.root}" for item in candidates)
            raise ValueError(f"Multiple local WXT products for {obsid}: {labels}. Select one root/CMOS.")
        if candidates:
            match = candidates[0]
            selected.append({"root": match.root, "obsid": obsid, "detector": match.detector})
    return selected


def _usable_pointing(manifest):
    event_files = [file for file in manifest.files if file.path.suffix.lower() == ".evt"]
    pointing = [file for file in event_files if file.path.name.lower().endswith(("po_cl.evt", "po_uf.evt"))]
    if not pointing and any(file.path.name.lower().endswith("sl_uf.evt") for file in event_files):
        return False

    def matches(file):
        return (
            _header_obsid(file.header) == manifest.obsid
            and str(file.header.get("INSTRUME", "")).upper() == "WXT"
            and str(file.header.get("DETNAM", "")).upper() == manifest.detector.upper()
        )

    if any(bundle.ready and all(matches(file) for file in (bundle.source_pha, bundle.background_pha))
           for bundle in manifest.bundles):
        return True
    return bool(pointing) and all(matches(file) for file in pointing) and all(
        any(file.role == role for file in manifest.files) for role in ("arf", "rmf")
    )


def _same_coordinates(record, target):
    if not record or any(record.get(key) in (None, "") for key in ("ra", "dec")):
        return False
    ra_delta = (float(record["ra"]) - float(target["ra_deg"]) + 180.0) % 360.0 - 180.0
    return abs(ra_delta) <= 1e-6 and math.isclose(
        float(record["dec"]), float(target["dec_deg"]), abs_tol=1e-6, rel_tol=0,
    )


def _larry(root, target, obsids, detectors, *, infer_target, declared=()):
    from astropy.io import fits
    import csv

    matches = []
    for metadata in sorted(root.rglob("results.csv")):
        if ".observation" in metadata.relative_to(root).parts:
            continue
        case = metadata.parent.parent
        if not (case / "spec_new").is_dir() or not (case / "lc_data_new").is_dir():
            continue
        with metadata.open(encoding="utf-8-sig", newline="") as stream:
            for row in csv.DictReader(stream):
                name = row.get("") or row.get("target") or row.get("name")
                if not name or (not infer_target and name != target["name"]):
                    continue
                if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._+-]*", name):
                    continue
                spectra = case / "spec_new" / name
                headers = [fits.getheader(path, "SPECTRUM") for path in sorted(spectra.glob("*/src*.pha"))]
                wxt = [hdr for hdr in headers if str(hdr.get("INSTRUME", "")).upper() == "WXT"]
                observed = {_header_obsid(hdr) for hdr in wxt}
                if not observed or not observed <= set(obsids) or not set(obsids) <= observed | set(declared):
                    continue
                if not _same_coordinates(row, target):
                    raise ValueError(f"Larry results for {name} in {metadata} use RA={row.get('ra')}°, "
                                     f"Dec={row.get('dec')}°. Input uses RA={target['ra_deg']}°, "
                                     f"Dec={target['dec_deg']}°. Use the extraction coordinates to reuse these products.")
                if not declared and any(
                    _header_obsid(hdr) in detectors and
                    str(hdr.get("DETNAM", "")).upper() != detectors[_header_obsid(hdr)]
                    for hdr in wxt
                ):
                    continue
                matches.append((case, name))
    if len(matches) > 1:
        raise ValueError(f"Multiple matching Larry WXT archives: {[str(case) for case, _ in matches]}")
    return matches[0] if matches else (None, None)



def _local_larry(root, target, obsids, detectors, *, infer_target):
    from .daily_products import _bundle

    if root.is_dir():
        provenance = root / "artifacts" / "provenance" / "request.json"
        declared = ()
        if provenance.is_file():
            import json
            from .daily_remote import _verify_source

            request = json.loads(provenance.read_text(encoding="utf-8"))
            if request.get("pipeline") == "wxt":
                source = request["source"]
                verified_target = {**target, "name": source["name"]} if infer_target else target
                declared = _verify_source(source, verified_target, "wxt", obsids, detectors)
        case, name = _larry(root, target, obsids, detectors, infer_target=infer_target, declared=declared)
        if case:
            return case, name
        archives = sorted(root.glob("*.zip"))
    else:
        archives = (root,)
    matches = []
    for archive in archives:
        with _bundle(archive) as extracted:
            case, name = _larry(extracted, target, obsids, detectors, infer_target=infer_target)
        if case:
            matches.append((archive, name))
    if len(matches) > 1:
        raise ValueError(f"Multiple matching Larry WXT ZIPs in {root}")
    return matches[0] if matches else (None, None)

def _fxt_products(root, obsids):
    catalog = _scan(root, "fxt")
    selected = {}
    for bundle in catalog.bundles if catalog else ():
        if not bundle.ready or bundle.obsid not in obsids:
            continue
        for product in (bundle.source_pha, bundle.background_pha):
            header = product.header
            if (_header_obsid(header) != bundle.obsid or str(header.get("INSTRUME", "")).upper() != "FXT"
                    or str(header.get("DETNAM", "")).upper() != bundle.module):
                raise ValueError(f"FXT PHA header does not match {bundle.obsid}/{bundle.module}: {product.path}")
        key = (bundle.obsid, bundle.module)
        if key in selected:
            raise ValueError(f"Multiple FXT product versions for {bundle.obsid}/{bundle.module} in {root}")
        selected[key] = bundle.source_pha.path.parent
    return selected


_RUNNER_FXT_SOURCE = re.compile(
    r"(?P<prefix>fxt_(?P<module>[ab])_(?P<obsid>[0-9]{11})_(?:ff|pw|tm)_0[123]_(?:po|sl))"
    r"_src_(?P<version>[a-z0-9]+)\.pha", re.IGNORECASE,
)


def _runner_fxt_products(root, obsids, output):
    """Alias runner l22 file names in a private tree for the existing FXT scanner."""
    sources = {}
    for source in sorted(root.rglob("fxt_*_src_*.pha")):
        match = _RUNNER_FXT_SOURCE.fullmatch(source.name)
        if not match or match["obsid"] not in obsids:
            continue
        key = (match["obsid"], f"FXT{match['module'].upper()}")
        if key in sources:
            raise ValueError(f"Multiple runner FXT product versions for {key[0]}/{key[1]} in {root}")
        sources[key] = (source, match)
    if not sources:
        return None
    for (obsid, module), (source, match) in sources.items():
        prefix, version = match["prefix"], match["version"]
        directory = output / f"ep{obsid}_{module}_{version}_s1"
        names = {
            f"{prefix}_src_{version}.{ext}": f"{prefix}_src_1_{version}.{ext}"
            for ext in ("pha", "arf", "rmf")
        }
        names[f"{prefix}_bkg_{version}.pha"] = f"{prefix}_bkg_1_{version}.pha"
        for region in ("src", "bkg"):
            event = f"{prefix}_cl_{region}_{version}.fits"
            if (source.parent / event).is_file():
                names[event] = f"{prefix}_{region}_1_cl_{version}.fits"
        for original, alias in names.items():
            actual = (source.parent / original).resolve(strict=True)
            if not actual.is_relative_to(root.resolve()):
                raise ValueError(f"Runner FXT product is outside {root}: {actual}")
            directory.mkdir(parents=True, exist_ok=True)
            link = directory / alias
            try:
                link.symlink_to(actual)
            except FileExistsError:
                if not link.is_symlink() or link.resolve() != actual:
                    raise ValueError(f"Existing FXT input alias points to different data: {link}")
    return output


def prepare_observation(config, target, base, output, *, submit_missing=False, wait=False,
                        ssh_password=False, resume=False):
    """Resolve quoted EP observation IDs into the normal daily analysis inputs.

    Job state is always reused from the selected output. The resume parameter
    controls the downstream daily command workspace.
    """
    from .observation import _path
    from jinwu.core.products import write_json

    observation = config["observation"]
    allowed = {"data_root", "wxt_obsids", "fxt_obsids", "wxt_cmos", "jobs", "infer_target",
               "galactic_nh_1e22", "group_min", "flux_bin_seconds", "wxt_data_root", "fxt_data_root"}
    if unknown := set(observation) - allowed:
        raise ValueError(f"Unknown observation fields: {', '.join(sorted(unknown))}")
    requests = {kind: _obsids(observation.get(f"{kind}_obsids", []), f"{kind}_obsids")
                for kind in ("wxt", "fxt")}
    if not any(requests.values()) and not (
        "transient" in config and (config.get("wxt_events") or config.get("wxt") or config.get("fxt"))
    ):
        raise ValueError("Set observation.wxt_obsids and/or observation.fxt_obsids")
    if "events" in config or any(requests[kind] and kind in config for kind in requests):
        raise ValueError("Use observation IDs or explicit product inputs for the same instrument")
    jobs = observation.get("jobs", {})
    if any(kind not in requests or not requests[kind] for kind in jobs):
        raise ValueError("An attached job requires observation IDs for its pipeline")
    detectors = {obsid: _cmos(value) for obsid, value in observation.get("wxt_cmos", {}).items()}
    if set(detectors) - set(requests["wxt"]):
        raise ValueError("observation.wxt_cmos keys must be requested WXT observation IDs")
    output = Path(output)
    state_root = output / ".observation"
    infer_target = observation.get("infer_target", False)
    resolved = dict(config)
    resolved_target = dict(target)
    pending, paths, fxt_dirs = [], {}, ()
    larry = None

    for kind, obsids in requests.items():
        if not obsids:
            continue
        value = observation.get(f"{kind}_data_root", observation.get("data_root"))
        root = _path(value, base) if value is not None else None
        if root is not None and not root.is_dir() and not (root.is_file() and root.suffix.lower() == ".zip"):
            raise FileNotFoundError(f"Expected an observation data directory or Larry ZIP: {root}")
        attached = jobs.get(kind)
        persisted = (state_root / f"{kind}.json").is_file()
        products_root = root
        downloaded = False
        uses_remote = attached is not None or persisted
        if not uses_remote and root is not None:
            if kind == "wxt":
                larry, name = _local_larry(root, target, obsids, detectors, infer_target=infer_target)
                found = _wxt_pointings(root, obsids, detectors) if not larry and root.is_dir() else []
                missing = () if larry else tuple(obsid for obsid in obsids
                                                 if obsid not in {item["obsid"] for item in found})
            elif root.is_dir():
                local_fxt = _fxt_products(root, obsids)
                if not local_fxt:
                    fallback = root / "artifacts" / "data" / "l22"
                    l22 = fallback if fallback.is_dir() else root
                    staged = _runner_fxt_products(l22, obsids, state_root / "fxt_inputs")
                    if staged:
                        products_root = staged
                        local_fxt = _fxt_products(staged, obsids)
                missing = tuple(obsid for obsid in obsids if not any(key[0] == obsid for key in local_fxt))
            else:
                missing = obsids
        else:
            missing = obsids
        if uses_remote or (missing and submit_missing):
            if missing != obsids and not uses_remote:
                raise ValueError(f"{kind.upper()} local products cover only part of the requested IDs. "
                                 "Use a complete archive or attach a job covering the full selection.")
            result, status, declared = _observation_job(
                config, resolved_target, state_root, kind, obsids, detectors, job_id=attached,
                submit_missing=submit_missing, wait=wait, ssh_password=ssh_password,
            )
            if status:
                pending.append(status)
                continue
            downloaded = True
            if kind == "wxt":
                products_root = result / "artifacts" / "results"
                larry, name = _larry(products_root, resolved_target, obsids, detectors,
                                     infer_target=False, declared=declared)
                if not larry:
                    raise ValueError(f"No matching Larry WXT case for {', '.join(obsids)} in {result}")
            else:
                l22 = result / "artifacts" / "data" / "l22"
                products_root = _runner_fxt_products(l22, obsids, result / "fxt_inputs") or l22
                local_fxt = _fxt_products(products_root, obsids) if products_root.is_dir() else {}
                missing = tuple(obsid for obsid in obsids if not any(key[0] == obsid for key in local_fxt))
        if missing and (kind != "wxt" or not downloaded):
            if downloaded:
                raise ValueError(f"Downloaded FXT products do not cover requested OBS_IDs: {', '.join(missing)}")
            pending.append({"pipeline": kind, "state": "missing_local_products", "obsids": list(missing),
                            "message": "Set the data root or job UUID, or explicitly allow remote submission."})
            continue
        if kind == "wxt":
            if larry:
                resolved_target["name"] = name
                paths["larry"] = str(larry)
            else:
                resolved["wxt"] = found
                paths["wxt"] = [str(item["root"]) for item in found]
        else:
            resolved["fxt"] = {"root": products_root, "obsids": obsids}
            fxt_dirs = tuple(sorted(set(local_fxt.values())))
            paths["fxt"] = [str(item) for item in fxt_dirs]
    write_json(state_root / "inputs.json", {"requested": requests, "target": resolved_target,
                                           "products": paths, "pending": pending})
    resolved["target"] = resolved_target
    return {"config": resolved, "target": resolved_target, "larry": larry,
            "fxt_products": fxt_dirs, "pending": tuple(pending)}
