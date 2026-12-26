"""Reuse verified instrument products between revisions of one EPTA target."""

from __future__ import annotations

import copy
from dataclasses import asdict, replace
from hashlib import sha256
import json
import os
from pathlib import Path

from jinwu.utils.provenance import jsonable, safe_filename_token, sha256_file, write_json
from jinwu.workflows.pipeline import module_source_path
from jinwu.workflows.products import collect_runtime_environment

from ..daily_state import run_product_stage
from ..fxt import FXTResult
from ..fit_cache import candidate_fitter, prepared_spectrum
from ..wxt.observation import discover_wxt_files


def _signature(settings):
    return sha256(json.dumps(jsonable(settings, stringify_unknown=True), sort_keys=True).encode()).hexdigest()[:24]


def cache_wxt(pipeline, cache_root):
    """Set immutable analysis paths while keeping redshift-independent WXT stages shared."""
    if cache_root.is_relative_to(pipeline.input.resolved_root()):
        raise ValueError("WXT cache must be outside the input product directory")
    files = discover_wxt_files(pipeline.input, config=pipeline.config, catalog=pipeline._catalog)
    pipeline._catalog_files = files
    reduced = [stage for stage in pipeline.stages if stage.name not in {"fit", "fluxcurve", "report", "hardness"}]
    analysis = [stage for stage in pipeline.stages if stage not in reduced]
    dep_files = set()
    for stage in reduced:
        dep_files.update(pipeline.stage_input_dependencies(stage))
    dep_files.update(p for p in asdict(files).values() if isinstance(p, Path))
    shared_hash, _ = pipeline.implementation_hashes()
    env = collect_runtime_environment()
    workspace = cache_root / "wxt" / safe_filename_token(f"{files.obsid}-{files.detector}-{files.source_id}") / _signature({
        "input": replace(pipeline.input, output_root=None, redshift=0.0),
        "config": {stage.name: pipeline.stage_config_dependencies(stage) for stage in reduced},
        "files": {str(p): sha256_file(p) for p in sorted(dep_files)},
        "implementation": shared_hash,
        "code": {stage.name: pipeline._stage_code_fingerprint(stage) for stage in reduced},
        "extractor": getattr(pipeline.extractor, "__qualname__", None),
        "nhtot_query": getattr(pipeline.nhtot_query, "__qualname__", None),
        "environment": env,
    })
    pipeline.workspace = workspace
    pipeline.input = replace(pipeline.input, output_root=workspace)
    pipeline.config.execution = replace(pipeline.config.execution, workspace=workspace)
    pipeline._manifest_dir = workspace / ".pipeline"
    # Each downstream revision inherits the earlier science products. Editing
    # a renderer must not allocate a fresh fit or overwrite a previous report.
    parent = workspace / "analysis"
    for stage in analysis:
        version = _signature({
            "stage": stage.name,
            "config": pipeline.stage_config_dependencies(stage),
            "code": pipeline._stage_code_fingerprint(stage),
        })
        if stage.name == "hardness":
            pipeline.presentation_workspaces[stage.name] = workspace / "hardness" / version
            continue
        if stage.name == "report" and "hardness" in pipeline.presentation_workspaces:
            version = _signature((version, pipeline.presentation_workspaces["hardness"].name))
        parent = parent / version
        if stage.name == "fit":
            pipeline.analysis_workspace = parent
        else:
            pipeline.presentation_workspaces[stage.name] = parent


def _read_fxt_stage(wrapper):
    report = Path(json.loads(wrapper.read_text())["report"])
    result = json.loads(report.read_text())["result"]
    result["workspace"] = Path(result["workspace"])
    if result["count_band_keV"] is not None:
        result["count_band_keV"] = tuple(result["count_band_keV"])
    for epoch in result["epoch_results"]:
        if "spectra" in epoch:
            epoch["spectra"] = [prepared_spectrum(row) for row in epoch["spectra"]]
    return FXTResult(**result)


def _fxt_paths(spectrum):
    return {Path(path).resolve() for key in ("source_pha", "grouped_pha", "background_pha", "rmf", "arf", "rsp")
            if (path := getattr(spectrum, key, None)) is not None}


def _fxt_observation(pipeline, catalog, obsid):
    """Select one independent FXT epoch and its exact inputs from the full selection."""
    original = pipeline.input
    child = copy.copy(pipeline)
    child.input = replace(
        original, obsids=(obsid,), spectra=tuple(spec for spec in original.spectra if spec.obsid == obsid),
        nondetection_obsids=(obsid,) if obsid in original.nondetection_obsids else (),
        intervals={key: value for key, value in original.intervals.items() if key == obsid},
        **{key: {k: v for k, v in getattr(original, key).items() if k.startswith(f"{obsid}:")}
           for key in ("event_files", "source_regions", "background_regions")},
    )
    files = {path for spectrum in child.input.spectra for path in _fxt_paths(spectrum)}
    if catalog is not None:
        child._catalog = child._select_catalog(catalog)
        files = {item.path.resolve() for bundle in child._catalog.bundles
                 for role in ("source_pha", "background_pha", "arf", "rmf", "rsp", "rsp2")
                 if (item := getattr(bundle, role, None)) is not None}
        timing = bool(child.input.intervals or child.input.segment_seconds is not None)
        files.update(item.path.resolve() for manifest in child._catalog.manifests for item in manifest.files
                     if (item.obsid or manifest.obsid) in {None, obsid} and
                     (item.role in {"source_lightcurve", "background_lightcurve"} or
                      timing and item.role == "cleaned_event"))
    for key in ("event_files", "source_regions", "background_regions"):
        files.update(Path(path).resolve() for path in getattr(child.input, key).values())
    return child, files


def run_fxt_epochs(pipeline, cache_root):
    """Run each FXT observation separately, caching reduction and fitting independently."""
    from jinwu.instruments import ep, base, config
    from jinwu.integrations import xselect, heasoft, heasoft_grouping
    from jinwu.integrations.xspec import fit as integration_fit
    from jinwu.spectral import fit, spectrum_prep, upperlimit
    from jinwu.workflows import flux, joint_gti, products

    output = pipeline.input.resolved_output_root()
    root = pipeline.input.resolved_root()
    if output.is_relative_to(root) or cache_root.resolve().is_relative_to(root):
        raise ValueError("FXT analysis and cache must be outside the input product directory")
    catalog = None if pipeline.input.spectra else pipeline._catalog_for_run()
    obsids = {spec.obsid for spec in pipeline.input.spectra} if catalog is None else {
        bundle.obsid for bundle in catalog.bundles if bundle.source_pha is not None}
    requested = set(pipeline.input.obsids)
    if requested:
        if requested - obsids:
            raise ValueError(f"No FXT spectrum for requested observations: {sorted(requested - obsids)}")
        obsids = requested
    if None in obsids:
        raise ValueError("FXT spectrum requires an observation ID")
    unknown = set(pipeline.input.intervals).union(pipeline.input.nondetection_obsids) - obsids
    if unknown:
        raise ValueError(f"Requested FXT observations have no spectra: {sorted(unknown)}")

    standard_code = tuple(map(module_source_path, (type(pipeline), ep, base, config, xselect,
                                                    heasoft, heasoft_grouping, spectrum_prep, products, joint_gti)))
    fit_code = (*standard_code, *map(module_source_path, (fit, integration_fit, upperlimit, candidate_fitter, flux)))
    aggregate = FXTResult(output, "missing_inputs", count_band_keV=pipeline.fit_band)
    epoch_reports = {}
    for obsid in sorted(obsids):
        child, files = _fxt_observation(pipeline, catalog, obsid)
        epoch_dir = cache_root / "fxt" / safe_filename_token(obsid)
        epoch_dir.mkdir(parents=True, exist_ok=True)
        source = child.input
        reduction_settings = {
            "input": replace(source, root=Path("."), output_root=None, redshift=0.0, nondetection_obsids=()),
            "spectrum": child.config.spectrum, "count_band_keV": child.fit_band,
            "formats": child.curve_plot_formats, "command_timeout": child.config.execution.command_timeout_s,
            "xselect_env_sha256": _signature(child.xselect_env),
        }
        if mdb := child.xselect_env.get("XSELECT_MDB", os.environ.get("XSELECT_MDB")):
            files.add(Path(mdb).resolve())

        def standard_operation(destination):
            child.input = replace(source, output_root=destination)
            result = child.standard_products()
            write_json(destination / "cache.json", {"status": result.status, "report": result.products["report"]})

        std_stage = run_product_stage(
            epoch_dir / "standard", inputs=sorted(files), code=standard_code,
            settings=reduction_settings, report_name="cache.json", operation=standard_operation,
        )
        standard = _read_fxt_stage(std_stage)
        fit_settings = {
            "redshift": source.redshift, "nh_1e22": child.galactic_nh, "candidate_keys": child.candidates,
            "selection_metric": child.metric, "flux_band_keV": child.flux_band, "fit_options": child.fit_options,
            "upper_limit": child.config.upper_limit, "upper_limit_shape": child.ul_shape,
            "upper_limit_sigma": child.ul_sigma, "nondetection": bool(source.nondetection_obsids),
        }

        def fit_operation(destination):
            child.input = replace(source, output_root=destination)
            child.fit_options = {**child.fit_options, "candidate_fitter": candidate_fitter(epoch_dir / "candidate_fits")}
            result = child.run(standard=standard)
            write_json(destination / "cache.json", {"status": result.status, "report": result.products["report"]})

        fit_stage = run_product_stage(
            epoch_dir / "analysis", inputs=[Path(standard.products["report"])], code=fit_code,
            settings=fit_settings, report_name="cache.json", operation=fit_operation,
        )
        result = _read_fxt_stage(fit_stage)
        epoch_reports[obsid] = result.products["report"]
        aggregate.epoch_results.extend(result.epoch_results)
        aggregate.count_rows.extend(result.count_rows)
        aggregate.flux_rows.extend(result.flux_rows)
        aggregate.products.update({key: value for key, value in result.products.items() if key.startswith(f"{obsid}:")})
        aggregate.warnings.extend(result.warnings)
        aggregate.t0_ep_s = result.t0_ep_s
    if aggregate.epoch_results:
        complete = all(epoch["status"] == "completed" for epoch in aggregate.epoch_results)
        aggregate.status = "completed" if complete else "partial" if aggregate.flux_rows else "failed"
    aggregate.warnings = list(dict.fromkeys(aggregate.warnings))
    output.mkdir(parents=True, exist_ok=True)
    pipeline._save_flux_products(aggregate, [pipeline._flux_point(row) for row in aggregate.flux_rows])
    report = output / "fxt_result.json"
    aggregate.products["report"] = str(report)
    write_json(report, {"result": aggregate, "input": pipeline.input, "epoch_reports": epoch_reports,
                        "environment": collect_runtime_environment(), "fit_band_keV": pipeline.fit_band,
                        "flux_band_keV": pipeline.flux_band, "candidate_keys": pipeline.candidates,
                        "galactic_nh_1e22": (aggregate.flux_rows[0].get("galactic_nh_1e22") if aggregate.flux_rows
                                              else pipeline.galactic_nh)})
    return aggregate
