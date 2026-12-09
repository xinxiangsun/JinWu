"""Configure and orchestrate EP analysis for Python and the command line."""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import TYPE_CHECKING, Any, Mapping

from .daily_common import EVENT_INPUT_PATHS, load_event_config, resolve_path
from .remote_config import RemoteConfigInput

__all__ = ['DailyRun', 'run_config']

if TYPE_CHECKING:
    from .ta_prepared import TAResult


@dataclass(frozen=True)
class DailyRun:
    """Result of dispatching an event configuration to a daily workflow."""

    exit_code: int
    observation: dict[str, Any] | None = None
    prepared: TAResult | None = None


def run_config(
    config: Mapping[str, Any] | str | Path,
    *,
    output: str | Path | None = None,
    resume: bool = False,
    cloud: bool | None = None,
    submit_missing: bool | None = None,
    wait: bool = True,
    ssh_password: bool = False,
    remote_config: RemoteConfigInput | None = None,
    source: bool = False,
    wxt_pipelines=None,
) -> DailyRun:
    """Dispatch an EP configuration to source, event, or prepared-product analysis.

    Relative paths resolve from the JSON or TOML file directory or from the
    current working directory for a mapping. Source mode also writes the common evolution
    products. Use cloud=True to submit missing products via eptools, or
    cloud=False to stay local. The observation.cloud setting is a default.
    Pass machine-specific SSH profiles and job roots separately in remote_config.
    """
    if isinstance(config, Mapping):
        base = Path.cwd()
        config = dict(config)
    else:
        path = Path(config).expanduser().resolve()
        base = path.parent
        config = load_event_config(path)
    target = dict(config.get("target", {}))
    configured_output = target.pop("output", None)
    if output is not None:
        output = Path(output).expanduser().resolve()
    elif configured_output is not None:
        output = resolve_path(configured_output, base)
    else:
        raise ValueError("Set [target].output or pass --output")

    configured_cloud = config.get("observation", {}).get("cloud")
    if any(value is not None and type(value) is not bool for value in (cloud, configured_cloud)):
        raise ValueError("cloud must be a boolean")
    if cloud is not None and submit_missing is not None and cloud != submit_missing:
        raise ValueError("cloud and submit_missing have conflicting values")
    if cloud is None and submit_missing is None:
        cloud = configured_cloud
    submit_missing = cloud if cloud is not None else bool(submit_missing)
    acquisition = dict(submit_missing=submit_missing, local_only=cloud is False,
                       wait=wait, ssh_password=ssh_password, remote_config=remote_config,
                       resume=resume, wxt_pipelines=wxt_pipelines)
    if source or "transient" in config or "wxt_events" in config:
        report = _run_source(config, target, base, output, **acquisition)
        return DailyRun(int(report["status"] != "completed"), observation=report)
    if "observation" in config:
        report = _run_observation(config, target, base, output, **acquisition)
        return DailyRun(int(report["status"] != "completed"), observation=report)
    curve = _lightcurve_options(config)
    if submit_missing:
        raise ValueError("--cloud requires an [observation] configuration")
    if "events" not in config:
        result = _run_ta(config, target, base, output, resume)
        fits = _fit_curves(curve, _ta_curves(result, target, curve), output)
        return DailyRun(int(result.status != "completed" or _curves_incomplete(fits)), prepared=result)
    if "wxt" in config or "fxt" in config:
        raise ValueError("Set [events] or use [[wxt]] / [fxt] with run")
    if resume:
        raise ValueError("Select a new --output directory for explicit event extraction")
    from .daily_events import _run_events

    events = dict(config["events"])
    for key, value in config.get("fit", {}).items():
        events.setdefault(key, value)
    status = _run_events(events, target, base, output)
    fits = {}
    if curve:
        result = json.loads((output / "event_result.json").read_text())
        sources = _event_curves(result) if curve["observable"] == "count_rate" else {}
        fits = _fit_curves(curve, sources, output)
    return DailyRun(int(bool(status) or _curves_incomplete(fits)))


def _run_source(config, target, base, output, **acquisition):
    config["observation"] = dict(config.get("observation", {}))
    transient = dict(config.get("transient", {}))
    if transient.keys() - {"fxt", "joint_flux_fit"}:
        raise ValueError("transient accepts only fxt and joint_flux_fit")
    fxt = transient.get("fxt", {})
    allowed_fxt = {"segment_seconds", "segment_window_s", "response_compatible",
                   "intervals", "pileup_reviewed", "nondetection_obsids",
                   "event_files", "source_regions", "background_regions"}
    if fxt.keys() - allowed_fxt:
        raise ValueError("transient.fxt sets timing, regions, and response review; use observation for selection")
    if config.get("wxt_events") and (config.get("wxt") or config["observation"].get("wxt_obsids")):
        raise ValueError("Select WXT region events or observation discovery for this analysis")
    config["transient"] = transient
    return _run_observation(config, target, base, output, **acquisition)


def _run_ta(config, target, base, output, resume, *, wxt_pipelines=None):
    from dataclasses import replace

    from jinwu.instruments.config import FXT, WXT
    from .daily_fit import resolve_daily_fit_options
    from .ta_prepared import PreparedTA, TAInput
    from .wxt import WXTPointingInput
    from .fxt import FXTInput

    name = target["name"]
    coordinates = {"ra_deg": target["ra_deg"], "dec_deg": target["dec_deg"]}
    wxt = tuple(WXTPointingInput(
        target_id=name, root=resolve_path(item["root"], base), **coordinates,
        **{key: value for key, value in item.items() if key != "root"},
    ) for item in config.get("wxt", ()))
    fxt_fields = config.get("fxt")
    fxt = None
    if fxt_fields is not None:
        values = dict(fxt_fields)
        root = resolve_path(values.pop("root"), base)
        for field in ("event_files", "source_regions", "background_regions"):
            if field in values:
                values[field] = {key: resolve_path(value, root) for key, value in values[field].items()}
        fxt = FXTInput(target_id=name, root=root, **coordinates, **values)
    models, reference_model, selection_metric = resolve_daily_fit_options(**config.get("fit", {}))
    wxt_config = WXT()
    wxt_config.fitting = replace(
        wxt_config.fitting, candidate_keys=models, reference_model=reference_model,
        selection_metric=selection_metric,
    )
    wxt_config.plotting = replace(wxt_config.plotting, formats=("png",))
    fxt_options = dict(config.get("fxt_options", {}))
    group_min = config.get("observation", {}).get("group_min")
    if group_min is not None:
        wxt_config.spectrum = replace(wxt_config.spectrum, group_min_counts=group_min)
        fxt_config = FXT()
        fxt_config.spectrum = replace(fxt_config.spectrum, group_min_counts=group_min)
        fxt_options.setdefault("config", fxt_config)
    fxt_options.setdefault("candidate_keys", models)
    fxt_options.setdefault("selection_metric", selection_metric)
    fxt_options["curve_plot_formats"] = ("png",)
    fxt_fit = {**fxt_options.get("fit_options", {}), "plot_formats": ("png",)}
    if reference_model in fxt_options["candidate_keys"]:
        fxt_fit.setdefault("reference_model", reference_model)
    fxt_options["fit_options"] = fxt_fit
    pipeline = PreparedTA(
        TAInput(target_id=name, output_root=output, **coordinates, wxt=wxt, fxt=fxt,
                trigger_time_utc=target.get("trigger_time_utc"), redshift=target.get("redshift")),
        wxt_config=wxt_config, wxt_options=config.get("wxt_options"), fxt_options=fxt_options,
        flux_plot_formats=("png",),
    )
    if wxt_pipelines is not None:
        pipeline.wxt_pipelines = wxt_pipelines
    return pipeline.run(overwrite=resume)


def _lightcurve_options(config):
    options = dict(config.get("lightcurve", {}))
    if not options:
        return {}
    from .daily_lightcurve import LIGHTCURVE_MODELS

    supported = {"model", "observable", "time_min_s", "time_max_s", "band_keV"}
    if unknown := options.keys() - supported:
        raise ValueError(f"Unknown [lightcurve] fields: {', '.join(sorted(unknown))}")
    if options.get("model") not in LIGHTCURVE_MODELS:
        raise ValueError(f"lightcurve.model must be one of {', '.join(LIGHTCURVE_MODELS)}")
    options.setdefault("observable", "flux")
    if options["observable"] not in {"flux", "count_rate"}:
        raise ValueError("lightcurve.observable must be flux or count_rate")
    limits = [options.get(key) for key in ("time_min_s", "time_max_s")]
    if any(value is not None and not math.isfinite(value) for value in limits):
        raise ValueError("Light-curve fit time limits must be finite")
    if None not in limits and limits[1] <= limits[0]:
        raise ValueError("Light-curve fit time_max_s must exceed time_min_s")
    if "band_keV" in options:
        band = options["band_keV"]
        if not isinstance(band, (list, tuple)) or len(band) != 2 or not (
                all(math.isfinite(edge) for edge in band) and 0 < band[0] < band[1]):
            raise ValueError("lightcurve.band_keV must have finite positive increasing limits")
    return options


def _time_reference(target):
    if (trigger := target.get("trigger_time_utc")) is None:
        return {}
    from jinwu.time import Time

    return {"time_reference_ep_s": float(Time(trigger, scale="utc").ep),
            "time_reference_utc": trigger}


def _ta_curves(result, target, options):
    if not options:
        return {}
    if options["observable"] == "flux":
        source = result.products.get("flux_rows")
        return {"combined": (Path(source), {})} if source else {}
    sources = {}
    for child in result.wxt_results:
        path = child.workspace / "lightcurves" / "lightcurves.json"
        if not path.is_file():
            continue
        for band, data in json.loads(path.read_text()).items():
            anchor = data.get("time_axis", {})
            source = Path(data["net_ecsv"])
            sources[f"wxt-{child.workspace.name}-{band}"] = (source, {
                "band_keV": data.get("energy_range_keV"),
                "time_reference_ep_s": anchor.get("t0_met"),
                "time_reference_utc": anchor.get("t0_utc"),
            })
    if result.fxt_result:
        for key, source in result.fxt_result.products.items():
            if key.endswith(":count_net_ecsv"):
                sources["fxt-" + key.removesuffix(":count_net_ecsv").replace(":", "-")] = (
                    Path(source), _time_reference(target),
                )
    return sources


def _event_curves(report, *, prefix=""):
    trigger = report["trigger_met_s"]
    return {
        prefix + name: (
            Path(segment["lightcurve"]["net_ecsv"]),
            {
                "band_keV": report["energy_band_keV"],
                "time_reference_ep_s": segment["interval_met_s"][0] if trigger is None else trigger,
                "time_reference_utc": report["trigger_time_utc"],
            },
        )
        for name, segment in report["segments"].items()
    }


def _fit_curves(options, sources, output):
    if not options:
        return {}
    from .daily_lightcurve import fit_daily_lightcurve
    from jinwu.utils.provenance import write_json

    results = {}
    temporal = output / "temporal"
    for name, (source, metadata) in sources.items():
        base = temporal / name
        destination = base
        attempt = 2
        while destination.exists():
            destination = base.with_name(f"{name}-{attempt}")
            attempt += 1
        # Known input-band metadata takes precedence; a filter for the TA
        # multirow flux table is passed to the fitter directly.
        if "band_keV" in options:
            actual_band = metadata.get("band_keV")
            if actual_band is not None and tuple(options["band_keV"]) != tuple(actual_band):
                continue
            if actual_band is None and options["observable"] == "count_rate":
                continue
        result = fit_daily_lightcurve(source, destination, **(metadata | options))
        results[name] = {"status": result["status"], "report": str(destination / "fit.json")}
    if not results:
        results["input"] = {"status": "source_missing", "report": str(temporal / "fit.json")}
        write_json(temporal / "fit.json", {
            "status": "source_missing", "model": options["model"],
            "observable": options["observable"], "reason": "No matching time series produced",
        })
    return results


def _curves_incomplete(results):
    return any(item["status"] not in {"completed", "requires_review"} for item in results.values())


def _request_identity(request, *, legacy_event_paths=None):
    """Normalize equivalent request representations, including saved reports."""
    from jinwu.utils.provenance import jsonable

    request = jsonable(request)
    request["target"].pop("output", None)
    observation = request["observation"]
    if observation.get("infer_target") is False:
        observation.pop("infer_target")
    for field in ("time_min_s", "time_max_s"):
        if request["lightcurve"].get(field) is None:
            request["lightcurve"].pop(field, None)
    if request.get("transient", {}).get("joint_flux_fit") is False:
        request["transient"].pop("joint_flux_fit")
    if legacy_event_paths:
        for key, path in legacy_event_paths.items():
            if key in request.get("wxt_events", {}) and not Path(request["wxt_events"][key]).is_absolute():
                request["wxt_events"][key] = path
    return request


def _run_observation(config, target, base, output, **acquisition):
    from .daily_state import observation_lock

    with observation_lock(output):
        return _execute_observation(config, target, base, output, **acquisition)


def _execute_observation(config, target, base, output, *,
                     submit_missing=False, local_only=False, wait=True, ssh_password=False, resume=False,
                     remote_config=None, wxt_pipelines=None):
    from jinwu import time
    from jinwu.utils.provenance import write_json
    from .daily_archive import larry_input_files
    from .daily_fit import resolve_daily_fit_options
    from .daily_observation import prepare_observation
    from .daily_products import run_products
    from .daily_state import run_product_stage

    curve = _lightcurve_options(config)
    transient = config.get("transient")
    if transient and transient.get("joint_flux_fit") and curve.get("observable") != "flux":
        raise ValueError("transient.joint_flux_fit requires a flux lightcurve model")
    for coordinate, low, high in (("ra_deg", 0, 360), ("dec_deg", -90, 90)):
        value = target[coordinate]
        if not math.isfinite(value) or not low <= value <= high or coordinate == "ra_deg" and value == high:
            raise ValueError(f"Invalid [target].{coordinate} in degrees")
    models, reference, metric = resolve_daily_fit_options(**config.get("fit", {}))
    if "events" in config:
        raise ValueError("Use [observation] or [events] in one run")
    report_path = output / "observation_result.json"
    # Permit adding a job ID to recover submission or resume review. Protect
    # already produced fits from reuse with different science settings.
    observation = dict(config["observation"])
    observation.pop("jobs", None)
    observation.pop("cloud", None)
    for key in ("data_root", "wxt_data_root", "fxt_data_root"):
        if key in observation:
            observation[key] = str(resolve_path(observation[key], base))
    group_min = observation.get("group_min")
    if group_min is not None and (type(group_min) is not int or group_min < 1):
        raise ValueError("observation.group_min must be a positive integer")
    nh = observation.get("galactic_nh_1e22")
    if nh is not None and (not math.isfinite(nh) or nh < 0):
        raise ValueError("observation.galactic_nh_1e22 must be finite and nonnegative")
    request = {
        "target": target, "observation": observation, "models": models,
        "reference_model": reference, "selection_metric": metric, "lightcurve": curve,
        "fxt_options": config.get("fxt_options"), "wxt_options": config.get("wxt_options"),
    }
    if transient is not None:
        request["transient"] = transient
        for key in ("wxt", "fxt", "wxt_events"):
            if config.get(key):
                request[key] = config[key]
        if event_options := config.get("wxt_events"):
            request["wxt_events"] = {**event_options, **{
                key: resolve_path(event_options[key], base) for key in EVENT_INPUT_PATHS
            }}
    request = _request_identity(request)
    previous = json.loads(report_path.read_text()) if report_path.is_file() else None
    if previous:
        legacy_paths = {}
        previous_events = previous["request"].get("wxt_events", {})
        if prior_report := previous.get("products", {}).get("wxt_events"):
            if Path(prior_report).is_file() and any(
                not Path(previous_events[key]).is_absolute()
                for key in request.get("wxt_events", {})
                if key in previous_events and key in EVENT_INPUT_PATHS
            ):
                legacy_paths = json.loads(Path(prior_report).read_text()).get("paths", {})
        if not resume or _request_identity(previous["request"], legacy_event_paths=legacy_paths) != request:
            raise ValueError("Use --resume with the original analysis settings or choose a new output directory")
    prepared = prepare_observation(
        config, target, base, output, submit_missing=submit_missing, local_only=local_only,
        wait=wait, ssh_password=ssh_password, resume=resume, remote_config=remote_config,
    )
    resolved = prepared["config"]
    target = prepared.get("target", target)
    pending = list(prepared["pending"])
    report = {"request": request, "target": target, "pending": pending,
              "products": {}, "temporal_fits": {}, "status": "partial",
              "report": str(report_path)}
    write_json(report_path, report)
    sources = {}
    larry_report = event_report = ta_result = None
    analysis_target = target
    ep_dir = Path(__file__).parent
    jinwu_dir = Path(time.__file__).parent
    stage_code = [ep_dir / name for name in (
        "daily_common.py", "daily_service.py", "daily_state.py", "daily_fit.py", "constants.py",
    )]
    stage_code.extend(jinwu_dir / name for name in (
        "spectral/fit.py", "spectral/spectrum_prep.py", "integrations/heasoft.py",
        "integrations/heasoft_grouping.py", "integrations/xspec/session.py",
        "io/__init__.py", "ogip/base.py", "ogip/data.py", "ogip/validation.py",
        "plotting/plot.py", "plotting/plotstyle.py", "workflows/products.py",
        "utils/provenance.py", "time.py",
    ))
    if larry := prepared.get("larry"):
        options = dict(target=target["name"], models=models, reference_model=reference,
                       selection_metric=metric, min_counts=observation.get("group_min", 1),
                       nh=observation.get("galactic_nh_1e22"), redshift=target.get("redshift"),
                       flux_bin_width=observation.get("flux_bin_seconds"))
        products_path = run_product_stage(
            output / "wxt_products", inputs=larry_input_files(larry, target["name"]),
            code=stage_code + [ep_dir / "daily_archive.py", ep_dir / "daily_products.py"],
            settings=options, report_name="products.json",
            operation=lambda directory: run_products(larry, directory, **options),
        )
        report["products"]["wxt"] = str(products_path)
        if transient is not None:
            larry_report = products_path
            if not target.get("trigger_time_utc"):
                reference = json.loads(products_path.read_text())["t0_utc"]
                analysis_target = {**target, "trigger_time_utc": reference}
        if curve:
            filename = "count_rate.csv" if curve["observable"] == "count_rate" else "flux_curve.csv"
            sources["wxt"] = (products_path.parent / filename, {"band_keV": (0.5, 4.0)})
        write_json(report_path, report)
    event_incomplete = False
    if transient is not None and config.get("wxt_events"):
        from .daily_events import _run_events

        events = {**config.get("fit", {}), **request["wxt_events"]}
        event_report = run_product_stage(
            output / "wxt_events", inputs=[Path(events[key]) for key in EVENT_INPUT_PATHS],
            code=stage_code + [ep_dir / "daily_events.py", jinwu_dir / "gti.py"],
            settings={"target": analysis_target, "events": events}, report_name="event_result.json",
            operation=lambda directory: _run_events(events, analysis_target, base, directory),
        )
        extracted = json.loads(event_report.read_text())
        if extracted["instrument"] != "WXT":
            raise ValueError("wxt_events requires WXT region events")
        event_incomplete = extracted["status"] != "completed"
        report["products"]["wxt_events"] = str(event_report)
        if curve.get("observable") == "count_rate":
            sources.update(_event_curves(extracted, prefix="wxt-events-"))
        write_json(report_path, report)
    ta_incomplete = False
    if resolved.get("wxt") or resolved.get("fxt"):
        ta_options = dict(resolved.get("fxt_options", {}))
        if "galactic_nh_1e22" in observation:
            ta_options.setdefault("galactic_nh_1e22", observation["galactic_nh_1e22"])
        resolved = {**resolved, "fxt_options": ta_options}
        if transient is not None and resolved.get("fxt") and transient.get("fxt"):
            resolved["fxt"] = {**resolved["fxt"], **transient["fxt"]}
        ta_result = _run_ta(
            resolved, analysis_target, base, output / "ta", resume, wxt_pipelines=wxt_pipelines,
        )
        report["products"]["ta"] = ta_result.products["report"]
        report["ta_status"] = ta_result.status
        ta_incomplete = ta_result.status != "completed"
        sources.update(_ta_curves(ta_result, analysis_target, curve))
        write_json(report_path, report)
    if transient is not None and report["products"]:
        from .evolution import check_independent_flux_intervals, save_transient_evolution

        report["evolution"] = save_transient_evolution(
            output, analysis_target, ta_result, larry_report, event_report,
        )
        if transient.get("joint_flux_fit"):
            if path := report["evolution"].get("fit_flux_rows"):
                check_independent_flux_intervals(Path(path))
                sources = {"joint": (Path(path), {})}
            else:
                sources = {}
        elif event_report and curve.get("observable") == "flux" and report["evolution"].get("event_flux_rows"):
            sources["wxt-events"] = (Path(report["evolution"]["event_flux_rows"]), {})
    if report["products"] or not pending:
        report["temporal_fits"] = _fit_curves(curve, sources, output)
    incomplete = event_incomplete or ta_incomplete or _curves_incomplete(report["temporal_fits"])
    if pending:
        report["status"] = "waiting_for_input"
    elif report["products"] and not incomplete:
        report["status"] = "completed"
    write_json(report_path, report)
    return report
