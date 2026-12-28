"""Configure and orchestrate EP analysis for Python and the command line."""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import TYPE_CHECKING, Any, Mapping

from .constants import EP_FLUX_BAND_KEV
from .daily_common import EVENT_INPUT_PATHS, load_event_config, observation_spectrum, resolve_path
from .remote_config import RemoteConfigInput

__all__ = ['DailyRun', 'run_config']

if TYPE_CHECKING:
    from .epta.prepared import TAResult
    from .pipeline import EPProducts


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
    standard: EPProducts | None = None,
    optical=(),
    correct_galactic_extinction=False,
    duty=None,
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
                       resume=resume, wxt_pipelines=wxt_pipelines, standard=standard, optical=optical,
                       correct_galactic_extinction=correct_galactic_extinction, duty=duty)
    sky_mode = (config.get("sky") or {}).get("mode")
    if source or "transient" in config or "wxt_events" in config or sky_mode in ("counterpart", "both"):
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


def _run_ta(config, target, base, output, resume, *, wxt_pipelines=None, standard=None, cache_root=None):
    from dataclasses import replace

    from jinwu.instruments.config import FXT, WXT
    from .daily_fit import resolve_daily_fit_options
    from .epta.prepared import PreparedTA

    from .pipeline import observation_input

    inputs = (replace(standard.input, output_root=output) if standard is not None
              else observation_input(config, target, base, output))
    fit = config.get("fit", {})
    models, reference_model, selection_metric = resolve_daily_fit_options(**fit)
    fxt_models, fxt_reference, fxt_metric = resolve_daily_fit_options(**config.get("_fxt_fit", fit))
    wxt_config = WXT()
    wxt_config.fitting = replace(
        wxt_config.fitting, candidate_keys=models, reference_model=reference_model,
        selection_metric=selection_metric,
    )
    wxt_config.plotting = replace(wxt_config.plotting, formats=("png",))
    fxt_options = dict(config.get("fxt_options", {}))
    observation = config.get("observation", {})
    wxt_config.spectrum = observation_spectrum(observation, wxt_config)
    fxt_config = fxt_options.get("config") or FXT()
    fxt_options["config"] = replace(fxt_config, spectrum=observation_spectrum(observation, fxt_config))
    fxt_options.setdefault("candidate_keys", fxt_models)
    fxt_options.setdefault("selection_metric", fxt_metric)
    fxt_options["curve_plot_formats"] = ("png",)
    fxt_fit = {**fxt_options.get("fit_options", {}), "plot_formats": ("png",)}
    if fxt_reference in fxt_options["candidate_keys"]:
        fxt_fit.setdefault("reference_model", fxt_reference)
    fxt_options["fit_options"] = fxt_fit
    pipeline = PreparedTA(
        inputs,
        wxt_config=wxt_config, wxt_options=config.get("wxt_options"), fxt_options=fxt_options,
        flux_plot_formats=("png",), cache_root=cache_root,
    )
    if wxt_pipelines is not None:
        pipeline.wxt_pipelines = wxt_pipelines
    pipeline.standard = standard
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
                     remote_config=None, wxt_pipelines=None, standard=None, optical=(),
                     correct_galactic_extinction=False, duty=None):
    from jinwu import time
    from jinwu.instruments.config import WXT, FXT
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
    report_path = output / "observation_result.json"
    previous = json.loads(report_path.read_text()) if report_path.is_file() else None
    fit = dict(config.get("fit", {}))
    instrument_fits = {}
    if transient is not None:
        saved = previous["request"] if previous and resume else {}
        explicit_reference = fit.get("reference_model")
        for preset in (WXT(), FXT()):
            options = dict(fit)
            if options.get("models") is None:
                # Replay the original selection for workspaces created before the split.
                prior = saved.get("instrument_fits", {}).get(preset.name, saved)
                options["models"] = prior.get("models", preset.fitting.candidate_keys)
                if preset.name == "FXT":
                    options["models"] = config.get("fxt_options", {}).get("candidate_keys", options["models"])
                if explicit_reference not in options["models"]:
                    options["reference_model"] = prior.get("reference_model", preset.fitting.reference_model)
            keys, ref, criterion = resolve_daily_fit_options(**options)
            instrument_fits[preset.name] = dict(models=keys, reference_model=ref, selection_metric=criterion)
        if explicit_reference is not None and all(
            explicit_reference != settings["reference_model"] for settings in instrument_fits.values()
        ):
            raise ValueError("reference_model must be among the requested instrument models")
        fit = instrument_fits["WXT"]
        config = dict(config, fit=fit, _fxt_fit=instrument_fits["FXT"])
    models, reference, metric = resolve_daily_fit_options(**fit)
    if "events" in config:
        raise ValueError("Use [observation] or [events] in one run")
    # Permit adding a job ID to recover submission or resume review. Protect
    # already produced fits from reuse with different science settings.
    observation = dict(config["observation"])
    observation.pop("jobs", None)
    observation.pop("cloud", None)
    if duty is not None and output != duty["root"] and duty["batches"]:
        observation["fxt_obsids"] = sorted({obsid for batch in duty["batches"] for obsid in batch["obsids"]})
    for key in ("data_root", "wxt_data_root", "fxt_data_root"):
        if key in observation:
            observation[key] = str(resolve_path(observation[key], base))
    wxt_spectrum = observation_spectrum(observation, WXT())
    observation_spectrum(observation, FXT())  # Reject invalid options before local or remote acquisition.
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
    if instrument_fits and (not previous or "instrument_fits" in previous["request"]):
        request["instrument_fits"] = instrument_fits
    request = _request_identity(request)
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
    acquisition = dict(submit_missing=submit_missing, local_only=local_only, wait=wait,
                       ssh_password=ssh_password, resume=resume, remote_config=remote_config)
    if standard is not None:
        prepared = {"config": config, "target": target, "pending": standard.pending, "larry": standard.larry}
    elif duty is not None and output != duty["root"]:
        from .epta.timeline import prepare_duty_observation

        prepared = prepare_duty_observation(config, target, base, output, duty, **acquisition)
    else:
        prepared = prepare_observation(config, target, base, output, **acquisition)
    cache_root = duty["root"] / ".epta" / "cache" if duty is not None else None
    resolved = prepared["config"]
    target = prepared.get("target", target)
    pending = list(prepared["pending"])
    report = {"request": request, "target": target, "pending": pending,
              "products": {}, "temporal_fits": {}, "status": "partial",
              "report": str(report_path)}
    write_json(report_path, report)
    sources = {}
    larry_report = event_report = ta_result = extracted = None
    analysis_target = target
    ep_dir = Path(__file__).parent
    jinwu_dir = Path(time.__file__).parent
    stage_code = [ep_dir / name for name in (
        "daily_common.py", "daily_service.py", "daily_state.py", "daily_fit.py", "constants.py",
    )]
    stage_code.extend(jinwu_dir / name for name in (
        "spectral/fit.py", "spectral/spectrum_prep.py", "integrations/heasoft.py",
        "integrations/heasoft_grouping.py", "integrations/xspec/session.py",
        "io/__init__.py", "io/fits.py", "io/spectrum.py", "ogip/base.py", "ogip/data.py", "ogip/validation.py",
        "plotting/plot.py", "plotting/plotstyle.py", "workflows/products.py",
        "utils/provenance.py", "time.py",
    ))
    if larry := prepared.get("larry"):
        from .daily_products import check_larry_spectrum

        check_larry_spectrum(wxt_spectrum)
        options = dict(target=target["name"], models=models, reference_model=reference,
                       selection_metric=metric, min_counts=wxt_spectrum.group_min_counts,
                       group_target_bins=wxt_spectrum.group_target_bins,
                       channel_rule=wxt_spectrum.channel_rule,
                       nh=observation.get("galactic_nh_1e22"), redshift=target.get("redshift"),
                       flux_bin_width=observation.get("flux_bin_seconds"))
        products_path = run_product_stage(
            (cache_root or output) / "wxt_products", inputs=larry_input_files(larry, target["name"]),
            code=stage_code + [ep_dir / "daily_archive.py", ep_dir / "daily_products.py"],
            settings=options, report_name="products.json",
            operation=lambda directory: run_products(larry, directory, cache_root=cache_root, **options),
        )
        report["products"]["wxt"] = str(products_path)
        if transient is not None:
            larry_report = products_path
            if not target.get("trigger_time_utc"):
                reference = json.loads(products_path.read_text())["t0_utc"]
                analysis_target = {**target, "trigger_time_utc": reference}
        if curve:
            filename = "count_rate.csv" if curve["observable"] == "count_rate" else "flux_curve.csv"
            sources["wxt"] = (products_path.parent / filename, {"band_keV": WXT.default_spectrum.fit_energy_range_keV})
        write_json(report_path, report)
    event_incomplete = False
    if transient is not None and config.get("wxt_events"):
        from .daily_events import _run_events

        if wxt_spectrum.group_channel_range != "fit":
            raise ValueError("WXT event intervals require group_channel_range='fit'")
        events = {
            "group_min": wxt_spectrum.group_min_counts, "channel_rule": wxt_spectrum.channel_rule,
            "group_target_bins": None if "group_min" in request["wxt_events"] else wxt_spectrum.group_target_bins,
            "energy_band_keV": wxt_spectrum.fit_energy_range_keV or WXT.default_spectrum.fit_energy_range_keV,
            "flux_band_keV": config.get("fxt_options", {}).get("flux_band_keV") or EP_FLUX_BAND_KEV,
            **config.get("fit", {}), **request["wxt_events"],
        }
        input_paths = [Path(events[key]) for key in EVENT_INPUT_PATHS]
        event_code = stage_code + [ep_dir / "daily_events.py", jinwu_dir / "gti.py"]
        if cache_root is not None:
            from .daily_events import refit_event_products

            extraction = {key: value for key, value in events.items()
                          if key not in {"nh_1e22", "models", "reference_model", "selection_metric", "flux_band_keV",
                                         "group_min", "group_target_bins"}}
            timing_target = {key: analysis_target[key] for key in ("name", "trigger_time_utc")
                             if key in analysis_target}
            extracted_report = run_product_stage(
                cache_root / "wxt_event_products", inputs=input_paths, code=event_code,
                settings={"target": timing_target, "events": extraction}, report_name="event_result.json",
                operation=lambda directory: _run_events(extraction, timing_target, base, directory),
            )
            event_report = (run_product_stage(
                cache_root / "wxt_event_fits", inputs=[extracted_report], code=event_code,
                settings={"target": analysis_target, "events": events}, report_name="event_result.json",
                operation=lambda directory: refit_event_products(extracted_report, directory, events, analysis_target, cache_root=cache_root),
            ) if events.get("nh_1e22") is not None else extracted_report)
        else:
            event_report = run_product_stage(
                output / "wxt_events", inputs=input_paths, code=event_code,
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
    if resolved.get("wxt") or resolved.get("fxt") or (standard and (standard.input.wxt or standard.input.fxt)):
        ta_options = dict(resolved.get("fxt_options", {}))
        if "galactic_nh_1e22" in observation:
            ta_options.setdefault("galactic_nh_1e22", observation["galactic_nh_1e22"])
        if catalog := prepared.get("fxt_catalog"):
            ta_options["catalog"] = catalog
        resolved = {**resolved, "fxt_options": ta_options}
        if transient is not None and resolved.get("fxt") and transient.get("fxt"):
            resolved["fxt"] = {**resolved["fxt"], **transient["fxt"]}
            if prepared.get("fxt_catalog"):
                ids = set(resolved["fxt"]["obsids"])
                for key in ("nondetection_obsids", "intervals"):
                    if key in resolved["fxt"]:
                        values = resolved["fxt"][key]
                        resolved["fxt"][key] = ({obsid: values[obsid] for obsid in values if obsid in ids}
                                                if key == "intervals" else [obsid for obsid in values if obsid in ids])
        ta_result = _run_ta(
            resolved, analysis_target, base, output / "ta", resume, wxt_pipelines=wxt_pipelines,
            standard=standard, cache_root=cache_root,
        )
        report["products"]["ta"] = ta_result.products["report"]
        report["ta_status"] = ta_result.status
        ta_incomplete = ta_result.status != "completed"
        sources.update(_ta_curves(ta_result, analysis_target, curve))
        write_json(report_path, report)
    if transient is not None and report["products"]:
        if larry_report or event_report:
            report["wxt_cosmic_ray_qc"] = {"status": "not_testable", "reason": "Requires native WXT pointing events with CMOS frame metadata"}
        from .epta.evolution import check_independent_flux_intervals, save_transient_evolution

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
    if transient is not None:
        from .epta.sky import run_sky
        from .epta.flux_density import read_xray_rows, save_flux_density

        evolution = report.get("evolution", {})
        xray_rows = read_xray_rows(evolution)
        report["flux_density"] = save_flux_density(
            output, analysis_target, evolution, optical,
            correct_galactic_extinction=correct_galactic_extinction,
            active_counterpart=config.get("_active_counterpart"), xray_rows=xray_rows,
        )
        report["sky"] = run_sky(config.get("sky"), output / "sky", base=base, target=analysis_target,
                                xray_rows=xray_rows, online=not local_only, cache=cache_root)
        if not report["products"] and not pending and report["sky"].get("counterpart_search"):
            report["status"] = report["sky"]["status"]
    if transient is not None or report["products"]:
        from .reporting import _save_briefing, _source_briefing

        prepared_briefing = ta_result.briefing if ta_result else {}
        report["briefing"] = _source_briefing(report, prepared_briefing, report["products"].get("wxt"), extracted)
        _save_briefing(report, output, optical, config.get("_active_counterpart"))
        write_json(report_path, report)
    return report
