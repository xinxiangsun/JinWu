"""Public observation-driven Einstein Probe analysis."""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

__all__ = ["observe"]


def observe(
    obsid: str | Sequence[str],
    *,
    instrument: Literal["wxt", "fxt"],
    ra_deg: float,
    dec_deg: float,
    output: str | Path,
    data_root: str | Path | None = None,
    name: str | None = None,
    cmos: str | int | Sequence[str | int] | None = None,
    trigger_time_utc: str | None = None,
    redshift: float | None = None,
    galactic_nh_1e22: float | None = None,
    group_min: int | None = None,
    flux_bin_seconds: float | None = None,
    spectral_models: str | Sequence[str] | None = None,
    reference_model: str | None = None,
    selection_metric: str = "aic",
    lightcurve_model: str | None = None,
    observable: Literal["flux", "count_rate"] | None = None,
    time_min_s: float | None = None,
    time_max_s: float | None = None,
    job_id: str | None = None,
    submit_missing: bool = False,
    wait: bool = True,
    ssh_password: bool = False,
    resume: bool = False,
) -> dict[str, Any]:
    """Analyze EP observations from Python, with the same settings as the CLI.

    Pass 11-digit observation IDs as strings and ICRS coordinates in degrees.
    Paths are relative to the current working directory. For WXT, supply one
    CMOS per observation when selecting detectors explicitly. For FXT, A/B
    are discovered by observation ID. A supplied Galactic column is in
    10^22 cm^-2. The default spectrum comparison uses the six daily models.

    Choose a separate `lightcurve_model` for unabsorbed flux (default) or
    signed net count rate. Time limits select whole bins and are observer
    seconds relative to the curve's reference time. With no light-curve
    model the pipeline still produces its ordinary tables and plots.

    `job_id` attaches to a known eptools job. `submit_missing` explicitly
    allows new remote work. Set `wait=False` to check a job and return
    without polling. Use `resume=True` and the original analysis settings
    when continuing in the same output directory.

    Returns the `observation_result.json` report as a dictionary. Inspect
    `status`, `pending`, `products`, and `temporal_fits`. Invalid input or
    execution errors raise normal Python exceptions.
    """
    if instrument not in {"wxt", "fxt"}:
        raise ValueError("instrument must be wxt or fxt")
    obsids = [obsid] if isinstance(obsid, str) else list(obsid)
    if not obsids or any(not isinstance(value, str) for value in obsids):
        raise ValueError("Pass observation IDs as nonempty 11-digit strings")
    detectors = [cmos] if isinstance(cmos, (str, int)) else list(cmos or ())
    if detectors and (instrument != "wxt" or len(detectors) != len(obsids)):
        raise ValueError("For WXT, supply one CMOS for each observation ID when selecting CMOS explicitly")

    target = {"name": name or obsids[0], "ra_deg": float(ra_deg), "dec_deg": float(dec_deg)}
    for key, value in (("trigger_time_utc", trigger_time_utc), ("redshift", redshift)):
        if value is not None:
            target[key] = value
    observation = {f"{instrument}_obsids": obsids, "infer_target": name is None}
    for key, value in (
        ("data_root", str(data_root) if data_root is not None else None),
        ("galactic_nh_1e22", galactic_nh_1e22), ("group_min", group_min),
        ("flux_bin_seconds", flux_bin_seconds),
    ):
        if value is not None:
            observation[key] = value
    if detectors:
        observation["wxt_cmos"] = dict(zip(obsids, map(str, detectors)))
    if job_id:
        observation["jobs"] = {instrument: job_id}

    spectral = {"models": spectral_models, "reference_model": reference_model,
                "selection_metric": selection_metric}
    if not lightcurve_model and any(value is not None for value in (observable, time_min_s, time_max_s)):
        raise ValueError("Select a light-curve model when configuring its fit")
    lightcurve = {"model": lightcurve_model, "observable": observable or "flux",
                  "time_min_s": time_min_s, "time_max_s": time_max_s} if lightcurve_model else {}
    config = {"target": target, "observation": observation, "fit": spectral, "lightcurve": lightcurve}
    return _run_observation(
        config, target, Path.cwd(), Path(output).expanduser().resolve(), _lightcurve_options(config),
        submit_missing=submit_missing, wait=wait, ssh_password=ssh_password, resume=resume,
    )


def _path(value, base):
    path = Path(value).expanduser()
    return (base / path).resolve()


def _run_ta(config, target, base, output, resume, *, wxt_pipelines=None):
    from dataclasses import replace

    from jinwu.core.config import FXT, WXT
    from .daily_fit import resolve_daily_fit_options
    from .ta import TAInput, TApipeline
    from .wxt import WXTPointingInput
    from .fxt import FXTInput

    name = target["name"]
    coordinates = {"ra_deg": target["ra_deg"], "dec_deg": target["dec_deg"]}
    wxt = tuple(WXTPointingInput(
        target_id=name, root=_path(item["root"], base), **coordinates,
        **{key: value for key, value in item.items() if key != "root"},
    ) for item in config.get("wxt", ()))
    fxt_fields = config.get("fxt")
    fxt = None
    if fxt_fields is not None:
        values = dict(fxt_fields)
        root = _path(values.pop("root"), base)
        for field in ("event_files", "source_regions", "background_regions"):
            if field in values:
                values[field] = {key: _path(value, root) for key, value in values[field].items()}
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
    pipeline = TApipeline(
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
    from jinwu.core.time import Time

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


def _fit_curves(options, sources, output):
    if not options:
        return {}
    from .daily_lightcurve import fit_daily_lightcurve
    from jinwu.core.products import write_json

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


def _run_observation(config, target, base, output, curve, *,
                     submit_missing=False, wait=True, ssh_password=False, resume=False,
                     wxt_pipelines=None):
    from jinwu.core.products import jsonable, write_json
    from .daily_fit import resolve_daily_fit_options
    from .daily_observation import prepare_observation
    from .daily_products import run_products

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
    for key in ("data_root", "wxt_data_root", "fxt_data_root"):
        if key in observation:
            observation[key] = str(_path(observation[key], base))
    group_min = observation.get("group_min")
    if group_min is not None and (type(group_min) is not int or group_min < 1):
        raise ValueError("observation.group_min must be a positive integer")
    nh = observation.get("galactic_nh_1e22")
    if nh is not None and (not math.isfinite(nh) or nh < 0):
        raise ValueError("observation.galactic_nh_1e22 must be finite and nonnegative")
    request = jsonable({
        "target": target, "observation": observation, "models": models,
        "reference_model": reference, "selection_metric": metric, "lightcurve": curve,
        "fxt_options": config.get("fxt_options"), "wxt_options": config.get("wxt_options"),
    })
    transient = config.get("transient")
    if transient is not None:
        request["transient"] = jsonable(transient)
        for key in ("wxt", "fxt", "wxt_events"):
            if config.get(key):
                request[key] = jsonable(config[key])
    previous = json.loads(report_path.read_text()) if report_path.is_file() else None
    if previous and (not resume or previous["request"] != request):
        raise ValueError("Use --resume with the original analysis settings or choose a new output directory")
    prepared = prepare_observation(
        config, target, base, output, submit_missing=submit_missing,
        wait=wait, ssh_password=ssh_password, resume=resume,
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
    if larry := prepared.get("larry"):
        destination = output / "wxt_products"
        products_path = destination / "products.json"
        if not products_path.is_file():
            run_products(
                larry, destination, target=target["name"], models=models,
                reference_model=reference, selection_metric=metric,
                min_counts=observation.get("group_min", 1), nh=observation.get("galactic_nh_1e22"),
                redshift=target.get("redshift"), flux_bin_width=observation.get("flux_bin_seconds"),
            )
        report["products"]["wxt"] = str(products_path)
        if transient is not None:
            larry_report = products_path
            if not target.get("trigger_time_utc"):
                reference = json.loads(products_path.read_text())["t0_utc"]
                analysis_target = {**target, "trigger_time_utc": reference}
        if curve:
            filename = "count_rate.csv" if curve["observable"] == "count_rate" else "flux_curve.csv"
            sources["wxt"] = (destination / filename, {"band_keV": (0.5, 4.0)})
        write_json(report_path, report)
    event_incomplete = False
    if transient is not None and config.get("wxt_events"):
        from .daily_events import _run_events

        directory = output / "wxt_events"
        event_report = directory / "event_result.json"
        if not event_report.is_file():
            events = {**config.get("fit", {}), **config["wxt_events"]}
            _run_events(events, analysis_target, base, directory)
        extracted = json.loads(event_report.read_text())
        if extracted["instrument"] != "WXT":
            raise ValueError("wxt_events requires WXT region events")
        event_incomplete = extracted["status"] != "completed"
        report["products"]["wxt_events"] = str(event_report)
        if curve.get("observable") == "count_rate":
            for name, segment in extracted["segments"].items():
                start = extracted["trigger_met_s"]
                sources[f"wxt-events-{name}"] = (Path(segment["lightcurve"]["net_ecsv"]), {
                    "band_keV": extracted["energy_band_keV"],
                    "time_reference_ep_s": segment["interval_met_s"][0] if start is None else start,
                    "time_reference_utc": extracted["trigger_time_utc"],
                })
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
        from .transient_analysis import _save_transient_evolution

        report["evolution"] = _save_transient_evolution(
            output, analysis_target, ta_result, larry_report, event_report,
        )
        if transient.get("joint_flux_fit"):
            if path := report["evolution"].get("fit_flux_rows"):
                from .transient_analysis import _check_independent_flux_intervals

                _check_independent_flux_intervals(Path(path))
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
