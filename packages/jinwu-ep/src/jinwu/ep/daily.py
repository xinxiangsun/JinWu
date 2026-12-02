"""Einstein Probe daily command."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import tomllib


def _load_config(path):
    with path.expanduser().open("rb") as handle:
        return tomllib.load(handle)


def _path(value, base):
    path = Path(value).expanduser()
    return (base / path).resolve()


def _run_ta(config, target, base, output, resume):
    from dataclasses import replace

    from jinwu.core.config import FXT, WXT
    from .daily_fit import resolve_daily_fit_options
    from .ta import TAInput, TAPipeline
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
    pipeline = TAPipeline(
        TAInput(target_id=name, output_root=output, **coordinates, wxt=wxt, fxt=fxt,
                trigger_time_utc=target.get("trigger_time_utc"), redshift=target.get("redshift")),
        wxt_config=wxt_config, wxt_options=config.get("wxt_options"), fxt_options=fxt_options,
        flux_plot_formats=("png",),
    )
    result = pipeline.run(overwrite=resume)
    print(f"{result.status} {result.products['report']}")
    return result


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


def _run_observation(config, target, base, output, args, curve):
    from jinwu.core.products import write_json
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
    if "data_root" in observation:
        observation["data_root"] = str(_path(observation["data_root"], base))
    group_min = observation.get("group_min")
    if group_min is not None and (type(group_min) is not int or group_min < 1):
        raise ValueError("observation.group_min must be a positive integer")
    nh = observation.get("galactic_nh_1e22")
    if nh is not None and (not math.isfinite(nh) or nh < 0):
        raise ValueError("observation.galactic_nh_1e22 must be finite and nonnegative")
    request = json.loads(json.dumps({
        "target": target, "observation": observation, "models": models,
        "reference_model": reference, "selection_metric": metric, "lightcurve": curve,
        "fxt_options": config.get("fxt_options"), "wxt_options": config.get("wxt_options"),
    }))
    previous = json.loads(report_path.read_text()) if report_path.is_file() else None
    if previous and (not args.resume or previous["request"] != request):
        raise ValueError("Use --resume with the original analysis settings or choose a new output directory")
    prepared = prepare_observation(
        config, target, base, output, submit_missing=args.submit_missing,
        wait=not args.no_wait, ssh_password=args.ssh_password, resume=args.resume,
    )
    resolved = prepared["config"]
    target = prepared.get("target", target)
    pending = prepared["pending"]
    report = {"request": request, "target": target, "pending": pending,
              "products": {}, "temporal_fits": {}, "status": "partial"}
    write_json(report_path, report)
    sources = {}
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
        if curve:
            filename = "count_rate.csv" if curve["observable"] == "count_rate" else "flux_curve.csv"
            sources["wxt"] = (destination / filename, {"band_keV": (0.5, 4.0)})
        write_json(report_path, report)
    ta_incomplete = False
    if resolved.get("wxt") or resolved.get("fxt"):
        ta_options = dict(resolved.get("fxt_options", {}))
        if "galactic_nh_1e22" in observation:
            ta_options.setdefault("galactic_nh_1e22", observation["galactic_nh_1e22"])
        resolved = {**resolved, "fxt_options": ta_options}
        result = _run_ta(resolved, target, base, output / "ta", args.resume)
        report["products"]["ta"] = result.products["report"]
        report["ta_status"] = result.status
        ta_incomplete = result.status != "completed"
        sources.update(_ta_curves(result, target, curve))
        write_json(report_path, report)
    if report["products"] or not pending:
        report["temporal_fits"] = _fit_curves(curve, sources, output)
    incomplete = ta_incomplete or _curves_incomplete(report["temporal_fits"])
    if pending:
        report["status"] = "waiting_for_input"
    elif report["products"] and not incomplete:
        report["status"] = "completed"
    for item in pending:
        print(f"{item['pipeline']} {item['state']}: {item.get('job_id') or item.get('message', '')}")
    print(f"{report['status']} {write_json(report_path, report)}")
    return int(report["status"] != "completed")


def _observe(args):
    if args.cmos and (args.instrument != "wxt" or len(args.cmos) != len(args.obsid)):
        raise ValueError("For WXT, supply one --cmos for each --obsid when selecting CMOS explicitly")
    target = {"name": args.name or args.obsid[0], "ra_deg": args.ra, "dec_deg": args.dec}
    for key, value in (("trigger_time_utc", args.trigger_time_utc), ("redshift", args.redshift)):
        if value is not None:
            target[key] = value
    observation = {f"{args.instrument}_obsids": args.obsid, "infer_target": args.name is None}
    for key, value in (("data_root", args.data_root), ("galactic_nh_1e22", args.galactic_nh),
                       ("group_min", args.group_min), ("flux_bin_seconds", args.flux_bin_seconds)):
        if value is not None:
            observation[key] = value
    if args.cmos:
        observation["wxt_cmos"] = dict(zip(args.obsid, args.cmos))
    if args.job_id:
        observation["jobs"] = {args.instrument: args.job_id}
    spectral = {"models": args.spectral_model, "reference_model": args.reference_model,
                "selection_metric": args.selection_metric}
    if not args.lightcurve_model and any(value is not None for value in (
            args.observable, args.time_min, args.time_max)):
        raise ValueError("Select --lightcurve-model when configuring the light-curve fit")
    lightcurve = ({"model": args.lightcurve_model, "observable": args.observable or "flux",
                   "time_min_s": args.time_min, "time_max_s": args.time_max} if args.lightcurve_model else {})
    config = {"target": target, "observation": observation, "fit": spectral, "lightcurve": lightcurve}
    return _run_observation(config, target, Path.cwd(), args.output.expanduser().resolve(),
                            args, _lightcurve_options(config))


def _add_acquisition_arguments(parser, *, include_resume=True):
    if include_resume:
        parser.add_argument("--resume", action="store_true", help="Continue the same analysis and reuse recorded jobs")
    parser.add_argument("--submit-missing", action="store_true", help="Request processing for missing observations via eptools")
    parser.add_argument("--no-wait", action="store_true", help="Check saved jobs without waiting")
    parser.add_argument("--ssh-password", action="store_true", help="Prompt for the SSH password when connecting")


def _register_observe(subparsers):
    parser = subparsers.add_parser("observe", help="Analyze by observation IDs and target coordinates")
    parser.add_argument("--instrument", required=True, choices=("wxt", "fxt"))
    parser.add_argument("--obsid", action="append", required=True, help="Exact observation ID. Repeat for multiple observations.")
    parser.add_argument("--ra", type=float, required=True, help="Right ascension in degrees")
    parser.add_argument("--dec", type=float, required=True, help="Declination in degrees")
    parser.add_argument("--output", "-o", type=Path, required=True)
    parser.add_argument("--data-root", help="Directory to search for local observations")
    parser.add_argument("--name", help="Target name")
    parser.add_argument("--cmos", action="append", help="WXT CMOS, in matching --obsid order")
    parser.add_argument("--trigger-time-utc", help="ISO UTC trigger time")
    parser.add_argument("--redshift", type=float)
    parser.add_argument("--galactic-nh", type=float, help="Galactic NH in 10^22 cm^-2 for FXT or Larry products")
    parser.add_argument("--group-min", type=int, help="Minimum source counts per PHA group")
    parser.add_argument("--flux-bin-seconds", type=float, help="Fixed Larry flux bin width")
    parser.add_argument("--job-id", help="Continue an existing eptools job")
    parser.add_argument("--spectral-model", action="append", help="XSPEC candidate key. Repeat to compare.")
    parser.add_argument("--reference-model", help="Reference fit, used to calibrate Larry flux curves")
    parser.add_argument("--selection-metric", choices=("aic", "aicc", "bic"), default="aic")
    parser.add_argument("--lightcurve-model", help="powerlaw, broken_powerlaw, or smoothly_broken_powerlaw")
    parser.add_argument("--observable", choices=("flux", "count_rate"), help="Default: flux")
    parser.add_argument("--time-min", type=float, help="Earliest fit bin, seconds relative to the curve reference")
    parser.add_argument("--time-max", type=float, help="Latest fit bin, seconds relative to the curve reference")
    _add_acquisition_arguments(parser)
    parser.set_defaults(handler=_observe)


def _run(args):
    base = args.config.expanduser().resolve().parent
    config = _load_config(args.config)
    target = config.get("target", {})
    if args.output is not None:
        output = args.output.expanduser().resolve()
    elif "output" in target:
        output = _path(target["output"], base)
    else:
        raise ValueError("Set [target].output or pass --output")
    curve = _lightcurve_options(config)
    if "observation" in config:
        return _run_observation(config, target, base, output, args, curve)
    if args.submit_missing:
        raise ValueError("--submit-missing requires an [observation] configuration")
    if "events" not in config:
        result = _run_ta(config, target, base, output, args.resume)
        fits = _fit_curves(curve, _ta_curves(result, target, curve), output)
        return int(result.status != "completed" or _curves_incomplete(fits))
    if "wxt" in config or "fxt" in config:
        raise ValueError("Set [events] or use [[wxt]] / [fxt] with run")
    if args.resume:
        raise ValueError("Select a new --output directory for explicit event extraction")
    from .daily_events import _run_events

    events = dict(config["events"])
    for key, value in config.get("fit", {}).items():
        events.setdefault(key, value)
    status = _run_events(events, target, base, output)
    fits = {}
    if curve:
        result = json.loads((output / "event_result.json").read_text())
        sources = {}
        if curve["observable"] == "count_rate":
            for name, segment in result["segments"].items():
                reference = {"time_reference_ep_s": (result["trigger_met_s"] if result["trigger_met_s"] is not None
                                                     else segment["interval_met_s"][0]),
                             "time_reference_utc": result["trigger_time_utc"]}
                sources[name] = (Path(segment["lightcurve"]["net_ecsv"]),
                                 {"band_keV": result["energy_band_keV"], **reference})
        fits = _fit_curves(curve, sources, output)
    return int(bool(status) or _curves_incomplete(fits))


def main(argv=None):
    from .daily_remote import _register_remote_parsers

    parser = argparse.ArgumentParser(prog="jinwu-ep", description="Einstein Probe daily analysis")
    subparsers = parser.add_subparsers(dest="command", required=True)
    run = subparsers.add_parser("run", help="Analyze local products or extract explicit event intervals")
    run.add_argument("config", type=Path, help="Event TOML")
    run.add_argument("--output", type=Path)
    run.add_argument("--resume", action="store_true", help="Resume a local TA pipeline in its existing output tree")
    run.set_defaults(handler=_run)
    _add_acquisition_arguments(run, include_resume=False)
    _register_observe(subparsers)
    from .daily_products import register_products_parser

    register_products_parser(subparsers)
    _register_remote_parsers(subparsers)
    args = parser.parse_args(argv)
    try:
        return args.handler(args) or 0
    except (OSError, ImportError, RuntimeError, ValueError, TypeError, KeyError) as exc:
        parser.exit(1, f"{parser.prog} {args.command}: {exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
