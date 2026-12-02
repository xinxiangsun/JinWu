"""Einstein Probe daily command."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import tomllib

from .observation import (
    _curves_incomplete, _fit_curves, _lightcurve_options, _path, _run_observation, _run_ta, _ta_curves, observe,
)


def _load_config(path):
    with path.expanduser().open("rb") as handle:
        return tomllib.load(handle)


def _print_observation(report):
    if "ta_status" in report:
        print(f"{report['ta_status']} {report['products']['ta']}")
    for item in report["pending"]:
        print(f"{item['pipeline']} {item['state']}: {item.get('job_id') or item.get('message', '')}")
    print(f"{report['status']} {report['report']}")
    return int(report["status"] != "completed")


def _observe(args):
    report = observe(
        args.obsid, instrument=args.instrument, ra_deg=args.ra, dec_deg=args.dec,
        output=args.output, data_root=args.data_root, name=args.name, cmos=args.cmos,
        trigger_time_utc=args.trigger_time_utc, redshift=args.redshift,
        galactic_nh_1e22=args.galactic_nh, group_min=args.group_min,
        flux_bin_seconds=args.flux_bin_seconds, spectral_models=args.spectral_model,
        reference_model=args.reference_model, selection_metric=args.selection_metric,
        lightcurve_model=args.lightcurve_model, observable=args.observable,
        time_min_s=args.time_min, time_max_s=args.time_max, job_id=args.job_id,
        submit_missing=args.submit_missing, wait=not args.no_wait,
        ssh_password=args.ssh_password, resume=args.resume,
    )
    return _print_observation(report)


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
    if "transient" in config or "wxt_events" in config:
        from .transient_analysis import analyze_transient

        return _print_observation(analyze_transient(
            args.config, output=output, submit_missing=args.submit_missing, wait=not args.no_wait,
            ssh_password=args.ssh_password, resume=args.resume,
        ))
    curve = _lightcurve_options(config)
    if "observation" in config:
        report = _run_observation(
            config, target, base, output, curve, submit_missing=args.submit_missing,
            wait=not args.no_wait, ssh_password=args.ssh_password, resume=args.resume,
        )
        return _print_observation(report)
    if args.submit_missing:
        raise ValueError("--submit-missing requires an [observation] configuration")
    if "events" not in config:
        result = _run_ta(config, target, base, output, args.resume)
        print(f"{result.status} {result.products['report']}")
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
