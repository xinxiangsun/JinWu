"""Einstein Probe daily command."""

from __future__ import annotations

import argparse
from pathlib import Path

from .daily_service import run_config
from .observation import observe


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
        cloud=args.cloud, submit_missing=args.submit_missing, wait=not args.no_wait,
        ssh_password=args.ssh_password, resume=args.resume, remote_config=args.remote_config,
    )
    return _print_observation(report)


def _add_acquisition_arguments(parser):
    parser.add_argument("--resume", action="store_true", help="Continue in the same output directory and reuse recorded jobs")
    cloud = parser.add_mutually_exclusive_group()
    cloud.add_argument("--cloud", action=argparse.BooleanOptionalAction, default=None,
                       help="Submit missing observations via eptools, or stay local with --no-cloud")
    cloud.add_argument("--submit-missing", action="store_true", default=None, help=argparse.SUPPRESS)
    parser.add_argument("--no-wait", action="store_true", help="Check saved jobs without waiting")
    parser.add_argument("--ssh-password", action="store_true", help="Prompt for the SSH password when connecting")
    parser.add_argument("--remote-config", type=Path, help="JSON file with SSH profiles and remote job roots")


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
    result = run_config(
        args.config, output=args.output, cloud=args.cloud, submit_missing=args.submit_missing,
        wait=not args.no_wait, ssh_password=args.ssh_password, resume=args.resume,
        remote_config=args.remote_config,
    )
    if result.observation is not None:
        return _print_observation(result.observation)
    if result.prepared is not None:
        print(f"{result.prepared.status} {result.prepared.products['report']}")
    return result.exit_code


def main(argv=None):
    from .daily_remote import register_remote_parsers

    parser = argparse.ArgumentParser(prog="jinwu-ep", description="Einstein Probe daily analysis")
    subparsers = parser.add_subparsers(dest="command", required=True)
    run = subparsers.add_parser("run", help="Analyze local products or extract explicit event intervals")
    run.add_argument("config", type=Path, help="Event JSON or TOML")
    run.add_argument("--output", type=Path)
    run.set_defaults(handler=_run)
    _add_acquisition_arguments(run)
    _register_observe(subparsers)
    from .daily_products import register_products_parser

    register_products_parser(subparsers)
    register_remote_parsers(subparsers)
    args = parser.parse_args(argv)
    try:
        return args.handler(args) or 0
    except (OSError, ImportError, RuntimeError, ValueError, TypeError, KeyError) as exc:
        parser.exit(1, f"{parser.prog} {args.command}: {exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
