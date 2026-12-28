"""Einstein Probe daily command."""

from __future__ import annotations

import argparse
from pathlib import Path

from .daily_service import run_config
from .observation import observe


def _print_observation(report):
    if report.get("summary_zh"):
        print(report["summary_zh"])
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
        if result.prepared.summary_zh:
            print(result.prepared.summary_zh)
        print(f"{result.prepared.status} {result.prepared.products['report']}")
    return result.exit_code


def register_products_parser(subparsers):
    """Register the supplied-product and light-curve rerender commands."""
    from .daily_products import run_products, replot_products

    products = subparsers.add_parser("products", help="Fit Larry WXT products and calibrate their light curves.")
    replot = subparsers.add_parser("replot", help="Regenerate light curves from an existing products output.")
    for parser in (products, replot):
        parser.add_argument("path", type=Path, metavar="INPUT")
        parser.add_argument("--output", "-o", required=True, type=Path, help="New output directory.")
        parser.add_argument("--bin-seconds", dest="bin_width", type=float, help="Nominal count-rate bin width in seconds.")
        parser.add_argument("--flux-bin-seconds", dest="flux_bin_width", type=float,
                            help="Use fixed flux bins of this nominal width instead of Li–Ma > 3 bins.")
        parser.add_argument("--trigger-offset", type=float, help="Trigger marker in seconds after T100 start.")
    products.set_defaults(bin_width=5.0)
    products.add_argument("--target", help="Target name when the input includes several sources.")
    products.add_argument("--group-min", dest="min_counts", type=int, default=1, help="Minimum source counts per PHA group.")
    products.add_argument("--nh", type=float, help="Override the fixed Galactic NH in 10^22 cm^-2.")
    products.add_argument("--redshift", type=float, help="Override results.csv z for intrinsic absorbers (default if absent: 0).")
    products.add_argument("--segment", help="Additionally fit all, peak or split_NNN, if distinct from T100.")
    products.add_argument("--model", dest="models", action="append",
                          help="XSPEC candidate key. Repeat to compare models (default: six daily candidates).")
    products.add_argument("--reference-model",
                          help="Requested model for flux calibration (default: fixed Galactic power law or first candidate).")
    products.add_argument("--selection-metric", choices=("aic", "aicc", "bic"), default="aic",
                          help="Information criterion for candidate comparison (default: aic).")

    def run(args):
        run_products(args.path, args.output, target=args.target, min_counts=args.min_counts,
                     nh=args.nh, redshift=args.redshift, segment=args.segment, bin_width=args.bin_width,
                     flux_bin_width=args.flux_bin_width, trigger_offset=args.trigger_offset,
                     models=args.models, reference_model=args.reference_model, selection_metric=args.selection_metric)

    def redraw(args):
        replot_products(args.path, args.output, bin_width=args.bin_width,
                        flux_bin_width=args.flux_bin_width, trigger_offset=args.trigger_offset)

    products.set_defaults(handler=run)
    replot.set_defaults(handler=redraw)


def register_remote_parsers(subparsers):
    from .daily_remote import PIPELINES, _submit, _job_command

    submit = subparsers.add_parser("submit", help="Submit WXT or FXT work via eptools")
    submit.add_argument("config", type=Path, help="Event JSON or TOML with remote.wxt and/or remote.fxt")
    submit.add_argument("--pipeline", choices=PIPELINES)
    submit.add_argument("--dry-run", action="store_true", help="Validate and print the request without connecting")
    submit.set_defaults(handler=_submit)
    descriptions = {
        "status": "Read the current state of a remote job",
        "download": "Download and check files listed in the job manifest",
        "resume": "Resume a remote job after review",
        "captcha": "Enter a remote job's data-center captcha",
    }
    for command, description in descriptions.items():
        parser = subparsers.add_parser(command, help=description)
        parser.add_argument("pipeline", choices=PIPELINES)
        parser.add_argument("job_id", help="Job UUID printed by submit")
        parser.set_defaults(handler=_job_command)
        if command == "download":
            parser.add_argument("--output", type=Path)
        elif command == "resume":
            parser.add_argument("--review-file", type=Path)
    for command in ("submit", *descriptions):
        parser = subparsers.choices[command]
        parser.add_argument("--ssh-password", action="store_true", help="Prompt for the selected SSH host password")
        parser.add_argument("--local-root", type=Path, help="Override the default eptools result root")
        parser.add_argument("--remote-config", type=Path, help="JSON file with SSH profiles and remote job roots")


def _fetch_wxt(args):
    from .wxt import fetch_wxt_auxiliary

    result = fetch_wxt_auxiliary(
        args.time, args.cache, archive=args.archive, obs_id=args.obs_id,
        index=args.index, offline=args.offline,
    )
    print(f"ObsID {result.obs_id}   {result.provenance['time_utc']} UTC")
    for path in (result.attitude, result.orbit, result.mkf, result.manifest):
        print(path)


def _wxt_pointing(args):
    """Write a self-contained geometry snapshot without touching the mission files."""
    from functools import reduce

    import numpy as np
    import astropy.units as u
    import matplotlib.pyplot as plt
    from astropy.coordinates import SkyCoord
    from astropy.table import QTable

    from jinwu.plotting.plotstyle import save_figure
    from jinwu.time import Time, scalar_time
    from jinwu.utils.provenance import sha256_file, write_json
    from .attitude import EPAttitude
    from .wxt import WXTGeometry, plot_wxt_fields

    when = Time(args.ep_seconds, format="ep") if args.ep_seconds is not None else scalar_time(args.time)
    attitude = EPAttitude.open(args.attitude, orbit=args.orbit, mkf=args.mkf, max_gap=args.max_gap * u.s)
    frame = attitude.at(when)
    wxt = WXTGeometry.from_caldb(args.caldb, time=when, cmos=args.cmos)
    fields = wxt.fields(frame, visible_only=frame.position is not None)
    paths = [Path(meta["path"]) for meta in frame.sources.values()] + [wxt.index, *(wxt[i].teldef for i in wxt)]
    result = frame.to_dict()
    result["sha256"] = {str(path): sha256_file(path) for path in paths}
    result.update(order=args.order, max_gap_s=args.max_gap, cmos=list(wxt), earth_cut=frame.position is not None)
    point = wxt.pointing(frame)
    result["mean_det_axis_deg"] = [point.ra.deg, point.dec.deg]
    source = SkyCoord(*args.source, unit="deg") if args.source else None
    if args.track and source is None:
        raise ValueError("--track requires --source RA DEC")
    if source is not None:
        result["source"] = dict(ra_deg=float(source.ra.deg), dec_deg=float(source.dec.deg),
                                cmos=wxt.find_cmos(frame, source),
                                visible_cmos=wxt.find_cmos(frame, source, visible_only=True) if args.orbit else None)
        if args.track:
            windows = wxt.transit_windows(attitude, source, visible_only=bool(args.orbit))
            result["sampled_windows"] = [dict(cmos=n, first_utc=start.utc.isot, last_utc=stop.utc.isot)
                                         for n, start, stop in windows]
    output = args.output.expanduser().resolve()
    output.mkdir(parents=True, exist_ok=False)
    rows, masks = [], []
    for field in fields:
        n = field.metadata["cmos"]
        raw = wxt[n].pixel_to_sky(frame, *wxt[n].center)
        mask = field.as_moc(args.order)
        masks.append(mask)
        rows.append((n, field.center.ra.deg, field.center.dec.deg, raw.ra.deg, raw.dec.deg,
                     mask.sky_fraction * 4 * np.pi, wxt[n].teldef.name))
    combined = reduce(lambda a, b: a.union(b), masks)
    combined.save(output / "wxt.moc.fits", format="fits")
    result["area_deg2"] = (combined.sky_fraction * 4 * np.pi * u.sr).to_value(u.deg**2)
    tab = QTable(rows=rows, names=("cmos", "ra", "dec", "raw_center_ra", "raw_center_dec", "area", "teldef"))
    for name in ("ra", "dec", "raw_center_ra", "raw_center_dec"):
        tab[name] = tab[name] * u.deg
    tab["area"] = (tab["area"] * u.sr).to(u.deg**2)
    tab.meta.update(time_utc=result["time_utc"], order=args.order, earth_cut=result["earth_cut"],
                    live_exposure="unknown", basis="WXT geometry only")
    tab.write(output / "pointings.ecsv")
    fig, _ = plot_wxt_fields(fields, source=source)
    try:
        save_figure(fig, output / "wxt_pointing", formats=("png",), dpi=220)
    finally:
        plt.close(fig)
    write_json(output / "pointing.json", result)
    print(f"WXT   {result['time_utc']} UTC   {len(wxt)} CMOS   {result['area_deg2']:.3f} deg²")
    if source is not None:
        print("Source:", result["source"])
    print(output / "pointing.json")


def _register_wxt_pointing(subparsers):
    parser = subparsers.add_parser("wxt-pointing", help="Reconstruct EP/WXT geometry from ATT and CALDB")
    parser.add_argument("--attitude", type=Path, required=True, help="WXT ATTITUDE FITS")
    parser.add_argument("--caldb", type=Path, required=True, help="WXT CALDB root")
    parser.add_argument("--orbit", type=Path, help="EP J2000 orbit for Earth occultation")
    parser.add_argument("--mkf", type=Path, help="optional filter telemetry")
    clock = parser.add_mutually_exclusive_group(required=True)
    clock.add_argument("--time", help="ISO UTC instant")
    clock.add_argument("--ep-seconds", type=float, help="EP mission seconds")
    parser.add_argument("--source", type=float, nargs=2, metavar=("RA", "DEC"), help="ICRS degrees")
    parser.add_argument("--track", action="store_true", help="list sampled source transits across the ATT interval")
    parser.add_argument("--cmos", type=int, action="append", help="repeat for a subset, default all 48")
    parser.add_argument("--max-gap", type=float, default=2., help="max interpolation interval in seconds")
    parser.add_argument("--order", type=int, choices=range(1, 15), default=12, help="MOC order")
    parser.add_argument("--output", "-o", type=Path, required=True, help="new output folder")
    parser.set_defaults(handler=_wxt_pointing)


def main(argv=None):
    parser = argparse.ArgumentParser(prog="jinwu-ep", description="Einstein Probe daily analysis")
    subparsers = parser.add_subparsers(dest="command", required=True)
    run = subparsers.add_parser("run", help="Analyze local products or extract explicit event intervals")
    run.add_argument("config", type=Path, help="Event JSON or TOML")
    run.add_argument("--output", type=Path)
    run.set_defaults(handler=_run)
    _add_acquisition_arguments(run)
    fetch = subparsers.add_parser("wxt-aux", help="find WXT telemetry at one UTC epoch")
    fetch.add_argument("--time", required=True, help="ISO UTC instant")
    fetch.add_argument("--archive", help="local L1 obs root or SSH-alias:/path/to/obs")
    fetch.add_argument("--cache", type=Path, required=True)
    fetch.add_argument("--offline", action="store_true", help="verified cache only")
    select = fetch.add_mutually_exclusive_group()
    select.add_argument("--obs-id", help="pin an 11-digit ObsID")
    select.add_argument("--index", type=Path, help="CSV (obs_id, t_min, t_max in UTC MJD) instead of ESA")
    fetch.set_defaults(handler=_fetch_wxt)
    _register_wxt_pointing(subparsers)
    _register_observe(subparsers)
    register_products_parser(subparsers)
    register_remote_parsers(subparsers)
    args = parser.parse_args(argv)
    try:
        return args.handler(args) or 0
    except (OSError, ImportError, RuntimeError, ValueError, TypeError, KeyError) as exc:
        parser.exit(1, f"{parser.prog} {args.command}: {exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
