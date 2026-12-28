"""Command-line interface for GW coverage, matches and notice history."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from jinwu.settings import ExecutionConfig

from .pipeline import GWConfig, GWPipelineInput, run_gw_pipeline


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="jinwu-gw", description="Plot a GW localization and high-energy coverage"
    )
    sub = parser.add_subparsers(dest="command", required=True)
    plot = sub.add_parser("plot", help="create a static sky-coverage report")
    source = plot.add_mutually_exclusive_group(required=True)
    source.add_argument("--notice", type=Path, help="local LVK JSON notice")
    source.add_argument("--event", help="GraceDB superevent ID, event-page URL or GWTC name")
    plot.add_argument("--resume", action="store_true", help="resume partial stages after refreshing inputs")
    plot.add_argument("--max-interpolation-gap", type=float, default=5., metavar="SECONDS",
                      help="maximum POSHIST interpolation bracket in seconds (default 5)")
    source.add_argument("--skymap", type=str, help="local path or URL to a HEALPix/multi-order FITS map")
    plot.add_argument("--time", help="event time (required with --skymap)")
    plot.add_argument("--at", help="display/query time; defaults to event time")
    plot.add_argument("--gbm-detectors", nargs="?", const="all", default=False, metavar="NAMES",
                      help="label GBM axes on the sky map: all (default when set), NaI, BGO or e.g. n0,na,b1")
    plot.add_argument("--layers", type=Path, help="JSON layer list: WXT attitude + CALDB, MOC, polygon, circle or localization")
    plot.add_argument("--output", type=Path, required=True, help="output directory")
    plot.add_argument("--ep-auto", action="store_true", help="use JINWU_EP_CALDB and JINWU_EP_ARCHIVE")
    plot.add_argument("--ep", choices=("observed", "auto", "planned"),
                      help="WXT source: measured attitude, measured then schedule, or schedule only")
    plot.add_argument("--edge", type=Path, help="optional local EP SAA reference CSV (east lon,lat in degrees)")
    plot.add_argument("--ep-plan", type=Path, help="pinned WXT FoV JSON, also for offline replay")
    plot.add_argument("--ep-caldb", type=Path, help="enable automatic WXT geometry with this CALDB root")
    plot.add_argument("--ep-archive", help="EP L1 obs root or SSH-alias:/path/to/obs")
    plot.add_argument("--ep-cache", type=Path, help="verified EP telemetry cache (default OUTPUT/ep-cache)")
    ep_source = plot.add_mutually_exclusive_group()
    ep_source.add_argument("--ep-index", type=Path, help="observation CSV (obs_id, t_min, t_max in UTC MJD)")
    ep_source.add_argument("--ep-obs-id", help="pin WXT ObsID instead of querying ESA")
    brief = sub.add_parser("brief", help="review one notice before requesting data or follow-up")
    source = brief.add_mutually_exclusive_group(required=True)
    source.add_argument("--notice", type=Path, help="local LVK JSON notice")
    source.add_argument("--event", help="public GraceDB ID or event-page URL")
    brief.add_argument("--layers", type=Path, help="WXT attitude + CALDB or sourced, time-tagged fields at the trigger")
    for command in (brief, plot):
        command.add_argument("--notice-version", help="lock GraceDB notice as filename,version")
        command.add_argument("--offline", action="store_true", help="local files, a cached catalog release or a verified pinned notice only")
        command.add_argument("--gbm-cache", type=Path, help="GBM daily POSHIST cache")
        command.add_argument(
            "--gbm-mode",
            choices=("auto", "observed", "predicted", "none"),
            default="auto",
            help="use measured attitude or a 30-orbit estimate, predicted skips the target day",
        )
        command.add_argument("--no-download", action="store_true", help="use only cached GBM POSHIST files")
    match = sub.add_parser("match", help="match a CSV target list against GWTC search_summary")
    match.add_argument("targets", type=Path)
    match.add_argument("--catalog", type=Path, required=True)
    match.add_argument("--maps", type=Path)
    match.add_argument("--time-column", default="T0_GCN")
    match.add_argument("--window", type=float, nargs=2, required=True, metavar=("START_S", "END_S"))
    match.add_argument("--output", type=Path, required=True)
    history = sub.add_parser("history", help="compare public LVK notice revisions")
    history.add_argument("event")
    history.add_argument("--output", type=Path, required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    allow_proxy_dns = os.environ.get("JINWU_GW_ALLOW_PROXY_DNS", "").lower() in ("1", "true", "yes")
    if args.command in {"brief", "plot"}:
        if args.notice_version and not args.event:
            raise ValueError("--notice-version requires --event")
        gbm_cache = (
            args.gbm_cache or Path(os.environ.get("GBM_POSHIST_DIR", "~/.cache/jinwu-gw/gbm")).expanduser()
        )
    if args.command == "brief":
        from contextlib import nullcontext

        from astropy.utils import iers

        from .events import inspect_notice
        from .gracedb import normalize_superevent_id
        from .report import event_summary
        cache = Path("~/.cache/jinwu-gw/notices").expanduser() / normalize_superevent_id(args.event) if args.event else None
        with iers.conf.set_temp("auto_download", False) if args.offline else nullcontext():
            event, sky = inspect_notice(
                notice=args.notice, event_id=args.event, download=not args.offline, fields=args.layers or (),
                offline=args.offline, cache=cache, notice_version=args.notice_version, allow_proxy_dns=allow_proxy_dns,
            )
            gbm = None
            if sky is not None and not event.is_test and args.gbm_mode != "none":
                from .coverage import gbm_coverage_for_skymap

                gbm = gbm_coverage_for_skymap(
                    sky,
                    event.event_time,
                    gbm_cache,
                    mode=args.gbm_mode,
                    download=not (args.no_download or args.offline), allow_proxy_dns=allow_proxy_dns,
                )
            print(event_summary(event, gbm=gbm))
        return 0
    if args.command == "match":
        import astropy.units as u

        from .counterparts import match_catalog
        from .report import plot_matches

        table = match_catalog(
            args.targets,
            catalog=args.catalog,
            window=args.window * u.s,
            time_column=args.time_column,
            maps=args.maps,
        )
        args.output.mkdir(parents=True, exist_ok=False)
        table.write(args.output / "matches.ecsv")
        if args.maps:
            plot_matches(table, args.output / "maps")
        print(f"{len(table)} temporal matches for {table.meta['n_targets']} targets")
        return 0
    if args.command == "history":
        import json

        from .events import event_history
        from .report import event_summary, plot_changes

        args.output.mkdir(parents=True, exist_ok=True)
        if any((args.output / name).exists() for name in ("history.json", "summary.md", "changes.png")):
            raise FileExistsError(f"history report already exists in {args.output}")
        records = event_history(args.event, cache=args.output, allow_proxy_dns=allow_proxy_dns)
        (args.output / "history.json").write_text(json.dumps([e.to_dict() for e in records], indent=2))
        (args.output / "summary.md").write_text(event_summary(records[-1]) + "\n")
        import matplotlib.pyplot as plt

        fig = plot_changes(records)
        fig.savefig(args.output / "changes.png", dpi=200)
        plt.close(fig)
        print(event_summary(records[-1]))
        return 0
    if args.command != "plot":
        return 2
    if args.ep_auto:
        args.ep_caldb = args.ep_caldb or os.environ.get("JINWU_EP_CALDB")
        if not args.ep_caldb:
            raise ValueError("--ep-auto requires --ep-caldb or JINWU_EP_CALDB")
    if args.ep_caldb:
        args.ep_archive = args.ep_archive or os.environ.get("JINWU_EP_ARCHIVE")
    output = args.output.expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    target_id = args.event or (args.notice.stem if args.notice else "local")
    input_data = GWPipelineInput(
        target_id=target_id,
        root=output,
        output_root=output,
        notice=args.notice,
        event=args.event,
        notice_version=args.notice_version,
        skymap=args.skymap,
        time=args.time,
        at=args.at,
        layers=args.layers,
        ep_caldb=args.ep_caldb, ep_archive=args.ep_archive, ep_cache=args.ep_cache,
        ep_index=args.ep_index, ep_obs_id=args.ep_obs_id,
        gbm_cache=gbm_cache,
        gbm_mode=args.gbm_mode, gbm_detectors=args.gbm_detectors,
        ep=args.ep or ("auto" if args.ep_plan else "observed"), ep_plan=args.ep_plan, edge=args.edge,
        no_download=args.no_download, offline=args.offline, allow_proxy_dns=allow_proxy_dns,
    )
    import astropy.units as u
    config = GWConfig(execution=ExecutionConfig(workspace=output, resume=args.resume),
                      max_interpolation_gap=args.max_interpolation_gap * u.s)
    result = run_gw_pipeline(input_data, config=config)
    print(f"GW report written to {result.output_paths['coverage_json']}")
    print(f"event={result.event.superevent_id} skymap={result.skymap_source}")
    for key, row in result.provenance.get("saa", {}).items():
        print(f"{key} SAA={row['in_saa']} ({row['basis']}, {row['source'] or 'no source'})")
    if plan := result.provenance.get("ep_plan"):
        print(f"WXT plan only: {plan.get('reason', plan['status'])}, probability={plan['probability']}")
    if ep := result.provenance.get("ep"):
        if ep.get("obs_id"):
            print(f"WXT ObsID {ep['obs_id']}   {ep['time_utc']} UTC   {ep['source']}")
        else:
            print(f"WXT unknown: {ep['reason']}")
    return 0
