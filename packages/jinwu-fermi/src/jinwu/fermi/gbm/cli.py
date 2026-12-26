"""Command-line interface for continuous GBM analysis."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Sequence

from .products import GBMPipelineInput


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point: ``python -m jinwu.fermi.gbm.pipeline``."""
    from jinwu.instruments.config import GBMContinuous
    from jinwu.workflows.pipeline import pipeline

    from .pipeline import GBMPipeline

    parser = argparse.ArgumentParser(
        description="Resumable Fermi/GBM continuous-data pipeline for one target."
    )
    parser.add_argument("target_id")
    parser.add_argument("--ra", type=float, required=True, help="ICRS right ascension (deg)")
    parser.add_argument("--dec", type=float, required=True, help="ICRS declination (deg)")
    parser.add_argument("--start", required=True, help="interval start (UTC ISO 8601)")
    parser.add_argument("--stop", required=True, help="interval stop (UTC ISO 8601)")
    parser.add_argument("--root", type=Path, required=True, help="GBM data search root (local-first)")
    parser.add_argument("--output", "--output-dir", dest="output", type=Path, default=None)
    parser.add_argument("--source-name", default=None)
    parser.add_argument("--download", action="store_true", help="fetch missing archive products")
    parser.add_argument(
        "--window",
        nargs=2,
        type=float,
        action="append",
        metavar=("START_MET", "STOP_MET"),
        default=[],
        help="explicit source window in Fermi MET (default: coverage segment)",
    )
    parser.add_argument(
        "--background-window",
        nargs=2,
        type=float,
        action="append",
        metavar=("START_MET", "STOP_MET"),
        default=[],
        help="explicit background window in Fermi MET (default: flanking windows)",
    )
    parser.add_argument("--poshist", action="append", default=[], help="explicit position-history file")
    parser.add_argument(
        "--response-backend",
        choices=("auto", "official", "gbm_drm_gen"),
        default=None,
        help="override the configured response backend",
    )
    parser.add_argument("--until", choices=tuple(stage.name for stage in GBMPipeline.stages), default=None)
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(asctime)s %(name)s %(levelname)s %(message)s",
    )
    config = (
        GBMContinuous(response_backend=args.response_backend)
        if args.response_backend is not None
        else GBMContinuous()
    )
    job = GBMPipelineInput(
        target_id=args.target_id,
        root=args.root,
        output_root=args.output,
        source_name=args.source_name or args.target_id,
        ra_deg=args.ra,
        dec_deg=args.dec,
        start_utc=args.start,
        stop_utc=args.stop,
        download=args.download,
        source_windows_met=tuple(tuple(pair) for pair in args.window) or None,
        background_windows_met=tuple(tuple(pair) for pair in args.background_window) or None,
        poshist_paths=tuple(args.poshist),
    )
    result = pipeline(config, job).run(until=args.until, resume=not args.no_resume)
    print(
        json.dumps(
            {
                "science_status": result.science_status,
                "science_result": result.science_result,
                "message": result.message,
                "stages": dict(result.stages),
                "products": dict(result.products),
                "warnings": list(result.warnings),
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    if result.science_status == "needs_review":
        return 2
    if result.science_status == "failed":
        return 1
    return 0
