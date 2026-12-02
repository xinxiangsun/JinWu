"""Einstein Probe daily command."""

from __future__ import annotations

import argparse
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

    from jinwu.core.config import WXT
    from .daily_fit import DAILY_MODEL_KEYS, DEFAULT_REFERENCE_MODEL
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
    reference_model = config.get("fit", {}).get("reference_model", DEFAULT_REFERENCE_MODEL)
    if reference_model not in DAILY_MODEL_KEYS:
        raise ValueError("fit.reference_model must be one of the daily spectral candidates")
    wxt_config = WXT()
    wxt_config.fitting = replace(
        wxt_config.fitting, candidate_keys=DAILY_MODEL_KEYS, reference_model=reference_model,
        selection_metric="aic",
    )
    wxt_config.plotting = replace(wxt_config.plotting, formats=("png",))
    fxt_options = dict(config.get("fxt_options", {}))
    fxt_options.setdefault("candidate_keys", DAILY_MODEL_KEYS)
    fxt_options.setdefault("selection_metric", "aic")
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
    return 0 if result.status == "completed" else 1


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
    if "events" not in config:
        return _run_ta(config, target, base, output, args.resume)
    if "wxt" in config or "fxt" in config:
        raise ValueError("Set [events] or use [[wxt]] / [fxt] with run")
    if args.resume:
        raise ValueError("Select a new --output directory for explicit event extraction")
    from .daily_events import _run_events

    events = dict(config["events"])
    if "reference_model" in config.get("fit", {}):
        events.setdefault("reference_model", config["fit"]["reference_model"])
    return _run_events(events, target, base, output)


def main(argv=None):
    from .daily_remote import _register_remote_parsers

    parser = argparse.ArgumentParser(prog="jinwu-ep", description="Einstein Probe daily analysis")
    subparsers = parser.add_subparsers(dest="command", required=True)
    run = subparsers.add_parser("run", help="Analyze local products or extract explicit event intervals")
    run.add_argument("config", type=Path, help="Event TOML")
    run.add_argument("--output", type=Path)
    run.add_argument("--resume", action="store_true", help="Resume a local TA pipeline in its existing output tree")
    run.set_defaults(handler=_run)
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
