"""Write the WXT observation report and its per-candidate summaries."""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from typing import Any, Mapping

from jinwu.instruments.config import InstrumentConfig
from jinwu.reporting import render_observation_summary, render_wechat_fit_messages, render_wxt_report
from jinwu.utils.provenance import write_json
from jinwu.workflows.flux import passes_detection_threshold
from jinwu.workflows.pipeline import StageResult
from jinwu.workflows.products import build_artifact_index, collect_runtime_environment

from .observation import WXTPointingInput, _candidate_id, _safe_token


def write_report(
    context: Mapping[str, StageResult], *, inputs: WXTPointingInput, config: InstrumentConfig,
    workspace: Path, analysis_workspace: Path,
) -> StageResult:
    """Render only recorded stage results. Keep reduction and analysis paths distinct."""
    if not config.reporting.enabled:
        return StageResult(data={"enabled": False})
    report = analysis_workspace / "report" / "wxt_pipeline_report.json"
    payload = {
        "target_id": inputs.target_name,
        "config": asdict(config),
        "stages": {
            name: {"outputs": result.outputs, "data": result.data}
            for name, result in context.items()
        },
        "environment": collect_runtime_environment(),
    }
    fits = context["fit"].data.get("fits", {})
    t90_fit = fits.get("t90", {})
    products = context["ogip_finalize"].data.get("products", {})
    native = context["pipeline_spectrum"].data
    fit_intervals: dict[str, dict[str, Any]] = {
        "pipeline": {
            "display_name": "输入目录原始 pipeline 整段观测谱",
            "description": f"原始 WXT pipeline GTI，源谱曝光 {native.get('source_exposure', 'N/A')} s",
            "significance": native.get("count_checks", {}).get("significance"),
        },
        "t100": {
            "display_name": "T100 时段谱",
            "description": "按自动 T100 起止时间抽取",
            "start_met": products.get("t100", {}).get("start"),
            "stop_met": products.get("t100", {}).get("stop"),
            "significance": products.get("t100", {}).get("count_checks", {}).get("significance"),
        },
        "t90": {
            "display_name": "T90 时段谱",
            "description": "按自动 T90 起止时间抽取",
            "start_met": products.get("t90", {}).get("start"),
            "stop_met": products.get("t90", {}).get("stop"),
            "significance": context["ogip_finalize"].data.get("count_checks", {}).get("significance"),
        },
    }
    for segment in context["bayesian_block_spectra"].data.get("segments", []):
        label = f"bb{int(segment['index']):03d}"
        fit_intervals[label] = {
            "display_name": f"时间分辨谱 {label}",
            "description": f"Bayesian-block 合并段，净计数 {float(segment['net_counts']):.4g}",
            "significance": segment.get("significance"),
            "start_met": segment.get("start"),
            "stop_met": segment.get("stop"),
        }
    threshold = config.flux_curve.detection_sigma
    for interval in fit_intervals.values():
        interval["count_band_keV"] = list(config.extraction.bands["full"].energy_range_keV)
        interval["detection_sigma"] = threshold
        interval["is_detection"] = passes_detection_threshold(interval["significance"], threshold)
    discover = context["discover"].data
    summary_payload = {
        "target_id": inputs.target_name,
        "candidate_id": _candidate_id(
            str(discover.get("obsid")),
            str(discover.get("detector")),
            discover.get("source_id"),
        ),
        "obsid": discover.get("obsid"),
        "detector": discover.get("detector"),
        "source_id": discover.get("source_id"),
        "ra_deg": inputs.ra_deg,
        "dec_deg": inputs.dec_deg,
        "t0": context["duration"].data.get("t0", {}),
        "duration": context["duration"].data,
        "t90_spectrum": {
            "start_met": context["duration"].data.get("t90_tstart"),
            "stop_met": context["duration"].data.get("t90_tstop"),
            "t0_met": context["duration"].data.get("t0", {}).get("mission_time_s"),
        },
        "t90_counts": context["ogip_finalize"].data.get("count_checks", {}),
        "galactic_absorption": context["galactic_absorption"].data,
        "fit": t90_fit,
        "fits": fits,
        "model_comparisons": context["fit"].data.get("model_comparisons", {}),
        "fit_intervals": fit_intervals,
        "integrated_fits": {
            label: fits.get(label, {})
            for label in ("pipeline", "t100")
        },
        "flux_curve": context["fluxcurve"].data,
        "energy_band": list(
            config.spectrum.fit_energy_range_keV or config.energy_range_keV
        ),
        "redshift": inputs.redshift,
        "outputs": {
            "report": str(report),
            "workspace": str(workspace),
            "spectrum_plot": next(
                iter(t90_fit.get("plot_fits") or []), None
            ),
            "flux_curve": context["fluxcurve"].outputs.get("plot_png")
            or context["fluxcurve"].outputs.get("ecsv"),
        },
    }
    report_dir = analysis_workspace / "report"
    report_dir.mkdir(parents=True, exist_ok=True)
    detail_text = render_observation_summary(summary_payload)
    detail_txt = report_dir / "summary_detail_zh.txt"
    detail_txt.write_text(detail_text + "\n", encoding="utf-8")

    wechat_messages = render_wechat_fit_messages(summary_payload)
    wechat_dir = report_dir / "wechat"
    wechat_dir.mkdir(parents=True, exist_ok=True)
    wechat_paths: dict[str, str] = {}
    for message_key, message in wechat_messages.items():
        safe_key = _safe_token(message_key)
        message_path = wechat_dir / f"{safe_key}_zh.txt"
        message_path.write_text(message + "\n", encoding="utf-8")
        wechat_paths[message_key] = str(message_path)

    summary_text = render_wxt_report(summary_payload)
    summary_txt = analysis_workspace / "report" / "summary_zh.txt"
    summary_txt.write_text(summary_text + "\n", encoding="utf-8")
    summary_payload["outputs"]["summary_detail_zh"] = str(detail_txt)
    summary_payload["outputs"]["summary_zh"] = str(summary_txt)
    summary_payload["outputs"]["wechat_messages"] = wechat_paths
    summary_json = write_json(report_dir / "summary.json", summary_payload)

    report_products = {
        "summary_json": str(summary_json),
        "summary_txt": str(summary_txt),
        "summary_detail_txt": str(detail_txt),
        **{f"wechat_{_safe_token(key)}": value for key, value in wechat_paths.items()},
    }
    payload["report_products"] = report_products
    payload["artifacts"] = build_artifact_index(
        {
            **{name: result.outputs for name, result in context.items()},
            "report_products": report_products,
        }
    )
    write_json(report, payload)
    if config.reporting.print_summary:
        print(summary_text)
    return StageResult(
        outputs={
            "report": str(report),
            "summary_json": str(summary_json),
            "summary_txt": str(summary_txt),
            "summary_detail_txt": str(detail_txt),
            **{
                f"wechat_{_safe_token(key)}": value
                for key, value in wechat_paths.items()
            },
        },
        data={
            "summary": summary_text,
            "summary_detail": detail_text,
            "wechat_messages": wechat_paths,
        },
    )
