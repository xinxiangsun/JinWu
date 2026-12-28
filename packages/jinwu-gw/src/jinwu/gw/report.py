"""Human-readable notice summaries, comparisons and follow-up products."""

from pathlib import Path

import numpy as np
from astropy.coordinates import SkyCoord
from jinwu.plotting.plotstyle import apply_style, paper_figsize
from jinwu.time import scalar_time
from jinwu.utils.provenance import jsonable

from .earth import saa_status
from .instruments import format_probability
from .models import CoverageResult, GWEvent, GWRunResult, Localization
from .skymap import credible_region, load_skymap


def _gbm_summary(coverage: CoverageResult) -> list[str]:
    """Describe the conditional geometry, keeping target and reference states distinct."""
    pos = coverage.metadata.get("poshist", {})
    state = coverage.metadata.get("geometry_state", {})
    predicted = coverage.status == "predicted_30_orbit"
    if coverage.status not in {"observed", "predicted_30_orbit"} or coverage.probability is None:
        reason = ", ".join(coverage.reasons) or "无可用姿态"
        return [f"- GBM 瞬时覆盖未知（{reason}），不能按零覆盖处理。"]
    label = f"{pos.get('orbit_count', 30)} 轨回推" if predicted else "实测 POSHIST"
    lines = [f"- **GBM {label}** · 目标 {coverage.target_time.utc.isot} UTC"]
    if predicted:
        lines.append(
            f"- 参考 {coverage.reference_time.utc.isot} UTC · 估计周期 {pos['period_s']:.3f} s"
            + (" · 仅单日估计，已降级" if pos.get("degraded") else "")
        )
    if coverage.geometry_probability is not None:
        lines.append(f"- 地球未遮挡区域包含 {coverage.geometry_probability:.2%} 的 GW 全天概率")
    if state:
        lines.append(
            f"- {'历史参考时刻' if predicted else '目标时刻'} SAA={state.get('saa')} · good={state.get('good')}"
        )
    if change := coverage.metadata.get("next_saa_transition"):
        a, b = change["reference_offsets_s"]
        origin = "历史参考时刻" if predicted else "目标时刻"
        action = "进入" if change["saa"] else "离开"
        lines.append(f"- {origin}后下一次{action} SAA 的采样区间 [{a:+.2f}, {b:+.2f}] s")
    lines.append(f"- 叠加状态和探测器角度筛选后为 {coverage.probability:.2%}")
    integrals = [coverage.metadata.get(key) for key in ("geometry_integral", "detector_integral")]
    if coverage.metadata.get("refinement_notes"):
        lines.append("- 精细积分回退到像元掩膜，请检查报告中的 refinement_notes。")
    if any(item and not item["converged"] for item in integrals):
        lines.append("- 边界积分未收敛，需增加 MOC 阶数复核。")
    if predicted:
        lines.append("- 历史姿态和状态仅供预判。当天 POSHIST 到齐后用 observed 复算。")
    lines.append("- 几何覆盖不能确认 TTE 在轨有效曝光或探测效率。")
    return lines


def event_summary(event: GWEvent, *, gbm: CoverageResult | None = None, checklist: bool = True) -> str:
    """Build a short Markdown shift handoff for one notice. No I/O or scheduling."""
    m = event.metadata
    heading = f"## {event.superevent_id} · {event.alert_type}"
    lines = [heading + (" · 演练" if event.is_test else "")]
    if event.is_test:
        lines.append("**仅供演练。隔离测试产物，不触发真实观测或通报。**")
    created = m.get("created") or m.get("time_created")
    lines.append(
        f"- 版本 {event.notice_version or '未提供'}"
        + (f" · 发布于 {created} UTC" if created and created != event.notice_version else "")
    )
    if event.notice_source:
        lines.append(f"- 公告 {event.notice_source}")
    if event.status == "retracted":
        lines.append("**已撤回。停止本候选的跟进，向值班组标记撤回，保留此前版本和分析记录。**")
        return "\n".join(lines)
    if event.event_time is not None:
        lines.append(f"- T₀ {event.event_time.utc.isot} UTC · GPS {event.event_time.gps:.6f} s")
    if gbm is not None:
        lines.extend(_gbm_summary(gbm))
    lines.extend(f"- {msg}" for msg in m.get("layer_warnings", ()))
    if "instantaneous_geometry" in m:
        regions = m["instantaneous_geometry"]
        if regions:
            lines.append("- T₀ 输入视场所含概率 " + " · ".join(f"{k}={v:.2%}" for k, v in regions.items()))
        else:
            lines.append("- 无可用于 T₀ 的带来源、时间戳的仪器视场，覆盖未知。")
    instruments = ", ".join(m.get("instruments") or ())
    source = [m.get(k) for k in ("group", "search", "pipeline")] + [instruments]
    if any(source):
        lines.append("- 触发 " + " / ".join(filter(None, source)))
    significant = m.get("significant")
    far = m.get("far")
    flag = {True: "true", False: "false", None: "未知"}.get(significant, "未知")
    if event.alert_type == "GWTC" and m.get("analysis"):
        lines.append(f"- {m['catalog']} · {m['analysis']}")
    else:
        lines.append(f"- significant={flag} · FAR " + (f"{far:.5g} Hz" if far is not None else "未提供"))
    for key, label in (("classification", "分类"), ("properties", "源性质（假设信号来自天体）")):
        if m.get(key):
            values = [f"{k}={v:.4g}" for k, v in sorted(m[key].items()) if v is not None]
            lines.append(f"- {label} " + " · ".join(values))
    if m.get("area90_deg2") is not None:
        lines.append(f"- GW 天区 50% / 90% 为 {m['area50_deg2']:.4g} / {m['area90_deg2']:.4g} 平方度")
    if m.get("distance_mpc") is not None:
        spread = f" ± {m['distance_std_mpc']:.4g}" if m.get("distance_std_mpc") is not None else ""
        lines.append(f"- 距离均值{'及标准差' if spread else ''} {m['distance_mpc']:.4g}{spread} Mpc")
    if m.get("map_sha256"):
        lines.append(f"- GW 天图 SHA-256 `{m['map_sha256']}`")
    elif not event.skymap_source:
        lines.append("- 还未读取 GW 天图，先核实本版定位。")
    if m.get("searched_prob") is not None:
        lines.append(f"- 输入候选位置的 searched_prob={m['searched_prob']:.5g}")
    if m.get("coverage"):
        lines.append("- 输入区域所含概率 " + " · ".join(f"{k}={v:.4g}" for k, v in m["coverage"]))
    ext = m.get("external_coinc")
    if ext:
        details = [str(ext[k]) for k in ("observatory", "search", "gcn_notice_id") if ext.get(k) is not None]
        if ext.get("time_difference") is not None:
            details.append(f"time_difference={ext['time_difference']:.5g} s")
        lines.append("- 外部符合 " + " · ".join(details))
        lines.append("- 复查同一外部事件时使用独立 GW 天图，避免用联合天图重复加权。")
    if event.is_test or not checklist:
        return "\n".join(lines)
    lines += ["", "### 值班复核"]
    if significant is False:
        lines.append("- 低显著性。先查独立触发和已有数据，可能没有后续人工审核公告。")
    elif event.alert_type in {"PRELIMINARY", "EARLYWARNING"}:
        lines.append("- 自动预警。先做可撤销的快速检查，跟踪 INITIAL 或 RETRACTION。")
    elif event.alert_type == "UPDATE":
        lines.append("- 对照上一版的 T₀、分类和天图，重算覆盖与候选排序。")
    if significant is None:
        lines.append("- 未提供显著性标志，先核对原公告。")
    lines.extend(
        [
            "- 先核对 T₀ 的 GBM 几何与其他仪器有时间标记的指向，再查同窗电磁公告。",
            "- 等 WXT、GBM、GECAM 事件数据到齐后复核 GTI、遮挡和背景，再搜索瞬时对应体。",
            "- 交接前复查 GraceDB 最新版，记录数据缺口和待复核项。",
        ]
    )
    return "\n".join(lines)


def coverage_summary(res: GWRunResult, instruments) -> str:
    """Describe the resolved epoch and conditional coverage, including gaps and model assumptions."""
    from dataclasses import replace

    meta = dict(res.event.metadata)
    for level, stats in res.credible_regions.items():
        meta[f"area{round(100 * float(level))}_deg2"] = stats["area_deg2"]
    lines = [event_summary(replace(res.event, metadata=meta), checklist=False)]
    if res.skipped_older:
        lines.append("- 收到旧公告，沿用较新的归档。")
    if res.event.status == "retracted" or not instruments:
        return "\n".join(lines)
    lines += ["", f"### 几何覆盖 · {res.provenance['display_time_utc']} UTC"]
    ep = res.provenance.get("ep", {})
    svom = res.provenance.get("svom", {})
    labels = {
        "GBM": {"observed": "实测 POSHIST", "predicted_30_orbit": "30 轨预测"}.get(
            res.coverages[0].status, "缺少可用姿态"
        ),
        "WXT": f"ObsID {ep['obs_id']}" if ep.get("obs_id") else (
            "输入图层" if res.probabilities.get("WXT") is not None else "缺少可用姿态或标定"
        ),
    }
    if res.coverages[0].status == "predicted_30_orbit":
        labels["GBM"] += f" · 参考 {res.coverages[0].reference_time.utc.isot} UTC"
    model = {"no_pointing": "缺少执行段指向", "no_orbit": "缺少可用轨道"}.get(
        svom.get("status"), f"几何模型 · ObsID {svom.get('obs_id')}"
    )
    rows = saa_status(res)
    if ep.get("status") == "telemetry_only":
        labels["WXT"] += " · 仅卫星状态，缺少标定"
    for name in instruments:
        status = rows.get(name, {})
        saa = {True: "区内", False: "区外", None: "未知"}[status.get("in_saa")]
        if status.get("basis") == "modeled":
            saa += " · 规划模型"
        elif status.get("basis") == "predicted_30_orbit":
            saa += " · 历史参考时刻"
        elif status.get("source") == "MKF.SAA":
            saa += " · MKF"
        lines.append(f"- {name}  {format_probability(res.probabilities.get(name))}（{labels.get(name, model)}，SAA {saa}）")
    if len(instruments) > 1:
        key = "_and_".join(instruments)
        area = res.area_deg2.get(key)
        suffix = f" · {area:.4g} 平方度" if area is not None else ""
        lines.append(f"- {' ∩ '.join(instruments)}  {format_probability(res.probabilities.get(key))}{suffix}")
    check = [k for k, v in sorted(res.moc_refinement.items()) if v["converged"] is False
             and (k in instruments or "_and_" in k)]
    if check:
        lines.append("- 边界积分达到上限仍未收敛，需提高 MOC 阶数复核 " + "、".join(check))
    if any("WXT orbit unavailable" in msg for msg in res.warnings):
        lines.append("- WXT 缺少轨道，视场尚未扣除地球遮挡。")
    if plan := res.provenance.get("ep_plan"):
        if plan["status"] == "planned":
            lines.append(f"- WXT 计划视场 {format_probability(plan['probability'])}，"
                         f"UTC [{plan['start_utc']}, {plan['end_utc']})，未计入实测或联合覆盖。")
        else:
            lines.append(f"- WXT 计划未知（{plan['reason']}）。")
    if any(c.footprint and c.footprint.metadata.get("simulated") for c in res.coverages):
        lines.append("- 包含模拟图层，仅用于验证。")
    lines.append("- 仅报告几何结果，未核实有效曝光，未执行能谱分析。")
    if res.current_run_id != res.run_id:
        lines.append("- 本次结果未替换当前产品。")
    return "\n".join(lines)


def circular_draft(event: GWEvent, coverage):
    """Draft an English coverage-only paragraph for human review. Never transmit."""
    if event.is_test or event.status != "active" or not event.skymap_source or not len(coverage):
        raise ValueError("need active event and completed pointings")
    if (
        not coverage.meta.get("skymap")
        or Path(coverage.meta["skymap"]).resolve() != Path(event.skymap_source).resolve()
    ):
        raise ValueError("coverage uses another sky map")
    instruments = ", ".join(sorted(set(coverage["instrument"])))
    return (
        f"DRAFT for review — {event.superevent_id}, {instruments} coverage\n\n"
        f"From {min(coverage['start_utc'])} to {max(coverage['stop_utc'])} UTC, "
        f"the union of the supplied {instruments} exposure masks covered "
        f"{100 * coverage['cumulative'][-1]:.4g}% of the full sky localization probability "
        f"({event.notice_version or event.superevent_id}). "
        "This integrated coverage does not establish prompt exposure or detection efficiency."
    )


def plot_changes(history):
    """Plot area and candidate/field probabilities in publication order."""
    import matplotlib.pyplot as plt

    apply_style()
    if not history:
        raise ValueError("at least one notice is required")
    keys = sorted({k for e in history for k, _ in e.metadata.get("coverage", [])})
    searched = any("searched_prob" in e.metadata for e in history)
    panels = 2 if keys or searched else 1
    fig, axes = plt.subplots(
        panels,
        1,
        sharex=True,
        squeeze=False,
        layout="constrained",
        figsize=paper_figsize((max(8, len(history) * 1.6), 6 if panels == 2 else 4)),
    )
    ax = axes[0, 0]
    for level in (50, 90):
        ax.plot([e.metadata.get(f"area{level}_deg2") for e in history], "o-", label=f"{level}%")
    ax.set(ylabel=r"Area (deg$^2$)", title=history[0].superevent_id, ylim=(0, None))
    ax.legend()
    if panels == 2:
        bx = axes[1, 0]
        for key in keys:
            bx.plot([dict(e.metadata.get("coverage", [])).get(key) for e in history], "o-", label=key)
        if searched:
            bx.plot(
                [e.metadata.get("searched_prob") for e in history], "s--", label="Candidate credible level"
            )
        bx.set_ylabel("Probability")
        bx.legend()
    labels = []
    for event in history:
        label = event.alert_type.title()
        if created := event.metadata.get("created"):
            label += "\n" + scalar_time(created).utc.strftime("%m-%d %H:%M:%S")
        elif event.notice_version:
            label += "\n" + event.notice_version
        labels.append(label)
    axes[-1, 0].set_xticks(range(len(history)), labels)
    axes[-1, 0].set_xlabel("Notice time (UTC)")
    return fig


def _save_png(fig, path):
    import matplotlib.pyplot as plt
    from jinwu.plotting.plotstyle import save_figure

    try:
        return str(save_figure(fig, path, formats=("png",), dpi=200, bbox_inches=None)["png"])
    finally:
        plt.close(fig)


def plot_matches(matches, output):
    """Plot mapped EM targets grouped by GW map. Only create new PNG files."""
    from jinwu.coordination import plot_sky_coverage

    root = Path(output)
    root.mkdir(parents=True, exist_ok=False)
    paths = []
    paths_in_table = np.asarray(np.ma.filled(matches["map_path"], ""))
    for i, path in enumerate(sorted(set(paths_in_table) - {""})):
        rows = matches[matches["map_path"] == path]
        locations = [
            Localization(str(r["target"]), SkyCoord(r["ra_deg"], r["dec_deg"], unit="deg")) for r in rows
        ]
        fig, ax = plot_sky_coverage(skymap=load_skymap(path), localizations=locations)
        ax.set_title(str(rows[0]["superevent_id"]))
        paths.append(_save_png(fig, root / f"match_{i}"))
    return paths


def write_followup(skymap, fields, *, time, output):
    """Write ECSV, unobserved 90% MOC FITS and PNGs, returning the coverage table.

    The integration is run once. Each panel is drawn from the same time and
    field selection. The caller chooses a new directory for every report.
    """
    from jinwu.coordination import (
        coverage_history,
        plot_coverage_timeline,
        plot_cumulative_coverage,
        plot_sky_coverage,
        simultaneous_coverage,
    )

    fields = list(fields)
    table, union = coverage_history(skymap, fields, time=time)
    table.meta["fixed_fields_at_trigger"] = simultaneous_coverage(skymap, fields, time=time)
    root = Path(output)
    root.mkdir(parents=True, exist_ok=False)
    table.write(root / "coverage.ecsv")
    credible_region(skymap).difference(union).save(root / "remaining90.fits", format="fits")
    windows = {}
    for f in fields:
        windows.setdefault(f.footprint.instrument, []).extend(f.intervals)

    fig, _ = plot_sky_coverage(skymap=skymap, footprints=[f.footprint for f in fields])
    _save_png(fig, root / "sky")
    fig, _ = plot_coverage_timeline(windows, t0=scalar_time(time))
    _save_png(fig, root / "timeline")
    fig, _ = plot_cumulative_coverage(table)
    _save_png(fig, root / "cumulative")
    return table


def coverage_table(result):
    """Summarize probabilities, statuses, source records and relative MOC paths for ECSV."""
    import astropy.units as u
    from astropy.table import MaskedColumn, Table

    gbm = result.coverages[0]
    table = Table(masked=True)
    names = list(result.probabilities)
    table["instrument"] = names
    table["probability"] = MaskedColumn(
        [result.probabilities[k] or 0. for k in names],
        mask=[result.probabilities[k] is None for k in names],
    )
    table["area_deg2"] = MaskedColumn(
        [result.area_deg2.get(k) or 0. for k in names],
        mask=[result.area_deg2.get(k) is None for k in names], unit=u.deg**2,
    )
    status, source, masks = [], [], result.provenance.get("masks", {})
    svom = result.provenance.get("svom", {})
    model_keys = set(svom.get("model_keys", ()))
    for name in names:
        use_gbm = name == "GBM" or name.startswith("GBM_")
        components = set(name.split("_and_"))
        modeled = name in model_keys
        if result.event.status == "retracted":
            tag = "not_run"
        elif result.probabilities[name] is None:
            tag = "unknown"
        elif modeled:
            tag = "modeled+predicted_30_orbit" if use_gbm and gbm.status == "predicted_30_orbit" else "modeled"
        else:
            tag = gbm.status if use_gbm else "provided"
        status.append(tag)
        refs = [gbm.source] if use_gbm and gbm.source else []
        if modeled:
            if name != "SVOM_unblocked" and "afst_source" in svom:
                refs.append(f"{svom['afst_source']} / {svom['obs_id']}")
            if not name.endswith("_fov") and "earth" in svom:
                refs.append(svom["earth"]["source"])
        for item in result.coverages[1:]:
            key = item.footprint.instrument.upper()
            if item.status == "provided" and (
                components.intersection((key, item.instrument, "layers")) or ("EP" in components and key in {"FXT", "WXT"})
            ):
                refs.append(item.source)
        source.append(" | ".join(dict.fromkeys(refs)))
    table["status"] = status
    if "ep_plan" in result.provenance:
        table.meta["ep_plan"] = result.provenance["ep_plan"]
    if rows := result.provenance.get("saa"):
        table.meta["saa"] = rows
        flags = [rows.get(key, {}).get("in_saa") for key in names]
        table["in_saa"] = MaskedColumn([bool(v) for v in flags], mask=[v is None for v in flags])
        table["saa_basis"] = [rows.get(key, {}).get("basis", "") for key in names]
    if svom:
        table.meta["svom"] = {k: v for k, v in svom.items() if k != "model_keys"}
    if "WXT" in result.probabilities or svom:
        pointings = {item.instrument: (item.footprint.center.ra.deg, item.footprint.center.dec.deg)
                     for item in result.coverages[1:] if item.footprint.kind == "wxt_geometry"}
        pointings.update(svom.get("grm_axes_deg", {}))
        if "boresight_deg" in svom:
            pointings["ECLAIRs"] = svom["boresight_deg"]
        for index, axis in enumerate(("ra", "dec")):
            table["pointing_" + axis] = MaskedColumn(
                [pointings[k][index] if k in pointings else 0. for k in names],
                mask=[k not in pointings for k in names], unit=u.deg,
            )
    if "WXT" in result.probabilities:
        if "ep" in result.provenance:
            table.meta["ep"] = result.provenance["ep"]
        table.meta.update(wxt_live_exposure="unknown",
                          wxt_earth_cut=sorted({f.metadata["visible_only"] for f in (c.footprint for c in result.coverages) if f and f.kind == "wxt_geometry"}),
                          wxt_warnings=[msg for msg in result.warnings if msg.startswith("WXT")])
    for column in ("geometry_probability", "geometric_probability", "state_probability"):
        value = getattr(gbm, column)
        table[column] = MaskedColumn([value or 0. for _ in names],
                                     mask=[k != "GBM" or value is None for k in names])
    table["moc_order"] = MaskedColumn(
        [result.moc_refinement.get(k, result.moc_refinement.get("field:" + k, {})).get("order", 0) for k in names],
        mask=[k not in masks for k in names],
    )
    table["convergence"] = [
        {True: "converged", False: "limit", None: "native"}[
            result.moc_refinement.get(k, result.moc_refinement.get("field:" + k, {})).get("converged")
        ] if k in masks else "unknown" for k in names
    ]
    table["source"] = source
    table["mask"] = [masks.get(k, "") for k in names]
    table.meta["excluded_layers"] = [
        dict(name=item.instrument, status=item.status, reasons=list(item.reasons), source=item.source)
        for item in result.coverages[1:] if item.status != "provided"
    ]
    table.meta["gbm_reasons"] = list(gbm.reasons)
    table.meta.update(event=result.event.superevent_id, target_utc=result.provenance["display_time_utc"],
                      reference_utc=gbm.reference_time.utc.isot if gbm.reference_time is not None else None,
                      map_sha256=result.provenance.get("sha256"), coverage_basis="geometry_only",
                      notice_version=result.event.notice_version, credible_regions=result.credible_regions,
                      gbm_status=gbm.status, poshist_sha256=gbm.metadata.get("poshist", {}).get("sha256"),
                      spectral_analysis="not_run", event_processing="not_run")
    # Astropy 6.1 can emit NumPy 2 reprs such as np.float64(...) in ECSV YAML.
    table.meta = jsonable(table.meta)
    return table
