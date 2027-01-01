"""WXT observation and per-candidate summaries from saved pipeline records."""

from __future__ import annotations

from collections.abc import Mapping
from math import isfinite
from typing import Any

from jinwu.spectral.parameters import _fit_point

from .spectral import _estimate_text, _flux_text, _model, _profile_note, _shape_terms
from .ta import render_ta_report
from .timing import _duration_text
from .values import format_fit_statistic, format_parameter


def _wxt_spectrum(payload):
    """Take an adopted integrated fit. A trigger is not necessarily the T100 start."""
    duration = payload.get("duration") or {}
    t0 = payload.get("t0") or duration.get("t0") or {}
    row = {"instrument": "WXT", "obsid": payload.get("obsid"), "status": payload.get("status")}
    if duration.get("t100_tstart") is not None and isfinite(duration["t100_tstart"]):
        from jinwu.time import Time

        row["start_utc"] = Time(duration["t100_tstart"], format="ep").utc.isot
    elif t0.get("source") in {"t100_start", "T100 start"}:
        row["start_utc"] = t0.get("utc")
    if (value := duration.get("t100")) is not None and isfinite(value):
        row["duration_s"] = value
    fits = _fits(payload)
    for key in ("t100", "t90", "pipeline"):
        if fits.get(key):
            row.update(segment=key.upper() if key != "pipeline" else key, fit=_fit_point(fits[key]))
            break
    return row


def _fits(payload):
    fits = dict(payload.get("fits") or {})
    if payload.get("fit"):
        fits.setdefault("t90", payload["fit"])
    for label, fit in (payload.get("integrated_fits") or {}).items():
        if fit:
            fits.setdefault(label, fit)
    return fits


def render_wxt_report(payload: Mapping[str, Any]) -> str:
    """Return a single copy-ready WXT briefing, preferring T100, T90, then the full observation."""
    row = _wxt_spectrum(payload)
    text = render_ta_report(
        {"briefing": {"name": payload.get("target_id") or payload.get("candidate_id"), "spectra": [row]}}
    )
    interval = (payload.get("fit_intervals") or {}).get(row.get("segment", "").lower(), {})
    if interval.get("is_detection") is False and (note := _detection_note(interval)):
        text += "\n" + note
    return text


def _detection_note(interval):
    """Report the recorded count test separately from the spectral estimate."""
    if "is_detection" not in interval:
        return ""
    significance = interval.get("significance")
    if significance is None or not isfinite(significance):
        return "该时段缺少可核验的 ON/OFF 计数，未做探测判定。"
    lo, hi = interval["count_band_keV"]
    state = "超过" if interval["is_detection"] else "未超过"
    return (f"{lo:g}–{hi:g} keV 计数的局部 Li & Ma 显著性为 {significance:.3g}σ，"
            f"{state} {interval['detection_sigma']:g}σ 探测阈值。")


def _labels(keys):
    preferred = ["pipeline", "t100", "t90"]
    return [k for k in preferred if k in keys] + sorted(set(keys).difference(preferred))


def _interval_name(label, interval):
    return interval.get("display_name") or {
        "pipeline": "整段观测谱",
        "t100": "T100 时段谱",
        "t90": "T90 时段谱",
    }.get(label, f"时间分辨谱 {label}")


def _fit_interval_text(interval, t0_met):
    description = interval.get("description") or ""
    start, stop = interval.get("start_met"), interval.get("stop_met")
    if start is None or stop is None:
        return description or "时间范围未记录"
    text = f"MET {float(start):.3f}-{float(stop):.3f} s"
    if t0_met is not None:
        text += f"，相对 T0 为 {float(start) - float(t0_met):+.3f} 至 {float(stop) - float(t0_met):+.3f} s"
    return f"{description}，{text}" if description else text


def _fit_line(fit, metrics=None):
    fit = _fit_point(fit)
    _, mode, model = _model(fit)
    if mode == "zero" and model:
        model = "*".join(part for part in model.split("*") if part.strip().lower() != "ztbabs")
    parts = [model or "模型未记录", *_shape_terms(fit, technical=True)]
    for key, parameter in (fit.get("parameters") or {}).items():
        if key.lower() in ("ztbabs.nh", "tbabs.nh") and not (mode == "zero" and key.lower() == "ztbabs.nh"):
            value = _estimate_text(parameter, fit)
            if value:
                parts.append(f"{key}={value} ×10²² cm⁻²")
    for key, value in (fit.get("derived_parameters") or {}).items():
        if key in {"rest_kT_keV", "rest_break_energy_keV"} and value is not None:
            parts.append(f"{key}={value:.4g}")
    if fit.get("shared_absorption_only") and len(fit.get("per_group") or ()) > 1 and not fit.get("group_index"):
        parts = [model or "联合拟合", "分组参数及流量见各时段"]
    elif flux := _flux_text(fit, "unabsorbed", technical=True):
        parts.append(flux)
    stats = fit.get("statistics") or {}
    if stats.get("value") is not None and isfinite(stats["value"]):
        method = fit.get("effective_statistic") or stats.get("method") or "stat"
        parts.append(format_fit_statistic(method, stats["value"], stats.get("dof")))
    metrics = metrics or fit.get("metrics") or {}
    for key, label in (
        ("aic", "AIC"),
        ("aicc", "AICc"),
        ("bic", "BIC"),
        ("delta", "Delta"),
        ("akaike_weight", "weight"),
        ("logz", "logZ"),
    ):
        if metrics.get(key) is not None:
            parts.append(f"{label}={metrics[key]:.4g}")
    return "；".join(parts) + "。"


def render_wechat_fit_messages(payload: Mapping[str, Any]) -> dict[str, str]:
    """Render individual Chinese WXT messages keyed by interval__candidate.

    Keep candidate and failed fits distinct from the adopted fit. For a short
    message about the observation as a whole, use render_wxt_report.
    """
    fits = _fits(payload)
    comparisons = payload.get("model_comparisons") or {}
    target = payload.get("target_id") or payload.get("candidate_id") or "该暂现源"
    messages = {}
    for label in _labels(set(fits) | set(comparisons)):
        comparison = comparisons.get(label) or {}
        adopted = comparison.get("adopted_key") or (fits.get(label) or {}).get("model_key")
        candidates = dict(comparison.get("candidates") or {})
        if fits.get(label):
            adopted = adopted or "selected"
            candidates.setdefault(adopted, fits[label])
        failures = comparison.get("failures") or {}
        keys = dict.fromkeys([adopted, *(comparison.get("ranking") or ()), *candidates, *failures])
        interval = (payload.get("fit_intervals") or {}).get(label) or {}
        name = _interval_name(label, interval)
        for key in filter(None, keys):
            fit = candidates.get(key)
            if fit:
                state = "自动采用" if key == adopted else "候选对比"
                line = _fit_line(fit, (comparison.get("metrics") or {}).get(key))
                text = f"各位好，{target} 的 WXT {name}（{state}）拟合结果如下。\n{line}"
                if note := _detection_note(interval):
                    text += "\n" + note
                if note := _profile_note(_fit_point(fit)):
                    text += "\n" + note
            else:
                text = f"{target} 的 WXT {name}候选模型 {key} 拟合失败，{failures.get(key) or '未记录原因'}。"
            messages[f"{label}__{key}"] = text
    return messages or {"event__no_fit": render_wxt_report(payload)}


def render_observation_summary(payload: Mapping[str, Any]) -> str:
    """Render a detailed WXT report with intervals, parameters and model comparison."""
    fits = _fits(payload)
    comparisons = payload.get("model_comparisons") or {}
    t0, duration = payload.get("t0") or {}, payload.get("duration") or {}
    counts, nh = payload.get("t90_counts") or {}, payload.get("galactic_absorption") or {}
    lines = [
        render_wxt_report(payload),
        "",
        f"ObsID {payload.get('obsid', 'N/A')}，{payload.get('detector', 'N/A')}，候选编号 {payload.get('candidate_id', 'N/A')}。",
        f"T0={t0.get('utc', 'N/A')} UTC，MET {t0.get('mission_time_s', 'N/A')} s，来源 {t0.get('source', 'N/A')}。",
    ]
    if duration:
        lines.append("，".join(_duration_text(duration, key) for key in ("t100", "t90", "t50")) + "。")
    if counts:
        lines.append(
            f"T90 内 N_on={counts.get('n_on')}，N_off={counts.get('n_off')}，alpha={counts.get('alpha')}，"
            f"净计数={counts.get('net_counts')}，signed Li & Ma 显著性={counts.get('significance')} sigma。"
        )
    lines.append(f"拟合能段 {payload.get('energy_band', 'N/A')} keV，红移 z={payload.get('redshift', 'N/A')}。")
    if nh:
        lines.append(
            f"银河系吸收参考值 {nh.get('nhtot_weighted_cm2', 'N/A')} cm^-2，"
            f"TBabs.nH={nh.get('tbabs_nh_1e22', 'N/A')} ×10²² cm⁻²。"
        )
    for label in _labels(set(fits) | set(comparisons)):
        fit = fits.get(label) or {}
        interval = (payload.get("fit_intervals") or {}).get(label) or {}
        comparison = comparisons.get(label) or {}
        lines.extend(
            [
                "",
                f"【{_interval_name(label, interval)}】",
                _fit_interval_text(interval, t0.get("mission_time_s")) + "。",
            ]
        )
        if fit:
            if note := _detection_note(interval):
                lines.append(note)
            audit = fit.get("fit_counts") or {}
            if audit.get("available"):
                native, used = audit["native"], audit["used"]
                low, high = audit["band_keV"]
                lines.append(
                    f"{low:g}–{high:g} keV 带内原始 ON/OFF 为 {native['on']}/{native['off']}，"
                    f"XSPEC 使用 {audit['groups']} 组，ON/OFF 为 {used['on']}/{used['off']}。"
                )
                for flag, counts in audit["excluded_by_quality"].items():
                    if counts["on"] or counts["off"]:
                        lines.append(f"QUALITY={flag} 排除 ON/OFF {counts['on']}/{counts['off']}。")
                excluded = audit["excluded_by_energy"]
                if excluded["on"] or excluded["off"]:
                    lines.append(f"分组后能段筛选排除带内 ON/OFF {excluded['on']}/{excluded['off']}。")
            key = fit.get("model_key") or comparison.get("adopted_key") or fit.get("model", "N/A")
            lines.extend(
                [f"自动采用 {key}，理由为 {comparison.get('adopted_reason', '单模型拟合')}。", _fit_line(fit)]
            )
            if note := _profile_note(_fit_point(fit)):
                lines.append(note)
        else:
            lines.append(f"未获得可采用的拟合，{comparison.get('adopted_reason') or '原因未记录'}。")
        candidates = comparison.get("candidates") or {}
        if candidates:
            lines.append("候选模型比较：")
            for key in comparison.get("ranking") or candidates:
                metrics = (comparison.get("metrics") or {}).get(key)
                lines.append(f"  {key}：{_fit_line(candidates[key], metrics)}")
        for key, failure in (comparison.get("failures") or {}).items():
            lines.append(f"  {key} 拟合失败：{failure}")
    peak = (payload.get("flux_curve") or {}).get("quicklook_peak_flux")
    if peak is not None and isfinite(peak):
        number = format_parameter(None, peak, unit="erg cm-2 s-1")
        lines.extend(["", f"按 T90 谱形换算的 quicklook 峰值流量约为 {number}，仅用于快速浏览。"])
    if payload.get("redshift") == 0:
        lines.append("z=0 时，zTBabs.nH 表示局域额外吸收，不能直接解释为宿主系柱密度。")
    return "\n".join(lines)
