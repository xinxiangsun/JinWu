"""Render EP observation summaries and fit messages."""
from __future__ import annotations

from jinwu.spectral.parameters import _parameter

import math
from typing import Any, Mapping
import numpy as np


_XRAY_MODEL_EXPRESSIONS = {
    "powerlaw_free_nh": "tbabs*ztbabs*cflux*powerlaw",
    "powerlaw_nh0": "tbabs*ztbabs*cflux*powerlaw",
    "apec": "cflux*apec",
    "bbody_free_nh": "tbabs*ztbabs*cflux*bbody",
    "bbody_nh0": "tbabs*ztbabs*cflux*bbody",
    "bknpower_free_nh": "tbabs*ztbabs*cflux*bknpower",
    "bknpower_nh0": "tbabs*ztbabs*cflux*bknpower",
}


def _value_error(
    parameters: Mapping[str, Any],
    suffix: str,
    *,
    include_errors: bool = True,
) -> str:
    parameter = _parameter(parameters, suffix)
    if not parameter:
        return "N/A"
    value = float(parameter["value"])
    lo = parameter.get("error_lo")
    hi = parameter.get("error_hi")
    if not include_errors or lo is None or hi is None:
        return f"{value:.4g}"
    return f"{value:.4g} (-{float(lo):.3g}/+{float(hi):.3g})"


def _profile_errors_available(fit: Mapping[str, Any]) -> bool:
    settings = fit.get("xspec_settings") or {}
    if settings.get("profile_errors_succeeded") is False:
        return False
    warnings = [str(item).lower() for item in fit.get("warnings") or ()]
    return not any("error calculation failed" in item for item in warnings)


def _wechat_profile_error_text(fit: Mapping[str, Any]) -> str:
    """Describe XSPEC ``error`` intervals without inventing their confidence."""

    settings = fit.get("xspec_settings") or {}
    if settings.get("calculate_errors") is False:
        return "XSPEC `error` 未启用；以下仅为 best-fit，未报告 profile 误差。"
    if settings.get("profile_errors_succeeded") is False:
        return "XSPEC `error` 未成功；以下仅为 best-fit，未报告 profile 误差。"
    delta = settings.get("error_delta_stat")
    confidence = settings.get("profile_confidence")
    sigma = settings.get("profile_sigma")
    try:
        delta_value = float(delta)
    except (TypeError, ValueError):
        return "参数误差来自 XSPEC `error`；历史结果未记录其置信水平。"
    if sigma == 1.0 or np.isclose(delta_value, 1.0):
        return (
            "以下自由参数及未吸收流量误差均为 XSPEC `error` 单参数 profile "
            "1σ（ΔC/ΔW=1.0，68.3%）。"
        )
    if confidence is not None:
        try:
            return (
                "以下自由参数及未吸收流量误差均为 XSPEC `error` 单参数 profile "
                f"{100.0 * float(confidence):.3g}%（ΔC/ΔW={delta_value:g}）。"
            )
        except (TypeError, ValueError):
            pass
    return (
        "以下自由参数及未吸收流量误差均为 XSPEC `error` 单参数 profile "
        f"（ΔC/ΔW={delta_value:g}；未映射为标准置信水平）。"
    )


def _compact_scientific_measurement(
    value: float,
    error_low: float | None = None,
    error_high: float | None = None,
) -> str:
    """Format a flux as ``1.2(-0.4/+0.6)e-10`` for short reports."""

    if not np.isfinite(value):
        return "N/A"
    if value == 0.0:
        return "0"
    exponent = int(math.floor(math.log10(abs(value))))
    scale = 10.0**exponent
    central = value / scale
    if (
        error_low is not None
        and error_high is not None
        and np.isfinite(error_low)
        and np.isfinite(error_high)
        and error_low >= 0.0
        and error_high >= 0.0
    ):
        return (
            f"{central:.3g}(-{error_low / scale:.2g}/+{error_high / scale:.2g})"
            f"e{exponent:d}"
        )
    return f"{central:.3g}e{exponent:d}"


def _fit_flux_text(fit: Mapping[str, Any], *, include_errors: bool) -> str:
    parameters = fit.get("parameters") or {}
    flux = _parameter(parameters, "cflux.lg10flux")
    if not flux:
        return "未吸收流量=N/A"
    label = "未吸收流量"
    try:
        emin = float((_parameter(parameters, "cflux.emin") or {})["value"])
        emax = float((_parameter(parameters, "cflux.emax") or {})["value"])
    except (KeyError, TypeError, ValueError):
        pass
    else:
        if 0.0 < emin < emax and math.isfinite(emax):
            label = f"{emin:g}-{emax:g} keV {label}"
    value = float(flux["value"])
    central = 10.0**value
    lo = flux.get("error_lo")
    hi = flux.get("error_hi")
    if include_errors and lo is not None and hi is not None:
        error_low = central - 10.0 ** (value - float(lo))
        error_high = 10.0 ** (value + float(hi)) - central
        measurement = _compact_scientific_measurement(central, error_low, error_high)
    else:
        measurement = _compact_scientific_measurement(central)
    return f"{label}={measurement}"


def _fit_interval_text(interval: Mapping[str, Any], t0_met: Any) -> str:
    description = str(interval.get("description") or "").strip()
    start = interval.get("start_met")
    stop = interval.get("stop_met")
    try:
        start_value = float(start)
        stop_value = float(stop)
    except (TypeError, ValueError):
        return description or "时间范围未记录"
    text = f"MET {start_value:.3f}-{stop_value:.3f} s"
    try:
        zero = float(t0_met)
    except (TypeError, ValueError):
        zero = math.nan
    if np.isfinite(zero):
        text += f"，相对 T0 为 {start_value - zero:+.3f} 至 {stop_value - zero:+.3f} s"
    return f"{description}；{text}" if description else text


def _xray_shape_parameter_text(
    fit: Mapping[str, Any],
    *,
    include_errors: bool,
) -> str:
    parameters = fit.get("parameters") or {}
    family = str(fit.get("model_family") or "").lower()
    if family == "apec" or _parameter(parameters, "apec.kt"):
        return f"apec.kT={_value_error(parameters, 'apec.kt', include_errors=include_errors)} keV"
    if family == "bbody" or _parameter(parameters, "bbody.kt"):
        text = f"bbody.kT={_value_error(parameters, 'bbody.kt', include_errors=include_errors)} keV"
        rest = (fit.get("derived_parameters") or {}).get("rest_kT_keV")
        return text + (f"；rest-frame kT={float(rest):.4g} keV" if rest is not None else "")
    if family == "bknpower" or _parameter(parameters, "bknpower.breake"):
        text = (
            f"PhoIndx1={_value_error(parameters, 'bknpower.phoindx1', include_errors=include_errors)}；"
            f"BreakE={_value_error(parameters, 'bknpower.breake', include_errors=include_errors)} keV；"
            f"PhoIndx2={_value_error(parameters, 'bknpower.phoindx2', include_errors=include_errors)}"
        )
        rest = (fit.get("derived_parameters") or {}).get("rest_break_energy_keV")
        return text + (f"；rest-frame BreakE={float(rest):.4g} keV" if rest is not None else "")
    return f"PhoIndex={_value_error(parameters, 'powerlaw.phoindex', include_errors=include_errors)}"


def _display_xray_model_expression(
    fit: Mapping[str, Any],
    candidate_key: str,
) -> str:
    """Return a reader-facing model expression without neutral nH=0 terms."""

    expression = str(
        fit.get("model")
        or _XRAY_MODEL_EXPRESSIONS.get(candidate_key)
        or candidate_key
        or "N/A"
    )
    absorption_mode = str(fit.get("absorption_mode") or "").lower()
    if absorption_mode == "zero" or candidate_key.lower().endswith("_nh0"):
        expression = "*".join(
            part for part in expression.split("*") if part.strip().lower() != "ztbabs"
        )
    canonical = {
        "tbabs": "TBabs",
        "ztbabs": "zTBabs",
        "cflux": "cflux",
        "powerlaw": "powerlaw",
        "bbody": "bbody",
        "bknpower": "bknpower",
        "apec": "apec",
    }
    return "*".join(
        canonical.get(part.strip().lower(), part.strip())
        for part in expression.split("*")
    )


def _wechat_duration_text(duration: Mapping[str, Any], key: str) -> str:
    value = duration.get(key)
    if value is None:
        return "N/A"
    error = np.asarray(duration.get(f"{key}_err", []), dtype=float).reshape(-1)
    if error.size >= 2 and np.all(np.isfinite(error[:2])):
        return f"{float(value):.4g} (-{abs(error[0]):.3g}/+{abs(error[1]):.3g}) s"
    return f"{float(value):.4g} s"


def _wechat_t0_source(value: Any) -> str:
    source = str(value or "N/A").strip()
    aliases = {
        "t100 start": "T100时段开始时间",
        "t100_start": "T100时段开始时间",
        "t100时段开始": "T100时段开始时间",
        "external trigger": "外部触发时间",
        "trigger_time_utc": "外部触发时间",
    }
    return aliases.get(source.lower(), source)


def _wechat_number(value: Any, *, decimals: int = 2) -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "N/A" if value is None else str(value)
    if not np.isfinite(number):
        return "N/A"
    return f"{number:.{decimals}f}"


def _wechat_interval_name(label: str, interval: Mapping[str, Any]) -> str:
    defaults = {
        "pipeline": "输入目录原始 pipeline 整段观测",
        "t100": "T100时段",
        "t90": "T90时段",
    }
    if label in defaults:
        return defaults[label]
    display = str(interval.get("display_name") or "").strip()
    if display:
        return display.removesuffix("谱").strip()
    if label.startswith("bb"):
        return f"Bayesian-block 时间分辨时段 {label}"
    return f"{label}时段"


def _wechat_shape_text(fit: Mapping[str, Any], *, include_errors: bool) -> str:
    parameters = fit.get("parameters") or {}
    family = str(fit.get("model_family") or "").lower()
    if family == "apec" or _parameter(parameters, "apec.kt"):
        value = _value_error(parameters, "apec.kt", include_errors=include_errors)
        return f"等离子体温度 kT={value} keV"
    if family == "bbody" or _parameter(parameters, "bbody.kt"):
        value = _value_error(parameters, "bbody.kt", include_errors=include_errors)
        return f"黑体温度 kT={value} keV"
    if family == "bknpower" or _parameter(parameters, "bknpower.breake"):
        return (
            f"低能谱指数={_value_error(parameters, 'bknpower.phoindx1', include_errors=include_errors)}，"
            f"折断能={_value_error(parameters, 'bknpower.breake', include_errors=include_errors)} keV，"
            f"高能谱指数={_value_error(parameters, 'bknpower.phoindx2', include_errors=include_errors)}"
        )
    return f"谱指数={_value_error(parameters, 'powerlaw.phoindex', include_errors=include_errors)}"


def _wechat_statistic_name(value: Any) -> str:
    key = str(value or "stat").lower()
    return {
        "wstat": "W-stat",
        "cstat": "C-stat",
        "chi": "chi-square",
        "chi2": "chi-square",
    }.get(key, str(value or "stat"))


def _wechat_common_lines(payload: Mapping[str, Any]) -> list[str]:
    duration = payload.get("duration") or {}
    counts = payload.get("t90_counts") or {}
    t0 = payload.get("t0") or {}
    target_id = str(payload.get("target_id") or "未命名暂现源")
    candidate_id = str(payload.get("candidate_id") or target_id)
    mission_time = _wechat_number(t0.get("mission_time_s"), decimals=3)
    lines = [
        (
            f"各位好，本次 WXT 数据中发现一例疑似短时标暂现源 {candidate_id}"
            f"（ObsID {payload.get('obsid', 'N/A')}，{payload.get('detector', 'N/A')}）。"
        ),
        "",
        (
            f"暂现活动开始时间约为 {t0.get('utc') or 'N/A'}（UTC；"
            f"MET {mission_time} s；"
            f"T0 来源：{_wechat_t0_source(t0.get('source'))}）。"
            f"时标分析得到 T100={_wechat_duration_text(duration, 't100')}，"
            f"T90={_wechat_duration_text(duration, 't90')}，"
            f"T50={_wechat_duration_text(duration, 't50')}。"
            f"T90 内净计数={_wechat_number(counts.get('net_counts'))}，"
            f"Li & Ma 显著性={_wechat_number(counts.get('significance'))}。"
        ),
    ]
    return lines


def _render_wechat_fit_message(
    payload: Mapping[str, Any],
    *,
    label: str,
    candidate_key: str,
    fit: Mapping[str, Any] | None,
    adopted: bool,
    failure: str | None = None,
) -> str:
    lines = _wechat_common_lines(payload)
    interval = (payload.get("fit_intervals") or {}).get(label) or {}
    interval_name = _wechat_interval_name(label, interval)
    target_id = str(payload.get("target_id") or "未命名暂现源")
    energy_band = payload.get("energy_band") or "N/A"
    if isinstance(energy_band, (tuple, list)) and len(energy_band) >= 2:
        energy_text = f"[{float(energy_band[0]):g}, {float(energy_band[1]):.1f}]"
    else:
        energy_text = str(energy_band)

    if fit is None:
        expression = _display_xray_model_expression({}, candidate_key)
        lines.extend(
            [
                (
                    f"采用{interval_name}数据拟合候选模型 {expression} 时失败："
                    f"{failure or '未记录失败原因'}。该候选未参与自动模型选择。"
                ),
                "",
                f"暂命名为 {target_id}。",
            ]
        )
        return "\n".join(lines)

    errors_ok = _profile_errors_available(fit)
    expression = _display_xray_model_expression(fit, candidate_key)
    model_status = "该时段自动采用模型" if adopted else "候选对比模型"
    lines.append(
        f"采用{interval_name}数据进行拟合；模型为 {expression}，"
        f"拟合能段为 {energy_text} keV（{model_status}）。"
    )
    lines.append(_wechat_profile_error_text(fit))

    nh = payload.get("galactic_absorption") or {}
    family = str(fit.get("model_family") or "").lower()
    absorption_mode = str(fit.get("absorption_mode") or "").lower()
    if family == "apec" or candidate_key == "apec":
        absorption_text = "该 APEC 候选按定义不包含银河系或本征吸收。"
    else:
        try:
            nh_cm2 = _compact_scientific_measurement(float(nh["nhtot_weighted_cm2"]))
        except (KeyError, TypeError, ValueError):
            nh_cm2 = "N/A"
        absorption_text = (
            f"银河系 nH 固定为 {nh_cm2} cm^-2"
            f"（TBabs.nH={nh.get('tbabs_nh_1e22', 'N/A')} x10^22 cm^-2）"
        )
        if absorption_mode == "zero" or candidate_key.endswith("_nh0"):
            absorption_text += "，本征吸收固定为 0。"
        else:
            intrinsic_nh = _value_error(
                fit.get("parameters") or {},
                "ztbabs.nh",
                include_errors=errors_ok,
            )
            absorption_text += (
                f"，本征 nH={intrinsic_nh} "
                "x10^22 cm^-2。"
            )

    stats = fit.get("statistics") or {}
    metrics = fit.get("metrics") or {}
    comparison_metrics = (
        ((payload.get("model_comparisons") or {}).get(label) or {}).get("metrics") or {}
    ).get(candidate_key) or {}
    metrics = comparison_metrics or metrics
    stat_name = _wechat_statistic_name(
        fit.get("effective_statistic") or stats.get("method")
    )
    statistic_value = _wechat_number(stats.get("value"))
    try:
        statistic_dof = str(int(stats["dof"]))
    except (KeyError, TypeError, ValueError):
        statistic_dof = str(stats.get("dof", "N/A"))
    fit_line = (
        f"{absorption_text}{_wechat_shape_text(fit, include_errors=errors_ok)}；"
        f"{_fit_flux_text(fit, include_errors=errors_ok)} erg s^-1 cm^-2；"
        f"{stat_name}/dof={statistic_value}/{statistic_dof}"
    )
    if metrics.get("aicc") is not None:
        fit_line += f"；AICc={float(metrics['aicc']):.4g}"
    fit_line += "。"
    lines.extend([fit_line, "", f"暂命名为 {target_id}。"])
    return "\n".join(lines)


def render_wechat_fit_messages(payload: Mapping[str, Any]) -> dict[str, str]:
    """Render one standalone Chinese WeChat message per interval and model.

    The returned mapping preserves a deterministic order.  Keys use
    ``<interval>__<candidate>`` so callers can persist each message separately.
    A neutral ``zTBabs(nH=0)`` component remains in the XSPEC fit but is omitted
    from the reader-facing model expression.
    """

    fits = dict(payload.get("fits") or {})
    fit = payload.get("fit") or {}
    if fit and "t90" not in fits:
        fits["t90"] = fit
    comparisons = payload.get("model_comparisons") or {}
    available_labels = set(fits) | set(comparisons)
    labels = [
        label
        for label in ("pipeline", "t100", "t90")
        if label in available_labels
    ]
    labels.extend(sorted(label for label in available_labels if label.startswith("bb")))
    labels.extend(sorted(label for label in available_labels if label not in labels))

    messages: dict[str, str] = {}
    for label in labels:
        comparison = comparisons.get(label) or {}
        candidates = comparison.get("candidates") or {}
        failures = comparison.get("failures") or {}
        adopted_key = str(
            comparison.get("adopted_key")
            or (fits.get(label) or {}).get("model_key")
            or "selected"
        )
        ordered_keys = [adopted_key]
        ordered_keys.extend(
            key
            for key in comparison.get("ranking") or ()
            if key not in ordered_keys
        )
        ordered_keys.extend(key for key in candidates if key not in ordered_keys)
        ordered_keys.extend(key for key in failures if key not in ordered_keys)
        if not candidates and fits.get(label):
            candidates = {adopted_key: fits[label]}
        for candidate_key in ordered_keys:
            candidate = candidates.get(candidate_key)
            messages[f"{label}__{candidate_key}"] = _render_wechat_fit_message(
                payload,
                label=label,
                candidate_key=str(candidate_key),
                fit=candidate,
                adopted=str(candidate_key) == adopted_key,
                failure=failures.get(candidate_key),
            )

    if not messages:
        lines = _wechat_common_lines(payload)
        nh = payload.get("galactic_absorption") or {}
        lines.extend(
            [
                (
                    f"银河系 nH={nh.get('nhtot_weighted_cm2', 'N/A')} cm^-2；"
                    "当前运行未产生可报告的能谱拟合结果。"
                ),
                "",
                f"暂命名为 {payload.get('target_id') or '未命名暂现源'}。",
            ]
        )
        messages["event__no_fit"] = "\n".join(lines)
    return messages


def render_observation_summary(payload: Mapping[str, Any]) -> str:
    """Render the detailed Chinese observation and model-comparison report."""

    duration = payload.get("duration") or {}
    fit = payload.get("fit") or {}
    nh = payload.get("galactic_absorption") or {}
    counts = payload.get("t90_counts") or {}
    t0 = payload.get("t0") or {}
    fits = dict(payload.get("fits") or {})
    if fit and "t90" not in fits:
        fits["t90"] = fit
    for label, integrated in (payload.get("integrated_fits") or {}).items():
        fits.setdefault(str(label), integrated)
    intervals = payload.get("fit_intervals") or {}
    model_comparisons = payload.get("model_comparisons") or {}

    target_id = str(payload.get("target_id") or "未命名暂现源")
    candidate_id = str(payload.get("candidate_id") or target_id)
    detector = payload.get("detector", "N/A")
    obsid = payload.get("obsid", "N/A")
    lines = [
        (
            f"各位好，本次 WXT 数据中发现一例疑似短时标暂现源 {candidate_id}"
            f"（ObsID {obsid}，{detector}）。"
        ),
    ]
    if target_id != candidate_id:
        lines.append(f"暂命名为 {target_id}。")
    lines.extend(
        [
            (
                f"暂现活动开始时间约为 {t0.get('utc') or 'N/A'}（UTC；"
                f"MET {t0.get('mission_time_s', 'N/A')} s；T0 来源：{t0.get('source', 'N/A')}）。"
            ),
            (
                f"自动时标分析得到 T100={_wechat_duration_text(duration, 't100')}，"
                f"T90={_wechat_duration_text(duration, 't90')}，T50={_wechat_duration_text(duration, 't50')}。"
            ),
            (
                f"T90 内 N_on={counts.get('n_on', 'N/A')}，N_off={counts.get('n_off', 'N/A')}，"
                f"alpha={counts.get('alpha', 'N/A')}，净计数={counts.get('net_counts', 'N/A')}，"
                f"signed Li & Ma 显著性={counts.get('significance', 'N/A')} sigma。"
            ),
            (
                f"采用统一数据、能段和统计量进行多候选 X 射线模型比较；"
                f"模型为 {fit.get('model') or next((item.get('model') for item in fits.values() if item), 'N/A')}，"
                f"拟合能段为 {payload.get('energy_band', 'N/A')} keV，红移 z={payload.get('redshift', 'N/A')}。"
            ),
            (
                f"银河系 nH 固定为 {nh.get('nhtot_weighted_cm2', 'N/A')} cm^-2"
                f"（TBabs.nH={nh.get('tbabs_nh_1e22', 'N/A')} x10^22 cm^-2；"
                f"由坐标 RA={payload.get('ra_deg', 'N/A')} deg、Dec={payload.get('dec_deg', 'N/A')} deg 自动查询）。"
            ),
        ]
    )

    preferred = ["pipeline", "t100", "t90"]
    preferred.extend(sorted(label for label in fits if label.startswith("bb")))
    preferred.extend(label for label in fits if label not in preferred)
    display_names = {
        "pipeline": "输入目录原始 pipeline 整段观测谱",
        "t100": "T100 时段谱",
        "t90": "T90 时段谱",
    }
    for label in preferred:
        interval_fit = fits.get(label) or {}
        if not interval_fit:
            continue
        interval = intervals.get(label) or {}
        params = interval_fit.get("parameters") or {}
        stats = interval_fit.get("statistics") or {}
        errors_ok = _profile_errors_available(interval_fit)
        display_name = str(
            interval.get("display_name")
            or display_names.get(label)
            or f"时间分辨谱 {label}"
        )
        interval_text = _fit_interval_text(interval, t0.get("mission_time_s"))
        stat_name = interval_fit.get("effective_statistic") or stats.get("method", "N/A")
        comparison = model_comparisons.get(label) or {}
        metrics = interval_fit.get("metrics") or {}
        lines.extend(
            [
                "",
                f"【{display_name}】",
                f"时间范围：{interval_text}。",
                (
                    f"自动采用：{interval_fit.get('model_key') or interval_fit.get('model', 'N/A')}；"
                    f"理由：{comparison.get('adopted_reason', '单模型拟合')}。"
                ),
                (
                    f"{_xray_shape_parameter_text(interval_fit, include_errors=errors_ok)}；"
                    f"zTBabs.nH={_value_error(params, 'ztbabs.nh', include_errors=errors_ok)} "
                    f"x10^22 cm^-2；"
                    f"{_fit_flux_text(interval_fit, include_errors=errors_ok)} erg s^-1 cm^-2；"
                    f"{stat_name}={stats.get('value', 'N/A')}/{stats.get('dof', 'N/A')}；"
                    f"AIC={metrics.get('aic', 'N/A')}，AICc={metrics.get('aicc', 'N/A')}，"
                    f"BIC={metrics.get('bic', 'N/A')}。"
                ),
            ]
        )
        if not errors_ok:
            lines.append("该时段 XSPEC profile error 未收敛，以上仅报告 best-fit 值，误差需复核。")
        if str(interval_fit.get("model_family") or "").lower() == "apec":
            lines.append(
                "注意：该 APEC 候选按当前比较定义不包含银河系或本征吸收，"
                "其吸收假设与其余候选不同。"
            )
        candidates = comparison.get("candidates") or {}
        comparison_metrics = comparison.get("metrics") or {}
        if candidates:
            lines.append("候选模型比较：")
            for candidate_key in comparison.get("ranking") or candidates:
                candidate = candidates.get(candidate_key) or {}
                candidate_stats = candidate.get("statistics") or {}
                candidate_metric = comparison_metrics.get(candidate_key) or candidate.get("metrics") or {}
                lines.append(
                    f"  {candidate_key}："
                    f"{_xray_shape_parameter_text(candidate, include_errors=True)}；"
                    f"stat/dof={candidate_stats.get('value', 'N/A')}/{candidate_stats.get('dof', 'N/A')}；"
                    f"AIC={candidate_metric.get('aic', 'N/A')}，"
                    f"AICc={candidate_metric.get('aicc', 'N/A')}，"
                    f"BIC={candidate_metric.get('bic', 'N/A')}，"
                    f"Delta={candidate_metric.get('delta', 'N/A')}，"
                    f"weight={candidate_metric.get('akaike_weight', 'N/A')}。"
                )

    peak_flux = (payload.get("flux_curve") or {}).get("quicklook_peak_flux")
    if peak_flux is not None:
        try:
            peak_text = _compact_scientific_measurement(float(peak_flux))
        except (TypeError, ValueError):
            peak_text = "N/A"
        lines.extend(
            [
                "",
                (
                    f"按 T90 谱形由固定分箱净计数率换算的 quicklook 峰值流量约为 "
                    f"{peak_text} erg s^-1 cm^-2；该值仅用于快速浏览，不替代峰值时段独立谱拟合。"
                ),
            ]
        )
    if float(payload.get("redshift", 0.0) or 0.0) == 0.0:
        lines.extend(
            [
                "",
                "注意：redshift=0 时，zTBabs.nH 仅表示局域额外吸收，不能直接解释为宿主系柱密度。",
            ]
        )
    lines.extend(
        [
            "",
            "时标诊断图、full/soft/hard 计数光变、各时段能谱拟合图和 flux curve 见下方 Notebook 输出。",
        ]
    )
    return "\n".join(lines)
