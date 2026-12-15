"""Spectral measurements and model comparisons, independent of the fit backend."""

from __future__ import annotations

from collections.abc import Mapping
from math import isfinite
from typing import Any

from jinwu.spectral.model_comparison import resolve_xray_model_specs
from jinwu.spectral.parameters import _log_flux_errors

from .values import (
    _percent,
    _sentence_value,
    _text,
    format_fit_statistic,
    format_parameter,
)
from .xspec import _fit_point, _interval, _ordered_parameters, _profile_errors_available

_MODELS = {
    "powerlaw": "幂律",
    "bknpower": "折断幂律",
    "bbody": "黑体",
    "bbpl": "黑体加幂律",
    "apec": "APEC",
    "double_apec": "双温 APEC",
    "grbm": "Band",
}
_SHAPES = {
    "powerlaw.phoindex": ("光子指数", None),
    "bbody.kt": ("黑体温度 kT", "keV"),
    "bknpower.phoindx1": ("低能光子指数", None),
    "bknpower.breake": ("折断能量", "keV"),
    "bknpower.phoindx2": ("高能光子指数", None),
    "grbm.alpha": ("低能指数", None),
    "grbm.beta": ("高能指数", None),
    "grbm.tem": ("特征能量", "keV"),
}


def _model(fit):
    key = fit.get("model_key")
    try:
        spec = resolve_xray_model_specs(candidate_keys=(key,))[0] if key else None
    except ValueError:
        spec = None
    expression = fit.get("model") or (spec.expression if spec else key)
    family = fit.get("model_family") or (spec.family if spec else None)
    mode = fit.get("absorption_mode") or (spec.absorption_mode if spec else None)
    return family, mode, expression


def _flux_record(fit, kind):
    """Prefer the recorded linear flux. Older WXT reports only have cflux parameters."""
    if kind not in ("absorbed", "unabsorbed"):
        raise ValueError("flux_kind must be 'absorbed' or 'unabsorbed'")
    field = "flux_abs" if kind == "absorbed" else "flux_unabs"
    if field in fit or kind == "absorbed":
        return fit.get(field) or {}
    # An arbitrary convolution can enclose absorption or only part of a sum.
    # Only reconstruct the older, known candidate layouts.
    if not _model(fit)[0]:
        return {}
    params = {k.lower(): v for k, v in (fit.get("parameters") or {}).items()}
    logflux = params.get("cflux.lg10flux") or {}
    value = logflux.get("value")
    if value is None:
        return {}
    bounds = [params.get(name, {}).get("value") for name in ("cflux.emin", "cflux.emax")]
    lo, hi = _log_flux_errors(value, logflux.get("error_lo"), logflux.get("error_hi"))
    return {
        "erg_cm2_s": 10.0**value,
        "error_lo": lo,
        "error_hi": hi,
        "error_status": logflux.get("error_status"),
        "frozen": logflux.get("frozen"),
        "energy_range_keV": bounds if None not in bounds else None,
    }


def _estimate_text(record, fit, *, unit=None, fmt="txt", digits=3):
    for key, limit in (("upper_bound", "upper"), ("lower_bound", "lower")):
        if record.get(key) is not None:
            return _sentence_value(record[key], unit=unit, limit=limit, fmt=fmt)
    value = record.get("value")
    if value is None or not isfinite(value):
        return ""
    errors = _interval(record, fit)
    text = _sentence_value(value, errors, unit=unit, fmt=fmt, digits=digits, error_digits=None)
    if record.get("frozen") or record.get("error_status") == "fixed":
        return f"{text}（固定）"
    if record.get("link"):
        return f"{text}（联动）"
    if fit.get("bxa"):
        return text
    if errors is None and any(record.get(key) is not None for key in ("error_lo", "error_hi", "error_status")):
        note = {"boundary": "区间触边", "unconstrained": "未约束"}.get(record.get("error_status"), "误差不可用")
        return f"{text}（{note}）"
    return text


def _shape_parameters(fit):
    for key, param in _ordered_parameters(fit):
        name = key.lower()
        if name.endswith(".kt") and name.removesuffix(".kt").split("_")[0] == "apec":
            label, unit = "等离子体温度 kT", "keV"
        elif name in _SHAPES:
            label, unit = _SHAPES[name]
        else:
            continue
        yield key, param, label, unit


def _shape_terms(fit, fmt="txt", *, technical=False):
    for key, param, label, unit in _shape_parameters(fit):
        value = _estimate_text(param, fit, unit=unit, fmt=fmt)
        if value:
            yield f"{key}={value}" if technical else f"{label}为 {value}"


def _flux_text(fit, kind, fmt="txt", *, technical=False):
    record = _flux_record(fit, kind)
    value = record.get("erg_cm2_s")
    if value is None or not isfinite(value):
        return ""
    band = record.get("energy_range_keV")
    label = "未吸收流量" if kind == "unabsorbed" else "观测流量（吸收后）"
    if band is not None:
        dash = "--" if fmt == "latex" else "-" if technical else "–"
        label = f"{band[0]:g}{dash}{band[1]:g} keV {label}"
    if record.get("frame") == "rest":
        label = "静止系 " + label
    measurement = _estimate_text(dict(record, value=value), fit, unit="erg cm-2 s-1", fmt=fmt)
    if technical:
        return f"{label}=" + measurement.replace("erg s⁻¹ cm⁻²", "erg s^-1 cm^-2")
    return f"{label}为 {measurement}"


def _spectrum_lead(fit, subject, fmt):
    family, mode, expression = _model(fit)
    model = _MODELS.get(family) or _text(expression or "", fmt)
    if mode in {"fixed_gal", "zero"}:
        return f"固定银河系吸收后，{subject}采用吸收{model}模型拟合"
    if mode == "free":
        return f"固定银河系吸收并拟合额外吸收，{subject}采用{model}模型拟合"
    if mode == "free_single":
        return f"{subject}采用吸收{model}模型拟合，总等效柱密度为自由参数"
    if mode == "none":
        return f"{subject}采用不含吸收项的{model}模型拟合"
    if family in _MODELS:
        return f"{subject}采用{model}模型拟合"
    return f"{subject}采用 {model} 拟合" if model else subject


def _spectrum_values(fit, flux_kind, fmt):
    values = list(_shape_terms(fit, fmt))
    flux = _flux_text(fit, flux_kind, fmt)
    if flux:
        values.append(flux)
    elif values or fit.get("model"):
        values.append(("观测" if flux_kind == "absorbed" else "未吸收") + "流量未提供")
    return values


def _cautions(fit):
    if fit.get("bxa"):
        yield "所列为 BXA 最大似然点"
    shape = fit.get("shape_status") or {}
    status = shape.get("status") if isinstance(shape, Mapping) else shape
    if (status and status != "constrained") or fit.get("fit_convergence_warnings"):
        yield "谱形待复核"
    if fit.get("cflux_extrapolated_spectra"):
        yield "流量含能段外推"
    if fit.get("effective_statistic_verified") is False:
        yield "背景统计假设待复核"


def format_spectrum(
    fit: Mapping[str, Any],
    *,
    instrument: str = "",
    flux_kind="unabsorbed",
    fmt="txt",
) -> str:
    """Compose a Chinese sentence for one adopted fit in txt, md or latex.

    Pass a JinWu XSPEC fit or one candidate from a comparison. The instrument
    may include an interval label. Choose 'absorbed' for the observed energy
    flux or 'unabsorbed' for the cflux result, in erg cm^-2 s^-1. A missing
    flux or energy band is never replaced with another quantity or fit band.
    """
    fit = _fit_point(fit)
    source = _text(instrument, fmt)
    subject = source + "能谱" if source.endswith("）") else f"{source} 能谱".lstrip()
    values = _spectrum_values(fit, flux_kind, fmt)
    if not values:
        return f"{source} 暂无可报告的能谱结果。".lstrip()
    terms = [_spectrum_lead(fit, subject, fmt), *values, *_cautions(fit)]
    return "，".join(terms) + "。"


def _profile_note(fit):
    if fit.get("bxa"):
        return "BXA 参数为最大似然点，后验区间见采样结果。"
    settings = fit.get("xspec_settings") or {}
    if not _profile_errors_available(fit):
        reason = "未启用" if settings.get("calculate_errors") is False else "未成功"
        return f"XSPEC error {reason}，仅列最佳拟合值。"
    if not settings:
        return ""
    level = settings.get("profile_confidence")
    delta = settings.get("error_delta_stat")
    details = []
    if level is not None:
        details.append(_percent(level, "txt"))
    if delta is not None:
        details.append(f"Δstat={delta:g}")
    return "XSPEC 单参数轮廓区间（" + "，".join(details) + "）。" if details else ""


def render_xray_candidate(fit: Mapping[str, Any]) -> str:
    """Render a detailed Chinese report for a saved X-ray candidate or failure."""
    fit = _fit_point(fit)
    key = fit.get("model_key")
    _, mode, expression = _model(fit)
    lines = [f"候选模型：{key}", f"XSPEC 表达式：{fit.get('model_expression') or expression}"]
    assumptions = {
        "none": "不包含吸收成分。",
        "free": "银河 TBabs 固定，指定红移处的额外 zTBabs.nH 自由。",
        "zero": "银河 TBabs 固定，额外 zTBabs.nH 固定为 0。",
        "fixed_gal": "只包含固定的银河 TBabs。",
        "free_single": "单一 TBabs.nH 自由，表示观测者系总等效柱密度。",
    }
    if mode in assumptions:
        lines.append(f"吸收假设：{assumptions[mode]}")
    if fit.get("status") == "failed":
        lines.append(f"拟合失败：{fit['error']}")
        return "\n".join(lines)
    if note := _profile_note(fit):
        lines.append(note)
    metrics = fit.get("metrics") or {}
    stats = fit.get("statistics") or {}
    statistic = stats.get("value", metrics.get("statistic"))
    if statistic is not None:
        lines.append(
            format_fit_statistic(
                fit.get("effective_statistic") or stats.get("method") or "stat",
                statistic,
                stats.get("dof", metrics.get("dof")),
                digits=6,
            )
        )
    if fit.get("bxa"):
        evidence = fit["bxa"]
        if evidence.get("logz") is not None:
            lines.append(format_parameter("logZ", evidence["logz"], evidence.get("logzerr"), digits=6))
    elif metrics:
        lines.append(
            "，".join(
                f"{label}={metrics[k]:.6g}" if metrics.get(k) is not None else f"{label}=N/A"
                for k, label in (
                    ("free_parameters", "k"),
                    ("aic", "AIC"),
                    ("aicc", "AICc"),
                    ("bic", "BIC"),
                    ("delta", "Delta"),
                    ("akaike_weight", "weight"),
                )
            )
        )
    lines.append("参数：")
    for name, param in _ordered_parameters(fit):
        lines.append(f"  {name}={_estimate_text(param, fit, digits=6) or 'N/A'}")
    for kind in ("absorbed", "unabsorbed"):
        if text := _flux_text(fit, kind, technical=True):
            lines.append(text)
    return "\n".join(lines)


def render_model_comparison(comparison: Mapping[str, Any], *, profile=None) -> str:
    """Render an MLE or BXA model_comparison.json mapping in its saved ranking order.

    Optional profile metadata describes XSPEC errors requested for an MLE run.
    No statistic, weight or model selection is recomputed.
    """
    metric = comparison["selection_metric"]
    lines = [
        f"Adopted model: {comparison['adopted_key']}",
        f"Reason: {comparison['adopted_reason']}",
        f"Ranking metric: {metric}",
    ]
    if key := comparison.get("reference_key"):
        lines.append(f"Reference model: {key}")
    if profile:
        label = profile["profile_error_label"] if profile.get("calculate_errors", True) else "disabled"
        lines.extend(
            [f"Profile errors: {label}", f"Profile error delta statistic: {profile['error_delta_stat']:g}"]
        )
    bayesian = metric == "logz"
    lines.extend(
        ["", "key logZ logZerr dof k delta" if bayesian else "key statistic/dof k AIC AICc BIC delta weight"]
    )
    for key in comparison["ranking"]:
        row = comparison["metrics"][key]
        if bayesian:
            error = f"{row['logzerr']:.4g}" if row.get("logzerr") is not None else "N/A"
            lines.append(
                f"{key} {row['logz']:.4f} {error} {row['dof']} {row['free_parameters']} {row['delta']:.4f}"
            )
        else:
            aicc = row["aicc"] if row.get("aicc") is not None else "N/A"
            lines.append(
                f"{key} {row['statistic']:.6g}/{row['dof']} {row['free_parameters']} "
                f"{row['aic']:.6g} {aicc} {row['bic']:.6g} {row['delta']:.6g} {row['akaike_weight']:.6g}"
            )
    if failures := comparison.get("failures"):
        lines.extend(["", "Failed candidates:"])
        lines.extend(f"{key}: {value}" for key, value in failures.items())
    if warnings := comparison.get("warnings"):
        lines.extend(["", "Warnings:", *warnings])
    return "\n".join(lines)


def render_upper_limit(result) -> str:
    """Report a ResponseAwareUpperLimitResult in its original units and interval.

    Observed-data bounds and simulated detection sensitivity remain distinct.
    The statistical construction and supplied level are retained.
    """
    lines = [
        f"Instrument: {result.instrument}",
        f"Strategy: {result.strategy}",
        f"Interval: [{result.interval[0]:.9g}, {result.interval[1]:.9g}] s",
        f"Energy band: {result.energy_band_keV[0]:g}-{result.energy_band_keV[1]:g} keV",
        f"Fixed-shape model: {result.model_name}",
    ]
    observed = result.observed_upper_bound
    if observed is not None:
        lines.extend(
            [
                "Observed-data upper bound:",
                f"  construction: {observed.construction}",
                f"  level: {observed.level.label} (p={observed.level.confidence:.9f}, "
                + (
                    "posterior quantile)"
                    if observed.construction == "rapid_xmm"
                    else f"delta_stat={observed.level.delta_stat:g})"
                ),
                f"  amplitude <= {observed.amplitude_upper:.8g} {observed.amplitude_unit}",
            ]
        )
        if observed.flux_upper is not None:
            lines.append(f"  flux <= {observed.flux_upper:.8g} {observed.flux_unit}")
        if observed.fluence_upper is not None:
            lines.append(f"  fluence <= {observed.fluence_upper:.8g} {observed.fluence_unit}")
    sensitivity = result.detection_sensitivity
    if sensitivity is not None:
        lines.append("Detection sensitivity (not an observed-data confidence bound):")
        if sensitivity.status == "ready":
            lines.append(
                f"  amplitude = {sensitivity.amplitude:.8g} {sensitivity.amplitude_unit}; "
                f"power={sensitivity.achieved_power:.4f} at threshold={sensitivity.threshold:.6g}"
            )
            if sensitivity.empirical_false_alarm_probability is not None:
                lines.append(
                    f"  empirical false-alarm probability = {sensitivity.empirical_false_alarm_probability:.8g}"
                )
            if sensitivity.flux is not None:
                lines.append(f"  flux = {sensitivity.flux:.8g} {sensitivity.flux_unit}")
        else:
            lines.append(f"  {sensitivity.status}: {sensitivity.reason}")
    if result.warnings:
        lines.append("Warnings:")
        lines.extend(f"  - {warning}" for warning in result.warnings)
    return "\n".join(lines) + "\n"
