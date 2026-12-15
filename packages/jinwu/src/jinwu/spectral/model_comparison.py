"""X-ray candidate specifications, information criteria and fit selection."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
import math
from typing import Any, Literal, Mapping, Sequence

__all__ = [
    "ModelFitMetrics",
    "XRayModelComparisonResult",
    "XRayModelSpec",
    "calculate_bayesian_model_metrics",
    "calculate_model_fit_metrics",
    "resolve_xray_model_specs",
]


@dataclass(frozen=True, slots=True)
class XRayModelSpec:
    """Stable definition of one XSPEC candidate used in model comparison."""

    key: str
    expression: str
    family: str
    absorption_mode: Literal["free", "zero", "none", "fixed_gal", "free_single"]
    critical_parameters: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class ModelFitMetrics:
    """Information criteria for one fit to one fixed dataset.

    ``logz`` / ``logzerr`` carry the Bayesian log-evidence produced by the BXA
    nested-sampling path; they stay ``None`` for maximum-likelihood fits so the
    existing AIC/AICc/BIC surface is unchanged.  ``ranking_metric`` may be
    ``"logz"`` when candidates are ordered by evidence.
    """

    statistic: float
    dof: int
    free_parameters: int
    effective_bins: int
    aic: float
    aicc: float | None
    bic: float
    delta: float | None = None
    delta_aic: float | None = None
    delta_aicc: float | None = None
    delta_bic: float | None = None
    akaike_weight: float | None = None
    logz: float | None = None
    logzerr: float | None = None
    ranking_metric: str = "aicc"


@dataclass(slots=True)
class XRayModelComparisonResult:
    """All candidate fits and the model adopted for downstream products."""

    candidates: dict[str, dict[str, Any]]
    metrics: dict[str, ModelFitMetrics]
    failures: dict[str, str]
    ranking: tuple[str, ...]
    adopted_key: str
    adopted_reason: str
    selection_metric: str
    warnings: tuple[str, ...] = ()
    absorption_comparisons: dict[str, dict[str, Any]] = field(default_factory=dict)
    comparison_json: str | None = None
    comparison_txt: str | None = None
    reference_key: str | None = None

    @property
    def adopted_fit(self) -> dict[str, Any]:
        return self.candidates[self.adopted_key]

    @property
    def reference_fit(self) -> dict[str, Any] | None:
        """The independently selected reference for derived products."""
        return self.candidates.get(self.reference_key) if self.reference_key else None

    def to_dict(self, *, include_candidates: bool = True) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "adopted_key": self.adopted_key,
            "adopted_reason": self.adopted_reason,
            "selection_metric": self.selection_metric,
            "ranking": list(self.ranking),
            "metrics": {
                key: {
                    "statistic": value.statistic,
                    "dof": value.dof,
                    "free_parameters": value.free_parameters,
                    "effective_bins": value.effective_bins,
                    "aic": value.aic,
                    "aicc": value.aicc,
                    "bic": value.bic,
                    "delta": value.delta,
                    "delta_aic": value.delta_aic,
                    "delta_aicc": value.delta_aicc,
                    "delta_bic": value.delta_bic,
                    "akaike_weight": value.akaike_weight,
                    "ranking_metric": value.ranking_metric,
                    **({"logz": value.logz, "logzerr": value.logzerr} if value.logz is not None else {}),
                }
                for key, value in self.metrics.items()
            },
            "failures": dict(self.failures),
            "warnings": list(self.warnings),
            "absorption_comparisons": self.absorption_comparisons,
            "comparison_json": self.comparison_json,
            "comparison_txt": self.comparison_txt,
        }
        if self.reference_key is not None:
            payload["reference_key"] = self.reference_key
        if include_candidates:
            payload["candidates"] = {
                key: _compact_xray_fit(value) for key, value in self.candidates.items()
            }
        return payload


_XRAY_MODEL_SPECS: tuple[XRayModelSpec, ...] = (
    XRayModelSpec(
        "powerlaw_free_nh", "tbabs*ztbabs*cflux*powerlaw", "powerlaw", "free",
        ("powerlaw.PhoIndex",),
    ),
    XRayModelSpec(
        "powerlaw_nh0", "tbabs*ztbabs*cflux*powerlaw", "powerlaw", "zero",
        ("powerlaw.PhoIndex",),
    ),
    XRayModelSpec("apec", "cflux*apec", "apec", "none", ("apec.kT",)),
    XRayModelSpec("apec_free_nh", "tbabs*ztbabs*cflux*apec", "apec", "free", ("apec.kT",)),
    XRayModelSpec("apec_nh0", "tbabs*ztbabs*cflux*apec", "apec", "zero", ("apec.kT",)),
    XRayModelSpec("bbpl_free_nh", "tbabs*ztbabs*cflux*(bbody+powerlaw)", "bbpl", "free", ("bbody.kT", "powerlaw.PhoIndex", "bbody.norm")),
    XRayModelSpec("bbpl_nh0", "tbabs*ztbabs*cflux*(bbody+powerlaw)", "bbpl", "zero", ("bbody.kT", "powerlaw.PhoIndex", "bbody.norm")),
    XRayModelSpec("grbm_free_nh", "tbabs*ztbabs*cflux*grbm", "grbm", "free", ("grbm.alpha", "grbm.beta", "grbm.tem")),
    XRayModelSpec("grbm_nh0", "tbabs*ztbabs*cflux*grbm", "grbm", "zero", ("grbm.alpha", "grbm.beta", "grbm.tem")),
    XRayModelSpec("double_apec", "cflux*(apec+apec)", "double_apec", "none", ("apec.kT",)),
    XRayModelSpec("double_apec_free_nh", "tbabs*ztbabs*cflux*(apec+apec)", "double_apec", "free", ("apec.kT",)),
    XRayModelSpec("double_apec_nh0", "tbabs*ztbabs*cflux*(apec+apec)", "double_apec", "zero", ("apec.kT",)),
    XRayModelSpec(
        "bbody_free_nh", "tbabs*ztbabs*cflux*bbody", "bbody", "free",
        ("bbody.kT",),
    ),
    XRayModelSpec(
        "bbody_nh0", "tbabs*ztbabs*cflux*bbody", "bbody", "zero",
        ("bbody.kT",),
    ),
    XRayModelSpec(
        "bknpower_free_nh", "tbabs*ztbabs*cflux*bknpower", "bknpower", "free",
        ("bknpower.PhoIndx1", "bknpower.BreakE", "bknpower.PhoIndx2"),
    ),
    XRayModelSpec(
        "bknpower_nh0", "tbabs*ztbabs*cflux*bknpower", "bknpower", "zero",
        ("bknpower.PhoIndx1", "bknpower.BreakE", "bknpower.PhoIndx2"),
    ),
)

# Opt-in candidates with one actual XSPEC absorption component.
_EXPLICIT_XRAY_MODEL_SPECS = tuple(
    XRayModelSpec(f"{family}_{mode}", f"tbabs*cflux*{family}", family, mode, critical)
    for family, critical in (
        ("powerlaw", ("powerlaw.PhoIndex",)),
        ("bknpower", ("bknpower.PhoIndx1", "bknpower.BreakE", "bknpower.PhoIndx2")),
    )
    for mode in ("fixed_gal", "free_single")
)


def resolve_xray_model_specs(
    *,
    model_class: str = "auto",
    absorption_mode: str = "auto",
    candidate_keys: Sequence[str] | None = None,
) -> tuple[XRayModelSpec, ...]:
    """Resolve a deterministic candidate set without importing XSPEC."""

    if candidate_keys is not None:
        by_key = {spec.key: spec for spec in (*_XRAY_MODEL_SPECS, *_EXPLICIT_XRAY_MODEL_SPECS)}
        unknown = [key for key in candidate_keys if key not in by_key]
        if unknown:
            raise ValueError(f"Unknown X-ray model candidates: {', '.join(unknown)}")
        if not candidate_keys:
            raise ValueError("candidate_keys cannot be empty")
        return tuple(by_key[key] for key in candidate_keys)

    model_class = str(model_class).lower()
    if model_class not in {"auto", "powerlaw"}:
        raise ValueError("model_class must be 'auto' or 'powerlaw'")
    absorption_mode = str(absorption_mode).lower()
    if absorption_mode not in {"auto", "free", "zero"}:
        raise ValueError("absorption_mode must be 'auto', 'free', or 'zero'")

    allowed_families = {"powerlaw", "bknpower"}
    if model_class == "auto":
        # Preserve generic/BXA callers' historical candidate set. WXT's six
        # families are selected explicitly by its configured candidate_keys.
        allowed_families.update({"apec", "bbody"})
    selected = []
    for spec in _XRAY_MODEL_SPECS:
        if spec.family not in allowed_families:
            continue
        if (absorption_mode == "auto" and spec.family in {"apec", "double_apec"}
                and spec.absorption_mode != "none"):
            continue
        if spec.absorption_mode == "none" or absorption_mode == "auto":
            selected.append(spec)
        elif spec.absorption_mode == absorption_mode:
            selected.append(spec)
    return tuple(selected)


# 方法：以似然拟合统计量（对 cstat/wstat 即 deviance=-2lnL 加仅依赖数据的常数，模型比较时常数相消）加复杂度惩罚做模型选择；关键式：AIC=stat+2k；AICc=AIC+2k(k+1)/(n-k-1)；BIC=stat+k*ln(n)；其中 k=自由参数数、n=dof+k=拟合 bin 数（与 XSPEC dof=bin数-自由参数数一致）
# 参考：Akaike 1974, IEEE Trans. Autom. Control 19, 716；Burnham & Anderson 2002, Model Selection and Multimodel Inference, 2nd ed., Springer (AICc 校正项)；Schwarz 1978, Ann. Statist. 6, 461；dof 定义见本地 HEASoft 6.37 源码 Xspec/src/XSFit/Fit/StatManager.cxx:702
def calculate_model_fit_metrics(
    statistic: float,
    dof: int,
    free_parameters: int,
    *,
    channel_count: int | None = None,
) -> ModelFitMetrics:
    """Calculate information-criterion scores using fitted grouped bins as n.

    For a profiled Poisson background these are profile-likelihood diagnostics,
    not marginal Bayesian evidence. ``channel_count`` is the noticed bin count;
    the compatible fallback is XSPEC's ``dof + free_parameters``.
    """

    statistic = float(statistic)
    dof = int(dof)
    free_parameters = int(free_parameters)
    if not math.isfinite(statistic):
        raise ValueError("fit statistic must be finite")
    if dof < 0 or free_parameters < 0:
        raise ValueError("dof and free_parameters must be non-negative")
    n = dof + free_parameters if channel_count is None else int(channel_count)
    if n <= 0:
        raise ValueError("effective bin count must be positive")
    aic = statistic + 2.0 * free_parameters
    aicc = None
    if n > free_parameters + 1:
        aicc = aic + (
            2.0 * free_parameters * (free_parameters + 1)
            / (n - free_parameters - 1)
        )
    bic = statistic + free_parameters * math.log(n)
    return ModelFitMetrics(
        statistic=statistic,
        dof=dof,
        free_parameters=free_parameters,
        effective_bins=n,
        aic=aic,
        aicc=aicc,
        bic=bic,
    )


# 方法：以嵌套采样得到的贝叶斯对数证据 logZ=ln∫L(θ)π(θ)dθ 作为模型排名指标（Poisson 似然与先验下模型的全域支持度），ΔlogZ（含 logzerr 误差棒）替代 AIC/BIC 用于贝叶斯模型比较
# 参考：Buchner et al. 2014, A&A 564, A125 (arXiv:1402.0004, BXA)；Buchner 2021, J. Open Source Softw. 6, 3001 (UltraNest)；Feroz, Hobson & Bridges 2009, MNRAS 398, 1601 (MultiNest/嵌套采样基础)
def calculate_bayesian_model_metrics(
    logz: float,
    logzerr: float | None,
    free_parameters: int,
    dof: int,
) -> ModelFitMetrics:
    """Build :class:`ModelFitMetrics` from a Bayesian log-evidence.

    Used by the BXA nested-sampling path where model comparison ranks by
    ``logz`` rather than AIC/AICc/BIC.  The information criteria are left
    ``None`` because they are undefined without a maximum-likelihood statistic;
    ``statistic`` mirrors ``dof``-agnostic placeholders set to ``nan``-free
    values so downstream serialization stays JSON safe.
    """
    logz_value = float(logz)
    if not math.isfinite(logz_value):
        raise ValueError("logz must be finite")
    logzerr_value = None if logzerr is None else float(logzerr)
    if logzerr_value is not None and (
        not math.isfinite(logzerr_value) or logzerr_value < 0
    ):
        raise ValueError("logzerr must be finite and non-negative")
    free_parameters = int(free_parameters)
    dof = int(dof)
    if free_parameters < 0 or dof < 0:
        raise ValueError("dof and free_parameters must be non-negative")
    return ModelFitMetrics(
        statistic=logz_value,
        dof=dof,
        free_parameters=free_parameters,
        effective_bins=dof + free_parameters,
        aic=None,
        aicc=None,
        bic=None,
        logz=logz_value,
        logzerr=logzerr_value,
        ranking_metric="logz",
    )


def _compact_xray_fit(result: Mapping[str, Any]) -> dict[str, Any]:
    """Return the serializable scientific surface of a candidate fit."""

    keys = (
        "model_key", "model_family", "absorption_mode", "model", "parameters",
        "statistics", "effective_statistic", "free_parameter_count", "energy_range", "energy_ranges",
        "flux_abs", "flux_unabs", "flux_band_keV", "fnu_1keV", "rate", "fit_products", "report_txt", "plot_fit", "plot_fits",
        "warnings", "xspec_settings", "derived_parameters", "metrics",
        "per_group", "data_groups", "shared_absorption_only", "channel_count", "noticed_channel_count",
        "channel_count_definition", "information_criterion_kind", "shape_status",
        "effective_statistic_verified", "poisson_flags", "free_parameter_count_definition",
        "effective_statistics_per_spectrum", "effective_statistic_definition",
        "best_fit", "logz", "logzerr", "sampler", "backend",
        "noticed_energy_ranges", "cflux_extrapolated_spectra", "fit_convergence_warnings", "conversion",
    )
    return {key: result.get(key) for key in keys if key in result}


def _parameter_by_name(
    parameters: Mapping[str, Mapping[str, Any]],
    requested: str,
) -> Mapping[str, Any] | None:
    requested_lower = requested.lower()
    for name, value in parameters.items():
        if name.lower() == requested_lower:
            return value
    return None


def _metric_value(metrics: ModelFitMetrics, metric: str) -> float:
    value = getattr(metrics, metric)
    if value is None:
        raise ValueError(f"Metric {metric} is unavailable")
    return float(value)


# 方法：Akaike 权重 w_i=exp(-0.5Δ_i)/Σ_j exp(-0.5Δ_j)（Δ 为相对最优模型的 AICc 差，AICc 不可用时退回 AIC），表示"模型 i 为给定候选集中最优近似"的相对可信度
# 参考：Burnham & Anderson 2004, Sociol. Methods Res. 33, 261；Burnham & Anderson 2002, Model Selection and Multimodel Inference, 2nd ed., Springer
def _decorate_model_metrics(
    metrics: Mapping[str, ModelFitMetrics],
    requested_metric: str,
) -> tuple[dict[str, ModelFitMetrics], tuple[str, ...], str, list[str]]:
    metric = requested_metric.lower()
    if metric not in {"aic", "aicc", "bic"}:
        raise ValueError("selection_metric must be 'aic', 'aicc', or 'bic'")
    warnings_list: list[str] = []
    if metric == "aicc" and any(item.aicc is None for item in metrics.values()):
        metric = "aic"
        warnings_list.append(
            "AICc is unavailable for at least one candidate because n <= k + 1; "
            "ranking fell back to AIC."
        )
    ranking = tuple(sorted(metrics, key=lambda key: _metric_value(metrics[key], metric)))
    best = _metric_value(metrics[ranking[0]], metric)
    deltas = {key: _metric_value(value, metric) - best for key, value in metrics.items()}
    best_aic = min(item.aic for item in metrics.values())
    best_bic = min(item.bic for item in metrics.values())
    delta_aic = {key: item.aic - best_aic for key, item in metrics.items()}
    delta_bic = {key: item.bic - best_bic for key, item in metrics.items()}
    if all(item.aicc is not None for item in metrics.values()):
        best_aicc = min(float(item.aicc) for item in metrics.values())
        delta_aicc = {
            key: float(item.aicc) - best_aicc for key, item in metrics.items()
        }
        weight_deltas = delta_aic if metric == "aic" else delta_aicc
    else:
        delta_aicc = {key: None for key in metrics}
        weight_deltas = delta_aic
    normalizer = sum(math.exp(-0.5 * delta) for delta in weight_deltas.values())
    decorated = {
        key: replace(
            value,
            delta=deltas[key],
            delta_aic=delta_aic[key],
            delta_aicc=delta_aicc[key],
            delta_bic=delta_bic[key],
            akaike_weight=(math.exp(-0.5 * weight_deltas[key]) / normalizer),
            ranking_metric=metric,
        )
        for key, value in metrics.items()
    }
    return decorated, ranking, metric, warnings_list


def _nh_interval_touches_zero(result: Mapping[str, Any]) -> tuple[bool, str]:
    parameter = _parameter_by_name(result.get("parameters") or {}, "zTBabs.nH")
    if parameter is None:
        return True, "zTBabs.nH is missing"
    value = float(parameter.get("value", 0.0))
    error_low = parameter.get("error_lo")
    if error_low is None or not math.isfinite(float(error_low)):
        return True, "lower profile error is unavailable"
    return value - float(error_low) <= 0.0, "90% profile interval reaches zero"


def _candidate_is_well_constrained(
    spec: XRayModelSpec,
    result: Mapping[str, Any],
) -> tuple[bool, list[str]]:
    if result.get("per_group"):
        problems = list(result.get("fit_convergence_warnings") or ())
        for group in result["per_group"]:
            group_parameters = dict(group.get("parameters") or {})
            # The shared column is fitted in group 1; linked copies do not have
            # independently computed profile intervals.
            for name, parameter in group_parameters.items():
                if parameter.get("link") and name in (result.get("parameters") or {}):
                    group_parameters[name] = result["parameters"][name]
            _, group_problems = _candidate_is_well_constrained(spec, {"parameters": group_parameters})
            problems.extend(f"group {group['group_index']}: {item}" for item in group_problems)
        return not problems, problems
    parameters = result.get("parameters") or {}
    problems: list[str] = list(result.get("fit_convergence_warnings") or ())
    critical_parameters = list(spec.critical_parameters)
    if spec.family == "double_apec":
        critical_parameters.extend(name for name in parameters
                                   if name.lower().startswith("apec_") and name.endswith((".kT", ".norm")))
    if spec.absorption_mode == "free":
        critical_parameters.append("zTBabs.nH")
    if spec.absorption_mode == "free_single":
        critical_parameters.append("TBabs.nH")
    for name in critical_parameters:
        parameter = _parameter_by_name(parameters, name)
        if parameter is None:
            problems.append(f"missing critical parameter {name}")
            continue
        value = float(parameter.get("value", math.nan))
        error_low = parameter.get("error_lo")
        error_high = parameter.get("error_hi")
        if not math.isfinite(value):
            problems.append(f"non-finite {name}")
        if error_low is None or error_high is None:
            problems.append(f"profile error unavailable for {name}")
        elif not all(math.isfinite(float(item)) and float(item) > 0 for item in (error_low, error_high)):
            problems.append(f"invalid profile error for {name}")
        elif parameter.get("error_status") not in (None, "ok"):
            reasons = ", ".join(parameter.get("error_reasons") or ())
            status = parameter["error_status"]
            problems.append(f"{name} profile status: {status}" + (f" ({reasons})" if reasons else ""))
        lower = parameter.get("min")
        upper = parameter.get("max")
        scale = max(abs(value), 1.0)
        span = (
            float(upper) - float(lower)
            if lower is not None and upper is not None
            else 0.0
        )
        # Relative component norms have enormous XSPEC default upper bounds;
        # their boundary tolerance must not be scaled by that entire range.
        boundary_tolerance = 1e-5 * scale
        if lower is not None and value - float(lower) <= boundary_tolerance:
            problems.append(f"{name} is at its lower bound")
        if upper is not None and float(upper) - value <= boundary_tolerance:
            problems.append(f"{name} is at its upper bound")
        if error_low is not None and lower is not None:
            if value - float(error_low) <= float(lower):
                problems.append(f"{name} profile interval reaches its lower bound")
        if error_high is not None and upper is not None:
            if value + float(error_high) >= float(upper):
                problems.append(f"{name} profile interval reaches its upper bound")
    if spec.family == "grbm":
        alpha = _parameter_by_name(parameters, "grbm.alpha") or {}
        beta = _parameter_by_name(parameters, "grbm.beta") or {}
        if alpha.get("value", -math.inf) <= beta.get("value", math.inf):
            problems.append("Band requires alpha > beta")
    return not problems, problems


def _xray_shape_diagnostics(spec: XRayModelSpec, result: Mapping[str, Any]) -> dict[str, Any]:
    """Keep unresolved curvature/mixtures explicit instead of a classification."""
    _, problems = _candidate_is_well_constrained(spec, result)
    states = []
    groups = result.get("per_group") or [{"group_index": 1, "parameters": result.get("parameters") or {}}]
    thermal = []
    for group in groups:
        parameters = group.get("parameters") or {}
        if spec.family == "grbm":
            alpha = _parameter_by_name(parameters, "grbm.alpha") or {}
            beta = _parameter_by_name(parameters, "grbm.beta") or {}
            if alpha.get("value", -math.inf) <= beta.get("value", math.inf):
                states.append("invalid_band_index_order")
        if spec.family == "double_apec":
            components = []
            for name, parameter in parameters.items():
                if name.lower().startswith("apec") and name.endswith(".kT"):
                    component = name.rsplit(".", 1)[0]
                    components.append({"component": component, "kT_keV": parameter,
                                       "relative_norm": parameters.get(f"{component}.norm")})
            components.sort(key=lambda item: item["kT_keV"]["value"])
            thermal.append({"group_index": group["group_index"], "temperature_order": "cool_to_hot", "components": components})
    if problems:
        states.append("shape_parameters_not_constrained")
    if spec.family in {"bbpl", "double_apec"} and any("norm" in problem for problem in problems):
        states.append("components_not_separately_constrained")
    return {"status": "constrained" if not problems and not states else "requires_review",
            "states": list(dict.fromkeys(states)), "problems": problems,
            **({"thermal_components": thermal} if thermal else {})}


# 方法：ΔC 的朴素似然比 p 值按 χ²1 上尾计算：p=P(χ²1>ΔC)=0.5*erfc(sqrt(ΔC/2))；因检验对象 nH=0 位于参数空间边界，朴素 χ² LRT p 值不成立（正确零分布为 0.5χ²0+0.5χ²1 混合），故该值仅作描述性参考（字段名 boundary_lrt_p_reference_only）并显式警告、不使用 F 检验
# 参考：Baker & Cousins 1984, Nucl. Instrum. Methods Phys. Res. A 221, 437（2ΔlnL↔χ²）；Protassov et al. 2002, ApJ 571, 545（边界参数 LRT 禁用约定）
def _absorption_comparisons(
    candidates: Mapping[str, Mapping[str, Any]],
    metrics: Mapping[str, ModelFitMetrics],
) -> dict[str, dict[str, Any]]:
    comparisons: dict[str, dict[str, Any]] = {}
    for family in ("powerlaw", "bbody", "bbpl", "apec", "double_apec", "grbm", "bknpower"):
        free_key = f"{family}_free_nh"
        zero_key = next((key for key in (f"{family}_nh0", f"{family}_fixed_gal") if key in candidates), None)
        if free_key not in candidates or zero_key not in candidates:
            continue
        free_metric = metrics[free_key]
        zero_metric = metrics[zero_key]
        parameter = _parameter_by_name(
            candidates[free_key].get("parameters") or {}, "zTBabs.nH"
        ) or {}
        xspec_settings = candidates[free_key].get("xspec_settings") or {}
        delta_c = zero_metric.statistic - free_metric.statistic
        boundary_p = (
            1.0
            if delta_c <= 0.0
            else 0.5 * math.erfc(math.sqrt(delta_c / 2.0))
        )
        comparisons[family] = {
            "free_key": free_key,
            "zero_key": zero_key,
            "delta_c_zero_minus_free": delta_c,
            "delta_aic_zero_minus_free": zero_metric.aic - free_metric.aic,
            "delta_aicc_zero_minus_free": (
                None
                if zero_metric.aicc is None or free_metric.aicc is None
                else zero_metric.aicc - free_metric.aicc
            ),
            "delta_bic_zero_minus_free": zero_metric.bic - free_metric.bic,
            "nh_best": parameter.get("value"),
            "nh_error_lo": parameter.get("error_lo"),
            "nh_error_hi": parameter.get("error_hi"),
            "profile_error": {
                key: xspec_settings.get(key)
                for key in (
                    "error_delta_stat",
                    "profile_error_kind",
                    "profile_confidence",
                    "profile_sigma",
                    "profile_error_label",
                    "profile_errors_succeeded",
                )
            },
            "boundary_lrt_p_reference_only": boundary_p,
            "warning": (
                "The boundary likelihood-ratio p-value is descriptive only; "
                "no F-test is used for intrinsic absorption."
            ),
        }
    return comparisons


# 方法：模型采用的决策规则：信息准则差 Δ<2 视为统计不可区分并按简约性选自由参数更少者；挑战模型需较基线改进 Δ≥6（"相当支持"量级）且关键参数受约束良好才被采纳（2.0/6.0 为约定经验阈值）
# 参考：Burnham & Anderson 2004, Sociol. Methods Res. 33, 261（Δ 阈值经验标尺：≤2 等价、4-7 相当差异、>10 实质无支持）
def _choose_xray_model(
    specs: Mapping[str, XRayModelSpec],
    candidates: Mapping[str, Mapping[str, Any]],
    metrics: Mapping[str, ModelFitMetrics],
    ranking: Sequence[str],
    metric: str,
    *,
    prefer_constrained: bool = False,
) -> tuple[str, str, list[str]]:
    warnings_list: list[str] = []

    def score(key: str) -> float:
        return _metric_value(metrics[key], metric)

    def best_family(family: str) -> str | None:
        keys = [key for key in ranking if specs[key].family == family]
        if not keys:
            return None
        if prefer_constrained:
            constrained = [key for key in keys if candidates[key]["shape_status"]["status"] == "constrained"]
            if constrained:
                keys = constrained
            best = keys[0]
            equivalent = [key for key in keys if score(key) - score(best) < 2.0]
            return min(equivalent, key=lambda key: metrics[key].free_parameters)
        free = next((key for key in keys if specs[key].absorption_mode == "free"), None)
        zero = next((key for key in keys if specs[key].absorption_mode in {"zero", "fixed_gal"}), None)
        if free and zero:
            touches_zero, _ = _nh_interval_touches_zero(candidates[free])
            if touches_zero and score(zero) - score(free) <= 2.0:
                return zero
            if abs(score(zero) - score(free)) < 2.0:
                return min((free, zero), key=lambda key: metrics[key].free_parameters)
        best = keys[0]
        equivalent = [key for key in keys if score(key) - score(best) < 2.0]
        return min(equivalent, key=lambda key: metrics[key].free_parameters)

    baseline = best_family("powerlaw")
    if baseline is None:
        raw = ranking[0]
        return raw, "No power-law baseline succeeded; adopted the best available candidate.", warnings_list

    adopted = baseline
    review_rule = " Candidates with supported profile errors are preferred." if prefer_constrained else ""
    reason = (
        f"Adopted the preferred power-law candidate {baseline}; models within "
        "Delta criterion < 2 were treated as indistinguishable and simplified." + review_rule
    )
    baseline_constrained, baseline_problems = _candidate_is_well_constrained(
        specs[baseline], candidates[baseline]
    )
    if not baseline_constrained:
        warnings_list.append(
            f"Adopted power-law baseline {baseline} has constrained-parameter "
            f"diagnostics requiring review: {'; '.join(baseline_problems)}."
        )
    challengers = []
    for family in ("apec", "bbody", "bbpl", "double_apec", "grbm", "bknpower"):
        key = best_family(family)
        if key is None:
            continue
        improvement = score(baseline) - score(key)
        constrained, problems = _candidate_is_well_constrained(specs[key], candidates[key])
        if improvement >= 6.0 and constrained:
            challengers.append((improvement, key))
        elif improvement >= 6.0:
            warnings_list.append(
                f"{key} improved {metric.upper()} by {improvement:.3g} but was not "
                f"auto-adopted: {'; '.join(problems)}."
            )
    if challengers:
        improvement, adopted = max(challengers)
        reason = (
            f"{adopted} replaced the preferred power-law model because it improved "
            f"{metric.upper()} by {improvement:.3g} and its critical parameters had "
            "valid profile errors away from configured bounds."
        )
    return adopted, reason, warnings_list
