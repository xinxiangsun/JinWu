"""Extract PyXspec results, parameter intervals and fit diagnostics."""

from __future__ import annotations

from dataclasses import dataclass

import math
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from jinwu.reporting.xspec import render_xspec_summary
from jinwu.spectral.parameters import _log_flux_errors

from .prepare import _cflux_source_components
from .session import _require_xspec


@dataclass(slots=True)
class XspecChainParameter:
    """Metadata for a parameter sampled by an XSPEC chain session."""

    index: int
    component: str | None
    name: str
    value: float | None
    frozen: bool
    unit: str | None


@dataclass(slots=True)
class XspecChainResult:
    """Result payload for an XSPEC MCMC chain run."""

    chain_path: str
    fit_statistic: float | None
    fit_dof: int | None
    stat_method: str | None
    free_parameters: list[XspecChainParameter]
    all_parameters: list[XspecChainParameter]
    source_counts: float | None
    background_counts: float | None
    chain_settings: dict
    parallel_settings: dict
    warnings: list[str]
    status: str

    def to_dict(self) -> dict:
        """JSON 安全的字典形式，用于结果落盘或结构化上报。"""
        def _parameter(parameter: XspecChainParameter) -> dict:
            return {
                "index": parameter.index,
                "component": parameter.component,
                "name": parameter.name,
                "value": parameter.value,
                "frozen": parameter.frozen,
                "unit": parameter.unit,
            }

        return {
            "chain_path": self.chain_path,
            "status": self.status,
            "stat_method": self.stat_method,
            "fit_statistic": self.fit_statistic,
            "fit_dof": self.fit_dof,
            "source_counts": self.source_counts,
            "background_counts": self.background_counts,
            "free_parameters": [_parameter(item) for item in self.free_parameters],
            "all_parameters": [_parameter(item) for item in self.all_parameters],
            "chain_settings": dict(self.chain_settings),
            "parallel_settings": dict(self.parallel_settings),
            "warnings": list(self.warnings),
        }


def _xspec_off_counts(spectrum, background):
    """Recover raw OFF counts and the dimensionless ON/OFF scale per noticed bin."""
    from jinwu.statistics.model_comparison import recover_raw_off_counts

    def scale(data):
        factors = np.asarray(data.areaScale, dtype=float) * np.asarray(data.backScale, dtype=float)
        if np.any(~np.isfinite(factors)) or np.any(factors <= 0) or not float(data.exposure) > 0:
            raise ValueError("Invalid XSPEC exposure or area/background scaling")
        return np.broadcast_to(factors, np.shape(spectrum.values)) * data.exposure

    alpha = scale(spectrum) / scale(background)
    counts = recover_raw_off_counts(background.values, spectrum.exposure, alpha, tolerance=1e-4)
    return counts, alpha


def _xspec_spectrum_counts(spectra: Sequence[Any], warnings_list: list[str]) -> tuple[float | None, float | None]:
    source_counts = 0.0
    background_counts = 0.0
    source_seen = False
    background_seen = False

    for spectrum in spectra:
        try:
            source_counts += float(np.sum(spectrum.values)) * float(spectrum.exposure)
            source_seen = True
        except (AttributeError, TypeError, ValueError):
            warnings_list.append("Could not calculate source counts for one XSPEC spectrum.")

        try:
            background = spectrum.background
        except Exception:
            background = None

        if background is None:
            continue

        try:
            if not background.isPoisson:
                raise ValueError("non-Poisson background has no raw OFF counts")
            counts, _ = _xspec_off_counts(spectrum, background)
            background_counts += float(counts.sum())
            background_seen = True
        except (AttributeError, TypeError, ValueError) as exc:
            warnings_list.append(f"Cannot recover raw background counts: {exc}")
            background_counts = float("nan")

    return (
        source_counts if source_seen else None,
        background_counts if background_seen and np.isfinite(background_counts) else None,
    )


def _xspec_fit_value(value) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _xspec_fit_dof(value) -> int | None:
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


# 方法：调用 XSPEC 内置 MCMC（chain 命令）对当前全部自由参数采样：algorithm='gw' 为 XSPEC 默认的 Goodman-Weare 仿射不变集成采样器（多游走者）、'mh' 为 Metropolis-Hastings；burn/runLength/walkers 默认值与 XSPEC 一致（walkers=10、gw）
# 参考：Goodman & Weare 2010, Commun. Appl. Math. Comput. Sci. 5, 65（GW 集成采样）；XSPEC manual chain 命令；本地 HEASoft 6.37 源码 Xspec/src/XSUser/Handler/xsChain.cxx:41,47（默认 walkers=10、type='gw'）与 636-641（mh=Metropolis-Hastings / gw=Goodman-Weare）


# 方法：XSPEC 误差搜索的 9 位状态串按位（bit0=1, bit1=2, ..., bit8=256）对应九种异常，'T' 置位、全 'F' 表示搜索未报异常；从未计算时初始值即 "FFFFFFFFF"
# 参考：本地 HEASoft 6.37 源码 Xspec/src/XSFit/Fit/FitErrorCalc.h:55（ErrorCalcCodes: NEWMIN=1..TOOLARGE=256）与 FitErrorCalc.cxx errCodeToString；Fit.cxx:1264（TOOLARGE=约化卡方超上限拒绝误差计算）；ModParam.cxx:51（初始 "FFFFFFFFF"）
#: XSPEC 九位误差状态串各位的含义（tclout error / Parameter.error[2]）。
#: 每位 T 表示该异常发生，全 'F' 表示搜索本身未报异常。
_XSPEC_ERROR_STATUS_FLAGS: tuple[str, ...] = (
    "new minimum found",
    "non-monotonicity detected",
    "minimization may have run into problem",
    "hit hard lower limit",
    "hit hard upper limit",
    "parameter was frozen",
    "search failed in -ve direction",
    "search failed in +ve direction",
    "reduced chi-squared too high",
)


def _decode_xspec_error_status(status: str) -> list[str]:
    """把 XSPEC 九位误差状态串解码为触发异常的原因列表。"""
    reasons: list[str] = []
    for index, flag in enumerate(_XSPEC_ERROR_STATUS_FLAGS):
        if index < len(status) and status[index].upper() == "T":
            reasons.append(flag)
    return reasons


# 方法：区分"轮廓误差从未计算"与"真实轮廓区间"——HEASoft 6.36+ 未运行 error 时 PyXspec Parameter.error 返回数值哨兵 (0.0, 0.0) 且状态串 'FFFFFFFFF'（ModParam 初始化 m_emn=m_epo=0），旧版哨兵为 (2v, 2v)；真实区间取 |bound-value|（非对称）
# 参考：本地 HEASoft 6.37 源码 Xspec/src/XSModel/Parameter/ModParam.cxx:47-65（m_epo(0.)/m_emn(0.) 初始化）；Xspec/src/XSUser/Python/xspec/parameter.py:_getError（getParTuple 索引 6-8 = 下界,上界,状态串）
def _classify_parameter_error(param, param_val: float, *, errors_computed: bool = True) -> dict[str, Any]:
    """读取 PyXspec ``Parameter.error`` 三元组并按参数归类误差状态。

    PyXspec 返回 ``(lower_bound, upper_bound, status_code_string)``。
    实测（HEASOFT 6.36 / PyXspec）：误差从未计算时三元组为
    ``(0.0, 0.0, 'FFFFFFFFF')``——状态串与成功时相同，因此必须同时
    检查数值哨兵；旧版 PyXspec 的未计算哨兵为 ``(2v, 2v)``，同样检测。
    ``errors_computed=False``（error 命令未执行或整体失败）时跳过读取，
    直接标记 ``uncomputed``——命令级失败意味着任何逐参数数值都不可信。

    返回写入参数字典的字段，报告文字由 jinwu.reporting 生成。
    """
    if not errors_computed:
        return {"error_status": "uncomputed"}

    status = ""
    try:
        raw = param.error
        err_lo_raw = float(raw[0])
        err_hi_raw = float(raw[1])
        status = str(raw[2]) if len(raw) > 2 else ""
    except Exception as exc:
        return {"error_status": "unavailable", "error_reason": str(exc)}

    base_fields = {"xspec_error_status": status}
    reasons = _decode_xspec_error_status(status)

    # 数值哨兵：从未跑过 error 命令时边界为 (0, 0)（新版）或 (2v, 2v)（旧版）。
    uncomputed_sentinel = (
        (err_lo_raw == 0.0 and err_hi_raw == 0.0)
        or (
            param_val != 0.0
            and math.isclose(err_lo_raw, 2.0 * param_val, rel_tol=1e-12, abs_tol=0.0)
            and math.isclose(err_hi_raw, 2.0 * param_val, rel_tol=1e-12, abs_tol=0.0)
        )
    )
    if uncomputed_sentinel:
        fields = dict(base_fields, error_status="uncomputed")
        if reasons:
            fields["error_reasons"] = reasons
        return fields

    err_lo = abs(err_lo_raw - param_val)
    err_hi = abs(err_hi_raw - param_val)
    if not all(math.isfinite(value) and value >= 0.0 for value in (err_lo, err_hi)):
        return dict(base_fields, error_status="failed", error_reasons=reasons or ["non-finite bounds"])

    if reasons:
        # 触硬边界时数值仍可用（搜索停在硬限上），保留数值并标注。
        if all(reason in ("hit hard lower limit", "hit hard upper limit", "new minimum found") for reason in reasons):
            return dict(
                base_fields,
                error_status="boundary",
                error_lo=err_lo,
                error_hi=err_hi,
                error_reasons=reasons,
            )

        return dict(base_fields, error_status="failed", error_reasons=reasons)

    return dict(base_fields, error_status="ok", error_lo=err_lo, error_hi=err_hi)


def _one_kev_density(xspec, model, components):
    """Evaluate the fitted additive XSPEC spectrum over a narrow observer-frame bin."""
    from astropy import constants as const, units as u

    lo, hi = (float(model.cflux.Emin.values[0]), float(model.cflux.Emax.values[0]))
    low, high = 0.999, 1.001
    grid = np.geomspace(min(lo, low), max(hi, high), 2049)
    edges = np.unique(np.r_[grid[(grid < low) | (grid > high)], low, high, lo, hi])
    # An edge of the normalization band may fall inside the 1-keV bin.
    inside = (edges[:-1] >= low) & (edges[1:] <= high)
    source = np.zeros(len(edges) - 1)
    energies = edges.tolist()
    for name, component in components:
        parameters = [float(getattr(component, parameter).values[0])
                      for parameter in component.parameterNames if parameter.lower() != "norm"]
        photons = []
        xspec.callModelFunction(name.split("_")[0], energies, parameters, photons)
        source += np.asarray(photons) * float(component.norm.values[0])
    photons = source.tolist()
    xspec.callModelFunction("cflux", energies, [lo, hi, float(model.cflux.lg10Flux.values[0])], photons)
    average_photon_density = float(np.sum(np.asarray(photons)[inside]) / (high - low))
    density = average_photon_density / (u.keV * u.cm**2 * u.s)
    value = (density * (1 * u.keV) * const.h).to_value(u.uJy)
    if not math.isfinite(value) or value <= 0:
        raise ValueError("additive spectrum has no positive density in the 1 keV bin")
    return {"fnu_uJy": float(value), "energy_keV": 1.0, "bin_keV": [low, high],
            "method": "XSPEC additive components and cflux on a log energy grid"}


def _generate_xspec_result(
    model,
    spectrum,
    *,
    flux_range_keV: tuple[float, float] | None = None,
    warnings_list: list[str] | None = None,
    errors_computed: bool = True,
) -> dict:
    """
    根据XSPEC模型和光谱自动生成结果字典

    参数:
        model: XSPEC模型对象
        spectrum: XSPEC光谱对象
        warnings_list: 组件级异常会追加到该列表（而非静默吞掉）
        errors_computed: error 命令是否成功完成；False 时所有自由参数
            标记为 ``uncomputed``，不读取任何误差数值

    返回:
        包含模型参数、flux、rate等信息的字典
    """
    xspec = _require_xspec()

    def warn(component: str, exc: Exception) -> None:
        message = f"XSPEC {component} unavailable: {type(exc).__name__}: {exc}"
        if warnings_list is not None:
            warnings_list.append(message)
        else:
            import warnings
            warnings.warn(message, RuntimeWarning, stacklevel=2)

    result = {"model": model.expression, "parameters": {}}
    processed_params = set()

    for comp_name in model.componentNames:
        try:
            comp = getattr(model, comp_name)
        except Exception as exc:
            message = f"parameter extraction failed for component {comp_name}: {exc}"
            if warnings_list is None:
                warnings_list = []
            warnings_list.append(message)
            continue

        for param_name in comp.parameterNames:
            param_key = f"{comp_name}.{param_name}"
            if param_key in processed_params:
                continue
            processed_params.add(param_key)

            param = getattr(comp, param_name)
            param_val = param.values[0]

            param_dict = {
                'value': param_val,
                'frozen': bool(param.frozen),
                'index': _model_parameter_index(model, param),
                'link': str(getattr(param, "link", "") or ""),
            }
            lower = getattr(param, "min", None)
            upper = getattr(param, "max", None)
            parameter_values = getattr(param, "values", ())
            if lower is None and len(parameter_values) >= 6:
                lower = parameter_values[2]
            if upper is None and len(parameter_values) >= 6:
                upper = parameter_values[5]
            if lower is not None:
                param_dict["min"] = float(lower)
            if upper is not None:
                param_dict["max"] = float(upper)

            if not param.frozen:
                param_dict.update(_classify_parameter_error(param, param_val, errors_computed=errors_computed))

            result['parameters'][param_key] = param_dict

    try:
        if hasattr(model, 'cflux'):
            emin = model.cflux.Emin.values[0]
            emax = model.cflux.Emax.values[0]
        elif flux_range_keV is not None:
            emin, emax = flux_range_keV
        else:
            raise ValueError("No flux energy range is defined")
        xspec.AllModels.calcFlux(f"{emin} {emax}")
        flux_erg = float(spectrum.flux[0])
        flux_photons = float(spectrum.flux[3])
    except Exception as exc:
        warn("flux", exc)
        flux_erg = None
        flux_photons = None
        emin = None
        emax = None

    result['flux_abs'] = {
        'erg_cm2_s': flux_erg,
        'photons_cm2_s': flux_photons,
        'energy_range_keV': (emin, emax) if emin is not None and emax is not None else None,
    }
    if hasattr(model, "cflux"):
        components = _cflux_source_components(model, model.expression)
        flux_parameter = result["parameters"].get("cflux.lg10Flux", {})
        log_flux = flux_parameter.get("value")
        unabsorbed = 10.0 ** float(log_flux) if log_flux is not None else None
        error_lo, error_hi = flux_parameter.get("error_lo"), flux_parameter.get("error_hi")
        low, high = _log_flux_errors(log_flux, error_lo, error_hi)
        result["flux_unabs"] = {
            "erg_cm2_s": unabsorbed,
            "error_lo": low,
            "error_hi": high,
            "energy_range_keV": (model.cflux.Emin.values[0], model.cflux.Emax.values[0]),
            "frame": "observer",
            "definition": "flux of the additive spectrum enclosed by cflux; absorption outside cflux removed",
            "error_status": flux_parameter.get("error_status", "fixed" if flux_parameter.get("frozen") else "unavailable"),
        }
        # Analytic continua remain recoverable from the fit parameters alone.
        # Save the native evaluation for spectra such as APEC that require the
        # active XSPEC calibration environment and may have narrow features.
        names = tuple(name.lower().split("_")[0] for name, _ in components)
        if names not in {("powerlaw",), ("bknpower",)} and hasattr(xspec, "callModelFunction"):
            try:
                result["fnu_1keV"] = _one_kev_density(xspec, model, components)
            except Exception as exc:
                result["fnu_1keV"] = {"reason": str(exc)}

    try:
        rate = float(spectrum.rate[0])
        rate_err = float(spectrum.rate[1]) if len(spectrum.rate) > 1 else None
    except Exception as exc:
        warn("rate", exc)
        rate = None
        rate_err = None

    result['rate'] = {
        'value': rate,
        'error': rate_err
    }

    exposure = spectrum.exposure if hasattr(spectrum, 'exposure') else None

    if rate is not None and rate > 0 and flux_erg is not None and flux_erg > 0:
        try:
            conv_factor = 10**model.cflux.lg10Flux.values[0] / rate
        except Exception as exc:
            warn("conversion factor", exc)
            conv_factor = None
    else:
        conv_factor = None
    photon_counts = rate * exposure if rate is not None and exposure is not None else None
    result['conversion'] = {
        'exposure_s': exposure,
        'erg_per_count': conv_factor,
        'counts': photon_counts,
        'total_counts': photon_counts,
    }

    try:
        statistic = xspec.Fit.statistic
        dof = xspec.Fit.dof
        stat_method = xspec.Fit.statMethod
    except Exception as exc:
        warn("fit statistics", exc)
        result['statistics'] = {}
    else:
        statdof = statistic / dof if dof > 0 else None
        null_prob = None
        if dof > 0:
            try:
                probability = float(xspec.Fit.nullhyp)
                if not 0 <= probability <= 1:
                    raise ValueError(f"invalid probability {probability}")
            except Exception as exc:
                warn("null hypothesis probability", exc)
            else:
                null_prob = probability

        result['statistics'] = {
            'method': stat_method,
            'value': statistic,
            'dof': dof,
            'reduced': statdof,
            'null_hypothesis_probability': null_prob,
        }

    return result


def _count_free_xspec_parameters(models: Sequence[Any]) -> int:
    """Count thawed, unlinked XSPEC parameters across data groups."""
    count = 0
    for model in models:
        for component_name in getattr(model, "componentNames", ()):
            component = getattr(model, component_name, None)
            if component is None:
                continue
            for parameter_name in getattr(component, "parameterNames", ()):
                parameter = getattr(component, parameter_name, None)
                if parameter is None or bool(getattr(parameter, "frozen", False)):
                    continue
                if str(getattr(parameter, "link", "") or "").strip():
                    continue
                count += 1
    return count


def _model_parameter_index(model, parameter) -> int:
    start = getattr(model, "startParIndex", None)
    index = int(parameter.index)
    if start in (None, 1):
        return index
    return int(start) + index - 1


def _prepared_error_parameters(
    model,
    models=None,
    *,
    delta_stat: float = 1.0,
) -> str:
    # Cover every independently fitted parameter, including repeated components
    # and the separate shapes of time bins. Linked parameters are not new DOFs.
    parameter_indices = []
    for group_model in models or [model]:
        for component_name in group_model.componentNames:
            component = getattr(group_model, component_name, None)
            if component is None:
                continue
            for name in component.parameterNames:
                parameter = getattr(component, name)
                if not parameter.frozen and not str(parameter.link or "").strip():
                    parameter_indices.append(str(_model_parameter_index(group_model, parameter)))
    prefix = repr(float(delta_stat))
    return " ".join((prefix, *parameter_indices)) if parameter_indices else ""


# 方法：XSPEC error 命令的单参数轮廓（profile）置信区间：Δstat=stat(θ)-stat_min 达到阈值处即区间端点；关键式：Δ=1.0 对应单参数 1σ/68.3%（置信度 0.682689492137=erf(1/√2)），Δ=2.706 对应 90%（χ²1 分布上分位数），3σ 对应 Δ=9.0
# 参考：Cash 1979, ApJ 228, 939；Baker & Cousins 1984, Nucl. Instrum. Methods Phys. Res. A 221, 437（2ΔlnL↔χ² 等价）；XSPEC manual "Fits and Confidence Intervals"/error 命令（2.706→单参数 90%）
def _profile_error_metadata(delta_stat: float) -> dict[str, Any]:
    """Describe the one-parameter XSPEC profile interval for ``delta_stat``."""

    try:
        value = float(delta_stat)
    except (TypeError, ValueError) as exc:
        raise ValueError("error_delta_stat must be finite and positive") from exc
    if not math.isfinite(value) or value <= 0.0:
        raise ValueError("error_delta_stat must be finite and positive")
    metadata: dict[str, Any] = {
        "error_delta_stat": value,
        "profile_error_kind": "single_parameter_profile",
        "profile_confidence": None,
        "profile_sigma": None,
        "profile_error_label": f"single-parameter profile (delta statistic={value:g})",
    }
    if math.isclose(value, 1.0, rel_tol=0.0, abs_tol=1e-9):
        metadata.update(
            {
                "profile_confidence": 0.682689492137,
                "profile_sigma": 1.0,
                "profile_error_label": "single-parameter profile 1 sigma (68.3%)",
            }
        )
    elif math.isclose(value, 2.706, rel_tol=0.0, abs_tol=1e-6):
        metadata.update(
            {
                "profile_confidence": 0.90,
                "profile_error_label": "single-parameter profile 90%",
            }
        )
    return metadata


def _capture_xspec_log(xspec, path: Path, action, warnings_list: list[str]) -> str:
    """执行 XSPEC 动作并捕获其日志文本。

    成功路径：读完日志后删除临时文件。
    失败路径：保留临时文件（供 ``_write_xray_failure_log`` 收集转录），
    由调用方决定如何消费后清理。
    """
    opener = getattr(getattr(xspec, "Xset", None), "openLog", None)
    closer = getattr(getattr(xspec, "Xset", None), "closeLog", None)
    if not callable(opener) or not callable(closer):
        action()
        return ""

    try:
        opener(str(path))
        action()
    finally:
        try:
            closer()
        except Exception as exc:
            warnings_list.append(f"Could not close XSPEC log {path.name}: {exc}")

    try:
        text = path.read_text(encoding="utf-8", errors="ignore")
    except OSError as exc:
        warnings_list.append(f"Could not read XSPEC log {path.name}: {exc}")
        return ""
    try:
        path.unlink()
    except OSError:
        pass
    return text


def _xspec_show_text(xspec, outdir: Path, label: str, warnings_list: list[str]) -> str:
    def show() -> None:
        xspec.AllModels.show()
        xspec.Fit.show()

    try:
        return _capture_xspec_log(xspec, outdir / f"{label}.xspec_show.tmp.log", show, warnings_list)
    except Exception as exc:
        warnings_list.append(f"Could not capture XSPEC show output: {exc}")
        return ""


def _prepared_poisson_flags(spectrum) -> dict[str, bool | None]:
    try:
        background = spectrum.background
    except Exception:  # PyXspec raises when there is no associated background.
        background = None
    return {
        "source_is_poisson": getattr(spectrum, "isPoisson", None),
        "background_is_poisson": getattr(background, "isPoisson", None),
        "has_background": background is not None,
    }


def _record_energy_coverage(results, spectra, spectrum_keys, flux_band_keV):
    """Compare cflux with the outer edges of the groups XSPEC actually noticed, in keV."""
    noticed = {}
    groups = {}
    for key, spectrum in zip(spectrum_keys, spectra, strict=True):
        channels = getattr(spectrum, "energies", ())
        if len(channels):
            noticed[key] = {"emin": min(lo for lo, _ in channels), "emax": max(hi for _, hi in channels)}
            groups[key] = len(channels)
    results["noticed_energy_ranges"] = noticed
    results["noticed_group_counts"] = groups
    if flux_band_keV is not None:
        lo, hi = flux_band_keV
        # PyXspec exposes EBOUNDS single-precision edges as Python doubles.
        # Compare exact round trips, without an arbitrary energy offset.
        results["cflux_extrapolated_spectra"] = [
            key for key, limits in noticed.items()
            if ((lo < limits["emin"] and float(np.float32(lo)) != limits["emin"])
                or (hi > limits["emax"] and float(np.float32(hi)) != limits["emax"]))
        ]


def _record_spectrum_statistics(
    results, xspec_spectra, spectrum_keys, requested_statistics, poisson_flags, warnings_list, *, explicit=False,
):
    """Record the existing XSPEC statistic and background interpretation for MLE and BXA."""
    results["requested_statistics_per_spectrum"] = dict(zip(spectrum_keys, requested_statistics))
    # 方法：XSPEC 统计命令选 cstat 且光谱挂载 Poisson 背景文件时，实际计算的是 W 统计量——对每 bin 背景率 f̂ 做 profile likelihood 解析消去背景阈值参数（s>0,b>0 分支 f̂ 由二次方程 ti*f^2+(ti*y-s-b)*f-b*y=0 的正根给出，总统计量=2Σ半贡献），故此处把 (cstat+背景) 报告为 wstat
    # 参考：Cash 1979, ApJ 228, 939；Humphrey, Liu & Buote 2009, ApJ 693, 822（W 统计量推导）；XSPEC manual Appendix B "Statistics in XSPEC"；本地 HEASoft 6.37 源码 Xspec/src/XSStat/CstatVariants.cxx（specificPerformB 五分支闭式）与 Cstat.h:307（statValues*=2.0）
    results["poisson_flags"] = poisson_flags
    effective_per_spectrum = [
        ("cstat" if not item["has_background"] else
         "cstat_background_requires_review" if item["background_is_poisson"] is False else "wstat")
        if statistic == "cstat" else statistic
        for item, statistic in zip(poisson_flags, requested_statistics)
    ]
    unique_statistics = set(effective_per_spectrum)
    results["effective_statistic"] = (
        next(iter(unique_statistics)) if len(unique_statistics) == 1 else "mixed_cstat_wstat"
        if unique_statistics == {"cstat", "wstat"} else "mixed_statistics"
        if explicit else "mixed_statistics_requires_review"
    )
    results["effective_statistics_per_spectrum"] = effective_per_spectrum
    results["statistics"]["per_spectrum"] = {
        key: {
            "requested": requested,
            "effective": effective,
            "value": getattr(spectrum, "statistic", None),
        }
        for key, requested, effective, spectrum in zip(
            spectrum_keys, requested_statistics, effective_per_spectrum, xspec_spectra,
        )
    }
    if explicit:
        method = requested_statistics[0] if len(set(requested_statistics)) == 1 else "mixed"
        results["statistics"]["method"] = method
    results["effective_statistic_definition"] = "sum of declared per-spectrum statistics; cstat with Poisson background is W-stat"
    if "cstat_background_requires_review" in unique_statistics:
        warnings_list.append("Non-Poisson background: effective statistic cannot be identified as W-stat.")
    results["effective_statistic_verified"] = ("cstat_background_requires_review" not in unique_statistics and all(
        not item["has_background"] or item["background_is_poisson"] is not None
        for item in poisson_flags
    ))


def get_asym_err(param):
    """读取 XSPEC 参数端点距离 / Return absolute distances to XSPEC error endpoints.

    从 param.error[:2] 减去 param.values[0]，返回 (low_distance, high_distance)。
    单位同参数原生单位；读取失败抛 RuntimeError。当前不检查 XSPEC 的
    误差状态、端点顺序或是否完成 error 扫描，不能据此认证可信区间有效。
    Subtract the parameter value from the first two error endpoints and return
    absolute distances in native units. Access failures raise RuntimeError. Error
    status, endpoint ordering and completed profiling are not checked, so returned
    numbers alone do not certify a valid uncertainty interval."""
    try:
        array = np.array(param.error[:2]) - param.values[0]
        return abs(array[0]), abs(array[1])
    except Exception as e:
        raise RuntimeError(f"Error getting asymmetric error for parameter {param.name}: {e}")


def flux_err_from_log10(lgflux, log_err_low, log_err_high):
    """将 log10 通量误差转为线性误差 / Convert log10-flux distances to linear errors.

    lgflux=log10(F)，low/high 为正向定义的对数距离，计算
    (F-10**(lgflux-low), 10**(lgflux+high)-F)。输出使用输入对数隐含的
    线性通量单位，不携带 Quantity，也不检查误差正值或置信度。
    For lgflux=log10(F) and logarithmic low/high distances, return
    (F-10**(lgflux-low), 10**(lgflux+high)-F) in the implied linear flux unit.
    No Quantity, positivity check or confidence interpretation is supplied.

    任何输入 None 或换算异常返回 (None, None)，不代替缺失值。
    Missing inputs or conversion failures return (None, None)."""
    return _log_flux_errors(lgflux, log_err_low, log_err_high)


def generate_xspec_result(model, spectrum) -> dict:
    """委托生成 XSPEC 结果字典 / Delegate structured XSPEC result extraction.

    model/spectrum 为已加载的 PyXspec 对象，调用 fit._generate_xspec_result
    并返回 dict，复用其参数与误差状态处理。本兼容入口不传入 flux_range、
    warnings_list 或 errors_computed，因此使用委托函数的默认设置。
    Use loaded PyXspec model/spectrum objects and return the delegated result dict,
    including parameter/error-status handling. This compatibility wrapper does not
    supply flux_range, warnings_list or errors_computed and therefore uses defaults.

    部分提取问题可能作为运行时警告或缺失字段体现；调用者须检查结果
    及诊断。函数不执行拟合，结果字典不证明误差扫描或科学验收已成功。
    Some extraction issues appear as runtime warnings or absent fields. Inspect
    results/diagnostics; this function does not fit or certify completed error scans."""
    result = _generate_xspec_result(model, spectrum)
    result["text"] = render_xspec_summary(result)
    return result
