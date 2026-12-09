"""Spectral fit dispatch and X-ray model comparison workflows."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Literal, Mapping, Sequence

from jinwu.settings import FitConfig, get_fit_settings
from jinwu.integrations.xspec.fit import (
    XspecChainParameter,
    XspecChainResult,
    fit_prepared,
    run_xspec_chain,
)
from jinwu.integrations.xspec.results import _profile_error_metadata
from jinwu.integrations.xspec.session import xspec_session

from .model_comparison import (
    ModelFitMetrics,
    XRayModelComparisonResult,
    XRayModelSpec,
    _absorption_comparisons,
    _choose_xray_model,
    _decorate_model_metrics,
    _parameter_by_name,
    _xray_shape_diagnostics,
    calculate_bayesian_model_metrics,
    calculate_model_fit_metrics,
    resolve_xray_model_specs,
)

if TYPE_CHECKING:
    from jinwu.instruments import Catalog

__all__ = [
    "XspecChainParameter",
    "XspecChainResult",
    "fit",
    "fit_prepared",
    "fit_spectral",
    "fit_xray_models",
    "resolve_xray_model_specs",
    "calculate_model_fit_metrics",
    "calculate_bayesian_model_metrics",
    "XRayModelSpec",
    "ModelFitMetrics",
    "XRayModelComparisonResult",
    "run_xspec_chain",
]


@xspec_session()
def fit_spectral(
    prepared,
    *,
    outdir: str | Path,
    method: Literal["mle", "chain", "bxa"] | None = None,
    settings: FitConfig | None = None,
    chain_path: str | Path | None = None,
    chain_kwargs: Mapping[str, Any] | None = None,
    **kwargs: Any,
):
    """Unified entry point that routes a prepared fit to the selected method.

    The effective ``method`` resolves, from highest to lowest priority, as:
    explicit ``method`` argument > ``settings.method`` >
    :func:`jinwu.settings.get_fit_settings`.  Routing:

    - ``"mle"``   -> :func:`fit_prepared` (returns its result ``dict``).
    - ``"chain"`` -> :func:`fit_prepared` then :func:`run_xspec_chain` on the
      still-loaded XSPEC session; the :class:`XspecChainResult` is attached under
      ``result["xspec_chain"]`` and the ``dict`` is returned.
    - ``"bxa"``   -> :func:`jinwu.spectral.bxa_fit.fit_prepared_bxa` (imported lazily);
      returns a ``BXAFitResult``.

    ``kwargs`` are forwarded to the underlying fit function.  Chain-specific
    options are supplied via ``chain_path`` / ``chain_kwargs`` so they never
    collide with ``fit_prepared`` arguments.
    """
    if settings is not None and not isinstance(settings, FitConfig):
        raise TypeError("settings must be a FitConfig instance or None")
    if method is None:
        method = settings.method if settings is not None else get_fit_settings().method
    resolved_method = str(method).lower()
    if resolved_method not in {"mle", "chain", "bxa"}:
        raise ValueError(
            f"Unknown fit method: {method!r}; expected 'mle', 'chain' or 'bxa'"
        )

    output = Path(outdir).expanduser().resolve()
    fit_kwargs: dict[str, Any] = dict(kwargs)
    if settings is not None:
        # An explicit per-call ``settings`` supplies defaults for the three
        # sentinel parameters, but never overrides values the caller passed.
        fit_kwargs.setdefault("stat_method", settings.statistic)
        fit_kwargs.setdefault("abundance", settings.abundance)
        fit_kwargs.setdefault("cross_section", settings.cross_section)
        if getattr(settings, "apec_root", None) is not None:
            fit_kwargs.setdefault("apec_root", settings.apec_root)

    if resolved_method == "bxa":
        if fit_kwargs.get("model_energy_grid") is not None:
            raise ValueError("model_energy_grid currently supports XSPEC MLE")
        from .bxa_fit import fit_prepared_bxa

        return fit_prepared_bxa(prepared, outdir=output, **fit_kwargs)
    if resolved_method == "chain" and fit_kwargs.get("apec_root") is not None:
        raise ValueError("An explicit apec_root currently supports MLE; the chain needs its own AtomDB setting scope")
    if resolved_method == "chain" and fit_kwargs.get("model_energy_grid") is not None:
        raise ValueError("model_energy_grid currently supports XSPEC MLE")

    result = fit_prepared(prepared, outdir=output, **fit_kwargs)
    if resolved_method == "mle":
        return result

    resolved_chain_path = (
        Path(chain_path).expanduser().resolve()
        if chain_path is not None
        else output / "chain.fits"
    )
    chain_result = run_xspec_chain(
        chain_path=resolved_chain_path,
        **(dict(chain_kwargs) if chain_kwargs else {}),
    )
    result["xspec_chain"] = chain_result
    return result


def _write_xray_candidate_summary(
    path: Path,
    spec: XRayModelSpec,
    result: Mapping[str, Any] | None,
    metrics: ModelFitMetrics | None,
    failure: str | None = None,
) -> None:
    lines = [f"候选模型：{spec.key}", f"XSPEC 表达式：{spec.expression}"]
    assumptions = {
        "none": "不包含吸收成分。",
        "free": "银河 TBabs 固定，指定红移处的额外 zTBabs.nH 自由。",
        "zero": "银河 TBabs 固定，额外 zTBabs.nH 固定为 0。",
        "fixed_gal": "只包含固定的银河 TBabs。",
        "free_single": "单一 TBabs.nH 自由，表示观测者系总等效柱密度。",
    }
    lines.append(f"吸收假设：{assumptions[spec.absorption_mode]}")
    if failure is not None:
        lines.append(f"拟合失败：{failure}")
    elif result is not None and metrics is not None:
        settings = result.get("xspec_settings") or {}
        if not settings.get("calculate_errors", True):
            lines.append("XSPEC error 未启用，以下仅报告 best-fit 参数。")
        else:
            lines.append(
                "XSPEC error："
                + str(settings.get("profile_error_label") or "single-parameter profile interval")
                + f"；delta statistic={settings.get('error_delta_stat', 'N/A')}。"
                + ("" if settings.get("profile_errors_succeeded", True) else "（error 命令整体执行失败，以下误差不可用）")
            )
        lines.append(
            f"统计量：{result.get('effective_statistic', 'unknown')}="
            f"{metrics.statistic:.6g}/{metrics.dof}；k={metrics.free_parameters}；"
            f"AIC={metrics.aic:.6g}；AICc={metrics.aicc if metrics.aicc is not None else 'N/A'}；"
            f"BIC={metrics.bic:.6g}；Delta={metrics.delta if metrics.delta is not None else 'N/A'}；"
            f"weight={metrics.akaike_weight if metrics.akaike_weight is not None else 'N/A'}。"
        )
        lines.append("参数：")
        for name, parameter in (result.get("parameters") or {}).items():
            value = parameter.get("value")
            if parameter.get("frozen"):
                lines.append(f"  {name}={value}（固定）")
            else:
                error_lo = parameter.get("error_lo")
                error_hi = parameter.get("error_hi")
                if error_lo is not None and error_hi is not None:
                    lines.append(f"  {name}={value} (-{error_lo}/+{error_hi})")
                else:
                    status = parameter.get("error_status")
                    if status and status not in ("ok",):
                        lines.append(f"  {name}={value}（误差不可用：{status}）")
                    else:
                        lines.append(f"  {name}={value}")
        flux_parameter = _parameter_by_name(
            result.get("parameters") or {}, "cflux.lg10Flux"
        )
        if flux_parameter is not None:
            lg_flux = float(flux_parameter["value"])
            lines.append(f"未吸收 flux={10.0 ** lg_flux:.6g} erg s^-1 cm^-2。")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_xray_failure_log(
    candidate_dir: Path,
    spec: XRayModelSpec,
    failure: str,
) -> Path:
    """Promote any partial XSPEC transcript into one stable failure log."""

    log_path = candidate_dir / "fit_failure.log"
    lines = [
        "[jinwu_xray_candidate_failure]",
        f"model_key: {spec.key}",
        f"model_expression: {spec.expression}",
        f"error: {failure}",
    ]
    temporary_logs = sorted(candidate_dir.glob("*.tmp.log"))
    if temporary_logs:
        lines.append("")
        lines.append("[captured_xspec_transcript]")
    for path in temporary_logs:
        try:
            transcript = path.read_text(encoding="utf-8", errors="replace").rstrip()
        except OSError as exc:
            transcript = f"<could not read {path.name}: {exc}>"
        lines.extend((f"--- {path.name} ---", transcript))
        try:
            path.unlink()
        except OSError:
            pass
    log_path.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")
    return log_path


@xspec_session()
def fit_xray_models(
    prepared,
    *,
    outdir: str | Path,
    model_class: str = "auto",
    absorption_mode: str = "auto",
    candidate_keys: Sequence[str] | None = None,
    selection_metric: str = "aicc",
    reference_model: str | None = None,
    galactic_nh_1e22: float | None = None,
    redshift: float = 0.0,
    error_delta_stat: float = 1.0,
    candidate_fitter: Callable[..., dict[str, Any]] | None = None,
    **fit_kwargs: Any,
) -> XRayModelComparisonResult:
    """Fit XSPEC candidates on the same prepared data.

    A reference_model identifies a candidate for derived flux independently
    of the model adopted by the comparison. Its reference_fit is None if it fails.
    A supplied candidate_fitter accepts the same arguments as fit_prepared.
    """

    specs_tuple = resolve_xray_model_specs(
        model_class=model_class,
        absorption_mode=absorption_mode,
        candidate_keys=candidate_keys,
    )
    specs = {spec.key: spec for spec in specs_tuple}
    if reference_model is not None and reference_model not in specs:
        raise ValueError("reference_model must be among candidate_keys")
    output = Path(outdir).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    candidates: dict[str, dict[str, Any]] = {}
    raw_metrics: dict[str, ModelFitMetrics] = {}
    failures: dict[str, str] = {}
    warning_messages: list[str] = []

    forbidden = {
        "model_name", "intrinsic_nh_mode", "error_command", "error_delta_stat",
        "freeze_galactic_nh",
    }
    overlap = forbidden.intersection(fit_kwargs)
    if overlap:
        raise TypeError(f"fit_xray_models controls these arguments: {', '.join(sorted(overlap))}")
    if not math.isfinite(float(redshift)) or float(redshift) < 0:
        raise ValueError("redshift must be finite and non-negative")
    error_metadata = _profile_error_metadata(error_delta_stat)
    if any("tbabs" in spec.expression.lower() for spec in specs_tuple):
        if galactic_nh_1e22 is None:
            raise ValueError(
                "galactic_nh_1e22 is required when any candidate contains TBabs"
            )
        if not math.isfinite(float(galactic_nh_1e22)) or float(galactic_nh_1e22) < 0:
            raise ValueError("galactic_nh_1e22 must be finite and non-negative")

    fitter = fit_prepared if candidate_fitter is None else candidate_fitter
    for spec in specs_tuple:
        candidate_dir = output / "models" / spec.key
        candidate_dir.mkdir(parents=True, exist_ok=True)
        try:
            result = fitter(
                prepared,
                outdir=candidate_dir,
                model_name=spec.expression,
                intrinsic_nh_mode=(
                    "zero" if spec.absorption_mode == "zero" else "free"
                ),
                error_delta_stat=float(error_delta_stat),
                galactic_nh_1e22=galactic_nh_1e22,
                freeze_galactic_nh=spec.absorption_mode != "free_single",
                redshift=redshift,
                **fit_kwargs,
            )
            statistics = result.get("statistics") or {}
            metrics = calculate_model_fit_metrics(
                statistics["value"],
                statistics["dof"],
                result.get("free_parameter_count", 0),
                channel_count=result.get("channel_count"),
            )
            result["model_key"] = spec.key
            result["model_family"] = spec.family
            result["absorption_mode"] = spec.absorption_mode
            if metrics.dof == 0:
                result.setdefault("fit_convergence_warnings", []).append("No positive fit degrees of freedom")
            result["shape_status"] = _xray_shape_diagnostics(spec, result)
            result["derived_parameters"] = {}
            if spec.family == "bbody":
                parameter = _parameter_by_name(result.get("parameters") or {}, "bbody.kT")
                if parameter is not None:
                    result["derived_parameters"]["rest_kT_keV"] = (
                        (1.0 + float(redshift)) * float(parameter["value"])
                    )
            if spec.family == "bknpower":
                parameter = _parameter_by_name(result.get("parameters") or {}, "bknpower.BreakE")
                if parameter is not None:
                    result["derived_parameters"]["rest_break_energy_keV"] = (
                        (1.0 + float(redshift)) * float(parameter["value"])
                    )
            if spec.family in {"apec", "double_apec"} and spec.absorption_mode == "none":
                message = (
                    "APEC candidate intentionally omits both Galactic and intrinsic "
                    "absorption; its information criterion tests that distinct assumption."
                )
                result.setdefault("warnings", []).append(message)
            candidates[spec.key] = result
            raw_metrics[spec.key] = metrics
            _write_xray_candidate_summary(
                candidate_dir / "summary_zh.txt", spec, result, metrics
            )
        except Exception as exc:
            failure = f"{type(exc).__name__}: {exc}"
            failures[spec.key] = failure
            failure_log = _write_xray_failure_log(candidate_dir, spec, failure)
            # A failed comparison candidate must not advertise a replayable
            # XSPEC session, even if the exception occurred after XSPEC saved it.
            for xcm in candidate_dir.glob("*.xcm"):
                try:
                    xcm.unlink()
                except OSError:
                    pass
            failure_payload = {
                "model_key": spec.key,
                "model_expression": spec.expression,
                "status": "failed",
                "error": failure,
                "xspec_log": str(failure_log),
            }
            (candidate_dir / "fit_failure.json").write_text(
                json.dumps(failure_payload, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
            _write_xray_candidate_summary(
                candidate_dir / "summary_zh.txt", spec, None, None, failure
            )

    if not candidates:
        raise RuntimeError(
            "All X-ray model candidates failed: "
            + "; ".join(f"{key}: {value}" for key, value in failures.items())
        )

    metrics, ranking, effective_metric, metric_warnings = _decorate_model_metrics(
        raw_metrics, selection_metric
    )
    warning_messages.extend(metric_warnings)
    adopted_key, adopted_reason, selection_warnings = _choose_xray_model(
        specs, candidates, metrics, ranking, effective_metric,
        prefer_constrained=any(spec.absorption_mode == "free_single" for spec in specs_tuple),
    )
    warning_messages.extend(selection_warnings)
    if reference_model in failures:
        warning_messages.append(f"Reference candidate {reference_model} failed: {failures[reference_model]}")
    absorption = _absorption_comparisons(candidates, metrics)
    for key, result in candidates.items():
        result["metrics"] = {
            "statistic": metrics[key].statistic,
            "dof": metrics[key].dof,
            "free_parameters": metrics[key].free_parameters,
            "effective_bins": metrics[key].effective_bins,
            "aic": metrics[key].aic,
            "aicc": metrics[key].aicc,
            "bic": metrics[key].bic,
            "delta": metrics[key].delta,
            "delta_aic": metrics[key].delta_aic,
            "delta_aicc": metrics[key].delta_aicc,
            "delta_bic": metrics[key].delta_bic,
            "akaike_weight": metrics[key].akaike_weight,
            "ranking_metric": metrics[key].ranking_metric,
        }
        result_json = (result.get("fit_products") or {}).get("result_json")
        if result_json:
            Path(result_json).write_text(
                json.dumps(result, ensure_ascii=False, indent=2, default=str) + "\n",
                encoding="utf-8",
            )
        _write_xray_candidate_summary(
            output / "models" / key / "summary_zh.txt",
            specs[key],
            result,
            metrics[key],
        )

    comparison = XRayModelComparisonResult(
        candidates=candidates,
        metrics=metrics,
        failures=failures,
        ranking=ranking,
        adopted_key=adopted_key,
        adopted_reason=adopted_reason,
        selection_metric=effective_metric,
        warnings=tuple(warning_messages),
        absorption_comparisons=absorption,
        reference_key=reference_model,
    )
    json_path = output / "model_comparison.json"
    text_path = output / "model_comparison.txt"
    comparison.comparison_json = str(json_path)
    comparison.comparison_txt = str(text_path)
    json_path.write_text(
        json.dumps(comparison.to_dict(), ensure_ascii=False, indent=2, default=str) + "\n",
        encoding="utf-8",
    )
    profile_error_line = (
        "Profile errors: " + str(error_metadata["profile_error_label"])
        if fit_kwargs.get("calculate_errors", True)
        else "Profile errors: disabled"
    )
    text_lines = [
        f"Adopted model: {adopted_key}",
        f"Reason: {adopted_reason}",
        f"Ranking metric: {effective_metric}",
        *([f"Reference model: {reference_model}"] if reference_model else []),
        profile_error_line,
        f"Profile error delta statistic: {error_metadata['error_delta_stat']:g}",
        "",
        "key statistic/dof k AIC AICc BIC delta weight",
    ]
    for key in ranking:
        item = metrics[key]
        text_lines.append(
            f"{key} {item.statistic:.6g}/{item.dof} {item.free_parameters} "
            f"{item.aic:.6g} {item.aicc if item.aicc is not None else 'N/A'} "
            f"{item.bic:.6g} {item.delta:.6g} {item.akaike_weight:.6g}"
        )
    if failures:
        text_lines.extend(["", "Failed candidates:"])
        text_lines.extend(f"{key}: {value}" for key, value in failures.items())
    if warning_messages:
        text_lines.extend(["", "Warnings:", *warning_messages])
    text_path.write_text("\n".join(text_lines) + "\n", encoding="utf-8")
    return comparison


def _validate_fit_catalogs(catalogs) -> None:
    from jinwu.instruments import Catalog

    if not catalogs:
        raise TypeError("fit() requires at least one Catalog")
    for catalog in catalogs:
        if not isinstance(catalog, Catalog):
            raise TypeError("fit() accepts Catalog inputs from jinwu.instruments.scan()")
        if not catalog.bundles:
            raise RuntimeError(f"Catalog has no spectrum bundles ready for fit: {catalog.root}")
        for manifest in catalog.manifests:
            if manifest.instrument.upper() != "WXT":
                continue
            source_ids = {
                bundle.source_id
                for bundle in manifest.bundles
                if bundle.source_id is not None
            }
            if len(source_ids) > 1:
                raise ValueError(
                    "fit() requires one WXT source per Catalog; "
                    "call catalog.select_source('sN') first"
                )


def _fit_prepare_outdir(catalogs, prepare_outdir: str | Path | None) -> Path | None:
    if prepare_outdir is not None:
        return Path(prepare_outdir).expanduser().resolve()
    if len(catalogs) == 1:
        return None

    parents = {catalog.root.expanduser().resolve().parent for catalog in catalogs}
    if len(parents) != 1:
        raise ValueError(
            "Joint fit Catalog roots must share one parent directory, "
            "or pass prepare_outdir explicitly"
        )
    return parents.pop() / "jointfit"


def _fit_catalog_input(catalogs, *, prepare_outdir: Path | None):
    from jinwu.instruments import Catalog

    if len(catalogs) == 1:
        return catalogs[0]
    root = prepare_outdir if prepare_outdir is not None else catalogs[0].root.parent
    return Catalog(
        root=root,
        manifests=[
            manifest
            for catalog in catalogs
            for manifest in catalog.manifests
        ],
        warnings=[
            warning
            for catalog in catalogs
            for warning in catalog.warnings
        ],
    )


@xspec_session()
def fit(
    *catalogs: Catalog,
    outdir: str | Path | None = None,
    prepare_outdir: str | Path | None = None,
    overwrite: bool = True,
    energy_ranges: Mapping[str, tuple[float, float]] | None = None,
    **fit_kwargs,
) -> dict:
    """Prepare scanned spectrum catalogs and run one XSPEC fit."""
    from .spectrum_prep import prepare_spectra

    if "group_min" in fit_kwargs:
        raise TypeError("fit() uses InstrumentConfig.group_min_counts and has no group_min override")

    _validate_fit_catalogs(catalogs)
    resolved_prepare_outdir = _fit_prepare_outdir(catalogs, prepare_outdir)
    prepared = prepare_spectra(
        _fit_catalog_input(catalogs, prepare_outdir=resolved_prepare_outdir),
        outdir=resolved_prepare_outdir,
        overwrite=overwrite,
    )
    if not prepared.spectra or any(not spectrum.ready for spectrum in prepared.spectra):
        raise RuntimeError("fit() requires all prepared spectra to be ready")

    prepared_input = prepared.spectra[0] if len(prepared.spectra) == 1 else tuple(prepared.spectra)
    fit_outdir = Path(outdir).expanduser().resolve() if outdir is not None else prepared.root / "fit"
    results = fit_prepared(
        prepared_input,
        outdir=fit_outdir,
        energy_ranges=energy_ranges,
        **fit_kwargs,
    )
    results["catalogs"] = tuple(catalogs)
    results["prepared_catalog"] = prepared
    results["prepared_spectra"] = tuple(prepared.spectra)
    results["prepare_root"] = str(prepared.root)
    return results
