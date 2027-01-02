"""Spectral fit dispatch and X-ray model comparison workflows."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Literal, Mapping, Sequence

from jinwu.reporting.spectral import render_model_comparison, render_xray_candidate
from jinwu.settings import FitConfig, get_fit_settings
from jinwu.integrations.xspec.fit import (
    XspecChainParameter,
    XspecChainResult,
    fit_prepared,
    run_xspec_chain,
)
from jinwu.integrations.xspec.results import _profile_error_metadata
from jinwu.integrations.xspec.session import xspec_session

from .parameters import _requested_fit_band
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
    from jinwu.instruments.config import InstrumentConfig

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
    model: str | None = None,
    **kwargs: Any,
):
    """用 ``jw.fit_spectrum`` 拟合已准备的谱，需要可用的 PyXspec 环境。

    ``prepared`` 可传 ``jw.spectrum`` 的结果、联合谱或已准备谱的序列。
    ``model`` 为 XSPEC 表达式，``outdir`` 指定产物目录。例中柱密度是示意值，
    单位为 10²² cm⁻²，请按实际视线修改。

    .. code-block:: python

        import jinwu as jw

        fit = jw.fit_spectrum(
            spec, model="tbabs*powerlaw", method="mle", outdir="fit",
            galactic_nh_1e22=0.05, stat_method="cstat",
        )
        print(fit["statistics"])
        print(jw.table(fit))

    先核对实际统计量、残差和误差状态。``model`` 和原有 ``model_name`` 任选一个。
    方法优先使用显式指定的 ``method``，随后是 ``settings.method``，最后是
    :func:`jinwu.settings.get_fit_settings` 中的设置。

    Returns
    -------
    dict or BXAFitResult
        ``"mle"`` 返回拟合字典。``"chain"`` 在拟合后的 XSPEC 会话中运行链，
        将 ``XspecChainResult`` 放在字典的 ``"xspec_chain"`` 键下。
        ``"bxa"`` 需要额外的 BXA 环境，返回 ``BXAFitResult``。

    Notes
    -----
    拟合阶段的关键字传递给对应后端。链路径和选项分别用 ``chain_path``、
    ``chain_kwargs`` 传入。详见 :func:`jinwu.integrations.xspec.fit.fit_prepared`、
    :func:`jinwu.integrations.xspec.fit.run_xspec_chain` 和
    :func:`jinwu.spectral.bxa_fit.fit_prepared_bxa`。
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
    if model is not None:
        if "model_name" in fit_kwargs:
            raise ValueError("Supply only one of model and model_name")
        fit_kwargs["model_name"] = model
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
            (candidate_dir / "summary_zh.txt").write_text(render_xray_candidate(failure_payload) + "\n", encoding="utf-8")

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
        (output / "models" / key / "summary_zh.txt").write_text(
            render_xray_candidate(result) + "\n", encoding="utf-8",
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
    payload = comparison.to_dict()
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")
    profile = {**error_metadata, "calculate_errors": fit_kwargs.get("calculate_errors", True)}
    text_path.write_text(render_model_comparison(payload, profile=profile) + "\n", encoding="utf-8")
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
    config: InstrumentConfig | None = None,
    outdir: str | Path | None = None,
    prepare_outdir: str | Path | None = None,
    overwrite: bool = True,
    energy_ranges: Mapping[str, tuple[float, float]] | None = None,
    **fit_kwargs,
) -> dict:
    """Group with each catalog's spectral settings and run one XSPEC fit.

    A supplied config overrides the scan settings for a single instrument.
    Explicit emin/emax or per-spectrum energy_ranges (keV) apply before grouping.
    """
    from .spectrum_prep import prepare_spectra

    if "group_min" in fit_kwargs:
        raise TypeError("fit() uses config.spectrum.group_min_counts and has no group_min override")

    _validate_fit_catalogs(catalogs)
    resolved_prepare_outdir = _fit_prepare_outdir(catalogs, prepare_outdir)
    prepared = prepare_spectra(
        _fit_catalog_input(catalogs, prepare_outdir=resolved_prepare_outdir),
        config=config, outdir=resolved_prepare_outdir, energy_ranges=energy_ranges,
        fit_energy_range_keV=_requested_fit_band(fit_kwargs),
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
