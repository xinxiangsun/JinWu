"""Prepare and fit WXT spectra and register the selected models and diagnostics."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import logging
from pathlib import Path
from typing import Any, Mapping

from astropy.io import fits
import numpy as np

from jinwu.instruments import Catalog
from jinwu.instruments.config import InstrumentConfig
from jinwu.integrations.xspec.session import xspec_session
from jinwu.ogip.channels import channel_mask_for_band
from jinwu.spectral.parameters import _fit_point
from jinwu.spectral.spectrum_prep import PreparedSpectrum, prepare_spectra
from jinwu.utils.provenance import write_json
from jinwu.workflows.pipeline import PipelineStatus, StageResult

from ..fit_kwargs import model_fit_options
from .observation import WXTPointingInput
from .spectra import build_wxt_spectrum_manifest

logger = logging.getLogger(__name__)


def fit_count_audit(
    files: Mapping[str, Any], band_keV: tuple[float, float],
    noticed: Mapping[str, float], groups: int,
) -> dict[str, Any]:
    """Account for raw ON/OFF counts in a WXT fit, before background scaling.

    WXT filters QUALITY and the two energy endpoints. Check the reconstructed
    group count against the live XSPEC result before reporting any totals.
    """
    grouped = fits.getdata(files["grouped_pha"], "SPECTRUM")
    background = fits.getdata(files["background_pha"], "SPECTRUM")
    if "COUNTS" not in grouped.names or "COUNTS" not in background.names:
        return {"available": False, "reason": "Raw ON/OFF counts unavailable"}
    channels = grouped["CHANNEL"]
    with fits.open(files["rmf"], memmap=False) as hdus:
        ebounds = hdus["EBOUNDS"]
        grid = ebounds.data["CHANNEL"]
        indices = np.searchsorted(grid, channels)
        if (np.any(indices >= len(grid)) or not np.array_equal(channels, grid[indices])
                or not np.array_equal(channels, background["CHANNEL"])):
            raise ValueError("Cannot match grouped WXT channels to the background and response")
        rule = files.get("channel_rule") or "contained"
        in_band = channel_mask_for_band(ebounds, band_keV, rule=rule)[indices]
        usable = channel_mask_for_band(ebounds, (noticed["emin"], noticed["emax"]))[indices]
    quality = grouped["QUALITY"]
    used = usable & (quality == 0)
    if np.count_nonzero(used & (grouped["GROUPING"] != -1)) != groups or np.any(used & ~in_band):
        raise ValueError("Grouped WXT channel selection disagrees with XSPEC")

    on, off = grouped["COUNTS"], background["COUNTS"]
    if any(np.any(x < 0) or not np.array_equal(x, np.rint(x)) for x in (on, off)):
        raise ValueError("Expected nonnegative integer WXT source and background counts")

    def counts(mask):
        return {"on": int(on[mask].sum()), "off": int(off[mask].sum())}

    return {
        "available": True, "band_keV": band_keV, "groups": groups, "channel_rule": rule,
        "native": counts(in_band), "used": counts(used),
        "excluded_by_quality": {str(q): counts(in_band & (quality == q))
                                for q in np.unique(quality[in_band]) if q != 0},
        "excluded_by_energy": counts(in_band & (quality == 0) & ~usable),
    }


@dataclass(frozen=True, slots=True)
class WXTFitter:
    """Use one configuration and one flux band for every interval in an observation."""

    inputs: WXTPointingInput
    config: InstrumentConfig
    workspace: Path
    analysis_workspace: Path
    flux_band_keV: tuple[float, float]

    def _prepare_one(self, label: str, products: Mapping, prefix: str = "") -> PreparedSpectrum:
        manifest = build_wxt_spectrum_manifest(
            source=Path(products[prefix + "source_pha"]), background=Path(products[prefix + "background_pha"]),
            arf=Path(products[prefix + "arf"]), rmf=Path(products[prefix + "rmf"]),
            obsid=self.inputs.obsid, detector="WXT", source_id=label,
            layout="jinwu_wxt_pipeline", provenance="jinwu_pipeline",
        )
        fit_dir = self.analysis_workspace / "fit" / label
        catalog = Catalog(root=manifest.root, manifests=[manifest])
        if self.analysis_workspace != self.workspace:
            from ..fit_cache import prepare_wxt_cached

            return prepare_wxt_cached(catalog, self.config, self.workspace / "prepared" / label)
        prepared_catalog = prepare_spectra(
            catalog,
            outdir=fit_dir / "prepared",
            config=self.config,
            overwrite=True,
        )
        if not prepared_catalog.spectra or not prepared_catalog.spectra[0].ready:
            detail = "; ".join(prepared_catalog.diagnostics) or "unknown preparation failure"
            raise RuntimeError(f"Unable to prepare {label} spectrum: {detail}")
        return prepared_catalog.spectra[0]

    @xspec_session()
    def _fit(self, label: str, prepared, galactic_nh: float, *, joint: bool = False):
        """Pass the same source, model and cflux settings to both likelihood paths."""
        settings = self.config.fitting
        options = dict(
            model_class=settings.model_class, absorption_mode=settings.absorption_mode,
            candidate_keys=settings.candidate_keys, galactic_nh_1e22=galactic_nh,
            redshift=self.inputs.redshift, flux_band_keV=self.flux_band_keV,
            srcname=self.inputs.target_name, instname="WXT_bins_joint" if joint else f"WXT_{label}",
        )
        if settings.method == "bxa":
            from jinwu.spectral.bxa_fit import fit_xray_models_bxa

            return fit_xray_models_bxa(
                prepared, outdir=self.analysis_workspace / "bxa" / label,
                plot_predictive=self.config.plotting.enabled,
                stat_method=settings.statistic, abundance=settings.abundance,
                cross_section=settings.cross_section, **options, **asdict(self.config.bxa),
            )

        from jinwu.spectral.fit import fit_xray_models

        if self.analysis_workspace != self.workspace:
            from ..fit_cache import candidate_fitter

            options["candidate_fitter"] = candidate_fitter(self.workspace / "candidate_fits")
        if joint:
            options["shared_absorption_only"] = True
        fit_dir = self.analysis_workspace / "fit" / label
        comparison = fit_xray_models(
            prepared, outdir=fit_dir, selection_metric=settings.selection_metric,
            **options, **model_fit_options(self.config, plots=True),
        )
        if settings.method == "chain":
            # The comparison leaves the last candidate loaded. Do not sample
            # that live session under the adopted candidate's name.
            adopted_key = getattr(comparison, "adopted_key", None)
            try:
                import xspec  # noqa: PLC0415 - 惰性、可选依赖

                xspec.AllData.clear()
                xspec.AllModels.clear()
            except Exception:  # noqa: BLE001 - 缺 xspec 时无遗留会话可清，安全跳过
                pass
            chain_status: dict[str, Any] = {
                "status": "skipped",
                "adopted_key": adopted_key,
                "reason": (
                    "pipeline comparison layer does not retain the adopted model's "
                    "XSPEC session; refusing to sample the last-evaluated (possibly "
                    "non-adopted) candidate. Use fit_spectral(method='chain') or call "
                    "run_xspec_chain directly on the adopted candidate's prepared "
                    "spectrum."
                ),
            }
            write_json(fit_dir / "chain_status.json", chain_status)
            logger.warning(
                "XSPEC MCMC chain skipped for %s: %s", label, chain_status["reason"]
            )

        return comparison

    def _fit_bins_joint(self, segments, galactic_nh: float):
        """Share the extra absorbing column while retaining one model per bin."""
        if self.config.fitting.method != "mle":
            raise NotImplementedError("WXT shared-NH bin comparison currently requires method='mle'")
        prepared = [self._prepare_one(f"bb{int(item['index']):03d}", item) for item in segments]
        joint = self._fit("wxt_bins_joint", prepared, galactic_nh, joint=True)
        selected = joint.adopted_fit
        groups = selected.get("per_group", [])
        indices = [group.get("spectrum_indices", []) for group in groups]
        if (len(groups) != len(segments) or any(len(index) != 1 for index in indices)
                or sorted(index[0] for index in indices) != list(range(1, len(segments) + 1))):
            raise RuntimeError("Joint fit did not return one independent group per WXT bin")
        fits = {"wxt_bins_joint": joint}
        for group in groups:
            item = segments[int(group["spectrum_indices"][0]) - 1]
            label = f"bb{int(item['index']):03d}"
            members = group["member_spectra"]
            fits[label] = dict(
                selected, parameters=group["parameters"], flux_unabs=group.get("flux_unabs"),
                flux_abs=group.get("flux_abs"), joint_fit="wxt_bins_joint",
                statistics_scope="all_WXT_bins_joint", group_index=group["group_index"],
                noticed_energy_ranges={key: limits for key, limits in selected["noticed_energy_ranges"].items()
                                       if key in members},
                cflux_extrapolated_spectra=[key for key in selected["cflux_extrapolated_spectra"] if key in members],
            )
        return fits

    def run(self, context: Mapping[str, StageResult]) -> StageResult:
        summary_path = self.analysis_workspace / "fit" / "fit_summary.json"
        if not self.config.fitting.enabled:
            write_json(summary_path, {"enabled": False, "fits": {}})
            return StageResult(outputs={"summary": str(summary_path)}, data={"fits": {}})
        galactic_nh = float(context["galactic_absorption"].data["tbabs_nh_1e22"])
        ogip = context["ogip_finalize"].outputs
        comparisons: dict[str, Any] = {}
        failure_logs: dict[str, dict[str, str]] = {}

        intervals = {}
        for label in self.config.fitting.comparison_intervals:
            if label not in {"pipeline", "t100", "t90"}:
                continue
            products = context["pipeline_spectrum"].outputs if label == "pipeline" else ogip
            prefix = "t100_" if label == "t100" else ""
            if prefix + "source_pha" in products:
                intervals[label] = (products, prefix)

        segments = [item for item in context["bayesian_block_spectra"].data.get("segments", [])
                    if item.get("fit_eligible", True) and item.get("source_pha")]
        # A lone block has no inter-bin links. Never silently replace a
        # multi-bin shared-NH analysis with independent BXA fits.
        if self.config.fitting.method == "bxa" and len(segments) == 1:
            item = segments[0]
            intervals[f"bb{int(item['index']):03d}"] = (item, "")
            segments = []

        for label, (products, prefix) in intervals.items():
            try:
                prepared = self._prepare_one(label, products, prefix)
                comparisons[label] = self._fit(label, prepared, galactic_nh)
            except Exception as exc:
                detail = f"{type(exc).__name__}: {exc}"
                logger.warning("Fit failed for interval %s: %s", label, detail)
                comparisons[label] = {"fit_error": detail}
                failure_logs[label] = {"interval": detail}

        if segments:
            try:
                comparisons.update(self._fit_bins_joint(segments, galactic_nh))
            except Exception as exc:
                detail = f"{type(exc).__name__}: {exc}"
                logger.warning("Shared-NH WXT bin fit failed: %s", detail)
                comparisons["wxt_bins_joint"] = {"fit_error": detail}
                failure_logs["wxt_bins_joint"] = {"interval": detail}

        return self._save_results(comparisons, failure_logs, summary_path)

    def _save_results(self, comparisons, failure_logs, summary_path: Path) -> StageResult:
        """Persist fit metadata and register every output needed for a valid resume."""
        model_root = self.analysis_workspace / ("bxa" if self.config.fitting.method == "bxa" else "fit")
        for label in failure_logs:
            for path in sorted((model_root / label / "models").glob("*/fit_failure.log")):
                failure_logs[label][path.parent.name] = str(path)

        def _is_failed(value: Any) -> bool:
            return isinstance(value, dict) and "fit_error" in value

        fit_results = {
            key: _fit_point(getattr(value, "adopted_fit", value))
            for key, value in comparisons.items()
            if not _is_failed(value)
        }
        fields = (
            "statistics", "model", "parameters", "flux_abs", "flux_unabs", "flux_band_keV",
            "per_group", "data_groups", "shared_absorption_only", "joint_fit", "statistics_scope",
            "group_index", "rate", "fit_products", "report_txt", "plot_fit", "plot_fits", "warnings",
            "xspec_settings", "model_key", "model_family", "absorption_mode", "metrics", "shape_status",
            "derived_parameters", "effective_statistic", "effective_statistic_verified",
            "noticed_energy_ranges", "cflux_extrapolated_spectra", "fit_convergence_warnings",
        )
        outputs = {"summary": str(summary_path)}
        compact = {}
        for label, value in fit_results.items():
            record = {key: value.get(key) for key in fields}
            record["requested_statistic"] = self.config.fitting.statistic
            if value.get("best_fit"):
                record["best_fit"] = value["best_fit"]
            # Joint fits also produce one record per member with its own coverage.
            if label != "wxt_bins_joint" and value.get("noticed_energy_ranges"):
                (key, limits), = value["noticed_energy_ranges"].items()
                files, = (item for item in value["input_files"] if item["source_id"] == label)
                band = self.config.spectrum.fit_energy_range_keV or self.config.energy_range_keV
                record["fit_counts"] = fit_count_audit(files, band, limits, value["noticed_group_counts"][key])
                outputs[f"{label}_grouped_pha"] = files["grouped_pha"]
            compact[label] = record
        comparison_payload: dict[str, Any] = {}
        for key, value in comparisons.items():
            if _is_failed(value):
                comparison_payload[key] = {
                    "adopted_key": None,
                    "adopted_reason": value["fit_error"],
                    "candidates": {},
                }
            elif hasattr(value, "to_dict"):
                comparison_payload[key] = value.to_dict()
            else:
                comparison_payload[key] = {
                    "adopted_key": compact.get(key, {}).get("model_key"),
                    "adopted_reason": "legacy single-model fit",
                    "candidates": {compact.get(key, {}).get("model_key") or "legacy": compact.get(key, {})},
                }
        for label, value in comparisons.items():
            if hasattr(value, "failures"):
                for candidate_key in value.failures:
                    path = model_root / label / "models" / candidate_key / "fit_failure.log"
                    if path.is_file():
                        failure_logs.setdefault(label, {})[candidate_key] = str(path)
        write_json(
            summary_path,
            {
                "enabled": True,
                "fits": compact,
                "model_comparisons": comparison_payload,
                "failure_logs": failure_logs,
            },
        )

        def register_products(prefix, products):
            for name, value in (products or {}).items():
                if name == "plots":
                    for index, path in enumerate(value):
                        outputs[f"{prefix}_plot_{index}"] = str(path)
                elif value:
                    outputs[f"{prefix}_{name}"] = str(value)

        for key, value in compact.items():
            if value.get("report_txt"):
                outputs[f"{key}_report"] = str(value["report_txt"])
            register_products(key, value.get("fit_products"))
        for label, value in comparisons.items():
            if hasattr(value, "comparison_json") and value.comparison_json:
                outputs[f"{label}_model_comparison_json"] = str(value.comparison_json)
            if hasattr(value, "comparison_txt") and value.comparison_txt:
                outputs[f"{label}_model_comparison_txt"] = str(value.comparison_txt)
            for candidate_key, candidate in getattr(value, "candidates", {}).items():
                register_products(f"{label}_{candidate_key}", candidate.get("fit_products"))
                summary = model_root / label / "models" / candidate_key / "summary_zh.txt"
                if summary.is_file():
                    outputs[f"{label}_{candidate_key}_summary_zh"] = str(summary)
            for candidate_key in getattr(value, "failures", {}):
                candidate_dir = model_root / label / "models" / candidate_key
                failure_json = candidate_dir / "fit_failure.json"
                failure_summary = candidate_dir / "summary_zh.txt"
                failure_log = candidate_dir / "fit_failure.log"
                if failure_json.is_file():
                    outputs[f"{label}_{candidate_key}_failure_json"] = str(failure_json)
                if failure_summary.is_file():
                    outputs[f"{label}_{candidate_key}_summary_zh"] = str(failure_summary)
                if failure_log.is_file():
                    outputs[f"{label}_{candidate_key}_xspec_log"] = str(failure_log)
        return StageResult(
            status=PipelineStatus.COMPLETED if fit_results else PipelineStatus.FAILED,
            message=None if fit_results else "No requested spectral fit succeeded; inspect failure_logs",
            outputs=outputs,
            data={
                "fits": compact,
                "model_comparisons": comparison_payload,
                "failure_logs": failure_logs,
            },
        )
