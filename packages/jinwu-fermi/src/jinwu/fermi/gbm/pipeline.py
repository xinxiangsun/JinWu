"""Orchestrate resumable Fermi/GBM analysis and retain the public import surface."""

from __future__ import annotations

from dataclasses import replace
from datetime import timedelta
import json
import logging
import os
from pathlib import Path
import shutil
import subprocess
from typing import Any, ClassVar, Iterable, Literal, Mapping, Self, Sequence

from jinwu.instruments import Catalog
from jinwu.instruments.config import GBMAnalysisConfig, InstrumentConfig
from jinwu.workflows.pipeline import (
    InstrumentPipeline, PipelineStage, PipelineStatus, StageResult, _fingerprint,
    register_pipeline,
)
from jinwu.time import Time

from ..detectors import _normalise_detector
from ..layout import find_product_files, validate_archive_rules
from .archive import (
    _detector_of, _is_valid_fits, fetch_gbm_continuous_products, fetch_gbm_products_for_interval,
)
from .background import (
    GBMBackgroundSummary, integrate_background_interval, validate_background_residuals,
)
from .cli import main
from .dependencies import gbm_stage_sources
from .coverage import (
    GBMCoverageResult, GBMDetectorSelection, GBMPosHistSelection, check_gbm_coverage,
    estimate_gbm_orbit_period, find_gbm_poshist, select_gbm_detectors,
)
from .extraction import (
    GBMSpectralProducts,
    extract_gbm_spectral_products, write_spectra,
)
from .fitting import (
    KEV_TO_ERG as KEV_TO_ERG, _fit_gbm_spectra,
    powerlaw_energy_flux_per_norm,
)
from .intervals import (
    _coverage_blockers, _tte_gti_coverage, _validate_intervals, background_windows,
    gti_intervals_for_paths, tte_coverage,
)
from .lightcurves import write_lightcurves
from .ogip import read_ogip_products
from .products import (
    GBMDataManifest, GBMFlareInterval, GBMPipelineInput, GBMPipelineResult, _CatalogProduct,
    _as_scalar_time as _as_scalar_time, write_product,
)
from .report import write_report
from .response_generation import _generate_responses_drm_gen, _generate_responses_official
from .response_selection import single_response

logger = logging.getLogger(__name__)

__all__ = [
    "GBMFlareInterval",
    "GBMPosHistSelection",
    "GBMCoverageResult",
    "GBMDetectorSelection",
    "GBMDataManifest",
    "GBMBackgroundSummary",
    "GBMSpectralProducts",
    "check_gbm_coverage",
    "select_gbm_detectors",
    "find_gbm_poshist",
    "estimate_gbm_orbit_period",
    "fetch_gbm_continuous_products",
    "extract_gbm_spectral_products",
    "integrate_background_interval",
    "validate_background_residuals",
    "GBMPipelineInput",
    "GBMPipelineResult",
    "GBMPipeline",
    "background_windows",
    "tte_coverage",
    "single_response",
    "gti_intervals_for_paths",
    "read_ogip_products",
    "powerlaw_energy_flux_per_norm",
    "main",
]


def _official_response_available(executable: str) -> bool:
    return shutil.which(executable) is not None


def _drm_gen_available() -> tuple[bool, str | None]:
    """Probe the pure-Python response stack without requiring it."""
    try:
        import gbm_drm_gen  # noqa: F401
        import gbmgeometry  # noqa: F401
        import responsum  # noqa: F401
    except ImportError as exc:
        return False, f"gbm_drm_gen stack not importable: {exc}"
    if not os.environ.get("BALROG_DB"):
        return False, "BALROG_DB environment variable is not set"
    return True, None


def _resolve_response_backend(analysis: GBMAnalysisConfig) -> tuple[str | None, str]:
    """Pick an available response backend under the configured policy."""
    official_ok = _official_response_available(analysis.response_generator_executable)
    drm_ok, drm_note = _drm_gen_available()
    backend = analysis.response_backend
    if backend == "official":
        if official_ok:
            return "official", "official SA_GBM_RSP_Gen.pl selected"
        return None, f"official response generator unavailable: {analysis.response_generator_executable!r} not on PATH"
    if backend == "gbm_drm_gen":
        if drm_ok:
            return "gbm_drm_gen", "pure-Python gbm_drm_gen selected"
        return None, f"gbm_drm_gen unavailable: {drm_note}"
    # auto: prefer the official generator, degrade to the pure-Python stack.
    if official_ok:
        return "official", "official SA_GBM_RSP_Gen.pl selected"
    if drm_ok:
        return "gbm_drm_gen", "auto-degraded to pure-Python gbm_drm_gen"
    return None, f"no response generator available (official missing; gbm_drm_gen: {drm_note})"


@register_pipeline("fermi.gbm")
class GBMPipeline(InstrumentPipeline["GBMPipelineInput", GBMPipelineResult]):
    """Resumable GBM continuous-data pipeline for one sky target.

    Stages run local-first: ``download=False`` never touches the network and
    every gate that cannot be passed scientifically stops the run with
    ``needs_review`` instead of fabricating a flux or upper limit.

    Stage data contracts (keys produced in ``StageResult.data``):
      coverage:  {status, segments_met, coverage_fraction, covered_exposure_s,
                  detector_angles_deg, poshist_path, tte_gti_applied, cadence_s, reasons}
      detectors: {all_detectors, nai, bgo}  (GBMDetectorSelection dict)
      download:  {tte: {det: [path]}, cspec: {det: [path]}, poshist_path,
                  tte_coverage: {det: {required_intervals_met, covered_intervals_met,
                                       missing_intervals_met} or {error}}}
      windows:   {segment_met, source_explicit, per_detector: {det: {background_windows_met, flags}}, warnings}
      spectra:   {per_detector: {det: {pha, bak, kind, band_keV}}}
      response:  {rsp: {det: path}, response_backend}
      fit:       {science_result, fits: {nai|bgo: [{gamma, ...}]}, fractional_systematics,
                  significance: {nai, bgo, primary, threshold_sigma}, warnings}
    """

    stage_local_code = True
    stages: ClassVar[tuple[PipelineStage, ...]] = (
        PipelineStage("preflight"),
        PipelineStage("coverage", ("preflight",)),
        PipelineStage("detectors", ("coverage",)),
        PipelineStage("download", ("coverage", "detectors")),
        PipelineStage("windows", ("coverage", "detectors", "download")),
        PipelineStage("lightcurve", ("detectors", "download", "windows")),
        PipelineStage("spectra", ("detectors", "download", "windows")),
        PipelineStage("response", ("detectors", "download", "windows", "spectra")),
        PipelineStage("fit", ("windows", "spectra", "response")),
        # The report collects warnings from every completed stage.
        PipelineStage("report", (
            "preflight", "coverage", "detectors", "download", "windows",
            "lightcurve", "spectra", "response", "fit",
        )),
    )

    @classmethod
    def from_catalog(
        cls,
        catalog: Catalog,
        *,
        config: InstrumentConfig,
        target_name: str | None = None,
        ra_deg: float,
        dec_deg: float,
        start_utc: str,
        stop_utc: str,
        output_root: str | Path | None = None,
        download: bool = False,
        source_windows_met: tuple[tuple[float, float], ...] | None = None,
        background_windows_met: tuple[tuple[float, float], ...] | None = None,
        poshist_paths: Sequence[str | Path] = (),
        target_id: str | None = None,
        source_name: str | None = None,
    ) -> Self:
        """Bind a scanned GBM archive to one target and UTC interval.

        Use only files listed in the catalog and, with explicit download, those
        returned by the archive fetcher. An explicit position-history selection
        must be a subset of the catalog. Legacy ``source_name`` is an alias for
        ``target_name``, while ``target_id`` remains an optional separate run ID.
        """
        if target_name is None:
            target_name = source_name
        elif source_name is not None and target_name.strip() != source_name.strip():
            raise ValueError("target_name and source_name must agree")
        if target_name is None:
            raise TypeError("target_name is required")
        input_data = GBMPipelineInput(
            root=catalog.root,
            target_id=target_name.strip() if target_id is None else target_id,
            source_name=target_name,
            ra_deg=ra_deg, dec_deg=dec_deg, start_utc=start_utc, stop_utc=stop_utc,
            output_root=output_root, download=download,
            source_windows_met=source_windows_met, background_windows_met=background_windows_met,
            poshist_paths=tuple(str(path) for path in poshist_paths),
        )
        return cls(input_data, config=config, catalog=catalog)

    def __init__(
        self, input_data: GBMPipelineInput, *, config: Any, catalog: Catalog | None = None,
    ):
        super().__init__(input_data, config=config)
        self._catalog_products = None if catalog is None else self._snapshot_catalog(catalog)
        self._catalog_download_key = (
            None if catalog is None else _fingerprint((input_data, self._catalog_products))
        )
        self._stage_handlers = {stage.name: getattr(self, f"_stage_{stage.name}") for stage in self.stages}

    def _snapshot_catalog(self, catalog: Catalog) -> tuple[_CatalogProduct, ...]:
        if catalog.root.expanduser().resolve() != self.input.resolved_root():
            raise ValueError("GBM input root must match catalog.root")
        products: dict[Path, _CatalogProduct] = {}
        for manifest in catalog.manifests:
            if (manifest.instrument.strip().lower() != "gbm"
                    or manifest.scan_mode not in {None, "gbm"} or manifest.layout == "gbm_spectra"):
                raise ValueError("GBM continuous analysis requires an archive catalog scanned in gbm mode")
            for item in manifest.files:
                if item.role not in {"poshist", "tte", "cspec"}:
                    continue
                if item.instrument.strip().lower() != "gbm":
                    raise ValueError(f"Non-GBM product in the continuous catalog: {item.path}")
                path = item.path.expanduser().resolve()
                if item.role == "poshist":
                    product = _CatalogProduct("poshist", None, path)
                elif item.detector is not None:
                    detector = _normalise_detector(item.detector)[0]
                    product = _CatalogProduct("tte" if item.role == "tte" else "cspec", detector, path)
                else:
                    raise ValueError(f"GBM catalog product lacks a detector: {path}")
                if products.setdefault(path, product) != product:
                    raise ValueError(f"Conflicting roles or detectors for GBM catalog file {path}")
        if self.input.poshist_paths:
            requested = tuple(self.input.resolve_path(path) for path in self.input.poshist_paths)
            supplied = {product.path for product in products.values() if product.role == "poshist"}
            if set(requested) - supplied:
                raise ValueError("Explicit GBM position history must be present in the supplied catalog")
            selected = tuple(_CatalogProduct("poshist", None, path) for path in requested)
            archive = tuple(product for product in products.values() if product.role != "poshist")
            return tuple(dict.fromkeys((*selected, *archive)))
        return tuple(products.values())

    def _catalog_files(
        self, role: str, detector: str | None, downloads: Sequence[_CatalogProduct],
    ) -> list[Path]:
        return list(dict.fromkeys(
            item.path for item in (*(self._catalog_products or ()), *downloads)
            if item.role == role and item.detector == detector and item.path.is_file()
        ))

    def _fetched_products(
        self, manifest: GBMDataManifest, *, detectors: Sequence[str] = (),
    ) -> tuple[_CatalogProduct, ...]:
        """Admit only explicit fetch results stored in this run's cache."""
        products = []
        inputs: tuple[tuple[Literal["poshist", "tte", "cspec"], tuple[Path, ...]], ...] = (
            ("poshist", manifest.poshist_paths), ("tte", manifest.tte_paths), ("cspec", manifest.cspec_paths),
        )
        for role, paths in inputs:
            for path in paths:
                path = path.resolve()
                detector = _detector_of(path.name) if role != "poshist" else None
                if path.is_file() and path.is_relative_to(self._cache_dir.resolve()) and (
                    role == "poshist" or detector in detectors
                ):
                    products.append(_CatalogProduct(role, detector, path))
        return tuple(dict.fromkeys(products))

    def _recorded_catalog_downloads(
        self, stage: Literal["coverage", "download"],
    ) -> tuple[_CatalogProduct, ...]:
        if self._catalog_download_key is None or not self.input.download:
            return ()
        filename = "coverage.json" if stage == "coverage" else "data_manifest.json"
        try:
            payload = json.loads((self.workspace / filename).read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError):
            return ()
        record = payload.get("catalog_downloads") if isinstance(payload, dict) else None
        if not isinstance(record, dict) or record.get("selection") != self._catalog_download_key:
            return ()
        files = record.get("files")
        if not isinstance(files, list):
            return ()
        products = []
        for item in files:
            if not isinstance(item, list) or len(item) != 3:
                continue
            role, detector, value = item
            if not isinstance(value, str):
                continue
            path = Path(value).resolve()
            if not path.is_relative_to(self._cache_dir.resolve()):
                continue
            if stage == "coverage" and role == "poshist" and detector is None:
                products.append(_CatalogProduct("poshist", None, path))
            elif (stage == "download" and role in ("tte", "cspec") and detector is not None
                  and detector == _detector_of(path.name)):
                products.append(_CatalogProduct("tte" if role == "tte" else "cspec", detector, path))
        return tuple(dict.fromkeys(products))

    def _catalog_download_record(self, files: Sequence[_CatalogProduct]) -> dict:
        return {
            "selection": self._catalog_download_key,
            "files": [(item.role, item.detector, str(item.path)) for item in files],
        }

    # -- framework hooks ----------------------------------------------------

    def validate_input(self) -> None:
        # GBMPipelineInput.__post_init__ already validates coordinates, times
        # and windows; rebuild the interval to fail fast on any drift.
        _ = self.input.interval
        configured_scanner = getattr(self.config, "scanner", None)
        rules = getattr(self.config, "scan_rules", None)
        if configured_scanner is not None and configured_scanner.strip().casefold() != "gbm":
            raise ValueError("The GBM pipeline requires the 'gbm' scanner for TTE and CSPEC")
        if configured_scanner is None and rules is not None and rules.products:
            raise ValueError("Set scanner='gbm' to apply product pattern overrides in the GBM pipeline")
        validate_archive_rules(rules)

    def include_config_in_input_fingerprint(self) -> bool:
        """Keep GBM preparation caches independent from fit-only options."""
        return False

    def stage_input_dependencies(self, stage: PipelineStage) -> tuple[Path, ...]:
        """Track the inventory inputs, including paths which went missing."""
        if self._catalog_products is not None:
            if stage.name == "coverage":
                return tuple(sorted({
                    item.path for item in (*self._catalog_products, *self._recorded_catalog_downloads("coverage"))
                    if item.role == "poshist"
                }))
            if stage.name in {"download", "windows", "lightcurve", "spectra", "response"}:
                files = (*self._catalog_products, *self._recorded_catalog_downloads("download"))
                paths = {item.path for item in files if stage.name == "response" or item.role != "poshist"}
                if stage.name == "response":
                    paths.update(item.path for item in self._recorded_catalog_downloads("coverage"))
                return tuple(sorted(paths))
            return ()
        manifest = self.workspace / "data_manifest.json"
        if stage.name not in {"download", "windows", "lightcurve", "spectra", "response"} or not manifest.is_file():
            return ()
        payload = json.loads(manifest.read_text(encoding="utf-8"))
        paths = {Path(path) for kind in ("tte", "cspec")
                 for files in payload[kind].values() for path in files}
        # Retain old paths to detect deletions, and discover additions too.
        for kind in ("tte", "cspec"):
            for detector in payload[kind]:
                paths.update(self._find_product_files(kind, detector, self._search_roots()))
        return tuple(sorted(paths))

    def stage_code_dependencies(self, stage: PipelineStage) -> tuple[Path, ...]:
        return gbm_stage_sources(stage.name)

    def stage_config_dependencies(self, stage: PipelineStage) -> Any:
        """Keep detector, timing, response and likelihood settings at their consumers."""
        config, analysis = self.config, self._analysis
        selection = ()
        if self._catalog_products is not None and stage.name in {"coverage", "download"}:
            selection = tuple(
                item for item in self._catalog_products
                if (item.role == "poshist") == (stage.name == "coverage")
            )
        bands = (analysis.nai_band_keV, analysis.bgo_band_keV, config.spectrum.channel_rule)
        backend = (analysis.response_backend, analysis.response_generator_executable)
        windows = (analysis.background_guard_min_s, analysis.background_context_min_s,
                   analysis.background_context_max_s)
        parameters = {
            "preflight": backend,
            "coverage": selection,
            "detectors": (config.detector, analysis.max_nai_angle_deg, analysis.max_nai_detectors,
                          analysis.max_bgo_angle_deg, analysis.max_bgo_detectors),
            "download": (selection, windows, config.scanner, config.scan_rules),
            "windows": windows,
            "lightcurve": (bands, analysis.lc_bin_s),
            "spectra": bands,
            "response": (backend, analysis.response_timeout_s, analysis.rsp2_delta_time_s,
                         bands, analysis.photon_index_primary),
            "fit": (analysis.photon_indices, analysis.bat_comparable_band_keV,
                    analysis.fractional_systematic_floor, analysis.significance_threshold_sigma,
                    config.fitting, config.upper_limit),
            "report": (analysis.photon_indices, bands, analysis.bat_comparable_band_keV,
                       analysis.significance_threshold_sigma, config.upper_limit, config.reporting),
        }
        return config.name, config.pipeline, config.execution, parameters[stage.name]

    def execute_stage(
        self,
        stage: PipelineStage,
        context: Mapping[str, StageResult],
    ) -> StageResult:
        handler = self._stage_handlers.get(stage.name)
        if handler is None:
            raise RuntimeError(f"Unknown GBM pipeline stage {stage.name!r}")
        logger.info("GBM pipeline stage %s: starting", stage.name)
        result = handler(context)
        logger.info("GBM pipeline stage %s: %s", stage.name, result.status.value)
        return result

    def build_result(self, context: Mapping[str, StageResult]) -> GBMPipelineResult:
        stage_status = {stage.name: "pending" for stage in self.stages}
        products: dict[str, str] = {}
        warnings_list: list[str] = []
        review_messages: list[str] = []
        for name, result in context.items():
            stage_status[name] = result.status.value
            products.update(result.outputs)
            for flag in result.data.get("warnings", ()) if isinstance(result.data, dict) else ():
                warnings_list.append(str(flag))
            if result.status == PipelineStatus.NEEDS_REVIEW and result.message:
                review_messages.append(result.message)
        fit_result = context.get("fit")
        science_result = "not_computed"
        if fit_result is not None and fit_result.status == PipelineStatus.COMPLETED:
            science_result = str(fit_result.data.get("science_result", "not_computed"))
        executed = {name for name, status in stage_status.items() if status != "pending"}
        all_names = {stage.name for stage in self.stages}
        fit_needs_review = bool(
            fit_result is not None
            and isinstance(fit_result.data, Mapping)
            and fit_result.data.get("analysis_status") == "needs_review"
        )
        report_result = context.get("report")
        report_needs_review = bool(
            report_result is not None
            and isinstance(report_result.data, Mapping)
            and report_result.data.get("analysis_status") == "needs_review"
        )
        if review_messages:
            science_status = "needs_review"
            message = "; ".join(review_messages)
        elif fit_needs_review or report_needs_review:
            science_status = "needs_review"
            message = "background residual validation requires review"
        elif executed == all_names and all(
            context[name].status == PipelineStatus.COMPLETED for name in all_names
        ):
            science_status = "complete"
            message = None
        elif any(context[name].status == PipelineStatus.FAILED for name in executed):
            science_status = "failed"
            message = "one or more stages failed"
        else:
            science_status = "partial"
            message = "pipeline stopped before the final stage"
        return GBMPipelineResult(
            target_id=self.input.target_id,
            source_name=self.input.source_name,
            science_status=science_status,
            science_result=science_result,
            message=message,
            stages=stage_status,
            products=products,
            warnings=tuple(sorted(set(warnings_list))),
        )

    # -- shared helpers ------------------------------------------------------

    @property
    def _analysis(self) -> GBMAnalysisConfig:
        analysis = getattr(self.config, "gbm_analysis", None)
        return analysis if isinstance(analysis, GBMAnalysisConfig) else GBMAnalysisConfig()

    @property
    def _interval(self) -> GBMFlareInterval:
        return self.input.interval

    @property
    def _cache_dir(self) -> Path:
        return self.workspace / "cache"

    def _search_roots(self) -> list[Path]:
        roots = [self.input.resolved_root(), self._cache_dir]
        return [root for root in roots if root.is_dir()]

    def _coverage_from_payload(self, payload: Mapping[str, Any]) -> GBMCoverageResult:
        return GBMCoverageResult(
            status=payload["status"],
            interval=self._interval,
            coverage_fraction=float(payload["coverage_fraction"]),
            covered_exposure_s=float(payload["covered_exposure_s"]),
            segments_met=tuple(tuple(segment) for segment in payload["segments_met"]),
            reasons=tuple(payload["reasons"]),
            detector_angles_deg=dict(payload["detector_angles_deg"]),
            poshist_path=payload.get("poshist_path"),
            tte_gti_applied=bool(payload["tte_gti_applied"]),
            cadence_s=payload.get("cadence_s"),
        )

    def _stage_preflight(self, context: Mapping[str, StageResult]) -> StageResult:
        analysis = self._analysis
        perl = shutil.which("perl")
        perl_module: bool | None = None
        if perl is not None:
            # FIX(M11): add timeout to prevent infinite hang if Perl/loader is broken
            process = subprocess.run(
                [perl, "-MAstro::FITS::CFITSIO", "-e", "1"],
                check=False,
                capture_output=True,
                text=True,
                timeout=30,
            )
            perl_module = process.returncode == 0
        drm_ok, drm_note = _drm_gen_available()
        try:
            import xspec  # noqa: F401

            xspec_available = True
        except ImportError:
            xspec_available = False
        backend, backend_note = _resolve_response_backend(analysis)
        report = {
            "checks": {
                "gdt_data": shutil.which("gdt-data"),
                "response_generator": shutil.which(analysis.response_generator_executable),
                "perl": perl,
                "perl_astro_fits_cfitsio": perl_module,
                "gbm_drm_gen_available": drm_ok,
                "gbm_drm_gen_note": drm_note,
                "balrog_db": os.environ.get("BALROG_DB"),
                "xspec_available": xspec_available,
            },
            "response_backend_policy": analysis.response_backend,
            "resolved_backend": backend,
            "backend_note": backend_note,
        }
        path = write_product(self.workspace / "preflight.json", report)
        return StageResult(
            outputs={"preflight": str(path)},
            data={"resolved_backend": backend, "backend_note": backend_note},
        )

    def _poshist_day_stamps(self, interval: GBMFlareInterval) -> list[str]:
        """UTC day stamps for every day the interval spans (YYMMDD)."""
        day = interval.start.datetime.replace(hour=0, minute=0, second=0, microsecond=0)
        last_day = interval.stop.datetime.date()
        stamps: list[str] = []
        while day.date() <= last_day:
            stamps.append(day.strftime("%y%m%d"))
            day += timedelta(days=1)
        return stamps

    def _find_poshist_files(self, interval: GBMFlareInterval) -> list[Path]:
        """Readable poshist candidates for every UTC day the interval spans."""
        candidates: dict[Path, None] = {}
        for stamp in self._poshist_day_stamps(interval):
            patterns = (
                f"glg_poshist_all_{stamp}_v*.fit",
                f"glg_poshist_all_{stamp}_v*.fit.gz",
            )
            for root in self._search_roots():
                for pattern in patterns:
                    for path in sorted(root.rglob(pattern)):
                        if _is_valid_fits(path):
                            candidates.setdefault(path.resolve(), None)
        return list(candidates)

    def _select_covering_poshist(
        self, interval: GBMFlareInterval, paths: Iterable[Path]
    ) -> tuple[Path | None, GBMCoverageResult | None]:
        """First poshist whose time range actually covers the interval.

        A file merely named for the start day may not cover the interval
        (intervals crossing UTC midnight need the following day's file), so
        each candidate is verified with the real coverage check.
        """
        best_path: Path | None = None
        best_coverage: GBMCoverageResult | None = None
        for path in paths:
            coverage = check_gbm_coverage(interval, path)
            if coverage.status != "data_missing":
                return path, coverage
            if best_coverage is None:
                best_path, best_coverage = path, coverage
        return best_path, best_coverage

    def _stage_coverage(self, context: Mapping[str, StageResult]) -> StageResult:
        interval = self._interval
        downloads = self._recorded_catalog_downloads("coverage")
        if self._catalog_products is None:
            candidates = [Path(path).expanduser() for path in self.input.poshist_paths]
            if not candidates:
                candidates = self._find_poshist_files(interval)
        else:
            candidates = self._catalog_files("poshist", None, downloads)
        poshist_path, coverage = self._select_covering_poshist(interval, candidates)
        if (coverage is None or coverage.status == "data_missing") and self.input.download:
            # No usable local file, or the local file does not cover the
            # interval: fetch the position history for the interval's days.
            manifest = fetch_gbm_continuous_products(
                interval,
                destination=self._cache_dir,
                products=("poshist",),
            )
            fetched = manifest.poshist_paths
            if self._catalog_products is not None:
                new_files = self._fetched_products(manifest)
                downloads = tuple(dict.fromkeys((*downloads, *new_files)))
                fetched = tuple(item.path for item in new_files if item.role == "poshist")
            fetched_path, fetched_coverage = self._select_covering_poshist(interval, fetched)
            if fetched_coverage is not None and fetched_coverage.status != "data_missing":
                poshist_path, coverage = fetched_path, fetched_coverage
        if coverage is None:
            coverage = check_gbm_coverage(interval, None)
        payload = coverage.to_dict()
        if self._catalog_products is not None:
            payload["catalog_downloads"] = self._catalog_download_record(downloads)
            payload["poshist_origin"] = (
                "catalog" if any(item.path == poshist_path for item in self._catalog_products)
                else "fetch" if poshist_path is not None else None
            )
        out = write_product(self.workspace / "coverage.json", payload)
        if coverage.status in {"none", "data_missing"}:
            reasons = ", ".join(coverage.reasons) or "no visibility"
            return StageResult(
                PipelineStatus.NEEDS_REVIEW,
                outputs={"coverage": str(out)},
                data=payload,
                message=f"GBM coverage {coverage.status}: {reasons}",
            )
        return StageResult(outputs={"coverage": str(out)}, data=payload)

    def _stage_detectors(self, context: Mapping[str, StageResult]) -> StageResult:
        coverage = self._coverage_from_payload(context["coverage"].data)
        analysis = self._analysis
        configured_detector = getattr(self.config, "detector", None)
        if configured_detector:
            detector = _normalise_detector(configured_detector)[0]
            angles = {name: angle for name, angle in coverage.detector_angles_deg.items() if name == detector}
            coverage = replace(coverage, detector_angles_deg=angles)
        selection = select_gbm_detectors(
            coverage,
            max_nai_angle=analysis.max_nai_angle_deg,
            max_nai=analysis.max_nai_detectors,
            max_bgo_angle=analysis.max_bgo_angle_deg,
            max_bgo=analysis.max_bgo_detectors,
        )
        payload = selection.to_dict()
        out = write_product(self.workspace / "detector_selection.json", payload)
        # FIX(C3): empty detector list would crash downstream stages
        if not selection.all_detectors:
            return StageResult(
                PipelineStatus.NEEDS_REVIEW,
                outputs={"detector_selection": str(out)},
                data=payload,
                message="E014: no detector passes angle thresholds",
            )
        return StageResult(outputs={"detector_selection": str(out)}, data=payload)

    def _find_product_files(
        self, kind: str, detector: str, roots: Sequence[Path]
    ) -> list[Path]:
        return find_product_files(kind, detector, roots, rules=getattr(self.config, "scan_rules", None))

    def _stage_download(self, context: Mapping[str, StageResult]) -> StageResult:
        analysis = self._analysis
        detectors = tuple(context["detectors"].data["all_detectors"])
        interval = self._interval
        # Fetch far enough to span the largest allowed background windows.
        context_s = analysis.background_context_max_s + analysis.background_guard_min_s
        source_windows = self.input.source_windows_met or context["coverage"].data["segments_met"]

        downloads = self._recorded_catalog_downloads("download")

        def resolve_products():
            if self._catalog_products is None:
                roots = self._search_roots()
                tte = {det: self._find_product_files("tte", det, roots) for det in detectors}
                cspec = {det: self._find_product_files("cspec", det, roots) for det in detectors}
            else:
                tte = {det: self._catalog_files("tte", det, downloads) for det in detectors}
                cspec = {det: self._catalog_files("cspec", det, downloads) for det in detectors}
            coverage = {}
            for det in detectors:
                required = list(source_windows)
                background_error = None
                try:
                    if self.input.background_windows_met is not None:
                        required.extend(self.input.background_windows_met)
                    elif len(source_windows) == 1 and tte[det]:
                        windows, _ = background_windows(
                            source_windows[0], tte_coverage(tte[det]),
                            guard_s=analysis.background_guard_min_s,
                            context_min_s=analysis.background_context_min_s,
                            context_max_s=analysis.background_context_max_s,
                        )
                        required.extend(windows)
                        start, stop = source_windows[0]
                        if not (any(right < start for _, right in windows)
                                and any(left > stop for left, _ in windows)):
                            background_error = "no_bracketing_background"
                    coverage[det] = _tte_gti_coverage(tte[det], required)
                    if background_error:
                        coverage[det]["background_window_error"] = background_error
                except (OSError, ValueError, KeyError, IndexError) as exc:
                    coverage[det] = {"required_intervals_met": required,
                                     "error": f"{type(exc).__name__}: {exc}"}
            missing = [
                det for det in detectors
                if _coverage_blockers(
                    has_tte=bool(tte[det]), has_cspec=bool(cspec[det]),
                    coverage=coverage[det],
                )
            ]
            return tte, cspec, coverage, missing

        tte, cspec, coverage, missing = resolve_products()
        if missing and self.input.download:
            required = [window for item in coverage.values() for window in item["required_intervals_met"]]
            start = min([interval.start_met - context_s] + [left for left, _ in required])
            stop = max([interval.stop_met + context_s] + [right for _, right in required])
            fetched = fetch_gbm_products_for_interval(
                Time(start, format="fermi"), Time(stop, format="fermi"),
                destination=self._cache_dir,
                detectors=detectors,
                products=("tte", "cspec", "poshist") if self._catalog_products is None else ("tte", "cspec"),
            )
            if self._catalog_products is not None:
                new_files = tuple(item for item in self._fetched_products(fetched, detectors=detectors)
                                  if item.role != "poshist")
                downloads = tuple(dict.fromkeys((*downloads, *new_files)))
            tte, cspec, coverage, missing = resolve_products()
        payload = {
            "tte": {det: [str(path) for path in tte[det]] for det in detectors},
            "cspec": {det: [str(path) for path in cspec[det]] for det in detectors},
            "poshist_path": context["coverage"].data.get("poshist_path"),
            "tte_coverage": coverage,
        }
        if self._catalog_products is not None:
            payload["catalog_downloads"] = self._catalog_download_record(downloads)
            catalog_paths = {item.path for item in self._catalog_products}
            payload["data_origins"] = {
                str(path): "catalog" if path in catalog_paths else "fetch"
                for group in (tte, cspec) for paths in group.values() for path in paths
            }
        manifest_path = write_product(self.workspace / "data_manifest.json", payload)
        if missing:
            return StageResult(
                PipelineStatus.NEEDS_REVIEW,
                outputs={"data_manifest": str(manifest_path)},
                data=payload,
                message=(
                    f"GBM products incomplete (missing files, TTE GTI gaps or background windows) for detectors {missing}; provide data "
                    f"under {self.input.resolved_root()} or rerun with --download"
                ),
            )
        # TODO(H10): TTE files are loaded independently in _stage_lightcurve, _stage_spectra,
        # and _stage_windows. Consider pre-loading and caching TTE objects in StageResult.data
        # during _stage_download to reduce peak memory usage for multi-detector long-duration data.
        return StageResult(outputs={"data_manifest": str(manifest_path)}, data=payload)

    def _stage_windows(self, context: Mapping[str, StageResult]) -> StageResult:
        analysis = self._analysis
        segments = [tuple(segment) for segment in context["coverage"].data["segments_met"]]
        if self.input.source_windows_met is not None:
            if len(self.input.source_windows_met) != 1:
                return StageResult(
                    PipelineStatus.NEEDS_REVIEW,
                    message="exactly one source window is supported per run",
                )
            seg = self.input.source_windows_met[0]
            source_explicit = True
        else:
            if len(segments) != 1:
                return StageResult(
                    PipelineStatus.NEEDS_REVIEW,
                    message=(
                        f"expected one continuous coverage segment, found {len(segments)}; "
                        "pass an explicit --window to select one"
                    ),
                )
            seg = segments[0]
            source_explicit = False
        detectors = tuple(context["detectors"].data["all_detectors"])
        tte_by_det = context["download"].data["tte"]
        cached_coverage = context["download"].data.get("tte_coverage", {})
        coverage_keys = (
            "required_intervals_met", "covered_intervals_met", "missing_intervals_met",
        )
        per_detector: dict[str, dict[str, Any]] = {}
        blocked: list[str] = []
        all_flags: list[str] = []
        for det in detectors:
            if self.input.background_windows_met is not None:
                windows: list[tuple[float, float]] = list(self.input.background_windows_met)
                flags: list[str] = []
            else:
                coverage_range = tte_coverage(tte_by_det[det])
                windows, flags = background_windows(
                    seg,
                    coverage_range,
                    guard_s=analysis.background_guard_min_s,
                    context_min_s=analysis.background_context_min_s,
                    context_max_s=analysis.background_context_max_s,
                )
            all_flags.extend(f"det_{det}:{flag}" for flag in flags)
            if not windows:
                blocked.append(f"det_{det}:no_usable_background_window")
                continue
            # The fitted background is integrated over the source segment from
            # the PHAII envelope spanned by the windows, so the windows must
            # bracket the source.  One-sided backgrounds across a data gap
            # (e.g. SAA) are never extrapolated silently.
            # FIX(C1): strict inequality avoids false E013 when source window is adjacent to context window
            bracketed = any(w[1] < seg[0] for w in windows) and any(w[0] > seg[1] for w in windows)
            if not bracketed:
                # FIX(M12): distinguish auto-selected vs user-provided background windows
                origin = "user-provided" if self.input.background_windows_met is not None else "auto-selected"
                blocked.append(f"det_{det}:no_bracketing_background({origin})")
            per_detector[det] = {
                "background_windows_met": [list(window) for window in windows],
                "flags": flags,
            }
            required = _validate_intervals([seg, *windows])
            cached = cached_coverage.get(det)
            cached_required = cached.get("required_intervals_met") if isinstance(cached, Mapping) else None
            if (
                isinstance(cached, Mapping)
                and "error" not in cached
                and all(key in cached for key in coverage_keys)
                and [tuple(float(v) for v in item) for item in cached_required or ()] == required
            ):
                coverage = {key: cached[key] for key in coverage_keys}
            else:
                try:
                    coverage = _tte_gti_coverage(tte_by_det[det], required)
                except (OSError, ValueError, KeyError, IndexError) as exc:
                    per_detector[det]["tte_coverage"] = {"error": f"{type(exc).__name__}: {exc}"}
                    blocked.append(f"det_{det}:unreadable_tte_gti")
                    continue
            per_detector[det]["tte_coverage"] = coverage
            if coverage["missing_intervals_met"]:
                blocked.append(f"det_{det}:incomplete_tte_gti")
        payload = {
            "segment_met": list(seg),
            "source_explicit": source_explicit,
            "per_detector": per_detector,
            "warnings": tuple(all_flags),
        }
        out = write_product(self.workspace / "windows.json", payload)
        if blocked:
            return StageResult(
                PipelineStatus.NEEDS_REVIEW,
                outputs={"windows": str(out)},
                data=payload,
                message="background window gate failed: " + "; ".join(blocked),
            )
        return StageResult(outputs={"windows": str(out)}, data=payload)

    def _stage_lightcurve(self, context: Mapping[str, StageResult], *, figsize=None) -> StageResult:
        return write_lightcurves(
            context, workspace=self.workspace, analysis=self._analysis,
            source_name=self.input.source_name, channel_rule=self.config.spectrum.channel_rule, figsize=figsize,
        )

    def _stage_spectra(self, context: Mapping[str, StageResult]) -> StageResult:
        return write_spectra(
            context, workspace=self.workspace, analysis=self._analysis,
            channel_rule=self.config.spectrum.channel_rule,
        )

    def _stage_response(self, context: Mapping[str, StageResult]) -> StageResult:
        analysis = self._analysis
        backend, backend_note = _resolve_response_backend(analysis)
        if backend is None:
            return StageResult(
                PipelineStatus.NEEDS_REVIEW,
                data={"response_backend": None, "backend_note": backend_note},
                message=f"response_generator_missing: {backend_note}",
            )
        seg = tuple(context["windows"].data["segment_met"])
        detectors = tuple(context["spectra"].data["per_detector"].keys())
        out_dir = self.workspace / "response"
        rsp_work = out_dir / "rsp_work"
        rsp_work.mkdir(parents=True, exist_ok=True)
        response_coverage = {}
        try:
            if backend == "official":
                raw_map, response_coverage = _generate_responses_official(
                    context["download"].data,
                    self.input,
                    seg,
                    detectors,
                    rsp_work,
                    analysis,
                )
            else:
                raw_map = _generate_responses_drm_gen(
                    context["download"].data,
                    self.input,
                    seg,
                    detectors,
                    rsp_work,
                )
        except Exception as exc:
            reason = (
                f"response_generation_failed:{type(exc).__name__}:{exc}"
            )
            payload = {
                "response_backend": backend,
                "backend_note": backend_note,
                "rsp": {},
                "response_selection": {},
                "warnings": (reason,),
                "failed_detectors": tuple(detectors),
            }
            out = write_product(out_dir / "response.json", payload)
            return StageResult(
                PipelineStatus.NEEDS_REVIEW,
                outputs={"response": str(out), "response_dir": str(out_dir)},
                data=payload,
                message=reason,
            )
        mid = 0.5 * (seg[0] + seg[1])
        tte_by_det = context["download"].data.get("tte", {})
        rsp_paths: dict[str, str] = {}
        response_selection: dict[str, dict[str, Any]] = {}
        response_warnings: list[str] = []
        for det in detectors:
            # A response may cover a source interval containing GTI gaps.  The
            # response weighting uses only the actual TTE GTI overlap, while
            # the PHA exposure remains the complete source exposure written by
            # the extractor.
            try:
                gti_intervals = gti_intervals_for_paths(tte_by_det.get(det, ()), seg)
            except Exception as exc:
                response_warnings.append(
                    f"det_{det}:response_gti_unavailable:{type(exc).__name__}:{exc}"
                )
                continue
            if not gti_intervals:
                response_warnings.append(f"det_{det}:response_gti_no_overlap")
                continue
            try:
                response_value = single_response(
                    raw_map[det],
                    mid,
                    out_dir,
                    det,
                    time_intervals=gti_intervals,
                    energy_band_keV=(
                        analysis.nai_band_keV
                        if det in context["detectors"].data["nai"]
                        else analysis.bgo_band_keV
                    ),
                    channel_rule=self.config.spectrum.channel_rule,
                    photon_index=analysis.photon_index_primary,
                    return_metadata=True,
                )
            except Exception as exc:
                response_warnings.append(
                    f"det_{det}:response_processing_failed:{type(exc).__name__}:{exc}"
                )
                continue
            rsp_path, metadata = response_value
            rsp_paths[det] = str(rsp_path)
            metadata.update(response_coverage.get(det, {}))
            metadata["gti_intervals_met"] = [list(item) for item in gti_intervals]
            response_selection[det] = metadata
        payload = {
            "response_backend": backend,
            "backend_note": backend_note,
            "rsp": rsp_paths,
            "response_selection": response_selection,
            "warnings": tuple(response_warnings),
            "failed_detectors": tuple(
                det for det in detectors if det not in rsp_paths
            ),
        }
        if not rsp_paths:
            return StageResult(
                PipelineStatus.NEEDS_REVIEW,
                data=payload,
                message="no detector response was generated; " + "; ".join(response_warnings),
            )
        out = write_product(out_dir / "response.json", payload)
        return StageResult(outputs={"response": str(out), "response_dir": str(out_dir)}, data=payload)

    def _stage_fit(self, context: Mapping[str, StageResult]) -> StageResult:
        fit_dir = self.workspace / "fit"
        result = _fit_gbm_spectra(
            spectra=context["spectra"].data["per_detector"],
            rsp_paths=context["response"].data["rsp"],
            seg=tuple(context["windows"].data["segment_met"]),
            windows_per_det=context["windows"].data["per_detector"],
            fit_dir=fit_dir,
            analysis=self._analysis,
            upper_limit=self.config.upper_limit,
        )
        if result.status == PipelineStatus.COMPLETED:
            out = write_product(fit_dir / "fit_summary.json", result.data)
            result.outputs.update(fit=str(out), fit_dir=str(fit_dir))
        return result

    def _stage_report(self, context: Mapping[str, StageResult]) -> StageResult:
        return write_report(
            context, workspace=self.workspace, inputs=self.input,
            analysis=self._analysis, upper_limit=self.config.upper_limit,
        )


if __name__ == "__main__":
    raise SystemExit(main())
