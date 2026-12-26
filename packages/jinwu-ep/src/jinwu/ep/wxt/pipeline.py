"""Resumable normal-pointing pipeline for Einstein Probe WXT products."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields, replace
import json
import os
from pathlib import Path
from typing import Any, Callable, Mapping, Self, Sequence, cast

import numpy as np
from astropy.io import fits
from astropy.time import Time

from jinwu.instruments import Catalog, WXTScanner
from jinwu.instruments.config import InstrumentConfig
from jinwu.integrations.xselect import extract_products_with_xselect
from jinwu.spectral.galactic import resolve_galactic_absorption
from jinwu.statistics.significance import li_ma_snr
from jinwu.utils.provenance import sha256_file, write_json
from jinwu.workflows.pipeline import (
    InstrumentPipeline, PipelineStage, PipelineStatus, StageResult, module_source_path,
    register_pipeline,
)

from ..constants import EP_FLUX_BAND_KEV
from . import exposure, fitting, flux, geometry, observation, regions, report, spectra
from .observation import WXTObservationFiles, WXTPointingInput, discover_wxt_files
from .exposure import BackgroundScalingResult, ExposureMeasure, measure_region_exposure
from .spectra import TimeResolvedSegment, build_wxt_spectrum_manifest, merge_bayesian_blocks_for_spectra
from .extraction import Extractor, WXTExtraction
from .lightcurves import write_lightcurves
from .hardness import write_hardness
from .timing import measure_duration

__all__ = [
    "BackgroundScalingResult",
    "ExposureMeasure",
    "TimeResolvedSegment",
    "WXTObservationFiles",
    "WXTPointingInput",
    "WXTPointingPipeline",
    "WXTPointingResult",
    "build_wxt_spectrum_manifest",
    "discover_wxt_files",
    "measure_region_exposure",
    "merge_bayesian_blocks_for_spectra",
]


@dataclass(slots=True)
class WXTPointingResult:
    workspace: Path
    status: str
    files: WXTObservationFiles | None = None
    alpha: float | None = None
    duration: dict[str, Any] | None = None
    t90_source_pha: Path | None = None
    t90_background_pha: Path | None = None
    segments: list[TimeResolvedSegment] = field(default_factory=list)
    report: Path | None = None
    summary: Path | None = None
    plot_groups: dict[str, tuple[Path, ...]] = field(default_factory=dict)
    flux_rows: list[dict[str, Any]] = field(default_factory=list)
    cosmic_ray_qc: dict[str, Any] = field(default_factory=dict)
    spectrum_bins: list[dict[str, Any]] = field(default_factory=list)

    standard_products: dict[str, str] = field(default_factory=dict)
    fit_summary: Path | None = None
    pi_ranges: dict[str, tuple[int, int]] = field(default_factory=dict)

    def summary_text(self) -> str:
        """Return the copy-ready Chinese announcement, when available."""

        if self.summary is None or not self.summary.is_file():
            return f"WXT pipeline status={self.status}; workspace={self.workspace}"
        return self.summary.read_text(encoding="utf-8").strip()

    def display(self, *, print_summary: bool = True) -> None:
        """Display diagnostics, then print the copy-ready announcement last."""

        try:
            from IPython.display import Image, SVG, display
        except ImportError:
            # 无 IPython 时保持与富显示相同的输出契约：先图表（【标题】头）、
            # 后快报文本（测试 test_result_display_prints_wechat_summary_after_plots
            # 依赖该顺序与格式，任何环境都不得改变）
            for title, paths in self.plot_groups.items():
                existing = [path for path in paths if path.is_file()]
                if not existing:
                    continue
                print(f"\n【{title}】")
                print(", ".join(map(str, existing)))
            if print_summary:
                print(f"\n{self.summary_text()}")
            return
        for title, paths in self.plot_groups.items():
            existing = [path for path in paths if path.is_file()]
            if not existing:
                continue
            print(f"\n【{title}】")
            for path in existing:
                if path.suffix.lower() == ".svg":
                    display(SVG(filename=str(path)))
                else:
                    display(Image(filename=str(path)))
        if print_summary:
            print(f"\n{self.summary_text()}")


_XSELECT_STAGES = frozenset({
    "provisional_events", "final_events", "standard_products", "t100_spectra",
    "t90_spectra", "bayesian_block_spectra",
})


@register_pipeline("ep.wxt.pointing")
class WXTPointingPipeline(InstrumentPipeline[WXTPointingInput, WXTPointingResult]):
    """Normal-pointing WXT workflow with explicit region review."""

    stage_local_code = True
    stages = (
        PipelineStage("discover"),
        PipelineStage("pipeline_spectrum", ("discover",)),
        PipelineStage("regions", ("discover",)),
        PipelineStage("provisional_events", ("discover", "regions")),
        PipelineStage("exposure_arm_qc", ("discover", "regions", "provisional_events")),
        PipelineStage("cosmic_ray_qc", ("discover", "provisional_events", "exposure_arm_qc")),
        PipelineStage("final_events", ("discover", "regions", "provisional_events", "exposure_arm_qc", "cosmic_ray_qc")),
        PipelineStage("standard_products", ("discover", "regions", "cosmic_ray_qc", "final_events", "exposure_arm_qc")),
        PipelineStage("galactic_absorption", ("discover",)),
        PipelineStage("duration", ("final_events", "exposure_arm_qc")),
        PipelineStage("lightcurves", ("discover", "regions", "final_events", "exposure_arm_qc", "duration", "standard_products")),
        PipelineStage("t100_spectra", ("discover", "regions", "cosmic_ray_qc", "duration", "exposure_arm_qc")),
        PipelineStage("t90_spectra", ("discover", "regions", "cosmic_ray_qc", "duration", "exposure_arm_qc")),
        PipelineStage("ogip_finalize", ("discover", "final_events", "duration", "t100_spectra", "t90_spectra", "exposure_arm_qc")),
        PipelineStage("hardness", ("final_events", "duration", "standard_products", "ogip_finalize")),
        PipelineStage("bayesian_block_spectra", (
            "discover", "regions", "cosmic_ray_qc", "duration", "final_events", "t100_spectra",
            "t90_spectra", "ogip_finalize", "exposure_arm_qc",
        )),
        PipelineStage("fit", ("discover", "galactic_absorption", "pipeline_spectrum", "ogip_finalize", "bayesian_block_spectra")),
        PipelineStage("fluxcurve", ("lightcurves", "duration", "fit", "bayesian_block_spectra",
                                    "ogip_finalize", "pipeline_spectrum")),
        PipelineStage("report", (
            "discover", "galactic_absorption", "regions", "provisional_events",
            "exposure_arm_qc", "cosmic_ray_qc", "final_events", "standard_products", "lightcurves", "duration",
            "pipeline_spectrum", "t100_spectra", "t90_spectra", "ogip_finalize",
            "bayesian_block_spectra", "fit",
            "fluxcurve", "hardness",
        )),
    )

    def __init__(
        self,
        input_data: WXTPointingInput,
        *,
        config: InstrumentConfig,
        extractor: Extractor = extract_products_with_xselect,
        nhtot_query: Callable[..., dict[str, Any]] | None = None,
        catalog: Catalog | None = None,
    ):
        super().__init__(input_data, config=config)
        self.analysis_workspace = self.workspace
        self.presentation_workspaces: dict[str, Path] = {}
        self.extractor = extractor
        self.nhtot_query = nhtot_query
        self._catalog = catalog
        self._catalog_files: WXTObservationFiles | None = None

    @classmethod
    def from_catalog(
        cls,
        catalog: Catalog,
        *,
        config: InstrumentConfig,
        target_name: str | None = None,
        ra_deg: float,
        dec_deg: float,
        source_label: str | None = None,
        output_root: Path | str | None = None,
        target_id: str | None = None,
        source_id: str | None = None,
        **kwargs: Any,
    ) -> Self:
        """Build a pointing workflow from scanned products.

        The target name identifies the astronomical object, such as ``EP260119a``.
        The optional source label identifies its files in the observation, such
        as ``s1``. The legacy keywords ``target_id`` and ``source_id`` refer to
        these same two values.
        """
        if target_name is not None and target_id is not None and target_name != target_id:
            raise ValueError("target_name and target_id must agree")
        if source_label is not None and source_id is not None and source_label != source_id:
            raise ValueError("source_label and source_id must agree")
        if target_name is None:
            target_name = target_id
        if target_name is None:
            raise TypeError("target_name is required")
        input_options = {
            field.name: kwargs.pop(field.name)
            for field in fields(WXTPointingInput)
            if field.name != "root" and field.name in kwargs
        }
        input_data = WXTPointingInput(
            target_id=target_name, root=catalog.root, output_root=output_root,
            ra_deg=ra_deg, dec_deg=dec_deg,
            source_id=source_label if source_label is not None else source_id,
            **input_options,
        )
        return cls(input_data, config=config, catalog=catalog, **kwargs)

    def run(
        self,
        *,
        until: str | None = None,
        resume: bool | None = None,
    ) -> WXTPointingResult:
        """Run the WXT pipeline with a concrete result type for callers and IDEs."""

        return cast(WXTPointingResult, super().run(until=until, resume=resume))

    def input_fingerprint_data(self) -> Any:
        """Track region selections and redshift at their first consumers."""
        return replace(self.input, redshift=0.0, source_region=None, background_region=None)

    def _stage_path(self, name: str) -> Path:
        if name in {"fit", "fluxcurve", "report", "hardness"}:
            root = self.presentation_workspaces.get(name, self.analysis_workspace)
            return root / ".pipeline" / f"{name}.json"
        return super()._stage_path(name)

    def include_config_in_input_fingerprint(self) -> bool:
        """Let each WXT stage track its own configuration dependencies."""
        return False

    def stage_input_dependencies(self, stage: PipelineStage) -> tuple[Path, ...]:
        """Hash the original user inputs, even if their workspace copies still match."""
        if stage.name == "regions":
            return tuple(p for p in self.input.external_regions() if p is not None)
        override = os.environ.get("XSELECT_MDB")
        return (Path(override).expanduser().resolve(),) if override and stage.name in _XSELECT_STAGES else ()

    def stage_config_dependencies(self, stage: PipelineStage) -> Any:
        """Track consumed configuration groups; upstream hashes cover propagation.

        Extraction groups are conservative: shared extraction options may refresh
        several extraction stages. The report records the entire configuration,
        so any configuration change refreshes it without discarding analysis.
        """
        config = self.config
        groups = {
            "discover": ("scanner", "scan_rules", "detector", "detector_pattern", "modules"),
            "galactic_absorption": ("galactic_absorption",),
            "pipeline_spectrum": ("extraction",),
            "regions": ("regions",),
            "provisional_events": ("extraction",),
            "exposure_arm_qc": ("background_scaling", "regions"),
            "cosmic_ray_qc": ("plotting",),
            "final_events": ("extraction",),
            "duration": ("duration", "mission", "plotting"),
            "lightcurves": ("extraction", "plotting"),
            "hardness": ("extraction", "plotting"),
            "standard_products": ("extraction", "background_scaling"),
            "t100_spectra": ("extraction", "background_scaling"),
            "t90_spectra": ("extraction", "background_scaling"),
            "ogip_finalize": ("background_scaling", "extraction"),
            "bayesian_block_spectra": ("bayesian_block_spectra", "extraction", "background_scaling"),
            "fit": ("fitting", "spectrum", "energy_range_keV", "plotting", "response_type"),
            "fluxcurve": ("flux_curve", "plotting"),
        }
        if stage.name not in groups:
            # Report serializes all config; unknown stages stay conservative.
            return {"config": config, "redshift": self.input.redshift}
        dependencies = {name: getattr(config, name) for name in groups[stage.name]}
        dependencies["instrument"] = (config.name, config.pipeline)
        if stage.name == "discover" and self._catalog_files is not None:
            # Paths and selection identity invalidate a changed catalog view.
            # The discovered files' content is checked by the stage output fingerprints.
            dependencies["catalog_selection"] = asdict(self._catalog_files)
        if stage.name == "regions":
            # Keep source/background roles distinct even when only one is set.
            dependencies["external_regions"] = self.input.external_regions()
        if stage.name in {"pipeline_spectrum", "ogip_finalize"}:
            # Response checks use the requested fit band. Grouping occurs only at fit time.
            dependencies["fit_band_keV"] = config.spectrum.fit_energy_range_keV or config.energy_range_keV
        if stage.name == "fit":
            dependencies["redshift"] = self.input.redshift
            if config.fitting.method == "bxa":
                dependencies["bxa"] = config.bxa
            if config.fitting.enabled:
                dependencies["flux_band_keV"] = self._fit_flux_band_keV
        if stage.name in {"pipeline_spectrum", "fluxcurve"}:
            dependencies["count_band"] = config.extraction.bands["full"]
        if stage.name in _XSELECT_STAGES:
            dependencies["command_timeout_s"] = config.execution.command_timeout_s
        return dependencies

    @property
    def _fit_flux_band_keV(self) -> tuple[float, float]:
        band = self.config.flux_curve.energy_range_keV
        return EP_FLUX_BAND_KEV if band is None else band

    @property
    def _flux_curve_band_label(self) -> str:
        return flux.band_label(self._fit_flux_band_keV)

    def stage_code_dependencies(self, stage: PipelineStage) -> tuple[Path, ...]:
        """Resolve the loaded source files that affect the selected stage.

        Resolve against the active editable or wheel installation.
        A missing declared file fails in the base stage fingerprint.
        """
        if stage.name == "cosmic_ray_qc":
            return (Path(__file__).with_name("cosmic_rays.py"),)

        from .. import fit_cache, fit_kwargs
        from jinwu import io, time
        from jinwu.instruments import base as instrument_base, config
        from jinwu.reporting import ep as ep_reports
        from jinwu.integrations import heasoft, heasoft_grouping, xselect
        from jinwu.integrations.xspec import session as xspec_session_module
        from jinwu.ogip import data
        from jinwu.plotting import plot, plotstyle
        from jinwu.spectral import bxa_fit, fit, galactic, spectrum_prep
        from jinwu.timing import binning, hardness, timescale
        from jinwu.utils import provenance
        from jinwu.workflows import flux as flux_products, products

        scan_dependencies = (instrument_base, WXTScanner)
        dependencies = {
            "discover": (*scan_dependencies, config, observation, provenance),
            "pipeline_spectrum": (spectra, li_ma_snr),
            "galactic_absorption": (galactic,),
            "regions": (regions, geometry, xselect, provenance),
            "exposure_arm_qc": (exposure, geometry, provenance),
            "provisional_events": (xselect, spectra),
            "final_events": (xselect, spectra),
            "lightcurves": (write_lightcurves, plot, plotstyle, products, time),
            "hardness": (write_hardness, hardness, plotstyle, products),
            "duration": (measure_duration, products, plot, binning, timescale, time, io, data),
            "standard_products": (xselect, io, spectra),
            "t100_spectra": (xselect, spectra),
            "t90_spectra": (xselect, spectra),
            "ogip_finalize": (spectra, li_ma_snr),
            "bayesian_block_spectra": (spectra, xselect, li_ma_snr),
            "fit": (
                *scan_dependencies,
                config, fit, xspec_session_module, spectrum_prep, heasoft_grouping,
                heasoft, bxa_fit, plot, fit_kwargs, fit_cache, fitting, spectra,
            ),
            "fluxcurve": (flux, flux_products, products),
            "report": (report, ep_reports, provenance, products, flux_products),
        }
        sources = dependencies[stage.name]
        if stage.name in _XSELECT_STAGES:
            sources = (*sources, WXTExtraction, products)
        return tuple(module_source_path(source) for source in sources)

    @property
    def approval_path(self) -> Path:
        return self.workspace / "regions" / "approved.json"

    def _has_current_region_approval(self) -> bool:
        """审批是否仍然对应当前 regions.json 内容（哈希校验）。"""
        approval = self.approval_path
        region_manifest = self.workspace / "regions" / "regions.json"
        if not approval.is_file() or not region_manifest.is_file():
            return False
        try:
            payload = json.loads(approval.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return False
        recorded = payload.get("region_manifest_sha256")
        return bool(recorded) and recorded == sha256_file(region_manifest)

    def approve_regions(self, *, note: str = "approved") -> Path:
        """Approve the current region proposal and allow downstream stages."""
        region_manifest = self.workspace / "regions" / "regions.json"
        if not region_manifest.is_file():
            raise RuntimeError("Run the pipeline through exposure_arm_qc before approval")
        json.loads(region_manifest.read_text(encoding="utf-8"))  # Verify before approving this manifest.
        approval = {
            "note": note,
            "region_manifest_sha256": sha256_file(region_manifest),
        }
        return write_json(self.approval_path, approval)

    def validate_input(self) -> None:
        if self.config.name.upper() != "WXT":
            raise ValueError(f"WXTPointingPipeline requires WXT config, got {self.config.name}")
        if self.config.reporting.enabled and self.config.reporting.language != "zh":
            raise NotImplementedError(
                "WXT 报告目前仅支持 language='zh'；其他语言为未来实现"
            )
        root = self.input.resolved_root()
        if not root.is_dir():
            raise FileNotFoundError(f"WXT product directory does not exist: {root}")
        if not np.isfinite(float(self.input.ra_deg)) or not 0.0 <= float(self.input.ra_deg) < 360.0:
            raise ValueError("ra_deg must be finite and in [0, 360)")
        if not np.isfinite(float(self.input.dec_deg)) or not -90.0 <= float(self.input.dec_deg) <= 90.0:
            raise ValueError("dec_deg must be finite and in [-90, 90]")
        if self.input.trigger_time_utc is not None:
            try:
                Time(self.input.trigger_time_utc, scale="utc")
            except Exception as exc:
                raise ValueError("trigger_time_utc must be a valid UTC time") from exc
        if self.input.cosmic_ray_frame_count_threshold < 0:
            raise ValueError("cosmic_ray_frame_count_threshold must be non-negative")
        if self.input.time_range_met is not None:
            lo, hi = self.input.time_range_met
            if not np.isfinite([lo, hi]).all() or hi <= lo:
                raise ValueError("time_range_met requires finite increasing EP MET bounds")
        if self._catalog is not None:
            files = discover_wxt_files(
                self.input, config=cast(InstrumentConfig, self.config), catalog=self._catalog,
            )
            for path in asdict(files).values():
                if isinstance(path, Path) and not path.is_file():
                    raise FileNotFoundError(f"WXT catalog product does not exist: {path}")
            self._catalog_files = files

    def _files(self, context: Mapping[str, StageResult]) -> WXTObservationFiles:
        data = context["discover"].data
        expected_root = self.input.resolved_root()
        discovered_root = data.get("discovery_root")
        if discovered_root is None:
            raise RuntimeError(
                "WXT discover metadata does not record its input root; rerun with "
                "resume=False to rebuild stale pipeline manifests"
            )
        resolved_discovered_root = Path(discovered_root).expanduser().resolve()
        if resolved_discovered_root != expected_root:
            raise RuntimeError(
                "WXT discover result belongs to a different input directory: "
                f"cached={resolved_discovered_root}, current={expected_root}. "
                "Rerun with resume=False."
            )
        path_fields = {
            "cleaned_event", "exposure_map", "exposure_correction", "image", "arm_region",
            "rmf", "arf", "gti", "source_region", "background_region", "source_catalog",
            "pipeline_source_pha", "pipeline_background_pha",
            "unfiltered_event",
        }
        payload = {
            key: (Path(value) if key in path_fields and value is not None else value)
            for key, value in data.items()
            if key in WXTObservationFiles.__dataclass_fields__
        }
        files = WXTObservationFiles(**payload)
        cosmic = context.get("cosmic_ray_qc")
        if cosmic and cosmic.outputs.get("filtered_event"):
            files = replace(files, cleaned_event=Path(cosmic.outputs["filtered_event"]),
                            exposure_map=Path(cosmic.outputs["filtered_exposure_map"]),
                            exposure_correction=(Path(cosmic.outputs["filtered_exposure_correction"])
                                if cosmic.outputs.get("filtered_exposure_correction") else None))
        return files

    def execute_stage(self, stage: PipelineStage, context: Mapping[str, StageResult]) -> StageResult:
        if stage.name not in {"discover", "galactic_absorption", "pipeline_spectrum", "fit", "fluxcurve", "report"}:
            files = self._files(context)
            if files.cleaned_event is None or files.exposure_map is None:
                return StageResult(data={"status": "missing_inputs", "reason":
                    "L3-only input: event and exposure map are required for timing/re-extraction",
                    "segments": [], "bands": {}})
        handler = getattr(self, f"_stage_{stage.name}")
        return handler(context)

    def _stage_cosmic_ray_qc(self, context) -> StageResult:
        from .cosmic_rays import screen_cosmic_ray_frames

        files = self._files(context)
        result = screen_cosmic_ray_frames(
            files.cleaned_event, Path(context["provisional_events"].outputs["source_event"]),
            files.unfiltered_event, self.workspace / "cosmic_ray_qc",
            threshold=self.input.cosmic_ray_frame_count_threshold,
            confirmed_frames=self.input.confirmed_cosmic_ray_frames,
            make_plots=self.config.plotting.enabled,
        )
        outputs = dict(result.pop("outputs", {}))
        if result.get("live_exposure_fraction") is not None:
            for name in ("exposure_map", "exposure_correction"):
                original = getattr(files, name)
                if original is None:
                    continue
                with fits.open(original, memmap=False) as hdul:
                    copied = fits.HDUList([hdu.copy() for hdu in hdul])
                for hdu in copied:
                    if hdu.data is not None and isinstance(hdu.data, np.ndarray) and hdu.data.dtype.names is None:
                        hdu.data = np.asarray(hdu.data, dtype=float) * result["live_exposure_fraction"]
                path = self.workspace / "cosmic_ray_qc" / original.name
                copied.writeto(path, overwrite=True)
                outputs[f"filtered_{name}"] = str(path)
        path = write_json(self.workspace / "cosmic_ray_qc" / "cosmic_ray_qc.json", result)
        outputs["manifest"] = str(path)
        return StageResult(status=(PipelineStatus.NEEDS_REVIEW if result.get("requires_review")
                                  else PipelineStatus.COMPLETED), outputs=outputs, data=result,
                           message=("Confirmed frames cannot be safely excluded: inspect CMOSFRAM/time metadata"
                                    if result.get("requires_review") else None))

    def _stage_discover(self, context) -> StageResult:
        files = self._catalog_files
        if files is None:
            files = discover_wxt_files(self.input, config=self.config, catalog=self._catalog)
        outputs = {
            key: str(value)
            for key, value in asdict(files).items()
            if isinstance(value, Path)
        }
        data = {
            key: (str(value) if isinstance(value, Path) else value)
            for key, value in asdict(files).items()
        }
        data["discovery_root"] = str(self.input.resolved_root())
        return StageResult(outputs=outputs, data=data)

    def _stage_galactic_absorption(self, context) -> StageResult:
        config = self.config.galactic_absorption
        cache = self.workspace / "galactic_absorption" / "nhtot.json"
        result = resolve_galactic_absorption(
            self.input.ra_deg,
            self.input.dec_deg,
            cache_path=cache,
            equinox=config.equinox,
            service=config.service,
            timeout_s=config.timeout_s,
            use_cache=config.use_cache,
            query=self.nhtot_query,
        )
        return StageResult(outputs={"nhtot": str(cache)}, data=result.to_dict())

    def _stage_pipeline_spectrum(self, context) -> StageResult:
        return spectra.native_spectrum(self._files(context), self.config)

    def _stage_regions(self, context) -> StageResult:
        return regions.prepare_regions(
            self._files(context), self.input, self.config.regions, self.workspace / "regions"
        )

    def _region_paths(self, context) -> tuple[Path, Path, list[Path]]:
        outputs = context["regions"].outputs
        source = Path(outputs["source_region"])
        background = Path(outputs["background_region"])
        effective_background = Path(outputs["background_effective_region"])
        return source, background, [effective_background]

    def _extraction(self, context: Mapping[str, StageResult]) -> WXTExtraction:
        source, _, background = self._region_paths(context)
        files = self._files(context)
        prior = context.get("final_events") or context.get("provisional_events")
        ranges = prior.data["pi_ranges"] if prior else spectra.event_pi_ranges(files.rmf, self.config.extraction)
        return WXTExtraction(files, self.input, self.config, self.workspace, source, background,
                             self.extractor, self.stage_environment, ranges)

    def _stage_provisional_events(self, context) -> StageResult:
        return self._extraction(context).provisional_events(context)

    def _stage_exposure_arm_qc(self, context) -> StageResult:
        files = self._files(context)
        source_region, background_region, background_regions = self._region_paths(context)
        data = exposure.exposure_diagnostics(
            files, source_region, background_region, background_regions[0],
            mode=self.config.background_scaling.mask_mode, input_root=self.input.resolved_root(),
        )
        data["source_response_check"] = context["regions"].data.get("source_response_check", {})
        qc = write_json(self.workspace / "regions" / "exposure_qc.json", data)
        has_approval = self._has_current_region_approval()
        needs_review = (
            self.config.regions.require_review
            and not self.input.auto_approve_regions
            and not has_approval
        )
        response_unverified = not data["source_response_check"].get("compatible", False)
        needs_review = needs_review or response_unverified
        if self.input.auto_approve_regions and not has_approval and not response_unverified:
            self.approve_regions(note="auto-approved by WXTPointingInput")
        if needs_review:
            return StageResult(
                status=PipelineStatus.NEEDS_REVIEW,
                outputs={"qc": str(qc), "region_manifest": context["regions"].outputs["manifest"]},
                data=data,
                message=("Source aperture/ARF compatibility needs review; supply its compatible response and "
                         "set response_compatible=True" if response_unverified else
                         "Review source/background/ARM exposure diagnostics and call approve_regions()"),
            )
        outputs = {"qc": str(qc)}
        if self._has_current_region_approval():
            outputs["approval"] = str(self.approval_path)
        return StageResult(outputs=outputs, data=data)

    def _stage_final_events(self, context) -> StageResult:
        return self._extraction(context).final_events(context)

    def _stage_standard_products(self, context) -> StageResult:
        return self._extraction(context).standard_products(context)

    def _stage_lightcurves(self, context) -> StageResult:
        return write_lightcurves(
            context, config=self.config, target_name=self.input.target_name, workspace=self.workspace,
        )

    def _stage_duration(self, context) -> StageResult:
        return measure_duration(context, config=self.config, inputs=self.input, workspace=self.workspace)

    def _stage_hardness(self, context) -> StageResult:
        workspace = self.presentation_workspaces.get("hardness", self.workspace)
        return write_hardness(context, config=self.config, workspace=workspace, target=self.input.target_name)

    def _stage_t100_spectra(self, context) -> StageResult:
        duration = context["duration"].data
        return self._extraction(context).duration_spectrum(
            context,
            label="t100",
            start=float(duration["t100_tstart"]),
            stop=float(duration["t100_tstop"]),
        )

    def _stage_t90_spectra(self, context) -> StageResult:
        duration = context["duration"].data
        return self._extraction(context).duration_spectrum(
            context,
            label="t90",
            start=float(duration["t90_tstart"]),
            stop=float(duration["t90_tstop"]),
        )

    def _stage_ogip_finalize(self, context) -> StageResult:
        return spectra.finalize_intervals(context, config=self.config)

    def _stage_bayesian_block_spectra(self, context) -> StageResult:
        return self._extraction(context).bayesian_block_spectra(context)

    def _stage_fit(self, context) -> StageResult:
        fitter = fitting.WXTFitter(
            self.input, self.config, self.workspace, self.analysis_workspace, self._fit_flux_band_keV
        )
        return fitter.run(context)

    def _stage_fluxcurve(self, context) -> StageResult:
        return flux.write_flux_curve(
            context, config=self.config, target_name=self.input.target_name,
            energy_range=self._fit_flux_band_keV,
            output_dir=self.presentation_workspaces.get("fluxcurve", self.analysis_workspace) / "fluxcurve",
        )

    def _stage_report(self, context) -> StageResult:
        return report.write_report(
            context, inputs=self.input, config=self.config,
            workspace=self.workspace,
            analysis_workspace=self.presentation_workspaces.get("report", self.analysis_workspace),
        )

    def build_result(self, context: Mapping[str, StageResult]) -> WXTPointingResult:
        files = self._files(context) if "discover" in context else None
        alpha = None
        if "exposure_arm_qc" in context and "alpha" in context["exposure_arm_qc"].data:
            alpha = float(context["exposure_arm_qc"].data["alpha"])
        duration = context.get("duration").data if "duration" in context else None
        ogip = context.get("ogip_finalize")
        segments = []
        if "bayesian_block_spectra" in context:
            segments = [
                TimeResolvedSegment(**{key: item[key] for key in TimeResolvedSegment.__dataclass_fields__
                                       if key in item})
                for item in context["bayesian_block_spectra"].data.get("segments", [])
            ]
        plot_groups: dict[str, tuple[Path, ...]] = {}

        def add_plot(title: str, candidates: Sequence[str | Path | None]) -> None:
            paths = [Path(path) for path in candidates if path]
            png = next((path for path in paths if path.suffix.lower() == ".png"), None)
            selected = png or next(
                (path for path in paths if path.suffix.lower() == ".svg"),
                None,
            )
            if selected is not None:
                plot_groups[title] = (selected,)

        if "duration" in context:
            add_plot(
                "T100/T90/T50 时标诊断",
                (context["duration"].outputs.get("plot_png"), context["duration"].outputs.get("plot_svg")),
            )
        if "lightcurves" in context:
            for band in ("full", "soft", "hard"):
                add_plot(
                    f"{band} 能段净计数光变",
                    (
                        context["lightcurves"].outputs.get(f"{band}_plot_png"),
                        context["lightcurves"].outputs.get(f"{band}_plot_svg"),
                    ),
                )
        if "hardness" in context:
            add_plot("WXT 硬度比", (context["hardness"].outputs.get("plot_png"),))
        if "fit" in context:
            fit_names = {
                "pipeline": "输入目录原始 pipeline 整段能谱拟合",
                "t100": "T100 时段能谱拟合",
                "t90": "T90 时段能谱拟合",
            }
            fit_data = context["fit"].data.get("fits", {})
            labels = [label for label in ("pipeline", "t100", "t90") if label in fit_data]
            labels.extend(sorted(label for label in fit_data if label.startswith("bb")))
            labels.extend(label for label in fit_data if label not in labels)
            for label in labels:
                item = fit_data[label]
                add_plot(
                    fit_names.get(label, f"时间分辨能谱拟合 {label}"),
                    item.get("plot_fits") or (item.get("plot_fit"),),
                )
        if "fluxcurve" in context:
            add_plot(
                f"{self._flux_curve_band_label} flux curve",
                (context["fluxcurve"].outputs.get("plot_png"), context["fluxcurve"].outputs.get("plot_svg")),
            )
        report_outputs = context["report"].outputs if "report" in context else {}
        flux_rows, spectrum_bins = flux.result_rows(context, files)
        return WXTPointingResult(
            fit_summary=Path(context["fit"].outputs["summary"]) if "fit" in context and context["fit"].outputs.get("summary") else None,
            workspace=self.workspace,
            status=self.status().status.value,
            files=files,
            alpha=alpha,
            duration=duration,
            t90_source_pha=Path(ogip.outputs["source_pha"]) if ogip and ogip.outputs.get("source_pha") else None,
            t90_background_pha=Path(ogip.outputs["background_pha"]) if ogip and ogip.outputs.get("background_pha") else None,
            segments=segments,
            report=Path(report_outputs["report"]) if report_outputs.get("report") else None,
            summary=(
                Path(report_outputs["summary_txt"])
                if report_outputs.get("summary_txt") else None
            ),
            plot_groups=plot_groups,
            flux_rows=flux_rows,
            cosmic_ray_qc=context.get("cosmic_ray_qc", StageResult()).data,
            standard_products=dict(context.get("standard_products", StageResult()).outputs
                                   or context.get("pipeline_spectrum", StageResult()).outputs),
            pi_ranges={name: tuple(bounds) for name, bounds in
                       context.get("final_events", StageResult()).data.get("pi_ranges", {}).items()},
            spectrum_bins=spectrum_bins,
        )
