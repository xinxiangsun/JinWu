"""Run the GBM profile likelihood from one scanned set of Type-I spectra."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Self, Sequence, cast

from jinwu.instruments import Catalog
from jinwu.instruments.config import GBMAnalysisConfig, InstrumentConfig
from jinwu.utils.provenance import write_json
from jinwu.workflows.pipeline import (
    InstrumentPipeline, PipelineInput, PipelineStage, PipelineStatus, StageResult,
    register_pipeline,
)

from ..detectors import NAI_DETECTORS, _normalise_detector
from . import fitting, response_selection
from .dependencies import gbm_stage_sources
from .intervals import _validate_intervals
from .product_times import (
    TimeIntervals, _ABSOLUTE_MET_MIN, _CLOCK_TOLERANCE_S, _response_windows, _spectrum_intervals,
    _uncovered_s, require_response_coverage,
)
from .products import GBMPipelineResult

__all__ = ["GBMSpectraInput", "GBMSpectraPipeline"]

# Detector GTI edges can differ by a few ms for the same extraction window.
_DETECTOR_WINDOW_TOLERANCE_S = 0.01


@dataclass(frozen=True, slots=True, kw_only=True)
class GBMSpectraInput(PipelineInput):
    """Identity and optional verified extraction intervals in absolute Fermi MET."""

    source_windows_met: TimeIntervals = ()

    @property
    def target_name(self) -> str:
        return self.target_id


@dataclass(frozen=True, slots=True)
class _Files:
    detector: str | None
    obsid: str | None
    source: Path
    background: Path | None
    response: Path | None
    diagnostics: tuple[str, ...]


@register_pipeline("fermi.gbm.spectra")
class GBMSpectraPipeline(InstrumentPipeline[GBMSpectraInput, GBMPipelineResult]):
    """Validate prepared products, select the response, and run the GBM profile."""

    stage_local_code = True
    stages = (
        PipelineStage("prepare"),
        PipelineStage("response", ("prepare",)),
        PipelineStage("fit", ("prepare", "response")),
    )
    config: InstrumentConfig

    @classmethod
    def from_catalog(
        cls,
        catalog: Catalog,
        *,
        config: InstrumentConfig,
        target_name: str,
        output_root: str | Path | None = None,
        source_windows_met: Sequence[tuple[float, float]] | None = None,
    ) -> Self:
        """Use exactly the files selected by one GBM spectrum catalog.

        If a source has no GTI or time bounds, the caller can supply its known
        extraction windows in absolute Fermi MET. This cannot trim a spectrum.
        """
        name = target_name.strip()
        if not name:
            raise ValueError("GBM target_name must not be empty")
        windows = tuple(_validate_intervals(source_windows_met or ()))
        if windows and windows[0][0] < _ABSOLUTE_MET_MIN:
            raise ValueError("source_windows_met must use absolute Fermi MET")
        inputs = GBMSpectraInput(
            root=catalog.root, target_id=name, output_root=output_root, source_windows_met=windows,
        )
        return cls(inputs, config=config, catalog=catalog)

    def __init__(self, input_data: GBMSpectraInput, *, config: InstrumentConfig, catalog: Catalog):
        super().__init__(input_data, config=config)
        if catalog.root.resolve() != input_data.resolved_root():
            raise ValueError("GBM input root must match the catalog")
        if any(item.instrument.strip().casefold() not in {"gbm", "gbmspectra"} for item in catalog.manifests):
            raise ValueError("GBM finished-spectra pipeline requires a Fermi/GBM catalog")
        files: list[_Files] = []
        for bundle in catalog.bundles:
            if bundle.source_pha is None:
                continue
            timed_response = getattr(bundle, "rsp2", None)
            response = bundle.rsp or timed_response
            diagnostics = list(bundle.diagnostics)
            if bundle.rsp is not None and timed_response is not None:
                diagnostics.append("both RSP and RSP2 match this spectrum")
            if not bundle.ready and not diagnostics:
                diagnostics.append(f"spectrum bundle status is {bundle.status}")
            detector = _normalise_detector(bundle.detector)[0] if bundle.detector is not None else None
            files.append(_Files(
                detector=detector, obsid=bundle.obsid, source=bundle.source_pha.path.resolve(),
                background=bundle.background_pha.path.resolve() if bundle.background_pha else None,
                response=response.path.resolve() if response is not None else None,
                diagnostics=tuple(diagnostics),
            ))
        self._files = tuple(files)
        self._catalog_warnings = tuple(
            [*catalog.warnings, *(note for item in catalog.manifests for note in (*item.warnings, *item.diagnostics))]
        )

    @property
    def _analysis(self) -> GBMAnalysisConfig:
        analysis = self.config.gbm_analysis
        return analysis if analysis is not None else GBMAnalysisConfig()

    def validate_input(self) -> None:
        root = self.input.resolved_root()
        if not root.is_dir():
            raise FileNotFoundError(root)
        if self.workspace.is_relative_to(root):
            raise ValueError("GBM analysis output must be outside the input directory")
        fitting = self.config.fitting
        if fitting.enabled and (
            (fitting.backend, fitting.method, fitting.model_name, fitting.statistic)
            != ("xspec", "mle", "powerlaw", "pgstat")
        ):
            raise ValueError("GBM spectra use the XSPEC-backed fixed power-law Poisson/Gaussian profile")

    def include_config_in_input_fingerprint(self) -> bool:
        return False

    def _selected_files(self) -> tuple[_Files, ...]:
        detector = self.config.detector
        if detector is None:
            return self._files
        selected = _normalise_detector(detector)[0]
        return tuple(item for item in self._files if item.detector == selected)

    def stage_config_dependencies(self, stage: PipelineStage) -> Any:
        analysis = self._analysis
        bands = (analysis.nai_band_keV, analysis.bgo_band_keV, self.config.spectrum.channel_rule)
        if stage.name == "prepare":
            return self._selected_files(), self._catalog_warnings, bands, self.config.detector
        if stage.name == "response":
            return bands, analysis.photon_index_primary
        return self.config.fitting, self.config.upper_limit, analysis

    def stage_input_dependencies(self, stage: PipelineStage) -> tuple[Path, ...]:
        files = self._selected_files()
        if stage.name == "prepare":
            paths = {path for item in files for path in (item.source, item.background) if path is not None}
        elif stage.name == "response":
            paths = {item.response for item in files if item.response is not None}
        else:
            paths = set()
        return tuple(sorted(paths))

    def stage_code_dependencies(self, stage: PipelineStage) -> tuple[Path, ...]:
        return gbm_stage_sources(stage.name, prepared=True)

    def execute_stage(self, stage: PipelineStage, context: Mapping[str, StageResult]) -> StageResult:
        if stage.name == "prepare":
            return self._stage_prepare()
        if stage.name == "response":
            return self._stage_response(context["prepare"].data)
        return self._stage_fit(context["prepare"].data, context["response"].data)

    def build_result(self, context: Mapping[str, StageResult]) -> GBMPipelineResult:
        last = next(reversed(tuple(context.values())), None)
        science_status = "partial"
        science_result = "not_computed"
        message = last.message if last is not None else None
        if last and last.status in {PipelineStatus.NEEDS_REVIEW, PipelineStatus.FAILED}:
            science_status = last.status.value
        elif "fit" in context:
            fit = context["fit"].data
            science_status = "needs_review" if fit.get("analysis_status") == "needs_review" else "complete"
            science_result = fit.get("science_result", "not_computed")
            if science_status == "needs_review" and message is None:
                message = "The prepared-data fit requires scientific review"
        return GBMPipelineResult(
            target_id=self.input.target_id, source_name=self.input.target_name,
            science_status=science_status, science_result=science_result,
            message=message,
            stages={stage.name: context[stage.name].status.value if stage.name in context else "pending"
                    for stage in self.stages},
            products={key: value for result in context.values() for key, value in result.outputs.items()},
            warnings=tuple(dict.fromkeys(warning for result in context.values()
                                         for warning in result.data.get("warnings", ()))),
        )

    def _stage_prepare(self) -> StageResult:
        files = self._selected_files()
        errors: list[str] = []
        spectra: dict[str, Any] = {}
        windows: TimeIntervals = ()
        obsids = {item.obsid for item in files if item.obsid}
        if len(obsids) > 1:
            errors.append(f"Select a single GBM observation: {', '.join(sorted(obsids))}")
        if not files:
            errors.append("Catalog contains no selected Type-I GBM source spectra")
        for item in files:
            try:
                if item.detector is None:
                    raise ValueError(f"No GBM detector identity for {item.source.name}")
                if item.detector in spectra:
                    raise ValueError("Multiple source spectra match; select one extraction window")
                if item.diagnostics or item.background is None or item.response is None:
                    raise ValueError(", ".join(item.diagnostics) or "Missing background or response")
                actual, source_basis = _spectrum_intervals(item.source, item.detector, background=False)
                explicit = self.input.source_windows_met
                if actual and explicit and any(
                    _uncovered_s(left, right) > _CLOCK_TOLERANCE_S
                    for left, right in ((actual, explicit), (explicit, actual))
                ):
                    raise ValueError("source_windows_met disagrees with the actual spectrum interval")
                if not actual and explicit:
                    actual, source_basis = explicit, "explicit_source_windows"
                if not actual:
                    raise ValueError("Source has no time reference; supply its verified source_windows_met")
                background, background_basis = _spectrum_intervals(item.background, item.detector, background=True)
                if background and _uncovered_s(actual, background) > _CLOCK_TOLERANCE_S:
                    raise ValueError("Background spectrum time range does not cover the source interval")
                if windows and (
                    abs(actual[0][0] - windows[0][0]) > _DETECTOR_WINDOW_TOLERANCE_S
                    or abs(actual[-1][1] - windows[-1][1]) > _DETECTOR_WINDOW_TOLERANCE_S
                ):
                    raise ValueError("Detector spectra use different time windows; select one window")
                windows = windows or actual
                kind = "nai" if item.detector in NAI_DETECTORS else "bgo"
                band = self._analysis.nai_band_keV if kind == "nai" else self._analysis.bgo_band_keV
                spectra[item.detector] = {
                    "pha": str(item.source), "bak": str(item.background), "input_response": str(item.response),
                    "kind": kind, "band_keV": list(band), "source_windows_met": list(actual),
                    "channel_rule": self.config.spectrum.channel_rule,
                    "source_window_basis": source_basis,
                    "background_window_basis": background_basis,
                }
            except (KeyError, OSError, TypeError, ValueError) as exc:
                errors.append(f"{item.detector}: {exc}")
        payload = {"per_detector": spectra, "warnings": [*self._catalog_warnings, *errors]}
        path = write_json(self.workspace / "spectra.json", payload)
        outputs = {"spectra": str(path)}
        for detector, spectrum in spectra.items():
            outputs[f"source_pha_{detector}"] = spectrum["pha"]
            outputs[f"background_pha_{detector}"] = spectrum["bak"]
        return StageResult(
            PipelineStatus.NEEDS_REVIEW if errors else PipelineStatus.COMPLETED,
            outputs=outputs, data=payload, message="; ".join(errors) if errors else None,
        )

    def _stage_response(self, prepared: Mapping[str, Any]) -> StageResult:
        paths: dict[str, str] = {}
        selections: dict[str, Any] = {}
        errors: list[str] = []
        for detector, spectrum in prepared["per_detector"].items():
            rsp = Path(spectrum["input_response"])
            actual = tuple(map(tuple, spectrum["source_windows_met"]))
            try:
                bounds, count, timed = _response_windows(rsp, detector)
                require_response_coverage(actual, bounds)
                if timed:
                    mid = 0.5 * (actual[0][0] + actual[-1][1])
                    selected = response_selection.single_response(
                        rsp, mid, self.workspace / "responses", detector,
                        time_intervals=actual, energy_band_keV=tuple(spectrum["band_keV"]),
                        channel_rule=spectrum["channel_rule"],
                        photon_index=self._analysis.photon_index_primary, return_metadata=True,
                    )
                    rsp, metadata = cast(tuple[Path, dict[str, Any]], selected)
                else:
                    metadata = {"input": str(rsp), "detector": detector, "time_weighting": "single_matrix_input"}
                selections[detector] = {
                    **metadata, "gti_intervals_met": actual, "response_windows_met": bounds,
                    "input_matrix_count": count, "response": str(rsp),
                    "source_window_basis": spectrum["source_window_basis"],
                }
                paths[detector] = str(rsp)
            except (ImportError, KeyError, OSError, TypeError, ValueError) as exc:
                errors.append(f"{detector}: {exc}")
        payload = {"rsp": paths, "response_selection": selections, "warnings": errors}
        path = write_json(self.workspace / "responses.json", payload)
        outputs = {"response": str(path)}
        outputs.update({f"response_{detector}": path for detector, path in paths.items()})
        return StageResult(
            PipelineStatus.NEEDS_REVIEW if errors else PipelineStatus.COMPLETED,
            outputs=outputs, data=payload, message="; ".join(errors) if errors else None,
        )

    def _stage_fit(self, prepared: Mapping[str, Any], responses: Mapping[str, Any]) -> StageResult:
        spectra = prepared["per_detector"]
        windows = [pair for item in spectra.values() for pair in item["source_windows_met"]]
        fit_dir = self.workspace / "fit"
        result = (
            fitting._fit_gbm_spectra(
                spectra=spectra,
                rsp_paths=responses["rsp"],
                seg=(min(pair[0] for pair in windows), max(pair[1] for pair in windows)),
                windows_per_det={detector: {"background_windows_met": ()} for detector in spectra},
                fit_dir=fit_dir, analysis=self._analysis,
                upper_limit=self.config.upper_limit, require_all=True,
            )
            if self.config.fitting.enabled else StageResult(data={"science_result": "not_computed"})
        )
        result.data.update(
            target_name=self.input.target_name, response_selection=responses["response_selection"],
        )
        path = write_json(fit_dir / "fit_summary.json", result.data)
        result.outputs.update(fit=str(path), fit_dir=str(fit_dir))
        return result
