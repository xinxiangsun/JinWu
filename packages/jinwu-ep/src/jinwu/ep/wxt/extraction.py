"""Paired WXT source and background extraction with XSELECT."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
import shutil
from typing import Callable, Mapping, Sequence

import numpy as np
from astropy.io import fits

from jinwu.ftools.xselect_mdb import xselect_mdb_environment
from jinwu.instruments.config import InstrumentConfig
from jinwu.integrations.xselect import XSelectRunResult
from jinwu.utils.provenance import write_json
from jinwu.workflows.pipeline import StageResult
from jinwu.workflows.products import (
    build_net_lightcurve, collect_xselect_artifacts, save_net_lightcurve,
)

from .observation import WXTObservationFiles, WXTPointingInput, _safe_token
from .spectra import (
    _event_times, _finalize_pha_pair, _pha_total_counts, _pha_values, _write_event_scaling,
    merge_bayesian_blocks_for_spectra,
)


Extractor = Callable[..., XSelectRunResult]


@dataclass(slots=True)
class WXTExtraction:
    """One XSELECT input selection shared by event, light-curve and PHA extraction."""

    files: WXTObservationFiles
    inputs: WXTPointingInput
    config: InstrumentConfig
    workspace: Path
    source_region: Path
    background_regions: Sequence[Path]
    extractor: Extractor
    stage_environment: Callable
    pi_ranges: Mapping[str, tuple[int, int]]

    def _prefix(self) -> str:
        return _safe_token(f"ep{self.files.obsid}_wxt{self.files.detector}_{self.inputs.target_name}")

    def _extract(
        self,
        *,
        outdir: Path,
        label: str,
        role: str,
        products: Sequence[str],
        regions: Sequence[Path],
        time_range: tuple[float, float] | None = None,
        stage: str,
        filter_energy_band: bool = True,
        band_name: str = "full",
    ) -> XSelectRunResult:
        band = self.config.extraction.bands.get(band_name)
        if band is None:
            raise ValueError(f"Unknown extraction band: {band_name}")
        pha_range = self.pi_ranges[band_name] if filter_energy_band else None
        with self.stage_environment(stage) as env, xselect_mdb_environment(env) as extraction_env:
            return self.extractor(
                self.files.cleaned_event,
                outdir,
                products=products,
                prefix=self._prefix(),
                label=label,
                role=role,
                time_range=time_range if time_range is not None else self.inputs.time_range_met,
                time_format=self.config.extraction.time_format,
                pha_range=pha_range,
                region=regions,
                lc_binsize=(
                    self.config.extraction.lightcurve_binsize_s
                    if "lightcurve" in products else None
                ),
                image_binsize=(
                    self.config.extraction.image_binsize if "image" in products else None
                ),
                overwrite=True,
                env=extraction_env,
                timeout=(
                    self.config.extraction.timeout_s
                    or self.config.execution.command_timeout_s
                ),
            )

    def provisional_events(self, context) -> StageResult:
        outdir = self.workspace / "provisional"
        src = self._extract(
            outdir=outdir, label="provisional_full", role="src",
            products=("events", "image"), regions=[self.source_region], stage="provisional_events_src",
        )
        bkg = self._extract(
            outdir=outdir, label="provisional_full", role="bkg",
            products=("events", "image"), regions=self.background_regions, stage="provisional_events_bkg",
        )
        required = {"source_event": src.events, "source_image": src.image, "background_event": bkg.events, "background_image": bkg.image}
        if any(value is None for value in required.values()):
            raise RuntimeError("XSELECT did not return all provisional WXT products")
        outputs = {key: str(value) for key, value in required.items() if value is not None}
        outputs.update(collect_xselect_artifacts(src).outputs("source"))
        outputs.update(collect_xselect_artifacts(bkg).outputs("background"))
        return StageResult(outputs=outputs, data={"pi_ranges": self.pi_ranges})

    def final_events(self, context) -> StageResult:
        alpha = float(context["exposure_arm_qc"].data["alpha"])
        exposure_fraction = context.get("cosmic_ray_qc", StageResult()).data.get("live_exposure_fraction", 1.0)
        source_sum = float(context["exposure_arm_qc"].data["source"]["exposure_sum"]) * exposure_fraction
        background_sum = float(context["exposure_arm_qc"].data["background"]["exposure_sum"]) * exposure_fraction
        outdir = self.workspace / "events"
        src = self._extract(
            outdir=outdir, label="search_full", role="src",
            products=("events",), regions=[self.source_region], stage="final_events_src",
        )
        bkg = self._extract(
            outdir=outdir, label="search_full", role="bkg",
            products=("events",), regions=self.background_regions, stage="final_events_bkg",
        )
        if src.events is None or bkg.events is None:
            raise RuntimeError("XSELECT did not return final source/background events")
        _write_event_scaling(src.events, alpha, source_sum)
        _write_event_scaling(bkg.events, 1.0, background_sum)
        outputs = {"source_event": str(src.events), "background_event": str(bkg.events)}
        outputs.update(collect_xselect_artifacts(src).outputs("source"))
        outputs.update(collect_xselect_artifacts(bkg).outputs("background"))
        return StageResult(outputs=outputs, data={"alpha": alpha, "pi_ranges": self.pi_ranges})

    def standard_products(self, context) -> StageResult:
        window = self.inputs.time_range_met
        spectrum = self.duration_spectrum(
            context, label="observation", start=window[0] if window else None, stop=window[1] if window else None,
        )
        outputs = dict(spectrum.outputs)
        outputs.update({key: context["final_events"].outputs[key] for key in ("source_event", "background_event")})
        for band_name in self.config.extraction.bands:
            outdir = self.workspace / "lightcurves" / band_name
            src = self._extract(
                outdir=outdir, label=f"{band_name}_fixed", role="src",
                products=("lightcurve",), regions=[self.source_region],
                stage=f"lightcurve_{band_name}_src", band_name=band_name,
            )
            bkg = self._extract(
                outdir=outdir, label=f"{band_name}_fixed", role="bkg",
                products=("lightcurve",), regions=self.background_regions,
                stage=f"lightcurve_{band_name}_bkg", band_name=band_name,
            )
            if src.lightcurve is None or bkg.lightcurve is None:
                raise RuntimeError(f"XSELECT did not return {band_name} light curves")
            prefix = f"{band_name}_source"
            outputs.update(collect_xselect_artifacts(src).outputs(prefix))
            outputs.update(collect_xselect_artifacts(bkg).outputs(f"{band_name}_background"))
            outputs[f"{band_name}_source_lc"] = str(src.lightcurve)
            outputs[f"{band_name}_background_lc"] = str(bkg.lightcurve)
            net = build_net_lightcurve(src.lightcurve, bkg.lightcurve, alpha=context["final_events"].data["alpha"])
            base = outdir / f"{self._prefix()}_{band_name}_net_lc"
            outputs.update({f"{band_name}_{key}": str(path) for key, path in save_net_lightcurve(net, base).items()})
        return StageResult(outputs=outputs)

    def duration_spectrum(
        self,
        context: Mapping[str, StageResult],
        *,
        label: str,
        start: float | None,
        stop: float | None,
    ) -> StageResult:
        outdir = self.workspace / "spectra" / label
        src = self._extract(
            outdir=outdir, label=f"{label}_full", role="src",
            products=("spectrum",), regions=[self.source_region], time_range=(start, stop) if start is not None else None,
            stage=f"{label}_spectrum_src", filter_energy_band=False,
        )
        bkg = self._extract(
            outdir=outdir, label=f"{label}_full", role="bkg",
            products=("spectrum",), regions=self.background_regions, time_range=(start, stop) if start is not None else None,
            stage=f"{label}_spectrum_bkg", filter_energy_band=False,
        )
        if src.spectrum is None or bkg.spectrum is None:
            raise RuntimeError(f"XSELECT did not return {label} source/background PHA")
        alpha = float(context["exposure_arm_qc"].data["alpha"])
        # Finish all PHA writes before this stage records its output hashes.
        source, background, rmf, arf = _finalize_pha_pair(
            src.spectrum,
            bkg.spectrum,
            alpha=alpha,
            rmf=self.files.rmf,
            arf=self.files.arf,
            alpha_rtol=self.config.background_scaling.alpha_rtol,
            exposure_rtol=self.config.background_scaling.exposure_rtol,
        )
        outputs = {
            "source_pha": str(source), "background_pha": str(background),
            "rmf": str(rmf), "arf": str(arf),
        }
        outputs.update(collect_xselect_artifacts(src).outputs("source"))
        outputs.update(collect_xselect_artifacts(bkg).outputs("background"))
        return StageResult(outputs=outputs, data={"start": start, "stop": stop, "time_basis": label})

    def bayesian_block_spectra(self, context) -> StageResult:
        cfg = self.config.bayesian_block_spectra
        segments_path = self.workspace / "spectra" / "bayesian_blocks" / "segments.json"
        if not cfg.enabled:
            write_json(segments_path, [])
            return StageResult(outputs={"segments": str(segments_path)}, data={"segments": []})
        duration = context["duration"].data
        source_event = Path(context["final_events"].outputs["source_event"])
        background_event = Path(context["final_events"].outputs["background_event"])
        alpha = float(context["exposure_arm_qc"].data["alpha"])
        with fits.open(source_event, memmap=False) as hdul:
            gti = hdul["GTI"].data
            live_intervals = [(float(a), float(b)) for a, b in zip(gti["START"], gti["STOP"])]
        span = self.inputs.time_range_met or (
            float(duration["t100_tstart"]), float(duration["t100_tstop"]))
        segments = merge_bayesian_blocks_for_spectra(
            duration["bb_edges_time"],
            _event_times(source_event),
            _event_times(background_event),
            alpha=alpha,
            t_start=span[0],
            t_stop=span[1],
            minimum_net_counts=cfg.minimum_net_counts,
            minimum_significance=cfg.minimum_significance,
            minimum_source_counts=getattr(cfg, "minimum_source_counts", None),
            strict_thresholds=getattr(cfg, "strict_thresholds", True),
            valid_intervals=live_intervals,
        )
        outputs: dict[str, str] = {"segments": str(segments_path)}
        segment_payload = []
        for segment in segments:
            if not segment.fit_eligible:
                segment_payload.append({**asdict(segment), "bin_gate_applied": True})
                continue
            label = f"bb{segment.index:03d}_full"
            outdir = self.workspace / "spectra" / "bayesian_blocks" / f"bb{segment.index:03d}"
            # The numerical bins are half-open except at the final boundary;
            # XSELECT ranges are inclusive, so omit a shared right-edge photon.
            shared_stop = any(other.start == segment.stop for other in segments)
            extraction_stop = float(np.nextafter(segment.stop, -np.inf)) if shared_stop else segment.stop
            reused = next((name for name in ("t100_spectra", "t90_spectra")
                           if name in context and context[name].data.get("start") == segment.start
                           and context[name].data.get("stop") == extraction_stop), None)
            if reused:
                outdir.mkdir(parents=True, exist_ok=True)
                source_pha, background_pha = outdir / f"{label}_src.pha", outdir / f"{label}_bkg.pha"
                shutil.copy2(context[reused].outputs["source_pha"], source_pha)
                shutil.copy2(context[reused].outputs["background_pha"], background_pha)
            else:
                src = self._extract(
                    outdir=outdir, label=label, role="src", products=("spectrum",),
                    regions=[self.source_region], time_range=(segment.start, extraction_stop),
                    stage=f"bb{segment.index:03d}_src", filter_energy_band=False,
                )
                bkg = self._extract(
                    outdir=outdir, label=label, role="bkg", products=("spectrum",),
                    regions=self.background_regions, time_range=(segment.start, extraction_stop),
                    stage=f"bb{segment.index:03d}_bkg", filter_energy_band=False,
                )
                if src.spectrum is None or bkg.spectrum is None:
                    raise RuntimeError(f"XSELECT did not return PHA for {label}")
                source_pha, background_pha = src.spectrum, bkg.spectrum
                outputs.update(collect_xselect_artifacts(src).outputs(f"bb{segment.index:03d}_source"))
                outputs.update(collect_xselect_artifacts(bkg).outputs(f"bb{segment.index:03d}_background"))
            source, background, rmf, arf = _finalize_pha_pair(
                source_pha, background_pha, alpha=alpha, rmf=self.files.rmf, arf=self.files.arf,
                alpha_rtol=self.config.background_scaling.alpha_rtol,
                exposure_rtol=self.config.background_scaling.exposure_rtol,
            )
            key = f"bb{segment.index:03d}"
            outputs[f"{key}_source_pha"] = str(source)
            outputs[f"{key}_background_pha"] = str(background)
            outputs[f"{key}_rmf"] = str(rmf)
            outputs[f"{key}_arf"] = str(arf)
            item = asdict(segment)
            item.update({"label": key, "bin_gate_applied": True, "source_pha": str(source), "background_pha": str(background),
                         "rmf": str(rmf), "arf": str(arf), "exposure_s": _pha_values(source)[0]})
            pi_range = self.pi_ranges["full"]
            observed = (_pha_total_counts(source, pi_range), _pha_total_counts(background, pi_range))
            if observed != (segment.n_on, segment.n_off):
                raise RuntimeError(f"Merged bin {label} PHA/event count mismatch: {observed} vs {(segment.n_on, segment.n_off)}")
            item["extraction_stop"] = extraction_stop
            item["extraction_basis"] = f"reused_{reused}" if reused else "XSELECT"
            segment_payload.append(item)
        write_json(segments_path, segment_payload)
        return StageResult(outputs=outputs, data={"segments": segment_payload,
            "count_gate": ("source_counts" if cfg.minimum_source_counts is not None else "net_counts"),
            "minimum_source_counts": cfg.minimum_source_counts,
            "minimum_net_counts": cfg.minimum_net_counts,
            "strict_thresholds": cfg.strict_thresholds,
            "minimum_significance": cfg.minimum_significance,
            "time_basis": "user_interval" if self.inputs.time_range_met else "t100",
            "valid_intervals": live_intervals,
            "status": "ready" if any(s.fit_eligible for s in segments) else "insufficient_counts"})
