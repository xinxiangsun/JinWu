"""One-source analysis of prepared spectra and calibrated time-series products.

Instrument reduction stays in its plugin. This workflow consumes explicit
products, fits each chosen epoch, and puts observations on a common clock.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace
from functools import cached_property
from importlib.metadata import version
import os
from pathlib import Path
import sys
import tempfile

import astropy.units as u
from astropy.table import Table
import numpy as np

from jinwu.settings import ExecutionConfig, FitConfig
from jinwu.workflows.pipeline import InstrumentPipeline, PipelineInput, PipelineStage, StageResult, register_pipeline
from jinwu.utils.provenance import jsonable, write_json
from jinwu.spectral.spectrum_prep import PreparedSpectrum
from jinwu.time import Time
from .joint_gti import common_gti_coverage

__all__ = [
    "SpectralObservation", "LightcurveProduct", "SourceAnalysisInput",
    "SourceAnalysisConfig", "SourceAnalysisPipeline",
]

_SPECTRUM_PATHS = ("source_pha", "grouped_pha", "background_pha", "rmf", "arf")


@dataclass(frozen=True)
class SpectralObservation:
    """A prepared spectrum from one UTC interval of the input target.

    Equal, nonempty ``epoch`` labels request a joint fit. Their start/stop times
    must overlap and agree within the configured tolerance; unrelated epochs
    remain separate.
    ``statistic`` explicitly selects chi/cstat/pgstat/pstat for this spectrum.
    """
    spectrum: PreparedSpectrum
    start_utc: str
    stop_utc: str
    statistic: str
    epoch: str
    target_id: str | None = None
    gti_path: str | Path | None = field(default=None, kw_only=True)
    gti_time_format: str | None = field(default=None, kw_only=True)


@dataclass(frozen=True)
class LightcurveProduct:
    """ECSV table of one instrument/band, with unit-bearing columns.

    Required columns: time_start/time_stop (seconds relative to reference_utc),
    value/error (same physical unit). Bin-average fits may use an optional
    exposure column with a time unit. Rates/fluxes are never added across
    instruments. ``band`` identifies the actual calibrated band or filter.
    This small file contract also accepts output from non-JinWu pipelines.
    """
    path: str | Path
    instrument: str
    band: str
    reference_utc: str
    target_id: str | None = None


@dataclass(frozen=True)
class SourceAnalysisInput(PipelineInput):
    """Explicit association of products with one source on an observer UTC clock.

    Product paths may be absolute or relative to root. The caller establishes
    source identity and supplies consistently corrected arrival times. Optional
    product target identifiers are checked against target_id.
    """
    spectra: tuple[SpectralObservation, ...] = ()
    lightcurves: tuple[LightcurveProduct, ...] = ()
    reference_utc: str = ""


@dataclass(frozen=True)
class SourceAnalysisConfig:
    """Common flux band and opt-in temporal model, using existing fit engines.

    Spectral fits run sequentially because PyXspec owns process-wide state.
    ``fit_options`` forwards scientific options (NH, redshift, frozen parameters)
    to fit_spectral. The workflow currently uses the MLE backend so mixed
    likelihoods and cross-calibration have explicit, tested semantics.
    Temporal fits use the supplied Gaussian errors and run only when
    ``lightcurve_model`` is set. Select ``bin_average`` to integrate over each bin.
    """
    fit: FitConfig = field(default_factory=lambda: FitConfig(model_name="cflux*powerlaw"))
    flux_band_keV: tuple[float, float] = (0.5, 4.0)
    joint_normalization: str = "tied"
    simultaneity_tolerance_s: float = 0.001
    min_common_fraction: float | None = field(default=None, kw_only=True)
    fit_options: dict = field(default_factory=dict)
    lightcurve_model: str | None = None
    lightcurve_fit_options: dict = field(default_factory=dict)
    execution: ExecutionConfig = field(default_factory=ExecutionConfig)
    lightcurve_sampling: str = field(default="bin_center", kw_only=True)
    name: str = field(default="SourceAnalysis", init=False)
    pipeline: str = field(default="source", init=False)


@register_pipeline("source")
class SourceAnalysisPipeline(InstrumentPipeline[SourceAnalysisInput, dict]):
    """Validate → spectral fits → time-series analysis/plots → source report."""
    stages = (
        PipelineStage("validate"),
        PipelineStage("fit", ("validate",)),
        PipelineStage("lightcurves", ("validate", "fit")),
        PipelineStage("report", ("validate", "fit", "lightcurves")),
    )

    def __init__(self, input_data: SourceAnalysisInput, *, config: SourceAnalysisConfig | None = None):
        super().__init__(input_data, config=config or SourceAnalysisConfig())

    def _path(self, path):
        return self.input.resolve_path(path)

    def stage_input_dependencies(self, stage):
        paths = [self._path(item.path) for item in self.input.lightcurves]
        for item in self.input.spectra:
            if item.gti_path is not None:
                paths.append(self._path(item.gti_path))
            paths.extend(self._path(getattr(item.spectrum, name))
                         for name in _SPECTRUM_PATHS if getattr(item.spectrum, name) is not None)
        if self.input.spectra and self.config.fit.enabled and "apec" in self.config.fit.model_name.lower():
            apec = self.config.fit_options.get("apec_root", self.config.fit.apec_root)
            if apec is not None:
                paths.extend(self._path(f"{apec}_{name}.fits") for name in ("line", "coco"))
        return tuple(dict.fromkeys(paths))

    def stage_code_dependencies(self, stage):
        from jinwu import time

        root = Path(time.__file__).parent
        return tuple(root / name for name in (
            "workflows/source_analysis.py", "workflows/pipeline.py", "workflows/flux.py",
            "spectral/fit.py", "spectral/spectrum_prep.py", "integrations/xspec/session.py",
            "timing/temporal_fit.py", "plotting/plot.py", "plotting/plotstyle.py",
            "plotting/plotpanel.py", "settings.py", "instruments/config.py", "time.py",
        ))

    @staticmethod
    def runtime_versions(spectral: bool) -> dict:
        """Record dependencies used for fitting and cache validation."""
        runtime = {name: version(name) for name in ("numpy", "scipy", "astropy", "matplotlib", "pyerfa")}
        runtime.update({"python": sys.version.split()[0], "python_executable": sys.executable})
        if spectral:
            from jinwu.integrations.xspec.session import _require_xspec
            try:
                xspec = _require_xspec()
            except ImportError:
                # Let the actual fit report a missing engine and record the
                # failed stage without a second import error from fingerprinting.
                runtime["xspec"] = None
            else:
                runtime.update({"xspec": xspec.Xset.version, "xspec_path": xspec.__file__})
            runtime["headas"] = os.environ.get("HEADAS")
        return runtime

    @cached_property
    def _runtime(self):
        return self.runtime_versions(bool(self.input.spectra and self.config.fit.enabled))

    def stage_config_dependencies(self, stage):
        return {"config": self.config, "runtime": self._runtime}

    @staticmethod
    def _utc(value, field_name):
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{field_name} must be a scalar ISO UTC timestamp")
        return Time(value, scale="utc")

    def validate_input(self):
        from jinwu.spectral.parameters import _prepared_spectrum_key
        if not self.input.target_id.strip():
            raise ValueError("target_id must identify one source")
        if not self.input.spectra and not self.input.lightcurves:
            raise ValueError("Supply spectra or lightcurves for this source")
        self._utc(self.input.reference_utc, "reference_utc")
        c = self.config
        fraction = c.min_common_fraction
        if fraction is not None and (isinstance(fraction, bool) or not 0 <= fraction <= 1):
            raise ValueError("min_common_fraction must be in [0, 1] or None")
        if self.input.spectra and c.fit.enabled and (c.fit.method != "mle" or c.fit.backend != "xspec"):
            raise ValueError("SourceAnalysis currently supports the XSPEC MLE backend")
        if c.joint_normalization not in {"independent", "tied", "cross_calibration"}:
            raise ValueError("Unknown joint_normalization")
        if not np.isfinite(c.simultaneity_tolerance_s) or c.simultaneity_tolerance_s < 0:
            raise ValueError("simultaneity_tolerance_s must be finite and nonnegative")
        protected = {
            "prepared", "outdir", "method", "settings", "statistics", "stat_method",
            "joint_normalization", "flux_band_keV", "model_name", "calculate_errors",
            "error_delta_stat", "error_command", "srcname", "plot_required", "explicit_bindings",
            "abundance", "cross_section", "chain_path", "chain_kwargs",
        }
        if protected & c.fit_options.keys():
            raise ValueError(f"fit_options cannot override {sorted(protected & c.fit_options.keys())}")
        if c.fit_options.get("shared_absorption_only") and c.joint_normalization != "independent":
            raise ValueError("shared_absorption_only requires independent normalizations")
        if {"model", "absolute_sigma", "sigma"} & c.lightcurve_fit_options.keys():
            raise ValueError("lightcurve_fit_options cannot override the model or measurement errors")
        if c.lightcurve_sampling not in {"bin_center", "bin_average"}:
            raise ValueError("lightcurve_sampling must be bin_center or bin_average")
        if c.lightcurve_sampling == "bin_average" and c.lightcurve_model is not None:
            from jinwu.timing.temporal_fit import LIGHTCURVE_MODELS
            if c.lightcurve_model not in LIGHTCURVE_MODELS:
                raise ValueError(f"Bin-average lightcurve_model must be one of {LIGHTCURVE_MODELS}")
            if c.lightcurve_fit_options.keys() - {"time_min_s", "time_max_s"}:
                raise ValueError("Bin-average lightcurve_fit_options accepts time_min_s and time_max_s")
        band = np.asarray(c.flux_band_keV, dtype=float)
        if band.shape != (2,) or not np.all(np.isfinite(band)) or not 0 < band[0] < band[1]:
            raise ValueError("flux_band_keV must be positive and increasing")
        epochs, keys, grouped_paths = {}, set(), set()
        for item in self.input.spectra:
            if item.target_id is not None and item.target_id != self.input.target_id:
                raise ValueError(f"Spectrum belongs to another target: {item.target_id!r}")
            key = (item.epoch, _prepared_spectrum_key(item.spectrum))
            if not item.epoch.strip() or key in keys:
                raise ValueError("Each epoch must have uniquely identified spectra")
            keys.add(key)
            if not item.spectrum.ready or item.spectrum.grouped_pha is None or item.spectrum.rmf is None:
                raise ValueError("Every spectrum requires prepared source data and an explicit response")
            grouped = self._path(item.spectrum.grouped_pha)
            if grouped in grouped_paths:
                raise ValueError(f"Grouped spectrum was supplied more than once: {grouped}")
            grouped_paths.add(grouped)
            if item.statistic not in {"chi", "cstat", "pgstat", "pstat"}:
                raise ValueError("Explicit supported statistic required for every spectrum")
            start = self._utc(item.start_utc, "start_utc")
            stop = self._utc(item.stop_utc, "stop_utc")
            if stop <= start:
                raise ValueError("Observation intervals must have increasing scalar UTC bounds")
            for other_start, other_stop in epochs.setdefault(item.epoch, []):
                mismatch = max(abs((start - other_start).sec), abs((stop - other_stop).sec))
                if mismatch > c.simultaneity_tolerance_s or max(start, other_start) >= min(stop, other_stop):
                    raise ValueError(f"Joint epoch {item.epoch!r} has different time intervals; fit separate epochs")
            epochs[item.epoch].append((start, stop))
        for path in self.stage_input_dependencies(self.stages[0]):
            if not path.is_file():
                raise FileNotFoundError(path)
            if self.workspace in path.parents:
                raise ValueError("Analysis workspace must not contain its input products")
        for item in self.input.lightcurves:
            self._lightcurve_arrays(item)

    def _lightcurve_arrays(self, product):
        if not product.instrument.strip() or not product.band.strip():
            raise ValueError("Lightcurve products require instrument and band labels")
        table = Table.read(self._path(product.path), format="ascii.ecsv")
        for target in (product.target_id, table.meta.get("target_id")):
            if target is not None and target != self.input.target_id:
                raise ValueError(f"Lightcurve belongs to another target: {target!r}")
        reference = self._utc(product.reference_utc, "lightcurve reference_utc")
        if "reference_utc" in table.meta and reference != self._utc(table.meta["reference_utc"], "ECSV reference_utc"):
            raise ValueError("LightcurveProduct reference_utc disagrees with the ECSV reference_utc")
        required = ("time_start", "time_stop", "value", "error")
        if any(name not in table.colnames or table[name].unit is None for name in required):
            raise ValueError("Lightcurve table needs unit-bearing time_start/time_stop/value/error")
        if any(table[name].ndim != 1 or np.any(np.ma.getmaskarray(table[name])) for name in required):
            raise ValueError("Lightcurve table requires scalar, unmasked measurements per row")
        offset = (reference - self._utc(self.input.reference_utc, "reference_utc")).sec
        start = table["time_start"].quantity.to_value(u.s) + offset
        stop = table["time_stop"].quantity.to_value(u.s) + offset
        unit = table["value"].unit
        values = table["value"].quantity.to_value(unit)
        errors = table["error"].quantity.to_value(unit)
        if not len(start) or any(not np.all(np.isfinite(a)) for a in (start, stop, values, errors)):
            raise ValueError("Lightcurve data must be nonempty and finite")
        if np.any(stop <= start) or np.any(errors < 0) or np.any(start[1:] < stop[:-1]):
            raise ValueError("Lightcurve bins must be ordered/nonoverlapping with nonnegative errors")
        metadata = {key: table.meta[key] for key in ("kind", "actual_energy_range_keV", "correct_dead_time")
                    if key in table.meta}
        exposure = None
        if self.config.lightcurve_sampling == "bin_average" and "exposure" in table.colnames:
            column = table["exposure"]
            if column.unit is None or column.ndim != 1 or np.any(np.ma.getmaskarray(column)):
                raise ValueError("Lightcurve exposure must be scalar, unmasked and have a time unit")
            exposure = column.quantity.to_value(u.s)
            width = stop - start
            if np.any(~np.isfinite(exposure) | (exposure < 0) |
                      ((exposure > width) & ~np.isclose(exposure, width, rtol=1e-6, atol=5e-6))):
                raise ValueError("Lightcurve exposure must be finite and between zero and the bin width")
        return start, stop, values, errors, unit, offset, metadata, exposure

    def common_exposure(self) -> dict:
        """Return joint GTI windows, durations and fractions without fitting.

        Times are elapsed seconds from input.reference_utc. Fractions refer
        to good time, before dead time or effective-area corrections. A
        missing GTI leaves the comparison unverified. Supply min_common_fraction
        to require known overlap for every joint member before fitting.
        """
        from jinwu.spectral.parameters import _prepared_spectrum_key

        epochs = {}
        origin = Time(self.input.reference_utc, scale="utc")
        for item in self.input.spectra:
            members = epochs.setdefault(item.epoch, {})
            key = _prepared_spectrum_key(item.spectrum)
            if key in members:
                raise ValueError(f"Duplicate spectrum {key} in {item.epoch}")
            members[key] = item
        reports = {}
        for epoch, members in epochs.items():
            if len(members) < 2:
                continue
            report = common_gti_coverage(
                {k: self._path(s.gti_path or s.spectrum.grouped_pha) for k, s in members.items()},
                reference_utc=self.input.reference_utc,
                windows_s={k: ((Time(s.start_utc, scale="utc") - origin).sec,
                               (Time(s.stop_utc, scale="utc") - origin).sec) for k, s in members.items()},
                time_formats={k: s.gti_time_format for k, s in members.items() if s.gti_time_format},
                tolerance_s=max(1e-7, self.config.simultaneity_tolerance_s),
            )
            for key, item in members.items():
                if item.gti_path is not None and report["members"][key]["status"] == "missing":
                    raise ValueError(f"No GTI table in {item.gti_path}")
            reports[epoch] = report
        return reports

    def execute_stage(self, stage, context):
        if stage.name == "validate":
            overlap = self.common_exposure()
            minimum = self.config.min_common_fraction
            if minimum is not None:
                for epoch, report in overlap.items():
                    for key, member in report["members"].items():
                        fraction = member["coverage"]
                        if fraction is None or fraction + 1e-7 / member["gti_s"] < minimum:
                            raise ValueError(f"{epoch}/{key}: common GTI fraction {fraction} fails minimum {minimum}")
            return StageResult(data={"target_id": self.input.target_id, "reference_utc": self.input.reference_utc,
                                     "joint_gti": overlap,
                                     "spectra": len(self.input.spectra), "lightcurves": len(self.input.lightcurves),
                                     "runtime_versions": self._runtime})
        if stage.name == "report":
            result = self.build_result(context)
            result["pipeline_status"] = "completed"
            path = write_json(self.workspace / "source_analysis.json", result)
            return StageResult(outputs={"report": str(path)})
        output = Path(tempfile.mkdtemp(prefix=f"{stage.name}-", dir=self.workspace))
        if stage.name == "fit":
            return self._fit(output)
        return self._lightcurves(output, context["fit"].data.get("epochs", []))

    def _fit(self, output):
        from jinwu.spectral.fit import fit_spectral
        from jinwu.spectral.parameters import _prepared_spectrum_key
        if not self.config.fit.enabled or not self.input.spectra:
            reason = "disabled" if not self.config.fit.enabled else "no_spectra"
            return StageResult(data={"status": reason, "fit_performed": False, "epochs": []})
        epochs = {}
        for item in self.input.spectra:
            epochs.setdefault(item.epoch, []).append(item)
        rows, paths = [], {}
        for index, (epoch, observations) in enumerate(epochs.items()):
            spectra = []
            for item in observations:
                paths_resolved = {name: self._path(path) for name in _SPECTRUM_PATHS
                                  if (path := getattr(item.spectrum, name)) is not None}
                spectra.append(replace(item.spectrum, **paths_resolved))
            options = dict(self.config.fit_options)
            apec = options.get("apec_root", self.config.fit.apec_root)
            if apec is not None:
                options["apec_root"] = self._path(apec)
            result = fit_spectral(
                spectra, outdir=output / f"epoch_{index:03d}", method="mle", settings=self.config.fit,
                model_name=self.config.fit.model_name, calculate_errors=self.config.fit.calculate_errors,
                error_delta_stat=self.config.fit.error_delta_stat, flux_band_keV=self.config.flux_band_keV,
                joint_normalization=self.config.joint_normalization,
                statistics={_prepared_spectrum_key(spectrum): item.statistic
                            for spectrum, item in zip(spectra, observations)},
                srcname=self.input.target_id, plot_required=True, explicit_bindings=True, **options,
            )
            for key in ("result_json", "report_txt", "xspec_log", "xcm"):
                paths[f"{index}_{key}"] = result["fit_products"][key]
            for n, path in enumerate(result["fit_products"]["plots"]):
                paths[f"{index}_plot_{n}"] = path
            members = [
                {"key": _prepared_spectrum_key(spectrum), "instrument": spectrum.instrument,
                 "module": spectrum.module, "detector": spectrum.detector,
                 "start_utc": item.start_utc, "stop_utc": item.stop_utc}
                for spectrum, item in zip(spectra, observations)
            ]
            rows.append({"epoch": epoch, "start_utc": observations[0].start_utc,
                         "stop_utc": observations[0].stop_utc, "members": members, "fit": result})
        return StageResult(outputs=paths, data={"status": "completed", "fit_performed": True, "epochs": rows})

    def _lightcurves(self, output, epochs, *, figsize=None):
        import matplotlib.pyplot as plt
        from jinwu.timing.fit import LightcurveFitter
        from jinwu.plotting.plotstyle import (
            apply_style, fit_panel_aspect, get_style, place_legend, resolve_layout, save_figure,
            series_style, set_log_axis, set_plot_title,
        )
        from jinwu.workflows.flux import FluxPoint, plot_flux_points
        from jinwu.timing.temporal_fit import fit_binned_lightcurve, save_binned_lightcurve_fit

        apply_style()
        layout = resolve_layout("single", figsize=figsize)
        palette = get_style()["palette"]
        xlabel = f"Time since {self.input.reference_utc} UTC (s)"
        paths, summaries = {}, []
        for index, product in enumerate(self.input.lightcurves):
            start, stop, values, errors, unit, offset, metadata, exposure = self._lightcurve_arrays(product)
            center = (start + stop) / 2
            summary = {
                "instrument": product.instrument, "band": product.band, "unit": unit.to_string() or "1",
                "input_ecsv": str(self._path(product.path)), "input_reference_utc": product.reference_utc,
                "time_offset_s": offset, "bins": len(values), "time_range_s": [float(start[0]), float(stop[-1])],
                "min": float(values.min()), "max": float(values.max()), "metadata": metadata,
                "temporal_fit_status": "not_requested",
            }
            kind = str(metadata.get("kind", "value"))
            count_rate = unit.is_equivalent(u.ct / u.s) or kind in {"count_rate", "total_rate", "net_rate"}
            kind = kind.replace("_", " ").capitalize()
            ylabel = f'{kind} ({summary["unit"]})'
            prediction = None
            if self.config.lightcurve_model is not None:
                if self.config.lightcurve_sampling == "bin_average":
                    live = stop - start if exposure is None else exposure
                    bins = np.column_stack((start, stop, values, errors, errors, live))
                    fit = fit_binned_lightcurve(
                        bins, model=self.config.lightcurve_model, **self.config.lightcurve_fit_options,
                    )
                    summary["temporal_fit"] = fit.summary
                    summary["temporal_fit_status"] = fit.summary["status"]
                    summary["temporal_fit_exposure"] = "assumed_full_bin" if exposure is None else "ecsv_exposure"
                    if fit.predictions is not None:
                        fit_dir = output / f"lightcurve_fit_{index:03d}"
                        save_binned_lightcurve_fit(fit, fit_dir, xlabel=xlabel, ylabel=ylabel,
                                                  log_axes=not count_rate)
                        paths[f"lightcurve_fit_{index}"] = str(fit_dir / "fit.png")
                        paths[f"lightcurve_predictions_{index}"] = str(fit_dir / "predictions.csv")
                elif np.any(errors <= 0):
                    summary["temporal_fit_status"] = "unavailable"
                    summary["temporal_fit_message"] = "Gaussian fitting requires strictly positive measurement errors"
                else:
                    fit = LightcurveFitter((center, values, errors)).fit(
                        self.config.lightcurve_model, absolute_sigma=True, **self.config.lightcurve_fit_options,
                    )
                    summary["temporal_fit"] = fit.to_dict()
                    summary["temporal_fit_status"] = (
                        "failed" if not fit.success else "requires_review"
                        if fit.dof <= 0 or fit.covariance is None else "completed"
                    )
                    if fit.success:
                        prediction = (center, fit.fitted_curve)
            fig, ax = plt.subplots(**layout["figure_kwargs"])
            try:
                ax.errorbar(center, values, xerr=(stop - start) / 2, yerr=errors,
                            fmt=".", color=palette["data"])
                if prediction is not None:
                    ax.plot(*prediction, ".", color=palette["model"], label=self.config.lightcurve_model)
                    ax.legend()
                if not count_rate:
                    set_log_axis(ax, "x", np.r_[start, stop], linthresh=float(np.min(stop - start) / 2))
                    set_log_axis(ax, "y", values - errors, linthresh=float(np.median(errors)))
                ax.set(xlabel=xlabel, ylabel=ylabel)
                set_plot_title(ax, f"{self.input.target_id} · {product.instrument} · {product.band}")
                fit_panel_aspect(ax, figsize=figsize)
                paths[f"lightcurve_{index}"] = str(save_figure(fig, output / f"lightcurve_{index:03d}",
                                                            **layout["savefig_kwargs"])["png"])
            finally:
                plt.close(fig)
            summaries.append(summary)

        flux_rows = self._flux_rows(epochs)
        if flux_rows:
            paths["flux_table"] = str(write_json(output / "flux_lightcurve.json", flux_rows))
            fig, ax = plt.subplots(**layout["figure_kwargs"])
            try:
                shown, styles = set(), {}
                for row in flux_rows:
                    instrument = row["instrument"]
                    if instrument not in styles:
                        styles[instrument] = series_style(len(styles))
                    style = styles[instrument]
                    label = instrument
                    has_interval = row["error_status"] == "ok" and all(
                        value is not None and np.isfinite(value) and value > 0
                        for value in (row["error_lo"], row["error_hi"])
                    )
                    has_interval = has_interval and row["error_lo"] < row["flux"]
                    if not has_interval:
                        label += " (no interval)"
                    point = FluxPoint(
                        label=row["epoch"], start=row["time_start_s"], stop=row["time_stop_s"],
                        time=row["time_s"], time_error=row["time_error_s"], flux=row["flux"],
                        error_low=row["error_lo"] if has_interval else None,
                        error_high=row["error_hi"] if has_interval else None,
                        energy_min_keV=row["band_keV"][0], energy_max_keV=row["band_keV"][1],
                        kind="spectral_fit", is_detection=False, is_upper_limit=False,
                    )
                    plot_flux_points(
                        [point], ax=ax, fmt=style["marker"], color=style["color"],
                        mfc=style["color"] if has_interval else "none",
                        label=label if label not in shown else None,
                    )
                    shown.add(label)
                emin, emax = self.config.flux_band_keV
                bounds = [(row["time_start_s"], row["time_stop_s"]) for row in flux_rows]
                set_log_axis(ax, "x", bounds)
                set_log_axis(ax, "y", [row["flux"] for row in flux_rows])
                ax.set(xlabel=xlabel, ylabel="Unabsorbed flux\n(erg cm$^{-2}$ s$^{-1}$)")
                set_plot_title(ax, f"{self.input.target_id} · {emin:g}–{emax:g} keV (observer)")
                place_legend(ax, grow=figsize is None)
                fit_panel_aspect(ax, figsize=figsize)
                paths["flux_plot"] = str(save_figure(fig, output / "flux_lightcurve",
                                                      **layout["savefig_kwargs"])["png"])
            finally:
                plt.close(fig)
        return StageResult(outputs=paths, data={"lightcurves": summaries, "flux_rows": flux_rows})

    def _flux_rows(self, epochs):
        flux_rows = []
        reference = self._utc(self.input.reference_utc, "reference_utc")
        for epoch in epochs:
            result = epoch["fit"]
            groups = result["per_group"]
            joint = self.config.joint_normalization != "independent" and len(groups) > 1
            if joint:
                groups = [{"flux_unabs": result.get("flux_unabs"),
                           "member_spectra": [item["key"] for item in epoch["members"]]}]
            for group in groups:
                flux = group.get("flux_unabs") or {}
                value = flux.get("erg_cm2_s")
                if value is None or not np.isfinite(value) or value <= 0:
                    continue
                band = flux["energy_range_keV"]
                if not np.allclose(band, self.config.flux_band_keV, rtol=0, atol=1e-10) or flux["frame"] != "observer":
                    raise RuntimeError(f"Fit {epoch['epoch']!r} returned an unexpected flux band or frame")
                members = [item for item in epoch["members"] if item["key"] in group["member_spectra"]]
                labels = []
                for item in members:
                    instrument = item["instrument"]
                    scope = item["module"] or item["detector"] or instrument
                    labels.append(scope if scope.startswith(instrument) else f"{instrument} {scope}")
                start, stop = members[0]["start_utc"], members[0]["stop_utc"]
                bounds = (Time([start, stop], scale="utc") - reference).sec
                fit_bands = {item["key"]: result["energy_ranges"][item["key"]] for item in members}
                noticed_bands = {item["key"]: result["noticed_energy_ranges"].get(item["key"]) for item in members}
                flux_rows.append({
                    "epoch": epoch["epoch"], "start_utc": start, "stop_utc": stop,
                    "time_start_s": bounds[0], "time_stop_s": bounds[1], "time_s": bounds.mean(),
                    "time_error_s": (bounds[1] - bounds[0]) / 2, "reference_utc": self.input.reference_utc,
                    "instrument": "+".join(dict.fromkeys(labels)), "member_spectra": group["member_spectra"],
                    "flux": value, "unit": "erg cm-2 s-1", "error_lo": flux.get("error_lo"),
                    "error_hi": flux.get("error_hi"), "error_status": flux.get("error_status"),
                    "error_delta_stat": result["xspec_settings"]["error_delta_stat"],
                    "band_keV": band, "frame": flux["frame"], "definition": flux["definition"],
                    "fit_bands_keV": fit_bands, "noticed_energy_spans_keV": noticed_bands,
                    "cflux_extrapolated_spectra": [key for key in result["cflux_extrapolated_spectra"] if key in fit_bands],
                    "model_energy_grid": result.get("model_energy_grid"),
                    "joint_normalization": self.config.joint_normalization if joint else None,
                    "calibration_reference_spectrum": result.get("calibration_reference_spectrum"),
                })
        return sorted(flux_rows, key=lambda row: row["time_s"])

    def build_result(self, context):
        return jsonable({
            "target_id": self.input.target_id, "workspace": str(self.workspace),
            "pipeline_status": self.status().status.value, "science_status": "requires_review",
            "reference_utc": self.input.reference_utc, "config": asdict(self.config),
            "fit_performed": context.get("fit", StageResult()).data.get("fit_performed", False),
            "stages": {name: {"outputs": result.outputs, "data": result.data} for name, result in context.items()},
        })
