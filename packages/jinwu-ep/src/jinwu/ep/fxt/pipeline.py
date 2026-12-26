"""FXT L2/L3 analysis, with independent spectral fits for each epoch.

Existing spectra/responses are reused.  Time subdivision requires extracted
source/background events (or full events and explicit regions), and an explicit
confirmation that those regions/time windows may use the supplied responses.
No calibration, pile-up correction, or spectral shape is invented.
"""

from __future__ import annotations

from dataclasses import dataclass, field, fields, replace
import json
import os
from pathlib import Path
from typing import Any, Mapping, Self, Sequence
import copy

import numpy as np
from astropy.io import fits
from astropy.table import Table

from jinwu.ogip.base import EnergyBand
from jinwu.instruments.config import FXT, InstrumentConfig
from jinwu.spectral.fit import fit_xray_models
from jinwu.spectral.galactic import resolve_galactic_absorption
from jinwu.gti import intersect_gti
from jinwu.instruments import Catalog, DataFile, FXTScanner, Manifest, SpectrumBundle, scan
from jinwu.io import channel_mask_from_ebounds, read_pha, read_rmf
from jinwu.io.fits import inherit_time_header, mjdref_components
from jinwu.workflows.pipeline import PipelineInput, register_pipeline
from jinwu.workflows.products import (
    FluxCurveResult, FluxPoint, NetLightcurve, build_net_lightcurve, collect_runtime_environment,
    load_net_lightcurve, plot_net_lightcurve, save_flux_curve, save_net_lightcurve,
)
from jinwu.statistics.significance import li_ma_snr
from jinwu.spectral.spectrum_prep import PreparedJointSpectrum, PreparedSpectrum, prepare_spectra, regroup_for_fit
from jinwu.spectral.parameters import _prepared_spectrum_key
from jinwu.workflows.joint_gti import common_gti_coverage
from jinwu.time import Time
from jinwu.spectral.upperlimit import (
    CountTemplateModel, UpperLimitObservation, XspecCountPredictor, estimate_upper_limit,
)
from jinwu.integrations.xselect import extract_products_with_xselect
from jinwu.ftools.xselect_mdb import xselect_mdb_environment
from jinwu.utils.provenance import jsonable, write_json

from ..constants import EP_FLUX_BAND_KEV
from ..fit_kwargs import model_fit_options

__all__ = ["FXTInput", "FXTPipeline", "FXTResult"]

@dataclass(frozen=True, slots=True, kw_only=True)
class FXTInput(PipelineInput):
    """One source's FXT products, optionally containing several observations.

    Coordinates are degrees; ``trigger_time_utc`` is ISO UTC. ``intervals`` maps
    obsid to (start, stop) seconds since T0, or EP MET when T0 is absent. Keys of
    explicit event/region maps are ``'<obsid>:FXTA'`` or ``'<obsid>:FXTB'``.
    ``spectra`` supplies already prepared inputs for nonstandard file names.
    ``response_compatible`` confirms that time subdivisions/regions may reuse
    those responses; it does not claim that pile-up has been corrected.
    obsids restricts discovery to those exact observation identifiers.
    segment_seconds automatically divides common ON/OFF GTIs for observations
    without explicit intervals, optionally inside segment_window_s in the
    same time coordinates as intervals.
    """

    ra_deg: float
    dec_deg: float
    trigger_time_utc: str | None = None
    redshift: float = 0.0
    spectra: tuple[PreparedSpectrum, ...] = ()
    intervals: Mapping[str, Sequence[tuple[float, float]]] = field(default_factory=dict)
    event_files: Mapping[str, str | Path] = field(default_factory=dict)
    source_regions: Mapping[str, str | Path] = field(default_factory=dict)
    background_regions: Mapping[str, str | Path] = field(default_factory=dict)
    response_compatible: bool = False
    pileup_reviewed: bool = False
    nondetection_obsids: tuple[str, ...] = ()
    obsids: tuple[str, ...] = ()
    segment_seconds: float | None = None
    segment_window_s: tuple[float, float] | None = None

    @property
    def target_name(self) -> str:
        """Astronomical name used in product titles."""
        return self.target_id


@dataclass(slots=True)
class FXTResult:
    workspace: Path
    status: str
    epoch_results: list[dict[str, Any]] = field(default_factory=list)
    flux_rows: list[dict[str, Any]] = field(default_factory=list)
    count_rows: list[dict[str, Any]] = field(default_factory=list)
    products: dict[str, str] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    t0_ep_s: float = 0.0
    count_band_keV: tuple[float, float] | None = None


def _header(path: Path) -> fits.Header:
    with fits.open(path, memmap=False) as hdul:
        header = hdul[0].header.copy()
        header.update(hdul[1].header)
    return header


def _provenance(spectrum: PreparedSpectrum):
    products = {}
    for role in ("source_pha", "grouped_pha", "background_pha", "arf", "rmf"):
        path = getattr(spectrum, role)
        if path is not None:
            header = _header(path)
            history = list(header.get("HISTORY", []))
            products[role] = {"path": str(path), "creator": header.get("CREATOR"),
                              "calibration_history": history}
    return {"module": spectrum.module, "products": products}


def _time_offset(header: fits.Header) -> float:
    """Verify the FITS clock against the registered EP epoch, including TT."""
    if str(header.get("TIMEUNIT", "s")).lower() not in {"s", "sec", "second"}:
        raise ValueError("FXT input TIMEUNIT must be seconds")
    try:
        reference = mjdref_components(header)
    except KeyError as exc:
        raise ValueError("Missing FITS MJDREF; cannot establish EP time") from exc
    epoch = Time(*reference, format="mjd", scale=str(header.get("TIMESYS", "tt")).lower())
    offset = float((epoch - Time(0, format="ep")).to_value("s"))
    if abs(offset) > 1e-3:
        raise ValueError("FXT FITS reference does not match the registered EP epoch")
    return float(header.get("TIMEZERO", 0.0))


def _count_observation(spectrum: PreparedSpectrum, band: tuple[float, float]):
    source = read_pha(spectrum.source_pha or spectrum.grouped_pha)
    background = read_pha(spectrum.background_pha)
    response = read_rmf(spectrum.rmf, read_matrix=False)
    if not np.array_equal(source.channels, background.channels):
        raise ValueError("Source/background PHA channels differ")
    if not np.array_equal(source.channels, response.channel):
        raise ValueError("PHA channels must match the RMF EBOUNDS for FXT counting")
    if any(value is None or float(value) <= 0 for value in
           (source.backscal, background.backscal, source.exposure, background.exposure)):
        raise ValueError("FXT counting requires positive EXPOSURE and BACKSCAL")
    if any(value is not None and float(value) != 1.0 for value in
           (source.areascal, background.areascal)):
        raise ValueError("Non-unit AREASCAL requires explicit FXT counting treatment")
    if spectrum.channel_rule is not None and spectrum.group_channel_range is not None:
        # Reuse the exact EBOUNDS selection, before the minimum-count tail cut.
        lo, hi = spectrum.group_channel_range
        mask = (source.channels >= lo) & (source.channels <= hi)
    else:
        mask = channel_mask_from_ebounds(
            (response.channel, response.e_min, response.e_max),
            EnergyBand(emin=band[0], emax=band[1], emin_unit="keV", emax_unit="keV"),
            rule=spectrum.channel_rule or "overlap",
        )
        if spectrum.group_channel_range is not None:
            lo, hi = spectrum.group_channel_range
            mask &= (source.channels >= lo) & (source.channels <= hi)
    if source.quality is not None:
        mask &= np.asarray(source.quality) == 0
    if spectrum.group_channel_range is not None and background.quality is not None:
        mask &= np.asarray(background.quality) == 0
    on, off = np.asarray(source.counts)[mask], np.asarray(background.counts)[mask]
    if any(np.any(values < 0) or not np.allclose(values, np.rint(values))
           for values in (on, off)):
        raise ValueError("FXT ON/OFF likelihood requires raw nonnegative integer counts")
    alpha_rate = float(source.backscal) / float(background.backscal)
    alpha = alpha_rate * float(source.exposure) / float(background.exposure)
    observation = UpperLimitObservation(
        name=f"{spectrum.obsid}:{spectrum.module}", source_counts=on,
        background_counts=off, alpha=alpha, exposure_s=float(source.exposure),
        response_path=spectrum.rmf, arf_path=spectrum.arf,
        metadata={"channel_mask": mask.tolist()},
    )
    row = {
        "instrument": "FXT", "obsid": spectrum.obsid, "module": spectrum.module,
        "n_on": float(on.sum()), "n_off": float(off.sum()), "alpha": alpha,
        "alpha_rate": alpha_rate, "exposure_s": float(source.exposure),
        "background_exposure_s": float(background.exposure),
        "net_counts": float(on.sum() - alpha * off.sum()),
        "net_rate": float((on.sum() - alpha * off.sum()) / source.exposure),
        "net_rate_error": float(np.sqrt(on.sum() + alpha**2 * off.sum()) / source.exposure),
        "significance": float(li_ma_snr(n_on=float(on.sum()), n_off=float(off.sum()), alpha=alpha)),
        "count_band_keV": band, "channel_rule": spectrum.channel_rule or "overlap",
        "group_channel_range": spectrum.group_channel_range,
        "group_min": spectrum.group_min, "grouped_bins": spectrum.grouped_bins,
        "group_target_bins": spectrum.group_target_bins,
    }
    return observation, row


@register_pipeline("ep.fxt")
class FXTPipeline:
    """Fit local FXT epochs and return common-band measurements for TA.

    Explicit constructor arguments take precedence. When omitted, candidates,
    model class, absorption mode, selection metric, fit/flux bands and upper-limit
    sigma come from the instrument config; a configured candidate set still wins
    over model class/absorption mode. Galactic NH is resolved through UKSSDC
    unless explicitly supplied (XSPEC 1e22 cm^-2). The fit band comes from
    ``fit_energy_range``, then ``config.spectrum.fit_energy_range_keV``, then
    ``config.energy_range_keV``. The FXT preset supplies a 0.3–10 keV fit band.
    Each epoch has its own NH/shape/flux.
    Non-detections require an explicit fixed ``upper_limit_shape`` (Gamma and
    additional NH); no spectrum from another epoch is silently inherited.
    """

    @classmethod
    def from_catalog(
        cls, catalog: Catalog, *, config: InstrumentConfig, target_name: str | None = None,
        ra_deg: float, dec_deg: float, output_root: Path | str | None = None,
        target_id: str | None = None, **kwargs: Any,
    ) -> Self:
        """Analyze the supplied FXT selection for an astronomical target.

        Use the catalog root for relative paths. ``target_id`` is the legacy
        keyword for ``target_name``.
        """
        if target_name is None:
            target_name = target_id
        elif target_id is not None and target_id != target_name:
            raise ValueError("target_name and target_id must agree")
        if target_name is None:
            raise TypeError("target_name is required")
        input_options = {
            item.name: kwargs.pop(item.name)
            for item in fields(FXTInput)
            if item.name != "root" and item.name in kwargs
        }
        input_data = FXTInput(root=catalog.root, target_id=target_name, ra_deg=ra_deg,
                              dec_deg=dec_deg, output_root=output_root, **input_options)
        return cls(input_data, config=config, catalog=catalog, **kwargs)

    def __init__(
        self, input_data: FXTInput, *, config: InstrumentConfig | None = None,
        catalog: Catalog | None = None,
        galactic_nh_1e22: float | None = None,
        candidate_keys: Sequence[str] | None = None,
        fit_energy_range: tuple[float, float] | None = None,
        flux_band_keV: tuple[float, float] | None = None,
        upper_limit_shape: Mapping[str, float] | None = None,
        upper_limit_sigma: float | None = None, selection_metric: str | None = None,
        fit_options: Mapping[str, Any] | None = None,
        curve_plot_formats: Sequence[str] = ("png", "pdf"),
        xselect_env: Mapping[str, str] | None = None,
    ):
        self.input = input_data
        self.config = config or FXT()
        cfg = self.config.fitting
        self.galactic_nh = galactic_nh_1e22
        effective_candidates = candidate_keys if candidate_keys is not None else cfg.candidate_keys
        if effective_candidates:
            self.candidates = tuple(effective_candidates)
        elif cfg.model_class != "auto" or cfg.absorption_mode != "auto":
            # No configured candidate list: let model_class/absorption_mode select.
            self.candidates = None
        else:
            self.candidates = ("powerlaw_nh0", "powerlaw_free_nh")
        fit_band = fit_energy_range
        if fit_band is None:
            fit_band = self.config.spectrum.fit_energy_range_keV
        if fit_band is None:
            fit_band = self.config.energy_range_keV
        self.fit_band = tuple(map(float, fit_band))
        flux_band = flux_band_keV
        if flux_band is None:
            flux_band = self.config.flux_curve.energy_range_keV
        self.flux_band = tuple(map(float, flux_band if flux_band is not None else EP_FLUX_BAND_KEV))
        self.ul_shape = None if upper_limit_shape is None else dict(upper_limit_shape)
        self.ul_sigma = float(
            upper_limit_sigma if upper_limit_sigma is not None else self.config.upper_limit.default_sigma
        )
        self.metric = selection_metric if selection_metric is not None else cfg.selection_metric
        if cfg.method != "mle":
            raise NotImplementedError("FXT model comparison currently requires method='mle'")
        self.fit_options = {
            **model_fit_options(self.config, plots=True),
            "model_class": str(cfg.model_class),
            "absorption_mode": str(cfg.absorption_mode),
            **(fit_options or {}),
        }
        self.model_class = self.fit_options["model_class"]
        self.absorption_mode = self.fit_options["absorption_mode"]
        self.xselect_env = dict(xselect_env or {})
        self.curve_plot_formats = tuple(curve_plot_formats)
        for band in (self.fit_band, self.flux_band):
            if not np.all(np.isfinite(band)) or len(band) != 2 or not 0 < band[0] < band[1]:
                raise ValueError("Energy bands must be increasing positive keV pairs")
        if not np.isfinite(input_data.redshift) or input_data.redshift < 0:
            raise ValueError("redshift must be finite and nonnegative")
        if self.galactic_nh is not None and (not np.isfinite(self.galactic_nh) or self.galactic_nh < 0):
            raise ValueError("galactic_nh_1e22 must be finite and nonnegative")
        if not np.isfinite(self.ul_sigma) or self.ul_sigma <= 0:
            raise ValueError("upper_limit_sigma must be positive")
        if input_data.segment_seconds is not None:
            if not np.isfinite(input_data.segment_seconds) or input_data.segment_seconds <= 0:
                raise ValueError("FXT segment_seconds must be finite and positive")
            if not input_data.response_compatible:
                raise ValueError("Automatic FXT segments require confirmed response_compatible")
        window = input_data.segment_window_s
        if window is not None and (input_data.segment_seconds is None or len(window) != 2
                                   or not np.isfinite(window).all() or window[1] <= window[0]):
            raise ValueError("FXT segment_window_s requires segment_seconds and increasing finite limits")
        controlled = {"outdir", "candidate_keys", "galactic_nh_1e22", "redshift", "emin", "emax", "flux_band_keV", "selection_metric"}
        if controlled.intersection(self.fit_options):
            raise ValueError("Use FXTPipeline arguments rather than duplicate controlled fit_options")

        self._catalog = None
        if catalog is not None:
            if input_data.spectra:
                raise ValueError("Supply either an FXT catalog or explicit spectra")
            if Path(catalog.root).expanduser().resolve() != input_data.resolved_root():
                raise ValueError("FXT input root must match catalog.root")
            instruments = sorted({manifest.instrument.upper() for manifest in catalog.manifests})
            if instruments != ["FXT"]:
                raise ValueError(f"FXT catalog requires FXT manifests; found {', '.join(instruments) or 'none'}")
            self._catalog = self._select_catalog(catalog, require_source=True)

    def _select_catalog(self, catalog: Catalog, *, require_source: bool = False) -> Catalog:
        """Restrict spectrum bundles and associated products to the selected scopes."""
        obsids = set(self.input.obsids)
        modules = FXTScanner.for_config(self.config).modules or ("FXTA", "FXTB")
        selected = [
            (manifest, [
                bundle for bundle in manifest.bundles
                if (not obsids or bundle.obsid in obsids) and bundle.module in modules
            ])
            for manifest in catalog.manifests
        ]
        available_obsids = set()
        source_label_by_scope = {}
        source_labels_by_obsid: dict[str, set[str]] = {}
        for _, bundles in selected:
            for bundle in bundles:
                key = (bundle.obsid, bundle.module)
                if key in source_label_by_scope:
                    raise ValueError(f"Ambiguous FXT spectra for {key}; select a version/region explicitly")
                for diagnostic in bundle.diagnostics:
                    if diagnostic.startswith("ambiguous "):
                        raise ValueError(f"Ambiguous FXT spectra for {key}: {diagnostic}")
                source_pha = bundle.source_pha
                source_label = bundle.source_label
                if source_pha is not None:
                    source_label = source_pha.source_label or source_label
                    if source_pha.instrument.upper() != "FXT" or (require_source and not bundle.obsid):
                        raise ValueError(f"FXT spectrum must have FXT identity and an observation ID: {source_pha.path}")
                    available_obsids.add(bundle.obsid)
                    if require_source and bundle.obsid and source_label is not None:
                        source_labels = source_labels_by_obsid.setdefault(bundle.obsid, set())
                        source_labels.add(source_label)
                        if len(source_labels) > 1:
                            raise ValueError(
                                f"Ambiguous FXT sources for {bundle.obsid}: {', '.join(sorted(source_labels))}; "
                                "select one source explicitly"
                            )
                source_label_by_scope[key] = source_label

        missing = obsids - available_obsids
        if missing:
            raise ValueError(f"No FXT source spectrum for requested observations: {sorted(missing)}")
        if require_source:
            if not available_obsids:
                choices = ", ".join(f"{bundle.obsid}/{bundle.module}" for bundle in catalog.bundles)
                raise ValueError(f"No FXT source spectrum for modules {modules}; candidates: {choices or 'none'}")
            unknown = set(self.input.intervals).union(self.input.nondetection_obsids) - available_obsids
            if unknown:
                raise ValueError(f"Requested FXT observations have no spectra: {sorted(unknown)}")
        if not source_label_by_scope:
            return catalog

        manifests = []
        for manifest, bundles in selected:
            files = [
                item for item in manifest.files
                if any(
                    (item.obsid or manifest.obsid) in (None, obsid)
                    and (item.module or item.detector or manifest.module) in (None, module)
                    and item.source_label in (None, source_label)
                    for (obsid, module), source_label in source_label_by_scope.items()
                )
            ]
            if bundles or files:
                manifests.append(replace(manifest, bundles=bundles, files=files))
        return replace(catalog, manifests=manifests)

    def _catalog_for_run(self) -> Catalog:
        if self._catalog is not None:
            return self._catalog
        return self._select_catalog(scan(self.input.resolved_root(), config=self.config))

    def _discover(self, outdir: Path, overwrite: bool, *, catalog: Catalog | None = None):
        obsids = set(self.input.obsids)
        if self.input.spectra:
            missing = obsids - {item.obsid for item in self.input.spectra}
            if missing:
                raise ValueError(f"No FXT spectrum for requested observations: {sorted(missing)}")
            spectra = [item for item in self.input.spectra if not obsids or item.obsid in obsids]
            bands = {_prepared_spectrum_key(s): self.fit_band for s in spectra}
            return regroup_for_fit(spectra, bands, outdir), []
        if catalog is None:
            catalog = self._catalog_for_run()
        prepared = prepare_spectra(
            catalog, outdir=outdir / "prepared", config=self.config,
            fit_energy_range_keV=self.fit_band, overwrite=overwrite,
        )
        source_labels_by_path = {
            bundle.source_pha.path: bundle.source_pha.source_label or bundle.source_label
            for bundle in catalog.bundles if bundle.source_pha is not None
        }
        for spectrum in prepared.spectra:
            spectrum.source_id = source_labels_by_path.get(spectrum.source_pha, spectrum.source_id)
        return prepared.spectra, catalog.manifests

    def _region_events(self, spectrum, manifests):
        key = f"{spectrum.obsid}:{spectrum.module}"
        candidates = [file for manifest in manifests for file in manifest.files
                      if file.obsid == spectrum.obsid and file.module == spectrum.module
                      and file.role == "cleaned_event" and file.source_label == spectrum.source_id]
        event = self.input.event_files.get(key)
        for role, regions in (("src", self.input.source_regions), ("bkg", self.input.background_regions)):
            if event is not None:
                if key not in regions:
                    raise ValueError(f"Missing explicit {role} region for {key}")
                yield role, Path(event), regions[key]
            else:
                files = [item.path for item in candidates if item.meta.get("region") == role]
                if len(files) != 1:
                    raise ValueError(f"Missing unambiguous {role} events for {key}; cannot re-extract")
                yield role, files[0], None

    def _automatic_intervals(self, spectra, manifests, t0):
        """Return time bins contained in common module/region GTIs."""
        event_paths = dict.fromkeys(path for spectrum in spectra
                                    for _, path, _ in self._region_events(spectrum, manifests))
        gtis = []
        for path in event_paths:
            with fits.open(path) as hdul:
                header = hdul[0].header.copy()
                header.update(hdul["EVENTS"].header)
                gti = hdul["GTI"]
                clock = inherit_time_header(header, gti.header)
                gti_offset = _time_offset(clock)
                if abs(gti_offset - _time_offset(header)) > 1e-7:
                    raise ValueError(f"FXT event and GTI TIMEZERO differ: {path}")
                offset = gti_offset - t0
                starts = np.asarray(gti.data["START"], dtype=float) + offset
                stops = np.asarray(gti.data["STOP"], dtype=float) + offset
            if not starts.size or not np.isfinite([starts, stops]).all() or np.any(stops <= starts):
                raise ValueError(f"Invalid region-event GTIs: {path}")
            gtis.append((starts, stops))
        common = intersect_gti(gtis)
        segments = []
        for start, stop in common:
            if self.input.segment_window_s is not None:
                low, high = self.input.segment_window_s
                start, stop = max(start, low), min(stop, high)
            if stop <= start:
                continue
            starts = np.arange(start, stop, self.input.segment_seconds)
            edges = np.r_[starts[starts < stop], stop]
            segments.extend(zip(edges[:-1], edges[1:], strict=True))
        if not segments:
            raise ValueError("No common source/background/module GTI within the FXT segmentation window")
        return segments, common, list(event_paths)

    def _subdivide(self, spectra, manifests, interval, outdir, overwrite, *, right_open=False):
        if not self.input.response_compatible:
            raise ValueError("Time re-extraction requires response_compatible=True after region/time calibration review")
        extracted = []
        for spectrum in spectra:
            key = f"{spectrum.obsid}:{spectrum.module}"
            roles = {}
            for role, event_path, region in self._region_events(spectrum, manifests):
                offset = _time_offset(_header(event_path))
                pfiles = outdir / spectrum.module / ".pfiles" / role
                pfiles.mkdir(parents=True, exist_ok=True)
                headas = self.xselect_env.get("HEADAS", os.environ.get("HEADAS"))
                env = {**os.environ,
                       "PFILES": f"{pfiles};{headas}/syspfiles" if headas else str(pfiles),
                       "HEADASNOQUERY": "1", "HEADASPROMPT": "/dev/null", **self.xselect_env}
                end = interval[1] - offset
                if right_open:
                    end = np.nextafter(end, -np.inf)
                with xselect_mdb_environment(env) as extraction_env:
                    result = extract_products_with_xselect(
                        event_path, outdir / spectrum.module, products=("spectrum",),
                        prefix=key.replace(":", "_"), role=role, region=region,
                        time_range=(interval[0] - offset, end), overwrite=overwrite,
                        env=extraction_env, timeout=self.config.execution.command_timeout_s,
                    )
                path = result.spectrum
                original = spectrum.source_pha if role == "src" else spectrum.background_pha
                with fits.open(path, mode="update") as hdul:
                    hdul[1].header["BACKSCAL"] = _header(original)["BACKSCAL"]
                roles[role] = DataFile(path, "source_pha" if role == "src" else "background_pha",
                                      "time_extraction", "EP", "FXT", spectrum.obsid, spectrum.module)
            bundle = SpectrumBundle(roles["src"], roles["bkg"],
                DataFile(Path(spectrum.arf), "arf", "supplied", "EP", "FXT"),
                DataFile(Path(spectrum.rmf), "rmf", "supplied", "EP", "FXT"), spectrum.module, spectrum.obsid)
            manifest = Manifest(outdir, "EP", "FXT", "explicit", bundles=[bundle])
            prepared = prepare_spectra(
                manifest, outdir=outdir / "prepared", config=self.config,
                fit_energy_range_keV=self.fit_band, overwrite=overwrite,
            )
            extracted.extend(prepared.spectra)
        return extracted

    def _upper_limit(self, observations, interval, outdir, nh):
        if self.ul_shape is None or "photon_index" not in self.ul_shape or "intrinsic_nh_1e22" not in self.ul_shape:
            raise ValueError("Non-detection requires explicit upper_limit_shape photon_index and intrinsic_nh_1e22")
        gamma, intrinsic = float(self.ul_shape["photon_index"]), float(self.ul_shape["intrinsic_nh_1e22"])
        if not np.isfinite(gamma) or not np.isfinite(intrinsic) or intrinsic < 0:
            raise ValueError("Upper-limit shape must be finite, with nonnegative additional NH")
        unit_flux = 1e-12
        model = CountTemplateModel(
            "fixed_absorbed_powerlaw", XspecCountPredictor(
                "tbabs*ztbabs*cflux*powerlaw",
                (nh, intrinsic, self.input.redshift, *self.flux_band, np.log10(unit_flux), gamma, 1.0),
                abundance=self.fit_options["abundance"], cross_section=self.fit_options["cross_section"],
            ), amplitude_unit="1e-12 erg cm^-2 s^-1 unabsorbed flux",
            flux_per_amplitude=unit_flux,
            metadata={"shape": self.ul_shape, "flux_band_keV": self.flux_band, "redshift": self.input.redshift},
        )
        config = copy.copy(self.config)
        config.upper_limit = replace(config.upper_limit, default_sigma=self.ul_sigma,
                                    upper_confidence_sigma=self.ul_sigma, result_modes=("observed_upper_bound",))
        return estimate_upper_limit(observations, model=model, instrument_config=config,
                                    interval=interval, energy_band=self.fit_band, output_dir=outdir)

    def _output_workspace(self) -> Path:
        output = self.input.resolved_output_root()
        if output.is_relative_to(self.input.resolved_root()):
            raise ValueError("FXT output must be outside the input product directory")
        return output

    @staticmethod
    def _catalog_spectra(catalog):
        return [
            {role: str(item.path.resolve()) for role in ("source_pha", "background_pha", "arf", "rmf", "rsp", "rsp2")
             if (item := getattr(bundle, role, None)) is not None}
            for bundle in sorted(catalog.bundles, key=lambda item: (item.obsid or "", item.module or ""))
        ] if catalog is not None else None

    def _validate_standard(self, standard, t0):
        """Check that the prepared observations match this request in physical time."""
        try:
            report = json.loads(Path(standard.products["report"]).read_text(encoding="utf-8"))
            before = report["input"]
        except (KeyError, OSError, ValueError) as exc:
            raise ValueError("FXT standard products require a readable fxt_products.json report") from exc
        if report.get("stage") != "standard_products":
            raise ValueError("Expected FXT standard products rather than an analysis result")
        # Reports predating spectral settings used full-grid grouping.
        saved_spectrum = report.get("spectrum")
        if saved_spectrum is None:
            saved_spectrum = jsonable(replace(FXT.default_spectrum, group_channel_range=None))
        if saved_spectrum != jsonable(self.config.spectrum):
            raise ValueError("FXT spectral settings changed; regenerate the standard products")
        if standard.count_band_keV != self.fit_band:
            raise ValueError("FXT fit band differs from the standard products; use matching fit_energy_range")
        requested = set(self.input.obsids)
        selected = {epoch["obsid"] for epoch in standard.epoch_results}
        if (requested and requested != selected) or set(self.input.nondetection_obsids) - selected:
            raise ValueError("FXT standard products do not match the requested observation IDs")
        current = jsonable(self.input)
        identity_fields = ("target_id", "ra_deg", "dec_deg", "spectra", "event_files", "source_regions",
                           "background_regions", "segment_seconds", "response_compatible", "pileup_reviewed")
        if (self.input.resolved_root() != Path(before["root"]).expanduser().resolve()
                or any(before[field] != current[field] for field in identity_fields)
                or (self._catalog is not None and report.get("catalog_spectra") != self._catalog_spectra(self._catalog))):
            raise ValueError("FXT standard products do not match the requested source or extraction settings")

        def physical_windows(settings, reference):
            intervals = {obsid: [(start + reference, stop + reference) for start, stop in segments]
                         for obsid, segments in settings["intervals"].items()}
            window = settings["segment_window_s"]
            return intervals, [] if window is None else [tuple(value + reference for value in window)]

        def same_windows(left, right):
            # Match the absolute tolerance used to align EP GTIs, independent of the MET scale.
            return len(left) == len(right) and np.allclose(left, right, rtol=0, atol=1e-7)

        old_intervals, old_window = physical_windows(before, standard.t0_ep_s)
        new_intervals, new_window = physical_windows(current, t0)
        if (old_intervals.keys() != new_intervals.keys() or not same_windows(old_window, new_window)
                or any(not same_windows(old, new_intervals[obsid]) for obsid, old in old_intervals.items())):
            raise ValueError("FXT extraction intervals changed in mission time; regenerate the standard products")

    def standard_products(self, *, overwrite: bool = False) -> FXTResult:
        """Write derived products outside the input tree; return per-epoch status.

        Source/background count curves remain separate by module and use
        seconds since the supplied UTC T0, or EP MET when it is absent.
        ``overwrite`` only applies to this explicitly selected output directory.
        """
        output = self._output_workspace()
        report = output / "fxt_products.json"
        if report.exists() and not overwrite:
            raise FileExistsError(f"Preserve existing results: {report}; select a new output directory")
        catalog = None if self.input.spectra else self._catalog_for_run()
        output.mkdir(parents=True, exist_ok=True)
        result = FXTResult(output, "missing_inputs", count_band_keV=self.fit_band)
        t0 = float(Time(self.input.trigger_time_utc, format="isot", scale="utc").ep) if self.input.trigger_time_utc else 0.0
        time_reference = "seconds_since_t0" if self.input.trigger_time_utc else "ep"
        result.t0_ep_s = t0
        spectra, manifests = self._discover(output, overwrite, catalog=catalog)
        by_obsid = {}
        for spectrum in spectra:
            if not spectrum.obsid or spectrum.module not in {"FXTA", "FXTB"}:
                raise ValueError("FXT spectra require an obsid and FXTA/FXTB module")
            group = by_obsid.setdefault(spectrum.obsid, [])
            if any(item.module == spectrum.module for item in group):
                raise ValueError(f"Duplicate FXT module for {spectrum.obsid}; select explicit inputs")
            group.append(spectrum)
        unknown = set(self.input.intervals).union(self.input.nondetection_obsids) - set(by_obsid)
        if unknown:
            raise ValueError(f"Requested FXT observations have no spectra: {sorted(unknown)}")
        for obsid, original in sorted(by_obsid.items()):
            intervals = self.input.intervals.get(obsid)
            automatic = intervals is None and self.input.segment_seconds is not None
            if automatic:
                try:
                    intervals, coverage, event_paths = self._automatic_intervals(original, manifests, t0)
                except (KeyError, OSError, ValueError) as exc:
                    failure = {"obsid": obsid, "segment": "timing", "status": "failed", "error": str(exc)}
                    result.epoch_results.append(failure)
                    result.warnings.append(f"{obsid}/timing: {exc}")
                    write_json(output / obsid / "timing.json", failure)
                    continue
                result.products[f"{obsid}:timing"] = str(write_json(output / obsid / "timing.json", {
                    "method": "fixed duration within common region GTIs",
                    "time_reference": time_reference, "t0_utc": self.input.trigger_time_utc,
                    "segment_seconds": self.input.segment_seconds, "common_gti_s": coverage,
                    "segments_s": intervals, "event_files": event_paths,
                }))
            segments = list(intervals) if intervals is not None else [None]
            if not segments:
                raise ValueError(f"Empty time intervals for {obsid}")
            for index, relative_interval in enumerate(segments):
                segment = f"seg{index:03d}" if relative_interval is not None else "epoch"
                epoch = {"obsid": obsid, "segment": segment, "status": "failed", "pileup_status":
                         "reviewed" if self.input.pileup_reviewed else "deferred", "warnings": []}
                destination = output / obsid / segment
                destination.mkdir(parents=True, exist_ok=True)
                result.epoch_results.append(epoch)
                try:
                    selected = original
                    if relative_interval is not None:
                        interval = tuple(float(value) + t0 for value in relative_interval)
                        if len(interval) != 2 or not np.all(np.isfinite(interval)) or interval[1] <= interval[0]:
                            raise ValueError("Time intervals must contain finite start < stop")
                        next_interval = segments[index + 1] if index + 1 < len(segments) else None
                        right_open = automatic and next_interval is not None and relative_interval[1] == next_interval[0]
                        selected = self._subdivide(original, manifests, interval, destination / "extracted",
                                                   overwrite, right_open=right_open)
                    if any(not spectrum.ready for spectrum in selected):
                        raise ValueError("Incomplete/failed prepared FXT spectrum: " + "; ".join(message for spectrum in selected for message in spectrum.diagnostics))
                    headers = [_header(spectrum.source_pha or spectrum.grouped_pha) for spectrum in selected]
                    bounds = []
                    for header in headers:
                        tstart = float(header["TSTART"])
                        offset = _time_offset(header)
                        bounds.append((tstart + offset, float(header["TSTOP"]) + offset))
                    # Both modules must cover the same epoch, not just contain
                    # the shorter interval somewhere inside the longer one.
                    overlap = min(b for a, b in bounds) - max(a for a, b in bounds)
                    if (not np.all(np.isfinite(bounds)) or any(b <= a for a, b in bounds)
                            or overlap <= 0 or overlap < 0.99 * max(b - a for a, b in bounds)):
                        raise ValueError("FXTA/B spectra do not share the same epoch coverage")
                    start, stop = min(a for a, b in bounds), max(b for a, b in bounds)
                    if len(selected) == 1:
                        epoch["warnings"].append("Only one FXT module is available")
                    else:
                        coverage = common_gti_coverage(
                            {s.module: s.grouped_pha for s in selected},
                            reference_utc=self.input.trigger_time_utc or Time(0, format="ep").utc.isot,
                            windows_s={s.module: (a - t0, b - t0) for s, (a, b) in zip(selected, bounds)},
                            tolerance_s=1e-6,
                        )
                        epoch["joint_gti"] = coverage
                        epoch["warnings"].extend(coverage["warnings"])
                    counts = [_count_observation(item, self.fit_band)[1] for item in selected]
                    for row in counts:
                        row.update(segment=segment, t_start=start - t0, t_stop=stop - t0,
                                   t_center=(start + stop) / 2 - t0, time_reference=time_reference,
                                   t0_utc=self.input.trigger_time_utc)
                        result.count_rows.append(row)
                        self._epoch_count_curve(row, destination, result, t0)
                    exposure = max(row["exposure_s"] for row in counts)
                    epoch.update(t_start=start - t0, t_stop=stop - t0, exposure_s=exposure,
                                 time_reference=time_reference, module_counts=list(counts),
                                 input_products=[_provenance(item) for item in selected],
                                 response_reuse_reviewed=self.input.response_compatible if relative_interval is not None else None)
                    epoch["spectra"] = selected
                    epoch["status"] = "completed"
                    result.warnings.extend(f"{obsid}/{segment}: {warning}" for warning in epoch["warnings"])
                    # Reuse only source/background LC bins with exactly matching identity.
                    if relative_interval is None:
                        for spectrum, count in zip(selected, counts):
                            self._count_curve(spectrum, count["alpha_rate"], manifests, destination, result, t0)
                except Exception as exc:
                    epoch["error"] = f"{type(exc).__name__}: {exc}"
                    result.warnings.append(f"{obsid}/{segment}: {epoch['error']}")
                write_json(destination / "products.json", epoch)
        completed = sum(epoch["status"] == "completed" for epoch in result.epoch_results)
        result.status = ("completed" if completed == len(result.epoch_results) else "partial") if completed else "failed"
        if not result.epoch_results:
            result.status = "missing_inputs"
        if not self.input.pileup_reviewed:
            result.warnings.append("Pile-up processing deferred for supplied L2/L3 products")
        result.products["report"] = str(report)
        write_json(report, {"result": result, "input": replace(self.input, root=self.input.resolved_root()),
                            "catalog_spectra": self._catalog_spectra(catalog), "environment": collect_runtime_environment(),
                            "fit_band_keV": self.fit_band, "flux_band_keV": self.flux_band,
                            "spectrum": self.config.spectrum, "stage": "standard_products"})
        return result

    def run(self, *, overwrite: bool = False, standard: FXTResult | None = None) -> FXTResult:
        """Fit prepared epoch products, preserving per-module backgrounds and responses."""
        output = self._output_workspace()
        report = output / "fxt_result.json"
        if report.exists() and not overwrite:
            raise FileExistsError(f"Preserve existing results: {report}; select a new output directory")
        t0 = float(Time(self.input.trigger_time_utc, scale="utc").ep) if self.input.trigger_time_utc else 0.0
        if standard is None:
            standard = self.standard_products(overwrite=overwrite)
        else:
            self._validate_standard(standard, t0)
        result = FXTResult(output, standard.status, products=dict(standard.products),
                           warnings=list(standard.warnings), count_band_keV=standard.count_band_keV)
        time_reference = "seconds_since_t0" if self.input.trigger_time_utc else "ep"
        result.t0_ep_s = t0
        result.count_rows = [
            {**row, **{key: row[key] + standard.t0_ep_s - t0 for key in ("t_start", "t_stop", "t_center")},
             "time_reference": time_reference, "t0_utc": self.input.trigger_time_utc}
            for row in standard.count_rows
        ]
        if any(row["t0_utc"] != self.input.trigger_time_utc for row in standard.count_rows):
            self._reanchor_count_plots(result, standard, t0)
        nh = self.galactic_nh
        if nh is None:
            nh_result = resolve_galactic_absorption(self.input.ra_deg, self.input.dec_deg,
                                                  cache_path=output / "galactic_absorption.json")
            nh = nh_result.tbabs_nh_1e22
        flux_points = []
        for product in standard.epoch_results:
            epoch = dict(product, warnings=list(product.get("warnings", [])))
            result.epoch_results.append(epoch)
            if epoch["status"] != "completed":
                continue
            selected = epoch.pop("spectra")
            obsid, segment = epoch["obsid"], epoch["segment"]
            destination = output / obsid / segment
            start = epoch["t_start"] + standard.t0_ep_s
            stop = epoch["t_stop"] + standard.t0_ep_s
            epoch.update(t_start=start - t0, t_stop=stop - t0, time_reference=time_reference,
                         module_counts=[row for row in result.count_rows
                                        if row["obsid"] == obsid and row["segment"] == segment])
            exposure = epoch["exposure_s"]
            try:
                row = {"instrument": "FXT", "obsid": obsid, "segment": segment,
                       "t_start": start - t0, "t_stop": stop - t0, "t_center": (start + stop) / 2 - t0,
                       "exposure_s": exposure, "time_reference": time_reference,
                       "t0_utc": self.input.trigger_time_utc, "flux_band_keV": self.flux_band,
                       "flux_frame": "observer", "flux_kind": "unabsorbed", "flux_unit": "erg cm^-2 s^-1",
                       "galactic_nh_1e22": nh, "redshift": self.input.redshift,
                       "pileup_status": epoch["pileup_status"]}
                if obsid in self.input.nondetection_obsids:
                    observations = [_count_observation(item, self.fit_band)[0] for item in selected]
                    upper = self._upper_limit(observations, (start, stop), destination / "upper_limit", nh)
                    limit = upper.observed_upper_bound
                    if limit is None or limit.flux_upper is None:
                        raise ValueError("Upper-limit engine returned no flux upper bound")
                    row.update(flux=limit.flux_upper, error_minus=None, error_plus=None,
                               is_upper_limit=True, confidence=limit.level.confidence,
                               model=upper.model_name, model_key="fixed_powerlaw", status="conditional_on_shape",
                               shape=self.ul_shape, construction=limit.construction)
                    epoch["upper_limit"] = upper.artifacts
                else:
                    joint = PreparedJointSpectrum(tuple(selected), obsid, tuple(item.module for item in selected))
                    comparison = fit_xray_models(
                        joint, outdir=destination / "fit", candidate_keys=self.candidates,
                        selection_metric=self.metric, galactic_nh_1e22=nh, redshift=self.input.redshift,
                        emin=self.fit_band[0], emax=self.fit_band[1], flux_band_keV=self.flux_band,
                        **self.fit_options,
                    )
                    fit = comparison.adopted_fit
                    flux = fit.get("flux_unabs")
                    if not flux or not np.isfinite(float(flux["erg_cm2_s"])):
                        raise ValueError("Adopted fit has no validated unabsorbed common-band flux")
                    row.update(flux=float(flux["erg_cm2_s"]), error_minus=flux.get("error_lo"),
                               error_plus=flux.get("error_hi"), is_upper_limit=False,
                               confidence=fit.get("xspec_settings", {}).get("profile_confidence"),
                               error_kind=fit.get("xspec_settings", {}).get("profile_error_kind"),
                               error_status=flux.get("error_status"),
                               shape_status=fit.get("shape_status", {}).get("status"),
                               model=fit.get("model"), model_key=comparison.adopted_key, status="spectral_fit")
                    if fit.get("model_family") in {"apec", "double_apec"}:
                        row["redshift"] = 0.0
                    epoch["comparison"] = comparison.to_dict()
                    epoch["warnings"].extend(comparison.warnings)
                    for model_key, candidate in epoch["comparison"].get("candidates", {}).items():
                        for i, path in enumerate(candidate.get("fit_products", {}).get("plots", [])):
                            result.products[f"{obsid}:{segment}:{model_key}:spectrum_plot_{i}"] = str(path)
                    if row["shape_status"] and row["shape_status"] != "constrained":
                        epoch["warnings"].append(f"Adopted spectral shape: {row['shape_status']}")
                result.warnings.extend(f"{obsid}/{segment}: {warning}" for warning in epoch["warnings"]
                                       if warning not in product.get("warnings", []))
                result.flux_rows.append(row)
                flux_points.append(self._flux_point(row))
            except Exception as exc:
                epoch.update(status="failed", error=f"{type(exc).__name__}: {exc}")
                result.warnings.append(f"{obsid}/{segment}: {epoch['error']}")
            write_json(destination / "epoch.json", epoch)
        self._save_flux_products(result, flux_points)
        if any(epoch["status"] != "completed" for epoch in result.epoch_results):
            result.status = "partial" if result.flux_rows else "failed"
        result.products["report"] = str(report)
        write_json(report, {"result": result, "input": self.input, "environment": collect_runtime_environment(),
                            "fit_band_keV": self.fit_band, "flux_band_keV": self.flux_band,
                            "candidate_keys": self.candidates, "galactic_nh_1e22": nh})
        return result

    def _flux_point(self, row):
        upper = row["is_upper_limit"]
        return FluxPoint(
            f"{row['obsid']}_{row['segment']}", row["t_start"], row["t_stop"], row["t_center"],
            (row["t_stop"] - row["t_start"]) / 2, row["flux"], row["error_minus"], row["error_plus"],
            *self.flux_band, "upper_limit" if upper else "spectral_fit", not upper,
            model=row["model"], model_key=row["model_key"], model_expression=row["model"],
        )

    def _save_flux_products(self, result, flux_points):
        if not flux_points:
            return
        output = result.workspace
        products = save_flux_curve(
            FluxCurveResult(tuple(flux_points)), output / "flux_curve",
            formats=self.curve_plot_formats,
            title=f"{self.input.target_name} — FXT",
            xlabel="Time since T0 [s]" if self.input.trigger_time_utc else "EP mission time [s]",
            ylabel=(f"Unabsorbed {self.flux_band[0]:g}–{self.flux_band[1]:g} keV flux\n"
                    "[erg cm$^{-2}$ s$^{-1}$]"),
            xlog=all(row["t_start"] > 0 for row in result.flux_rows),
            upper_limits=True, single_panel_without_quicklook=True,
        )
        result.products.update({
            f"flux_plot_{key[5:]}" if key.startswith("plot_") else key: str(path)
            for key, path in products.items()
        })
        # Common TA fields are preserved without Flattening tuple/list metadata.
        write_json(output / "flux_rows.json", result.flux_rows)
        result.products["flux_rows"] = str(output / "flux_rows.json")
        Table(rows=[{key: value for key, value in row.items() if key != "shape"}
                    for row in result.flux_rows]).write(output / "flux_rows.ecsv", overwrite=True)
        result.products["flux_table"] = str(output / "flux_rows.ecsv")

    def _count_curve(self, spectrum, alpha_rate, manifests, destination, result, t0):
        files = [file for manifest in manifests for file in manifest.files
                 if file.obsid == spectrum.obsid and file.module == spectrum.module
                 and file.source_id == spectrum.source_id]
        source = [file for file in files if file.role == "source_lightcurve"]
        background = [file for file in files if file.role == "background_lightcurve"]
        pairs = [(a, b) for a in source for b in background
                 if a.meta.get("binsize") == b.meta.get("binsize") and a.meta.get("version") == b.meta.get("version")]
        if not pairs:
            result.warnings.append(f"{spectrum.obsid}/{spectrum.module}: no matching count LC; per-epoch counts retained")
            return
        # Choose finest existing bins without mixing detector/version products.
        def width(pair):
            return float(_header(pair[0].path).get("TIMEDEL", np.inf))
        source, background = min(pairs, key=width)
        try:
            offset = _time_offset(_header(source.path))
            if abs(offset - _time_offset(_header(background.path))) > 1e-7:
                raise ValueError("Source/background LC TIMEZERO differs")
            curve = build_net_lightcurve(source.path, background.path, alpha=alpha_rate)
            base = destination / f"{spectrum.module}_count_curve"
            saved = save_net_lightcurve(curve, base)
            plots = plot_net_lightcurve(curve, base, title=f"{spectrum.obsid} {spectrum.module}",
                                       timezero=t0 if self.input.trigger_time_utc else None,
                                       timezero_obj=Time(self.input.trigger_time_utc, format="isot", scale="utc") if self.input.trigger_time_utc else None,
                                       formats=self.curve_plot_formats)
            for key, path in saved.items():
                result.products[f"{spectrum.obsid}:{spectrum.module}:count_{key}"] = str(path)
            for path in plots:
                result.products[f"{spectrum.obsid}:{spectrum.module}:count_{path.suffix[1:]}"] = str(path)
        except Exception as exc:
            result.warnings.append(f"{spectrum.obsid}/{spectrum.module}: count LC unavailable: {exc}")

    def _reanchor_count_plots(self, result, standard, t0):
        """Render the requested clock from the original MET curves without re-extraction."""
        for key, path in standard.products.items():
            if not key.endswith((":count_net_ecsv", ":epoch_count_net_ecsv")):
                continue
            path = Path(path)
            obsid, module = key.split(":")[0], key.split(":")[-2]
            count_key = key.removesuffix("_net_ecsv")
            epoch = key.endswith(":epoch_count_net_ecsv")
            prefix = f"{count_key}_plot_" if epoch else f"{count_key}_"
            title = f"{obsid} {module}" + (" observation bin" if epoch else "")
            base = result.workspace / "count_plots" / path.relative_to(standard.workspace).with_suffix("")
            for old in tuple(result.products):
                if old.startswith(prefix) and not old.startswith(f"{count_key}_net_"):
                    result.products.pop(old)
            for plot in plot_net_lightcurve(
                load_net_lightcurve(path), base, title=title, formats=self.curve_plot_formats,
                timezero=t0 if self.input.trigger_time_utc else None,
                timezero_obj=Time(self.input.trigger_time_utc, scale="utc") if self.input.trigger_time_utc else None,
            ):
                result.products[f"{prefix}{plot.suffix[1:]}"] = str(plot)

    def _epoch_count_curve(self, row, destination, result, t0):
        """An observation-bin count LC is available even when no L3 LC exists."""
        width = row["t_stop"] - row["t_start"]
        source_exposure, background_exposure = row["exposure_s"], row["background_exposure_s"]
        curve = NetLightcurve(
            np.asarray([row["t_center"] + t0]), np.asarray([width]),
            np.asarray([source_exposure / width]), np.asarray([row["n_on"] / source_exposure]),
            np.asarray([np.sqrt(row["n_on"]) / source_exposure]),
            np.asarray([row["n_off"] / background_exposure]),
            np.asarray([np.sqrt(row["n_off"]) / background_exposure]),
            np.asarray([row["net_rate"]]), np.asarray([row["net_rate_error"]]), row["alpha_rate"], 0.0,
        )
        base = destination / f"{row['module']}_epoch_count_curve"
        products = save_net_lightcurve(curve, base)
        for path in plot_net_lightcurve(curve, base, title=f"{row['obsid']} {row['module']} observation bin",
                                       timezero=t0 if self.input.trigger_time_utc else None,
                                       formats=self.curve_plot_formats):
            products[f"plot_{path.suffix[1:]}"] = path
        for key, path in products.items():
            result.products[f"{row['obsid']}:{row['segment']}:{row['module']}:epoch_count_{key}"] = str(path)
