"""Small Python interface over the versioned, single-event pipeline."""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from typing import Mapping

import astropy.units as u
from astropy.coordinates import SkyCoord

from .alert import read_notice
from .archive import load_product
from .gracedb import normalize_superevent_id
from .instruments import INSTRUMENTS, select_instruments
from .models import GWRunResult, SkyFootprint
from .pipeline import GWConfig, GWPipeline, GWPipelineInput
from .public_data import GW_NAME, CatalogEvent
from .report import coverage_summary
from .skymap import credible_region, load_skymap
from .strain import CBC_FLAGS, StrainData


@dataclass(frozen=True)
class InstrumentView:
    """One instrument at the requested UTC epoch. Directions are ICRS.

    Probability is the fraction of the GW posterior within the final footprint.
    Missing geometry yields None. Pointings may be available without an orbit.
    A forecast or geometric model never certifies live exposure.
    """

    status: str
    probability: float | None
    footprint: SkyFootprint | None
    pointings: Mapping[str, SkyCoord]
    in_saa: bool | None = None
    saa_basis: str = "unknown"


class GW:
    """Read or update one superevent, local notice or time-tagged FITS map.

    Pass one of event (GraceDB ID/URL or GWTC name), notice (JSON path), or skymap
    (path or URL with time). Construction performs no downloads. Use
    update() to query instruments and write a report, or load() to read an archive.
    Optional input paths follow GWPipelineInput. A populated ep_cache or
    ep_archive supplies WXT telemetry. Add ep_caldb for the CMOS fields.
    A local edge CSV optionally supplies the EP reference for the archived map.
    An explicit ep_plan selects auto unless ep is given. For offline SVOM supply SOQT and TLE
    JSON paths or decoded dictionaries. Offline event IDs need a cached revision.
    """

    def __init__(
        self, event=None, *, notice=None, skymap=None, time=None, output="results",
        notice_version=None, offline=False, allow_proxy_dns=False, layers=None,
        gbm_cache=None, gbm_mode="auto", gbm_detectors=False, ep_caldb=None, ep_archive=None,
        ep_cache=None, ep_index=None, ep_obs_id=None, ep=None, ep_plan=None, edge=None,
        svom_afst=None, svom_tle=None, svom_iers=None, svom_alignment="nominal",
        formats=("png",), config: GWConfig | None = None,
    ):
        if sum(value is not None for value in (event, notice, skymap)) != 1:
            raise ValueError("supply one event ID, notice or skymap")
        if skymap is not None and time is None:
            raise ValueError("a FITS input requires time")
        if isinstance(formats, str):
            formats = (formats,)
        if ep is None:
            ep = "auto" if ep_plan is not None else "observed"
        output = Path(output).expanduser().resolve()
        self._input = GWPipelineInput(
            target_id=str(event or "local"), root=output, output_root=output,
            event=event, notice=notice, skymap=skymap, time=time,
            notice_version=notice_version, offline=offline, allow_proxy_dns=allow_proxy_dns,
            layers=layers, gbm_cache=gbm_cache or output / "gbm-cache", gbm_mode=gbm_mode,
            gbm_detectors=gbm_detectors,
            ep_caldb=ep_caldb, ep_archive=ep_archive, ep_cache=ep_cache, ep_index=ep_index, ep=ep, ep_plan=ep_plan,
            ep_obs_id=ep_obs_id, edge=edge, svom_afst=svom_afst, svom_tle=svom_tle,
            svom_iers=svom_iers, svom_alignment=svom_alignment, formats=tuple(formats),
        )
        self.config = config or GWConfig()
        self._requested = self.instruments = INSTRUMENTS
        self._result = None
        self._sky = None
        self._views = {}
        self._catalog = None

    def _identity(self):
        if self._result is not None:
            if self.event.status == "retracted":
                raise ValueError("retracted event")
            return self.event.superevent_id, self.event.event_time
        if self._input.notice:
            event, _ = read_notice(self._input.notice)
            if event.status == "retracted":
                raise ValueError("retracted event")
            return event.superevent_id, event.event_time
        event = self._input.event
        if event and not GW_NAME.fullmatch(str(event)):
            event = normalize_superevent_id(event)
        return event or "local", self._input.time

    @property
    def catalog(self) -> CatalogEvent:
        """Resolve the GWTC release on first access, never as part of a GraceDB alert."""
        if self._catalog is None:
            key, time = self._identity()
            self._catalog = CatalogEvent(str(key), self._input.output_root, time=time,
                                         offline=self._input.offline, allow_proxy_dns=self._input.allow_proxy_dns)
        return self._catalog

    def strain(self, window=(-128, 128) * u.s, *, paths=None, detectors=None, flags=CBC_FLAGS):
        """Read local GWOSC HDF5 files or fetch run data on demand. Return StrainData.

        Supply paths={detector: path or sequence} for local data and a time-tagged
        GW object to avoid all network access. Window offsets are relative to T0.
        """
        name, time = self._identity()
        if isinstance(detectors, str):
            detectors = (detectors,)
        if paths is None:
            names = self.catalog.info["detectors"] if detectors is None else detectors
            paths = self.catalog.strain_files(window, names)
            time = self.catalog.time
        elif detectors is not None:
            paths = {k: paths[k] for k in detectors}
        if time is None:
            time = self.catalog.time
        return StrainData.read(time, paths, window, flags=flags, name=str(name))

    def posterior(self, path=None, *, label=None):
        """Read a local PESummary file or fetch the linked Zenodo file on demand.

        Defaults to a single IMRPhenomXPHM draw family for coherent BBH replay.
        Use label="preferred" for the GWOSC catalog summary, including mixed runs.
        """
        from .posterior import read_posterior

        _, time = self._identity()
        if path is None:
            path, preferred = self.catalog.posterior_path()
            time = self.catalog.time
            if label == "preferred":
                label = preferred
        elif label == "preferred":
            raise ValueError("select an explicit label for a local file")
        posterior = read_posterior(path, label=label)
        if time is not None and "geocent_time" in posterior.samples.dtype.names:
            import numpy as np
            from jinwu.time import scalar_time

            if not abs(np.median(posterior.samples["geocent_time"]) - scalar_time(time).gps) < 1:
                raise ValueError("posterior time disagrees with GWTC event")
        return posterior

    def catalog_skymap(self, *, label=None):
        """Return the official FITS path for this event, defaulting to the GWOSC preferred analysis."""
        return self.catalog.skymap_path(label)[0]

    def update(self, instruments=None, *, at=None, ep=None, gbm_detectors=None) -> GWRunResult:
        """Refresh sources at T0 or at a specified UTC/GPS instant, then return this attempt.

        The default is all four instruments, or the previous selection on this
        object. An empty selection resolves only the GW alert. Check changed
        and current_run_id before announcing a new product. Repeating a failed
        lookup never promotes an older or less complete run for this revision.
        """
        names = self._requested if instruments is None else select_instruments(instruments)
        job = replace(self._input, instruments=names, at=at, ep=self._input.ep if ep is None else ep,
                      gbm_detectors=self._input.gbm_detectors if gbm_detectors is None else gbm_detectors)
        pipeline = GWPipeline(job, config=self.config)
        result = pipeline.run(resume=True, skip_older=True)
        self._requested = names
        self._accept(result, None if result.reused else pipeline.skymap)
        return result

    def load(self, run_id: str | None = None) -> GWRunResult:
        """Read the current or a specific archived product, including withdrawn notices.

        Use GW(event_id, output=...).load() for an existing event directory.
        This verifies checksums and reads local files only. No data query,
        plotting or publication occurs. A historical run never becomes current.
        """
        if self._input.event:
            name = str(self._input.event)
            sid = name if GW_NAME.fullmatch(name) else normalize_superevent_id(name)
        elif self._input.notice:
            sid = read_notice(self._input.notice)[0].superevent_id
        else:
            sid = "local"
        result = load_product(self._input.output_root / sid, run_id)
        self._accept(result, None)
        return result

    def _accept(self, result, sky):
        archived = result.provenance.get("settings", {}).get("instruments")
        self.instruments = tuple(archived) if archived is not None else tuple(
            key for key in INSTRUMENTS if key in result.probabilities
        )
        if self._result is None or self._result.run_id != result.run_id:
            self._sky = sky
        self._result = result
        self._catalog = None
        self._views.clear()

    @property
    def result(self) -> GWRunResult:
        """Last completed attempt, including its publication and reuse flags."""
        if self._result is None:
            raise RuntimeError("call update() first")
        return self._result

    @property
    def event(self):
        """Resolved LVK event, including the original trigger time."""
        return self.result.event

    @property
    def skymap(self):
        """The resolved probability map, or None after withdrawal."""
        if self._sky is None and self.result.skymap_source is not None:
            self._sky = load_skymap(self.result.skymap_source)
        return self._sky

    def credible_region(self, level=0.9):
        """Return the highest-density credible MOC at a probability in (0, 1]."""
        return None if self.skymap is None else credible_region(self.skymap, level)

    def coverage(self, *instruments) -> float | None:
        """Posterior in the intersection of the named fields, or None if any is unknown.

        With no names use the full selection. A zero probability remains zero.
        GRM and ECLAIRs use a model, GBM may use a forecast. Check instrument status.
        """
        return self.result.probabilities.get("_and_".join(self._selection(instruments)))

    def reweight(self, skymap):
        """Integrate a new normalized SkyMap or local FITS over the verified, fixed MOCs.

        Return the same probability keys as result.probabilities without changing
        the current product or recomputing geometry. Missing regions stay None.
        """
        from mocpy import MOC
        from .skymap import probability_in_footprint

        if self.event.status != "active":
            raise ValueError("no active coverage to reweight")
        if isinstance(skymap, (str, Path)):
            skymap = load_skymap(Path(skymap))
        if not abs(skymap.total_probability - 1) < 1e-8:
            raise ValueError("expected a normalized probability map")
        root = Path(self.result.output_paths["coverage_json"]).parent
        integrals = {}
        probabilities = {}
        for name, value in self.result.probabilities.items():
            if value is None:
                probabilities[name] = None
                continue
            path = root / self.result.provenance["masks"][name]
            if path not in integrals:
                integrals[path] = probability_in_footprint(skymap, MOC.from_fits(path))
            probabilities[name] = integrals[path]
        return probabilities

    def _selection(self, instruments):
        names = select_instruments(instruments or self.instruments)
        if not names or not set(names).issubset(self.instruments):
            raise ValueError("select at least one instrument included in update()")
        return names

    def area(self, *instruments) -> u.Quantity | None:
        """Geometric intersection area in square degrees, even for zero posterior mass."""
        names = self._selection(instruments)
        value = self.result.area_deg2.get("_and_".join(names))
        return value * u.deg**2 if value is not None else None

    def _view(self, name):
        if name not in self._views:
            view = self._instrument_view(name)
            status = self.saa.get(name, {})
            self._views[name] = replace(view, in_saa=status.get("in_saa"), saa_basis=status.get("basis", "unknown"))
        return self._views[name]

    def _instrument_view(self, name):
        result = self.result
        if name not in self.instruments:
            return InstrumentView("not_requested", None, None, {})
        if result.event.status == "retracted":
            return InstrumentView("not_run", None, None, {})
        p = self.coverage(name)
        if name == "GBM":
            c = result.coverages[0]
            centers = {k: SkyCoord(*v, unit=u.deg) for k, v in c.metadata.get("detector_centers", {}).items()}
            return InstrumentView(c.status, p, c.footprint, centers)
        if name == "WXT":
            fields = [c.footprint for c in result.coverages[1:]
                      if c.status == "provided" and c.footprint.instrument.upper() == name]
            centers = {f.name: f.center for f in fields if f.center is not None}
            source = fields[0].source if fields else None
            status = "observed" if result.provenance.get("ep", {}).get("status") == "observed" else "provided"
        else:
            info = result.provenance.get("svom", {})
            degrees = info.get("grm_axes_deg", {}) if name == "GRM" else (
                {"SVOM": info["boresight_deg"]} if "boresight_deg" in info else {}
            )
            centers = {k: SkyCoord(*v, unit=u.deg) for k, v in degrees.items()}
            source = info.get("afst_source")
            status = "modeled"
        if p is None:
            return InstrumentView("unknown", None, None, centers)
        from mocpy import MOC
        path = Path(result.output_paths["coverage_json"]).parent / result.provenance["masks"][name]
        region = SkyFootprint(
            name, MOC.from_fits(path), kind="display_only" if status == "modeled" else "wxt_geometry",
            source=source, valid_at=result.provenance["display_time_utc"],
            metadata={"instrument": name, "status": status},
        )
        return InstrumentView(status, p, region, centers)

    @property
    def gbm(self):
        """Fermi status, visible detector union and NaI/BGO axes."""
        return self._view("GBM")

    @property
    def wxt(self):
        """WXT union and individual CMOS pointings."""
        return self._view("WXT")

    @property
    def grm(self):
        """GRM three-axis model, after estimated SVOM Earth occultation."""
        return self._view("GRM")

    @property
    def eclairs(self):
        """ECLAIRs boresight and visible geometric aperture."""
        return self._view("ECLAIRs")

    @property
    def saa(self):
        """SAA flags, source and geographic position per requested instrument."""
        from .earth import saa_status

        return saa_status(self.result)

    def earthmap(self, *, figsize=None, edge=None):
        """Return the offline figure and axis, optionally overlaying a local EP edge CSV."""
        from .earth import plot_earthmap

        return plot_earthmap(self.result, figsize=figsize, edge=edge)

    def plot(self, *, gbm_detectors=None, output=None, ep=None, at=None) -> Path | None:
        """Return the saved sky plot, or None for a retraction.

        Explicit ep="observed", "planned" or "auto" requests an update with WXT at T0.
        A supplied at (UTC/GPS) also triggers an update. With only display
        options, render a PNG offline from the current result. Pass True for all GBM
        axes, "NaI", "BGO", individual names, or False to hide them. By default
        the file is written under <event>/plots/<run_id>/ outside the archive.
        """
        if ep is not None or at is not None:
            if self._result is not None and self.event.status == "retracted":
                return None
            instruments = self.instruments
            if ep is not None and "WXT" not in instruments:
                instruments = (*instruments, "WXT")
            self.update(instruments, at=at, ep=ep, gbm_detectors=gbm_detectors)
            gbm_detectors = None
        paths = self.result.output_paths
        plot = paths.get("allsky_png") or paths.get("allsky_pdf")
        if not plot or (gbm_detectors is None and output is None):
            return Path(plot) if plot else None
        from astropy.utils import iers
        from jinwu.fermi.detectors import gbm_detector_names
        from .plot import _report_overlays, plot_allsky

        if gbm_detectors is None:
            gbm_detectors = self.result.provenance["settings"].get("gbm_detectors", False)
        names = gbm_detector_names(gbm_detectors)
        runs = Path(plot).parent.parent
        if output is None:
            suffix = "_gbm_" + "_".join(names) if names else ""
            output = runs.parent / "plots" / self.result.run_id / f"sky_map{suffix}.png"
        path = Path(output).expanduser()
        if path.suffix and path.suffix.lower() != ".png":
            raise ValueError("expected a PNG output path")
        path = path.with_suffix(".png").resolve()
        if path.is_relative_to(runs.resolve()):
            raise ValueError("choose an output outside the run archive")
        with iers.conf.set_temp("auto_download", False):
            plot_allsky(self.skymap, output=path, gbm_detectors=names, formats=("png",),
                        **_report_overlays(self.result))
        return path

    def summary(self) -> str:
        """Return a Markdown summary with the requested geometric intersection."""
        return coverage_summary(self.result, self.instruments)
