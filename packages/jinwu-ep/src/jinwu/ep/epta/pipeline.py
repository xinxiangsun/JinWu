"""Public source configuration and prepared-observation entry for EP.

Workflow reference: EPTools EPTA (Copyright (c) 2024 LAujust, MIT).
https://github.com/LAujust/EPTools/blob/1a2b6c0fa29da6f843767428c98214a950e4fcfb/EPTools/ta.py#L99
Attribution and license are included in ``NOTICE`` and ``LICENSE-EPTools.txt``.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal, Mapping, Sequence

from jinwu.instruments.config import FXT, InstrumentConfig
from jinwu.ogip.channels import ChannelRule

from ..remote_config import RemoteConfigInput
from ..pipeline import EPInput, EPProducts
from ..daily_common import observation_spectrum, target_config
from .prepared import (
    TA_FLUX_BAND_KEV as TA_FLUX_BAND_KEV, PreparedTA, TAInput, TAResult, combine_ta_flux_rows, save_ta_flux_curve,
)
from ..wxt import WXTPointingPipeline

__all__ = ["TAInput", "TApipeline", "TAPipeline", "TAResult", "WXTEventInput", "combine_ta_flux_rows", "save_ta_flux_curve"]


@dataclass(frozen=True, kw_only=True)
class WXTEventInput:
    """Region-filtered WXT events and their reference spectra and responses.

    Intervals are start/stop seconds in EP MET or relative to the target UTC
    trigger. Set response_compatible after confirming that the supplied
    response can be reused for the selected regions and intervals.
    """

    source_event: str | Path
    background_event: str | Path
    source_pha: str | Path
    background_pha: str | Path
    rmf: str | Path
    arf: str | Path
    intervals: Mapping[str, tuple[float, float]] | Sequence[tuple[float, float]]
    response_compatible: bool
    time_basis: Literal["met", "trigger"] = "met"
    energy_band_keV: tuple[float, float] | None = None
    bin_seconds: float | None = None
    group_min: int | None = None
    nh_1e22: float | None = None
    channel_rule: ChannelRule | None = None
    flux_band_keV: tuple[float, float] | None = None


class TApipeline(PreparedTA):
    """Analyze one target from a JSON or TOML file, a mapping, or prepared inputs.

    Source configurations use ICRS coordinates in degrees, optional UTC T0
    and redshift, WXT/FXT observations, and independent spectral and temporal
    fit settings. Paths are relative to the configuration directory, or to the current
    directory for a mapping. The output argument overrides the configured directory.

    Prepared TAInput objects use the instrument constructor options and return
    a TAResult. Source configurations return the observation report with
    product paths, fit results, and pending review or acquisition state.
    Access native WXT pointing review handles through wxt_pipelines.
    """

    @classmethod
    def for_target(
        cls, *, name: str, ra_deg: float, dec_deg: float, output: str | Path,
        trigger_time_utc: str | None = None, redshift: float | None = None,
        wxt_obsids: str | Sequence[str] = (), fxt_obsids: str | Sequence[str] = (),
        data_root: str | Path | None = None, wxt_data_root: str | Path | None = None,
        fxt_data_root: str | Path | None = None, wxt_cmos: str | int | Sequence[str | int] | None = None,
        wxt_job_id: str | None = None, fxt_job_id: str | None = None,
        galactic_nh_1e22: float | None = None, group_min: int | None = None,
        wxt_spectrum: Mapping[str, Any] | None = None, fxt_spectrum: Mapping[str, Any] | None = None,
        flux_bin_seconds: float | None = None, spectral_models: str | Sequence[str] | None = None,
        reference_model: str | None = None, selection_metric: str = "aic",
        lightcurve_model: str | None = None, observable: Literal["flux", "count_rate"] | None = None,
        time_min_s: float | None = None, time_max_s: float | None = None,
        lightcurve_band_keV: tuple[float, float] | None = None, joint_flux_fit: bool = False,
        wxt_events: WXTEventInput | None = None, fxt_segment_seconds: float | None = None,
        fxt_segment_window_s: tuple[float, float] | None = None,
        fxt_response_compatible: bool | None = None,
        fxt_candidate_keys: Sequence[str] | None = None,
        sky: Mapping[str, Any] | None = None,
        optical=(),
        redshift_source: str | None = None,
        correct_galactic_extinction: bool = False,
    ) -> TApipeline:
        """Build a WXT/FXT analysis directly from named Python arguments.

        IDs are quoted 11-digit strings. Coordinates are ICRS degrees, T0
        is UTC, Galactic NH is in 10^22 cm^-2, and light-curve windows are
        in observer seconds. Relative paths use the current directory.
        Control local or remote acquisition through :meth:`run`.
        """
        config = target_config(
            name=name, ra_deg=ra_deg, dec_deg=dec_deg, trigger_time_utc=trigger_time_utc, redshift=redshift,
            wxt_obsids=wxt_obsids, fxt_obsids=fxt_obsids, wxt_cmos=wxt_cmos,
            data_root=data_root, wxt_data_root=wxt_data_root, fxt_data_root=fxt_data_root,
            wxt_job_id=wxt_job_id, fxt_job_id=fxt_job_id, galactic_nh_1e22=galactic_nh_1e22,
            group_min=group_min, wxt_spectrum=wxt_spectrum, fxt_spectrum=fxt_spectrum,
            flux_bin_seconds=flux_bin_seconds, spectral_models=spectral_models,
            reference_model=reference_model, selection_metric=selection_metric,
            lightcurve_model=lightcurve_model, observable=observable, time_min_s=time_min_s,
            time_max_s=time_max_s, lightcurve_band_keV=lightcurve_band_keV,
        )
        transient = {}
        if joint_flux_fit:
            transient["joint_flux_fit"] = joint_flux_fit
        fxt = {key: value for key, value in (
            ("segment_seconds", fxt_segment_seconds), ("segment_window_s", fxt_segment_window_s),
            ("response_compatible", fxt_response_compatible),
        ) if value is not None}
        if fxt:
            transient["fxt"] = fxt
        if sky is not None:
            config["sky"] = dict(sky)
        config["transient"] = transient
        if optical:
            from jinwu.photometry import OpticalObservation

            if isinstance(optical, OpticalObservation):
                optical = [optical]
            config["_optical"] = [item.to_record() for item in optical]
        if redshift_source is not None:
            config["target"]["redshift_source"] = redshift_source
        if type(correct_galactic_extinction) is not bool:
            raise TypeError("correct_galactic_extinction must be a boolean")
        if correct_galactic_extinction:
            config["_correct_galactic_extinction"] = True
        if wxt_events is not None:
            config["wxt_events"] = {key: value for key, value in asdict(wxt_events).items() if value is not None}
        if fxt_candidate_keys is not None:
            config["fxt_options"] = {"candidate_keys": list(fxt_candidate_keys)}
        pipeline = cls(config, output=output)
        pipeline._enable_timeline(output)
        return pipeline

    def __init__(
        self,
        input_data: EPInput | EPProducts | Mapping[str, Any] | str | Path,
        *,
        output: str | Path | None = None,
        wxt_config: InstrumentConfig | None = None,
        fxt_options: Mapping[str, Any] | None = None,
        wxt_options: Mapping[str, Any] | None = None,
        flux_plot_formats: Sequence[str] | None = None,
        sky: Mapping[str, Any] | None = None,
    ):
        standard = input_data if isinstance(input_data, EPProducts) else None
        if standard is not None:
            if standard.pending:
                raise ValueError("Resolve pending EP observations before passing products to TA")
            input_data = standard.input
            if standard.larry:
                config = {"target": {"name": input_data.target_id, "ra_deg": input_data.ra_deg,
                                     "dec_deg": input_data.dec_deg}, "transient": {},
                          "observation": dict(standard.observation)}
                for key in ("redshift", "trigger_time_utc"):
                    if (value := getattr(input_data, key)) is not None:
                        config["target"][key] = value
                input_data = config
                output = output or Path(standard.input.output_root) / "ta_analysis"
        if isinstance(input_data, EPInput):
            super().__init__(
                input_data, output=output, wxt_config=wxt_config, fxt_options=fxt_options,
                wxt_options=wxt_options, flux_plot_formats=flux_plot_formats,
            )
            if standard is not None:
                if wxt_config is None:
                    self.wxt_config.spectrum = observation_spectrum(standard.observation, self.wxt_config)
                if "config" not in self.fxt_options:
                    self.fxt_options["config"] = FXT(spectrum=observation_spectrum(standard.observation, FXT()))
            self.standard = standard
            if sky is not None:
                self.sky = dict(sky)
            return
        if any(option is not None for option in (wxt_config, fxt_options, wxt_options, flux_plot_formats)):
            raise TypeError("Instrument constructor options require TAInput; use the source configuration")
        if sky is not None:
            if not isinstance(input_data, Mapping):
                raise TypeError("Place sky options in the configuration file")
            input_data = {**input_data, "sky": dict(sky)}
        self.input = input_data
        self.standard = standard
        self._configured_output = output
        self.wxt_pipelines: dict[int, WXTPointingPipeline] = {}

    def _enable_timeline(self, output):
        from .timeline import DutyTimeline

        self._timeline = DutyTimeline(self, output)

    @classmethod
    def open(cls, workdir: str | Path) -> TApipeline:
        """Open a target previously started with :meth:`for_target`."""
        from .timeline import DutyTimeline

        root = Path(workdir).expanduser().resolve()
        state = DutyTimeline(None, root).read()
        pipeline = cls(state["revisions"][0]["config"], output=root)
        pipeline._enable_timeline(root)
        return pipeline

    def update(self, **changes):
        """Run a new revision from FXT IDs, optical measurements, positions or redshift.

        Use ``fxt_obsids`` with ``fxt_data_root`` or ``fxt_job_id``,
        ``optical`` with one or more OpticalObservation objects, and
        ``counterpart`` (SkyCoord) with ``counterpart_source``.
        ``localizations`` replaces the sky circles. ``sky`` updates top-level
        sky options, e.g. ``sky={"mode": "counterpart", "lightcurves": True}``.
        Set ``sky["online"]=True`` to query surveys during a local update.
        ``extraction_position``
        explicitly changes the X-ray center. A ``redshift`` update requires
        ``redshift_source``. Set ``correct_galactic_extinction=True`` to
        apply documented optical extinctions. Measurements without a known
        counterpart remain visible as unassigned. Set ``force_revision=True``
        to apply a previously recorded update again as a new revision.
        """
        if not hasattr(self, "_timeline"):
            raise ValueError("Start a duty timeline with TApipeline.for_target()")
        return self._timeline.update(**changes)

    def history(self):
        """Read revision times, changes and statuses in arrival order."""
        return self._timeline.history()

    @property
    def latest(self):
        """Return the most recent completed revision, or None."""
        return self._timeline.latest

    def run(
        self,
        *,
        overwrite: bool = False,
        resume: bool = False,
        cloud: bool | None = None,
        submit_missing: bool | None = None,
        wait: bool = True,
        ssh_password: bool = False,
        remote_config: RemoteConfigInput | None = None,
    ) -> TAResult | dict[str, Any]:
        """Run analysis. Set cloud=True to submit missing observations via eptools.

        Set cloud=False to use only local products, including verified downloads.
        The observation.cloud setting applies when no Python override is given.
        Pass a RemoteConfig, mapping, or JSON path in remote_config.
        """
        if isinstance(self.input, EPInput):
            if cloud or submit_missing or not wait or ssh_password or remote_config is not None:
                raise ValueError("Remote acquisition options require a source observation configuration")
            return super().run(overwrite=overwrite or resume, include_flux_density=True, online=cloud is not False)

        if timeline := getattr(self, "_timeline", None):
            return timeline.start(self.input, resume=resume or overwrite, cloud=cloud,
                                  submit_missing=submit_missing, wait=wait,
                                  ssh_password=ssh_password, remote_config=remote_config)

        from ..daily_service import run_config

        result = run_config(
            self.input, output=self._configured_output, resume=resume or overwrite,
            cloud=cloud, submit_missing=submit_missing, wait=wait, ssh_password=ssh_password,
            remote_config=remote_config,
            source=True, wxt_pipelines=self.wxt_pipelines, standard=self.standard,
        )
        return result.observation


TAPipeline = TApipeline
