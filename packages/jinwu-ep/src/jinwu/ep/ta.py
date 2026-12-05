"""Public source configuration and prepared-observation entry for EP.

Workflow reference: EPTools EPTA (Copyright (c) 2024 LAujust, MIT).
https://github.com/LAujust/EPTools/blob/1a2b6c0fa29da6f843767428c98214a950e4fcfb/EPTools/ta.py#L99
Attribution and license are included in ``NOTICE`` and ``LICENSE-EPTools.txt``.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal, Mapping, Sequence

from jinwu.instruments.config import InstrumentConfig

from .remote_config import RemoteConfigInput
from .daily_service import run_config
from .ta_prepared import (
    TA_FLUX_BAND_KEV, PreparedTA, TAInput, TAResult, combine_ta_flux_rows, save_ta_flux_curve,
)
from .wxt import WXTPointingPipeline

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
        flux_bin_seconds: float | None = None, spectral_models: str | Sequence[str] | None = None,
        reference_model: str | None = None, selection_metric: str = "aic",
        lightcurve_model: str | None = None, observable: Literal["flux", "count_rate"] | None = None,
        time_min_s: float | None = None, time_max_s: float | None = None,
        lightcurve_band_keV: tuple[float, float] | None = None, joint_flux_fit: bool = False,
        wxt_events: WXTEventInput | None = None, fxt_segment_seconds: float | None = None,
        fxt_segment_window_s: tuple[float, float] | None = None,
        fxt_response_compatible: bool | None = None,
        fxt_candidate_keys: Sequence[str] | None = None,
    ) -> TApipeline:
        """Build a WXT/FXT analysis directly from named Python arguments.

        IDs are quoted 11-digit strings. Coordinates are ICRS degrees, T0
        is UTC, Galactic NH is in 10^22 cm^-2, and light-curve windows are
        in observer seconds. Relative paths use the current directory.
        Control local or remote acquisition through :meth:`run`.
        """
        target = {"name": name, "ra_deg": ra_deg, "dec_deg": dec_deg}
        if trigger_time_utc is not None:
            target["trigger_time_utc"] = trigger_time_utc
        if redshift is not None:
            target["redshift"] = redshift
        observation = {key: value for key, value in (
            ("data_root", data_root), ("wxt_data_root", wxt_data_root), ("fxt_data_root", fxt_data_root),
            ("galactic_nh_1e22", galactic_nh_1e22), ("group_min", group_min),
            ("flux_bin_seconds", flux_bin_seconds),
        ) if value is not None}
        for instrument, ids in (("wxt", wxt_obsids), ("fxt", fxt_obsids)):
            if ids:
                observation[f"{instrument}_obsids"] = [ids] if isinstance(ids, str) else list(ids)
        if wxt_cmos is not None:
            detectors = [wxt_cmos] if isinstance(wxt_cmos, (str, int)) else tuple(wxt_cmos)
            ids = observation.get("wxt_obsids", ())
            if len(ids) != len(detectors):
                raise ValueError("Supply one WXT CMOS for each WXT observation ID")
            observation["wxt_cmos"] = dict(zip(ids, map(str, detectors)))
        jobs = {kind: job for kind, job in (("wxt", wxt_job_id), ("fxt", fxt_job_id)) if job is not None}
        if jobs:
            observation["jobs"] = jobs

        lightcurve = {key: value for key, value in (
            ("model", lightcurve_model), ("observable", observable), ("time_min_s", time_min_s),
            ("time_max_s", time_max_s), ("band_keV", lightcurve_band_keV),
        ) if value is not None}
        if lightcurve and lightcurve_model is None:
            raise ValueError("Select a light-curve model when configuring its fit")
        config = {"target": target, "observation": observation, "lightcurve": lightcurve,
                  "fit": {"models": spectral_models, "reference_model": reference_model,
                          "selection_metric": selection_metric}}
        transient = {}
        if joint_flux_fit:
            transient["joint_flux_fit"] = joint_flux_fit
        fxt = {key: value for key, value in (
            ("segment_seconds", fxt_segment_seconds), ("segment_window_s", fxt_segment_window_s),
            ("response_compatible", fxt_response_compatible),
        ) if value is not None}
        if fxt:
            transient["fxt"] = fxt
        config["transient"] = transient
        if wxt_events is not None:
            config["wxt_events"] = {key: value for key, value in asdict(wxt_events).items() if value is not None}
        if fxt_candidate_keys is not None:
            config["fxt_options"] = {"candidate_keys": list(fxt_candidate_keys)}
        return cls(config, output=output)

    def __init__(
        self,
        input_data: TAInput | Mapping[str, Any] | str | Path,
        *,
        output: str | Path | None = None,
        wxt_config: InstrumentConfig | None = None,
        fxt_options: Mapping[str, Any] | None = None,
        wxt_options: Mapping[str, Any] | None = None,
        flux_plot_formats: Sequence[str] | None = None,
    ):
        if isinstance(input_data, TAInput):
            super().__init__(
                input_data, output=output, wxt_config=wxt_config, fxt_options=fxt_options,
                wxt_options=wxt_options, flux_plot_formats=flux_plot_formats,
            )
            return
        if any(option is not None for option in (wxt_config, fxt_options, wxt_options, flux_plot_formats)):
            raise TypeError("Instrument constructor options require TAInput; use the source configuration")
        self.input = input_data
        self._configured_output = output
        self.wxt_pipelines: dict[int, WXTPointingPipeline] = {}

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
        if isinstance(self.input, TAInput):
            if cloud or submit_missing or not wait or ssh_password or remote_config is not None:
                raise ValueError("Remote acquisition options require a source observation configuration")
            return super().run(overwrite=overwrite or resume)

        result = run_config(
            self.input, output=self._configured_output, resume=resume or overwrite,
            cloud=cloud, submit_missing=submit_missing, wait=wait, ssh_password=ssh_password,
            remote_config=remote_config,
            source=True, wxt_pipelines=self.wxt_pipelines,
        )
        return result.observation


TAPipeline = TApipeline
