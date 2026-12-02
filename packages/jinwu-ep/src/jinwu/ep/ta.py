"""Public source configuration and prepared-observation entry for EP."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Sequence

from jinwu.core.config import InstrumentConfig

from .daily_service import run_config
from .ta_prepared import (
    TA_FLUX_BAND_KEV, PreparedTA, TAInput, TAResult, combine_ta_flux_rows, save_ta_flux_curve,
)
from .wxt import WXTPointingPipeline

__all__ = ["TAInput", "TApipeline", "TAPipeline", "TAResult", "combine_ta_flux_rows", "save_ta_flux_curve"]


class TApipeline(PreparedTA):
    """Analyze one target from a TOML file, a matching mapping, or prepared inputs.

    Source configurations use ICRS coordinates in degrees, optional UTC T0
    and redshift, WXT/FXT observations, and independent spectral and temporal
    fit settings. Paths are relative to the TOML directory, or to the current
    directory for a mapping. The output argument overrides the configured directory.

    Prepared TAInput objects use the instrument constructor options and return
    a TAResult. Source configurations return the observation report with
    product paths, fit results, and pending review or acquisition state.
    Access native WXT pointing review handles through wxt_pipelines.
    """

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
        submit_missing: bool = False,
        wait: bool = True,
        ssh_password: bool = False,
    ) -> TAResult | dict[str, Any]:
        """Run analysis, optionally resuming the output or acquiring missing products."""
        if isinstance(self.input, TAInput):
            if submit_missing or not wait or ssh_password:
                raise ValueError("Remote acquisition options require a source observation configuration")
            return super().run(overwrite=overwrite or resume)

        result = run_config(
            self.input, output=self._configured_output, resume=resume or overwrite,
            submit_missing=submit_missing, wait=wait, ssh_password=ssh_password,
            source=True, wxt_pipelines=self.wxt_pipelines,
        )
        return result.observation


TAPipeline = TApipeline
