"""Gravitational-wave localization and high-energy coverage tools."""

from importlib.metadata import PackageNotFoundError, version
from importlib.util import find_spec

if find_spec("jinwu.localization.regions") is None:
    raise ImportError(
        "This jinwu-gw build needs shared sky regions. Install jinwu, jinwu-fermi, "
        "jinwu-coordination and jinwu-gw from the same multimessenger build."
    )

from .alert import fetch_skymap_url, fetch_superevent, read_notice, skymap_from_notice
from .api import GW, InstrumentView
from .catalog import read_gwtc
from .constraints import injection_study, luminosity_bounds, rank_galaxies
from .counterparts import match_catalog, match_target, search_counterparts
from .coverage import gbm_coverage_for_skymap
from .earth import plot_earthmap, saa_status
from .events import event_history, inspect_notice
from .followup import search_gbm
from .gracedb import GraceDBClient, GraceDBNotice, normalize_superevent_id, notice_order
from .layers import (
    footprint_from_circle,
    footprint_from_polygon,
    integrate_layers,
    layer_role,
    load_layers,
)
from .models import (
    CoverageResult,
    GWEvent,
    GWRunResult,
    Localization,
    SkyFootprint,
    SkyMap,
)
from .observation import GWObservation
from .pipeline import GWConfig, GWPipeline, GWPipelineInput, run_gw_pipeline
from .plot import plot_allsky, plot_gbm_diagnostic
from .posterior import GWPosterior, read_posterior
from .strain import StrainData
from .waveform import MatchResult, matched_filter
from .report import (
    circular_draft,
    event_summary,
    plot_changes,
    plot_matches,
    write_followup,
)
from .skymap import (
    ProbabilityIntegral,
    credible_region,
    credible_region_stats,
    load_skymap,
    match_positions,
    probability_in_footprint,
    refined_probability,
    sky_map_footprint,
)

__all__ = [
    "GW",
    "plot_earthmap",
    "saa_status",
    "InstrumentView",
    "read_gwtc",
    "search_counterparts",
    "match_catalog",
    "match_positions",
    "match_target",
    "plot_matches",
    "GWObservation",
    "GWPosterior",
    "StrainData",
    "MatchResult",
    "read_posterior",
    "matched_filter",
    "write_followup",
    "search_gbm",
    "event_summary",
    "circular_draft",
    "event_history",
    "inspect_notice",
    "plot_changes",
    "rank_galaxies",
    "luminosity_bounds",
    "injection_study",
    "CoverageResult",
    "GWEvent",
    "GWRunResult",
    "Localization",
    "SkyFootprint",
    "SkyMap",
    "credible_region",
    "credible_region_stats",
    "ProbabilityIntegral",
    "load_skymap",
    "probability_in_footprint",
    "refined_probability",
    "sky_map_footprint",
    "read_notice",
    "fetch_superevent",
    "fetch_skymap_url",
    "skymap_from_notice",
    "load_layers",
    "layer_role",
    "integrate_layers",
    "footprint_from_circle",
    "footprint_from_polygon",
    "gbm_coverage_for_skymap",
    "GraceDBClient",
    "GraceDBNotice",
    "normalize_superevent_id",
    "notice_order",
    "plot_allsky",
    "plot_gbm_diagnostic",
    "GWConfig",
    "GWPipeline",
    "GWPipelineInput",
    "run_gw_pipeline",
]

try:
    __version__ = version("jinwu-gw")
except PackageNotFoundError:
    __version__ = "0.0.0"
