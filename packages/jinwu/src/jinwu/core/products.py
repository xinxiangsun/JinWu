"""Historical product API. The defining modules are shared with the domain entry points."""

from jinwu.utils.provenance import jsonable, safe_filename_token, sha256_file, write_json
from jinwu.instruments.ep_reports import render_observation_summary, render_wechat_fit_messages
from jinwu.integrations.xspec.products import FitProductSet, save_xspec_session
from jinwu.workflows.products import (
    ExternalRunArtifacts,
    FluxPoint,
    FluxCurveResult,
    plot_flux_points,
    NetLightcurve,
    collect_xselect_artifacts,
    build_artifact_index,
    collect_runtime_environment,
    build_net_lightcurve,
    save_net_lightcurve,
    load_net_lightcurve,
    plot_net_lightcurve,
    build_flux_curve,
    build_quicklook_flux_curve,
    save_flux_curve,
)

__all__ = [
    "ExternalRunArtifacts",
    "FitProductSet",
    "FluxPoint",
    "FluxCurveResult",
    "plot_flux_points",
    "NetLightcurve",
    "collect_xselect_artifacts",
    "build_artifact_index",
    "collect_runtime_environment",
    "build_net_lightcurve",
    "save_net_lightcurve",
    "load_net_lightcurve",
    "plot_net_lightcurve",
    "build_flux_curve",
    "build_quicklook_flux_curve",
    "save_flux_curve",
    "save_xspec_session",
    "render_observation_summary",
    "render_wechat_fit_messages",
    "jsonable",
    "write_json",
    "sha256_file",
    "safe_filename_token",
]
