"""Compatibility exports for timing, OGIP operations and command execution."""

from jinwu.timing.binning import (
    BayesianBlocksBinner,
    _effective_exposure_from_lc,
    _ensure_lc_columns,
    _infer_bin_geometry,
    _infer_binning_kind,
    _lc_to_counts,
    _project_by_overlap,
    _resolve_alpha_for_src_bkg,
    autobin,
    bayesian_blocks_exposure,
    bin_bblocks,
    rebin_events_to_lightcurve,
    rebin_lightcurve,
    slice_lightcurve,
)
from jinwu.timing.timescale import (
    txx,
    txx_iterbkg,
    _txx54_is_lightcurve_like,
    _txx54_array_to_lc,
    _txx54_to_counts,
    _txx54_project_counts_to_src_grid,
    _txx54_overlap_sum,
    _txx54_contiguous_groups,
    _txx54_cross_target,
    _txx54_asymm_err_from_samples,
    _txx54_robust_sigma,
    _txx54_is_event_file_input,
    _txx54_is_event_data_input,
    _txx54_read_evt_file,
    _txx54_read_event_object,
    _txx54_event_input_to_dict,
    _txx54_positive_scalar,
    _txx54_bin_evt_to_array,
    _txx54_convert_event_inputs,
)

from jinwu.ogip.operations import slice_events, slice_pha, rebin_pha
from jinwu.integrations.commands import (
    CommandResult,
    _candidate_headas_dirs,
    _resolve_headas,
    _prepend_env_path,
    _safe_headas_dir,
    ensure_headas_env,
    find_headas_task,
    _normalize_headas_command,
    _write_command_log,
    run_command,
    _xselect_script_text,
    run_xselect_script,
)

__all__ = [
    # Lightcurve operations
    "slice_lightcurve",
    "rebin_lightcurve",
    # PHA operations
    "slice_pha",
    "rebin_pha",
    # ARF/RMF operations (none exported)
    # Event operations
    "slice_events",
    "rebin_events_to_lightcurve",
    # Bayesian Blocks
    "BayesianBlocksBinner",
    "bayesian_blocks_exposure",
    "bin_bblocks",
    "autobin",
    "txx",
    "txx_iterbkg",
    "CommandResult",
    "ensure_headas_env",
    "find_headas_task",
    "run_command",
    "run_xselect_script",
]
