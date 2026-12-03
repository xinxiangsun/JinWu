"""Public observation-driven Einstein Probe analysis."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

from .remote_config import RemoteConfigInput
from .daily_service import run_config

__all__ = ["observe"]


def observe(
    obsid: str | Sequence[str],
    *,
    instrument: Literal["wxt", "fxt"],
    ra_deg: float,
    dec_deg: float,
    output: str | Path,
    data_root: str | Path | None = None,
    name: str | None = None,
    cmos: str | int | Sequence[str | int] | None = None,
    trigger_time_utc: str | None = None,
    redshift: float | None = None,
    galactic_nh_1e22: float | None = None,
    group_min: int | None = None,
    flux_bin_seconds: float | None = None,
    spectral_models: str | Sequence[str] | None = None,
    reference_model: str | None = None,
    selection_metric: str = "aic",
    lightcurve_model: str | None = None,
    observable: Literal["flux", "count_rate"] | None = None,
    time_min_s: float | None = None,
    time_max_s: float | None = None,
    job_id: str | None = None,
    cloud: bool | None = None,
    submit_missing: bool | None = None,
    wait: bool = True,
    ssh_password: bool = False,
    remote_config: RemoteConfigInput | None = None,
    resume: bool = False,
) -> dict[str, Any]:
    """Analyze EP observations from Python, with the same settings as the CLI.

    Pass 11-digit observation IDs as strings and ICRS coordinates in degrees.
    Paths are relative to the current working directory. For WXT, supply one
    CMOS per observation when selecting detectors explicitly. For FXT, A/B
    are discovered by observation ID. A supplied Galactic column is in
    10^22 cm^-2. The default spectrum comparison uses the six daily models.

    Choose a separate `lightcurve_model` for unabsorbed flux. Time limits
    select whole bins in observer seconds relative to the curve's reference
    time. Count-rate tables and linear plots are produced independently.

    `cloud=True` allows eptools to submit missing observations.
    `cloud=False` uses local products, including verified downloads.
    `job_id` attaches to a known eptools job when cloud access is enabled or unspecified.
    Use `remote_config` to supply a RemoteConfig, mapping, or JSON path.
    Set `wait=False` to check a job and return
    without polling. Use `resume=True` and the original analysis settings
    when continuing in the same output directory.

    Returns the `observation_result.json` report as a dictionary. Inspect
    `status`, `pending`, `products`, and `temporal_fits`. Invalid input or
    execution errors raise normal Python exceptions.
    """
    if instrument not in {"wxt", "fxt"}:
        raise ValueError("instrument must be wxt or fxt")
    obsids = [obsid] if isinstance(obsid, str) else list(obsid)
    if not obsids or any(not isinstance(value, str) for value in obsids):
        raise ValueError("Pass observation IDs as nonempty 11-digit strings")
    detectors = [cmos] if isinstance(cmos, (str, int)) else list(cmos or ())
    if detectors and (instrument != "wxt" or len(detectors) != len(obsids)):
        raise ValueError("For WXT, supply one CMOS for each observation ID when selecting CMOS explicitly")

    target = {"name": name or obsids[0], "ra_deg": float(ra_deg), "dec_deg": float(dec_deg)}
    for key, value in (("trigger_time_utc", trigger_time_utc), ("redshift", redshift)):
        if value is not None:
            target[key] = value
    observation = {f"{instrument}_obsids": obsids, "infer_target": name is None}
    for key, value in (
        ("data_root", str(data_root) if data_root is not None else None),
        ("galactic_nh_1e22", galactic_nh_1e22), ("group_min", group_min),
        ("flux_bin_seconds", flux_bin_seconds),
    ):
        if value is not None:
            observation[key] = value
    if detectors:
        observation["wxt_cmos"] = dict(zip(obsids, map(str, detectors)))
    if job_id:
        observation["jobs"] = {instrument: job_id}

    spectral = {"models": spectral_models, "reference_model": reference_model,
                "selection_metric": selection_metric}
    if not lightcurve_model and any(value is not None for value in (observable, time_min_s, time_max_s)):
        raise ValueError("Select a light-curve model when configuring its fit")
    lightcurve = {"model": lightcurve_model, "observable": observable or "flux",
                  "time_min_s": time_min_s, "time_max_s": time_max_s} if lightcurve_model else {}
    config = {"target": target, "observation": observation, "fit": spectral, "lightcurve": lightcurve}
    return run_config(
        config, output=output, cloud=cloud, submit_missing=submit_missing,
        wait=wait, ssh_password=ssh_password, resume=resume, remote_config=remote_config,
    ).observation
