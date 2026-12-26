"""Shared configuration and observation identity rules for the EP workflow."""

from collections.abc import Mapping
from dataclasses import fields, replace
from pathlib import Path
import json
import math
import tomllib

EVENT_INPUT_PATHS = ("source_event", "background_event", "source_pha", "background_pha", "rmf", "arf")

def resolve_path(value, base):
    """Resolve a configured path relative to its owning directory."""
    return (base / Path(value).expanduser()).resolve()


def load_toml(path):
    """Read a TOML configuration from a local path."""
    with Path(path).expanduser().open("rb") as stream:
        return tomllib.load(stream)


def load_event_config(path):
    """Read an event configuration from JSON or a legacy TOML file."""
    path = Path(path).expanduser()
    if path.suffix.lower() == ".json":
        with path.open(encoding="utf-8") as stream:
            config = json.load(stream)
        if not isinstance(config, dict):
            raise ValueError(f"Event configuration must contain a JSON object: {path}")
        return config
    return load_toml(path)


def normalize_cmos(value):
    """Return the EP/WXT CMOS label for a numeric or prefixed CMOS ID."""
    value = str(value).upper().removeprefix("CMOS")
    if not value.isdecimal() or not 1 <= int(value) <= 48:
        raise ValueError("WXT CMOS number must be between 1 and 48")
    return f"CMOS{int(value)}"


def same_target_coordinates(record, target):
    """Compare ICRS positions in degrees, allowing right ascension to wrap."""
    if not record or any(record.get(key) in (None, "") for key in ("ra", "dec")):
        return False
    ra_delta = (float(record["ra"]) - float(target["ra_deg"]) + 180.0) % 360.0 - 180.0
    return abs(ra_delta) <= 1e-6 and math.isclose(
        float(record["dec"]), float(target["dec_deg"]), abs_tol=1e-6, rel_tol=0,
    )


def observation_spectrum(observation, preset):
    """Apply instrument-specific spectrum fields over the legacy shared group minimum."""
    key = f"{preset.name.lower()}_spectrum"
    options = observation.get(key, {})
    if not isinstance(options, Mapping):
        raise ValueError(f"observation.{key} must be a table of SpectrumConfig fields")
    if unknown := options.keys() - {item.name for item in fields(preset.spectrum)}:
        raise ValueError(f"Unknown observation.{key} fields: {', '.join(sorted(unknown))}")
    if (minimum := observation.get("group_min")) is not None:
        if type(minimum) is not int or minimum < 1:
            raise ValueError("observation.group_min must be a positive integer")
        options = {"group_min_counts": minimum, **options}
    if "group_min_counts" in options and "group_target_bins" not in options:
        options = {**options, "group_target_bins": None}
    return replace(preset.spectrum, **options) if options else preset.spectrum


def target_config(*, name, ra_deg, dec_deg, trigger_time_utc=None, redshift=None, wxt_obsids=(),
                  fxt_obsids=(), data_root=None, wxt_data_root=None, fxt_data_root=None, wxt_cmos=None,
                  wxt_job_id=None, fxt_job_id=None, galactic_nh_1e22=None, group_min=None,
                  wxt_spectrum=None, fxt_spectrum=None,
                  flux_bin_seconds=None, spectral_models=None, reference_model=None, selection_metric="aic",
                  lightcurve_model=None, observable=None, time_min_s=None, time_max_s=None, lightcurve_band_keV=None):
    """Build a target request shared by the observation and transient entry points."""
    target = {"name": name, "ra_deg": ra_deg, "dec_deg": dec_deg}
    if trigger_time_utc is not None:
        target["trigger_time_utc"] = trigger_time_utc
    if redshift is not None:
        target["redshift"] = redshift
    observation = {key: value for key, value in (
        ("data_root", data_root), ("wxt_data_root", wxt_data_root), ("fxt_data_root", fxt_data_root),
        ("galactic_nh_1e22", galactic_nh_1e22), ("group_min", group_min),
        ("flux_bin_seconds", flux_bin_seconds), ("wxt_spectrum", wxt_spectrum), ("fxt_spectrum", fxt_spectrum),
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
    return {"target": target, "observation": observation, "lightcurve": lightcurve,
              "fit": {"models": spectral_models, "reference_model": reference_model,
                      "selection_metric": selection_metric}}
