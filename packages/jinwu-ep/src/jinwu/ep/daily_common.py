"""Shared configuration and observation identity rules for the EP workflow."""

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
