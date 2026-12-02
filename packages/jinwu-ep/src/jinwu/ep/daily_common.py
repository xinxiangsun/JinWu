"""Shared configuration and observation identity rules for the EP workflow."""

from pathlib import Path
import math
import tomllib


def resolve_path(value, base):
    """Resolve a configured path relative to its owning directory."""
    return (base / Path(value).expanduser()).resolve()


def load_toml(path):
    """Read a TOML configuration from a local path."""
    with Path(path).expanduser().open("rb") as stream:
        return tomllib.load(stream)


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
