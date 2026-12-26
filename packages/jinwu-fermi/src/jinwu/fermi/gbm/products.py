"""Typed GBM inputs, catalog identities and pipeline products."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
import functools
import json
import math
import os
from pathlib import Path
from typing import Any, Literal, Mapping, NamedTuple

import astropy.units as u
from astropy.coordinates import SkyCoord

from jinwu.workflows.pipeline import PipelineInput
from jinwu.utils.provenance import sha256_file as _sha256
from jinwu.time import Time


def _as_scalar_time(value: Time | str) -> Time:
    if isinstance(value, Time):
        time = value.utc
    else:
        text = str(value).strip()
        try:
            time = Time(text, format="isot", scale="utc")
        except ValueError:
            parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
            if parsed.tzinfo is not None:
                parsed = parsed.astimezone(timezone.utc).replace(tzinfo=None)
            time = Time(parsed, scale="utc")
    if not time.isscalar:
        raise ValueError("GBM flare times must be scalar astropy Time values")
    return time


@dataclass(frozen=True, slots=True)
class GBMFlareInterval:
    """One sky position and UTC flare interval for a GBM coverage query."""

    source_name: str
    skycoord: SkyCoord
    start: Time
    stop: Time
    candidate_index: int | None = None

    def __post_init__(self) -> None:
        if not self.source_name.strip():
            raise ValueError("source_name must not be empty")
        if not isinstance(self.skycoord, SkyCoord) or not self.skycoord.isscalar:
            raise ValueError("skycoord must be one scalar SkyCoord")
        start = _as_scalar_time(self.start)
        stop = _as_scalar_time(self.stop)
        if not start < stop:
            raise ValueError("flare stop must be later than start")
        object.__setattr__(self, "start", start)
        object.__setattr__(self, "stop", stop)

    @classmethod
    def from_utc(
        cls,
        *,
        source_name: str,
        ra_deg: float,
        dec_deg: float,
        start_utc: str | Time,
        stop_utc: str | Time,
        candidate_index: int | None = None,
    ) -> "GBMFlareInterval":
        return cls(
            source_name=source_name,
            skycoord=SkyCoord(float(ra_deg) * u.deg, float(dec_deg) * u.deg, frame="icrs"),
            start=_as_scalar_time(start_utc),
            stop=_as_scalar_time(stop_utc),
            candidate_index=candidate_index,
        )

    @property
    def start_met(self) -> float:
        return float(self.start.to_value("fermi"))

    @property
    def stop_met(self) -> float:
        return float(self.stop.to_value("fermi"))

    @property
    def duration_s(self) -> float:
        return float((self.stop - self.start).to_value("s"))


@dataclass(frozen=True, slots=True)
class GBMDataManifest:
    """Downloaded/reused GBM continuous products and their checksums."""

    root: Path
    poshist_paths: tuple[Path, ...] = ()
    tte_paths: tuple[Path, ...] = ()
    cspec_paths: tuple[Path, ...] = ()
    downloaded_paths: tuple[Path, ...] = ()
    reused_paths: tuple[Path, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        def describe(path: Path) -> dict[str, Any]:
            return {
                "path": str(path),
                "sha256": _sha256(path),
                "size_bytes": path.stat().st_size,
            }

        return {
            "root": str(self.root),
            "poshist": [describe(path) for path in self.poshist_paths],
            "tte": [describe(path) for path in self.tte_paths],
            "cspec": [describe(path) for path in self.cspec_paths],
            "downloaded": [str(path) for path in self.downloaded_paths],
            "reused": [str(path) for path in self.reused_paths],
        }


@dataclass(frozen=True)
class GBMPipelineInput(PipelineInput):
    """One sky position and UTC interval for the GBM continuous pipeline.

    ``root`` is the read-only search root for already-downloaded GBM products
    (for example a shared Fermi archive cache); new downloads always go to
    ``<output>/cache``.  ``download=False`` keeps the pipeline strictly local.
    """

    source_name: str = ""
    ra_deg: float = float("nan")
    dec_deg: float = float("nan")
    start_utc: str = ""
    stop_utc: str = ""
    download: bool = False
    source_windows_met: tuple[tuple[float, float], ...] | None = None
    background_windows_met: tuple[tuple[float, float], ...] | None = None
    poshist_paths: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        source = str(self.source_name).strip()
        if not source:
            raise ValueError("GBMPipelineInput source_name must not be empty")
        ra = float(self.ra_deg)
        dec = float(self.dec_deg)
        if not math.isfinite(ra) or not 0.0 <= ra < 360.0:
            raise ValueError("GBMPipelineInput ra_deg must be in [0, 360)")
        if not math.isfinite(dec) or not -90.0 <= dec <= 90.0:
            raise ValueError("GBMPipelineInput dec_deg must be in [-90, 90]")
        # Normalize through GBMFlareInterval so the manifest fingerprint stores
        # canonical UTC strings instead of opaque astropy objects.
        interval = GBMFlareInterval.from_utc(
            source_name=source,
            ra_deg=ra,
            dec_deg=dec,
            start_utc=str(self.start_utc),
            stop_utc=str(self.stop_utc),
        )
        object.__setattr__(self, "source_name", source)
        object.__setattr__(self, "ra_deg", ra)
        object.__setattr__(self, "dec_deg", dec)
        object.__setattr__(self, "start_utc", interval.start.isot)
        object.__setattr__(self, "stop_utc", interval.stop.isot)
        for name in ("source_windows_met", "background_windows_met"):
            value = getattr(self, name)
            if value is not None:
                checked = tuple((float(left), float(right)) for left, right in value)
                if not checked:
                    raise ValueError(f"GBMPipelineInput {name} must not be empty when given")
                for left, right in checked:
                    if not math.isfinite(left) or not math.isfinite(right) or not left < right:
                        raise ValueError(f"GBMPipelineInput {name} must contain finite increasing MET pairs")
                object.__setattr__(self, name, checked)
        object.__setattr__(self, "poshist_paths", tuple(str(path) for path in self.poshist_paths))

    @property
    def target_name(self) -> str:
        """Astronomical target name, separate from the pipeline run ID."""
        return self.source_name

    # FIX(M13): cache interval object to avoid repeated astropy Time/SkyCoord construction
    @functools.cached_property
    def interval(self) -> GBMFlareInterval:
        return GBMFlareInterval.from_utc(
            source_name=self.source_name,
            ra_deg=self.ra_deg,
            dec_deg=self.dec_deg,
            start_utc=self.start_utc,
            stop_utc=self.stop_utc,
        )


@dataclass(frozen=True, slots=True)
class GBMPipelineResult:
    """Public outcome of one GBM pipeline run, including partial reviews."""

    target_id: str
    source_name: str
    science_status: str
    science_result: str
    message: str | None = None
    stages: Mapping[str, str] = field(default_factory=dict)
    products: Mapping[str, str] = field(default_factory=dict)
    warnings: tuple[str, ...] = ()


class _CatalogProduct(NamedTuple):
    role: Literal["poshist", "tte", "cspec"]
    detector: str | None
    path: Path


def write_product(path: Path, payload: Mapping[str, Any]) -> Path:
    """Write a GBM product atomically, preserving the on-disk field order."""
    path.parent.mkdir(parents=True, exist_ok=True)
    import tempfile as _tempfile
    fd, tmp = _tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, ensure_ascii=False, indent=2)
        Path(tmp).replace(path)
    except BaseException:
        os.unlink(tmp)
        raise
    return path
