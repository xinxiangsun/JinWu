"""GW event, map provenance and pipeline results. No I/O or instrument imports."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping

from jinwu.localization import CoverageResult, Localization, SkyFootprint, SkyMapData
from jinwu.time import Time, scalar_time

__all__ = [
    "GWEvent",
    "SkyMap",
    "SkyFootprint",
    "Localization",
    "CoverageResult",
    "GWRunResult",
    "scalar_time",
]


@dataclass(frozen=True, slots=True)
class GWEvent:
    """One LVK alert identity and its event time."""

    superevent_id: str
    event_time: Time | None
    alert_type: str = "UNKNOWN"
    status: str = "active"
    notice_version: str | None = None
    skymap_source: str | None = None
    notice_source: str | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.superevent_id.strip():
            raise ValueError("superevent_id must not be empty")
        object.__setattr__(self, "alert_type", self.alert_type.upper())
        status = self.status.lower()
        if status in {"withdrawn", "withdrawal", "retraction"}:
            status = "retracted"
        object.__setattr__(self, "status", status)
        if self.event_time is None:
            if status != "retracted":
                raise ValueError("only a retracted GW event may omit event_time")
        else:
            object.__setattr__(self, "event_time", scalar_time(self.event_time))

    @property
    def is_test(self) -> bool:
        """True for mock/test superevents and mock data challenges."""
        return self.superevent_id.upper().startswith(("MS", "TS")) or self.metadata.get("search") == "MDC"

    def to_dict(self) -> dict[str, Any]:
        return {
            "superevent_id": self.superevent_id,
            "event_time_utc": self.event_time.utc.isot if self.event_time is not None else None,
            "alert_type": self.alert_type,
            "status": self.status,
            "notice_version": self.notice_version,
            "skymap_source": self.skymap_source,
            "notice_source": self.notice_source,
            "metadata": dict(self.metadata),
        }


@dataclass(frozen=True, slots=True, init=False)
class SkyMap(SkyMapData):
    """HEALPix pixels with the original LVK table and pre-normalization values.

    Preserve the public constructor order of jinwu-gw 0.5.4. The pixel
    contract, validation, coordinates and integration are shared with GBM.
    """

    table: Any
    raw_total_probability: float
    raw_table: Any
    raw_pixel_probability: Any

    def __init__(
        self,
        uniq,
        levels,
        ipix,
        prob_density_sr,
        pixel_area_sr,
        pixel_probability,
        table,
        source=None,
        ordering="NUNIQ",
        total_probability=0.0,
        raw_total_probability=None,
        raw_table=None,
        raw_pixel_probability=None,
    ):
        SkyMapData.__init__(
            self,
            uniq,
            levels,
            ipix,
            prob_density_sr,
            pixel_area_sr,
            pixel_probability,
            ordering=ordering,
            source=source,
        )
        object.__setattr__(self, "table", table)
        object.__setattr__(
            self,
            "raw_total_probability",
            self.total_probability if raw_total_probability is None else raw_total_probability,
        )
        object.__setattr__(self, "raw_table", table if raw_table is None else raw_table)
        object.__setattr__(
            self,
            "raw_pixel_probability",
            self.pixel_probability.copy() if raw_pixel_probability is None else raw_pixel_probability,
        )

    def to_multiorder_table(self):
        return self.table

    def normalized(self) -> "SkyMap":
        """Return a copy normalized to unit total probability."""
        import numpy as np

        total = float(np.sum(self.pixel_probability))
        density = np.asarray(self.prob_density_sr) / total
        probability = np.asarray(self.pixel_probability) / total
        table = self.table.copy(copy_data=True)
        table["PROBDENSITY"] = density
        return SkyMap(
            self.uniq,
            self.levels,
            self.ipix,
            density,
            self.pixel_area_sr,
            probability,
            table,
            self.source,
            self.ordering,
            1.0,
            self.raw_total_probability,
            self.raw_table,
            self.raw_pixel_probability,
        )


@dataclass(frozen=True, slots=True)
class GWRunResult:
    """Serializable result returned by :class:`GWPipeline`."""

    event: GWEvent
    skymap_source: str | None
    output_paths: Mapping[str, str]
    coverages: tuple[CoverageResult, ...]
    probabilities: Mapping[str, float | None]
    spectral_analysis: str = "not_run"
    warnings: tuple[str, ...] = ()
    provenance: Mapping[str, Any] = field(default_factory=dict)
    credible_regions: Mapping[str, Any] = field(default_factory=dict)
    moc_refinement: Mapping[str, Any] = field(default_factory=dict)
    localizations: tuple[Mapping[str, Any], ...] = ()
    event_processing: str = "not_run"
    area_deg2: Mapping[str, float | None] = field(default_factory=dict)
    # Invocation-specific state stays outside immutable coverage.json.
    current_run_id: str | None = None
    changed: bool = False
    reused: bool = False
    skipped_older: bool = False

    @property
    def run_id(self) -> str:
        """Identity of this calculation, which can differ from the published run."""
        return self.provenance["run_id"]

    def to_dict(self) -> dict[str, Any]:
        return {
            "event": self.event.to_dict(),
            "skymap_source": self.skymap_source,
            "output_paths": dict(self.output_paths),
            "coverages": [item.to_dict() for item in self.coverages],
            "probabilities": dict(self.probabilities),
            "spectral_analysis": self.spectral_analysis,
            "event_processing": self.event_processing,
            "localizations": list(self.localizations),
            "warnings": list(self.warnings),
            "provenance": dict(self.provenance),
            "credible_regions": dict(self.credible_regions),
            "moc_refinement": dict(self.moc_refinement),
            "area_deg2": dict(self.area_deg2),
        }
