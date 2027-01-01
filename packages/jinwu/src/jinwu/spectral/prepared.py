"""Prepared spectral products accepted by native, XSPEC and BXA analyses."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from jinwu.ogip.channels import ChannelRule


@dataclass(slots=True)
class PreparedSpectrum:
    """Prepared PHA and ancillary paths.

    The historical ``rmf`` field is the XSPEC response-binding path. ``rsp``
    also identifies that path when the response includes effective area.
    """

    instrument: str
    obsid: str | None
    module: str | None
    detector: str | None
    source_id: str | None
    source_pha: Path | None
    grouped_pha: Path | None
    background_pha: Path | None
    arf: Path | None
    rmf: Path | None
    group_min: int
    energy_range_keV: tuple[float, float]
    diagnostics: list[str] = field(default_factory=list)
    status: str = "ready"
    spectrum_key: str | None = None
    rsp: Path | None = field(default=None, kw_only=True)
    group_channel_range: tuple[int, int] | None = field(default=None, kw_only=True)
    channel_rule: ChannelRule | None = field(default=None, kw_only=True)
    group_target_bins: tuple[int, int] | None = field(default=None, kw_only=True)
    grouped_bins: int | None = field(default=None, kw_only=True)
    manual_channel_range: tuple[int, int] | None = field(default=None, kw_only=True)

    @property
    def ready(self) -> bool:
        """读取准备状态标记 / Test whether the stored status is ready.

        不重新校验文件；True 仅表示 status == 'ready'。
        Does not revalidate files; True only means status == 'ready'.
        """
        return self.status == "ready"

    def __repr__(self) -> str:
        """显示单谱身份与状态 / Summarize spectrum identity, path and status."""
        scope = self.module or self.detector
        source_text = f", source_id={self.source_id!r}" if self.source_id else ""
        return (
            f"PreparedSpectrum(instrument={self.instrument!r}, obsid={self.obsid!r}, "
            f"scope={scope!r}{source_text}, grouped_pha={self.grouped_pha!s}, "
            f"status={self.status!r})"
        )


@dataclass(slots=True)
class PreparedJointSpectrum:
    spectra: tuple[PreparedSpectrum, ...]
    obsid: str
    modules: tuple[str, ...]
    diagnostics: list[str] = field(default_factory=list)
    status: str = "ready"

    @property
    def ready(self) -> bool:
        """读取联合谱状态 / Test the stored joint-spectrum readiness flag.

        不递归检查成员状态或磁盘文件。
        Does not recursively check member statuses or files on disk.
        """
        return self.status == "ready"

    def __repr__(self) -> str:
        """显示联合谱观测与模块 / Summarize joint observation, modules and status."""
        return (
            f"PreparedJointSpectrum(obsid={self.obsid!r}, modules={self.modules!r}, "
            f"status={self.status!r})"
        )


@dataclass(slots=True)
class PreparedCatalog:
    root: Path
    spectra: list[PreparedSpectrum] = field(default_factory=list)
    joint_spectra: list[PreparedJointSpectrum] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    diagnostics: list[str] = field(default_factory=list)
    status: str = "ready"

    @property
    def ready(self) -> bool:
        """读取目录总体状态 / Test the stored catalog readiness flag.

        仅比较 status 字段，不重跑分组或校验。
        Compare status only; do not rerun grouping or validation.
        """
        return self.status == "ready"

    def __repr__(self) -> str:
        """显示目录、谱数量与状态 / Summarize root, spectrum counts and status."""
        return (
            f"PreparedCatalog(root={str(self.root)!r}, spectra={len(self.spectra)}, "
            f"joint_spectra={len(self.joint_spectra)}, status={self.status!r})"
        )


@dataclass(frozen=True, slots=True)
class UpperLimitObservation:
    """One detector/module count spectrum and its background measurement.

    Supply native counts (or count Quantities), a dimensionless OFF-to-ON
    scale alpha, and live exposure in seconds. Modeled background means and
    errors are in ON counts, covariances in counts squared. Energies belong
    to the response. Pass a full-grid boolean mask as metadata["channel_mask"]
    when the count arrays already contain a specific selection.
    """

    name: str
    source_counts: np.ndarray
    unit_source_counts: np.ndarray | None = None
    background_counts: np.ndarray | None = None
    alpha: float | np.ndarray | None = None
    background_model: np.ndarray | None = None
    background_sigma: np.ndarray | None = None
    background_covariance: np.ndarray | None = None
    exposure_s: float | None = None
    response_path: str | Path | None = None
    arf_path: str | Path | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        units = {
            "source_counts": "ct", "unit_source_counts": "ct", "background_counts": "ct",
            "background_model": "ct", "background_sigma": "ct", "background_covariance": "ct2",
            "alpha": "", "exposure_s": "s",
        }
        for name, unit in units.items():
            value = getattr(self, name)
            if value is None:
                continue
            if np.ma.is_masked(value):
                raise ValueError(f"{name} contains masked values")
            if getattr(value, "unit", None) is not None:
                from jinwu.utils._units import _values
                object.__setattr__(self, name, _values(value, unit, name))


def _resolve_prepared_spectra(prepared, *, caller: str) -> list[PreparedSpectrum]:
    """Normalize ``prepared`` into a list of ready ``PreparedSpectrum``."""
    if isinstance(prepared, PreparedSpectrum):
        prepared_spectra = [prepared]
    elif isinstance(prepared, PreparedJointSpectrum):
        prepared_spectra = list(prepared.spectra)
    elif isinstance(prepared, Sequence) and not isinstance(prepared, (str, bytes)):
        prepared_spectra = list(prepared)
        if not all(
            isinstance(spectrum, PreparedSpectrum) for spectrum in prepared_spectra
        ):
            raise TypeError("prepared sequences must contain PreparedSpectrum items")
    else:
        raise TypeError(
            "prepared must be PreparedSpectrum, PreparedJointSpectrum, "
            "or a sequence of PreparedSpectrum items"
        )
    if not prepared_spectra or any(
        not spectrum.ready for spectrum in prepared_spectra
    ):
        raise RuntimeError(f"{caller} requires ready prepared spectra")
    if any(spectrum.grouped_pha is None for spectrum in prepared_spectra):
        raise RuntimeError(f"{caller} requires grouped PHA paths")
    return prepared_spectra
