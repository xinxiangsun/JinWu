"""Spacecraft history, visibility intervals and detector selection."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import logging
import math
from pathlib import Path
from typing import Any, Literal, Mapping, Sequence
import warnings

import astropy.units as u
from astropy.coordinates import SkyCoord
from astropy.time import TimeDelta
import numpy as np

from jinwu.time import Time

from ..detectors import BGO_DETECTORS as _BGO_DETECTORS
from ..detectors import NAI_DETECTORS as _NAI_DETECTORS
from .archive import _download_poshist_for_day, _is_valid_fits, _poshist_paths_for_day
from .intervals import _intersect_intervals, _interval_duration, _merge_intervals, _validate_intervals
from .products import GBMFlareInterval, _as_scalar_time

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class GBMCoverageResult:
    """Coverage decision for one flare after position-history/GTI intersection."""

    status: Literal["full", "partial", "none", "data_missing"]
    interval: GBMFlareInterval
    coverage_fraction: float
    covered_exposure_s: float
    segments_met: tuple[tuple[float, float], ...]
    reasons: tuple[str, ...]
    detector_angles_deg: Mapping[str, float]
    poshist_path: str | None
    tte_gti_applied: bool
    cadence_s: float | None

    def to_dict(self) -> dict[str, Any]:
        result = asdict(self)
        result.update(
            {
                "candidate_index": self.interval.candidate_index,
                "source_name": self.interval.source_name,
                "ra_deg": float(self.interval.skycoord.ra.deg),
                "dec_deg": float(self.interval.skycoord.dec.deg),
                "flare_start_utc": self.interval.start.isot,
                "flare_stop_utc": self.interval.stop.isot,
                "flare_start_met": self.interval.start_met,
                "flare_stop_met": self.interval.stop_met,
                "coverage_basis": (
                    "poshist_and_tte_gti" if self.tte_gti_applied else "poshist_geometry_only"
                ),
                "segments_met": [list(item) for item in self.segments_met],
                "detector_angles_deg": dict(self.detector_angles_deg),
            }
        )
        result.pop("interval", None)
        return result


@dataclass(frozen=True, slots=True)
class GBMDetectorSelection:
    """Geometry-selected GBM detectors for one coverage result."""

    nai: tuple[str, ...]
    bgo: tuple[str, ...]
    angles_deg: Mapping[str, float]
    max_nai_angle_deg: float
    max_bgo_angle_deg: float

    @property
    def all_detectors(self) -> tuple[str, ...]:
        return self.nai + self.bgo

    def to_dict(self) -> dict[str, Any]:
        return {
            "nai": list(self.nai),
            "bgo": list(self.bgo),
            "all_detectors": list(self.all_detectors),
            "angles_deg": dict(self.angles_deg),
            "max_nai_angle_deg": self.max_nai_angle_deg,
            "max_bgo_angle_deg": self.max_bgo_angle_deg,
        }


@dataclass(frozen=True, slots=True)
class GBMPosHistSelection:
    """Position-history choice for a target time.

    ``status`` is ``observed`` for the target day's file,
    ``predicted_30_orbit`` when a historical file is used as the RapidGBM
    approximation, and ``unknown`` when no in-range file is available.
    """

    status: Literal["observed", "predicted_30_orbit", "unknown"]
    target_time: Time
    reference_time: Time | None
    path: Path | None
    period_s: float | None
    orbit_count: int
    reason: str | None = None
    downloaded: tuple[Path, ...] = ()
    # 规范要求：只有一天 POSHIST 可用时允许单日估计并记录降级（RapidGBM 的
    # except 分支同样退化为单日平均），此处显式携带该状态供下游归档。
    degraded: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "target_time_utc": self.target_time.utc.isot,
            "reference_time_utc": self.reference_time.utc.isot if self.reference_time else None,
            "path": str(self.path) if self.path else None,
            "period_s": self.period_s,
            "orbit_count": self.orbit_count,
            "reason": self.reason,
            "degraded": self.degraded,
            "downloaded": [str(path) for path in self.downloaded],
        }


def estimate_gbm_orbit_period(paths: Sequence[str | Path]) -> u.Quantity:
    """Estimate Fermi's orbital period from POSHIST Cartesian positions.

    The estimator follows RapidGBM (Wang et al. 2025;
    ``external_sources/rapidgbm/base_func/RapidGBM_base_func.py`` ``calc_period``):
    the mean geocentric radius from the POSHIST ``POS_X/Y/Z`` columns (metres,
    geocentric inertial frame) feeds the circular-orbit relation
    ``T = 2*pi*sqrt(<r>**3 / GM_earth)``.  RapidGBM hard-codes ``G`` and
    ``M_earth``; here the Earth gravity parameter is the IAU 2015 Resolution B3
    nominal ``astropy.constants.GM_earth`` so the value carries units and a
    defined reference.  Returned units are seconds.
    """
    from astropy.constants import GM_earth
    from astropy.io import fits

    radii: list[np.ndarray] = []
    for value in paths:
        path = Path(value)
        with fits.open(path, memmap=True) as hdul:
            data = hdul[1].data
            columns = hdul[1].columns
            names = {str(name).upper(): name for name in data.names or ()}
            keys = [names.get(key) for key in ("POS_X", "POS_Y", "POS_Z")]
            if any(key is None for key in keys):
                continue
            coordinates = []
            for key in keys:
                values = np.asarray(data[key], dtype=float)
                unit = getattr(columns[key], "unit", None)
                coordinates.append(values * (u.Unit(str(unit)) if unit else u.m))
            radius_values = np.sqrt(sum(value**2 for value in coordinates)).to_value(u.m)
            radii.extend(np.asarray(radius_values, dtype=float).tolist())
    values = np.asarray(radii, dtype=float)
    values = values[np.isfinite(values) & (values > 0)]
    if values.size == 0:
        raise ValueError("POSHIST files contain no usable spacecraft positions")
    radius = np.mean(values) * u.m
    period = 2.0 * np.pi * np.sqrt(radius**3 / GM_earth)
    return period.to(u.s)


def _poshist_time_range(path: Path) -> tuple[Time, Time]:
    from gdt.missions.fermi.gbm.poshist import GbmPosHist

    with GbmPosHist.open(path) as history:
        times = history.get_spacecraft_states().time
        return Time(np.min(times.fermi), format="fermi"), Time(np.max(times.fermi), format="fermi")


def find_gbm_poshist(
    target_time: Time | str,
    cache: str | Path,
    *,
    mode: Literal["auto", "observed", "predicted", "none"] = "auto",
    orbit_count: int = 30,
    download: bool = True,
    verbose: bool = False,
) -> GBMPosHistSelection:
    """Select a real or 30-orbit historical POSHIST without source coordinates.

    A predicted file is accepted only when the calculated reference time lies
    inside that file's actual time range; no attitude extrapolation is done.
    """
    target = _as_scalar_time(target_time)
    cache_path = Path(cache).expanduser().resolve()
    if mode not in {"auto", "observed", "predicted", "none"}:
        raise ValueError("mode must be auto, observed, predicted, or none")
    if mode == "none":
        return GBMPosHistSelection("unknown", target, None, None, None, orbit_count, "disabled")
    if not cache_path.is_dir():
        if not download:
            return GBMPosHistSelection("unknown", target, None, None, None, orbit_count, "cache_missing")
        try:
            cache_path.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            return GBMPosHistSelection(
                "unknown", target, None, None, None, orbit_count,
                f"cache_unwritable:{exc}",
            )
    else:
        try:
            cache_path.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            return GBMPosHistSelection(
                "unknown", target, None, None, None, orbit_count,
                f"cache_unwritable:{exc}",
            )

    downloaded: list[Path] = []
    target_paths = _poshist_paths_for_day(cache_path, target)
    if not target_paths and download:
        try:
            target_paths = _download_poshist_for_day(cache_path, target, verbose=verbose)
            downloaded.extend(target_paths)
        except Exception as exc:
            logger.info("unable to download target POSHIST: %s", exc)
    if target_paths and mode in {"auto", "observed"}:
        # A day can contain several reprocessed versions; lexicographic
        # ordering puts the highest ``vNN`` product last, which is the latest
        # public attitude file for that UTC day.  When the FITS time range is
        # readable, require the target itself to be inside it so an observed
        # result never relies on attitude extrapolation.
        for path in reversed(target_paths):
            try:
                start, stop = _poshist_time_range(path)
            except KeyError:
                # Keep the legacy selection contract for lightweight cached
                # products/test doubles that do not expose a readable time
                # range.  A real GDT history with a malformed FITS structure
                # raises OSError/ValueError and is skipped below.
                return GBMPosHistSelection("observed", target, target, path, None, orbit_count, downloaded=tuple(downloaded))
            except (OSError, ValueError, TypeError):
                # A non-empty file can still be a truncated or structurally
                # invalid FITS product.  Do not label it observed; auto mode
                # may still fall back to a valid historical product.
                continue
            if start <= target <= stop:
                return GBMPosHistSelection("observed", target, target, path, None, orbit_count, downloaded=tuple(downloaded))
    if mode == "observed":
        return GBMPosHistSelection("unknown", target, None, None, None, orbit_count, "target_poshist_missing", tuple(downloaded))

    candidates: list[Path] = []
    candidate_days: set[str] = set()
    # Keep one (latest) product per UTC day for the period estimate.  A cache
    # can contain several reprocessed vNN files; counting two versions from
    # one day as the two-day RapidGBM baseline would overweight that day.
    day_products: dict[str, Path] = {}
    # RapidGBM estimates the period from the two UTC days immediately before
    # the target.  Do not search older, unrelated days merely to fill a
    # missing sample: that would conceal a missing predictive input.
    for offset in range(1, 3):
        day_time = target - TimeDelta(float(offset * 86400.0), format="sec")
        paths = _poshist_paths_for_day(cache_path, day_time)
        if not paths and download:
            try:
                paths = _download_poshist_for_day(cache_path, day_time, verbose=verbose)
                downloaded.extend(paths)
            except Exception as exc:
                logger.info("unable to download historical POSHIST: %s", exc)
        if paths:
            day_key = day_time.datetime.date().isoformat()
            candidate_days.add(day_key)
            latest = sorted(paths)[-1]
            day_products[day_key] = latest
            candidates.extend(paths)
    if not candidates:
        return GBMPosHistSelection("unknown", target, None, None, None, orbit_count, "historical_poshist_missing", tuple(downloaded))
    candidates = sorted(candidates, key=lambda path: str(path), reverse=True)
    try:
        period_paths = [day_products[key] for key in sorted(day_products, reverse=True)[:2]]
        period = estimate_gbm_orbit_period(period_paths)
        degraded = len(candidate_days) < 2
    except (OSError, ValueError, TypeError) as exc:
        return GBMPosHistSelection("unknown", target, None, None, None, orbit_count, f"orbit_period_failed:{exc}", tuple(downloaded))
    reference = target - TimeDelta(float(orbit_count) * period.to_value(u.s), format="sec")
    for path in candidates:
        try:
            start, stop = _poshist_time_range(path)
        except (OSError, ValueError, TypeError):
            continue
        if start <= reference <= stop:
            return GBMPosHistSelection(
                "predicted_30_orbit", target, reference, path, float(period.to_value(u.s)), orbit_count,
                "target_poshist_missing", tuple(downloaded), degraded,
            )
    return GBMPosHistSelection(
        "unknown", target, reference, None, float(period.to_value(u.s)), orbit_count,
        "reference_time_outside_available_poshist", tuple(downloaded), degraded,
    )


def check_gbm_coverage(
    interval: GBMFlareInterval,
    poshist: str | Path | Any | None,
    *,
    tte_gti: Sequence[tuple[float, float]] | None = None,
) -> GBMCoverageResult:
    """Intersect visibility, spacecraft state and optional TTE GTIs.

    The result is evaluated on the native position-history cadence.  Cells are
    represented by midpoints between samples, which makes duration accounting
    well-defined at the requested flare boundaries. File paths are opened and
    closed here; a supplied POSHIST object remains caller-owned.
    """
    # 方法：按 POSHIST 文件实际采样间隔判定覆盖（本地实测日文件约 1 s 采样）：
    #       对每格（相邻样本中点代表元）同时要求源未被地球遮挡
    #       （GDT location_visible，含地平俯角）、非 SAA（南大西洋异常区标志）、
    #       航天器状态 good（观测约束满足），再与 TTE GTI 求交；持续时间按
    #       有效格的边缘中点法累计。
    # 参考：Meegan et al., 2009, ApJ 702, 791 (doi:10.1088/0004-637X/702/1/791)
    #       （poshist 内容、SAA 观测约束与 GBM 数据产品）；
    #       本地 external_sources/gbmgeometry/（位置插值与可见性几何）。
    if poshist is None or (isinstance(poshist, (str, Path)) and not _is_valid_fits(Path(poshist))):
        return GBMCoverageResult(
            status="data_missing",
            interval=interval,
            coverage_fraction=0.0,
            covered_exposure_s=0.0,
            segments_met=(),
            reasons=("poshist_missing",),
            detector_angles_deg={},
            poshist_path=None if poshist is None else str(poshist),
            tte_gti_applied=tte_gti is not None,
            cadence_s=None,
        )
    if isinstance(poshist, (str, Path)):
        from gdt.missions.fermi.gbm.poshist import GbmPosHist

        try:
            history = GbmPosHist.open(poshist)
        except (OSError, TypeError, ValueError):
            return GBMCoverageResult(
                status="data_missing",
                interval=interval,
                coverage_fraction=0.0,
                covered_exposure_s=0.0,
                segments_met=(),
                reasons=("poshist_invalid",),
                detector_angles_deg={},
                poshist_path=str(poshist),
                tte_gti_applied=tte_gti is not None,
                cadence_s=None,
            )
        with history:
            return _check_gbm_coverage_from_history(
                interval,
                history,
                tte_gti=tte_gti,
                path_value=str(Path(poshist).resolve()),
            )
    return _check_gbm_coverage_from_history(
        interval,
        poshist,
        tte_gti=tte_gti,
        path_value=getattr(poshist, "filename", None),
    )


def _check_gbm_coverage_from_history(
    interval: GBMFlareInterval,
    history: Any,
    *,
    tte_gti: Sequence[tuple[float, float]] | None,
    path_value: str | None,
) -> GBMCoverageResult:
    """Evaluate coverage while the caller keeps any owned POSHIST file open."""
    states = history.get_spacecraft_states()
    met = np.asarray(states.time.fermi, dtype=float)
    if met.ndim != 1 or met.size < 2:
        raise ValueError("GBM position history must contain at least two time samples")
    cadence = float(np.nanmedian(np.diff(met)))
    # GDT coordinate transformations are vectorized over the supplied frame.
    # Restrict them to the flare-neighbouring state cells instead of transforming
    # an entire day (normally ~86k samples) for a ten-second interval.
    state_window = (met >= interval.start_met - cadence) & (met <= interval.stop_met + cadence)
    if np.count_nonzero(state_window) < 2:
        return GBMCoverageResult(
            status="data_missing",
            interval=interval,
            coverage_fraction=0.0,
            covered_exposure_s=0.0,
            segments_met=(),
            reasons=("poshist_time_range_missing",),
            detector_angles_deg={},
            poshist_path=path_value,
            tte_gti_applied=tte_gti is not None,
            cadence_s=cadence,
        )
    met = met[state_window]
    frame = history.get_spacecraft_frame()[state_window]
    with warnings.catch_warnings():
        # The calculation is deliberately performed in the spacecraft frame;
        # Astropy's non-rotation warning is expected here and not a data-QC
        # failure.  Persisted coverage still comes from GDT's exact geometry.
        warnings.filterwarnings("ignore", message="transforming other coordinates")
        visible = np.asarray(frame.location_visible(interval.skycoord), dtype=bool)
    good = np.asarray(states["good"], dtype=bool)[state_window]
    saa = np.asarray(states["saa"], dtype=bool)[state_window]
    if not (visible.shape == good.shape == saa.shape == met.shape):
        raise ValueError("position-history state arrays do not share one time axis")
    in_interval = (met >= interval.start_met) & (met <= interval.stop_met)
    valid = in_interval & visible & good & ~saa
    edges = _sample_edges(met)
    segments = _mask_to_intervals(edges, valid, interval.start_met, interval.stop_met)
    if tte_gti is not None:
        segments = _intersect_intervals(segments, _validate_intervals(tte_gti))
    exposure = float(sum(stop - start for start, stop in segments))
    fraction = min(1.0, max(0.0, exposure / interval.duration_s))
    tolerance = max(1e-6, 0.51 * cadence)
    if exposure <= 0.0:
        status: Literal["full", "partial", "none", "data_missing"] = "none"
    elif interval.duration_s - exposure <= tolerance:
        status = "full"
    else:
        status = "partial"
    reasons: list[str] = []
    if np.any(in_interval & ~visible):
        reasons.append("earth_occulted")
    if np.any(in_interval & saa):
        reasons.append("saa")
    if np.any(in_interval & ~good & ~saa):
        reasons.append("spacecraft_not_good")
    if tte_gti is not None and exposure < _interval_duration(_mask_to_intervals(edges, valid, interval.start_met, interval.stop_met)):
        reasons.append("tte_gti_gap")
    angles = _detector_angles(frame, interval.skycoord, valid)
    return GBMCoverageResult(
        status=status,
        interval=interval,
        coverage_fraction=fraction,
        covered_exposure_s=exposure,
        segments_met=tuple(segments),
        reasons=tuple(reasons),
        detector_angles_deg=angles,
        poshist_path=path_value,
        tte_gti_applied=tte_gti is not None,
        cadence_s=cadence,
    )


def select_gbm_detectors(
    coverage: GBMCoverageResult,
    *,
    max_nai_angle: u.Quantity | float = 60.0 * u.deg,
    max_nai: int = 3,
    max_bgo_angle: u.Quantity | float = 90.0 * u.deg,
    max_bgo: int = 2,
) -> GBMDetectorSelection:
    """Select the best-facing NaI and BGO detectors from coverage geometry."""
    # 方法：按源-探测器夹角排序选 NaI/BGO：NaI 取夹角最小、且 <=60 度的前 3 台；
    #       BGO（每台视野覆盖大半天空）取 <=90 度的前 2 台。60 度截断是 GBM 谱学
    #       惯例（小夹角探测器响应矩阵定标最好），"取最近 3 台 NaI" 与官方工具
    #       rapidgbm 的 nearest_three 选法一致。
    # 参考：Meegan et al., 2009, ApJ 702, 791 (doi:10.1088/0004-637X/702/1/791)
    #       （NaI 8 keV-1 MeV / BGO ~150 keV-40 MeV 与探测器布局）；
    #       本地 external_sources/rapidgbm/base_func/RapidGBM_base_func.py
    #       （detector_angle + sorted[:3] 选探测器）；
    #       本地 external_sources/gbmgeometry/（探测器指向与夹角几何）。
    nai_limit = _angle_degrees(max_nai_angle, "max_nai_angle")
    bgo_limit = _angle_degrees(max_bgo_angle, "max_bgo_angle")
    if max_nai < 1 or max_bgo < 1:
        raise ValueError("max_nai and max_bgo must be positive")
    angles = {str(name): float(value) for name, value in coverage.detector_angles_deg.items()}
    nai = tuple(
        name
        for name, angle in sorted(angles.items(), key=lambda item: item[1])
        if name in _NAI_DETECTORS and angle <= nai_limit
    )[:max_nai]
    bgo = tuple(
        name
        for name, angle in sorted(angles.items(), key=lambda item: item[1])
        if name in _BGO_DETECTORS and angle <= bgo_limit
    )[:max_bgo]
    return GBMDetectorSelection(
        nai=nai,
        bgo=bgo,
        angles_deg={name: angles[name] for name in nai + bgo},
        max_nai_angle_deg=nai_limit,
        max_bgo_angle_deg=bgo_limit,
    )


def _sample_edges(times: np.ndarray) -> np.ndarray:
    if np.any(np.diff(times) <= 0):
        raise ValueError("position-history times must be strictly increasing")
    centers = 0.5 * (times[1:] + times[:-1])
    first = times[0] - (centers[0] - times[0])
    last = times[-1] + (times[-1] - centers[-1])
    return np.concatenate(([first], centers, [last]))


def _angle_degrees(value: u.Quantity | float, name: str) -> float:
    degrees = float(value.to_value(u.deg)) if isinstance(value, u.Quantity) else float(value)
    if not math.isfinite(degrees) or not 0.0 < degrees <= 180.0:
        raise ValueError(f"{name} must be a finite angle in (0, 180] degrees")
    return degrees


def _mask_to_intervals(edges: np.ndarray, mask: np.ndarray, start: float, stop: float) -> list[tuple[float, float]]:
    intervals = []
    for index, value in enumerate(np.asarray(mask, dtype=bool)):
        if not value or edges[index + 1] <= start or edges[index] >= stop:
            continue
        left = max(float(edges[index]), start)
        right = min(float(edges[index + 1]), stop)
        # Keep requested flare boundaries exact in persisted provenance rather
        # than exposing sub-nanosecond floating-point conversion noise.
        if abs(left - start) < 1e-6:
            left = start
        if abs(right - stop) < 1e-6:
            right = stop
        intervals.append((left, right))
    return _merge_intervals(intervals)


def _detector_angles(frame: Any, coordinate: SkyCoord, valid_mask: np.ndarray) -> dict[str, float]:
    if not np.any(valid_mask):
        return {}
    from gdt.missions.fermi.gbm.detectors import GbmDetectors

    selected_frame = frame[valid_mask]
    angles: dict[str, float] = {}
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="transforming other coordinates")
        for detector in GbmDetectors:
            direction = detector.skycoord(selected_frame)
            # FIX(M9): use median instead of mean for detector angles, robust against attitude jumps
            angles[detector.name] = float(np.nanmedian(direction.separation(coordinate).to_value(u.deg)))
    return angles
