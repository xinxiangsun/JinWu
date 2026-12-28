"""Spacecraft history, visibility intervals and detector selection."""

from __future__ import annotations

from contextlib import closing, nullcontext
from dataclasses import asdict, dataclass, replace
from datetime import timedelta
from functools import reduce
import logging
import math
from pathlib import Path
from typing import Any, Literal, Mapping, Sequence
import warnings

import astropy.units as u
from astropy.coordinates import SkyCoord
from astropy.time import TimeDelta
import numpy as np

from jinwu.time import Time, scalar_time
from jinwu.utils.provenance import sha256_file
from jinwu.localization import CoverageResult, SkyFootprint, SkyMapData, refined_probabilities, spherical_cap_moc

from ..detectors import BGO_DETECTORS as _BGO_DETECTORS
from ..detectors import NAI_DETECTORS as _NAI_DETECTORS
from .archive import _download_poshist_for_day, _is_valid_fits, _poshist_paths_for_day, _utc_date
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
    degraded: bool = False
    period_paths: tuple[Path, ...] = ()
    diagnostics: tuple[str, ...] = ()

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
            "diagnostics": list(self.diagnostics),
            **({"period_paths": [str(p) for p in self.period_paths]} if self.period_paths else {}),
            "downloaded": [str(path) for path in self.downloaded],
        }


def _mean_radius_samples(path: Path) -> tuple[float, int]:
    """Sum and count usable geocentric radii in metres without concatenating daily arrays."""
    from astropy.io import fits

    with fits.open(path, memmap=True) as hdul:
        hdu = hdul[1]
        if not {"POS_X", "POS_Y", "POS_Z"} <= set(hdu.columns.names):
            return 0., 0
        xyz = [np.asarray(hdu.data[key], float) * u.Unit(hdu.columns[key].unit or "m").to(u.m)
               for key in ("POS_X", "POS_Y", "POS_Z")]
        radii = np.linalg.norm(xyz, axis=0)
        valid = radii[np.isfinite(radii) & (radii > 0)]
        return float(valid.sum()), int(valid.size)


def _period(samples):
    from astropy.constants import GM_earth

    total, count = np.sum(samples, axis=0) if samples else (0, 0)
    if not count:
        raise ValueError("POSHIST files contain no usable spacecraft positions")
    return (2 * np.pi * np.sqrt((total / count * u.m)**3 / GM_earth)).to(u.s)


def estimate_gbm_orbit_period(paths: Sequence[str | Path]) -> u.Quantity:
    """Estimate Fermi's orbital period from POSHIST Cartesian positions.

    The estimator follows RapidGBM (Wang et al. 2025, arXiv:2506.20532):
    the mean geocentric radius from the POSHIST ``POS_X/Y/Z`` columns (metres,
    geocentric inertial frame) feeds the circular-orbit relation
    ``T = 2*pi*sqrt(<r>**3 / GM_earth)``.  RapidGBM hard-codes ``G`` and
    ``M_earth``; here the Earth gravity parameter is the IAU 2015 Resolution B3
    nominal ``astropy.constants.GM_earth`` so the value carries units and a
    defined reference.  Returned units are seconds.
    """
    return _period([_mean_radius_samples(Path(p)) for p in paths])


def _poshist_sample(times, met, max_gap):
    """Return the nearest flag index, checking the full interpolation bracket in MET seconds."""
    gap_s = float(u.Quantity(max_gap, u.s).to_value(u.s))
    if not np.isfinite(gap_s) or gap_s <= 0:
        raise ValueError("max_interpolation_gap must be a finite positive duration")
    if not times.size or not np.isfinite(times).all() or np.any(np.diff(times) <= 0):
        raise ValueError("POSHIST times must be finite and strictly increasing")
    # Converting a tabulated MET through Astropy can move it by a few
    # picoseconds. Resolve those representation round trips at the endpoints.
    i = int(np.searchsorted(times, met))
    for slot in (i, i - 1):
        if 0 <= slot < times.size and abs(times[slot] - met) <= max(1.e-9, 2 * abs(np.spacing(met))):
            return slot
    if not times[0] <= met <= times[-1]:
        raise ValueError("requested time lies outside POSHIST validity; extrapolation is not allowed")
    width = times[i] - times[i - 1]
    if width > gap_s + max(1.e-9, 2 * abs(np.spacing(met))):
        raise ValueError(f"POSHIST interpolation spans {width:.3f} s, exceeding max_interpolation_gap={gap_s:g} s")
    return i - 1 if met - times[i-1] <= times[i] - met else i


def _validate_poshist(path, when, max_gap):
    """Reject bad time support, invalid position or attitude before calling a product observed."""
    from astropy.io import fits

    with fits.open(path, memmap=True) as hdus:
        rows = hdus[1].data
        times = np.asarray(rows["SCLK_UTC"], float)
        met = float(when.to_value("fermi"))
        i = _poshist_sample(times, met, max_gap)
        exact = abs(times[i] - met) <= max(1.e-9, 2 * abs(np.spacing(met)))
        bracket = [i] if exact else [i, i + (1 if times[i] < met else -1)]
        for keys in (("POS_X", "POS_Y", "POS_Z"), ("QSJ_1", "QSJ_2", "QSJ_3", "QSJ_4")):
            values = np.array([rows[k][bracket] for k in keys])
            if not np.isfinite(values).all() or np.any(np.linalg.norm(values, axis=0) == 0):
                raise ValueError("invalid POSHIST position or quaternion")
        if not np.isfinite(rows["FLAGS"][bracket]).all():
            raise ValueError("missing POSHIST flags")


def find_gbm_poshist(
    target_time: Time | str,
    cache: str | Path,
    *,
    mode: Literal["auto", "observed", "predicted", "none"] = "auto",
    orbit_count: int = 30,
    download: bool = True,
    verbose: bool = False,
    max_interpolation_gap: u.Quantity = 5 * u.s,
    allow_proxy_dns: bool = False,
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
    gap = u.Quantity(max_interpolation_gap, u.s).to_value(u.s)
    if not np.isfinite(gap) or gap <= 0 or orbit_count < 1:
        raise ValueError("max_interpolation_gap and orbit_count must be positive")
    downloaded = []
    by_day = {}
    errors = []

    def products(when):
        day = _utc_date(when)
        if day not in by_day:
            paths = _poshist_paths_for_day(cache_path, when)
            if download and (not paths or day == _utc_date(target)):
                try:
                    latest = _download_poshist_for_day(cache_path, when, verbose=verbose,
                                                       allow_proxy_dns=allow_proxy_dns)
                    downloaded.extend(path for path in latest if path not in paths)
                    paths = sorted(set(paths).union(latest))
                except (OSError, ValueError, RuntimeError) as exc:
                    errors.append(f"{day}: {exc}")
                    logger.info("unable to refresh POSHIST: %s", exc)
            by_day[day] = list(reversed(paths))
        return by_day[day]

    def covering(when):
        for path in products(when):
            try:
                _validate_poshist(path, when, max_interpolation_gap)
                return path
            except (KeyError, IndexError, OSError, ValueError, TypeError) as exc:
                errors.append(f"{path.name}: {exc}")
        return None

    def result(status, reason, *, reference=None, path=None, period=None, samples=()):
        return GBMPosHistSelection(
            status, target, reference, path, period, orbit_count, reason, tuple(downloaded),
            len(samples) == 1, tuple(samples), tuple(errors),
        )

    if mode != "predicted":
        if path := covering(target):
            return result("observed", None, reference=target, path=path)
        if mode == "observed":
            return result("unknown", "target_poshist_missing")

    # Calendar days, including across a leap second. Use only one valid version
    # from each of the two preceding days. No substitution from an older orbit.
    today = _utc_date(target)
    samples = {}
    for offset in (1, 2):
        day = Time((today - timedelta(days=offset)).isoformat(), scale="utc")
        for path in products(day):
            try:
                radii = _mean_radius_samples(path)
            except (KeyError, IndexError, OSError, TypeError, ValueError) as exc:
                errors.append(f"{path.name}: {exc}")
                continue
            if radii[1]:
                samples[path] = radii
                break
    if not samples:
        return result("unknown", "historical_poshist_missing")
    period = _period(list(samples.values()))
    reference = target - orbit_count * period
    path = None if mode == "predicted" and _utc_date(reference) == today else covering(reference)
    reason = "prediction_requested" if mode == "predicted" else "target_poshist_missing"
    return result("predicted_30_orbit" if path else "unknown",
                  reason if path else "reference_time_outside_available_poshist",
                  reference=reference, path=path, period=period.to_value(u.s), samples=samples)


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


def gbm_regions_at(state, order, *, max_nai_angle=60., max_bgo_angle=90.):
    """Build geometric, state and detector MOCs and record the cap methods.

    Supply a serialized GBMGeometryState, a HEALPix order and angular cuts
    in degrees. The state gate uses POSHIST flags, never a TTE exposure.
    """
    from mocpy import MOC

    if not (0 < max_nai_angle <= 180 and 0 < max_bgo_angle <= 180):
        raise ValueError("detector angles must be in (0, 180] degrees")
    methods = {}

    def cap(name, ra, dec, radius):
        center = SkyCoord(ra, dec, unit="deg", frame="icrs")
        moc, methods[name] = spherical_cap_moc(center, radius * u.deg, max_depth=order)
        return moc

    visible = cap("Earth", state["nadir_ra_deg"], state["nadir_dec_deg"],
                  state["earth_angular_radius_deg"]).complement()
    if state["good"] and not state["saa"]:
        if not state["detector_pointings"]:
            raise ValueError("no detector pointings")
        cones = (cap(name, ra, dec, max_nai_angle if name.startswith("n") else max_bgo_angle)
                 for name, (ra, dec) in state["detector_pointings"].items())
        detectors = reduce(MOC.union, cones).intersection(visible)
        usable = visible
    else:
        detectors = usable = MOC.new_empty(max_depth=order)
    return {"GBM_geometric": visible, "GBM_state": usable, "GBM": detectors}, methods


def gbm_footprint(geometry, *, order=10, max_nai_angle=60.0, max_bgo_angle=90.0):
    """Build a GBM footprint without a GW map. Cuts are in degrees."""
    state = geometry.to_dict()
    masks, methods = gbm_regions_at(state, order, max_nai_angle=max_nai_angle, max_bgo_angle=max_bgo_angle)
    return SkyFootprint(
        "GBM", masks["GBM"], kind="gbm_detectors", source=str(geometry.poshist_path or geometry.source),
        valid_at=geometry.reference_time if geometry.reference_time is not None else geometry.time,
        metadata=dict(state, predicted=geometry.source == "predicted", geometry_methods=methods,
                      max_nai_angle_deg=max_nai_angle, max_bgo_angle_deg=max_bgo_angle),
    )


def with_gbm_integrals(result, masks, integrals, methods):
    """Bind all three reported probabilities to the same final GBM masks.

    Used both in the stand-alone calculation and when a joint boundary
    requires more refinement than GBM alone.
    """
    predicted = result.status == "predicted_30_orbit"

    def region(key, label, kind):
        info = dict(instrument="GBM", moc_order=integrals[key].order, integral=integrals[key].to_dict(),
                    predicted=predicted, reference_time_utc=result.reference_time.utc.isot)
        if key == "GBM":
            info.update(detector_centers=result.metadata["detector_centers"],
                        angles_deg=result.metadata["detector_angles_deg"])
        return SkyFootprint(label, masks[key], kind=kind, source=result.source,
                            valid_at=result.target_time, metadata=info)

    return replace(
        result, probability=integrals["GBM"].value,
        geometric_probability=integrals["GBM_geometric"].value,
        geometry_probability=integrals["GBM_geometric"].value,
        state_probability=integrals["GBM_state"].value,
        footprint=region("GBM", "GBM detector visibility", "gbm_detectors"),
        geometry_footprint=region("GBM_geometric", "GBM geometric visibility", "gbm_geometry"),
        state_footprint=region("GBM_state", "GBM state-filtered visibility", "gbm_state"),
        metadata=dict(result.metadata, geometry_methods=methods,
                      geometry_integral=integrals["GBM_geometric"].to_dict(),
                      state_integral=integrals["GBM_state"].to_dict(),
                      detector_integral=integrals["GBM"].to_dict()),
    )


def _pixel_check(skymap, frame, state, nai, bgo):
    """Independent GDT comparison on the native map centers, never a substitute integral."""
    coords = skymap.skycoord
    angles = {}
    mask = np.zeros(len(coords), dtype=bool)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="transforming other coordinates")
        visible = np.asarray(frame.location_visible(coords), dtype=bool)
        for name in state["detector_pointings"]:
            values = np.asarray(frame.detector_angle(name, coords).to_value(u.deg))
            angles[name] = float(values.min())
            mask |= values <= (nai if name.startswith("n") else bgo)
    usable = visible & bool(state["good"] and not state["saa"])
    checks = {k: float(skymap.pixel_probability[m].sum()) for k, m in
              (("geometry", visible), ("state", usable), ("detector", usable & mask))}
    return checks, angles, int(visible.sum())


def gbm_coverage_for_skymap(
    skymap: SkyMapData,
    target_time: Any,
    cache: str | Path,
    *,
    mode: Literal["auto", "observed", "predicted", "none"] = "auto",
    download: bool = True,
    max_nai_angle: float = 60.0,
    max_bgo_angle: float = 90.0,
    order_start: int = 10,
    order_max: int = 13,
    tolerance: float = 1e-3,
    max_interpolation_gap: u.Quantity = 5 * u.s,
    selection: GBMPosHistSelection | None = None,
    allow_proxy_dns: bool = False,
) -> CoverageResult:
    """Integrate a normalized HEALPix map at target_time over state-filtered GBM MOCs.

    Angular cuts are in degrees. The interpolation limit is a time Quantity.
    A caller that has already resolved a target-day or 30-orbit POSHIST can
    supply the selection to avoid a second download. Return geometry-only,
    state-gated and detector probabilities with GDT pixel-center checks.
    """
    from gdt.missions.fermi.gbm.poshist import GbmPosHist

    from .poshist import read_gbm_geometry

    if not np.isclose(skymap.total_probability, 1., atol=1e-10, rtol=0):
        raise ValueError("require a normalized sky map")
    target = scalar_time(target_time)
    if selection is None:
        selection = find_gbm_poshist(target, cache, mode=mode, download=download,
                                     max_interpolation_gap=max_interpolation_gap, allow_proxy_dns=allow_proxy_dns)
    elif abs((target - selection.target_time).sec) > 1e-6:
        raise ValueError("POSHIST selection is for a different target time")
    reference = selection.reference_time
    poshist = selection.to_dict()
    result = CoverageResult("GBM", "unknown", None, source=str(selection.path) if selection.path else None,
                            reference_time=reference, target_time=target,
                            metadata={"poshist": poshist, "coverage_basis": "unknown"})
    if selection.path is None or reference is None:
        return replace(result, reasons=(selection.reason or "poshist_missing",))
    try:
        poshist["sha256"] = sha256_file(selection.path)
        predicted = selection.status == "predicted_30_orbit"
        if predicted:
            poshist["assumption"] = "Repeat historical attitude, Earth and SAA after 30 orbits; no maneuver or rocking change."
            poshist["period_sha256"] = {
                str(p): poshist["sha256"] if p == selection.path else sha256_file(p)
                for p in selection.period_paths
            }
        history = GbmPosHist.open(selection.path)
        with closing(history) if hasattr(history, "close") else nullcontext(history):
            geometry = read_gbm_geometry(history, reference, source="predicted" if predicted else "real",
                                         reference_time=reference, max_interpolation_gap=max_interpolation_gap)
            centers = {k: [float(ra), float(dec)] for k, ra, dec in geometry.detector_pointings}
            state = dict(geometry.to_dict(), detector_pointings=centers, good=geometry.good, saa=geometry.saa,
                         nadir_ra_deg=float(geometry.nadir.ra.deg), nadir_dec_deg=float(geometry.nadir.dec.deg),
                         earth_angular_radius_deg=geometry.earth_angular_radius_deg, poshist_path=str(selection.path))
            states = history.get_spacecraft_states()
            index = int(np.argmin(abs(states.time.fermi - reference.fermi)))
            state_sample = states.time[index].utc
            state_sample.precision = 6
            state.update(saa_sample_utc=state_sample.isot, saa_offset_s=float((state_sample - reference).sec))
            change = np.flatnonzero(np.asarray(states["saa"])[index + 1:] != geometry.saa)
            next_saa = None
            if change.size:
                end = index + 1 + int(change[0])
                offsets = (states.time[end - 1:end + 1] - reference).sec
                next_saa = {"saa": not geometry.saa, "reference_offsets_s": offsets.tolist()}
            frame = history.get_spacecraft_frame().at(reference)
            checks, angles, count = _pixel_check(skymap, frame, state, max_nai_angle, max_bgo_angle)

        methods = {}

        def regions(order):
            masks, current = gbm_regions_at(state, order, max_nai_angle=max_nai_angle, max_bgo_angle=max_bgo_angle)
            methods.update(current)
            return masks

        masks, integrals = refined_probabilities(
            skymap, regions, order_start=order_start, order_max=order_max, tolerance=tolerance,
        )
    except (OSError, ValueError, KeyError, TypeError, IndexError, AttributeError, RuntimeError) as exc:
        return replace(result, reasons=(f"geometry_failed:{exc}",))
    reasons = tuple(reason for reason, applies in (
        ("earth_occulted", count < len(skymap.uniq)), ("saa", geometry.saa),
        ("spacecraft_not_good", not geometry.good)) if applies)
    metadata = dict(
        poshist=poshist, state_index=index, next_saa_transition=next_saa, coverage_basis="poshist_geometry_only",
        earth_visible_pixels=count, detector_centers=centers, detector_angles_deg=angles, geometry_state=state,
        earth_center="GCRS direction transformed to ICRS", mask_probabilities=checks, refinement_notes=[],
        max_nai_angle_deg=max_nai_angle, max_bgo_angle_deg=max_bgo_angle,
    )
    return with_gbm_integrals(replace(result, status=selection.status, metadata=metadata, reasons=reasons),
                              masks, integrals, methods)
