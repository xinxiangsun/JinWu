"""Read local HEALPix maps and work with their normalized NESTED pixels.

Basic I/O and pixel vectors require only astropy-healpix. MOC operations
are imported on demand. Transport and alert provenance stay with callers.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, BinaryIO, Callable

import astropy.units as u
import numpy as np
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.table import QTable, Table

__all__ = ["SkyMapData", "load_skymap", "load_skymap_with_table", "sky_map_pixel_vectors", "match_positions", "pixel_indices",
           "sky_map_footprint", "credible_region", "credible_region_stats",
           "probability_in_footprint", "refined_probability", "refined_probabilities", "ProbabilityIntegral"]

#: HEALPix order up to which a coarse native cell is subdivided with constant
#: density when a caller needs unit vectors per pixel (matches the GBM
#: targeted-search default; finer cells keep their original mass).
DEFAULT_VECTOR_ORDER = 6


@dataclass(frozen=True, slots=True)
class SkyMapData:
    """Normalized HEALPix probability map (nested UNIQ, density in sr^-1).

    ``uniq`` is the nested HEALPix UNIQ index (``4*4**level + ipix``);
    ``prob_density_sr`` is in sr^-1; ``pixel_probability`` is density times
    pixel area and sums to ``total_probability`` (1.0 when normalized).
    ``ordering`` records the original FITS ORDERING card.
    """

    uniq: Any
    levels: Any
    ipix: Any
    prob_density_sr: Any
    pixel_area_sr: Any
    pixel_probability: Any
    ordering: str = "NUNIQ"
    source: str | None = None
    total_probability: float = field(init=False)

    def __post_init__(self) -> None:
        """规范化数组并检查概率字段 / Coerce and validate map columns.

        各字段须为同形状非空一维数组；密度、面积和概率按各自规则校验。
        记录概率总和，但不在此自动归一化或核验 UNIQ 与像素层级的对应。
        Require equally shaped, nonempty 1-D columns and valid density, area,
        and mass. Store the total; do not normalize or cross-check UNIQ encoding.
        """
        uniq = np.asarray(self.uniq, dtype=np.uint64)
        levels = np.asarray(self.levels, dtype=np.int64)
        ipix = np.asarray(self.ipix, dtype=np.int64)
        density = np.asarray(self.prob_density_sr, dtype=float)
        area = np.asarray(self.pixel_area_sr, dtype=float)
        prob = np.asarray(self.pixel_probability, dtype=float)
        shapes = {a.shape for a in (uniq, levels, ipix, density, area, prob)}
        if len(shapes) != 1:
            raise ValueError("sky-map columns must have identical shapes")
        if uniq.ndim != 1 or uniq.size == 0:
            raise ValueError("sky map must contain at least one pixel")
        if np.any(~np.isfinite(density)) or np.any(density < 0):
            raise ValueError("probability density must be finite and non-negative")
        if np.any(~np.isfinite(area)) or np.any(area <= 0):
            raise ValueError("pixel areas must be finite and positive")
        if np.any(~np.isfinite(prob)) or np.any(prob < 0):
            raise ValueError("pixel probabilities must be finite and non-negative")
        total = float(np.sum(prob))
        if not np.isfinite(total) or total <= 0:
            raise ValueError("sky map has no positive probability")
        object.__setattr__(self, "uniq", uniq)
        object.__setattr__(self, "levels", levels)
        object.__setattr__(self, "ipix", ipix)
        object.__setattr__(self, "prob_density_sr", density)
        object.__setattr__(self, "pixel_area_sr", area)
        object.__setattr__(self, "pixel_probability", prob)
        object.__setattr__(self, "total_probability", total)

    @property
    def max_level(self) -> int:

        return int(np.max(np.asarray(self.levels)))

    @property
    def skycoord(self) -> SkyCoord:
        """Return the center of every pixel as an ICRS coordinate."""
        import astropy_healpix as ah

        levels = np.asarray(self.levels, dtype=int)
        ipix = np.asarray(self.ipix, dtype=np.int64)
        ra = np.empty(levels.size, dtype=float)
        dec = np.empty(levels.size, dtype=float)
        for level in np.unique(levels):
            indices = np.flatnonzero(levels == level)
            hp = ah.HEALPix(nside=ah.level_to_nside(int(level)), order="nested", frame="icrs")
            coordinates = hp.healpix_to_skycoord(ipix[indices])
            ra[indices] = np.asarray(coordinates.ra.deg, dtype=float)
            dec[indices] = np.asarray(coordinates.dec.deg, dtype=float)
        return SkyCoord(ra, dec, unit="deg", frame="icrs")

    def to_multiorder_table(self) -> Table:
        """Expose UNIQ and density in sr⁻¹ to MOC operations without copying pixels."""
        return Table({"UNIQ": self.uniq, "PROBDENSITY": self.prob_density_sr}, copy=False)


def _unit_density(values: Any) -> np.ndarray:
    """将角概率密度换算为 sr^-1 / Convert probability density to sr^-1.

    无单位数组按 sr^-1 解释；带单位值必须与逆立体角等价，否则报错。
    Bare arrays are interpreted as sr^-1. Unit-bearing input must convert to
    inverse solid angle; unsupported units raise ValueError.
    """
    unit = getattr(values, "unit", None)
    if unit is None:
        return np.asarray(values, dtype=float)
    quantity = u.Quantity(values)
    if quantity.unit.is_equivalent(u.sr**-1):
        return quantity.to_value(u.sr**-1)
    if quantity.unit.is_equivalent(u.deg**-2):
        return quantity.to_value(u.sr**-1)
    raise ValueError(f"unsupported sky-map density unit: {quantity.unit}")


def _density_column(table_hdu: Any, name: Any) -> np.ndarray:
    """读取并换算 FITS 密度列 / Read a FITS density column in sr^-1.

    有 TUNIT 时按列单位换算，无 TUNIT 时按 sr^-1；返回浮点数组。
    Honor a present TUNIT card; otherwise assume sr^-1. Return a float array.
    """
    values = np.asarray(table_hdu.data[name], dtype=float)
    unit = getattr(table_hdu.columns[name], "unit", None)
    if unit:
        values = _unit_density(values * u.Unit(str(unit)))
    return values


def _finish(uniq, levels, ipix, density, area, *, ordering, source, normalize) -> SkyMapData:
    """从像素密度构造概率图 / Build a probability map from density and area.

    density 单位 sr^-1，area 单位 sr；概率质量为两者乘积。normalize=True
    且总概率为正时，同时缩放质量与密度；最终交给 SkyMapData 校验。
    Density is sr^-1 and area is sr; mass is their product. Normalize both
    mass and density when requested and the total is positive, then validate
    through SkyMapData. Input/source/order metadata are preserved.
    """
    density = np.asarray(density, dtype=float)
    area = np.asarray(area, dtype=float)
    probability = density * area
    if normalize:
        total = float(probability.sum())
        if total > 0:
            probability = probability / total
            density = probability / area
    return SkyMapData(
        uniq=uniq, levels=levels, ipix=ipix,
        prob_density_sr=density, pixel_area_sr=area, pixel_probability=probability,
        ordering=ordering, source=source,
    )


def _load_skymap(
    source: str | Path | BinaryIO,
    *,
    normalize: bool,
    source_name: str | None = None,
    include_table: bool = False,
) -> tuple[SkyMapData, Table | None]:
    import astropy_healpix as ah

    if hasattr(source, "read"):
        fileobj = source
        label = source_name or str(getattr(source, "name", "<stream>"))
    else:
        local_path = Path(source).expanduser().resolve()
        if not local_path.is_file():
            raise FileNotFoundError(local_path)
        fileobj = local_path
        label = source_name or str(local_path)
    with fits.open(fileobj, memmap=False) as hdul:
        table_hdu = next(
            (hdu for hdu in hdul[1:] if getattr(hdu, "data", None) is not None), None
        )
        if table_hdu is None:
            raise ValueError(f"no HEALPix table found in {label}")
        names = {str(n).upper(): n for n in table_hdu.columns.names}
        header = table_hdu.header
        primary_header = hdul[0].header
        coords = header.get("COORDSYS", primary_header.get("COORDSYS", "C"))
        if str(coords).upper() not in {"C", "ICRS", "EQUATORIAL"}:
            raise ValueError(f"expected an equatorial HEALPix map, got COORDSYS={coords}")
        raw_table = Table(table_hdu.data, copy=True) if include_table else None

        # ---- Multi-order map (NUNIQ / PROBDENSITY) ----
        if "UNIQ" in names and "PROBDENSITY" in names:
            uniq = np.asarray(table_hdu.data[names["UNIQ"]])
            if uniq.dtype.kind not in "iu" or np.any(uniq < 4) or np.any(uniq >= 1 << 62):
                raise ValueError("NUNIQ indices must be at least 4 and at most order 29")
            uniq = uniq.astype(np.int64, copy=False)
            # Older astropy-healpix rounds log2 up at the last pixels of orders
            # 24–29. Use integer boundaries there without pulling LAL into core.
            if np.any(uniq >= 4**25):
                starts = 4 << (2 * np.arange(30, dtype=np.int64))
                levels = np.searchsorted(starts, uniq, side="right") - 1
                ipix = uniq - starts[levels]
            else:
                levels, ipix = ah.uniq_to_level_ipix(uniq)
            _nested_ranges(levels, ipix)
            uniq_raw = uniq.astype(np.uint64, copy=False)
            density = _density_column(table_hdu, names["PROBDENSITY"])
            area = ah.nside_to_pixel_area(ah.level_to_nside(levels)).to_value(u.sr)
            return _finish(
                uniq_raw, levels, ipix, density, area,
                ordering="NUNIQ", source=label, normalize=normalize,
            ), raw_table

        # ---- Flat map (PROB or PROBDENSITY) ----
        prob_name = names.get("PROB") or names.get("PROBABILITY")
        density_name = names.get("PROBDENSITY")
        if prob_name is None and density_name is None:
            raise ValueError("HEALPix table must contain PROB or PROBDENSITY")
        values = np.asarray(table_hdu.data[prob_name or density_name], dtype=float).ravel()
        nside = int(header.get("NSIDE", primary_header.get("NSIDE", 0)))
        if nside <= 0:
            nside = int(round(float(np.sqrt(values.size / 12.0))))
        if 12 * nside * nside != values.size:
            raise ValueError("NSIDE does not match flat HEALPix map length")
        if nside & (nside - 1):
            raise ValueError("HEALPix NSIDE must be a power of two")
        ordering = str(header.get("ORDERING", primary_header.get("ORDERING", "RING"))).upper()
        if not (ordering.startswith("RING") or ordering.startswith("NEST")):
            raise ValueError(f"unsupported HEALPix ordering: {ordering}")
        ipix = np.arange(values.size, dtype=np.int64)
        if ordering.startswith("RING"):
            hp = ah.HEALPix(nside=nside, order="nested", frame="icrs")
            ipix = np.asarray(hp.ring_to_nested(ipix), dtype=np.int64)
        level = int(round(float(np.log2(nside))))
        levels = np.full(values.size, level, dtype=np.int64)
        uniq = (4 * nside * nside + ipix).astype(np.uint64)
        area_value = 4.0 * np.pi / values.size
        area = np.full(values.size, area_value, dtype=float)
        if prob_name is not None:
            density = values / area_value
        else:
            density = _density_column(table_hdu, density_name).ravel()
        return _finish(
            uniq, levels, ipix, density, area,
            ordering=ordering, source=label, normalize=normalize,
        ), raw_table


def load_skymap_with_table(
    source: str | Path | BinaryIO,
    *,
    normalize: bool = True,
    source_name: str | None = None,
) -> tuple[SkyMapData, Table]:
    """Read a HEALPix FITS map and retain its raw table for provenance.

    ``source`` may be a local path or a binary file object (for URL bytes
    already validated by the alert layer). ``source_name`` overrides the
    recorded origin, which is useful when a stream came from a redirect.
    Returns the parsed :class:`SkyMapData` plus a copy of the FITS table.
    """
    data, table = _load_skymap(
        source, normalize=normalize, source_name=source_name, include_table=True,
    )
    assert table is not None
    return data, table


def load_skymap(path: str | Path, *, normalize: bool = True) -> SkyMapData:
    """读取本地 HEALPix 概率 FITS / Read a local HEALPix probability FITS.

    Parameters
    ----------
    path : str or Path
        本地文件，支持 UNIQ/PROBDENSITY 多阶图，或含 PROB、PROBABILITY、
        PROBDENSITY 的平面图；URL 获取由 jinwu.gw 的告警层负责。
        Local multi-order UNIQ/PROBDENSITY or flat PROB/PROBABILITY/PROBDENSITY
        file. Remote fetching belongs to the jinwu.gw alert layer.
    normalize : bool
        默认 True，将正的总概率缩放到 1，并同步密度。
        Default True: scale a positive total mass to 1 and update density.

    Returns
    -------
    SkyMapData
        统一为 nested UNIQ，密度单位 sr^-1、面积单位 sr，像素概率无量纲。
        ordering 保留原平面图排序信息；source 为绝对路径。
        Nested UNIQ representation with density in sr^-1, area in sr and
        dimensionless pixel mass. Retain original flat ordering and source path.

    Raises
    ------
    FileNotFoundError, ValueError
        文件缺失、列/NSIDE/排序不兼容或概率字段无效；FITS 读取异常也上抛。
        Missing file or invalid columns, NSIDE, ordering or probabilities.
        FITS read errors propagate. Requires optional astropy-healpix at call time.
    """
    return _load_skymap(path, normalize=normalize)[0]


def sky_map_pixel_vectors(
    skymap: SkyMapData, *, max_order: int = DEFAULT_VECTOR_ORDER
) -> tuple[np.ndarray, np.ndarray]:
    """生成 ICRS 像素向量与概率质量 / Expand a map into vectors and masses.

    skymap 为 SkyMapData；max_order 为细分目标阶数，默认 6。粗于该阶的
    像素按均匀密度细分，较细像素保留原质量。返回 ``(unit_vectors, masses)``，
    形状为 (N, 3) 与 (N,)，均无量纲，质量总和保留原图总概率。
    ``skymap`` is SkyMapData; ``max_order`` defaults to 6. Coarser cells split
    at constant density; finer cells retain their mass. Return dimensionless
    ICRS Cartesian unit vectors (N, 3) and masses (N,), preserving total mass.

    输出按原像素层级分组，不能假定与输入数组一一对应；提高阶数会按
    4 的幂增加细分像素数量和内存需求。用于 GBM 搜索的空间先验。
    Output is grouped by original level, not necessarily input order. Higher
    orders increase subdivisions and memory by powers of 4. Used by GBM spatial
    priors; requires optional astropy-healpix at call time.
    """
    import astropy_healpix as ah

    vectors, probabilities = [], []
    for level in np.unique(skymap.levels):
        select = skymap.levels == level
        cells = skymap.ipix[select]
        prob = skymap.pixel_probability[select]
        factor = 4 ** max(0, max_order - int(level))
        cells = (cells[:, None] * factor + np.arange(factor)).ravel()
        prob = np.repeat(prob / factor, factor)
        hp = ah.HEALPix(nside=2 ** max(max_order, int(level)), order="nested", frame="icrs")
        vectors.append(hp.healpix_to_skycoord(cells).cartesian.xyz.value.T)
        probabilities.append(prob)
    return np.concatenate(vectors), np.concatenate(probabilities)


def sky_map_footprint(skymap: SkyMapData, *, max_depth: int | None = None):
    """Return an MOC covering all cells represented by ``skymap``."""
    from mocpy import MOC

    depth = skymap.max_level if max_depth is None else int(max_depth)
    return MOC.from_healpix_cells(
        ipix=np.asarray(skymap.ipix, dtype=np.int64),
        depth=np.asarray(skymap.levels, dtype=np.uint8),
        max_depth=depth,
    )


def _credible_indices(skymap: SkyMapData, level: float) -> np.ndarray:
    """Select whole native pixels in a highest-density credible region.

    Multi-order maps must be ranked by probability density, never by each
    cell's integrated probability.  Equal-density cells are stably ordered by
    UNIQ, and the first cell reaching the requested cumulative probability is
    included in full.
    """
    if not 0.0 < float(level) <= 1.0:
        raise ValueError("credible level must lie in (0, 1]")
    density = np.asarray(skymap.prob_density_sr, dtype=float)
    order = np.lexsort((skymap.uniq, -density))
    cumulative = np.cumsum(np.asarray(skymap.pixel_probability, dtype=float)[order])
    count = int(np.searchsorted(cumulative, float(level), side="left")) + 1
    return order[:count]


def credible_region(skymap: SkyMapData, level: float = 0.9, *, max_depth: int | None = None):
    """Build the greedy highest-density credible region as a native-cell MOC."""
    return _region_moc(skymap, _credible_indices(skymap, level), max_depth)


def _region_moc(skymap, selected, max_depth=None):
    from mocpy import MOC

    # Coarsening selected cells would leak or remove probability at a region
    # boundary, making the MOC inconsistent with the reported statistics.
    depth = max(skymap.max_level, int(max_depth)) if max_depth is not None else skymap.max_level
    return MOC.from_healpix_cells(
        ipix=np.asarray(skymap.ipix, dtype=np.int64)[selected],
        depth=np.asarray(skymap.levels, dtype=np.uint8)[selected],
        max_depth=depth,
    )


def credible_region_stats(skymap: SkyMapData, level: float = 0.9) -> dict[str, Any]:
    """Return MOC, area and actual cumulative probability for one level."""
    selected = _credible_indices(skymap, level)
    return {
        "moc": _region_moc(skymap, selected),
        "area_deg2": float(np.sum(np.asarray(skymap.pixel_area_sr)[selected]) / (np.pi / 180.0) ** 2),
        "probability": float(np.sum(np.asarray(skymap.pixel_probability)[selected])),
        "level": float(level),
    }


def probability_in_footprint(skymap: SkyMapData, footprint: Any) -> float:
    """Integrate the normalized sky-map probability inside an MOC footprint.

    MOCPy intersects the MOC with the multi-order map through UNIQ tree
    semantics, so cells of one side fully contained in a cell of the other are
    counted exactly; only the boundary granularity of the MOC itself limits
    the result.  :func:`refined_probability` drives that granularity to
    convergence for analytically defined regions.
    """
    moc = footprint.as_moc() if hasattr(footprint, "as_moc") else getattr(footprint, "moc", footprint)
    value = float(moc.probability_in_multiordermap(skymap.to_multiorder_table()))
    return float(np.clip(value, 0.0, 1.0))


@dataclass(frozen=True, slots=True)
class ProbabilityIntegral:
    """One region-integral estimate plus its MOC-refinement provenance."""

    value: float
    order: int
    converged: bool | None
    history: tuple[tuple[int, float], ...]
    geometry_method: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "value": self.value,
            "order": self.order,
            "converged": self.converged,
            "history": [[order, value] for order, value in self.history],
            **({"geometry_method": self.geometry_method} if self.geometry_method else {}),
        }


def refined_probability(
    skymap: SkyMapData,
    region_builder: Callable[[int], Any],
    *,
    order_start: int = 10,
    order_max: int = 13,
    tolerance: float = 1e-3,
) -> ProbabilityIntegral:
    """Integrate the map over a region rebuilt at increasing MOC orders.

    ``region_builder(order)`` must return the region MOC rasterized at that
    HEALPix order.  The estimate stops when the absolute probability change
    between adjacent orders drops below ``tolerance``; reaching ``order_max``
    first leaves ``converged=False`` so callers can record the unconverged
    status instead of silently trusting the last number.
    """
    _, integrals = refined_probabilities(
        skymap, lambda order: {"region": region_builder(order)},
        order_start=order_start, order_max=order_max, tolerance=tolerance,
    )
    return integrals["region"]


def refined_probabilities(
    skymap, regions_at, *, native=(), order_start=10, order_max=13, tolerance=1e-3,
    stop_on_convergence=True,
):
    """Integrate related MOCs together, returning final regions and probability histories.

    regions_at(order) rebuilds a mapping of named MOCs, including unions
    and intersections. All changing boundaries must pass the same absolute
    tolerance at one order. Names in native retain their input precision
    and report converged=None. Values and tolerance are dimensionless.
    Set stop_on_convergence=False to compare a model at a fixed final order
    while retaining the complete trace and the final two-order check.
    """
    if not 0 <= order_start <= order_max <= 29 or not np.isfinite(tolerance) or tolerance <= 0:
        raise ValueError("require 0 <= order_start <= order_max <= 29 and finite positive tolerance")
    native = set(native)
    history = {}
    for order in range(order_start, order_max + 1):
        masks = regions_at(order)
        if history and masks.keys() != history.keys():
            raise ValueError("region names changed between MOC orders")
        results = {}
        for key, mask in masks.items():
            trace = history.setdefault(key, [])
            fixed = key in native
            if not (fixed and trace):
                depth = int(mask.max_order) if fixed else order
                trace.append((depth, probability_in_footprint(skymap, mask)))
            passed = None if fixed else len(trace) > 1 and abs(trace[-1][1] - trace[-2][1]) < tolerance
            results[key] = ProbabilityIntegral(trace[-1][1], trace[-1][0], passed, tuple(trace))
        if stop_on_convergence and all(v.converged is not False for v in results.values()):
            break
    return masks, results


def match_positions(skymap: SkyMapData, coordinates: SkyCoord) -> QTable:
    """Return greedy sky ranks, density and optional 3D ranks for ICRS SkyCoord(s).

    Supply normalized HEALPix pixels. A three-dimensional map must include
    distance layers in the multi-order table returned by the map.
    This optional operation delegates to ligo.skymap.postprocess.crossmatch.
    Distances must be luminosity distances. Ranks include the full containing
    pixel. They are not association probabilities.
    """
    from ligo.skymap.postprocess import crossmatch
    if not np.isclose(skymap.total_probability, 1.0):
        raise ValueError("require a normalized sky map")
    coords = coordinates.icrs.reshape(-1)
    if not np.all(np.isfinite(coords.dec.deg) & np.isfinite(coords.ra.deg)):
        raise ValueError("invalid coordinates")
    if not np.isclose(skymap.pixel_area_sr.sum(), 4 * np.pi, rtol=1e-9):
        raise ValueError("crossmatch requires full-sky HEALPix coverage")
    has_distance = coords.distance.unit.is_equivalent(u.Mpc)
    table = skymap.to_multiorder_table()
    if has_distance:
        if np.any(~np.isfinite(coords.distance.value) | (coords.distance.value <= 0)):
            raise ValueError("invalid luminosity distance")
        if not {"DISTMU", "DISTNORM", "DISTSIGMA"} <= set(table.colnames):
            raise ValueError("3D ranking requires distance layers")
    else:
        table = table[["UNIQ", "PROBDENSITY"]]
    table = table.copy(copy_data=False)
    table.replace_column("UNIQ", table["UNIQ"].astype("i8"))
    result = crossmatch(table, coords)
    out = QTable(
        dict(
            searched_prob=np.clip(result.searched_prob, 0, 1),
            searched_area=result.searched_area * u.deg**2,
            density=result.probdensity / u.sr,
        )
    )
    if has_distance:
        out["searched_prob_vol"] = np.clip(result.searched_prob_vol, 0, 1)
        out["density_vol"] = result.probdensity_vol / u.Mpc**3
    return out


def _nested_ranges(levels, ipix):
    levels = np.asarray(levels, dtype=np.int64)
    highest = int(levels.max())
    shifts = 2 * (highest - levels)
    starts = np.asarray(ipix, dtype=np.int64) << shifts
    order = np.argsort(starts)
    start = starts[order]
    end = start + (1 << shifts[order])
    if np.any(end[:-1] > start[1:]):
        raise ValueError("overlapping HEALPix cells")
    return highest, order, start, end


def pixel_indices(levels, ipix, coordinates: SkyCoord) -> np.ndarray:
    """Locate ICRS positions in disjoint NESTED cells, returning -1 outside the map.

    Each input cell spans a contiguous range of indices at the finest order.
    This bounds memory by the input and query sizes even for multi-order maps.
    """
    import astropy_healpix as ah

    highest, order, start, end = _nested_ranges(levels, ipix)
    hp = ah.HEALPix(nside=2**highest, order="nested", frame="icrs")
    query = hp.skycoord_to_healpix(coordinates)
    slot = np.searchsorted(start, query, side="right") - 1
    return np.where((slot >= 0) & (query < end[slot]), order[slot], -1)
