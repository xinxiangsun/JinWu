"""Time-dependent WXT CMOS geometry from the EP CALDB and star tracker."""

from __future__ import annotations

import re
from dataclasses import dataclass, replace
from functools import cached_property, lru_cache, reduce
from pathlib import Path

import astropy.units as u
import numpy as np
from astropy.coordinates import SkyCoord
from astropy.io import fits
from jinwu.localization import SkyFootprint, spherical_cap_moc
from jinwu.time import scalar_time
from scipy.interpolate import RegularGridInterpolator
from scipy.spatial.transform import Rotation

from ..attitude import EPFrame

__all__ = ["WXTGeometry", "WXTDetector", "WXTField", "wxt_teldefs", "plot_wxt_fields"]


def wxt_teldefs(caldb, *, time=None, cmos=None):
    """Resolve active TELDEF files by CMOS number and CALDB validity start.

    Supply a CALDB root or its data/ep/wxt directory. Default to all 48
    detectors. Only online quality-zero EP WXT entries are eligible. If
    time is omitted select the newest calibration in this CALDB snapshot.
    """
    root = Path(caldb).expanduser().resolve(strict=True)
    if root.name == "wxt" and (root / "caldb.indx").is_file():
        root = root.parents[2]
    index = root / "data/ep/wxt/caldb.indx"
    wanted = tuple(range(1, 49) if cmos is None else cmos)
    if (
        not wanted
        or len(set(wanted)) != len(wanted)
        or any(type(n) is bool or not isinstance(n, (int, np.integer)) or not 1 <= n <= 48 for n in wanted)
    ):
        raise ValueError("supply distinct WXT CMOS numbers in 1..48")
    epoch = np.inf if time is None else scalar_time(time).utc.mjd
    records = {}
    with fits.open(index, memmap=False) as hdus:
        table = hdus["CIF"].data
        keep = (
            (table["CAL_CNAM"] == "TELDEF")
            & (table["CAL_QUAL"] == 0)
            & (table["TELESCOP"] == "EP")
            & (table["INSTRUME"] == "WXT")
            & (table["CAL_DEV"] == "ONLINE")
            & (table["REF_TIME"] <= epoch)
        )
        for row in table[keep]:
            match = re.fullmatch(r"CMOS(\d+)", row["DETNAM"])
            if not match or (number := int(match[1])) not in wanted:
                continue
            path = (root / row["CAL_DIR"] / row["CAL_FILE"]).resolve()
            if not path.is_relative_to(root):
                raise ValueError(f"TELDEF outside CALDB: {path}")
            records.setdefault(number, {}).setdefault(float(row["REF_TIME"]), set()).add(path)
    missing = sorted(set(wanted).difference(records))
    if missing:
        raise FileNotFoundError(f"{index}: no usable TELDEF for CMOS {missing}")
    selected = {}
    for number in sorted(wanted):
        options = records[number]
        paths = options[max(options)]
        if len(paths) != 1:
            raise ValueError(f"ambiguous active TELDEF for CMOS {number}")
        selected[int(number)] = next(iter(paths)).resolve(strict=True)
    return index, selected


def _direction(xyz):
    """Use directions, never a finite spacecraft-to-source distance."""
    coord = SkyCoord(*np.moveaxis(xyz, -1, 0), representation_type="cartesian").spherical
    return SkyCoord(coord.lon, coord.lat, frame="icrs")


def _alignment(matrix):
    """Use the largest quaternion component, as in HEASoft coordfits/align.c.

    Rounded ALIGNM matrices are not exactly orthogonal. An SVD projection
    would intentionally rotate several WXT boresights by a few arcseconds.
    """
    trace = np.trace(matrix)
    # Symmetric products of the XYZW components, scaled by four.
    skew = matrix - matrix.T
    products = np.empty((4, 4))
    products[:3, :3] = matrix + matrix.T + np.eye(3) * (1.0 - trace)
    products[3, :3] = products[:3, 3] = skew[[2, 0, 1], [1, 2, 0]]
    products[3, 3] = 1.0 + trace
    return Rotation.from_quat(products[np.argmax(np.diag(products))])


@dataclass(frozen=True)
class WXTDetector:
    """One WXT CMOS. RAW and DET coordinates are 1-based pixel centers."""

    number: int
    teldef: Path
    alignment: Rotation
    focal_length: u.Quantity
    pitch: u.Quantity
    center: np.ndarray
    size: np.ndarray
    offset: np.ndarray
    correction: RegularGridInterpolator

    @classmethod
    def from_teldef(cls, path):
        """Read a WXT RAW → DET → SKY calibration with a RAW distortion map."""
        path = Path(path).expanduser().resolve(strict=True)
        with fits.open(path, memmap=False) as hdus:
            h = hdus[0].header
            distortion = hdus["NONLINEAR"]
            grid = distortion.header
            match = re.fullmatch(r"CMOS(\d+)", h["DETNAM"])
            if (
                h["TELESCOP"] != "EP"
                or h["INSTRUME"] != "WXT"
                or not match
                or grid.get("DETNAM", h["DETNAM"]) != h["DETNAM"]
            ):
                raise ValueError(f"expected an EP WXT CMOS calibration: {path}")
            # Reject other TELDEF conventions rather than guessing their
            # orientation or silently dropping a nontrivial affine transform.
            expected = dict(
                COE_X_A=0,
                COE_X_B=1,
                COE_X_C=0,
                COE_Y_A=0,
                COE_Y_B=0,
                COE_Y_C=1,
                DETXFLIP=1,
                DETYFLIP=1,
                DET_SCAL=1,
                DET_ROTD=0,
                RAWXPIX1=1,
                RAWYPIX1=1,
                DETXPIX1=1,
                DETYPIX1=1,
            )
            if not grid["CORINRAW"] or any(h[k] != v for k, v in expected.items()):
                raise ValueError(f"unsupported WXT RAW transform in {path}")
            size = np.array([h["RAW_XSIZ"], h["RAW_YSIZ"]])
            if not np.array_equal(size, [h["DET_XSIZ"], h["DET_YSIZ"]]) or np.any(size <= 0):
                raise ValueError(f"inconsistent RAW and DET dimensions in {path}")
            focal = h["FOCALLEN"] * u.mm
            pitch = (np.array([h["DET_XSCL"], h["DET_YSCL"]]) * u.Unit(h["DET_UNIT"])).to(u.mm)
            offset = np.array([h["DET_XOFF"], h["DET_YOFF"]], float)
            matrix = np.array([[h[f"ALIGNM{i}{j}"] for j in "123"] for i in "123"], float)
            if (
                not np.all(np.isfinite([focal.value, *pitch.value, *offset]))
                or focal.value <= 0
                or np.any(pitch.value <= 0)
                or not np.allclose(matrix @ matrix.T, np.eye(3), atol=1e-4)
                or np.linalg.det(matrix) <= 0
            ):
                raise ValueError(f"invalid WXT alignment or plate scale in {path}")
            # HEASoft coordfits/teldef_nonlinear.c:readDetToMapPixelScaling
            # uses CRVAL - CRPIX*CDELT as the origin of array element 0.
            # coord/mapxform.c:applyMapXform extends the last bilinear cell.
            axes = []
            for i in (1, 2):
                step = grid[f"CDELT{i}"]
                axis = grid[f"CRVAL{i}"] + (np.arange(grid[f"NAXIS{i}"]) - grid[f"CRPIX{i}"]) * step
                if step <= 0 or len(axis) < 2 or axis[0] - step > 0.5 or axis[-1] + step < size[i - 1] + 0.5:
                    raise ValueError(f"distortion grid does not span CMOS {match[1]}")
                axes.append(axis)
            delta = np.asarray(distortion.data, dtype=float)
            if delta.shape != (2, len(axes[1]), len(axes[0])) or not np.isfinite(delta).all():
                raise ValueError(f"invalid NONLINEAR correction in {path}")
            model = RegularGridInterpolator(
                tuple(axes), delta.transpose(2, 1, 0), bounds_error=False, fill_value=None
            )
        return cls(int(match[1]), path, _alignment(matrix), focal, pitch, (size + 1) / 2, size, offset, model)

    def raw_to_det(self, x, y):
        """Apply the TELDEF bilinear correction and DET offsets, returning floating pixels."""
        raw = np.stack(np.broadcast_arrays(x, y), axis=-1).astype(float)
        if not np.isfinite(raw).all() or np.any((raw < 0.5) | (raw > self.size + 0.5)):
            raise ValueError("RAW coordinate outside CMOS pixel edges")
        xy = raw + self.correction(raw.reshape(-1, 2)).reshape(raw.shape) - self.offset
        return xy[..., 0], xy[..., 1]

    def pixel_to_sky(self, frame, x, y, *, system="RAW"):
        """Map 1-based RAW or DET pixels to ICRS, using an EPFrame or rotation_at(times).

        Apply the calibrated pinhole geometry and no annual aberration, as
        for WXTDAS coordinator with aberration=no. Inputs may be paired vectors.
        """
        if system == "RAW":
            x, y = self.raw_to_det(x, y)
        elif system != "DET":
            raise ValueError("system must be RAW or DET")
        xy = np.stack(np.broadcast_arrays(x, y), axis=-1)
        if not np.isfinite(xy).all():
            raise ValueError("nonfinite detector pixel")
        tangent = (xy - self.center) * self.pitch.value * [-1, 1]
        rays = np.concatenate((tangent, np.full(xy.shape[:-1] + (1,), self.focal_length.value)), axis=-1)
        rotation = frame.rotation if isinstance(frame, EPFrame) else frame
        # ALIGNM maps tracker coordinates to the detector, hence its inverse.
        values = rotation.apply(self.alignment.inv().apply(rays.reshape(-1, 3)))
        if rotation.single or xy.ndim > 1 and values.size == rays.size:
            values = values.reshape(rays.shape)
        return _direction(values)

    def pointing(self, frame: EPFrame) -> SkyCoord:
        """Return the nominal DET-center boresight. The RAW center includes the measured offset."""
        return self.pixel_to_sky(frame, *self.center, system="DET")

    @cached_property
    def _outline(self):
        # Every distortion-grid break along the physical pixel edges is
        # retained. Remove only collinear points in DET (great-circle arcs).
        width, height = self.size + 0.5
        a, b = self.correction.grid
        x = np.r_[0.5, a[(a > 0.5) & (a < width)], width]
        y = np.r_[0.5, b[(b > 0.5) & (b < height)], height]
        rawx = np.r_[x[:-1], np.full(len(y) - 1, width), x[:0:-1], np.full(len(y) - 1, 0.5)]
        rawy = np.r_[np.full(len(x) - 1, 0.5), y[:-1], np.full(len(x) - 1, height), y[:0:-1]]
        xy = np.column_stack(self.raw_to_det(rawx, rawy))
        dx, dy = (xy - np.roll(xy, 1, axis=0)).T
        turn = dx * np.roll(dy, -1) - dy * np.roll(dx, -1)
        return xy[np.abs(turn) > 1e-9]

    def boundary(self, frame: EPFrame) -> SkyCoord:
        """Return ordered ICRS vertices for the distorted perimeter, without repeating the start."""
        return self.pixel_to_sky(frame, *self._outline.T, system="DET")

    def footprint(self, frame: EPFrame, *, order=12, visible_only=False) -> SkyFootprint:
        """Return the nominal CMOS field, optionally excluding the orbital Earth disk."""
        field = self._field(frame, visible_only)
        return replace(field, moc=field.as_moc(order))

    def _field(self, frame, visible_only):
        info = dict(
            instrument="WXT",
            cmos=self.number,
            teldef=str(self.teldef),
            visible_only=visible_only,
            frame=frame.to_dict(),
        )
        if visible_only and frame.position is None:
            raise ValueError("visible_only requires an EP orbit file")
        return WXTField(
            f"CMOS{self.number}",
            kind="wxt_geometry",
            valid_at=frame.time,
            source=frame.sources["attitude"]["path"],
            center=self.pointing(frame),
            vertices=self.boundary(frame),
            metadata=info,
        )

    def contains(self, frame, source: SkyCoord):
        """Test a single ICRS position against the actual polygon, independent of MOC order.

        Accept an EPFrame or a vector of rotations from EPAttitude.rotation_at.
        Does not check Earth occultation, GTIs or operating state.
        """
        from matplotlib.path import Path as Polygon

        if not source.isscalar or not np.isfinite([source.icrs.ra.deg, source.icrs.dec.deg]).all():
            raise ValueError("supply one finite source position")
        sky = source.icrs
        direction = SkyCoord(sky.ra, sky.dec).cartesian.xyz.value
        rotation = frame.rotation if isinstance(frame, EPFrame) else frame
        rays = self.alignment.apply(rotation.inv().apply(direction)).reshape(-1, 3)
        front = rays[:, 2] > 0
        inside = np.zeros(len(rays), dtype=bool)
        xy = rays[front, :2] / rays[front, 2:] * [-1, 1] * self.focal_length.value / self.pitch.value
        inside[front] = Polygon(self._outline).contains_points(xy + self.center)
        return bool(inside[0]) if rotation.single else inside


@lru_cache(maxsize=8)
def _visible_sky(ra, dec, radius, order):
    # The same limb is needed by all 48 polygons at each refinement order.
    return spherical_cap_moc(SkyCoord(ra, dec, unit="deg"), radius * u.deg, max_depth=order)[0].complement()


class WXTField(SkyFootprint):
    """Reapply the orbital limb whenever the common MOC order changes."""

    def as_moc(self, max_depth=None):
        if self.vertices is None or (max_depth is None and self.moc is not None):
            return super().as_moc(max_depth)
        depth = 10 if max_depth is None else max_depth
        moc = super().as_moc(depth)
        if self.metadata["visible_only"]:
            earth = self.metadata["frame"]["earth"]
            # MOCPy 0.20 difference can erase a disjoint polygon whose
            # HEALPix ranges precede the disk. Use the visible intersection.
            visible = _visible_sky(earth["ra_deg"], earth["dec_deg"], earth["radius_deg"], depth)
            moc = moc.intersection(visible)
        return moc

    def applies_at(self, when):
        return when is None or abs((self.valid_at - scalar_time(when)).sec) <= 1e-6


class WXTGeometry:
    """A calibrated WXT array, indexed by the 1-based CMOS number."""

    def __init__(self, detectors, *, index):
        self.index = index
        self._detectors = detectors

    @classmethod
    def from_caldb(cls, caldb, *, time=None, cmos=None):
        """Read the active WXT TELDEFs for a UTC epoch and optional CMOS subset."""
        index, paths = wxt_teldefs(caldb, time=time, cmos=cmos)
        return cls.from_files(index, paths)

    @classmethod
    def from_files(cls, index, paths):
        """Load the CMOS-number-to-TELDEF mapping selected by wxt_teldefs."""
        if not paths:
            raise ValueError("at least one detector is required")
        detectors = {}
        for number, path in paths.items():
            detector = WXTDetector.from_teldef(path)
            if detector.number != number:
                raise ValueError(f"CALDB and TELDEF disagree for CMOS {number}")
            detectors[number] = detector
        return cls(detectors, index=index)

    def __getitem__(self, number):
        return self._detectors[number]

    def __iter__(self):
        return iter(self._detectors)

    def __len__(self):
        return len(self._detectors)

    def fields(self, frame, *, visible_only=False):
        """Return individual analytic SkyFootprints, for adaptive integration at frame.time."""
        return [d._field(frame, visible_only) for d in self._detectors.values()]

    def pointing(self, frame: EPFrame) -> SkyCoord:
        """Mean unit direction of the selected DET axes, not an FXT alignment solution."""
        return _direction(
            np.mean([d.pointing(frame).cartesian.xyz.value for d in self._detectors.values()], axis=0)
        )

    def footprint(self, frame: EPFrame, *, order=12, visible_only=False) -> SkyFootprint:
        """Union the per-CMOS MOCs, preserving gaps and optionally removing Earth."""
        fields = self.fields(frame, visible_only=visible_only)
        masks = (f.as_moc(order) for f in fields)
        return WXTField(
            "WXT",
            reduce(lambda a, b: a.union(b), masks),
            source=fields[0].source,
            valid_at=frame.time,
            center=self.pointing(frame),
            kind="wxt_geometry",
            metadata=dict(
                instrument="WXT",
                cmos=list(self),
                visible_only=visible_only,
                frame=frame.to_dict(),
                caldb_index=str(self.index),
                teldefs=[str(det.teldef) for det in self._detectors.values()],
            ),
        )

    def find_cmos(self, frame: EPFrame, source: SkyCoord, *, visible_only=False) -> tuple[int, ...]:
        """Find all CMOS containing one source, including overlaps. A gap yields an empty tuple."""
        if visible_only:
            if frame.position is None:
                raise ValueError("visible_only requires an EP orbit file")
            if frame.earth_center.separation(source.icrs) <= frame.earth_radius:
                return ()
        return tuple(k for k, detector in self._detectors.items() if detector.contains(frame, source))

    def plot(self, frame: EPFrame, *, source=None, skymap=None, figsize=None):
        """Plot the full numbered array and optional target or GW density. Return figure and axis."""
        return plot_wxt_fields(self.fields(frame), source=source, skymap=skymap, figsize=figsize)

    def transit_windows(self, attitude, source: SkyCoord, *, start=None, stop=None, visible_only=False):
        """Return sampled geometric crossings as (CMOS, first, last) Time triples.

        Include the first and last *recorded samples* inside the distorted
        detector. Do not interpolate entry/exit times, join gaps, or infer
        live exposure. The optional limits select a closed time range.
        """
        times = attitude.times
        first = times[0] if start is None else scalar_time(start)
        last = times[-1] if stop is None else scalar_time(stop)
        if first > last or first < times[0] or last > times[-1]:
            raise ValueError("choose an ordered interval inside the attitude range")
        times = times[(times >= first) & (times <= last)]
        if times.size == 0:
            return []
        rotations = attitude.rotation_at(times)
        visible = attitude.earth_visible(times, source) if visible_only else True
        gaps = np.diff(times.ep) > attitude.max_gap_s
        result = []
        for number, detector in self._detectors.items():
            inside = detector.contains(rotations, source) & visible
            starts = np.flatnonzero(inside & np.r_[True, ~inside[:-1] | gaps])
            stops = np.flatnonzero(inside & np.r_[~inside[1:] | gaps, True])
            result.extend((number, times[i], times[j]) for i, j in zip(starts, stops))
        return sorted(result, key=lambda row: row[1].ep)


# One display color per four-CMOS module, fixed even for a selected subarray.
# The two overlapping modules use contrasting blue and vermilion.
_MODULE_COLORS = (
    "#008575", "#7254A3", "#9A5160", "#0068AD", "#AD7014", "#447C38",
    "#357BA6", "#AD487E", "#6B7B2C", "#C24B11", "#484D98", "#24848E",
)


def _wxt_chart(fields, margin):
    from jinwu.plotting.sky import tangent_wcs

    centers = SkyCoord([f.center for f in fields])
    middle = _direction(centers.cartesian.xyz.value.mean(axis=1))
    extent = max(middle.separation(f.vertices).max().deg for f in fields)
    radius = min(85.0, extent * margin) * u.deg
    return tangent_wcs(middle, radius), middle, radius


def _overlapping_centers(fields, wcs):
    """Find chip pairs covering each other's centers on the local tangent plane."""
    from matplotlib.path import Path as Polygon

    # TAN maps the short great-circle edges to straight lines. This is a
    # display choice only, independent of the MOCs used for the integrals.
    centers = np.column_stack(wcs.world_to_pixel(SkyCoord([f.center for f in fields])))
    inside = np.array([Polygon(np.column_stack(wcs.world_to_pixel(f.vertices))).contains_points(centers)
                       for f in fields])
    common = inside & inside.T
    np.fill_diagonal(common, False)
    return {fields[i].metadata["cmos"]: fields[j].center for i, j in zip(*np.nonzero(common))}


def _draw_cmos(ax, f, neighbor, color, style, markers, *, detail):
    """Place an individual ID away from the paired chip without moving either center."""
    n = f.metadata["cmos"]
    face = ax.get_facecolor()
    wcs = ax.wcs
    x, y = wcs.world_to_pixel(f.vertices)
    if not detail:
        ax.fill(x, y, facecolor=color, alpha=.115, linewidth=0, zorder=1.3)
    ax.plot(np.r_[x, x[0]], np.r_[y, y[0]], color=color, lw=2 if detail else 1.1,
            ls=style, zorder=2, gid=f"wxt-cmos-{n}")
    center = np.array(wcs.world_to_pixel(f.center))
    pos = center.copy()
    if neighbor is not None:
        delta = center - wcs.world_to_pixel(neighbor)
        distance = np.linalg.norm(delta)
        direction = delta / distance if distance else np.array([1., 0.]) * (-1 if style == "-" else 1)
        edge = ((np.column_stack((x, y)) - center) @ direction).max()
        pos += direction * (edge + 32 if detail else max(14, .45 * edge))
        pos = np.clip(pos, 16, np.asarray(wcs.pixel_shape) - 16)
        ax.scatter(*center, color=color, s=42 if detail else 16, edgecolor=face, lw=.8, zorder=5)
    else:
        for marker in markers:
            if marker is not None and np.linalg.norm(center - wcs.world_to_pixel(marker)) < 16:
                pos[1] += 16 if center[1] > wcs.world_to_pixel(marker)[1] else -16
                break
    ax.annotate(str(n), xy=center, xytext=pos, ha="center", va="center", weight="bold",
                fontsize="large" if detail else "medium", zorder=4,
                arrowprops=dict(arrowstyle="-", color=color, shrinkB=2, lw=1.2) if neighbor is not None else None,
                bbox=dict(boxstyle="round,pad=.19", facecolor=face, alpha=.94,
                          edgecolor=color if neighbor is not None else "none", lw=1.2))


def plot_wxt_fields(fields, *, source=None, skymap=None, figsize=None, event_label=None):
    """Plot one WXT array, with an enlarged view for overlapping detector centers.

    Pass the calibrated fields from WXTGeometry.fields for one epoch, an
    optional scalar SkyCoord and an optional normalized SkyMapData. Return
    the figure and main ICRS axis. The optional panel shows the same GW
    density (sr^-1) and Earth limb. The optional event_label identifies the
    source of the sky map. Labels may move, never the chip edges.
    """
    import matplotlib.pyplot as plt
    from jinwu.plotting.plotstyle import apply_style, get_style, paper_figsize, place_legend
    from jinwu.plotting.sky import draw_density, setup_local
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    fields = tuple(fields)
    if not fields or any(
        f.vertices is None or f.valid_at != fields[0].valid_at or f.source != fields[0].source for f in fields
    ):
        raise ValueError("supply WXT boundaries from one observation at a common epoch")
    apply_style()
    theme = get_style()
    palette = theme["palette"]
    face = plt.rcParams["axes.facecolor"]
    frame = fields[0].metadata["frame"]
    earth = frame["earth"]
    wide = _wxt_chart(fields, 1.055)
    neighbors = _overlapping_centers(fields, wide[0])
    close = [f for f in fields if f.metadata["cmos"] in neighbors]
    zoom = bool(close) and len(close) < len(fields)
    charts = [(fields, wide)]
    if zoom:
        charts.append((close, _wxt_chart(close, 1.13)))
    shape = (14.6, 9.65) if zoom else (9.5, 9.8)
    if theme["name"] in ("talk", "dark"):
        shape = tuple(dim * 1.42 for dim in shape)
    fig = plt.figure(figsize=paper_figsize(shape, figsize), layout="constrained")
    fig.get_layout_engine().set(h_pad=.11, w_pad=.08)
    axes, handles = [], {}
    modules = {}
    for f in fields:
        n = f.metadata["cmos"]
        modules.setdefault((n - 1) // 4, []).append(n)
    colors = {m: _MODULE_COLORS[m] for m in modules}
    if theme["name"] == "mono":
        colors = {m: palette["text"] for m in modules}
    elif theme["name"] == "dark":
        from matplotlib.colors import to_rgb

        colors = {m: .6 * np.asarray(to_rgb(color)) + .4 for m, color in colors.items()}
    # Distinguish the two superposed outlines even on a monochrome print.
    paired = sorted({(n - 1) // 4 for n in neighbors})
    styles = {m: (0, (4, 2)) if m in paired[1::2] else "-" for m in modules}
    peak = None
    if skymap is not None:
        from astropy_healpix import HEALPix

        idx = np.argmax(skymap.prob_density_sr)
        if np.count_nonzero(skymap.prob_density_sr == skymap.prob_density_sr[idx]) == 1:
            hp = HEALPix(nside=2**int(skymap.levels[idx]), order="nested", frame="icrs")
            peak = hp.healpix_to_skycoord(skymap.ipix[idx])
    for panel, (chips, (wcs, middle, radius)) in enumerate(charts):
        ax = fig.add_subplot(1, len(charts), panel + 1, projection=wcs)
        axes.append(ax)
        setup_local(ax, center=middle, radius=radius)
        title = f"{len(modules)} {'module' if len(modules) == 1 else 'modules'}   /   {len(fields)} CMOS"
        if panel:
            title = "Overlap   /   CMOS " + ", ".join(map(str, sorted(neighbors)))
        ax.set_title(title, loc="left", weight="bold", pad=9)
        if skymap is not None:
            image = draw_density(ax, skymap)
        if earth is not None:
            limb = SkyCoord(earth["ra_deg"], earth["dec_deg"], unit="deg")
            x, y = np.linspace(*ax.get_xlim(), 601), np.linspace(*ax.get_ylim(), 601)
            area = limb.separation(wcs.pixel_to_world(*np.meshgrid(x, y))).deg - earth["radius_deg"]
            if area.min() <= 0:
                ax.contourf(x, y, area, levels=[-180, 0], colors=[palette["muted"]], alpha=0.26, zorder=1)
                if area.max() > 0:
                    ax.contour(x, y, area, levels=[0], colors=[palette["muted"]], linestyles="--", zorder=3)
                handles["Earth occultation"] = Patch(facecolor=palette["muted"], alpha=0.35)
        for f in chips:
            n = f.metadata["cmos"]
            m = (n - 1) // 4
            _draw_cmos(ax, f, neighbors.get(n), colors[m], styles[m], (source, peak), detail=bool(panel))
        for point, label, color in ((peak, "GW density peak", palette["band"]), (source, "Source", palette["model"])):
            if point is None:
                continue
            x, y = wcs.world_to_pixel(point.icrs)
            if ax.get_xlim()[0] <= x <= ax.get_xlim()[1] and ax.get_ylim()[0] <= y <= ax.get_ylim()[1]:
                ax.scatter(x, y, marker="*", color=color, s=200 if panel else 130, zorder=6, edgecolor=face)
                handles[label] = Line2D([], [], ls="", marker="*", color=color, markersize=12)
            elif not panel and label == "Source":
                handles["Source outside chart"] = Line2D([], [], ls="", marker="*", color=color)
        for coord, side in zip(ax.coords, ("b", "l")):
            coord.set_ticks(number=6)
            coord.set_ticks_position(side)
            coord.set_ticklabel_position(side)
            coord.set_axislabel_position(side)
        ax.coords[0].set_axislabel("Right ascension (deg)")
        ax.coords[1].set_axislabel("Declination (deg)")
    if zoom:
        # Straight edges in the TAN detail panel are great-circle arcs in the overview.
        x0, x1 = axes[1].get_xlim()
        y0, y1 = axes[1].get_ylim()
        box = axes[1].wcs.pixel_to_world([x0, x1, x1, x0, x0], [y0, y0, y1, y1, y0])
        axes[0].plot(*axes[0].wcs.world_to_pixel(box), color=palette["text"], ls=(0, (3, 3)), lw=1, zorder=3)
        handles["Zoom field"] = Line2D([], [], color=palette["text"], ls=(0, (3, 3)))
    if skymap is not None:
        fig.colorbar(image, ax=axes, location="bottom", pad=.04, shrink=.55, aspect=48,
                     label=r"GW probability density [sr$^{-1}$]")
    module_handles = {}
    for m, numbers in sorted(modules.items()):
        span = f"{4*m+1:02d}–{4*m+4:02d}" if len(numbers) == 4 else ", ".join(map(str, sorted(numbers)))
        module_handles["CMOS " + span] = Line2D([], [], color=colors[m], lw=2.3, ls=styles[m])
    handles = {**module_handles, **handles}
    label = "    ·    Simulation" if any(f.metadata.get("simulated") for f in fields) else ""
    obs_id = frame["sources"]["attitude"].get("obs_id")
    title = f"EP / WXT   {obs_id}" if obs_id else "EP / WXT"
    if event_label:
        title = f"{event_label}    /    {title}"
    fig.suptitle(f"{title}    ·    {frame['time_utc']} UTC{label}", weight="bold", fontsize="large")
    place_legend(fig, list(handles.values()), list(handles), placement="bottom",
                 ncols=8 if zoom else 4, grow=False, frameon=False)
    return fig, axes[0]
