"""Projection and drawing primitives used by all-sky reports and WCS finding charts.

All functions draw on the caller's axes. Data access, region selection,
credibility calculations, output paths and figure ownership stay upstream.
"""

from __future__ import annotations

import warnings

import astropy.units as u
import matplotlib as mpl
import numpy as np
from astropy.coordinates import SkyCoord
from astropy.visualization.wcsaxes import SphericalCircle
from astropy.wcs import WCS
from matplotlib.ticker import FuncFormatter

from .plotstyle import get_style


def allsky_xy(coords: SkyCoord, *, central_ra=0 * u.deg) -> tuple[np.ndarray, np.ndarray]:
    """Project ICRS longitude leftwards in radians on a Matplotlib sky axis."""
    coords = coords.icrs
    # Negative longitude makes RA increase toward the left, as in standard
    # astronomical all-sky plots.
    ra = (coords.ra - central_ra).wrap_at(180 * u.deg).radian
    return -np.asarray(ra), np.asarray(coords.dec.radian)


def set_coordinate_grid(ax, *, central_ra=0 * u.deg) -> None:
    """Draw the coordinate graticule and degree labels on a Mollweide axis."""

    def longitude(angle, _position):
        degrees = round(np.rad2deg(angle))
        label = (central_ra.to_value(u.deg) - degrees) % 360
        return rf"{label:g}$^\circ$"

    ax.set_longitude_grid(60)
    ax.set_latitude_grid(30)
    ax.xaxis.set_major_formatter(FuncFormatter(longitude))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda angle, _: rf"{round(np.rad2deg(angle))}$^\circ$"))
    ax.grid(True)


def draw_moc(
    ax, moc, *, color: str, label: str, linestyle: str = "-", alpha: float = 0.9, central_ra=0 * u.deg
) -> None:
    """Draw a display-only MOC outline on a Mollweide axis."""
    # Geometry products retain their converged order (up to 13) for
    # integration, but expanding every boundary cell at that order can turn a
    # static plot into millions of Matplotlib paths.  A display-only degraded
    # copy preserves the visible region without changing any reported MOC.
    if moc.sky_fraction in (0.0, 1.0):
        return
    if moc.max_order > 7:
        moc = moc.degrade_to_order(7)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="invalid value encountered in neighbours_nested")
        warnings.filterwarnings("ignore", message="This method is not stable")
        boundaries = moc.get_boundaries()
    first = True
    for boundary in boundaries:
        draw_sky_path(
            ax,
            boundary,
            central_ra=central_ra,
            color=color,
            linestyle=linestyle,
            alpha=alpha,
            label=label if first else "_nolegend_",
        )
        first = False


def draw_sky_path(ax, coords: SkyCoord, *, central_ra=0 * u.deg, closed=False, **style):
    """Draw a path on a Matplotlib or ICRS WCS Mollweide map, splitting at its seam.

    With closed=True join all supplied vertices by short great-circle arcs.
    The WCS reference longitude takes precedence over central_ra on a WCS axis.
    """
    if closed:
        coords = _polygon(coords)
    if hasattr(ax, "wcs"):
        # Use the native longitude sign chosen by wcslib, including exact ±180°.
        p = coords.icrs
        projected = ax.wcs.wcs.s2p(np.column_stack((p.ra.deg, p.dec.deg)), 0)
        x, y = projected["pixcrd"].T
        lon = np.deg2rad(projected["phi"])
    else:
        lon, y = allsky_xy(coords, central_ra=central_ra)
        x = lon
    jumps = np.flatnonzero(np.abs(np.diff(lon)) > np.pi)
    if jumps.size:
        x = np.insert(x, jumps + 1, np.nan)
        y = np.insert(y, jumps + 1, np.nan)
    return ax.plot(x, y, **style)[0]


def circle_points(center: SkyCoord, radius: u.Quantity, n: int = 360) -> SkyCoord:
    """Sample a small circle at equally spaced bearings, including the closing point."""
    return center.icrs.directional_offset_by(np.linspace(0, 360, n + 1) * u.deg, radius)


def draw_wcs_circle(ax, center: SkyCoord, radius: u.Quantity, **style):
    """Add a true spherical circle in ICRS, using the supplied WCSAxes transform."""
    p = center.icrs
    patch = SphericalCircle((p.ra, p.dec), radius, transform=ax.get_transform("icrs"), fill=False, **style)
    return ax.add_patch(patch)


def draw_wcs_image(ax, data, *, asinh=False):
    """Show a supplied monochrome or RGB(A) image with FITS orientation."""
    style = {}
    if data.ndim == 2:
        values = data[np.isfinite(data)]
        if not values.size:
            raise ValueError("WCS image has no finite pixels")
        low, high = np.percentile(values, (2, 99.5))
        style["cmap"] = "gray"
        if asinh and np.any(values > low):
            from astropy.visualization import AsinhStretch, ImageNormalize

            # A sparse event image can have zero counts even at the 99th percentile.
            high = np.percentile(values[values > low], 99.95)
            style["norm"] = ImageNormalize(vmin=low, vmax=high, stretch=AsinhStretch(0.02), clip=True)
        else:
            style.update(vmin=low, vmax=high)
    ax.imshow(data, origin="lower", **style)
    ax.set_autoscale_on(False)


def density_points(ax, skymap):
    """Draw HEALPix centers using the legacy log-density scale and masking."""
    marker_area = mpl.rcParams["lines.markersize"] ** 2
    coords = skymap.skycoord
    x, y = allsky_xy(coords)
    density = np.asarray(skymap.prob_density_sr, dtype=float)
    positive = density[np.isfinite(density) & (density > 0)]
    floor = float(np.percentile(positive, 0.5)) if positive.size else np.finfo(float).tiny
    color = np.ma.masked_where(density <= 0, np.log10(np.maximum(density, floor)))
    return ax.scatter(x, y, c=color, s=marker_area / 18, linewidths=0, rasterized=True)


def tangent_wcs(center: SkyCoord, radius: u.Quantity) -> WCS:
    """Square ICRS TAN projection. Radius is the angular half-width on either axis."""
    angle = radius.to_value(u.rad)
    if not np.isscalar(angle) or not 0 < angle < np.pi / 2:
        raise ValueError("local radius must be a scalar in (0, 90) degrees")
    wcs = WCS(naxis=2)
    wcs.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    wcs.wcs.crval = [center.icrs.ra.deg, center.icrs.dec.deg]
    wcs.wcs.crpix = [256.5, 256.5]
    scale = np.rad2deg(np.tan(angle)) / 256
    wcs.wcs.cdelt = [-scale, scale]
    wcs.pixel_shape = (512, 512)
    return wcs


def setup_local(ax, *, image=None, center=None, radius=None):
    """Set an image or a requested sky window on a celestial WCS axis."""
    if image is not None:
        draw_wcs_image(ax, image, asinh=True)
    if radius is not None:
        if not radius.isscalar or not 0 < radius.to_value(u.deg) < 90:
            raise ValueError("local radius must be a scalar in (0, 90) degrees")
        x, y = ax.wcs.world_to_pixel(center)
        if not np.isfinite([x, y]).all():
            raise ValueError("local center outside WCS projection")
        scale = u.Quantity(ax.wcs.proj_plane_pixel_scales()).to_value(u.deg)
        dx, dy = np.rad2deg(np.tan(radius.to_value(u.rad))) / scale
        ax.set(xlim=(x - dx, x + dx), ylim=(y - dy, y + dy))
    ax.set_autoscale_on(False)
    ax.set_aspect("equal", adjustable="box")
    equatorial = ax.wcs.wcs.ctype[0].startswith("RA")
    if equatorial:
        ax.set(xlabel="Right ascension (deg)", ylabel="Declination (deg)")
        width = abs(np.diff(ax.get_xlim())[0] * ax.wcs.proj_plane_pixel_scales()[0].to_value(u.deg))
        digits = int(np.clip(np.ceil(-np.log10(width)) + 1, 0, 7))
        for coord in (ax.coords[0], ax.coords[1]):
            coord.set_major_formatter("d" + ("." + "d" * digits if digits else ""))
            coord.set_format_unit(u.deg, decimal=True, show_decimal_unit=False)
            coord.set_ticks(number=4)
            coord.set_ticklabel(exclude_overlapping=True)
    ax.coords.grid(color=get_style()["palette"]["muted"], alpha=0.3, linestyle=":")


def _polygon(vertices: SkyCoord):
    """Join vertices along the short great-circle arcs used by spherical polygons."""
    closed = vertices[np.r_[np.arange(vertices.size), 0]]
    lengths = closed[:-1].separation(closed[1:])
    if np.all(lengths <= .5 * u.deg):
        return closed
    # Project thousands of calibrated detector edges in one batch per polygon.
    steps = np.maximum(1, np.ceil(lengths.deg * 2).astype(int))
    index = np.repeat(np.arange(vertices.size), steps)
    fraction = (np.arange(index.size) - np.repeat(steps.cumsum() - steps, steps)) / steps[index]
    bearing = closed[:-1].position_angle(closed[1:])
    points = vertices[index].directional_offset_by(bearing[index], fraction * lengths[index])
    return points[np.r_[np.arange(points.size), 0]]


def shade_moc(ax, moc, *, color, central_ra=0 * u.deg, alpha=0.1):
    """Shade the inside of a MOC on a Mollweide axis, without altering the mask."""
    x = np.linspace(-np.pi, np.pi, 721)
    y = np.linspace(-np.pi / 2, np.pi / 2, 361)
    coords = SkyCoord(*np.meshgrid(central_ra.to_value(u.rad) - x, y), unit="rad")
    inside = moc.contains_skycoords(coords)
    if inside.any():
        ax.contourf(x, y, inside, levels=[0.5, 1.5], colors=[color], alpha=alpha, zorder=0.6)


def draw_region(ax, field, *, color, linestyle="-", label=None, central_ra=0 * u.deg):
    """Draw a spherical footprint, or a display-only contour, without modifying its MOC."""
    local = hasattr(ax, "wcs")
    style = dict(color=color, linestyle=linestyle, label=label)
    if field.radius is not None:
        if local:
            return draw_wcs_circle(ax, field.center, field.radius, **style)
        vertices = circle_points(field.center, field.radius)
    elif field.vertices is not None and not field.metadata.get("visible_only"):
        vertices = _polygon(field.vertices)
    elif not local:
        moc = field.as_moc()
        if field.is_coverage:
            shade_moc(ax, moc, color=color, central_ra=central_ra)
        return draw_moc(ax, moc, central_ra=central_ra, **style)
    else:
        # Sample native membership in the viewport. Never flatten a high-order
        # all-sky mask or use its Mollweide preview for a local chart.
        x, y, coords = _viewport(ax)
        valid = np.isfinite(coords.ra.value) & np.isfinite(coords.dec.value)
        mask = np.zeros(coords.shape, dtype=bool)
        mask[valid] = field.as_moc().contains_skycoords(coords[valid])
        if field.is_coverage and mask.any():
            ax.contourf(x, y, mask, levels=[0.5, 1.5], colors=[color], alpha=0.1)
        if mask.any() and not mask.all():
            ax.contour(x, y, mask.astype(float), levels=[0.5], colors=[color], linestyles=[linestyle])
        return
    if local:
        ax.plot(*ax.wcs.world_to_pixel(vertices), **style)
    else:
        draw_sky_path(ax, vertices, central_ra=central_ra, **style)


def draw_position(ax, loc, *, color, marker, label, central_ra=0 * u.deg):
    """Place an ICRS position and its unscaled error radius on either projection."""
    local = hasattr(ax, "wcs")
    xy = ax.wcs.world_to_pixel(loc.center) if local else allsky_xy(loc.center, central_ra=central_ra)
    if loc.radius is not None:
        if local:
            draw_wcs_circle(ax, loc.center, loc.radius, color=color, linewidth=1.25)
        else:
            draw_sky_path(ax, circle_points(loc.center, loc.radius), central_ra=central_ra, color=color)
    return ax.plot(
        *xy,
        marker=marker,
        linestyle="none",
        color=color,
        markeredgecolor=mpl.rcParams["axes.facecolor"],
        zorder=6,
        label=label,
    )[0]


def _viewport(ax):
    x = np.linspace(*ax.get_xlim(), 512)
    y = np.linspace(*ax.get_ylim(), 512)
    return x, y, ax.wcs.pixel_to_world(*np.meshgrid(x, y)).icrs


def draw_density(ax, skymap, *, central_ra=0 * u.deg):
    """Render density per sr at display cell centers on a Mollweide or WCS axis."""
    from jinwu.localization.skymap import pixel_indices

    if hasattr(ax, "wcs"):
        x, y, coords = _viewport(ax)
    else:
        x = np.linspace(-np.pi, np.pi, 1441)
        y = np.linspace(-np.pi / 2, np.pi / 2, 721)
        coords = SkyCoord(
            *np.meshgrid(central_ra.to_value(u.rad) - (x[:-1] + x[1:]) / 2, (y[:-1] + y[1:]) / 2), unit="rad"
        )
    valid = np.isfinite(coords.ra.deg) & np.isfinite(coords.dec.deg)
    idx = pixel_indices(skymap.levels, skymap.ipix, coords[valid])
    image = np.full(valid.shape, np.nan)
    image[valid] = np.where(idx >= 0, skymap.prob_density_sr[idx], np.nan)
    theme = get_style()
    cmap = mpl.colors.LinearSegmentedColormap.from_list(
        "density", [mpl.rcParams["axes.facecolor"], theme["palette"]["tertiary"], theme["palette"]["text"]]
    )
    norm = mpl.colors.PowerNorm(0.5, vmin=0, vmax=skymap.prob_density_sr.max())
    if hasattr(ax, "wcs"):
        return ax.imshow(
            image, extent=(*ax.get_xlim(), *ax.get_ylim()), origin="lower", norm=norm, cmap=cmap, zorder=0
        )
    return ax.pcolormesh(x, y, image, shading="flat", norm=norm, cmap=cmap, rasterized=True, zorder=0)
