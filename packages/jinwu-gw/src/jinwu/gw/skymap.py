"""GW alert transport and raw FITS provenance over the shared HEALPix reader."""

from __future__ import annotations

import io
from dataclasses import replace
from pathlib import Path
from typing import Any

import astropy.units as u
from jinwu.localization import match_positions as _match_pixels
from jinwu.localization.skymap import (
    ProbabilityIntegral,
    credible_region,
    credible_region_stats,
    load_skymap_with_table,
    probability_in_footprint,
    refined_probability,
    sky_map_footprint,
)

from .models import SkyMap

__all__ = [
    "match_positions",
    "SkyMap",
    "ProbabilityIntegral",
    "load_skymap",
    "credible_region",
    "credible_region_stats",
    "probability_in_footprint",
    "refined_probability",
    "sky_map_footprint",
]


def load_skymap(path: str | Path, *, normalize: bool = True, allow_proxy_dns: bool = False) -> SkyMap:
    """Read an LVK multi-order or ordinary HEALPix FITS sky map.

    File parsing is delegated to :func:`jinwu.localization.skymap.load_skymap_with_table`,
    which also returns the raw FITS table for provenance.  The returned density
    is always in sr^-1 and the HEALPix indices are nested UNIQ values.  A map
    with negative, non-finite, or zero probability is rejected before plotting.
    """
    raw_path = str(path)
    source_name = None
    if raw_path.lower().startswith(("http://", "https://")):
        # Sky-map URLs occur in untrusted notices, so use the alert HTTP
        # helper which validates every redirect target as well.
        from .alert import fetch_http_bytes

        content, final_url = fetch_http_bytes(raw_path, allow_proxy_dns=allow_proxy_dns)
        fileobj: Any = io.BytesIO(content)
        source_name = final_url
    else:
        fileobj = Path(path).expanduser().resolve()
    data, raw_table = load_skymap_with_table(
        fileobj,
        normalize=False,
        source_name=source_name,
    )
    result = SkyMap(
        data.uniq,
        data.levels,
        data.ipix,
        data.prob_density_sr,
        data.pixel_area_sr,
        data.pixel_probability,
        data.to_multiorder_table(),
        source=data.source,
        ordering=data.ordering,
        raw_table=raw_table,
    )
    return result.normalized() if normalize else result


def load_volume(path: str | Path) -> SkyMap:
    """Prepare a normalized multi-order distance map, retaining the original HDU columns."""
    from ligo.skymap.io import read_sky_map

    sky = load_skymap(Path(path))
    if not {"DISTMU", "DISTNORM", "DISTSIGMA"} <= set(sky.raw_table.colnames):
        raise ValueError("3D ranking requires distance layers")
    table = read_sky_map(str(path), moc=True)
    table["PROBDENSITY"] /= sky.raw_total_probability
    return replace(sky, table=table)


def match_positions(skymap, coordinates):
    """Rank positions against a local 2D FITS or LVK volume (luminosity distances)."""
    if not Path(skymap).is_file():
        raise FileNotFoundError(skymap)
    sky = load_volume(skymap) if coordinates.distance.unit.is_equivalent(u.Mpc) else load_skymap(skymap)
    return _match_pixels(sky, coordinates)
