"""Public rolling WXT field schedule. No measured attitude, orbit or GTIs."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory

import astropy.units as u
import numpy as np
from jinwu.localization import SkyFootprint
from jinwu.time import scalar_time
from jinwu.utils.provenance import write_json

PLAN_URL = "https://ep.bao.ac.cn/ep/observation_plan/download_obsplan_fov"


def read_wxt_plan(path, *, at=None, order=6) -> list[SkyFootprint]:
    """Read EP's WXT FoV JSON. Select UTC intervals [start, stop) containing at.

    Official WXT_fov pairs are HEALPix centre RA and Dec in degrees. Verify
    the supplied grid (NSIDE=64 by default) before turning cells into MOCs.
    Empty selection means no plan information, never zero exposure.
    https://ep.bao.ac.cn/ep/observation_plan/download_latest_wxt_fov
    """
    from astropy_healpix import HEALPix
    from mocpy import MOC

    if not isinstance(order, int) or not 0 <= order <= 29:
        raise ValueError("expected a HEALPix order from 0 to 29")
    path = Path(path).expanduser().resolve()
    raw = path.read_bytes()
    rows = json.loads(raw)
    if not isinstance(rows, list):
        raise ValueError("expected a WXT plan list")
    when = scalar_time(at) if at is not None else None
    digest = hashlib.sha256(raw).hexdigest()
    hp = HEALPix(nside=2**order, order="nested")
    fields = []
    for row in rows:
        if not isinstance(row, dict) or not {"start_date_UTC", "end_date_UTC", "WXT_fov"} <= row.keys():
            raise ValueError("invalid WXT plan record")
        start, stop = scalar_time(row["start_date_UTC"]), scalar_time(row["end_date_UTC"])
        if not start < stop:
            raise ValueError("expected increasing plan times")
        if when is not None and not start <= when < stop:
            continue
        pairs = np.asarray(row["WXT_fov"], dtype=float)
        if not pairs.size or pairs.ndim != 2 or pairs.shape[1] != 2 or not np.isfinite(pairs).all():
            raise ValueError("expected finite WXT_fov pairs")
        ra, dec = pairs.T
        if np.any((ra < 0) | (ra > 360) | (abs(dec) > 90)):
            raise ValueError("out-of-range WXT_fov coordinates")
        cells = hp.lonlat_to_healpix(ra * u.deg, dec * u.deg)
        x, y = hp.healpix_to_lonlat(cells)
        if np.max(np.abs((x.deg - ra + 180) % 360 - 180)) > 1e-7 or np.max(abs(y.deg - dec)) > 1e-7:
            raise ValueError(f"WXT_fov centres do not match HEALPix order {order}")
        cells = np.unique(cells)
        moc = MOC.from_healpix_cells(ipix=cells.astype(np.uint64),
                                     depth=np.full(cells.size, order, dtype=np.uint8), max_depth=order)
        fields.append(SkyFootprint("WXT plan", moc, kind="planned", source=str(path),
                                   valid_from=start, valid_to=stop,
                                   metadata=dict(instrument="WXT", predicted=True, sha256=digest,
                                                 native_moc_order=order, pixels=len(cells))))
    return sorted(fields, key=lambda f: f.valid_from)


def fetch_wxt_plan(cache) -> Path:
    """Fetch one public WXT schedule into a new dated snapshot. Return the JSON path.

    A failed refresh raises an exception. For offline use, call read_wxt_plan
    on an explicitly selected file. No credentials or environment proxies.
    """
    import requests
    from jinwu.utils.http import public_get

    root = Path(cache).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    with requests.Session() as session, TemporaryDirectory(dir=root) as tmp:
        session.trust_env = False
        with public_get(PLAN_URL, get=session.get, stream=True, timeout=60.) as response:
            file = Path(tmp) / "wxt-plan.json"
            with file.open("wb") as out:
                for chunk in response.iter_content(1024 * 128):
                    if out.tell() + len(chunk) > 64 * 1024**2:
                        raise ValueError("WXT plan exceeds 64 MiB")
                    out.write(chunk)
            now = datetime.now(timezone.utc)
            fields = read_wxt_plan(file)
            if not fields:
                raise ValueError("empty WXT plan")
            digest = fields[0].metadata["sha256"]
            write_json(file.with_suffix(".source.json"), dict(
                url=PLAN_URL, final_url=response.url, downloaded_at=now.isoformat(), sha256=digest,
            ))
        folder = root / (now.strftime("%Y%m%dT%H%M%S%fZ-") + digest[:12])
        file.parent.rename(folder)
    return folder / file.name
