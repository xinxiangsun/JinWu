"""Embed the actual WCS cutouts in the interactive field chart."""

from __future__ import annotations

import base64
from io import BytesIO
import json
from pathlib import Path

import astropy.units as u
from astropy.coordinates import SkyCoord
import numpy as np
from PIL import Image

from jinwu.localization.images import SkyImage
from jinwu.utils.provenance import jsonable


def image_layer(image: SkyImage, name):
    """Return a display PNG plus the original FITS projection for Aladin Lite."""
    wcs = image.wcs
    height, width = image.data.shape[:2]
    buf = BytesIO()
    Image.fromarray(image.pixels[::-1]).save(buf, format="PNG")
    header = {k: v for k, v in wcs.to_header().items() if not k.startswith(("PC", "CDELT"))}
    cd = wcs.pixel_scale_matrix
    header.update(NAXIS=2, NAXIS1=width, NAXIS2=height, CD1_1=cd[0, 0], CD1_2=cd[0, 1],
                  CD2_1=cd[1, 0], CD2_2=cd[1, 1])
    # A subimage can have its parent's CRVAL outside the visible pixels.
    center = wcs.pixel_to_world((width - 1) / 2, (height - 1) / 2).icrs
    return dict(name=name, wcs=header, center=[center.ra.deg, center.dec.deg],
                png=base64.b64encode(buf.getvalue()).decode("ascii"))


def save_aladin(folder, result, layers, name, sources, online):
    """Write an HTML field viewer with local pixel coordinates for its offline view."""
    from astropy.wcs import WCS

    circles = result["localizations"]
    for layer in layers.values():
        wcs = WCS(layer["wcs"])

        def pixels(coords):
            x, y = wcs.world_to_pixel(coords)
            return np.column_stack([x+.5, layer["wcs"]["NAXIS2"]-.5-y]).round(3).tolist()

        layer["paths"] = [
            pixels(SkyCoord(r["ra_deg"], r["dec_deg"], unit=u.deg).directional_offset_by(
                np.arange(0, 361, 5)*u.deg, r["radius_arcsec"]*u.arcsec))
            for r in circles
        ]
        for key, rows in sources.items():
            layer[key] = pixels(SkyCoord([r["ra_deg"] for r in rows], [r["dec_deg"] for r in rows],
                                         unit=u.deg)) if rows else []
    missing = [k for k, item in result["catalogs"].items() if item["status"] in ("failed", "offline")]
    warnings = ["未取得 " + "、".join(missing)] if missing else []
    if "optical" not in layers:
        warnings.append("光学底图无有效像素" if result["image_status"] == "no_coverage" else "未获得可用光学底图")
    elif result["image_status"] == "partial_coverage":
        warnings.append("光学底图只覆盖部分定位区域")
    if "rosat" in result and result["rosat"]["status"] != "completed":
        warnings.append("ROSAT 天图未取得或未完整覆盖定位圈")
    if any(a["status"] == "no_coverage" and a["survey"] == "ls-dr11"
           for a in result.get("image_query", {}).get("attempts", [])):
        warnings.append("DESI DR11 在此位置缺少有效像素")
    curves = result.get("lightcurves", {})
    if curves.get("status") == "needs_target":
        warnings.append("需指定一个候选再查询光变")
    for service, state in curves.get("services", {}).items():
        if state["status"] == "failed":
            warnings.append(f"{service} 光变查询失败")
        elif state["status"] == "pending":
            warnings.append(f"{service} 仍在排队")
        if state.get("reference_changes"):
            warnings.append("ATLAS 测光跨越参考图更换时间，请核查紫色点线前后的差分基线")
    data = dict(name=name, center=result["query_center_deg"], online=online, layers=layers,
                circles=circles, **sources,
                warning="。".join(warnings))
    if curves.get("plot"):
        data["curve"] = dict(name=curves["request"]["name"], center=curves["request"]["center_deg"],
                             png=base64.b64encode(Path(curves["plot"]).read_bytes()).decode("ascii"))
    template = Path(__file__).with_name("aladin.html").read_text(encoding="utf-8")
    payload = json.dumps(jsonable(data), ensure_ascii=False, allow_nan=False).replace("<", "\\u003c")
    html = folder / "aladin.html"
    html.write_text(template.replace("__JINWU_DATA__", payload), encoding="utf-8")
    return str(html)
