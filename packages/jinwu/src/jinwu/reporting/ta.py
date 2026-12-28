"""Short Chinese messages for EP alerts and transient follow-up."""

from __future__ import annotations

from collections.abc import Mapping
from math import ceil, log10

from astropy import units as u

from .spectral import (
    _cautions,
    _flux_record,
    _model,
    _shape_parameters,
    _spectrum_lead,
    _spectrum_values,
    format_spectrum,
)
from .values import _inline, _percent, _scalar, _sentence_value, _text, format_parameter
from .xspec import _interval


def format_position(ra_deg, dec_deg, *, frame=None, fmt="txt") -> str:
    """Format RA and Dec in degrees from scalars or angular Quantities.

    Supply a frame label such as ICRS or J2000 only if known. No coordinate
    transformation or epoch conversion is performed.
    """
    ra, dec = (_scalar(v, u.deg, u.deg) for v in (ra_deg, dec_deg))
    if not 0 <= ra < 360 or not -90 <= dec <= 90:
        raise ValueError("Expected RA in [0, 360) and Dec in [-90, 90] deg")
    suffix = f" ({_text(frame, fmt)})" if frame else ""
    if fmt == "txt":
        return f"RA, Dec = {ra:.4f}, {dec:+.4f} deg{suffix}"
    return _inline(rf"\mathrm{{RA}},\mathrm{{Dec}} = {ra:.4f}^\circ, {dec:+.4f}^\circ", fmt) + suffix


def _optical_parts(measurement, trigger_time_utc, fmt):
    from jinwu.photometry import OpticalObservation

    if isinstance(measurement, Mapping):
        measurement = OpticalObservation.from_record(measurement)
    item = measurement
    magnitude = item.magnitude is not None
    value = item.magnitude if magnitude else item.fnu
    limit = ("lower" if magnitude else "upper") if item.is_upper_limit else None
    error = None if limit else item.error
    if magnitude:
        value = value.to_value(u.mag)
        if error:
            error = tuple(v.to_value(u.mag) for v in error)
    number = _sentence_value(value, error, unit=None if magnitude else u.uJy, limit=limit, fmt=fmt, digits=4)
    symbol = " " if limit else " = "
    details = []
    if magnitude:
        details.append(_text(item.system or "星等系统未注明", fmt))
    if item.limit_sigma is not None and limit:
        details.append(
            f"{item.limit_sigma:g}σ" if fmt == "txt" else _inline(rf"{item.limit_sigma:g}\sigma", fmt)
        )
    if item.confidence is not None:
        details.append(_percent(item.confidence, fmt))
    if item.galactic_extinction_status == "corrected":
        details.append("已校正银河系消光")
    kind = {"midpoint": "中点", "start": "开始", "end": "结束"}[item.time_kind]
    if trigger_time_utc is not None:
        from astropy.time import Time

        hours = float((item.time - Time(trigger_time_utc, scale="utc")).to_value(u.hour))
        when = f"触发{'前' if hours < 0 else '后'} {abs(hours):.2f} 小时"
    else:
        when = f"{item.time.utc.isot} UTC"
    details.append(f"{kind}在{when}")
    if item.counterpart_id:
        details.append(_text(item.counterpart_id, fmt))
    group = (item.telescope, item.instrument, item.time.isot, item.source, tuple(details))
    return group, _text(item.band, fmt) + symbol + number


def _optical_readings(measurements, trigger, fmt):
    groups = {}
    for item in measurements:
        group, reading = _optical_parts(item, trigger, fmt)
        groups.setdefault(group, []).append(reading)
    for (telescope, _, _, _, details), readings in groups.items():
        yield f"{_text(telescope, fmt)} {'、'.join(readings)}（{'，'.join(details)}）"


def format_optical(measurement, *, trigger_time_utc=None, fmt="txt") -> str:
    """Format the original OpticalObservation or its to_record() mapping.

    Retain the reported magnitude system or Fnu, error, limit direction and
    measurement time (UTC, or observer hours relative to an explicit UTC
    trigger). No assumed midtime, conversion or extinction correction.
    """
    return next(_optical_readings([measurement], trigger_time_utc, fmt))


def render_ep_alert(
    obsid: str,
    *,
    cmos=None,
    autonomous_followup=None,
    gcn_notice=None,
    wxt_flux=None,
    fxt_flux=None,
    fxt_position=None,
    fmt="txt",
) -> str:
    """Compose an EP Beidou alert using explicitly reported facts only.

    Use a string to preserve leading zeros in obsid. Supply a CMOS number or
    label, optional boolean states, alert energy fluxes in erg cm^-2 s^-1 (or
    Quantities), and an optional pair of RA and Dec coordinates in degrees.
    """
    if not isinstance(obsid, str) or not obsid.strip():
        raise ValueError("obsid must be a nonempty string, including any leading zeros")
    source = ""
    if cmos is not None:
        detector = str(cmos).strip().upper().removeprefix("CMOS")
        source = f"来自 CMOS{_text(detector, fmt)} 的"
    header = f"各位好，收到{source}北斗警报 {_text(obsid, fmt)}"
    for value, yes, no in (
        (autonomous_followup, "已进入自主后随", "未进入自主后随"),
        (gcn_notice, "已发送 GCN Notice", "尚未发送 GCN Notice"),
    ):
        if value is not None:
            if not isinstance(value, bool):
                raise TypeError("autonomous_followup and gcn_notice must be booleans or None")
            header += "，" + (yes if value else no)
    lines = [header]
    fluxes = []
    for name, value in (("WXT", wxt_flux), ("FXT", fxt_flux)):
        if value is not None:
            number = _sentence_value(value, unit="erg cm-2 s-1", fmt=fmt)
            fluxes.append(f"{name} 警报流量为 {number}")
    if fluxes:
        lines.append("，".join(fluxes))
    if fxt_position is not None:
        lines.append("FXT 北斗位置为 " + format_position(*fxt_position, fmt=fmt))
    return "。".join(lines) + "。"


def _localization(sky, fmt):
    """Use explicit localizations, never the target's extraction center."""
    circles = sky.get("localizations") or ()
    if not circles:
        return ""
    from astropy.coordinates import SkyCoord

    def position(row):
        return SkyCoord(float(row["ra_deg"]), float(row["dec_deg"]), unit=u.deg)

    def latest(kind):
        return next((r for r in reversed(circles) if r["kind"] == kind), None)

    fxt = latest("fxt_ground") or latest("fxt") or latest("fxt_beidou")
    wxt = latest("wxt_ground") or latest("wxt")
    if not (fxt or wxt):
        return ""
    best = fxt or wxt
    label = {"fxt_ground": "FXT 地面", "fxt_beidou": "FXT 北斗", "wxt_ground": "WXT 地面",
             "wxt": "WXT", "fxt": "FXT"}[best["kind"]]
    label = label + "位置"
    if best.get("name"):
        label = _text(best["name"], fmt) + " 的 " + label
    text = label + "为 " + format_position(float(best["ra_deg"]), float(best["dec_deg"]), frame="ICRS", fmt=fmt)
    if fxt and wxt:
        distance = position(fxt).separation(position(wxt)).arcsec
        origin = "地面" if wxt["kind"] == "wxt_ground" else ""
        text += f"，距 WXT {origin}位置 {distance / 60:.2f} 角分"
        if wxt.get("radius_arcsec") and wxt.get("radius_source") != "workflow_default":
            side = "内" if distance <= float(wxt["radius_arcsec"]) else "外"
            text += f"，位于 WXT 误差圈{side}"
    matches = []
    for candidate in sky.get("counterparts") or ():
        separation = position(best).separation(position(candidate)).arcsec
        matches.append(f"{_text(candidate['name'], fmt)}（相距 {separation:.1f} 角秒）")
    if matches:
        text += "。候选对应体有 " + "、".join(matches)
    index = next(i for i, circle in enumerate(circles) if circle is best)
    stars = [row for row in sky.get("stellar_candidates") or () if row["circle"] == index]
    if stars and sky.get("mode") != "counterpart":
        names = [
            f"{_text(r['catalog'], fmt)} {_text(r['source_id'], fmt)}（{r['separation_arcsec']:.1f} 角秒）"
            for r in stars[:3]
        ]
        text += f"。该定位圈内有 {len(stars)} 条恒星候选记录，" + "、".join(names)
        if len(stars) > len(names):
            text += "等"
    return text + "。"


def _counterpart_summary(sky, fmt):
    search = sky.get("counterpart_search")
    if search:
        if sky.get("image_status") == "no_coverage":
            yield "所查光学底图在定位区域无有效像素。"
        elif sky.get("image_status") == "failed":
            yield "未取得可用光学底图，覆盖情况未知。"
        elif sky.get("image_status") == "partial_coverage":
            yield "光学底图仅覆盖部分定位区域。"
        elif len(sky.get("image_query", {}).get("attempts", [])) > 1:
            yield "光学底图已切换至 " + _text(sky["survey"], fmt) + "。"
        missing = sorted(key for key, source in sky["catalogs"].items() if source["status"] in ("failed", "offline"))
        if missing:
            yield "未取得 " + "、".join(_text(k, fmt) for k in missing) + "，候选信息不全。"
        if not search["count"]:
            yield "最小定位圈内没有可列出的候选，不能据此判定未探测。"
        else:
            best = search["top"][0]
            catalog = {"I/355/gaiadr3": "Gaia DR3", "J/A+A/687/A250/catalog": "STONKS",
                       "J/A+A/588/A103/cat2rxs": "ROSAT", "J/A+A/682/A34/erass1-m": "eROSITA",
                       "Reported": "已报告候选"}.get(best["catalog"], best["catalog"])
            label = _text(f"{catalog} {best['source_id']}", fmt)
            if best["catalog"] != "Reported" and best["classification"]:
                label += "（" + _text(best["classification"], fmt) + "）"
            pieces = [f"最小定位圈内有 {search['count']} 条候选记录，优先核查 {label}",
                      f"距圈心 {best['separation_arcsec']:.2f} 角秒"]
            for key, band in (("simbad_Vmag", "SIMBAD V"), ("simbad_Gmag", "SIMBAD G"), ("gaia_Gmag", "Gaia G")):
                if best.get(key) is not None:
                    pieces.append(f"{band} = {best[key]:.2f} mag")
            if best.get("distances"):
                refs = best["distances"].split(" | ")
                pieces.append("SIMBAD 文献距离 " + _text(refs[0], fmt) if len(refs) == 1
                              else f"SIMBAD 收录 {len(refs)} 条文献距离，详见候选表")
            if best.get("redshift") is not None:
                pieces.append(f"SIMBAD 红移 z = {best['redshift']:.5g}")
            if best.get("parallax_mas") is not None:
                error = best.get("parallax_error_mas")
                uncertainty = f" ± {error:.3g}" if error is not None else "（误差缺失）"
                pieces.append(f"Gaia 视差 {best['parallax_mas']:.4g}{uncertainty} mas")
            elif best.get("simbad_plx_mas") is not None:
                error = best.get("simbad_plx_error_mas")
                uncertainty = f" ± {error:.3g}" if error is not None else "（误差缺失）"
                pieces.append(f"SIMBAD 视差 {best['simbad_plx_mas']:.4g}{uncertainty} mas")
            if best.get("distance_review"):
                pieces.append("恒星距离需复核")
            elif all(best.get(k) for k in ("rgeo_pc", "rgeo_lo_pc", "rgeo_hi_pc")):
                pieces.append(f"Gaia 几何距离中位数 {best['rgeo_pc']:.4g} pc"
                              f"（16–84 分位 {best['rgeo_lo_pc']:.4g}–{best['rgeo_hi_pc']:.4g} pc）")
            for key in ("rosat", "erass"):
                if best.get(f"{key}_id"):
                    pieces.append(f"与 {_text(best[key + '_id'], fmt)} 相距 {best[key + '_offset_arcsec']:.2f} 角秒")
            if best.get("rosat_rate") is not None:
                error = best.get("rosat_rate_error")
                uncertainty = f" ± {error:.3g}" if error is not None else "（误差缺失）"
                pieces.append(f"ROSAT 计数率 {best['rosat_rate']:.4g}{uncertainty} ct/s")
            if best.get("rosat_flag"):
                pieces.append(f"2RXS Sflag = {best['rosat_flag']}，质量需复核")
            if best["shared_xray"]:
                pieces.append("历史 X 射线位置存在多重匹配")
            yield "，".join(pieces) + "。该排序仅供核查，尚未确认物理关联。"
        if (rosat := sky.get("rosat")) and rosat["status"] != "completed":
            yield "ROSAT 天图未取得或未完整覆盖定位圈。"
    if curves := sky.get("lightcurves"):
        if curves["status"] == "needs_target":
            yield "尚需指定光变查询对象。"
            return
        details = []
        for key, source in sorted(curves["services"].items()):
            if source["status"] == "matched":
                amount = f"{source['rows']} 条"
                if source.get("upper_limits"):
                    amount += f"（含 {source['upper_limits']} 条上限）"
                if source.get("excluded"):
                    amount += f"（{source['excluded']} 条拟合待复核，未绘制）"
            else:
                amount = {"empty": "无可用记录", "no_data": "未返回观测", "pending": "排队中"}.get(
                    source["status"], "查询失败")
            details.append(f"{_text(key, fmt)} {amount}")
        if details:
            yield _text(curves["request"]["name"], fmt) + " 的光变查询结果为 " + "、".join(details) + "。"
        changes = curves["services"].get("ATLAS", {}).get("reference_changes", [])
        if changes:
            epochs = [f"约 MJD {c['mjd']:.0f}" if c["approximate"] else c["utc"][:16].replace("T", " ") + " UTC"
                      for c in changes]
            yield "ATLAS 差分测光跨越参考图更换时间（" + "、".join(epochs) + "），请核查基线跳变。"
        elif curves.get("atlas_note"):
            yield "ATLAS 差分流量可能受参考图更换影响，请核对模板日期。"


def _time_range(row):
    """Round display boundaries together without collapsing narrow intervals."""
    start, stop = row["t_start"], row["t_stop"]
    span = stop - start
    if span <= 0:
        raise ValueError("Expected a positive observation interval")
    if start >= 86400 and span >= 864:
        bounds = f"{start / 86400:.2f} 至 {stop / 86400:.2f} 天"
    elif stop >= 3600 and start >= 0 and span >= 36:
        bounds = f"{start / 3600:.2f} 至 {stop / 3600:.2f} 小时"
    else:
        decimals = max(0, ceil(2 - log10(span)))
        start = round(start, decimals) or 0
        stop = round(stop, decimals) or 0
        bounds = f"{start:.12g} 至 {stop:.12g} s"
    if row.get("since_trigger"):
        return ("触发后 " if start >= 0 else "相对触发时刻 ") + bounds
    return f"相对 {row['t0_utc']} UTC {bounds}"


def _interval_text(row, *, multiple, flux_kind, fmt, common=False):
    label = "" if common else row["instrument"]
    if multiple and row.get("obsid"):
        label += " " + str(row["obsid"])
    if row.get("segment") in ("T100", "T90"):
        label += " " + row["segment"]
    elif row.get("t_start") is not None and row.get("t_stop") is not None and row.get("t0_utc"):
        times = _time_range(row)
        label = f"{label}（{times}）" if label else times
    elif row.get("segment") and (multiple or row["segment"] not in ("full", "pipeline")):
        label += " " + str(row["segment"])
    label = label.strip()
    lines = []
    span = []
    if row.get("start_utc"):
        span.append(f"始于 {row['start_utc']} UTC")
    if row.get("duration_s") is not None:
        span.append("持续约 " + _sentence_value(row["duration_s"], unit="s", digits=4, fmt=fmt))
    if span:
        lines.append("WXT 的 T100 时段" + "，".join(span) + "。")
    if row.get("is_upper_limit"):
        shape = row.get("shape") or {}
        gamma = shape.get("photon_index")
        assumption = "固定谱形" if gamma is None else f"固定光子指数为 {gamma:g}"
        band = row.get("flux_band_keV")
        energy = f"{band[0]:g}–{band[1]:g} keV " if band else ""
        kind = {"absorbed": "观测", "unabsorbed": "未吸收"}.get(row.get("flux_kind"), "")
        confidence = row.get("confidence")
        level = _percent(confidence, fmt) if confidence is not None else ""
        value = _sentence_value(row["flux"], unit="erg cm-2 s-1", limit="upper", fmt=fmt)
        if shape.get("intrinsic_nh_1e22") is not None:
            column = _sentence_value(shape["intrinsic_nh_1e22"] * 1e22, unit="cm-2", fmt=fmt)
            assumption += f"、额外吸收柱密度为 {column}"
        bound = "后验上限" if row.get("construction") == "rapid_xmm" else "上限"
        lines.append(f"{_text(label, fmt)} 在{assumption}时，{energy}{kind}流量 {value}（{level}{bound}）。")
    elif fit := row.get("fit"):
        if common:
            lines.append("，".join([_text(label, fmt), *_spectrum_values(fit, flux_kind, fmt)]) + "。")
        else:
            lines.append(format_spectrum(fit, instrument=label, flux_kind=flux_kind, fmt=fmt))
        if row.get("reference_model") and fit.get("model_key") != row["reference_model"]:
            reference = _text(row["reference_model"], fmt)
            lines.append(f"WXT 光变流量另按参考模型 {reference} 换算。")
    elif row.get("status") in ("failed", "partial"):
        lines.append(f"{_text(label, fmt)} 的能谱拟合尚未完成。")
    elif not lines:
        lines.append(f"{_text(label, fmt)} 暂无可报告的能谱结果。")
    return "".join(lines)


def _spectral_series(series, max_intervals, flux_kind, fmt):
    lines = []
    selected = series
    if max_intervals is not None and len(series) > max_intervals:
        selected = series[: max_intervals - 1] + series[-1:]
        limits = sum(bool(row.get("is_upper_limit")) for row in series)
        count = f"，其中 {limits} 个为上限" if limits else ""
        lines.append(
            f"{series[0]['instrument']} 共 {len(series)} 个时段{count}，以下列出前 {max_intervals - 1} 个和最后一个。"
        )
    models = [row.get("fit") for row in selected]
    multiple = len({r.get("obsid") for r in selected}) > 1
    common = (
        len(selected) > 1
        and all(models)
        and all(r.get("segment") for r in selected)
        and len({_model(f) for f in models}) == 1
        and len({tuple(_cautions(f)) for f in models}) == 1
    )
    if common:
        lead = _spectrum_lead(models[0], f"{series[0]['instrument']} 所列时段的能谱均", fmt)
        lines.append("，".join([lead, *_cautions(models[0])]) + "。")
    for row in selected:
        lines.append(_interval_text(row, multiple=multiple, flux_kind=flux_kind, fmt=fmt, common=common))
    return lines, [fit for fit in models if fit]


def _has_errors(fit, kind):
    return _interval(_flux_record(fit, kind), fit) or any(
        _interval(param, fit) for _, param, _, _ in _shape_parameters(fit)
    )


def render_ta_report(
    result,
    *,
    fmt="txt",
    flux_kind="unabsorbed",
    opening=None,
    notes=(),
    closing=None,
    max_intervals=3,
) -> str:
    """Compose a Chinese briefing from TApipeline.run(), a revision or saved report.

    A prepared TAResult, its ta_result.json mapping, and an observation report
    carry the required briefing fields. No external files are opened. Supply
    opening, notes (string or sequence of paragraphs) and closing as plain
    text for verified context such as an alert, morphology or follow-up plan.
    Use flux_kind='absorbed' for observed fit fluxes. Fixed-shape limits
    always retain their own definition. For long series show the first and
    last intervals and indicate omissions. Set max_intervals=None for all.
    Formats are txt, md and latex. Returns a string without a trailing newline.
    """
    if flux_kind not in ("absorbed", "unabsorbed"):
        raise ValueError("flux_kind must be 'absorbed' or 'unabsorbed'")
    if max_intervals is not None and (type(max_intervals) is not int or max_intervals < 2):
        raise ValueError("max_intervals must be at least two or None")
    if isinstance(result, Mapping):
        report = result.get("result", result)
        if "briefing" not in report and (report.get("products") or report.get("flux_rows")):
            raise ValueError("Load older reports with jinwu.ep.reporting.load_ta_report(path) first")
    else:
        report = {"briefing": result.briefing, "status": result.status, "sky": result.sky}
    data = report.get("briefing") or {}
    status, sky, pending = report.get("status"), report.get("sky"), report.get("pending")
    target = report.get("target") or {}
    temporal = report.get("temporal_fits") or {}
    name = _text(target.get("name") or data.get("name") or "该暂现源", fmt)
    trigger = target.get("trigger_time_utc") or data.get("trigger_time_utc")
    rows = data.get("spectra") or ()
    optical = data.get("optical") or ()
    wxt = [row for row in rows if row["instrument"] == "WXT"]
    fxt = [row for row in rows if row["instrument"] == "FXT"]
    if opening is not None:
        lines = [_text(opening, fmt)] if opening else []
    elif wxt and fxt:
        lines = [f"各位好，我们分析了 {name} 的 WXT 观测和 FXT 后随数据。"]
    elif fxt:
        lines = [f"各位好，已收到 {name} 的 FXT 后随数据。"]
    elif wxt:
        lines = [f"各位好，我们分析了 {name} 的 WXT 观测数据。"]
    else:
        lines = [f"各位好，以下是 {name} 的观测进展。"]
    position = _localization(sky, fmt) if sky else ""
    displayed = []
    for series in (wxt, fxt):
        if series is fxt and position:
            lines.append(position)
        if not series:
            continue
        paragraphs, models = _spectral_series(series, max_intervals, flux_kind, fmt)
        lines.extend(paragraphs)
        displayed.extend(models)
    levels = {
        (fit.get("xspec_settings") or {}).get("profile_confidence")
        for fit in displayed
        if _has_errors(fit, flux_kind)
    }
    if len(levels) == 1 and None not in levels:
        lines.append(f"所列能谱误差为单参数 {_percent(levels.pop(), fmt)} 轮廓区间。")
    if sky:
        lines.extend(_counterpart_summary(sky, fmt))
    if optical:
        values = _optical_readings(optical, trigger, fmt)
        lines.append("光学后随得到 " + "、".join(values) + "。")
        if data.get("active_counterpart") and any(not item.get("counterpart_id") for item in optical):
            lines.append("未标明对应体的测光尚未关联到指定候选体。")
    redshift = target.get("redshift", data.get("redshift"))
    if redshift is not None and redshift > 0:
        lines.append("采用的红移为 " + format_parameter("z", redshift, fmt=fmt, digits=5) + "。")
    if data.get("pileup_pending"):
        lines.append("FXT 光子堆积效应待复核。")
    if data.get("cosmic_ray_pending"):
        lines.append("WXT 宇宙线筛查待复核。")
    for label, fit in sorted(temporal.items()):
        state = fit.get("status")
        if state and state != "completed":
            curve = {"wxt": "WXT ", "combined": "合并", "joint": "联合"}.get(label, _text(label, fmt))
            reason = {"insufficient_data": "可用数据不足", "requires_review": "待复核"}.get(state, "未完成")
            lines.append(f"{curve}光变拟合{reason}。")
    if pending:
        instruments = "、".join(dict.fromkeys(_text(p["pipeline"], fmt) for p in pending if p.get("pipeline")))
        lines.append(f"{instruments} 仍有数据待获取或复核。".lstrip())
    elif status in ("needs_review", "waiting_for_input", "partial", "failed", "no_flux_measurements") and not (
        any(f.get("status") == "insufficient_data" for f in temporal.values())
        and report.get("ta_status") == "completed"
        and status == "partial"
    ):
        lines.append("本次分析尚未完成，结果待复核。")
    elif not (rows or optical or position or (sky or {}).get("counterpart_search") or (sky or {}).get("lightcurves")):
        lines.append("暂无可报告的观测结果。")
    for note in [notes] if isinstance(notes, str) else notes:
        if note:
            lines.append(_text(note, fmt))
    if closing:
        lines.append(_text(closing, fmt))
    return ("\n" if fmt == "txt" else "\n\n").join(lines)
