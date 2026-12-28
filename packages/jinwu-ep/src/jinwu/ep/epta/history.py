"""Survey light curves at a selected candidate, independent of EP temporal fits."""

from __future__ import annotations

import hashlib
from io import StringIO
import json
import os
from pathlib import Path

import astropy.units as u
import numpy as np
from astropy.coordinates import SkyCoord
from astropy.table import Table

from jinwu.localization.catalogs import ERASS, _cone, query_catalog
from jinwu.localization.counterparts import ERASS_MATCH
from jinwu.localization.lightcurves import (
    FLUX_UNIT, atlas_template_changes, check_hiligt, query_atlas, query_hiligt, query_ztf, read_atlas,
)
from jinwu.time import Time
from jinwu.utils.provenance import jsonable, sha256_file, write_ecsv, write_json

_SERVICE_ERRORS = (OSError, ValueError, TypeError, KeyError, RuntimeError, ImportError)


def _ztf_photometry(center, folder, provided, *, online):
    """Apply the same position and quality checks to fresh and replayed ZTF data."""
    raw = Path(provided) if provided else folder / "ztf_raw.ecsv"
    if raw.is_file() or provided:
        table = Table.read(raw)
    elif online:
        table = query_ztf(center)
        write_ecsv(raw, table)
    else:
        raise ValueError("Offline: supply ztf_file")
    if "query_center_deg" in table.meta:
        previous = SkyCoord(*table.meta["query_center_deg"], unit=u.deg)
        if not center.separation(previous) < .01*u.arcsec:
            raise ValueError("ZTF query is for another candidate")
    if len(table):
        offsets = center.separation(SkyCoord(table["ra"], table["dec"], unit=u.deg)).arcsec
        if any(not np.min(offsets[table["oid"] == oid]) <= 2 for oid in np.unique(table["oid"])):
            raise ValueError("ZTF object outside the requested 2 arcsec cone")
        table["separation_arcsec"] = offsets*u.arcsec
    times = table["mjd"]
    table["usable"] = np.ma.filled((table["catflags"] == 0) & np.isfinite(times) &
        np.isfinite(table["mag"]) & np.isfinite(table["magerr"]) & (table["magerr"] > 0), False)
    return table


def _save_photometry(key, table, folder, *, start, stop):
    """Keep every observation in ECSV and return only the selected rows for display."""
    times = table["MJD" if key == "ATLAS" else "mjd"]
    if start is not None:
        table["usable"] &= times >= start
    if stop is not None:
        table["usable"] &= times <= stop
    if key == "ATLAS":
        table.meta["reference_changes"] = atlas_template_changes(table)
    path = write_ecsv(folder / f"{key.lower()}.ecsv", table)
    selected = table[table["usable"]]
    info = dict(status="matched" if len(selected) else "empty", rows=len(selected),
                total=len(table), table=str(path))
    if key == "ZTF":
        info["object_ids"] = [str(i) for i in np.unique(selected["oid"])]
    else:
        info["reference_changes"] = table.meta["reference_changes"]
    return selected, info


def _xray_summary(points):
    return dict(status="matched" if points else "empty", rows=len(points),
                upper_limits=sum(p["upper_limit"] for p in points),
                excluded=sum(not p["usable"] for p in points))


def _xray_table(points):
    table = Table(rows=points)
    table.sort("mjd")
    table.meta["frame"] = "observer"
    for unit, fields in (
        (FLUX_UNIT, ("flux", "error_minus", "error_plus")),
        (u.d, ("mjd", "start_mjd", "end_mjd")),
        (u.keV, ("emin_keV", "emax_keV")),
        (u.s, ("exposure_s",)),
        (u.arcsec, ("separation_arcsec",)),
    ):
        for key in fields:
            if key in table.colnames:
                table[key].unit = unit
    return table


def _xray_point(instrument, identifier, *, mjd, band, flux, error_minus, error_plus, kind, source):
    lo, hi = map(float, band)
    if not np.isfinite([lo, hi, mjd, flux]).all() or not 0 < lo < hi or flux <= 0:
        raise ValueError(f"Invalid X-ray energy flux, band or MJD from {source}")

    def error(value):
        if value is None or np.ma.is_masked(value):
            return np.nan
        if not np.isfinite(value) or value < 0:
            raise ValueError(f"Invalid X-ray uncertainty from {source}")
        return float(value)

    return dict(instrument=instrument, source_id=str(identifier), mjd=float(mjd), emin_keV=lo, emax_keV=hi,
                flux=float(flux), error_minus=error(error_minus), error_plus=error(error_plus), flux_kind=kind,
                source=source, upper_limit=False, lower_limit=False, usable=True)


def _hiligt_points(data):
    for record in data:
        if record["_status"] == "NoDataFound":
            continue
        start, end = (Time(record[f"_{k}_date"], scale="utc") for k in ("start", "end"))
        if end < start:
            raise ValueError("Invalid HILIGT observation interval")
        upper = float(str(record.get("_ul_flux") or "").strip() or 0)
        error = None if upper else float(record["_crate_flux_err"])
        exposure = float(record["_exptime"])
        if not np.isfinite(exposure) or exposure <= 0:
            raise ValueError("Missing HILIGT exposure")
        sigma = float(record["_ulsig"]) if upper else np.nan
        if upper and not (np.isfinite(sigma) and sigma > 0):
            raise ValueError("Missing HILIGT limit significance")
        yield _xray_point(
            record["_instrum"], record["_obsid"], mjd=(start + (end - start)/2).utc.mjd,
            band=(record["_elow"], record["_ehigh"]), flux=upper or float(record["_crate_flux"]),
            error_minus=error, error_plus=error, kind="HILIGT", source=record["_mission"],
        ) | dict(
            upper_limit=upper > 0, start_mjd=start.mjd, end_mjd=end.mjd, exposure_s=exposure,
            model=json.dumps(record["_model"]), time_definition="observation midpoint", limit_sigma=sigma,
        )


def _erass_points(table, center, radius):
    if not len(table):
        return
    distances = center.separation(SkyCoord(table["RA_ICRS"], table["DE_ICRS"], unit=u.deg))
    for i in np.flatnonzero(distances <= radius):
        row = table[i]

        def flux(field):
            if field not in table.colnames or np.ma.is_masked(row[field]):
                return None
            unit = table[field].unit or FLUX_UNIT
            return (row[field]*unit).to_value(FLUX_UNIT)

        lower, upper = flux("e_MLFlux1"), flux("E_MLFlux1")
        if lower is None or upper is None:
            lower = upper = flux("s_MLFlux1")
        yield _xray_point(
            "eROSITA", row["IAUName"], mjd=row["MJD"], band=(0.2, 2.3), flux=flux("MLFlux1"),
            error_minus=lower, error_plus=upper, kind="catalog", source=ERASS,
        ) | dict(
            separation_arcsec=distances[i].arcsec, error_kind="1 sigma",
            time_definition="nearest to optical axis", start_mjd=row.get("b_MJD", np.nan), end_mjd=row.get("B_MJD", np.nan),
        )


def _ep_points(rows):
    for row in rows:
        flux = row.get("flux")
        if not flux or row.get("source_status") == "T100_calibration_support":
            continue
        if row["flux_frame"] != "observer" or u.Unit(row["flux_unit"]) != FLUX_UNIT or row["time_unit"] != "s":
            raise ValueError("Expected observer-frame EP flux in erg cm^-2 s^-1 and time in seconds")
        if not row.get("t0_utc"):
            raise ValueError("Missing UTC reference for EP evolution")
        t0 = Time(row["t0_utc"], scale="utc")
        start, center, end = [(t0 + row[key]*u.s).utc.mjd for key in ("t_start", "t_center", "t_stop")]
        if not start <= center <= end:
            raise ValueError("EP bin center is outside its interval")
        yield _xray_point(
            "EP/" + row["instrument"], row["obsid"], mjd=center, band=row["flux_band_keV"], flux=flux["value"],
            error_minus=flux.get("error_minus"), error_plus=flux.get("error_plus"),
            kind=row["flux_kind"], source=row["segment"],
        ) | dict(
            upper_limit=bool(flux.get("upper_limit")), lower_limit=bool(flux.get("lower_limit")),
            usable=flux["status"] in {"measurement", "conditional_flux", "upper_limit", "lower_limit", "fixed"},
            start_mjd=start, end_mjd=end, model=row.get("model_key") or "", confidence=flux.get("confidence") or np.nan,
            error_kind=flux.get("error_kind") or "", status=flux["status"],
            shape_status=row.get("shape_status") or "", pileup_status=row.get("pileup_status") or "",
            error_status=flux.get("source_status") or "", time_definition="EP bin center",
            provenance=(row.get("provenance") or {}).get("report") or (row.get("provenance") or {}).get("calibration", ""),
        )


def _plot_xray(ax, data, labels, *, relative_to):
    from jinwu.plotting.plotstyle import series_style

    values = data["flux"] * 1e12
    min_y = np.min(values - np.nan_to_num(data["error_minus"]) * 1e12)
    max_y = np.max(values + np.nan_to_num(data["error_plus"]) * 1e12)
    if min_y > 0 and max_y > 3 * min_y:
        ax.set_yscale("log")
        ax.set_ylim(min_y * .55, max_y * 1.45)
    else:
        ax.set_ylim(min_y - .5 * max_y, 1.35 * max_y)
    seen = set()
    for r in data:
        label = f"{r['instrument']}  {r['emin_keV']:g}–{r['emax_keV']:g} keV ({r['flux_kind']})"
        upper, lower = bool(r["upper_limit"]), bool(r["lower_limit"])
        if upper and "limit_sigma" in data.colnames and np.isfinite(r["limit_sigma"]):
            label += f"  {r['limit_sigma']:g}σ UL"
        display = None if label in seen else label
        seen.add(label)
        style = labels.setdefault(label, series_style(len(labels)))
        y = r["flux"] * 1e12
        errors = np.array([r["error_minus"], r["error_plus"]])[:, None] * 1e12
        yerr = .32*y if upper or lower else errors if np.isfinite(errors).all() else None
        x = r["mjd"]
        xerr = None
        if relative_to is not None:
            x = (Time(x, format="mjd", scale="utc") - relative_to).to_value(u.s)
            xerr = np.array([[r["mjd"]-r["start_mjd"]], [r["end_mjd"]-r["mjd"]]]) * 86400.
        check = ("shape_status" in data.colnames and r["shape_status"] == "requires_review")
        ax.errorbar(x, y, yerr=yerr, xerr=xerr, uplims=upper, lolims=lower, color=style["color"],
                    fmt=style["marker"], label=display, mfc="none" if check or yerr is None else style["color"])
    ax.set_ylabel(r"$F_X$  ($10^{-12}$ erg cm$^{-2}$ s$^{-1}$)")


def _plot_photometry(ax, key, t):
    from jinwu.plotting.plotstyle import series_style

    if key == "ATLAS":
        group = np.array([f"{r['F']}  /  {r['camera']}" for r in t])
        x, y, err = "MJD", "uJy", "duJy"
        ax.axhline(0, color=".55", lw=.7)
        for change in t.meta["reference_changes"]:
            timing = (f"≈ MJD {change['mjd']:.0f}" if change["approximate"]
                      else change["utc"][:16].replace("T", " ") + " UTC")
            ax.axvline(change["mjd"], ls=":", lw=1.5, color="#935a9c", label=f"Template {timing}")
        ax.set_ylabel("Difference flux (μJy)")
    else:
        group = np.array([f"{r['filtercode']} / {r['oid']}" for r in t])
        x, y, err = "mjd", "mag", "magerr"
        ax.invert_yaxis()
        ax.set_ylabel("PSF magnitude (mag)")
    for i, label in enumerate(sorted(set(group))):
        subset = t[group == label]
        style = series_style(i)
        ax.errorbar(subset[x], subset[y], yerr=subset[err], fmt=style["marker"], color=style["color"],
                    elinewidth=.8, label=label, capsize=1.5)


def _plot(path, name, trigger, optical, xray):
    from matplotlib import pyplot as plt
    from matplotlib.ticker import FuncFormatter, MaxNLocator
    from jinwu.plotting.plotstyle import apply_style, save_figure, set_plot_title, resolve_layout

    apply_style()
    panels = list(optical)
    excluded = 0
    if len(xray):
        excluded = int(np.count_nonzero(~xray["usable"]))
        xray = xray[xray["usable"]]
    if len(xray):
        panels.append("X-ray")
        ep = xray[np.char.startswith(np.asarray(xray["instrument"], str), "EP/")]
        if trigger is not None and len(ep) >= 2 and np.ptp(xray["mjd"]) > 10*np.ptp(ep["mjd"]):
            panels.append("EP detail")
    if not panels:
        return None
    layout = resolve_layout("stack", nrows=len(panels), fallback=(8, 3.2 * len(panels)))
    fig, axes = plt.subplots(len(panels), 1, squeeze=False, **layout["figure_kwargs"])
    labels = {}
    try:
        for ax, key in zip(axes[:, 0], panels):
            set_plot_title(ax, key, loc="left")
            detail = key == "EP detail"
            if key in optical:
                _plot_photometry(ax, key, optical[key])
            else:
                _plot_xray(ax, ep if detail else xray, labels, relative_to=trigger if detail else None)
            ax.grid(alpha=.18)
            if not detail and trigger is not None:
                ax.axvline(trigger.mjd, ls="--", color=".35", lw=1, label=f"T0  {trigger.isot[:16]} UTC")
            ax.legend(loc="lower right", bbox_to_anchor=(1, 1.01), ncols=2, fontsize="small", borderaxespad=0)
            if detail:
                ax.set_xlabel("Time since trigger (s)")
                continue
            ax.set_xlabel("MJD / UTC")
            low, high = ax.dataLim.intervalx
            span = high-low
            if span == 0:
                ax.set_xlim(low-.5, high+.5)
                ax.set_xticks([low], [f"{low:.3f}\n{Time(low, format='mjd').iso[:10]}"])
                continue
            ax.set_xlim(low-span*.055, high+span*.055)
            precision = 0 if span > 7 else 2 if span > .1 else 4 if span > .001 else 6

            def tick(value, _, decimals=precision, limits=ax.get_xlim()):
                if not limits[0] <= value <= limits[1]:
                    return ""
                stamp = Time(round(value, decimals), format="mjd", scale="utc").iso
                return f"{value:.{decimals}f}\n{stamp[:10] if decimals <= 2 else stamp[11:19]}"
            if key == "X-ray" and span > 7:
                dates = np.unique(xray["mjd"])
                if trigger is not None:
                    dates = np.union1d(dates, [trigger.mjd])
                if 2 <= len(dates) <= 5 and np.diff(dates).min() >= .14 * span:
                    ax.set_xticks(dates, [f"{d:.2f}\n{Time(d, format='mjd').iso[:10]}" for d in dates])
                    continue
            ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
            ax.xaxis.set_major_formatter(FuncFormatter(tick))
        hint = f"   ·   EP rows omitted for review: {excluded}" if excluded else ""
        set_plot_title(fig, name + hint)
        return str(save_figure(fig, path, **layout["savefig_kwargs"])["png"])
    finally:
        plt.close(fig)


def run_lightcurves(coord: SkyCoord, output, *, name="Candidate", trigger_time_utc=None,
                    atlas=False, atlas_file=None, wait_seconds=60, ztf=False, ztf_file=None,
                    mjd_min=None, mjd_max=None, hiligt=(), hiligt_files=None, erass1=None,
                    erass_match=ERASS_MATCH, erass_center: SkyCoord | None = None, xray_rows=(), online=True, cache=None):
    """Save native optical and historical X-ray measurements and a diagnostic PNG.

    Pass a scalar ICRS position, output directory and optional UTC trigger.
    ATLAS requires either a local difference file or atlas=True and ATLAS_TOKEN.
    UTC MJD bounds filter optical points only. Online ATLAS defaults to T0−30
    through T0+1 days. ZTF uses a 2 arcsec cone. Supply HILIGT mission codes
    or a mapping to local JSON and/or EP evolution rows. When online the
    eRASS1 main catalog is included by default. Pass its native table to
    replay it, True to require a query or cache hit, or False to skip.
    For a moving candidate, erass_center is its ICRS position at the
    eRASS1 epoch. Other queries still use coord.
    Returns per-service diagnostics, paths and counts. No point is added to
    the EP fits. Missing coverage or failed queries never generate upper limits.
    """
    center, _ = _cone(coord, erass_match)
    trigger = Time(trigger_time_utc, scale="utc") if trigger_time_utc else None
    if not all(type(v) is bool for v in (online, atlas, ztf)):
        raise TypeError("online, atlas and ztf must be booleans")
    if erass1 is None:
        erass1 = online
    if not isinstance(erass1, (Table, bool)):
        raise TypeError("erass1 must be a boolean or a native eRASS1 Table")
    if isinstance(hiligt, str):
        hiligt = [hiligt]
    hiligt_files = hiligt_files or {}
    missions = list(dict.fromkeys([*hiligt, *hiligt_files]))
    if any(not key.isascii() or not key.isalnum() or key in {"EP", "ATLAS", "ZTF", "eRASS1"} for key in missions):
        raise ValueError("Invalid HILIGT mission code")
    if any(not np.isfinite(v) for v in (mjd_min, mjd_max) if v is not None) or (
            mjd_min is not None and mjd_max is not None and mjd_max <= mjd_min):
        raise ValueError("Optical MJD bounds must be finite and increasing")
    position = [float(center.ra.deg), float(center.dec.deg)]
    request = dict(name=name, center_deg=position, trigger_time_utc=trigger_time_utc,
                   mjd_min=mjd_min, mjd_max=mjd_max, hiligt=missions, atlas=atlas, ztf=ztf,
                   erass_match_arcsec=float(erass_match.to_value(u.arcsec)),
                   erass1="table" if isinstance(erass1, Table) else bool(erass1))
    if erass_center is None:
        erass_center = center
    else:
        erass_center, _ = _cone(erass_center, erass_match)
        request["erass_center_deg"] = [float(erass_center.ra.deg), float(erass_center.dec.deg)]
    files = [f for f in (atlas_file, ztf_file, *hiligt_files.values()) if f]
    request["inputs"] = {str(Path(f).resolve()): sha256_file(f) if Path(f).is_file() else None for f in files}
    if len(xray_rows):
        encoded = json.dumps(jsonable(xray_rows), sort_keys=True).encode()
        request["ep_input_sha256"] = hashlib.sha256(encoded).hexdigest()
    if isinstance(erass1, Table):
        # Include masks and units. Raw bytes of object columns contain process-specific pointers.
        stream = StringIO()
        erass1.write(stream, format="ascii.ecsv")
        request["erass1_input_sha256"] = hashlib.sha256(stream.getvalue().encode()).hexdigest()
    digest = hashlib.sha256(json.dumps(jsonable(request), sort_keys=True).encode()).hexdigest()[:16]
    folder = Path(output) / digest
    folder.mkdir(parents=True, exist_ok=True)
    sources, optical, xray = {}, {}, []
    result = dict(request=request, services=sources, report=str(folder / "lightcurves.json"))
    for key, enabled in (("ATLAS", atlas or atlas_file), ("ZTF", ztf or ztf_file)):
        if not enabled:
            continue
        start, stop = mjd_min, mjd_max
        try:
            if key == "ZTF":
                table = _ztf_photometry(center, folder, ztf_file, online=online)
            elif atlas_file:
                table = read_atlas(atlas_file, coord=center)
            else:
                if trigger is None and (start is None or stop is None):
                    raise ValueError("Supply trigger_time_utc or both ATLAS MJD bounds")
                start = start if start is not None else trigger.mjd - 30.
                stop = stop if stop is not None else trigger.mjd + 1.
                job_key = hashlib.sha256(json.dumps([position, start, stop]).encode()).hexdigest()[:20]
                job = Path(cache or output) / "atlas" / job_key
                if not online and not (job / "atlas.txt").is_file():
                    raise ValueError("Offline: supply atlas_file")
                result["atlas_job"] = str(job / "job.json")
                table = query_atlas(center, mjd_min=start, mjd_max=stop, token=os.environ.get("ATLAS_TOKEN"),
                                    output=job, wait_seconds=wait_seconds)
            if key == "ATLAS":
                result["atlas_note"] = "Difference flux can jump at reference-template changes. Check ATLAS wallpaper dates."
            selected, sources[key] = _save_photometry(key, table, folder, start=start, stop=stop)
            if len(selected):
                optical[key] = selected
        except TimeoutError as exc:
            sources[key] = dict(status="pending", error=str(exc))
        except _SERVICE_ERRORS as exc:
            sources[key] = dict(status="failed", error=str(exc))
    for key in missions:
        raw = Path(hiligt_files[key]) if key in hiligt_files else folder / f"hiligt_{key}.json"
        try:
            if key in hiligt_files or raw.is_file():
                data = check_hiligt(json.loads(raw.read_text()), center, mission=key)
            elif online:
                data = query_hiligt(center, key)
            else:
                raise ValueError(f"Offline: missing HILIGT file for {key}")
            points = list(_hiligt_points(data))
            if not raw.exists():
                write_json(raw, data)
            sources[key] = dict(status="matched" if points else "no_data", raw=str(raw), rows=len(points),
                                upper_limits=sum(p["upper_limit"] for p in points), sha256=sha256_file(raw))
            xray.extend(points)
        except _SERVICE_ERRORS as exc:
            sources[key] = dict(status="failed", error=str(exc))
    if erass1 is not False:
        try:
            table = erass1
            if erass1 is True:
                raw = folder / "erass1.ecsv"
                if raw.is_file():
                    table = Table.read(raw)
                elif online:
                    table = query_catalog(erass_center, erass_match, ERASS)
                    write_ecsv(raw, table)
                else:
                    raise ValueError("Offline: supply the eRASS1 table or pass erass1=False")
            points = list(_erass_points(table, erass_center, erass_match))
            sources["eRASS1"] = _xray_summary(points)
            if erass1 is True:
                sources["eRASS1"]["raw"] = str(raw)
            xray.extend(points)
        except _SERVICE_ERRORS as exc:
            sources["eRASS1"] = dict(status="failed", error=str(exc))
    if len(xray_rows):
        try:
            points = list(_ep_points(xray_rows))
            sources["EP"] = _xray_summary(points)
            xray.extend(points)
        except _SERVICE_ERRORS as exc:
            sources["EP"] = dict(status="failed", error=str(exc))
    if xray:
        xray = _xray_table(xray)
        result["xray_table"] = str(write_ecsv(folder / "xray.ecsv", xray))
    if optical or len(xray):
        result["plot"] = _plot(folder / "lightcurves.png", name, trigger, optical, xray)
    failed = any(s["status"] in ("pending", "failed") or s.get("excluded") for s in sources.values())
    result["status"] = "partial" if failed else "completed" if result.get("plot") else "empty"
    write_json(result["report"], result)
    return result
