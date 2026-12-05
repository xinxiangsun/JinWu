"""Explicit interval extraction from calibrated, region-filtered EP events."""

from __future__ import annotations

from pathlib import Path
import re
import shutil

import numpy as np
from astropy.io import fits

from jinwu.core.data import EventData
from jinwu.core.gti import exposure_per_bins, merge_gti
from jinwu.core.instruments import DataFile, Manifest, SpectrumBundle
from jinwu.core.products import (
    NetLightcurve, collect_runtime_environment, plot_net_lightcurve, save_net_lightcurve,
)
from jinwu.core.time import Time, TimeDelta
from jinwu.utils.provenance import write_json

from .daily_common import EVENT_INPUT_PATHS, resolve_path


_EP_EPOCH_TT = Time(0, format="ep").tt


def _inherit_header(parent, extension):
    header = parent.copy()
    # A new reference or offset replaces the entire combined/split keyword group.
    for keywords in (("MJDREF", "MJDREFI", "MJDREFF"), ("TIMEZERO", "TIMEZERI", "TIMEZERF")):
        if any(key in extension for key in keywords):
            for key in keywords:
                header.pop(key, None)
    header.update(extension)
    return header


def _ep_met_offset(header):
    if str(header["TIMEUNIT"]).strip().lower() not in {"s", "sec", "second"}:
        raise ValueError("EP event TIMEUNIT must be seconds")
    scale = header["TIMESYS"].strip().lower()
    if scale not in {"tt", "tai", "utc"}:
        raise ValueError("EP event TIMESYS must be TT, TAI, or UTC elapsed seconds")
    if "MJDREFI" in header or "MJDREFF" in header:
        epoch_values = (float(header.get("MJDREFI", 0)), float(header.get("MJDREFF", 0)))
    else:
        epoch_values = (float(header["MJDREF"]),)
    epoch = Time(*epoch_values, format="mjd", scale=scale)
    # Match the mission epoch up to rounding in FITS reference keywords. FITS
    # elapsed SI seconds then stay continuous even with a UTC reference epoch.
    if abs((epoch - _EP_EPOCH_TT).to_value("s")) > 1e-6:
        raise ValueError("FITS reference epoch differs from the registered EP clock")
    if "TIMEZERI" in header or "TIMEZERF" in header:
        return float(header.get("TIMEZERI", 0)) + float(header.get("TIMEZERF", 0))
    return float(header.get("TIMEZERO", 0))


def _read_region_events(path) -> EventData:
    with fits.open(path) as hdus:
        events, gti = hdus["EVENTS"], hdus["GTI"]
        header = _inherit_header(hdus[0].header, events.header)
        gti_header = _inherit_header(header, gti.header)
        offset = _ep_met_offset(header)
        gti_offset = _ep_met_offset(gti_header)
        raw_time = np.asarray(events.data["TIME"], dtype=float)
        time = raw_time + offset
        pi = np.asarray(events.data["PI"], dtype=int)
        start = np.asarray(gti.data["START"], dtype=float) + gti_offset
        stop = np.asarray(gti.data["STOP"], dtype=float) + gti_offset
    if header["TELESCOP"].strip().upper() != "EP":
        raise ValueError(f"Expected Einstein Probe events in {path}")
    if not np.isfinite(time).all() or not len(start) or not np.isfinite([start, stop]).all() or (stop <= start).any():
        raise ValueError(f"Invalid event times or GTI in {path}")
    start, stop = merge_gti(start, stop)
    good_time = (stop - start).sum()
    if not np.isclose(float(header["EXPOSURE"]), good_time, atol=1e-4, rtol=1e-9):
        raise ValueError(f"Event exposure differs from GTI duration in {path}; provide live-time calibrated products")
    index = np.searchsorted(start, time, side="right") - 1
    valid = (index >= 0) & (time <= stop[index])
    time = time[valid]
    return EventData(
        path=Path(path), header=dict(header), meta=None, headers_dump=None,
        time=time, time_raw=raw_time[valid], time_rel=time, timezero=0.0, timezero_obj=_EP_EPOCH_TT,
        pi=pi[valid], gti_start=start, gti_stop=stop, gti=list(zip(start, stop, strict=True)),
        telescop="EP",
    )


def _reference_pha(path, events, channels):
    with fits.open(path) as hdus:
        spectrum = hdus["SPECTRUM"]
        header = spectrum.header
        for key in ("TELESCOP", "INSTRUME", "OBS_ID", "DETNAM"):
            identity = events.header.get(key)
            if identity and header.get(key) and str(identity).upper() != str(header[key]).upper():
                raise ValueError(f"Reference PHA metadata {key} does not match the events: {path}")
        if not np.array_equal(spectrum.data["CHANNEL"], channels):
            raise ValueError(f"Reference PHA channels differ from the RMF: {path}")
        columns = spectrum.columns.names
        if {"BACKSCAL", "AREASCAL"}.intersection(columns):
            raise ValueError(f"Per-channel BACKSCAL or AREASCAL is unsupported in {path}")
        systematics = spectrum.data["SYS_ERR"] if "SYS_ERR" in columns else header.get("SYS_ERR", 0)
        if np.any(np.asarray(systematics) != 0):
            raise ValueError(f"Nonzero reference PHA systematics require interval-specific calibration: {path}")
        quality = (np.asarray(spectrum.data["QUALITY"], dtype=int) if "QUALITY" in columns
                   else np.full(len(channels), int(header.get("QUALITY", 0)), dtype=int))
        backscal, areascal = float(header["BACKSCAL"]), float(header.get("AREASCAL", 1))
        if not np.isfinite([backscal, areascal]).all() or min(backscal, areascal) <= 0:
            raise ValueError(f"Invalid BACKSCAL or AREASCAL in {path}")
        if header.get("CORRFILE", "NONE").strip().upper() not in {"", "NONE"}:
            raise ValueError(f"Reference PHA uses a correction file: {path}")
        return backscal, areascal, quality


def _clip_gti(events, start, stop):
    starts = np.maximum(events.gti_start, start)
    stops = np.minimum(events.gti_stop, stop)
    valid = stops > starts
    return starts[valid], stops[valid]


def _write_segment_pha(path, events, channels, selected_pi, scaling, gti, interval, associations):
    start, stop = interval
    # Use integer channel counters on the entire RMF grid, including empty channels.
    indices = np.searchsorted(channels, selected_pi)
    counts = np.bincount(indices, minlength=len(channels))
    spectrum = fits.BinTableHDU.from_columns([
        fits.Column(name="CHANNEL", format="J", array=channels),
        fits.Column(name="COUNTS", format="J", array=counts),
        fits.Column(name="QUALITY", format="I", array=scaling[2]),
    ], name="SPECTRUM")
    header = spectrum.header
    for key in ("TELESCOP", "INSTRUME", "DETNAM", "OBS_ID", "OBJECT"):
        if key in events.header:
            header[key] = events.header[key]
    exposure = float((gti[1] - gti[0]).sum())
    epoch_fraction, epoch_days = np.modf(_EP_EPOCH_TT.to_value("mjd", subfmt="long"))
    header.update({
        "MJDREFI": int(epoch_days), "MJDREFF": float(epoch_fraction), "TIMESYS": "TT",
        "EXPOSURE": exposure, "BACKSCAL": scaling[0], "AREASCAL": scaling[1],
        "TSTART": start, "TSTOP": stop, "TIMEZERO": 0.0, "TIMEUNIT": "s", "CHANTYPE": "PI",
        "DETCHANS": len(channels), "TLMIN1": int(channels[0]), "TLMAX1": int(channels[-1]),
        "HDUCLASS": "OGIP", "HDUCLAS1": "SPECTRUM", "HDUCLAS2": "TOTAL",
        "HDUCLAS3": "COUNT", "HDUCLAS4": "TYPE:I", "HDUVERS": "1.2.1",
        "POISSERR": True, "STAT_ERR": 0, "SYS_ERR": 0, "GROUPING": 0,
        "CORRFILE": "NONE", "CORRSCAL": 0.0, **associations,
    })
    gti_hdu = fits.BinTableHDU.from_columns([
        fits.Column(name="START", format="D", unit="s", array=gti[0]),
        fits.Column(name="STOP", format="D", unit="s", array=gti[1]),
    ], name="GTI")
    for key in ("TSTART", "TSTOP", "EXPOSURE", "MJDREFI", "MJDREFF", "TIMESYS", "TIMEZERO", "TIMEUNIT"):
        if key in header:
            gti_hdu.header[key] = header[key]
    fits.HDUList([fits.PrimaryHDU(), spectrum, gti_hdu]).writeto(path, checksum=True)
    return int(counts.sum())


def _segment_curve(times, gti, interval, binsize, alpha):
    start, stop = interval
    edges = np.unique(np.r_[np.arange(0, stop - start, binsize) + start, stop])
    width = np.diff(edges)
    good = exposure_per_bins(*gti, edges)
    counts = [np.histogram(times_by_role, edges)[0] for times_by_role in times]
    source, background = [np.divide(value, good, out=np.full(len(good), np.nan), where=good > 0)
                          for value in counts]
    source_err, background_err = [np.divide(np.sqrt(value), good, out=np.full(len(good), np.nan), where=good > 0)
                                  for value in counts]
    return NetLightcurve(
        time=edges[:-1] - start + width / 2, bin_width=width, fractional_exposure=good / width,
        source_rate=source, source_error=source_err, background_rate=background,
        background_error=background_err, net_rate=source - alpha * background,
        net_error=np.hypot(source_err, alpha * background_err), alpha=alpha, timezero=start,
    )


def _fit_review(fit):
    if fit is None:
        return {"status": "unavailable"}
    shape = fit["shape_status"]
    dof = fit["statistics"]["dof"]
    flux_error = (fit.get("flux_unabs") or {}).get("error_status", "unavailable")
    status = (
        "profile_checks_passed"
        if dof > 0 and shape["status"] == "constrained" and flux_error == "ok"
        else "requires_review"
    )
    return {"status": status, "dof": dof, "shape": shape, "flux_error_status": flux_error}


def _run_events(config, target, base, output):
    from jinwu.instruments.config import instrument
    from .daily_fit import fit_daily_models, resolve_daily_fit_options
    from jinwu.core.spectrum_prep import prepare_spectra

    file_keys = EVENT_INPUT_PATHS
    required = {*file_keys, "intervals", "response_compatible"}
    optional = {
        "time_basis", "energy_band_keV", "bin_seconds", "group_min", "nh_1e22",
        "models", "reference_model", "selection_metric",
    }
    if unknown := config.keys() - required - optional:
        raise ValueError(f"Unknown [events] fields: {', '.join(sorted(unknown))}")
    if config.get("response_compatible") is not True:
        raise ValueError("Set events.response_compatible=true for matching unchanged regions and valid interval responses")
    paths = {key: resolve_path(config[key], base) for key in file_keys}
    if any(path.is_relative_to(output) for path in paths.values()):
        raise ValueError("Select an output directory outside the input files")
    roles = ("source", "background")
    events = [_read_region_events(paths[f"{role}_event"]) for role in roles]
    header = events[0].header
    for key in ("INSTRUME", "OBS_ID", "DETNAM"):
        if header.get(key) != events[1].header.get(key):
            raise ValueError(f"Source and background event metadata differ for {key}")
    actual_instrument = header["INSTRUME"].upper()
    kind = "FXT" if actual_instrument in {"FXT", "FXTA", "FXTB"} else actual_instrument
    if kind not in {"WXT", "FXT"}:
        raise ValueError(f"Unsupported EP instrument: {actual_instrument}")
    defaults = instrument(kind).spectrum
    band = tuple(map(float, config.get("energy_band_keV", defaults.fit_energy_range_keV)))
    if len(band) != 2 or not np.isfinite(band).all() or not 0 < band[0] < band[1]:
        raise ValueError("energy_band_keV must contain positive increasing limits")
    binsize = float(config.get("bin_seconds", 10))
    group_min = config.get("group_min", defaults.group_min_counts)
    if not np.isfinite(binsize) or binsize <= 0 or type(group_min) is not int or group_min < 1:
        raise ValueError("Use positive bin_seconds and integer group_min")
    nh = config.get("nh_1e22")
    redshift = float(target.get("redshift", 0.0))
    if not np.isfinite(redshift) or redshift < 0 or (nh is not None and (not np.isfinite(nh) or nh < 0)):
        raise ValueError("Galactic NH and redshift must be finite nonnegative")
    models, reference_model, selection_metric = resolve_daily_fit_options(
        config.get("models"), config.get("reference_model"), config.get("selection_metric", "aic"),
    )
    trigger = Time(target["trigger_time_utc"], scale="utc") if target.get("trigger_time_utc") else None
    trigger_met = float((trigger - _EP_EPOCH_TT).to_value("s")) if trigger is not None else None
    basis = config.get("time_basis", "met")
    if basis not in {"met", "trigger"} or (basis == "trigger" and trigger_met is None):
        raise ValueError("time_basis must be 'met' or 'trigger' with target.trigger_time_utc")
    epoch = trigger_met if basis == "trigger" else 0.0
    values = config["intervals"]
    intervals = values.items() if isinstance(values, dict) else (
        (f"segment{index:03d}", bounds) for index, bounds in enumerate(values, 1)
    )
    segments = []
    for name, bounds in intervals:
        if re.fullmatch("[A-Za-z0-9][A-Za-z0-9_-]*", name) is None:
            raise ValueError(f"Invalid segment name: {name}")
        start, stop = np.asarray(bounds, dtype=float) + epoch
        if not np.isfinite([start, stop]).all() or stop <= start:
            raise ValueError(f"Invalid time limits for {name}")
        segments.append((name, float(start), float(stop)))
    if not segments:
        raise ValueError("Declare at least one interval")
    with fits.open(paths["rmf"]) as hdus:
        ebounds = hdus["EBOUNDS"]
        if any(ebounds.columns[name].unit.lower() != "kev" for name in ("E_MIN", "E_MAX")):
            raise ValueError("Expected RMF EBOUNDS in keV")
        channels = np.asarray(ebounds.data["CHANNEL"], dtype=int)
        energy_min, energy_max = ebounds.data["E_MIN"], ebounds.data["E_MAX"]
        # Compare bounds at RMF precision so channels touching the edge from
        # outside are excluded and a matching FITS float edge is retained.
        in_band = ((energy_min >= np.asarray(band[0], dtype=energy_min.dtype))
                   & (energy_max <= np.asarray(band[1], dtype=energy_max.dtype)))
    if not len(channels) or not (np.diff(channels) > 0).all() or not in_band.any():
        raise ValueError("Invalid RMF channel grid or empty energy band")
    scaling = [_reference_pha(paths[f"{role}_pha"], region, channels) for role, region in zip(roles, events)]
    for region in events:
        if not np.isin(region.pi, channels).all():
            raise ValueError("PI values outside the supplied RMF channel grid")
    if np.any((scaling[1][2] != 0) & (scaling[0][2] == 0)):
        raise ValueError("Background PHA contains bad channels absent from the source quality mask")
    band_channels = channels[in_band & (scaling[0][2] == 0)]
    if not len(band_channels):
        raise ValueError("No usable channels in the requested energy band")
    alpha = scaling[0][0] / scaling[1][0]

    output.mkdir(parents=True, exist_ok=False)
    rmf = Path(shutil.copy2(paths["rmf"], output / "response.rmf"))
    arf = Path(shutil.copy2(paths["arf"], output / "effective_area.arf"))
    report_path = output / "event_result.json"
    report = {
        "target": target.get("name"), "status": "partial", "instrument": actual_instrument,
        "obsid": header.get("OBS_ID"), "detector": header.get("DETNAM"), "paths": paths,
        "trigger_time_utc": trigger.utc.isot if trigger is not None else None,
        "time_basis": basis, "output_time_scale": "TT", "trigger_met_s": trigger_met,
        "energy_band_keV": band, "group_min": group_min, "nh_1e22": nh,
        "energy_channel_rule": "RMF EBOUNDS fully contained in band at stored precision",
        "fit_grouping_order": "mask band before minimum-count grouping",
        "grouping_tool": "ftgrouppha" if nh is not None else None,
        "redshift": target.get("redshift"), "alpha": alpha, "backscal_source": "matching region reference PHA",
        "fit_candidates": None if nh is None else models,
        "fit_reference_model": None if nh is None else reference_model,
        "fit_selection_metric": None if nh is None else selection_metric,
        "fit_statistic": None if nh is None else "W-stat (XSPEC cstat with Poisson background)",
        "absorption": None if nh is None else {
            "additional_absorber_redshift": redshift,
            "additional_absorber_interpretation": (
                "column at provided redshift" if "redshift" in target
                else "observer-frame equivalent additional column; redshift unknown"
            ),
            "free_single_interpretation": "observer-frame total equivalent column",
        },
        "environment": collect_runtime_environment(), "segments": {},
    }
    write_json(report_path, report)
    for name, start, stop in segments:
        gti, background_gti = [_clip_gti(region, start, stop) for region in events]
        if not len(gti[0]) or gti[0].shape != background_gti[0].shape or not np.allclose(
            gti, background_gti, rtol=0, atol=1e-6,
        ):
            raise ValueError(f"Segment {name} lacks identical positive ON/OFF GTI coverage")
        stop_included = not any(other_start == stop for _, other_start, _ in segments)
        directory = output / name
        directory.mkdir()
        times, pha_paths, counts = [], [], []
        for role, region, scale, bounds in zip(roles, events, scaling, (gti, background_gti)):
            cut = (region.time >= start) & (
                (region.time <= stop) if stop_included else (region.time < stop)
            )
            channels_selected = region.pi[cut]
            times.append(region.time[cut][np.isin(channels_selected, band_channels)])
            pha = directory / f"{role}.pha"
            associations = {key: "NONE" for key in ("BACKFILE", "RESPFILE", "ANCRFILE")}
            if role == "source":
                associations.update(BACKFILE="background.pha", RESPFILE="../response.rmf", ANCRFILE="../effective_area.arf")
            counts.append(_write_segment_pha(pha, region, channels, channels_selected, scale, bounds, (start, stop), associations))
            pha_paths.append(pha)
        curve = _segment_curve(times, gti, (start, stop), binsize, alpha)
        products = save_net_lightcurve(curve, directory / "count_rate")
        products["plot"] = plot_net_lightcurve(
            curve, directory / "count_rate", title=f"{target.get('name', actual_instrument)} {name}",
            timezero=trigger_met if trigger is not None else start,
            timezero_obj=trigger if trigger is not None else _EP_EPOCH_TT + TimeDelta(start, format="sec"),
            formats=("png",),
        )[0]
        row = {
            "interval_met_s": [start, stop], "stop_included": stop_included,
            "exposure_s": float((gti[1] - gti[0]).sum()), "counts_full_pi": dict(zip(roles, counts)),
            "counts_in_band": dict(zip(roles, map(len, times))),
            "source_pha": pha_paths[0], "background_pha": pha_paths[1], "lightcurve": products,
            "fit_status": "not_requested" if nh is None else "pending",
        }
        report["segments"][name] = row
        write_json(report_path, report)
        if nh is not None:
            def product(path, role):
                return DataFile(path, role, "explicit_event_interval", "EP", kind)

            # Keep the full-channel PHA unchanged and limit the grouping input
            # so out-of-band counts cannot pull an in-band group across an edge.
            fit_source = directory / "fit_source.pha"
            with fits.open(pha_paths[0]) as hdus:
                quality = hdus["SPECTRUM"].data["QUALITY"]
                quality[~in_band & (quality == 0)] = 5
                hdus.writeto(fit_source, checksum=True)
            row["fit_source_pha"] = fit_source
            bundle = SpectrumBundle(
                product(fit_source, "source_pha"), product(pha_paths[1], "background_pha"),
                product(arf, "arf"), product(rmf, "rmf"), None, header.get("OBS_ID"),
                source_id=name,
            )
            manifest = Manifest(directory, "EP", kind, "explicit", bundles=[bundle])
            try:
                prepared = prepare_spectra(
                    manifest, outdir=directory / "prepared", group_min=group_min,
                    group_channel_range=tuple(map(int, channels[in_band][[0, -1]])), fit_energy_range_keV=band,
                )
                if not prepared.ready:
                    raise RuntimeError("; ".join(prepared.diagnostics))
                comparison = fit_daily_models(
                    prepared.spectra[0], outdir=directory / "fit",
                    galactic_nh_1e22=nh, redshift=redshift, models=models,
                    reference_model=reference_model, selection_metric=selection_metric,
                    flux_band_keV=band, plot_required=True,
                    srcname=target.get("name"), instname=f"{actual_instrument} {name}",
                )
            except (ImportError, KeyError, OSError, RuntimeError, ValueError) as exc:
                row.update(
                    fit_status="failed", fit_error=f"{type(exc).__name__}: {exc}",
                    reference_fit_review=_fit_review(None), adopted_fit_review=_fit_review(None),
                )
            else:
                row.update(
                    fit_status="partial" if comparison.failures else "completed",
                    model_comparison=comparison.to_dict(),
                    reference_fit_review=_fit_review(comparison.reference_fit),
                    adopted_fit_review=_fit_review(comparison.adopted_fit),
                    reference_flux=(
                        comparison.reference_fit.get("flux_unabs") if comparison.reference_fit else None
                    ),
                    adopted_flux=comparison.adopted_fit.get("flux_unabs"),
                )
            write_json(report_path, report)
    fit_failed = any(row["fit_status"] in {"failed", "partial"} for row in report["segments"].values())
    report["status"] = "partial" if fit_failed else "completed"
    print(write_json(report_path, report))
    return int(fit_failed)
