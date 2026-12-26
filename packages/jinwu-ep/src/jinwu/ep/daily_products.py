"""Fit supplied Larry WXT spectra and calibrate their corrected light curve."""

from __future__ import annotations

from contextlib import chdir
import json
from pathlib import Path
import re
import shutil

import numpy as np

from jinwu.instruments.config import WXT
from jinwu.integrations.xspec.session import xspec_session
from jinwu.ogip.channels import channel_mask_for_band
from jinwu.ogip.validation import validate_arf_grid

from .daily_archive import is_larry_target_name, iter_larry_cases, open_archive
from .daily_fit import DEFAULT_REFERENCE_MODEL, fit_daily_models, resolve_daily_fit_options


# The packaged Larry light curve and PHA must describe the same WXT passband.
_BAND = WXT.default_spectrum.fit_energy_range_keV
_SEGMENT = re.compile(r"all|peak|split_[0-9]+")


def _discover(root, target):
    matches = [(case, name, row) for case, name, row, _ in iter_larry_cases(root)
               if target is None or target == name]
    if len(matches) != 1:
        raise ValueError(f"Expected one Larry target in {root}; found {[row[1] for row in matches]}. Use --target to select one.")
    case, name, row = matches[0]
    if not is_larry_target_name(name):
        raise ValueError(f"Invalid target name in results.csv: {name!r}")
    spectra = case / "spec_new" / name
    light_curves = sorted((case / "lc_data_new").glob("*.npz"))
    light_curves = [item for item in light_curves if item.stem.startswith(name + "_lc_")]
    if len(light_curves) > 1 and row.get("auto_obs") in {"0", "1"}:
        light_curves = [item for item in light_curves
                        if item.stem.endswith("_auto_obs") == (row["auto_obs"] == "1")]
    if not spectra.is_dir() or len(light_curves) != 1:
        raise ValueError(f"Expected spectra and exactly one matching light-curve NPZ for {name} in {case}")
    return name, row, spectra, light_curves[0]


def _spectrum(directory, *, required=True):
    from astropy.io import fits

    if not directory.is_dir() and not required:
        return None
    sources = []
    for path in sorted(directory.glob("*.pha")):
        header = fits.getheader(path, "SPECTRUM")
        if header.get("INSTRUME", "").strip().upper() == "WXT" and (
            str(header.get("BACKFILE", "")).strip().lower() not in {"", "none"}
        ):
            sources.append((path, header))
    if len(sources) != 1:
        raise ValueError(f"Expected one WXT source PHA with a background link in {directory}")
    source, header = sources[0]
    paths = {"source_pha": source}
    for key, role in (("BACKFILE", "background_pha"), ("RESPFILE", "rmf"), ("ANCRFILE", "arf")):
        name = str(header.get(key, "")).strip()
        # Headers from archives can carry runner path prefixes. Resolve the
        # exact named file beside the PHA, within this spectral interval.
        linked = directory / Path(name).name
        if not name or linked.resolve().parent != directory.resolve() or not linked.is_file():
            raise ValueError(f"{source.name} links {key}={name!r}; expected that file in {directory}")
        paths[role] = linked
    return paths


def _inspect_spectrum(paths, *, channel_rule):
    from astropy.io import fits

    with (fits.open(paths["source_pha"]) as source, fits.open(paths["background_pha"]) as background,
          fits.open(paths["rmf"]) as rmf, fits.open(paths["arf"]) as arf):
        ebounds = rmf["EBOUNDS"].data
        in_band = channel_mask_for_band(rmf["EBOUNDS"], _BAND, rule=channel_rule)
        channels = np.asarray(ebounds["CHANNEL"], dtype=int)
        elo, ehi = ebounds["E_MIN"].astype(float), ebounds["E_MAX"].astype(float)
        matrix = rmf["MATRIX"].data
        response = arf["SPECRESP"].data
        validate_arf_grid(matrix["ENERG_LO"], matrix["ENERG_HI"], response["ENERG_LO"],
                          response["ENERG_HI"], response["SPECRESP"])
        headers = {
            "source_pha": source["SPECTRUM"].header, "background_pha": background["SPECTRUM"].header,
            "rmf": rmf["MATRIX"].header, "arf": arf["SPECRESP"].header,
        }
        if any(header.get("INSTRUME", "").strip().upper() != "WXT" for header in headers.values()):
            raise ValueError(f"Source, background, RMF and ARF must be WXT products: {paths['source_pha']}")
        detectors = {role: header.get("DETNAM") for role, header in headers.items()}
        named_detectors = {value.strip().upper() for value in detectors.values()
                           if value and value.strip().upper() not in {"", "NONE", "UNKNOWN"}}
        warnings = (["Archived PHA/response DETNAM values differ. Verify detector provenance."]
                    if len(named_detectors) > 1 else [])
        values = []
        for hdus in (source, background):
            hdu = hdus["SPECTRUM"]
            header, data = hdu.header, hdu.data
            if not np.array_equal(data["CHANNEL"], channels) or "COUNTS" not in data.names:
                raise ValueError(f"Spectrum is not channel-matched WXT count data: {hdus.filename()}")
            if (not header.get("POISSERR") or header.get("TIMESYS", "").upper() != "TT"
                    or header.get("TIMEZERO", 0.0) != 0.0 or "AREASCAL" in data.names
                    or header.get("AREASCAL", 1.0) != 1.0 or "BACKSCAL" in data.names):
                raise ValueError(f"Expected Poisson counts, scalar BACKSCAL, unit AREASCAL and unshifted EP TT timestamps: {hdus.filename()}")
            if np.any(data["COUNTS"] < 0):
                raise ValueError(f"Negative PHA counts: {hdus.filename()}")
            exposure, scale = float(header["EXPOSURE"]), float(header["BACKSCAL"])
            gti = np.column_stack([hdus["GTI"].data[column] for column in ("START", "STOP")])
            if (not np.isfinite(exposure * scale) or min(exposure, scale) <= 0
                    or not len(gti) or not np.all(np.isfinite(gti)) or np.any(gti[:, 1] <= gti[:, 0])
                    or np.any(gti[1:, 0] < gti[:-1, 1]) or not header.get("OBS_ID")):
                raise ValueError(f"Invalid PHA observation, exposure, BACKSCAL or GTI: {hdus.filename()}")
            values.append((header["OBS_ID"], exposure, scale, gti, data["COUNTS"].astype(np.int64)))
    (obsid, exposure, scale, gti, on), (bg_obsid, bg_exposure, bg_scale, bg_gti, off) = values
    if obsid != bg_obsid or gti.shape != bg_gti.shape or not np.allclose(gti, bg_gti, rtol=0, atol=1e-6):
        raise ValueError(f"WXT source and background have different observation IDs or GTIs: {paths['source_pha']}")
    return {
        "obsid": str(obsid), "exposure_s": exposure, "gti": gti, "channels": channels,
        "elo": elo, "ehi": ehi, "in_band": in_band, "on": on, "off": off, "channel_rule": channel_rule,
        "alpha": exposure * scale / (bg_exposure * bg_scale),
        "detnam": detectors, "warnings": warnings,
    }


def _same_window(audit, bounds):
    return np.allclose(audit["gti"][[0, -1], [0, 1]], bounds, rtol=0, atol=1e-6)


def _verify_equivalent_spectra(first, second):
    from astropy.io import fits

    extensions = {"source_pha": ("SPECTRUM", "GTI"), "background_pha": ("SPECTRUM", "GTI"),
                  "rmf": ("MATRIX", "EBOUNDS"), "arf": ("SPECRESP",)}
    for role, names in extensions.items():
        with fits.open(first[role]) as left, fits.open(second[role]) as right:
            for name in names:
                a, b = left[name], right[name]
                keys = ("EXPOSURE", "BACKSCAL", "AREASCAL", "POISSERR", "QUALITY", "CHANTYPE",
                        "DETCHANS", "HDUCLAS2", "HDUCLAS3", "TLMIN4")
                equal = (a.columns.names == b.columns.names and len(a.data) == len(b.data)
                         and all(a.header.get(key) == b.header.get(key) for key in keys))
                for column in a.columns.names if equal else ():
                    aval, bval = a.data[column], b.data[column]
                    if aval.dtype == object or bval.dtype == object:
                        equal &= all(np.array_equal(aa, bb) for aa, bb in zip(aval, bval, strict=True))
                    else:
                        equal &= np.array_equal(aval, bval)
                if not equal:
                    raise ValueError(f"Two spectra cover T100 but have different {role} {name} data: "
                                     f"{first[role]} and {second[role]}")


def _t100_spectrum(spectra, bounds, *, channel_rule):
    candidates = []
    for name in ("all", "split_000"):
        paths = _spectrum(spectra / name, required=False)
        if paths is not None:
            audit = _inspect_spectrum(paths, channel_rule=channel_rule)
            if _same_window(audit, bounds):
                candidates.append((paths, audit))
    if not candidates:
        raise ValueError(f"No full T100 spectrum in {spectra} matches results.csv T0 and T100")
    if len(candidates) == 2:
        _verify_equivalent_spectra(candidates[0][0], candidates[1][0])
    return candidates[0]


def _load_light_curve(path, bounds, audit, alpha):
    with np.load(path, allow_pickle=False) as data:
        t0, stop = bounds
        time = data["time_series"] - t0
        raw_net = np.asarray(data["raw_corrected_counts"], dtype=float)
        corrected_on = np.asarray(data["corrected_counts_src"], dtype=float)
        corrected_off = np.asarray(data["corrected_counts_back"], dtype=float)
        corrected_net = np.asarray(data["corrected_counts"], dtype=float)
        intervals = np.asarray(data["valid_intervals"], dtype=float) - t0
        native_edges = np.linspace(0, stop - t0, len(time) + 1)
        snr_keys = ("time_series_SN", "time_err_series_SN", "countrate_series_SN", "countrate_err_series_SN")
        snr_saved = None
        if all(key in data for key in snr_keys):
            center, half_width, rate, error = (np.asarray(data[key], dtype=float) for key in snr_keys)
            snr_saved = np.column_stack((center - t0 - half_width, center - t0 + half_width, rate, error))
        if (not len(time) or not np.allclose(data["T0_T100"], bounds, rtol=0, atol=1e-6)
                or not np.allclose(time, data["raw_time_series"] - t0, rtol=0, atol=1e-6)
                or not np.allclose(time, (native_edges[1:] + native_edges[:-1]) / 2, rtol=0, atol=1e-6)):
            raise ValueError(f"NPZ does not use the uniform T100 native time grid: {path}")
    vectors = (raw_net, corrected_on, corrected_off, corrected_net)
    if any(vec.shape != time.shape or vec.ndim != 1 or not np.all(np.isfinite(vec)) for vec in vectors):
        raise ValueError(f"Invalid native light-curve arrays: {path}")
    if (np.any(corrected_on < 0) or np.any(corrected_off < 0)
            or not np.allclose(corrected_net, corrected_on - alpha * corrected_off, rtol=0, atol=1e-9)):
        raise ValueError(f"NPZ corrected ON/OFF arrays disagree with the background scale: {path}")
    gti = audit["gti"] - t0
    if intervals.shape != gti.shape or not np.allclose(intervals, gti, rtol=0, atol=1e-6):
        raise ValueError(f"NPZ valid intervals disagree with the T100 PHA GTI: {path}")
    exposure = np.zeros(len(time))
    for start, stop in gti:
        exposure += np.clip(np.minimum(native_edges[1:], stop) - np.maximum(native_edges[:-1], start), 0, None)
    if not np.isclose(exposure.sum(), audit["exposure_s"], rtol=0, atol=1e-6):
        raise ValueError(f"NPZ time coverage disagrees with the T100 PHA exposure: {path}")

    # Recover exact native raw ON and OFF using n_net = n_on − alpha*n_off
    # and the independently measured matched-band PHA totals.
    in_band = audit["in_band"]
    expected = (int(audit["on"][in_band].sum()), int(audit["off"][in_band].sum()))
    values, inverse = np.unique(raw_net, return_inverse=True)
    candidate_off = np.arange(expected[1] + 1)
    raw_pairs = []
    for net in values:
        candidate_on = net + alpha * candidate_off
        rounded = np.rint(candidate_on)
        valid = (rounded >= 0) & (rounded <= expected[0]) & (np.abs(candidate_on - rounded) < 1e-8)
        if valid.sum() != 1:
            raise ValueError(f"Cannot uniquely recover native raw ON/OFF from {path} and the {_BAND} keV PHA")
        raw_pairs.append((int(rounded[valid][0]), int(candidate_off[valid][0])))
    on, off = np.asarray(raw_pairs)[inverse].T
    if (on.sum(), off.sum()) != expected:
        raise ValueError(f"Integrated NPZ raw ON/OFF {on.sum(), off.sum()} differs from {_BAND} keV PHA {expected}")
    if np.any((exposure <= 0) & ((on > 0) | (off > 0) | (corrected_on > 0) | (corrected_off > 0))):
        raise ValueError(f"NPZ contains counts outside its valid intervals: {path}")

    # Approximate sum of squared event weights from each raw count and the
    # mean correction in its native region/bin.
    var_on = np.divide(corrected_on**2, on, out=np.zeros_like(corrected_on), where=on > 0)
    var_off = np.divide(corrected_off**2, off, out=np.zeros_like(corrected_off), where=off > 0)
    native = {
        "edges": native_edges, "exposure": exposure, "on": on, "off": off, "net": corrected_net,
        "variance": var_on + alpha**2 * var_off, "gti_count": np.asarray(len(gti)),
    }
    if snr_saved is not None:
        native["saved_snr_rates"] = snr_saved
    return native, {
        "corrected_on_counts_without_raw_events": float(corrected_on[on == 0].sum()),
        "corrected_off_counts_without_raw_events": float(corrected_off[off == 0].sum()),
    }


def _prepare_larry_spectrum(paths, output, name, obsid, min_counts, channel_range, channel_rule, target_bins):
    from jinwu.spectral.spectrum_prep import PreparedSpectrum
    from jinwu.ftools.ftgrouppha import ftgrouppha

    output.mkdir(parents=True)
    local_paths = {key: output / path.name for key, path in paths.items()}
    for key, path in paths.items():
        shutil.copyfile(path, local_paths[key])

    grouped_path = output / ("grouped_auto.pha" if target_bins else f"grouped_g{min_counts}.pha")
    grouping = ftgrouppha(
        local_paths["source_pha"], grouped_path, min_counts, channel_range=channel_range,
        target_bins=target_bins,
        bkg=local_paths["background_pha"], rmf=local_paths["rmf"], arf=local_paths["arf"], clobber=False,
    )
    if not grouping["success"]:
        raise RuntimeError(f"ftgrouppha failed for {paths['source_pha']}: {grouping}")
    return PreparedSpectrum(
        instrument="WXT", obsid=obsid, module=None, detector=None, source_id=name,
        grouped_pha=grouped_path, group_min=grouping.get("group_min", min_counts), energy_range_keV=_BAND,
        group_target_bins=target_bins, grouped_bins=grouping.get("groups"),
        group_channel_range=channel_range, channel_rule=channel_rule, **local_paths,
    )


def _fit_spectrum(paths, audit, output, name, nh, redshift, min_counts, *, cache_root=None,
                  group_target_bins=None, **fit_options):
    from astropy.io import fits

    channels, in_band = audit["channels"], audit["in_band"]
    lo, hi = map(int, channels[in_band][[0, -1]])
    grouping = (name, audit["obsid"], min_counts, (lo, hi), audit["channel_rule"], group_target_bins)
    if cache_root is None:
        prepared = _prepare_larry_spectrum(paths, output, *grouping)
    else:
        from .daily_state import run_product_stage
        from .fit_cache import candidate_fitter, prepared_spectrum
        from jinwu.utils.provenance import write_json
        from jinwu.ftools.ftgrouppha import ftgrouppha
        from jinwu.workflows.pipeline import module_source_path

        def operation(attempt):
            spectrum = _prepare_larry_spectrum(paths, attempt, *grouping)
            write_json(attempt / "spectrum.json", spectrum)

        grouped = run_product_stage(
            cache_root / "larry_groups" / name, inputs=list(paths.values()),
            code=(Path(__file__), module_source_path(ftgrouppha)),
            settings={"channel_range": (lo, hi), "group_min": min_counts, "channel_rule": audit["channel_rule"],
                      "group_target_bins": group_target_bins},
            report_name="spectrum.json", operation=operation,
        )
        prepared = prepared_spectrum(json.loads(grouped.read_text()))
        fit_options["candidate_fitter"] = candidate_fitter(cache_root / "larry_candidates")
        output.mkdir()
    grouped_path = prepared.grouped_pha
    min_counts = prepared.group_min
    grouped = fits.getdata(grouped_path, "SPECTRUM")
    selected = in_band & (grouped["QUALITY"] == 0)
    starts = np.flatnonzero(grouped["GROUPING"][selected] == 1)
    if (not len(starts) or starts[0] != 0 or np.any(grouped["QUALITY"][~in_band] == 0)
            or not np.array_equal(grouped["CHANNEL"], channels)
            or not np.array_equal(grouped["COUNTS"], audit["on"])
            or (group_target_bins is None and np.any(np.add.reduceat(audit["on"][selected], starts) < min_counts))):
        raise ValueError(f"ftgrouppha did not produce valid in-band groups for {paths['source_pha']}")
    comparison = fit_daily_models(
        prepared, outdir=output, flux_band_keV=_BAND,
        explicit_bindings=True, stat_method="cstat",
        abundance="wilm", cross_section="vern", galactic_nh_1e22=nh, redshift=redshift,
        error_delta_stat=1, srcname=name, instname="WXT", plot_formats=(), **fit_options,
    )
    result = comparison.reference_fit
    reference_model = comparison.reference_key
    if result is None:
        raise RuntimeError(f"Reference model {reference_model} failed for {paths['source_pha']}: "
                           f"{comparison.failures.get(reference_model)}")
    fit_on, fit_off = int(audit["on"][selected].sum()), int(audit["off"][selected].sum())
    net_counts = fit_on - audit["alpha"] * fit_off
    plots = {}
    for key, candidate in comparison.candidates.items():
        if (candidate["effective_statistic"] != "wstat" or not candidate["effective_statistic_verified"]
                or candidate["noticed_channel_count"] != len(starts)
                or not np.isclose(candidate["conversion"]["counts"], net_counts, rtol=0, atol=1e-3)):
            raise RuntimeError(f"XSPEC candidate {key} did not use the selected W-stat groups for {paths['source_pha']}")
        figure = Path(candidate["fit_products"]["result_json"]).with_name("spectrum.png")
        _plot_fit(candidate, figure, name, min_counts)
        plots[key] = str(figure.relative_to(output.parent))
    figure = output / "spectrum.png"
    shutil.copyfile(output.parent / plots[reference_model], figure)
    return {
        "obsid": audit["obsid"], "exposure_s": audit["exposure_s"], "alpha_ogip": audit["alpha"],
        "detnam": audit["detnam"], "input_warnings": audit["warnings"],
        "native_channel_range": [lo, hi], "native_band_on": int(audit["on"][in_band].sum()),
        "native_band_off": int(audit["off"][in_band].sum()), "fit_band_on": fit_on,
        "fit_band_off": fit_off, "fit_band_groups": int(len(starts)), "grouping_tool": "ftgrouppha",
        "fit_band_bad_channels": int(np.count_nonzero(in_band & ~selected)),
        "fit_band_keV_effective": next(iter(result["noticed_energy_ranges"].values())),
        "statistic": result["statistics"], "effective_statistic": result["effective_statistic"], "model": result["model"],
        "reference_shape_status": result["shape_status"],
        "photon_index": result["parameters"].get("powerlaw.PhoIndex"), "flux_unabsorbed": result["flux_unabs"],
        "fit_json": str(Path(result["fit_products"]["result_json"]).relative_to(output.parent)),
        "spectrum_plot": str(figure.relative_to(output.parent)),
        "model_comparison_json": str(Path(comparison.comparison_json).relative_to(output.parent)),
        "model_comparison_txt": str(Path(comparison.comparison_txt).relative_to(output.parent)),
        "candidate_spectrum_plots": plots, "candidate_failures": comparison.failures,
        "adopted_model": comparison.adopted_key, "adopted_model_reason": comparison.adopted_reason,
        "reference_model": reference_model, "selection_metric": comparison.selection_metric,
        "group_min": min_counts, "grouping_type": "min", "channel_rule": audit["channel_rule"],
        "group_target_bins": group_target_bins,
    }


@xspec_session()
def _plot_fit(result, figure, name, min_counts, *, figsize=None):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter
    from jinwu.plotting.plot import plotfit
    from jinwu.plotting.plotstyle import fit_panel_aspect, resolve_layout, save_figure
    import xspec

    products = result["fit_products"]
    with chdir(products["replay_cwd"]):
        xspec.AllData.clear()
        xspec.AllModels.clear()
        xspec.Xset.restore(products["xcm"])
    # Xset.save rounds parameter values. Restore full precision without refitting.
    model = xspec.AllModels(1)
    for parameter in result["parameters"].values():
        if not parameter["link"]:
            model(parameter["index"]).values = parameter["value"]
    if not np.isclose(xspec.Fit.statistic, result["statistics"]["value"], rtol=0, atol=1e-4):
        raise RuntimeError(f"XSPEC replay disagrees with the fitted statistic: {products['xcm']}")
    _, fig = plotfit(name, "WXT", min_counts, result["model"], outputdir=figure.parent,
                     output_format="", figsize=figsize, statistic_label="W-stat")
    try:
        for axis, panel in zip(fig.axes[:2], ("ldata", "eeufspec"), strict=True):
            if not any(line.get_linestyle() == "-" for line in axis.lines):
                raise RuntimeError(f"No positive XSPEC model values for {panel}")
        fig.axes[0].set_xlim(_BAND[0] * 0.98, _BAND[1] * 1.02)
        fig.axes[0].set_ylabel("Net rate density\n" r"(ct s$^{-1}$ keV$^{-1}$)")
        fig.axes[-1].xaxis.set_major_locator(FixedLocator([0.5, 0.7, 1.0, 1.5, 2.0, 3.0, 4.0]))
        fig.axes[-1].xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
        fig.axes[-1].xaxis.set_minor_formatter(NullFormatter())
        for axis in fig.axes[:-1]:
            axis.tick_params(axis="x", which="both", labelbottom=False)
        layout = resolve_layout("spectrum", nrows=3, figsize=figsize)
        fit_panel_aspect(fig.axes[0], figsize=figsize)
        save_figure(fig, figure, dpi=300, **layout["savefig_kwargs"])
    finally:
        plt.close(fig)


def _fixed_starts(edges, seconds):
    native_width = edges[1] - edges[0]
    if not np.isfinite(seconds) or seconds < native_width / 2:
        raise ValueError(f"Bin width must be finite and at least half a native bin ({native_width / 2:g} s)")
    stride = max(1, round(seconds / native_width))
    return np.arange(0, len(edges) - 1, stride)


def _light_curve_tables(native, alpha, bin_width, flux_bin_width):
    from jinwu.statistics.significance import li_ma_snr

    edges, on, off = (native[key] for key in ("edges", "on", "off"))
    count_starts = _fixed_starts(edges, bin_width)
    if flux_bin_width is None:
        if int(native["gti_count"]) != 1:
            raise ValueError("Adaptive flux bins currently require one continuous GTI. Use --flux-bin-seconds for fixed bins.")
        cum_on, cum_off = np.r_[0, on.cumsum()], np.r_[0, off.cumsum()]

        def local_snr(start, stop):
            return li_ma_snr(cum_on[stop] - cum_on[start], cum_off[stop] - cum_off[start], alpha)

        cut = [0]
        for stop in np.flatnonzero(on[:-1]) + 1:
            if local_snr(cut[-1], stop) > 3:
                cut.append(stop)
        while len(cut) > 1 and local_snr(cut[-1], len(on)) <= 3:
            cut.pop()
        if len(cut) == 1 and local_snr(0, len(on)) <= 3:
            raise ValueError("T100 does not reach raw ON/OFF Li–Ma > 3. Use --flux-bin-seconds for signed fixed bins.")
        flux_starts = np.asarray(cut)
    else:
        flux_starts = _fixed_starts(edges, flux_bin_width)

    def aggregate(starts):
        stops = np.r_[starts[1:], len(on)]
        start, stop = edges[starts], edges[stops]
        exp, net, var, n_on, n_off = (
            np.add.reduceat(native[key], starts) for key in ("exposure", "net", "variance", "on", "off")
        )
        snr = [li_ma_snr(n, m, alpha) if live > 0 else np.nan
               for n, m, live in zip(n_on, n_off, exp, strict=True)]
        rate = np.divide(net, exp, out=np.full_like(net, np.nan), where=exp > 0)
        error = np.divide(np.sqrt(var), exp, out=np.full_like(var, np.nan), where=exp > 0)
        return np.column_stack((start, stop, exp, n_on, n_off, snr, net, rate, error))

    return aggregate(count_starts), aggregate(flux_starts)


def _render_curves(native, summary, output, count, flux, style, *, figsize=None):
    import matplotlib.pyplot as plt
    from jinwu.ogip.data import LightcurveData
    from matplotlib.colors import to_rgba
    from jinwu.plotting.plotstyle import (
        apply_style, fit_panel_aspect, get_style, resolve_layout, save_figure, series_style, set_log_axis,
        set_plot_title,
    )
    from jinwu.workflows.products import FluxPoint, plot_flux_points
    from jinwu.reporting import format_column_density, format_photon_index

    apply_style()
    palette = get_style()["palette"]
    if "saved_snr_rates" in native:
        np.savetxt(output / "count_rate_npz_snr.csv", native["saved_snr_rates"], delimiter=",", fmt="%.12g",
                   comments="", header="start_s,stop_s,arf_corrected_net_rate_ct_s,npz_rate_error_ct_s")

    ecf = summary["calibration"]["flux_per_arf_corrected_count_erg_cm2"]
    flux_values = flux[:, -2] * ecf
    live = flux[:, 2] > 0
    if not np.isclose(np.average(flux_values[live], weights=flux[live, 2]),
                      summary["calibration"]["mean_flux_erg_cm2_s"], rtol=1e-9, atol=0):
        raise RuntimeError("Rebinned flux does not preserve the fitted T100 mean")
    columns = "start_s,stop_s,exposure_s,raw_on,raw_off,li_ma_local_sigma,arf_corrected_net_counts"
    np.savetxt(output / "count_rate.csv", count, delimiter=",", fmt="%.12g", comments="",
               header=columns + ",arf_corrected_net_rate_ct_s,approx_counting_error_ct_s")
    np.savetxt(output / "flux_curve.csv", np.column_stack((flux[:, :-2], flux_values, flux[:, -1] * ecf)),
               delimiter=",", fmt="%.12g", comments="",
               header=columns + ",unabsorbed_flux_erg_cm2_s,approx_counting_error_erg_cm2_s")

    title = f"{summary['target']} WXT · {_BAND[0]:g}–{_BAND[1]:g} keV"
    trigger = style["trigger_offset_s"]
    layout = resolve_layout("single", figsize=figsize, fallback=(8, 3.5))
    fig, ax = plt.subplots(**layout["figure_kwargs"], gridspec_kw=layout["gridspec_kw"])
    narrow = fig.get_figwidth() * 72 / plt.rcParams["font.size"] < 38
    time_label = (f"Observer time since T0 (s)\nT0 = {summary['t0_utc']} UTC" if narrow
                  else f"Observer time since {summary['t0_utc']} UTC (s)")
    ax.axhline(0, color=palette["reference"])
    count_curve = LightcurveData(
        path=output / "count_rate.csv", header={}, meta=None, headers_dump=None,
        columns=("TIME", "RATE", "ERROR"), time=np.mean(count[:, :2], axis=1),
        bin_lo=count[:, 0], bin_hi=count[:, 1], bin_exposure=count[:, 2],
        rate=count[:, -2], rate_err=count[:, -1], value=count[:, -2], error=count[:, -1], is_rate=True,
    )
    count_curve.plot(ax=ax, title=title, stairs=True)
    ax.set_xlabel(time_label, loc="right" if narrow else "center")
    energy = f"{_BAND[0]:g}–{_BAND[1]:g} keV"
    ax.set_ylabel(f"ARF-corrected net rate\n{energy} (ct/s)")
    if trigger is not None:
        ax.axvline(trigger, color=palette["reference"], ls="--", label="Trigger")
        ax.legend(loc="best")
    ax.set_xlim(count[0, 0], count[-1, 1])
    fit_panel_aspect(ax, figsize=figsize)
    save_figure(fig, output / "count_rate.png", dpi=300, **layout["savefig_kwargs"])
    plt.close(fig)

    reference_model = summary["calibration"]["reference_model"]
    show_galactic_powerlaw = reference_model == DEFAULT_REFERENCE_MODEL
    if show_galactic_powerlaw:
        layout = resolve_layout("evolution", nrows=3, figsize=figsize, height_ratios=(3, 1, 1), fallback=(8, 6))
        fig, (ax, gamma, nh) = plt.subplots(3, 1, sharex=True,
                                            **layout["figure_kwargs"], gridspec_kw=layout["gridspec_kw"])
    else:
        fig, ax = plt.subplots(**layout["figure_kwargs"], gridspec_kw=layout["gridspec_kw"])
        ax.set_xlabel(time_label, loc="right" if narrow else "center")
    calibration_title = "T100 spectral calibration" if show_galactic_powerlaw else f"T100 {reference_model}"
    if summary["calibration"].get("status") == "requires_review":
        calibration_title += " (requires review)"
    heading = set_plot_title(ax, title + ("\n" if narrow else " · ") + calibration_title)
    band = f"{energy}\n" if heading is None else ""
    ax.set_ylabel(f"Unabsorbed flux\n{band}" r"(erg cm$^{-2}$ s$^{-1}$)")
    if heading is None and summary["calibration"].get("status") == "requires_review":
        ax.text(.02, .98, "Calibration requires review", va="top", transform=ax.transAxes,
                color=palette["model"])
    flux_err = flux[:, -1] * ecf
    points = []
    for index in np.flatnonzero(live):
        start, stop = flux[index, :2]
        snr = flux[index, 5]
        value, error = flux_values[index], flux_err[index]
        points.append(FluxPoint(
            label=f"bin_{index + 1}", start=start, stop=stop, time=(start + stop) / 2,
            time_error=(stop - start) / 2, flux=value, error_low=error, error_high=error,
            energy_min_keV=_BAND[0], energy_max_keV=_BAND[1], kind="fixed_shape_quicklook",
            is_detection=bool(value > 0 and snr > 3), significance=snr, model_key=reference_model,
        ))
    plot_flux_points(points, ax=ax)
    flux_lower = flux_values[live] - flux_err[live]
    if np.any(flux_lower <= 0):
        ax.axhline(0, color=palette["reference"])
    set_log_axis(ax, "y", flux_lower, linthresh=float(np.median(flux_err[live])))
    end = float(native["edges"][-1])
    set_log_axis(ax, "x", [0, end], linthresh=float(np.min(flux[:, 1] - flux[:, 0]) / 2))
    ax.set_xlim(0, end)
    if show_galactic_powerlaw:
        index = summary["t100"]["photon_index"]
        value = index["value"]
        gamma.set_ylabel(r"$\Gamma$")
        gamma.hlines(value, 0, end, color=palette["data"])
        if index.get("error_status") == "ok":
            lo, hi = index["error_lo"], index["error_hi"]
            gamma.fill_between([0, end], value - lo, value + hi,
                               facecolor=to_rgba(palette["data"], 0.16), edgecolor=palette["data"],
                               linewidth=plt.rcParams["lines.linewidth"], hatch=series_style(0)["hatch"])
        else:
            gamma.set_yticks([value])
        box = dict(facecolor=plt.rcParams["axes.facecolor"], edgecolor="none", alpha=.9, pad=1)
        estimate = format_photon_index(index, fmt="md")
        gamma.text(.98, .5, f"T100  {estimate}", transform=gamma.transAxes,
                   ha="right", va="center", bbox=box)
        nh.set(ylabel=r"$N_{\rm H,int}$", yticks=[0], ylim=(-0.5, 0.8))
        nh.set_xlabel(time_label, loc="right" if narrow else "center")
        nh.hlines(0, 0, end, color=palette["reference"], ls="--")
        column = format_column_density(summary['galactic_nh_1e22_cm2'] * 1e22, fmt="md")
        nh.text(.98, .5, f"Galactic  {column}", transform=nh.transAxes,
                ha="right", va="center", bbox=box)
    if trigger is not None:
        ax.axvline(trigger, color=palette["reference"], ls="--", zorder=0, label="Trigger")
        ax.legend(loc="best")
    fit_panel_aspect(ax, figsize=figsize)
    save_figure(fig, output / "flux_curve.png", dpi=300, **layout["savefig_kwargs"])
    plt.close(fig)
    return {
        **style,
        "count_bins": len(count),
        "flux_bins": len(flux),
        "flux_binning": ("earliest native-grid crossing of signed raw ON/OFF Li–Ma > 3; "
                         "merge a weak terminal bin backward" if style["flux_bin_seconds"] is None
                         else "fixed groups of whole native bins"),
    }


def _write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def check_larry_spectrum(spectrum):
    """The archived WXT light curve fixes the band used to calibrate its count rate."""
    if spectrum.group_channel_range != "fit" or spectrum.fit_energy_range_keV not in (None, _BAND):
        raise ValueError(f"Larry products require group_channel_range='fit' and the archived {_BAND} keV band")


def load_larry_products(root, target, *, channel_rule=WXT.default_spectrum.channel_rule):
    """Load and audit a Larry T100 spectrum and the corresponding count data."""
    from jinwu.time import Time

    name, metadata, spectra, npz = _discover(root, target)
    bounds = np.asarray(Time([metadata["T0"], metadata["T100"]], format="isot", scale="utc").ep)
    if not np.all(np.isfinite(bounds)) or bounds[1] <= bounds[0]:
        raise ValueError("Invalid Larry T0 and T100 times")
    paths, audit = _t100_spectrum(spectra, bounds, channel_rule=channel_rule)
    alpha = float(metadata["alpha"])
    if alpha <= 0 or not np.isclose(alpha, audit["alpha"], rtol=5e-6, atol=0):
        raise ValueError("Larry metadata alpha does not match the T100 PHA OGIP scaling")
    native, native_info = _load_light_curve(npz, bounds, audit, alpha)
    return name, metadata, spectra, npz, bounds, paths, audit, native, native_info


def run_products(path, output, *, target=None, min_counts=None, nh=None, redshift=None, segment=None,
                 group_target_bins=None,
                 bin_width=5.0, flux_bin_width=None, trigger_offset=None,
                 models=None, reference_model=None, selection_metric="aic", cache_root=None,
                 channel_rule=WXT.default_spectrum.channel_rule):
    """Analyze a Larry WXT ZIP or extracted tree. Time widths and offsets are in seconds.

    The 0.5–4 keV observer-frame flux is unabsorbed and conditional on a
    T100 reference spectrum. The comparison uses Galactic NH in 10^22 cm^-2
    and the supplied redshift for intrinsic absorbers. By default, compare six
    candidates with AIC and use the fixed Galactic power law for calibration.
    """
    from jinwu.time import Time

    path, output = (Path(item).expanduser().resolve() for item in (path, output))
    if min_counts is None:
        min_counts = WXT.default_spectrum.group_min_counts
        if group_target_bins is None:
            group_target_bins = WXT.default_spectrum.group_target_bins
    if min_counts < 1:
        raise ValueError("The minimum group count must be at least one")
    if segment is not None and not _SEGMENT.fullmatch(segment):
        raise ValueError("Expected --segment all, peak or split_NNN")
    models, reference_model, selection_metric = resolve_daily_fit_options(models, reference_model, selection_metric)
    fit_options = {"models": models, "reference_model": reference_model, "selection_metric": selection_metric,
                   "group_target_bins": group_target_bins}
    style = {"bin_seconds": bin_width, "flux_bin_seconds": flux_bin_width, "trigger_offset_s": trigger_offset}
    inputs = path
    if cache_root is not None and path.is_file():
        from .daily_archive import stage_larry_archive

        inputs = stage_larry_archive(path, cache_root / "larry_archives")
    with open_archive(inputs) as root:
        name, metadata, spectra, npz, bounds, paths, audit, native, native_info = load_larry_products(
            root, target, channel_rule=channel_rule,
        )
        if nh is None and metadata.get("nH_Galactic"):
            nh = float(metadata["nH_Galactic"])
        if nh is None or not np.isfinite(nh) or nh < 0:
            raise ValueError("Set a finite, nonnegative Galactic NH in results.csv or with --nh (10^22 cm^-2)")
        source_redshift = redshift
        redshift_source = "override"
        if source_redshift is None:
            archive_redshift = metadata.get("z", "").strip()
            source_redshift = float(archive_redshift) if archive_redshift else 0.0
            redshift_source = "results.csv" if archive_redshift else "local-equivalent default"
        if not np.isfinite(source_redshift) or source_redshift < 0:
            raise ValueError("Redshift must be finite and nonnegative")
        if trigger_offset is None and metadata.get("T0_GCN"):
            style["trigger_offset_s"] = float(Time(metadata["T0_GCN"], format="isot", scale="utc").ep - bounds[0])
        if style["trigger_offset_s"] is not None and not np.isfinite(style["trigger_offset_s"]):
            raise ValueError("Trigger offset must be finite")
        alternate = _spectrum(spectra / segment) if segment is not None else paths
        alternate_audit = _inspect_spectrum(alternate, channel_rule=channel_rule) if alternate != paths else None
        if alternate_audit is not None and _same_window(alternate_audit, bounds):
            _verify_equivalent_spectra(paths, alternate)
            alternate_audit = None
        alpha = float(metadata["alpha"])
        count, flux = _light_curve_tables(native, alpha, bin_width, flux_bin_width)

        output.mkdir(parents=True, exist_ok=False)
        t100 = _fit_spectrum(paths, audit, output / "T100", f"{name}_T100", nh, source_redshift, min_counts,
                             cache_root=cache_root, **fit_options)
        t100["input_files"] = {role: str(file.relative_to(root)) for role, file in paths.items()}
        t100["segment"] = paths["source_pha"].parent.name
        extra = None
        if alternate_audit is not None:
            extra = _fit_spectrum(alternate, alternate_audit, output / segment, f"{name}_{segment}", nh,
                                  source_redshift, min_counts, **fit_options)
            extra["input_files"] = {role: str(file.relative_to(root)) for role, file in alternate.items()}
            extra["time_range_since_t0_s"] = (alternate_audit["gti"][[0, -1], [0, 1]] - bounds[0]).tolist()

        mean_rate = float(native["net"].sum() / t100["exposure_s"])
        fit_flux = t100["flux_unabsorbed"]["erg_cm2_s"]
        if mean_rate <= 0 or not np.isfinite(fit_flux) or fit_flux <= 0:
            raise ValueError("Flux calibration requires a positive T100 fitted flux and mean corrected net rate")
        calibration_review = list(t100["reference_shape_status"]["problems"])
        error_status = t100["flux_unabsorbed"].get("error_status", "unavailable")
        if error_status != "ok":
            calibration_review.append(f"T100 reference flux profile status: {error_status}")
        summary = {
            "target": name, "input": str(path), "light_curve_input": str(npz.relative_to(root)),
            "t0_utc": metadata["T0"], "t100_utc": metadata["T100"], "alpha_npz": alpha,
            "observer_band_keV": list(_BAND), "galactic_nh_1e22_cm2": float(nh),
            "absorber_redshift": float(source_redshift), "redshift_source": redshift_source,
            "fit_options": fit_options, "t100": t100, "requested_segment": segment, "additional_spectrum": extra,
            "calibration": {
                "reference_model": reference_model,
                "status": "requires_review" if calibration_review else "constrained",
                "review_reasons": calibration_review,
                "mean_flux_erg_cm2_s": fit_flux,
                "mean_corrected_rate_ct_s": mean_rate,
                "flux_per_arf_corrected_count_erg_cm2": fit_flux / mean_rate,
                "method": "T100 reference model unabsorbed fit flux divided by mean T100 ARF-corrected net count rate",
                "assumption": "T100 spectral shape applies to all light-curve bins",
                "counting_errors": ("Approximate conditional Poisson counting errors using mean event weights "
                                    "per native bin and region; exclude weight scatter, repair and common calibration uncertainty"),
                **native_info,
            },
        }
        np.savez_compressed(output / "native_light_curve.npz", **native)
        summary["light_curves"] = _render_curves(native, summary, output, count, flux, style)
        _write_json(output / "products.json", summary)
        return summary


def replot_products(path, output, *, bin_width=None, flux_bin_width=None, trigger_offset=None):
    """Regenerate light curves from a products output without loading XSPEC."""
    path, output = (Path(item).expanduser().resolve() for item in (path, output))
    summary = json.loads((path / "products.json").read_text(encoding="utf-8"))
    old = summary["light_curves"]
    style = {
        key: old[key] if new is None else new
        for key, new in (("bin_seconds", bin_width), ("flux_bin_seconds", flux_bin_width),
                         ("trigger_offset_s", trigger_offset))
    }
    if style["trigger_offset_s"] is not None and not np.isfinite(style["trigger_offset_s"]):
        raise ValueError("Trigger offset must be finite")
    with np.load(path / "native_light_curve.npz", allow_pickle=False) as arrays:
        native = dict(arrays)
    count, flux = _light_curve_tables(native, summary["alpha_npz"], style["bin_seconds"], style["flux_bin_seconds"])
    output.mkdir(parents=True, exist_ok=False)
    result = _render_curves(native, summary, output, count, flux, style)
    _write_json(output / "light_curves.json", {"source_products": str(path), **result})
    return result
