"""Batch-safe search diagnostics and explicitly statistical localization maps."""
from pathlib import Path
import numpy as np
import astropy.units as u
import matplotlib as mpl
from matplotlib.colors import to_rgba
from jinwu.plotting.plotstyle import (
    fit_panel_aspect, get_style, place_legend, resolve_layout, save_figure, series_style, set_plot_title,
    style_context,
)


@style_context()
def make_search_plots(full, candidates, prepared, directory, *, ranking, figsize=None):
    """Return waterfall/lightcurve paths; figsize overrides both canvases in inches."""
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    directory = Path(directory)
    outputs = {}
    palette = get_style()["palette"]
    layout = resolve_layout("single", figsize=figsize, fallback=(10, 4.5))
    figure = Figure(**layout["figure_kwargs"])
    FigureCanvasAgg(figure)
    axis = figure.subplots(gridspec_kw=layout["gridspec_kw"])
    if len(full):
        scatter = axis.scatter((full["tstart"] + full["duration"] / 2).to_value(u.s),
                               full["duration"].to_value(u.s), c=full[ranking])
        figure.colorbar(scatter, ax=axis, label=f"{ranking} (uncalibrated score)")
        axis.set_yscale("log", base=2)
    else:
        axis.text(.5, .5, "No valid search windows", ha="center", transform=axis.transAxes)
    axis.set(xlabel="Time since external trigger (s)", ylabel="Search duration (s)")
    set_plot_title(axis, "GBM search windows")
    fit_panel_aspect(axis, figsize=figsize)
    outputs["waterfall"] = str(save_figure(figure, directory / "waterfall", **layout["savefig_kwargs"])["png"])
    nrows = len(prepared.detectors)
    layout = resolve_layout("stack", nrows=nrows, figsize=figsize, fallback=(11, max(4, nrows * 1.2)))
    figure = Figure(**layout["figure_kwargs"])
    FigureCanvasAgg(figure)
    axes = np.atleast_1d(figure.subplots(nrows, 1, sharex=True, gridspec_kw=layout["gridspec_kw"]))
    step = prepared.edges[1] - prepared.edges[0]
    block = max(1, round(.256 / step))
    n = len(prepared.counts) // block
    centers = ((prepared.edges[:-1] + prepared.edges[1:]) / 2)[:n * block].reshape(n, block).mean(axis=1)
    for d, (detector, axis) in enumerate(zip(prepared.detectors, axes)):
        channels = slice(1, 7) if detector.startswith("n") else slice(0, 8)
        counts = prepared.counts[:n * block, d, channels].sum(axis=1).reshape(n, block).sum(axis=1)
        exposure = prepared.exposure[:n * block, d].reshape(n, block).sum(axis=1)
        model = (prepared.rates[:n * block, d, channels].sum(axis=1) * prepared.exposure[:n * block, d]).reshape(n, block).sum(axis=1)
        good = exposure > 0
        axis.plot(centers[good], counts[good] / exposure[good], color=palette["data"], label="Data")
        axis.plot(centers[good], model[good] / exposure[good], color=palette["background"],
                  ls="--", label="Model")
        axis.set_ylabel(detector)
        if len(full):
            axis.set_xlim(full["tstart"].to_value(u.s).min(), (full["tstart"] + full["duration"]).to_value(u.s).max())
        for candidate in candidates:
            a, b = candidate["tstart"].to_value(u.s), (candidate["tstart"] + candidate["duration"]).to_value(u.s)
            axis.axvspan(a, b, facecolor=to_rgba(palette["band"], .1), edgecolor=palette["band"],
                         linewidth=mpl.rcParams["lines.linewidth"], hatch=series_style(1)["hatch"])
    set_plot_title(figure, "GBM detector rates")
    figure.supylabel("Rate (counts/s)")
    axes[-1].set_xlabel("Time since external trigger (s)")
    axes[-1].tick_params(axis="x", pad=.75 * mpl.rcParams["font.size"])
    place_legend(axes[0], grow=figsize is None, handlelength=1.5, borderpad=0)
    fit_panel_aspect(axes[0], figsize=figsize)
    outputs["lightcurves"] = str(save_figure(figure, directory / "lightcurves", **layout["savefig_kwargs"])["png"])
    return outputs


def write_candidate_localizations(prepared, history, template_root, trigger_time, config, candidates, directory, *, ranking="loglr"):
    """Write GBM-only statistical HEALPix maps and response-stability diagnostics.

    Maps marginalize equally over spectral templates, include the measured
    Earth mask, and do not include a historical systematic localization model.
    Each selected candidate is also checked at the window endpoints against
    its midpoint response for the same ICRS peak direction.
    """
    import healpy as hp
    from astropy.coordinates import SkyCoord
    from scipy.special import logsumexp
    from .search import response_factory, evaluate_prepared_window
    from ._vendor.utils import grid_to_healpix
    response, grid = response_factory(config.detectors, template_root, history, float(trigger_time.to_value("fermi")))
    outputs, diagnostics = {}, []
    for index, row in enumerate(candidates):
        start, duration = row["tstart"].to_value(u.s), row["duration"].to_value(u.s)
        like, visible, _, _ = evaluate_prepared_window(prepared, response, grid, start, duration)
        frame = response.frame
        logmap = logsumexp(like.llr, axis=0) - np.log(like.llr.shape[0])
        probability = np.zeros(grid.size)
        probability[visible] = np.exp(logmap - logsumexp(logmap))
        projected, _ = grid_to_healpix(probability, grid.radians, frame, nside_out=64)
        theta, phi = hp.pix2ang(64, np.arange(len(projected)))
        coords = SkyCoord(phi * u.rad, (np.pi / 2 - theta) * u.rad, frame="icrs")
        projected[~np.asarray(frame.location_visible(coords), bool)] = 0
        projected = np.maximum(projected, 0.)
        if not np.isfinite(projected).all() or projected.sum() <= 0:
            raise ValueError("invalid statistical localization")
        projected /= projected.sum()
        path = Path(directory) / f"candidate_{index + 1:03d}_statistical_healpix.fits"
        hp.write_map(str(path), projected, coord="C", overwrite=True, dtype=np.float64,
                     column_names=["PROB"], extra_header=[("LOCTYPE", "STATISTICAL"), ("SYSERR", "NONE"),
                                                         ("TRIGMET", float(trigger_time.to_value("fermi")))])
        outputs[f"localization_{index + 1}"] = str(path)
        prefix = "prior_" if ranking == "prior_loglr" else ""
        point = SkyCoord(row[prefix + "ra"], row[prefix + "dec"], frame="icrs")
        matrix = response.response_matrix.copy()
        grid_coords = SkyCoord(grid.radians[0], np.pi / 2 - grid.radians[1], frame=frame, unit="rad").icrs
        selected = int(np.argmin(grid_coords.separation(point)))
        reference = matrix[:, selected, :].sum(axis=-1)
        differences = []
        for time in (start, start + duration):
            endpoint = response.load_response(time, time)
            coords = SkyCoord(grid.radians[0], np.pi / 2 - grid.radians[1], frame=response.frame, unit="rad").icrs
            nearest = int(np.argmin(coords.separation(point)))
            predicted = endpoint[:, nearest, :].sum(axis=-1)
            differences.append(float(np.max(np.abs(predicted - reference) / np.maximum(reference, np.finfo(float).tiny))))
        diagnostics.append({"candidate": index + 1, "response_fractional_change": max(differences),
                            "response_stable": max(differences) <= config.response_tolerance})
    return outputs, diagnostics
