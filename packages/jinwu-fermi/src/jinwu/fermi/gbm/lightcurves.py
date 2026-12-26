"""Binning and rendering of GBM detector light curves."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Mapping

import numpy as np

from jinwu.instruments.config import GBMAnalysisConfig
from jinwu.ogip.channels import ChannelRule
from jinwu.workflows.pipeline import StageResult

from .tte import tte_channel_range

logger = logging.getLogger(__name__)


def write_lightcurves(
    context: Mapping[str, StageResult], *, workspace: Path, analysis: GBMAnalysisConfig,
    source_name: str, channel_rule: ChannelRule, figsize=None,
) -> StageResult:
    """Bin detector TTEs and render light curves for the selected source window."""
    seg = tuple(context["windows"].data["segment_met"])
    selection = context["detectors"].data
    tte_by_det = context["download"].data["tte"]
    out_dir = workspace / "lightcurve"
    out_dir.mkdir(parents=True, exist_ok=True)
    warnings_list: list[str] = []
    try:
        from gdt.core.binning.unbinned import bin_by_edges
        from gdt.missions.fermi.gbm.tte import GbmTte
    except ImportError as exc:
        warnings_list.append(f"gdt_unavailable:{exc}")
        return StageResult(
            outputs={"lightcurve_dir": str(out_dir)},
            data={"warnings": tuple(warnings_list)},
        )
    import matplotlib as mpl
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.colors import to_rgba
    from matplotlib.figure import Figure
    from jinwu.plotting.plotstyle import (
        fit_panel_aspect, get_style, resolve_layout, save_figure, series_style, set_plot_title,
        style_context,
    )

    for index, det in enumerate(tuple(selection["all_detectors"])):
        band = analysis.nai_band_keV if det in selection["nai"] else analysis.bgo_band_keV
        npz_path = out_dir / f"gbm_{det}_lightcurve.npz"
        png_path = out_dir / f"gbm_{det}_lightcurve.png"
        try:
            ttes = [GbmTte.open(path) for path in tte_by_det[det]]
            tte = ttes[0] if len(ttes) == 1 else GbmTte.merge(ttes, force_unique=False)
            edges = np.r_[np.arange(seg[0], seg[1], analysis.lc_bin_s), seg[1]]
            channels = tte_channel_range(tte.ebounds, band, rule=channel_rule)
            lightcurve = tte.to_phaii(
                bin_by_edges,
                edges,
            ).to_lightcurve(channel_range=channels)
            times = np.asarray(lightcurve.centroids, dtype=float)
            rates = np.asarray(lightcurve.rates, dtype=float)
            rate_errors = np.asarray(lightcurve.rate_uncertainty, dtype=float)
            np.savez(
                npz_path,
                time=times,
                rate=rates,
                rate_err=rate_errors,
                time_edges=edges,
                exposure=np.asarray(lightcurve.exposure, dtype=float),
                tstart=float(seg[0]),
                tstop=float(seg[1]),
                energy_range_keV=np.asarray(band, dtype=float),
                channel_rule=channel_rule, channel_range=channels,
                bin_s=float(analysis.lc_bin_s),
                detector=det,
            )
            with style_context():
                layout = resolve_layout("single", figsize=figsize)
                figure = Figure(**layout["figure_kwargs"])
                FigureCanvasAgg(figure)
                axis = figure.subplots()
                palette = get_style()["palette"]
                offset = times - seg[0]
                series = series_style(index)
                axis.errorbar(offset, rates, yerr=rate_errors, fmt=series["marker"], color=series["color"])
                axis.axvspan(0.0, seg[1] - seg[0], facecolor=to_rgba(palette["band"], 0.15),
                             edgecolor=palette["band"], linewidth=mpl.rcParams["lines.linewidth"],
                             hatch=series_style(1)["hatch"], label="source window")
                narrow = figure.get_figwidth() * 72 / mpl.rcParams["font.size"] < 38
                sep = "\n" if narrow else "  "
                axis.set_xlabel(f"Time since segment start (s){sep}MET {seg[0]:.1f}")
                axis.set_ylabel(f"Count rate (ct/s)\n{band[0]:g}–{band[1]:g} keV")
                set_plot_title(axis, f"GBM {det} lightcurve — {source_name}")
                axis.legend(loc="best")
                fit_panel_aspect(axis, figsize=figsize)
                save_figure(figure, png_path, **layout["savefig_kwargs"])
        # FIX(H1): propagate system-level errors; only swallow data/analysis errors
        except (MemoryError, OSError):
            raise
        except Exception as exc:
            import traceback
            logger.warning("GBM lightcurve failed for %s:\n%s", det, traceback.format_exc())
            warnings_list.append(f"det_{det}:lightcurve_failed:{exc}")
    return StageResult(
        outputs={"lightcurve_dir": str(out_dir)},
        data={"warnings": tuple(warnings_list)},
    )
