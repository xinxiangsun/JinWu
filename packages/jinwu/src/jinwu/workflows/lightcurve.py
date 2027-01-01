"""Aligned source, background, and net count rates and their persisted products."""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, Sequence

import astropy.units as u
from astropy.io import fits
from astropy.table import Table
import numpy as np

if TYPE_CHECKING:
    from jinwu.ogip.lightcurve import LightcurveData
    from jinwu.timing.fit import FitResult
    from jinwu.timing.morphology import PulseShape

__all__ = [
    "NetLightcurve", "build_net_lightcurve", "save_net_lightcurve",
    "load_net_lightcurve", "plot_net_lightcurve",
    "fit_lc", "pulse",
]


@dataclass(frozen=True, slots=True)
class NetLightcurve:
    """Strictly aligned source-minus-background light curve.

    ``time`` stores bin centers, following OGIP ``TIMEPIXR=0.5`` semantics.
    """

    time: np.ndarray
    bin_width: np.ndarray
    fractional_exposure: np.ndarray
    source_rate: np.ndarray
    source_error: np.ndarray
    background_rate: np.ndarray
    background_error: np.ndarray
    net_rate: np.ndarray
    net_error: np.ndarray
    alpha: float
    timezero: float

    def __repr__(self) -> str:
        return (f"NetLightcurve(bins={len(self.time)}, alpha={self.alpha:.6g}, "
                f"timezero_s={float(self.timezero)!r})")

    def as_lightcurve(
        self,
        role: Literal["net", "source", "scaled_background"] = "net",
        *,
        path: str | Path = "",
        reference_time: float | None = None,
        timezero_obj: Any | None = None,
    ) -> LightcurveData:
        """Represent one ON/OFF series as JinWu lightcurve data.

        Rates and errors are in count/s, and bin coordinates and exposure
        are in seconds. The reference is a mission time in the same system
        as the product. Pass its UTC counterpart as `timezero_obj` when known.
        """
        from jinwu.ogip.lightcurve import LightcurveData

        start = self.time - self.bin_width / 2
        reference = self.timezero if reference_time is None else float(reference_time)
        if not np.isfinite(reference):
            raise ValueError("The lightcurve time reference must be finite")
        shift = self.timezero - reference
        start = start + shift
        time = self.time if reference_time is None else self.time + self.timezero - reference
        if role == "net":
            rate, error = self.net_rate, self.net_error
        elif role == "source":
            rate, error = self.source_rate, self.source_error
        elif role == "scaled_background":
            rate, error = self.alpha * self.background_rate, self.alpha * self.background_error
        else:
            raise ValueError(f"Unknown ON/OFF lightcurve role {role!r}")
        return LightcurveData(
            path=Path(path), header={}, meta=None, headers_dump=None, columns=("TIME", "RATE", "ERROR"),
            time=time, time_rel=time, timezero=reference, timezero_obj=timezero_obj,
            bin_lo=start, bin_hi=start + self.bin_width, bin_width=self.bin_width,
            fracexp=self.fractional_exposure, bin_exposure=self.bin_width * self.fractional_exposure,
            rate=rate, rate_err=error, value=rate, error=error, is_rate=True,
        )


def _samples(time, value, error):
    """Use stored sample times without rebinning or changing the time origin."""
    if value is not None:
        return time, value, error
    from jinwu.ogip.lightcurve import LightcurveData

    if isinstance(time, NetLightcurve):
        return time.time, time.net_rate, time.net_error if error is None else error
    if isinstance(time, LightcurveData):
        return time.time, time.value, time.error if error is None else error
    raise TypeError("Supply time and values, or one light curve from read_lc or net_lc")


def fit_lc(time, value=None, error=None, *, model, p0=None, bounds=None,
           method: Literal["trf", "lm"] = "trf", **options) -> FitResult:
    """Fit a light curve or arrays of times, values and measurement errors.

    Pass a read_lc or net_lc result, or fit_lc(t, y, error, model="linear").
    Times are seconds. Values keep their input unit. The standard deviation
    can be scalar or per point, in the value unit. Omitting all errors gives
    equal unit weights. Covariance is taken directly from Astropy.
    Common models are linear, constant, gaussian, exponential, powerlaw
    and broken_powerlaw. This entry fits sample values, not bin averages.
    The short form uses the bound-aware TRF fitter. For an existing LM fit
    use method="lm". Other options go to LightcurveFitter.fit. Inspect
    success and message.
    """
    from jinwu.timing.fit import LightcurveFitter
    from jinwu.utils._units import _values

    time, value, error = _samples(time, value, error)
    t = _values(time, u.s, "time")
    unit = getattr(value, "unit", None) or u.one
    y = _values(value, unit, "value")
    if t.ndim != 1 or y.shape != t.shape:
        raise ValueError("Use one value per sample time in one-dimensional arrays")
    if "sigma" in options:
        raise TypeError("Use error= for measurement uncertainties in fit_lc")
    if "fitter_method" in options or method not in ("trf", "lm"):
        raise ValueError("Use method='trf' or method='lm' in fit_lc")
    if error is not None:
        error = _values(error, unit, "error", positive=True)
        if error.ndim == 0:
            error = np.full(t.shape, error)
    fit = LightcurveFitter((t, y, error)).fit(
        model, p0=p0, bounds=bounds, fitter_method=method, **options,
    )
    if error is None:
        # The fitter's unit weights are not observed uncertainty bars.
        fit.data_err = None
        fit.message += " Unit weights. Parameter errors assume unit scatter."
    return fit


def pulse(time, intensity=None, *, baseline=0., peak_index=None, max_gap=None) -> PulseShape:
    """Measure a pulse from (time, intensity) or a light curve at its stored times.

    Use sample centers in seconds, rates or fluxes and a matching baseline.
    For net_lc the intensity is the net rate. A missing half-height crossing
    gives an incomplete pulse. Set max_gap in seconds to limit interpolation.
    """
    from jinwu.timing.morphology import pulse_shape

    time, intensity, _ = _samples(time, intensity, None)
    return pulse_shape(time, intensity, baseline=baseline, peak_index=peak_index, max_gap=max_gap)


def _lightcurve_arrays(path: Path):
    """Read scalar ON/OFF samples, bin geometry in seconds, and the reference clock."""
    from jinwu.io.fits import _combine_mjdref, _time_offset_seconds, _time_unit, inherit_time_header

    with fits.open(path, memmap=False) as hdul:
        for hdu in hdul:
            if isinstance(hdu, (fits.BinTableHDU, fits.TableHDU)):
                names = {name.upper() for name in hdu.columns.names}
                if "TIME" in names and names.intersection(("RATE", "COUNTS")):
                    break
        else:
            raise ValueError(f"No light curve with TIME and RATE or COUNTS: {path}")
        header = inherit_time_header(hdul[0].header, hdu.header)
        unit = header.get("TIMEUNIT", "s")

        def column(name):
            data = np.asarray(hdu.data[name], dtype=float)
            if data.ndim != 1 or not data.size:
                raise ValueError(f"Expected one {name} value per time bin: {path}")
            return data

        def seconds(name):
            return _time_unit(hdu.columns[name].unit or unit).to(u.s, column(name))

        time = seconds("TIME")
        if "TIMEDEL" in names:
            width = seconds("TIMEDEL")
        elif "TIMEDEL" in header:
            width = np.full_like(time, _time_unit(unit).to(u.s, float(header["TIMEDEL"])))
        else:
            steps = np.diff(time)
            if not steps.size or not np.allclose(steps, np.median(steps), rtol=1e-7, atol=1e-10):
                raise ValueError(f"Ambiguous light curve widths, supply TIMEDEL: {path}")
            width = np.full_like(time, np.median(steps))
        timepixr = float(header.get("TIMEPIXR", 0.5))
        if not 0 <= timepixr <= 1 or not np.all(np.isfinite(width) & (width > 0)):
            raise ValueError(f"Invalid light curve TIMEPIXR or TIMEDEL: {path}")
        time = time + (0.5 - timepixr) * width
        timezero = float(sum(_time_offset_seconds(header)))
        if not np.isfinite(timezero) or not np.all(np.isfinite(time)) or np.any(np.diff(time) <= 0):
            raise ValueError(f"Expected finite and increasing light curve times: {path}")
        fractional_exposure = column("FRACEXP") if "FRACEXP" in names else np.ones_like(time)
        if "BINEXPOS" in names:
            measured = seconds("BINEXPOS") / width
            if "FRACEXP" in names and not np.allclose(measured, fractional_exposure, rtol=1e-7, atol=1e-10):
                raise ValueError(f"BINEXPOS and FRACEXP disagree: {path}")
            fractional_exposure = measured
        if np.any(~np.isfinite(fractional_exposure)) or np.any(
            (fractional_exposure < 0.0) | (fractional_exposure > 1.0)
        ):
            raise ValueError(f"Light curve has invalid FRACEXP values: {path}")
        effective_exposure = width * fractional_exposure
        if "RATE" in names:
            rate = column("RATE")
            error = (
                column("ERROR")
                if "ERROR" in names
                else np.divide(
                    np.sqrt(np.maximum(rate * effective_exposure, 0.0)),
                    effective_exposure,
                    out=np.full(len(time), np.nan),
                    where=effective_exposure > 0,
                )
            )
        else:
            counts = column("COUNTS")
            rate = np.divide(
                counts,
                effective_exposure,
                out=np.full(len(time), np.nan),
                where=effective_exposure > 0,
            )
            count_error = (
                column("ERROR")
                if "ERROR" in names else np.sqrt(np.maximum(counts, 0.0))
            )
            error = np.divide(
                count_error,
                effective_exposure,
                out=np.full(len(time), np.nan),
                where=effective_exposure > 0,
            )
        clock = (_combine_mjdref(header), *(str(header.get(key, "")).strip().upper()
                                          for key in ("TIMESYS", "TREFPOS", "TIMEREF")))
    return time, width, fractional_exposure, rate, error, timezero, clock


def build_net_lightcurve(source: str | Path, background: str | Path, *, alpha: float) -> NetLightcurve:
    """Subtract alpha times the OFF rate, propagating independent errors.

    Files must share a clock and aligned bins. TIMEDEL may be a per-bin
    column or a keyword. The returned bin centers and widths are in seconds.
    """

    if not math.isfinite(float(alpha)) or float(alpha) <= 0:
        raise ValueError("alpha must be finite and positive")
    st, sw, sf, sr, se, stz, sclock = _lightcurve_arrays(Path(source))
    bt, bw, bf, br, be, btz, bclock = _lightcurve_arrays(Path(background))
    if sclock != bclock:
        raise ValueError("Source and background light curves have different time references")
    if st.shape != bt.shape or not np.allclose(st + stz, bt + btz, rtol=0, atol=1e-7):
        raise ValueError("Source and background light curves do not have aligned time bins")
    if sw.shape != bw.shape or not np.allclose(sw, bw, rtol=1e-7, atol=1e-10):
        raise ValueError("Source and background light curves have different bin widths")
    if sf.shape != bf.shape or not np.allclose(sf, bf, rtol=1e-7, atol=1e-10):
        raise ValueError("Source and background light curves have different fractional exposures")
    a = float(alpha)
    return NetLightcurve(
        time=st,
        bin_width=sw,
        fractional_exposure=sf,
        source_rate=sr,
        source_error=se,
        background_rate=br,
        background_error=be,
        net_rate=sr - a * br,
        net_error=np.sqrt(se**2 + (a * be) ** 2),
        alpha=a,
        timezero=stz,
    )


def save_net_lightcurve(curve: NetLightcurve, output_base: str | Path) -> dict[str, Path]:
    """Save the canonical net light curve as FITS, ECSV, and CSV."""

    base = Path(output_base)
    base.parent.mkdir(parents=True, exist_ok=True)
    table = Table(
        {
            "time": curve.time,
            "bin_width": curve.bin_width,
            "fractional_exposure": curve.fractional_exposure,
            "source_rate": curve.source_rate,
            "source_error": curve.source_error,
            "background_rate": curve.background_rate,
            "background_error": curve.background_error,
            "net_rate": curve.net_rate,
            "net_error": curve.net_error,
        }
    )
    table.meta.update(
        {
            "alpha": curve.alpha,
            "timezero": curve.timezero,
            "TIMEPIXR": 0.5,
        }
    )
    table["time"].unit = u.s
    table["bin_width"].unit = u.s
    for name in (
        "source_rate", "source_error", "background_rate", "background_error",
        "net_rate", "net_error",
    ):
        table[name].unit = u.ct / u.s
    fits_path = base.with_suffix(".fits")
    ecsv_path = base.with_suffix(".ecsv")
    csv_path = base.with_suffix(".csv")
    table.write(fits_path, format="fits", overwrite=True)
    table.write(ecsv_path, format="ascii.ecsv", overwrite=True)
    table.write(csv_path, format="ascii.csv", overwrite=True)
    return {"net_fits": fits_path, "net_ecsv": ecsv_path, "net_csv": csv_path}


def load_net_lightcurve(path: str | Path) -> NetLightcurve:
    """Load the canonical ECSV/FITS net-lightcurve representation."""

    table = Table.read(path)
    return NetLightcurve(
        time=np.asarray(table["time"], dtype=float),
        bin_width=np.asarray(table["bin_width"], dtype=float),
        fractional_exposure=np.asarray(table["fractional_exposure"], dtype=float),
        source_rate=np.asarray(table["source_rate"], dtype=float),
        source_error=np.asarray(table["source_error"], dtype=float),
        background_rate=np.asarray(table["background_rate"], dtype=float),
        background_error=np.asarray(table["background_error"], dtype=float),
        net_rate=np.asarray(table["net_rate"], dtype=float),
        net_error=np.asarray(table["net_error"], dtype=float),
        alpha=float({str(k).lower(): v for k, v in table.meta.items()}["alpha"]),
        timezero=float({str(k).lower(): v for k, v in table.meta.items()}.get("timezero", 0.0)),
    )


def plot_net_lightcurve(
    curve: NetLightcurve,
    output_base: str | Path,
    *,
    title: str,
    timezero: float | None = None,
    timezero_obj: Any | None = None,
    formats: Sequence[str] = ("png",),
    dpi: int = 300,
    figsize: tuple[float, float] | None = None,
) -> tuple[Path, ...]:
    """Plot source, scaled background, and net count-rate curves.

    ``timezero`` is a mission-time reference in seconds.  When supplied, the
    x-axis is relative to that reference instead of displaying absolute MET.
    ``timezero_obj`` may be the matching :class:`astropy.time.Time` object and
    is used only to render a UTC axis label.  The numerical light-curve
    products always retain their native mission-time values.
    ``figsize`` overrides the standard equal-height two-panel canvas.
    """

    import matplotlib.pyplot as plt

    from jinwu.plotting.plotstyle import (
        apply_style, fit_panel_aspect, get_style, resolve_layout, save_figure, series_style, set_plot_title,
    )

    apply_style()
    palette = get_style()["palette"]
    layout = resolve_layout("stack", nrows=2, figsize=figsize, fallback=(10, 7))
    fig, (top, bottom) = plt.subplots(
        2, 1, sharex=True, **layout["figure_kwargs"], gridspec_kw=layout["gridspec_kw"],
    )
    reference = 0.0 if timezero is None else float(timezero)
    if timezero is None:
        x_label = "Mission time [s]"
    else:
        utc = None
        try:
            utc_value = getattr(timezero_obj, "utc", timezero_obj)
            isot = getattr(utc_value, "isot", None)
            utc = str(isot) if isot is not None else None
        except Exception:
            utc = None
        x_label = (
            f"Time since {utc} (UTC) (s)"
            if utc
            else "Time since T0 (s)"
        )
    curve.as_lightcurve("source", reference_time=reference, timezero_obj=timezero_obj).plot(
        ax=top, title="", fmt=series_style(0)["marker"], color=palette["data"], label="source",
    )
    curve.as_lightcurve("scaled_background", reference_time=reference, timezero_obj=timezero_obj).plot(
        ax=top, title="", fmt=series_style(1)["marker"], color=palette["background"], label="scaled background",
    )
    top.set_xlabel("")
    top.set_ylabel("Rate [count s$^{-1}$]")
    top.legend()
    bottom.axhline(0.0, color=palette["reference"], linestyle="--")
    curve.as_lightcurve(reference_time=reference, timezero_obj=timezero_obj).plot(
        ax=bottom, title="", fmt=series_style(2)["marker"], color=palette["net"],
    )
    bottom.set_xlabel(x_label)
    bottom.set_ylabel("Net rate [count s$^{-1}$]")
    set_plot_title(fig, title)
    fit_panel_aspect(top, figsize=figsize)
    outputs = save_figure(fig, output_base, formats=formats, dpi=dpi, **layout["savefig_kwargs"])
    plt.close(fig)
    return tuple(outputs[extension] for extension in formats)
