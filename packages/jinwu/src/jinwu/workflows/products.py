"""Mission-independent pipeline artifacts, light curves, flux curves, and reports."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
from typing import Any, Literal, Mapping, Sequence, TYPE_CHECKING

import numpy as np
from astropy.io import fits
from astropy.table import Table
import astropy.units as u


if TYPE_CHECKING:
    from jinwu.ogip.data import LightcurveData

from jinwu.utils.provenance import sha256_file
from .flux import (
    FluxCurveResult, FluxPoint, build_flux_curve, build_quicklook_flux_curve,
    flux_point_from_fit, plot_flux_points, save_flux_curve,
)

__all__ = [
    "ExternalRunArtifacts",
    "FluxPoint",
    "FluxCurveResult",
    "plot_flux_points",
    "NetLightcurve",
    "collect_xselect_artifacts",
    "build_artifact_index",
    "collect_runtime_environment",
    "build_net_lightcurve",
    "save_net_lightcurve",
    "load_net_lightcurve",
    "plot_net_lightcurve",
    "flux_point_from_fit",
    "build_flux_curve",
    "build_quicklook_flux_curve",
    "save_flux_curve",
]


@dataclass(frozen=True, slots=True)
class ExternalRunArtifacts:
    """Files and execution metadata produced by one external command."""

    products: dict[str, Path]
    command_file: Path | None
    log_file: Path | None
    command: tuple[str, ...] = ()
    cwd: Path | None = None
    checksums: dict[str, str] = field(default_factory=dict)

    def outputs(self, prefix: str = "") -> dict[str, str]:
        stem = f"{prefix}_" if prefix else ""
        outputs = {f"{stem}{key}": str(value) for key, value in self.products.items()}
        if self.command_file is not None:
            outputs[f"{stem}xco"] = str(self.command_file)
        if self.log_file is not None:
            outputs[f"{stem}log"] = str(self.log_file)
        return outputs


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
        from jinwu.ogip.data import LightcurveData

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


def collect_xselect_artifacts(result: Any) -> ExternalRunArtifacts:
    """Collect all products and replay files from an XSelectRunResult."""

    selected = result.outputs.selected()
    products = {str(key): Path(value) for key, value in selected.items()}
    command_file = Path(result.outputs.command_file)
    log_file = Path(result.outputs.log_file)
    files = list(products.values()) + [command_file, log_file]
    missing = [path for path in files if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing XSELECT artifacts: {', '.join(map(str, missing))}")
    checksums = {path.name: sha256_file(path) for path in files}
    return ExternalRunArtifacts(
        products=products,
        command_file=command_file,
        log_file=log_file,
        command=tuple(getattr(result, "commands", ())),
        cwd=command_file.parent,
        checksums=checksums,
    )


def build_artifact_index(
    stage_outputs: Mapping[str, Mapping[str, str]],
) -> tuple[dict[str, Any], ...]:
    """Build a checksum index for every existing file exposed by pipeline stages."""

    artifacts = []
    seen: set[Path] = set()
    for stage, outputs in stage_outputs.items():
        for role, value in outputs.items():
            path = Path(value).expanduser().resolve()
            if path in seen or not path.is_file():
                continue
            seen.add(path)
            artifacts.append(
                {
                    "stage": str(stage),
                    "role": str(role),
                    "path": str(path),
                    "size_bytes": path.stat().st_size,
                    "sha256": sha256_file(path),
                }
            )
    return tuple(artifacts)


def collect_runtime_environment() -> dict[str, Any]:
    """Collect software and external-ecosystem versions without requiring them."""

    try:
        from importlib.metadata import version

        jinwu_version = version("jinwu")
    except Exception:
        jinwu_version = None
    environment: dict[str, Any] = {
        "jinwu_version": jinwu_version,
        "python_version": platform.python_version(),
        "python_executable": sys.executable,
        "platform": platform.platform(),
        "HEADAS": os.environ.get("HEADAS"),
        "CALDB": os.environ.get("CALDB"),
        "CALDBCONFIG": os.environ.get("CALDBCONFIG"),
        "heasoft_version": os.environ.get("HEADAS_VERSION"),
        "xspec_version": None,
    }
    ftversion = shutil.which("ftversion")
    if ftversion is not None:
        try:
            completed = subprocess.run(
                [ftversion], capture_output=True, text=True, timeout=10, check=False
            )
            version_text = (completed.stdout or completed.stderr).strip()
            if completed.returncode == 0 and version_text:
                environment["heasoft_version"] = version_text
        except (OSError, subprocess.SubprocessError):
            pass
    try:
        import xspec

        environment["xspec_version"] = getattr(xspec.Xset, "version", None)
    except Exception:
        pass
    return environment


def _lightcurve_arrays(
    path: Path,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    with fits.open(path, memmap=False) as hdul:
        hdu = next(
            item for item in hdul
            if getattr(item, "data", None) is not None
            and "TIME" in (getattr(item.data, "names", None) or ())
        )
        names = {name.upper(): name for name in hdu.data.names}
        time = np.asarray(hdu.data[names["TIME"]], dtype=float)
        timedel = hdu.header.get("TIMEDEL")
        if timedel is None:
            timedel = np.median(np.diff(time)) if len(time) > 1 else 1.0
        width = np.full(len(time), float(timedel), dtype=float)
        timepixr = float(hdu.header.get("TIMEPIXR", 0.5))
        time = time + (0.5 - timepixr) * width
        fractional_exposure = (
            np.asarray(hdu.data[names["FRACEXP"]], dtype=float)
            if "FRACEXP" in names
            else np.ones(len(time), dtype=float)
        )
        if np.any(~np.isfinite(fractional_exposure)) or np.any(
            (fractional_exposure < 0.0) | (fractional_exposure > 1.0)
        ):
            raise ValueError(f"Light curve has invalid FRACEXP values: {path}")
        effective_exposure = width * fractional_exposure
        if "RATE" in names:
            rate = np.asarray(hdu.data[names["RATE"]], dtype=float)
            error = (
                np.asarray(hdu.data[names["ERROR"]], dtype=float)
                if "ERROR" in names
                else np.divide(
                    np.sqrt(np.maximum(rate * effective_exposure, 0.0)),
                    effective_exposure,
                    out=np.full(len(time), np.nan),
                    where=effective_exposure > 0,
                )
            )
        elif "COUNTS" in names:
            counts = np.asarray(hdu.data[names["COUNTS"]], dtype=float)
            rate = np.divide(
                counts,
                effective_exposure,
                out=np.full(len(time), np.nan),
                where=effective_exposure > 0,
            )
            count_error = (
                np.asarray(hdu.data[names["ERROR"]], dtype=float)
                if "ERROR" in names else np.sqrt(np.maximum(counts, 0.0))
            )
            error = np.divide(
                count_error,
                effective_exposure,
                out=np.full(len(time), np.nan),
                where=effective_exposure > 0,
            )
        else:
            raise ValueError(f"Light curve has no RATE or COUNTS column: {path}")
        timezero = float(hdu.header.get("TIMEZERO", 0.0))
    return time, width, fractional_exposure, rate, error, timezero


def build_net_lightcurve(source: str | Path, background: str | Path, *, alpha: float) -> NetLightcurve:
    """Build a net rate curve without interpolating incompatible bins."""

    if not math.isfinite(float(alpha)) or float(alpha) <= 0:
        raise ValueError("alpha must be finite and positive")
    st, sw, sf, sr, se, stz = _lightcurve_arrays(Path(source))
    bt, bw, bf, br, be, btz = _lightcurve_arrays(Path(background))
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
    formats: Sequence[str] = ("png", "svg"),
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
