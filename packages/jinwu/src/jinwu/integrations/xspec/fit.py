"""Execute maximum-likelihood fits and native MCMC chains in PyXspec."""

from __future__ import annotations

from dataclasses import dataclass
import math
import os
from pathlib import Path
import re
from typing import Any, Literal, Mapping, Sequence

import numpy as np

from .prepare import (
    _prepare_xspec_fit,
    _prepared_energy_ranges,
    _prepared_input_dict,
    _prepared_spectrum_key,
    _resolve_prepared_spectra,
    _xspec_model_for_group,
)
from .results import (
    _capture_xspec_log,
    _count_free_xspec_parameters,
    _generate_xspec_result,
    _prepared_error_parameters,
    _prepared_poisson_flags,
    _profile_error_metadata,
    _write_prepared_report,
    _xspec_fit_dof,
    _xspec_fit_value,
    _xspec_show_text,
    _xspec_spectrum_counts,
)
from .session import _require_xspec, xspec_session

__all__ = ["XspecChainParameter", "XspecChainResult", "fit_prepared", "run_xspec_chain"]


@dataclass(slots=True)
class XspecChainParameter:
    """Metadata for a parameter sampled by an XSPEC chain session."""

    index: int
    component: str | None
    name: str
    value: float | None
    frozen: bool
    unit: str | None


@dataclass(slots=True)
class XspecChainResult:
    """Result payload for an XSPEC MCMC chain run."""

    chain_path: str
    fit_statistic: float | None
    fit_dof: int | None
    stat_method: str | None
    free_parameters: list[XspecChainParameter]
    all_parameters: list[XspecChainParameter]
    source_counts: float | None
    background_counts: float | None
    chain_settings: dict
    parallel_settings: dict
    warnings: list[str]
    status: str

    def to_dict(self) -> dict:
        """JSON 安全的字典形式，用于结果落盘或结构化上报。"""
        def _parameter(parameter: XspecChainParameter) -> dict:
            return {
                "index": parameter.index,
                "component": parameter.component,
                "name": parameter.name,
                "value": parameter.value,
                "frozen": parameter.frozen,
                "unit": parameter.unit,
            }

        return {
            "chain_path": self.chain_path,
            "status": self.status,
            "stat_method": self.stat_method,
            "fit_statistic": self.fit_statistic,
            "fit_dof": self.fit_dof,
            "source_counts": self.source_counts,
            "background_counts": self.background_counts,
            "free_parameters": [_parameter(item) for item in self.free_parameters],
            "all_parameters": [_parameter(item) for item in self.all_parameters],
            "chain_settings": dict(self.chain_settings),
            "parallel_settings": dict(self.parallel_settings),
            "warnings": list(self.warnings),
        }


def _default_xspec_parallel_processes(fraction: float = 0.75) -> int:
    """Return the default XSPEC parallel process count for this host."""
    if fraction <= 0:
        raise ValueError("parallel fraction must be greater than 0")

    n_cpu = os.cpu_count() or 1
    return max(1, math.floor(n_cpu * fraction))


def _xspec_chain_models(xspec) -> list[Any]:
    """Return one model copy per active XSPEC source for the first data group."""
    models = []
    sources = getattr(xspec.AllModels, "sources", None)

    if isinstance(sources, dict):
        for _, model_name in sorted(sources.items()):
            try:
                models.append(xspec.AllModels(1, model_name))
            except TypeError:
                models.append(xspec.AllModels(1))
            except Exception:
                continue

    if not models:
        try:
            models.append(xspec.AllModels(1))
        except Exception:
            pass

    return models


def _xspec_parameter_value(param) -> float | None:
    try:
        return float(param.values[0])
    except (AttributeError, IndexError, TypeError, ValueError):
        return None


def _xspec_chain_parameters(models: Sequence[Any]) -> list[XspecChainParameter]:
    """Collect component-aware parameter metadata from XSPEC model objects."""
    parameters = []

    for model in models:
        for component_name in getattr(model, "componentNames", ()):
            component = getattr(model, component_name)

            for parameter_name in getattr(component, "parameterNames", ()):
                parameter = getattr(component, parameter_name)
                parameters.append(
                    XspecChainParameter(
                        index=int(parameter.index),
                        component=str(component_name),
                        name=str(getattr(parameter, "name", parameter_name)),
                        value=_xspec_parameter_value(parameter),
                        frozen=bool(parameter.frozen),
                        unit=getattr(parameter, "unit", None) or None,
                    )
                )

    return parameters


def _xspec_chain_spectra(xspec, spectra) -> list[Any]:
    if spectra is None:
        return [xspec.AllData(index) for index in range(1, int(xspec.AllData.nSpectra) + 1)]

    if isinstance(spectra, (str, bytes)):
        raise TypeError("spectra must be Spectrum objects or an iterable of Spectrum objects")

    try:
        return list(spectra)
    except TypeError:
        return [spectra]


@xspec_session()
def run_xspec_chain(
    *,
    chain_path: str | Path,
    refit: bool = True,
    chain_length: int = 50000,
    chain_burn: int = 10000,
    chain_algorithm: Literal["gw", "mh"] = "gw",
    chain_walkers: int = 10,
    parallel_fraction: float = 0.75,
    parallel_processes: int | None = None,
    overwrite: bool = False,
    spectra=None,
) -> XspecChainResult:
    """Run an XSPEC MCMC chain for all currently thawed model parameters."""
    xspec = _require_xspec()

    if int(getattr(xspec.AllData, "nSpectra", 0) or 0) < 1:
        raise RuntimeError("run_xspec_chain requires at least one loaded XSPEC spectrum.")

    models = _xspec_chain_models(xspec)
    if not models:
        raise RuntimeError("run_xspec_chain requires a loaded XSPEC model.")

    all_parameters = _xspec_chain_parameters(models)
    free_parameters = [parameter for parameter in all_parameters if not parameter.frozen]
    if not free_parameters:
        raise RuntimeError("run_xspec_chain requires at least one thawed XSPEC parameter.")

    if chain_algorithm not in {"gw", "mh"}:
        raise ValueError("chain_algorithm must be 'gw' or 'mh'.")
    if chain_length < 1:
        raise ValueError("chain_length must be at least 1.")
    if chain_burn < 0:
        raise ValueError("chain_burn must be non-negative.")
    if chain_walkers < 1:
        raise ValueError("chain_walkers must be at least 1.")

    cpu_count = os.cpu_count() or 1
    if parallel_processes is None:
        n_parallel = _default_xspec_parallel_processes(parallel_fraction)
    else:
        if parallel_processes < 1:
            raise ValueError("parallel_processes must be at least 1.")
        n_parallel = int(parallel_processes)

    xspec.Xset.parallel.walkers = n_parallel
    if refit:
        xspec.Xset.parallel.leven = n_parallel
        xspec.Fit.perform()

    chain_file = Path(chain_path).expanduser()
    if not chain_file.parent.exists():
        raise FileNotFoundError(f"XSPEC chain parent directory does not exist: {chain_file.parent}")
    if chain_file.exists():
        if not overwrite:
            raise FileExistsError(f"XSPEC chain file already exists: {chain_file}")
        chain_file.unlink()

    warnings_list = []
    selected_spectra = _xspec_chain_spectra(xspec, spectra)
    source_counts, background_counts = _xspec_spectrum_counts(selected_spectra, warnings_list)

    status = "chain_ready"
    try:
        xspec.Chain(
            str(chain_file),
            burn=chain_burn,
            runLength=chain_length,
            algorithm=chain_algorithm,
            walkers=chain_walkers,
        )
    except Exception as exc:
        status = "failed"
        warnings_list.append(f"XSPEC chain run failed: {exc}")

    return XspecChainResult(
        chain_path=str(chain_file),
        fit_statistic=_xspec_fit_value(getattr(xspec.Fit, "statistic", None)),
        fit_dof=_xspec_fit_dof(getattr(xspec.Fit, "dof", None)),
        stat_method=getattr(xspec.Fit, "statMethod", None),
        free_parameters=free_parameters,
        all_parameters=all_parameters,
        source_counts=source_counts,
        background_counts=background_counts,
        chain_settings={
            "refit": refit,
            "length": chain_length,
            "burn": chain_burn,
            "algorithm": chain_algorithm,
            "walkers": chain_walkers,
            "overwrite": overwrite,
        },
        parallel_settings={
            "cpu_count": cpu_count,
            "fraction": parallel_fraction,
            "processes": n_parallel,
            "contexts": {
                "walkers": n_parallel,
                "leven": n_parallel if refit else None,
            },
        },
        warnings=warnings_list,
        status=status,
    )


@xspec_session()
def fit_prepared(
    prepared,
    *,
    outdir: str | Path,
    emin: float | None = None,
    emax: float | None = None,
    energy_ranges: Mapping[str, tuple[float, float]] | None = None,
    flux_band_keV: tuple[float, float] | None = None,
    shared_absorption_only: bool = False,
    joint_normalization: Literal["independent", "tied", "cross_calibration"] = "independent",
    statistics: Mapping[str, str] | None = None,
    explicit_bindings: bool = False,
    model_energy_grid: tuple[float, float, int] | None = None,
    model_name: str = "tbabs*ztbabs*cflux*powerlaw",
    frozen_parameters: Mapping[str, float] | None = None,
    redshift: float = 0.0,
    redshift_absorbers: Sequence[float] | None = None,
    # 与 master 一致恢复显式默认值（statistic="cstat", abundance="wilm",
    # cross_section="vern"）。beta 曾默认 None 并隐式回退到进程级
    # get_fit_settings()，导致同一进程内其它代码调用 set_fit_settings()/
    # set_fit_method() 会静默改变本函数行为（全局状态副作用，0.2.0 已修复）。
    # 需要"进程级拟合设置"的调用方请走 fit_spectral(settings=...)，由它把
    # FitConfig 解析成显式实参传入本函数；直接调用本函数时行为只取决于实参。
    stat_method: str = "cstat",
    abundance: str = "wilm",
    cross_section: str = "vern",
    apec_root: str | Path | None = None,
    galactic_nh_1e22: float | None = None,
    freeze_galactic_nh: bool = True,
    intrinsic_nh_mode: Literal["free", "zero"] = "free",
    calculate_errors: bool = True,
    error_command: str | None = None,
    error_delta_stat: float = 1.0,
    srcname: str | None = None,
    instname: str | None = None,
    plot_backend: str = "matplotlib",
    plot_format: str = "png",
    plot_formats: Sequence[str] | None = None,
    # 参数名与 master 一致为 plot_density（传给 plotfit 的 density=，是绘图
    # 采样密度而非 DPI；beta 曾更名为 plot_dpi，属静默破坏性改名，已回退）。
    plot_density: int = 300,
    plot_required: bool = False,
) -> dict:
    """Fit prepared spectra with XSPEC.

    ``flux_band_keV`` sets the observer-frame cflux band independently of the
    fitted energy range (both in keV). With ``shared_absorption_only=True`` each
    input has its own shape and flux in one joint likelihood; only the absorption
    columns are linked. The default preserves ordinary detector joint fitting.
    Prefer a model containing ``cflux``: one additive norm is fixed at 1 and
    any remaining norms describe mixture ratios. APEC models represent nearby
    stars here; their emission and absorption redshifts are fixed at zero.
    Flux-fitting expressions must have the form
    ``[foreground factors *] cflux * (source [+ source ...])``. Internal
    absorption and partial-source cflux expressions are rejected explicitly.
    ``statistics`` optionally assigns an XSPEC statistic per prepared spectrum
    key (the keys in ``energy_ranges``). With ``explicit_bindings=True``, use the
    supplied response and only the supplied background and ARF.
    ``joint_normalization='tied'`` links
    source amplitude as well as shape across individual spectra. The
    ``'cross_calibration'`` mode requires a leading ``constant*``: its first
    factor is fixed to 1 and subsequent factors are free. Existing defaults
    retain independent amplitudes by instrument/energy group. Select compatible
    observation intervals before fitting.
    ``model_energy_grid=(emin_keV, emax_keV, nbins)`` sets a logarithmic model
    grid for MLE and must cover the native response grids and cflux band.
    The native grid is restored after saving the results. Replay the saved
    XCM to continue calculations on the fit grid.
    A common cflux band outside an instrument's fitted range is an extrapolation
    of the fitted model for that instrument.
    Parameter initialization and ``frozen_parameters`` reject values outside
    the configured XSPEC hard limits.
    ``apec_root`` is an optional complete filename prefix for a paired AtomDB
    ``_line.fits``/``_coco.fits`` dataset. The original APECROOT setting is restored
    after saving the fit; the explicit override is currently supported for MLE.
    """
    from jinwu.core.plot import plotfit

    if joint_normalization not in {"independent", "tied", "cross_calibration"}:
        raise ValueError("Unknown joint_normalization")
    if shared_absorption_only and joint_normalization != "independent":
        raise ValueError("shared_absorption_only requires independent normalizations")
    model_expression = re.sub(r"\s+", "", model_name).lower()
    has_cflux = re.search(r"\bcflux\b", model_expression) is not None
    if joint_normalization != "independent" and has_cflux and flux_band_keV is None:
        raise ValueError("Tied cflux amplitudes require an explicit common flux_band_keV")
    if joint_normalization == "cross_calibration":
        if not model_expression.startswith("constant*") or model_expression.count("constant") != 1:
            raise ValueError("cross_calibration requires exactly one leading constant*")
        if any(re.sub(r"\s+", "", key).lower() == "constant.factor" for key in frozen_parameters or ()):
            raise ValueError("cross_calibration controls constant.factor; remove it from frozen_parameters")
    if model_energy_grid is not None:
        grid_lo, grid_hi, grid_bins = model_energy_grid
        if (not (math.isfinite(grid_lo) and math.isfinite(grid_hi) and 0 < grid_lo < grid_hi)
                or isinstance(grid_bins, bool) or not isinstance(grid_bins, (int, np.integer)) or grid_bins < 2):
            raise ValueError("model_energy_grid requires positive increasing energies (keV) and integer nbins >= 2")
    error_metadata = _profile_error_metadata(error_delta_stat)
    prepared_spectra = _resolve_prepared_spectra(prepared, caller="fit_prepared")
    if explicit_bindings and any(spectrum.rmf is None for spectrum in prepared_spectra):
        raise ValueError("explicit_bindings requires an explicit response for every spectrum")

    spectrum_keys = [_prepared_spectrum_key(item) for item in prepared_spectra]
    strict_spectra = bool(statistics or explicit_bindings or joint_normalization != "independent")
    if strict_spectra and len(set(spectrum_keys)) != len(spectrum_keys):
        raise ValueError("Prepared spectra must have unique keys; set PreparedSpectrum.spectrum_key for duplicates")
    if has_cflux and (strict_spectra or model_energy_grid is not None) and any(
        re.sub(r"\s+", "", key).lower() in {"cflux.emin", "cflux.emax"} for key in frozen_parameters or ()
    ):
        raise ValueError("Set the cflux limits using flux_band_keV, without freezing cflux.Emin or cflux.Emax")
    fit_ranges = _prepared_energy_ranges(
        prepared_spectra,
        emin=emin,
        emax=emax,
        energy_ranges=energy_ranges,
    )
    if statistics and set(statistics) - set(spectrum_keys):
        raise ValueError("Unknown per-spectrum statistic keys")
    requested_statistics = [(statistics or {}).get(key, stat_method).lower() for key in spectrum_keys]
    if statistics and any(name not in {"chi", "cstat", "pgstat", "pstat", "lstat", "whittle"} for name in requested_statistics):
        raise ValueError("Unsupported per-spectrum XSPEC statistic")
    first_key = spectrum_keys[0]
    fit_emin, fit_emax = fit_ranges[first_key]
    for lower, upper in [*fit_ranges.values(), *([flux_band_keV] if flux_band_keV is not None else [])]:
        if not (math.isfinite(float(lower)) and math.isfinite(float(upper)) and 0 < lower < upper):
            raise ValueError("energy bands must have finite limits with 0 < lower < upper (keV)")

    xspec = _require_xspec()
    output = Path(outdir).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    warnings_list: list[str] = []
    xspec.AllChains.clear()
    xspec.AllData.clear()
    xspec.AllModels.clear()
    xspec.Xset.abund = abundance
    xspec.Xset.xsect = cross_section
    previous_apec_root = None
    uses_apec = "apec" in model_name.lower()
    if uses_apec:
        redshift = 0.0
        if redshift_absorbers is not None:
            redshift_absorbers = tuple(0.0 for _ in redshift_absorbers)
        if apec_root is not None:
            apec_root = str(Path(apec_root).expanduser().resolve())
            missing = [f"{apec_root}_{kind}.fits" for kind in ("line", "coco")
                       if not Path(f"{apec_root}_{kind}.fits").is_file()]
            if missing:
                raise FileNotFoundError("APEC requires its paired atomic tables: " + ", ".join(missing))
        try:
            previous_apec_root = xspec.Xset.getModelString("APECROOT")
        except Exception:
            pass
    poisson_flags = []
    data_show_text = ""

    def configure_statistics(xspec_spectra):
        nonlocal data_show_text
        poisson_flags.extend(_prepared_poisson_flags(spectrum) for spectrum in xspec_spectra)
        if statistics:
            for index, (key, statistic, flags) in enumerate(
                zip(spectrum_keys, requested_statistics, poisson_flags), start=1,
            ):
                source_poisson = flags["source_is_poisson"]
                background_poisson = flags["background_is_poisson"]
                has_background = flags["has_background"]
                if statistic in {"cstat", "pgstat", "pstat", "lstat"} and source_poisson is not True:
                    raise ValueError(f"{key}: {statistic} requires a Poisson source spectrum")
                if ((statistic == "cstat" and has_background or statistic == "lstat")
                        and background_poisson is not True):
                    raise ValueError(f"{key}: {statistic} requires Poisson errors on the background spectrum")
                if statistic == "pgstat" and background_poisson is not False:
                    raise ValueError(f"{key}: pgstat requires a background spectrum with Gaussian errors")
                if statistic == "pstat" and not has_background:
                    raise ValueError(f"{key}: pstat requires an explicitly known background")
                xspec.Fit.statMethod = f"{statistic} {index}"
            data_show_text = _capture_xspec_log(
                xspec, output / "fit_prepared.xspec_data.tmp.log", xspec.AllData.show, warnings_list,
            )
            assigned = re.findall(r"Using fit statistic:\s+(\S+)", data_show_text)
            if assigned != requested_statistics:
                raise RuntimeError(f"XSPEC statistic assignment mismatch: expected {requested_statistics}, got {assigned}")

    grid_set = False

    def configure_grid(model, xspec_spectra, group_for_index):
        nonlocal grid_set
        for index, spectrum in enumerate(xspec_spectra, start=1):
            native = spectrum.response.energies
            group_index = group_for_index[index]
            current = _xspec_model_for_group(xspec, model, group_index).energies(index)
            if len(current) != len(native) or not np.allclose(current, native, rtol=1e-7, atol=1e-10):
                raise ValueError("Reset the existing custom XSPEC model energy grid before this fit")
            if model_energy_grid is not None and (
                (grid_lo > native[0] and not math.isclose(grid_lo, native[0], rel_tol=1e-7))
                or (grid_hi < native[-1] and not math.isclose(grid_hi, native[-1], rel_tol=1e-7))
            ):
                raise ValueError("model_energy_grid must cover every native response energy grid")
        if model_energy_grid is not None:
            grid_set = True
            xspec.AllModels.setEnergies(f"{grid_lo} {grid_hi} {grid_bins} log")
            energies = model.energies(1)
            if len(energies) != grid_bins + 1 or not np.allclose(
                (energies[0], energies[-1]), (grid_lo, grid_hi), rtol=1e-7, atol=0,
            ):
                raise RuntimeError("XSPEC did not apply the requested model_energy_grid")

    try:
        if uses_apec and apec_root is not None:
            xspec.Xset.addModelString("APECROOT", str(apec_root))
        xspec.Fit.query = "yes"
        xspec.Fit.statMethod = stat_method

        data_groups, xspec_spectra, model, group_models = _prepare_xspec_fit(
            xspec, prepared_spectra, fit_ranges,
            model_name=model_name, redshift=redshift, redshift_absorbers=redshift_absorbers,
            galactic_nh_1e22=galactic_nh_1e22, freeze_galactic_nh=freeze_galactic_nh,
            intrinsic_nh_mode=intrinsic_nh_mode, frozen_parameters=frozen_parameters,
            clear_implicit_links=True, require_noticed=True, explicit_bindings=explicit_bindings,
            shared_absorption_only=shared_absorption_only, joint_normalization=joint_normalization,
            flux_band_keV=flux_band_keV, configure_statistics=configure_statistics,
            configure_grid=configure_grid if strict_spectra or model_energy_grid is not None else None,
        )
        if has_cflux and (strict_spectra or model_energy_grid is not None):
            for index, key in enumerate(spectrum_keys, start=1):
                group_model = group_models[xspec_spectra[index - 1].dataGroup - 1]
                lo, hi = group_model.cflux.Emin.values[0], group_model.cflux.Emax.values[0]
                energies = group_model.energies(index)
                if ((lo < energies[0] and not math.isclose(lo, energies[0], rel_tol=1e-7))
                        or (hi > energies[-1] and not math.isclose(hi, energies[-1], rel_tol=1e-7))):
                    raise ValueError(f"{key}: cflux band is outside the XSPEC model energy grid")
        perform_text = _capture_xspec_log(
            xspec,
            output / "fit_prepared.xspec_perform.tmp.log",
            xspec.Fit.perform,
            warnings_list,
        )

        command = error_command or _prepared_error_parameters(
            model,
            group_models,
            delta_stat=error_delta_stat,
        )
        error_text = ""
        profile_errors_succeeded = False
        error_log_path = output / "fit_prepared.xspec_error.tmp.log"
        if calculate_errors and command:
            try:
                error_text = _capture_xspec_log(
                    xspec,
                    error_log_path,
                    lambda: xspec.Fit.error(command),
                    warnings_list,
                )
                profile_errors_succeeded = True
                for line in error_text.splitlines():
                    if "warning" in line.lower() or "pegged" in line.lower():
                        warnings_list.append(f"XSPEC profile error: {line.strip()}")
            except Exception as exc:
                warnings_list.append(f"XSPEC error calculation failed: {exc}")
                # error 命令失败但拟合本身成功：把转录并入报告后清理临时日志
                try:
                    transcript = error_log_path.read_text(encoding="utf-8", errors="ignore")
                    error_text = transcript or str(exc)
                    error_log_path.unlink()
                except OSError:
                    error_text = str(exc)

        results = _generate_xspec_result(
            model,
            xspec_spectra[0],
            flux_range_keV=fit_ranges[first_key],
            warnings_list=warnings_list,
            errors_computed=profile_errors_succeeded,
        )
        prepared_inputs = [
            {**_prepared_input_dict(spectrum), "spectrum_key": key}
            for spectrum, key in zip(prepared_spectra, spectrum_keys)
        ]
        if srcname is None:
            first = prepared_spectra[0]
            srcname = "_".join(
                str(value)
                for value in (first.obsid, first.module or first.detector, first.source_id)
                if value
            ) or "prepared"
        if instname is None:
            instname = "+".join(
                spectrum.module or spectrum.detector or spectrum.instrument
                for spectrum in prepared_spectra
            )
        label = re.sub(r"[^A-Za-z0-9_.+-]+", "_", f"{srcname}_{instname}").strip("_")

        per_group = []
        for group, group_model in zip(data_groups, group_models):
            spectrum_index = group["spectrum_indices"][0]
            group_result = _generate_xspec_result(
                group_model,
                xspec_spectra[spectrum_index - 1],
                flux_range_keV=(
                    group["energy_range"]["emin"],
                    group["energy_range"]["emax"],
                ),
                warnings_list=warnings_list,
                errors_computed=profile_errors_succeeded,
            )
            cflux = {}
            if hasattr(group_model, "cflux"):
                for name in ("Emin", "Emax", "lg10Flux"):
                    parameter = getattr(group_model.cflux, name, None)
                    if parameter is not None:
                        cflux[name] = _xspec_parameter_value(parameter)
            per_group.append(
                {
                    "group_index": group["group_index"],
                    "instrument": group["instrument"],
                    "energy_range": group["energy_range"],
                    "member_spectra": list(group["spectrum_keys"]),
                    "spectrum_indices": list(group["spectrum_indices"]),
                    "model": group_result.get("model"),
                    "parameters": group_result.get("parameters"),
                    "flux_abs": group_result.get("flux_abs"),
                    "flux_unabs": group_result.get("flux_unabs"),
                    "cflux": cflux,
                }
            )

        show_text = _xspec_show_text(xspec, output, label, warnings_list)
        results["energy_range"] = {"emin": fit_emin, "emax": fit_emax}
        results["energy_ranges"] = {
            key: {"emin": limits[0], "emax": limits[1]}
            for key, limits in fit_ranges.items()
        }
        results["data_groups"] = [
            {
                key: value
                for key, value in group.items()
                if key != "spectra"
            }
            for group in data_groups
        ]
        results["per_group"] = per_group
        results["flux_band_keV"] = list(flux_band_keV or (fit_emin, fit_emax))
        results["shared_absorption_only"] = bool(shared_absorption_only)
        results["joint_normalization"] = joint_normalization
        results["requested_statistics_per_spectrum"] = dict(zip(spectrum_keys, requested_statistics))
        results["explicit_bindings"] = explicit_bindings
        results["model_energy_grid"] = (
            {"emin_keV": grid_lo, "emax_keV": grid_hi, "nbins": grid_bins, "spacing": "log"}
            if model_energy_grid is not None else None
        )
        noticed_ranges = {}
        for key, spectrum in zip(spectrum_keys, xspec_spectra):
            channels = getattr(spectrum, "energies", ())
            if len(channels):
                noticed_ranges[key] = {"emin": min(lo for lo, _ in channels), "emax": max(hi for _, hi in channels)}
        results["noticed_energy_ranges"] = noticed_ranges
        if has_cflux and flux_band_keV is not None:
            results["cflux_extrapolated_spectra"] = [
                key for key, limits in noticed_ranges.items()
                if flux_band_keV[0] < limits["emin"] or flux_band_keV[1] > limits["emax"]
            ]
        if joint_normalization == "cross_calibration":
            results["calibration_reference_spectrum"] = first_key
            results["flux_abs"]["definition"] = "absorption and reference calibration factor included"
            for group in per_group:
                group["flux_abs"]["definition"] = "absorption and this group's calibration factor included"
        results["input_files"] = prepared_inputs
        results["warnings"] = warnings_list
        results["fit_convergence_warnings"] = [
            line.strip() for line in perform_text.splitlines()
            if any(fragment in line.lower() for fragment in (
                "failed to converge", "not converged", "number of trials exceeded",
                "maximum number of iterations", "fit is not improving",
            ))
        ]
        results["error_parameters"] = (
            [int(token) for token in str(command).split()[1:] if token.isdigit()]
            if (calculate_errors and command)
            else []
        )
        results["group_min"] = prepared_spectra[0].group_min
        results["xspec_settings"] = {
            "abundance": abundance,
            "cross_section": cross_section,
            "apec_root": str(apec_root) if apec_root is not None else previous_apec_root or "XSPEC default AtomDB version",
            "requested_statistic": stat_method,
            "galactic_nh_1e22": galactic_nh_1e22,
            "freeze_galactic_nh": freeze_galactic_nh,
            "intrinsic_nh_mode": intrinsic_nh_mode,
            "redshift_absorbers": (
                list(redshift_absorbers) if redshift_absorbers is not None else [redshift]
            ),
            **error_metadata,
            "calculate_errors": calculate_errors,
            "frozen_parameters": (
                {str(key): float(value) for key, value in frozen_parameters.items()}
                if frozen_parameters
                else {}
            ),
            "error_command": command if calculate_errors else None,
            "profile_errors_succeeded": profile_errors_succeeded,
        }
        # 方法：XSPEC 统计命令选 cstat 且光谱挂载 Poisson 背景文件时，实际计算的是 W 统计量——对每 bin 背景率 f̂ 做 profile likelihood 解析消去背景阈值参数（s>0,b>0 分支 f̂ 由二次方程 ti*f^2+(ti*y-s-b)*f-b*y=0 的正根给出，总统计量=2Σ半贡献），故此处把 (cstat+背景) 报告为 wstat
        # 参考：Cash 1979, ApJ 228, 939；Humphrey, Liu & Buote 2009, ApJ 693, 822（W 统计量推导）；XSPEC manual Appendix B "Statistics in XSPEC"；本地 HEASoft 6.37 源码 Xspec/src/XSStat/CstatVariants.cxx（specificPerformB 五分支闭式）与 Cstat.h:307（statValues*=2.0）
        results["poisson_flags"] = poisson_flags
        effective_per_spectrum = [
            ("cstat" if not item["has_background"] else
             "cstat_background_requires_review" if item["background_is_poisson"] is False else "wstat")
            if statistic == "cstat" else statistic
            for item, statistic in zip(poisson_flags, requested_statistics)
        ]
        unique_statistics = set(effective_per_spectrum)
        results["effective_statistic"] = (
            next(iter(unique_statistics)) if len(unique_statistics) == 1 else "mixed_cstat_wstat"
            if unique_statistics == {"cstat", "wstat"} else "mixed_statistics"
            if statistics else "mixed_statistics_requires_review"
        )
        results["effective_statistics_per_spectrum"] = effective_per_spectrum
        results["statistics"]["per_spectrum"] = {
            key: {
                "requested": requested,
                "effective": effective,
                "value": getattr(spectrum, "statistic", None),
            }
            for key, requested, effective, spectrum in zip(
                spectrum_keys, requested_statistics, effective_per_spectrum, xspec_spectra,
            )
        }
        if statistics:
            method = requested_statistics[0] if len(set(requested_statistics)) == 1 else "mixed"
            old_method = results["statistics"].get("method", "")
            results["statistics"]["method"] = method
            results["text"] = results["text"].replace(f"Stat/dof: {old_method}=", f"Stat/dof: {method}=")
        results["effective_statistic_definition"] = "sum of declared per-spectrum statistics; cstat with Poisson background is W-stat"
        if "cstat_background_requires_review" in unique_statistics:
            warnings_list.append("Non-Poisson background: effective statistic cannot be identified as W-stat.")
        results["effective_statistic_verified"] = ("cstat_background_requires_review" not in unique_statistics and all(
            not item["has_background"] or item["background_is_poisson"] is not None
            for item in poisson_flags
        ))
        results["free_parameter_count"] = _count_free_xspec_parameters(group_models)
        results["free_parameter_count_definition"] = "thawed unlinked source/calibration parameters; profiled background rates excluded"
        results["channel_count"] = int(results["statistics"]["dof"]) + results["free_parameter_count"]
        results["channel_count_definition"] = "XSPEC noticed grouped fit bins (dof + independent free parameters)"
        results["noticed_channel_count"] = (
            sum(len(spectrum.noticed) for spectrum in xspec_spectra)
            if all(hasattr(spectrum, "noticed") for spectrum in xspec_spectra) else None
        )
        results["information_criterion_kind"] = (
            "profile_likelihood_score" if unique_statistics & {"wstat", "pgstat"}
            else "likelihood_score"
        )
        results["group_mins"] = {
            _prepared_spectrum_key(spectrum): spectrum.group_min
            for spectrum in prepared_spectra
        }

        requested_formats = (
            tuple(plot_formats) if plot_formats is not None else (plot_format,)
        )
        plot_paths = []
        plot_errors = []
        plot_spectrum_labels = spectrum_keys if len(spectrum_keys) > 1 else None
        if plot_spectrum_labels is not None and len(set(spectrum_keys)) < len(spectrum_keys):
            plot_spectrum_labels = [f"{key} ({index})" for index, key in enumerate(spectrum_keys, 1)]
        statistic_label = None
        if statistics:
            names = {"cstat": "C-stat", "wstat": "W-stat", "pgstat": "PG-stat"}
            labels = [names.get(name, name) for name in dict.fromkeys(effective_per_spectrum)]
            statistic_label = labels[0] if len(labels) == 1 else "Mixed (" + " + ".join(labels) + ")"
        for requested_format in requested_formats:
            try:
                figure_path, figure = plotfit(
                    srcname=srcname,
                    instname=instname,
                    group_min=prepared_spectra[0].group_min,
                    modelname=model_name,
                    redshift=redshift,
                    outputdir=output,
                    backend=plot_backend,
                    output_format=requested_format,
                    density=plot_density,
                    spectrum_labels=plot_spectrum_labels,
                    statistic_label=statistic_label,
                )
                if figure_path is not None:
                    plot_paths.append(str(figure_path))
                if figure is not None:
                    try:
                        import matplotlib.pyplot as plt

                        plt.close(figure)
                    except Exception:
                        pass
            except Exception as exc:
                plot_errors.append(f"{requested_format}: {exc}")
        results["plot_fit"] = plot_paths[0] if plot_paths else None
        results["plot_fits"] = plot_paths
        if plot_errors:
            results["plot_fit_error"] = "; ".join(plot_errors)
            warnings_list.extend(f"fit plot failed: {message}" for message in plot_errors)
        if plot_required and len(plot_paths) != len(requested_formats):
            raise RuntimeError(
                "Required XSPEC fit plots were not produced: " + "; ".join(plot_errors)
            )

        report = _write_prepared_report(
            path=output / f"{label}_fit.txt",
            prepared_inputs=prepared_inputs,
            results=results,
            show_text=show_text,
            error_command=command if calculate_errors else None,
            error_text=error_text,
            warnings_list=warnings_list,
            data_groups=data_groups,
            per_group=per_group,
        )
        results["report_txt"] = str(report)
        from jinwu.core.products import save_xspec_session

        products = save_xspec_session(
            xspec,
            output_dir=output,
            label=label,
            result=results,
            report_txt=report,
            transcript="\n\n".join(
                part
                for part in (data_show_text.strip(), perform_text.strip(), error_text.strip(), show_text.strip())
                if part
            ),
            plots=plot_paths,
            input_paths=[
                value
                for item in prepared_inputs
                for value in item.values()
                if isinstance(value, str) and Path(value).exists()
            ],
        )
        if grid_set or strict_spectra:
            # XSPEC 12.15 saves spectra, parameters and statistics but omits energies.
            grid_command = f"{grid_lo} {grid_hi} {grid_bins} log" if grid_set else "reset"
            with products.xcm.open("a", encoding="utf-8") as stream:
                stream.write(f"\nenergies {grid_command}\n")
        results["fit_products"] = {
            "result_json": str(products.result_json),
            "report_txt": str(products.report_txt),
            "xspec_log": str(products.xspec_log),
            "xcm": str(products.xcm),
            "plots": [str(path) for path in products.plots],
            "replay_cwd": str(products.replay_cwd),
        }
        return results
    finally:
        if grid_set:
            xspec.AllModels.setEnergies("reset")
        if uses_apec and apec_root is not None:
            if previous_apec_root:
                xspec.Xset.addModelString("APECROOT", previous_apec_root)
            else:
                xspec.Xset.delModelString("APECROOT")
