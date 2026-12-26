"""Fold fixed spectral shapes into unit-amplitude count templates."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
import math
from pathlib import Path
import tempfile
from typing import Any, Protocol, runtime_checkable

import numpy as np

from jinwu.integrations.xspec.session import xspec_session


@runtime_checkable
class CountPredictor(Protocol):
    """Adapter that folds a fixed-shape model to expected detector counts."""

    def expected_counts(
        self,
        observation: "UpperLimitObservation",
        *,
        interval: tuple[float, float],
        energy_band: tuple[float, float],
    ) -> np.ndarray: ...


@dataclass(frozen=True, slots=True)
class CountTemplateModel:
    """A fixed-shape model represented by unit-amplitude expected counts.

    ``predictor`` may call XSPEC with deterministic ``fakeit(applyStats=False)``
    or fold a callable/native photon model through a response.  The likelihood
    engine only consumes the resulting count template and therefore remains
    independent of the response implementation.
    """

    name: str
    predictor: CountPredictor | Callable[..., np.ndarray] | None = None
    amplitude_unit: str = "model normalization"
    flux_per_amplitude: float | None = None
    flux_unit: str = "erg cm^-2 s^-1"
    fluence_per_amplitude: float | None = None
    fluence_unit: str = "erg cm^-2"
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def expected_counts(
        self,
        observation: "UpperLimitObservation",
        *,
        interval: tuple[float, float],
        energy_band: tuple[float, float],
    ) -> np.ndarray:
        method = getattr(self.predictor, "expected_counts", None)
        if callable(method):
            values = method(observation, interval=interval, energy_band=energy_band)
        elif callable(self.predictor):
            values = self.predictor(
                observation,
                interval=interval,
                energy_band=energy_band,
            )
        else:
            raise TypeError(
                "model predictor must be callable or implement expected_counts when an "
                "observation does not supply unit_source_counts"
            )
        return np.asarray(values, dtype=float)


@dataclass(frozen=True, slots=True)
class XspecCountPredictor:
    """Deterministically fold one fixed XSPEC model through an OGIP response.

    The supplied parameter tuple must contain every XSPEC model parameter in
    flat component order. Its normalization must define one amplitude unit.
    This adapter clears the process-global PyXspec data/model state. JinWu
    serializes access within one process. Use separate worker processes for
    independent sessions.
    """

    model_expression: str
    parameters: tuple[float, ...]
    abundance: str = "wilm"
    cross_section: str = "vern"

    @xspec_session()
    def expected_counts(
        self,
        observation: "UpperLimitObservation",
        *,
        interval: tuple[float, float],
        energy_band: tuple[float, float],
    ) -> np.ndarray:
        del interval
        if observation.response_path is None:
            raise ValueError("XSPEC count prediction requires observation.response_path")
        if observation.exposure_s is None or float(observation.exposure_s) <= 0:
            raise ValueError("XSPEC count prediction requires a positive exposure_s")
        try:
            import xspec  # type: ignore
        except Exception as exc:  # pragma: no cover - depends on HEASoft
            raise RuntimeError("PyXspec is required by XspecCountPredictor") from exc

        response = str(Path(observation.response_path).expanduser())
        arf = "" if observation.arf_path is None else str(Path(observation.arf_path).expanduser())
        xspec.AllData.clear()
        xspec.AllModels.clear()
        xspec.Xset.abund = self.abundance
        xspec.Xset.xsect = self.cross_section
        xspec.Xset.allowPrompting = False
        try:
            model = xspec.Model(self.model_expression)
            parameter_objects = []
            for component_name in model.componentNames:
                component = getattr(model, component_name)
                for parameter_name in component.parameterNames:
                    parameter_objects.append(getattr(component, parameter_name))
            if len(parameter_objects) != len(self.parameters):
                raise ValueError(
                    f"XSPEC model expects {len(parameter_objects)} parameters, "
                    f"got {len(self.parameters)}"
                )
            for parameter, value in zip(parameter_objects, self.parameters, strict=True):
                parameter.values = float(value)

            with tempfile.TemporaryDirectory(prefix="jinwu-upperlimit-") as tempdir:
                output = Path(tempdir) / "expected.pha"
                settings = xspec.FakeitSettings(
                    response=response,
                    arf=arf,
                    exposure=float(observation.exposure_s),
                    fileName=str(output),
                )
                xspec.AllData.fakeit(
                    1,
                    settings,
                    applyStats=False,
                    noWrite=False,
                )
                values, e_min, e_max = _read_fakeit_expected_counts(
                    output,
                    response_path=observation.response_path,
                )
                return _select_template_channels(
                    values,
                    e_min=e_min,
                    e_max=e_max,
                    energy_band=energy_band,
                    observation=observation,
                )
        finally:
            xspec.AllData.clear()
            xspec.AllModels.clear()


# 方法：OGIP 响应折叠：单位振幅光子谱经 ARF(有效面积) x RMF(重分布矩阵) 得到每道期望计数，
#       每 RMF 能量 bin 内做 Gauss-Legendre 数值积分；
#       关键式：C_i = sum_j R_ij * A_eff(E_j) * f_ph(E_j) * dE_j * T_exposure
# 参考：OGIP Calibration Memo CAL/GEN/92-002, George & Arnaud et al., 1992,
#       "The Calibration Requirements for Spectral Analysis (Definition of RMF and ARF file formats)"
@dataclass(frozen=True, slots=True)
class CallablePhotonModelPredictor:
    """Fold a callable photon-density model through Jinwu RMF/ARF readers.

    The callable receives an energy array in keV and must return photon density
    in ``photon cm^-2 s^-1 keV^-1`` (plain arrays are interpreted in that
    unit).  Eight-point Gauss-Legendre integration is used inside every RMF
    energy bin.  Set ``matrix_includes_area=True`` for a combined RSP whose
    MATRIX already contains effective area.
    """

    photon_model: Callable[[np.ndarray], Any]
    matrix_includes_area: bool = False
    quadrature_order: int = 8

    def expected_counts(
        self,
        observation: "UpperLimitObservation",
        *,
        interval: tuple[float, float],
        energy_band: tuple[float, float],
    ) -> np.ndarray:
        del interval
        if observation.response_path is None:
            raise ValueError("Native response folding requires observation.response_path")
        if observation.exposure_s is None or float(observation.exposure_s) <= 0:
            raise ValueError("Native response folding requires a positive exposure_s")
        if int(self.quadrature_order) < 2:
            raise ValueError("quadrature_order must be at least 2")

        from jinwu.io import read_arf, read_rmf

        response = read_rmf(observation.response_path)
        matrix = np.asarray(response.dense_matrix, dtype=float)
        energ_lo = np.asarray(response.energ_lo, dtype=float)
        energ_hi = np.asarray(response.energ_hi, dtype=float)
        if (
            matrix.ndim != 2
            or energ_lo.ndim != 1
            or energ_lo.size == 0
            or energ_hi.shape != energ_lo.shape
            or np.any(~np.isfinite(matrix))
            or np.any(matrix < 0)
            or np.any(~np.isfinite(energ_lo))
            or np.any(~np.isfinite(energ_hi))
            or np.any(energ_hi <= energ_lo)
        ):
            raise ValueError("RMF contains an invalid energy grid or response matrix")
        if matrix.shape[0] != energ_lo.size:
            raise ValueError("RMF energy grid and MATRIX row count do not match")

        if self.matrix_includes_area:
            area_energy = None
            area_values = None
            area_range = None
        else:
            if observation.arf_path is None:
                raise ValueError("RMF folding requires arf_path unless matrix_includes_area=True")
            arf = read_arf(observation.arf_path)
            arf_lo = np.asarray(arf.energ_lo, dtype=float)
            arf_hi = np.asarray(arf.energ_hi, dtype=float)
            area_energy = 0.5 * (arf_lo + arf_hi)
            area_values = np.asarray(arf.specresp, dtype=float)
            if (
                area_energy.ndim != 1
                or area_energy.size == 0
                or area_values.shape != area_energy.shape
                or np.any(~np.isfinite(area_energy))
                or np.any(~np.isfinite(area_values))
                or np.any(area_values < 0)
                or np.any(arf_hi <= arf_lo)
            ):
                raise ValueError("ARF contains an invalid energy grid or effective area")
            area_range = (
                float(np.min(arf_lo)),
                float(np.max(arf_hi)),
            )

        nodes, weights = np.polynomial.legendre.leggauss(int(self.quadrature_order))
        centers = 0.5 * (energ_lo + energ_hi)
        half_widths = 0.5 * (energ_hi - energ_lo)
        energies = centers[:, None] + half_widths[:, None] * nodes[None, :]
        density = _photon_density_values(self.photon_model(energies.reshape(-1))).reshape(
            energies.shape
        )
        if area_energy is None:
            effective_area = 1.0
        else:
            assert area_values is not None
            effective_area = np.interp(
                energies,
                area_energy,
                area_values,
                left=float(area_values[0]),
                right=float(area_values[-1]),
            )
            assert area_range is not None
            effective_area = np.where(
                (energies >= area_range[0]) & (energies <= area_range[1]),
                effective_area,
                0.0,
            )
        incident_counts = (
            half_widths
            * np.sum(weights[None, :] * density * effective_area, axis=1)
            * float(observation.exposure_s)
        )
        channel_counts = incident_counts @ matrix
        e_min = None if response.e_min is None else np.asarray(response.e_min, dtype=float)
        e_max = None if response.e_max is None else np.asarray(response.e_max, dtype=float)
        return _select_template_channels(
            np.asarray(channel_counts, dtype=float),
            e_min=e_min,
            e_max=e_max,
            energy_band=energy_band,
            observation=observation,
        )


@dataclass(frozen=True, slots=True)
class UpperLimitObservation:
    """One detector/module count spectrum and its background measurement."""

    name: str
    source_counts: np.ndarray
    unit_source_counts: np.ndarray | None = None
    background_counts: np.ndarray | None = None
    alpha: float | np.ndarray | None = None
    background_model: np.ndarray | None = None
    background_sigma: np.ndarray | None = None
    background_covariance: np.ndarray | None = None
    exposure_s: float | None = None
    response_path: str | Path | None = None
    arf_path: str | Path | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)


def _model_information(model: CountTemplateModel | str | Any) -> dict[str, Any]:
    if isinstance(model, CountTemplateModel):
        metadata = dict(model.metadata)
        predictor = model.predictor
        if isinstance(predictor, XspecCountPredictor):
            metadata.setdefault("predictor", "xspec")
            metadata.setdefault("model_expression", predictor.model_expression)
            metadata.setdefault("parameters", list(predictor.parameters))
            metadata.setdefault("abundance", predictor.abundance)
            metadata.setdefault("cross_section", predictor.cross_section)
            metadata.setdefault("fakeit_apply_stats", False)
        elif isinstance(predictor, CallablePhotonModelPredictor):
            callable_name = getattr(predictor.photon_model, "__qualname__", None)
            callable_module = getattr(predictor.photon_model, "__module__", None)
            metadata.setdefault("predictor", "callable_photon_model")
            metadata.setdefault(
                "callable",
                ".".join(part for part in (callable_module, callable_name) if part),
            )
            metadata.setdefault("matrix_includes_area", predictor.matrix_includes_area)
            metadata.setdefault("quadrature_order", predictor.quadrature_order)
        elif predictor is not None:
            metadata.setdefault(
                "predictor",
                f"{type(predictor).__module__}.{type(predictor).__qualname__}",
            )
        return {
            "name": model.name,
            "amplitude_unit": model.amplitude_unit,
            "flux_per_amplitude": _optional_positive(model.flux_per_amplitude),
            "flux_unit": model.flux_unit if model.flux_per_amplitude is not None else None,
            "fluence_per_amplitude": _optional_positive(model.fluence_per_amplitude),
            "fluence_unit": (
                model.fluence_unit if model.fluence_per_amplitude is not None else None
            ),
            "metadata": metadata,
        }
    return {
        "name": str(model),
        "amplitude_unit": "model normalization",
        "flux_per_amplitude": None,
        "flux_unit": None,
        "fluence_per_amplitude": None,
        "fluence_unit": None,
        "metadata": {},
    }


def _read_fakeit_expected_counts(
    path: Path,
    *,
    response_path: str | Path,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None]:
    from jinwu.io import read_pha, read_rmf

    pha = read_pha(path)
    values = np.asarray(pha.counts, dtype=float)
    channels = np.asarray(pha.channels, dtype=int)
    if pha.ebounds is not None:
        bound_channels, e_min, e_max = pha.ebounds
    else:
        response = read_rmf(response_path, read_matrix=False)
        if response.channel is None or response.e_min is None or response.e_max is None:
            return values, None, None
        bound_channels = np.asarray(response.channel, dtype=int)
        e_min = np.asarray(response.e_min, dtype=float)
        e_max = np.asarray(response.e_max, dtype=float)

    if (
        np.asarray(e_min).shape != np.asarray(bound_channels).shape
        or np.asarray(e_max).shape != np.asarray(bound_channels).shape
    ):
        raise ValueError("OGIP EBOUNDS channel and energy columns have inconsistent shapes")
    index = {int(channel): idx for idx, channel in enumerate(bound_channels)}
    try:
        selected = np.asarray([index[int(channel)] for channel in channels], dtype=int)
    except KeyError as exc:
        raise ValueError(
            f"XSPEC fakeit PHA channel {int(exc.args[0])} is absent from response EBOUNDS"
        ) from exc
    return values, np.asarray(e_min, dtype=float)[selected], np.asarray(e_max, dtype=float)[selected]


def _select_template_channels(
    values: np.ndarray,
    *,
    e_min: np.ndarray | None,
    e_max: np.ndarray | None,
    energy_band: tuple[float, float],
    observation: UpperLimitObservation,
) -> np.ndarray:
    counts = np.asarray(values, dtype=float)
    explicit_mask = observation.metadata.get("channel_mask")
    if explicit_mask is not None:
        mask = np.asarray(explicit_mask, dtype=bool)
        if mask.shape != counts.shape:
            raise ValueError("observation.metadata['channel_mask'] shape does not match response")
        return counts[mask]
    if e_min is None or e_max is None:
        raise ValueError(
            "Cannot apply energy_band because neither the predicted PHA nor the "
            "response provides EBOUNDS; provide observation.metadata['channel_mask']"
        )
    if e_min.shape != counts.shape or e_max.shape != counts.shape:
        raise ValueError("Response EBOUNDS shape does not match predicted channel counts")
    from jinwu.ogip.base import EnergyBand
    from jinwu.io import channel_mask_from_ebounds

    emin, emax = energy_band
    channels = np.arange(counts.size, dtype=int)
    mask = channel_mask_from_ebounds(
        (channels, e_min, e_max),
        EnergyBand(emin=emin, emin_unit="keV", emax=emax, emax_unit="keV"),
        None,
    )
    return counts[mask]


def _photon_density_values(values: Any) -> np.ndarray:
    if hasattr(values, "unit") and hasattr(values, "to_value"):
        from astropy import units as u

        array = np.asarray(
            values.to_value(u.photon / (u.cm**2 * u.s * u.keV)),
            dtype=float,
        )
    else:
        array = np.asarray(values, dtype=float)
    if np.any(~np.isfinite(array)) or np.any(array < 0):
        raise ValueError("Photon model must return finite, non-negative density")
    return array


def _optional_positive(value: float | None) -> float | None:
    if value is None:
        return None
    numeric = float(value)
    if not math.isfinite(numeric) or numeric <= 0:
        raise ValueError("model flux/fluence conversion factors must be finite and positive")
    return numeric
