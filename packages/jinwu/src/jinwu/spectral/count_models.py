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

from .folding import _select_template_channels, prepare_response
from .prepared import UpperLimitObservation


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


@dataclass(frozen=True, slots=True)
class CallablePhotonModelPredictor:
    """Fold a callable photon-density model through Jinwu RMF/ARF readers.

    The callable receives an energy array in keV and must return photon density
    in ``photon cm^-2 s^-1 keV^-1`` (plain arrays are interpreted in that
    unit).  Eight-point Gauss-Legendre integration is used inside every RMF
    energy bin.  Set ``matrix_includes_area=True`` for a combined RSP whose
    MATRIX already contains effective area. This legacy predictor retains
    interpolation between ARF bin centers. Use prepare_response to choose
    between per-bin and interpolated areas explicitly.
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
        response = prepare_response(
            observation, energy_band=energy_band, matrix_includes_area=self.matrix_includes_area,
            quadrature_order=self.quadrature_order, arf_mode="interpolate",
        )
        return response.fold(self.photon_model)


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
            metadata.setdefault("arf_mode", None if predictor.matrix_includes_area else "interpolate")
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


def _optional_positive(value: float | None) -> float | None:
    if value is None:
        return None
    numeric = float(value)
    if not math.isfinite(numeric) or numeric <= 0:
        raise ValueError("model flux/fluence conversion factors must be finite and positive")
    return numeric
