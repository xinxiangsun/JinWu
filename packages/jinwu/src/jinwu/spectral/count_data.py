"""Validate count spectra and their background measurements once per observation."""

from __future__ import annotations

from hashlib import sha256
import math
from pathlib import Path
from typing import Any

import numpy as np
from scipy.linalg import cho_factor

from jinwu.statistics.count_profile import _PreparedObservation, _canonical_background_likelihood
from jinwu.utils.provenance import jsonable as _json_safe, sha256_file

from .prepared import UpperLimitObservation


def _prepare_counts(
    observation: UpperLimitObservation,
    template: np.ndarray,
    *,
    likelihood: str,
    fractional_systematic: float | None,
    warnings_list: list[str],
    allow_zero_template: bool = False,
) -> _PreparedObservation:
    """Attach validated source and background data to the first folded template."""
    likelihood_name = _canonical_background_likelihood(likelihood)
    source = _one_dimensional_array(observation.source_counts, "source_counts", nonnegative=True)
    field = "unit_source_counts" if observation.unit_source_counts is not None else "model expected counts"
    template = _one_dimensional_array(template, field, nonnegative=True)
    if template.shape != source.shape:
        raise ValueError(
            f"Observation {observation.name!r} source/template shape mismatch: "
            f"{source.shape} != {template.shape}"
        )
    if not allow_zero_template and not np.any(template > 0):
        raise ValueError(f"Observation {observation.name!r} has a zero source template")

    background_counts = None
    alpha = None
    background_model = None
    background_sigma = None
    background_covariance = None
    background_cholesky = None
    background_covariance_condition = None

    if likelihood_name == "poisson_onoff":
        if observation.background_counts is None or observation.alpha is None:
            raise ValueError(
                f"Observation {observation.name!r} requires background_counts and alpha"
            )
        background_counts = _one_dimensional_array(
            observation.background_counts,
            "background_counts",
            nonnegative=True,
        )
        if background_counts.shape != source.shape:
            raise ValueError(f"Observation {observation.name!r} ON/OFF shape mismatch")
        alpha = np.broadcast_to(np.asarray(observation.alpha, dtype=float), source.shape).copy()
        if np.any(~np.isfinite(alpha)) or np.any(alpha <= 0):
            raise ValueError(f"Observation {observation.name!r} alpha must be finite and positive")
        if fractional_systematic not in (None, 0.0):
            raise NotImplementedError(
                "A fractional ON/OFF background systematic requires an explicit nuisance "
                "model and is not silently approximated."
            )
    else:
        if observation.background_model is None:
            raise ValueError(f"Observation {observation.name!r} requires background_model")
        background_model = _one_dimensional_array(
            observation.background_model,
            "background_model",
            nonnegative=(likelihood_name == "known_background"),
        )
        if background_model.shape != source.shape:
            raise ValueError(f"Observation {observation.name!r} background shape mismatch")

        if likelihood_name == "gaussian_model":
            (background_sigma, background_covariance, background_cholesky,
             background_covariance_condition) = _gaussian_uncertainty(
                observation, background_model, fractional_systematic, warnings_list,
            )

    exposure = None if observation.exposure_s is None else float(observation.exposure_s)
    if exposure is not None and (not math.isfinite(exposure) or exposure <= 0):
        raise ValueError(f"Observation {observation.name!r} exposure_s must be positive")
    return _PreparedObservation(
        name=str(observation.name),
        source_counts=source,
        unit_source_counts=template,
        background_counts=background_counts,
        alpha=alpha,
        background_model=background_model,
        background_sigma=background_sigma,
        background_covariance=background_covariance,
        background_cholesky=background_cholesky,
        background_covariance_condition=background_covariance_condition,
        exposure_s=exposure,
        response_path=_optional_path(observation.response_path),
        arf_path=_optional_path(observation.arf_path),
        metadata=dict(observation.metadata),
    )


def _gaussian_uncertainty(observation, measured, fractional, warnings_list):
    """Apply systematic uncertainty once, then validate and factor the covariance."""
    if fractional is not None and not 0 <= fractional < math.inf:
        raise ValueError("Fractional background uncertainty must be finite and nonnegative")
    extra = None if not fractional else (float(fractional) * measured)**2
    if observation.background_covariance is None:
        if observation.background_sigma is None:
            raise ValueError(
                f"Observation {observation.name!r} requires background_sigma or background_covariance"
            )
        sigma = _one_dimensional_array(observation.background_sigma, "background_sigma", positive=True)
        if sigma.shape != measured.shape:
            raise ValueError(f"Observation {observation.name!r} background sigma shape mismatch")
        if extra is not None:
            sigma = np.sqrt(sigma**2 + extra)
        return sigma, None, None, None

    covariance = np.array(observation.background_covariance, dtype=float, copy=True)
    if covariance.shape != (measured.size, measured.size):
        raise ValueError(f"Observation {observation.name!r} covariance shape mismatch")
    if not np.all(np.isfinite(covariance)) or not np.allclose(
        covariance, covariance.T, rtol=1e-10, atol=1e-12,
    ):
        raise ValueError("background_covariance must be finite and symmetric")
    eigenvalues = np.linalg.eigvalsh(covariance)
    if eigenvalues[0] <= 0:
        raise ValueError("background_covariance must be positive definite")
    if extra is not None:
        covariance[np.diag_indices_from(covariance)] += extra
        eigenvalues = np.linalg.eigvalsh(covariance)
        if not np.all(np.isfinite(eigenvalues)) or eigenvalues[0] <= 0:
            raise ValueError("background_covariance must remain positive definite after systematics")
    condition = float(eigenvalues[-1] / eigenvalues[0])
    if condition > 1e12:
        raise ValueError(
            f"Observation {observation.name!r} background covariance is numerically singular "
            f"(condition number {condition:.3e} > 1e12)"
        )
    if condition > 1e8:
        warnings_list.append(
            f"Observation {observation.name!r} background covariance is ill-conditioned "
            f"(condition number {condition:.3e}) and results may be numerically sensitive."
        )
    try:
        cholesky = cho_factor(covariance, lower=True, check_finite=False)
    except np.linalg.LinAlgError as exc:
        raise ValueError("background_covariance Cholesky factorization failed") from exc
    # A diagonal measurement admits the exact scalar profile. Keep the
    # original covariance for reporting and simulations in either case.
    sigma = np.sqrt(np.diag(covariance)) if np.count_nonzero(covariance) == measured.size else None
    return sigma, covariance, cholesky, condition


def _validate_interval(interval: tuple[float, float]) -> tuple[float, float]:
    start, stop = (float(value) for value in interval)
    if not (math.isfinite(start) and math.isfinite(stop) and stop > start):
        raise ValueError("interval must contain finite values with stop > start")
    return start, stop


def _one_dimensional_array(
    values: Any,
    name: str,
    *,
    nonnegative: bool = False,
    positive: bool = False,
) -> np.ndarray:
    array = np.asarray(values, dtype=float)
    if array.ndim != 1 or array.size == 0:
        raise ValueError(f"{name} must be a non-empty one-dimensional array")
    if np.any(~np.isfinite(array)):
        raise ValueError(f"{name} must contain only finite values")
    if nonnegative and np.any(array < 0):
        raise ValueError(f"{name} must be non-negative")
    if positive and np.any(array <= 0):
        raise ValueError(f"{name} must be positive")
    return array.copy()


def _optional_path(value: str | Path | None) -> str | None:
    return None if value is None else str(Path(value).expanduser())


def _observation_summary(observation: _PreparedObservation, *, fixed_shape=True) -> dict[str, Any]:
    result = {
        "name": observation.name,
        "channels": int(observation.source_counts.size),
        "source_counts": float(np.sum(observation.source_counts)),
        "background_counts": (
            None
            if observation.background_counts is None
            else float(np.sum(observation.background_counts))
        ),
        "background_model_counts": (
            None
            if observation.background_model is None
            else float(np.sum(observation.background_model))
        ),
        "background_covariance_condition": observation.background_covariance_condition,
        "alpha_min": None if observation.alpha is None else float(np.min(observation.alpha)),
        "alpha_max": None if observation.alpha is None else float(np.max(observation.alpha)),
        "exposure_s": observation.exposure_s,
        "response": _path_provenance(observation.response_path),
        "arf": _path_provenance(observation.arf_path),
        "metadata": _json_safe(dict(observation.metadata)),
    }
    if fixed_shape:
        result["unit_source_counts"] = float(np.sum(observation.unit_source_counts))
    else:
        # A channel redistribution can leave all the reported totals intact.
        result["input_sha256"] = {
            key: sha256(np.ascontiguousarray(array, dtype="<f8")).hexdigest()
            for key in ("source_counts", "background_counts", "alpha", "background_model",
                        "background_sigma", "background_covariance")
            if (array := getattr(observation, key)) is not None
        }
    return result


def _path_provenance(value: str | None) -> dict[str, Any] | None:
    if value is None:
        return None
    path = Path(value)
    result: dict[str, Any] = {"path": str(path), "exists": path.exists()}
    if path.is_file():
        result["sha256"] = sha256_file(path)
        result["size"] = path.stat().st_size
    return result
