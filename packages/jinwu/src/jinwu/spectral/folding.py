"""Numerical integration and channel selection for native OGIP response folding."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Literal

import astropy.units as u
import numpy as np

from jinwu.utils._units import _values
from .parameters import _validate_energy_band
from .prepared import UpperLimitObservation


# 方法：OGIP 响应折叠：单位振幅光子谱经 ARF(有效面积) x RMF(重分布矩阵) 得到每道期望计数，
#       每 RMF 能量 bin 内做 Gauss-Legendre 数值积分；
#       关键式：C_i = sum_j R_ij * A_eff(E_j) * f_ph(E_j) * dE_j * T_exposure
# 参考：OGIP Calibration Memo CAL/GEN/92-002, George & Arnaud et al., 1992,
#       "The Calibration Requirements for Spectral Analysis (Definition of RMF and ARF file formats)"
@dataclass(frozen=True, slots=True, eq=False)
class PreparedResponse:
    """A response, exposure and channel selection ready for repeated folds.

    Construct with :func:`prepare_response`. The integration nodes in
    ``energy_keV`` span the entire incident grid, including energies outside
    the selected detector band. The last selection is in EBOUNDS order.
    """

    energy_keV: np.ndarray
    exposure_s: float
    channel_mask: np.ndarray
    _matrix: np.ndarray
    _half_widths: np.ndarray
    _weights: np.ndarray
    _area: np.ndarray | float
    _grouped: bool

    def fold(self, photon_model: Callable[[np.ndarray], Any]) -> np.ndarray:
        """Integrate a photon density and return expected counts in the selected channels.

        The callable receives a flat array in keV. It returns one value per
        node, either a Quantity or numbers in photons cm^-2 s^-1 keV^-1.
        """
        density = _photon_density_values(photon_model(self.energy_keV))
        if density.size != self.energy_keV.size:
            raise ValueError("Photon model must return one density per integration node")
        density = density.reshape(self._half_widths.size, self._weights.size)
        incident_counts = (
            self._half_widths
            * np.sum(self._weights[None, :] * density * self._area, axis=1)
            * self.exposure_s
        )
        counts = incident_counts @ self._matrix
        return counts if self._grouped else counts[self.channel_mask]


def prepare_response(
    observation: UpperLimitObservation,
    *,
    energy_band,
    matrix_includes_area: bool = False,
    quadrature_order: int = 8,
    arf_mode: Literal["bin", "interpolate"] = "bin",
    transmission: Callable | None = None,
    bin_transmission: Callable | None = None,
) -> PreparedResponse:
    """Read a single response once and prepare Gauss-Legendre quadrature.

    Supply an observation with positive live exposure in seconds and RMF
    plus ARF paths, or a single full RSP with ``matrix_includes_area=True``.
    Select overlapping EBOUNDS channels with a band in keV (or Quantity).
    An explicit ``observation.metadata["channel_mask"]`` takes precedence.
    In bin mode use the matching ARF row per RMF bin. The legacy
    interpolate mode linearly interpolates between ARF bin centers. An
    optional transmission(energy_keV) or bin_transmission(lo_keV, hi_keV)
    gives one unitless factor in [0, 1] per node or per incident bin,
    respectively. A constant scalar is also accepted.
    The result is local to the caller. Rebuild after changing any of these
    inputs. Multiple MATRIX extensions require a prior response selection.
    """
    energy_band = _validate_energy_band(_values(energy_band, u.keV, "energy_band"))
    if observation.response_path is None:
        raise ValueError("Native response folding requires observation.response_path")
    response = _read_matrix(observation.response_path, matrix_includes_area)
    return _prepare_response(
        observation, response, energy_band, matrix_includes_area, quadrature_order,
        arf_mode=arf_mode, transmission=transmission, bin_transmission=bin_transmission,
    )


def _read_matrix(path, matrix_includes_area):
    """Read one matrix, converting native FITS units before channel selection."""
    from jinwu.io import read_rmf
    from jinwu.io.fits import _column_keyword, _column_unit_scale, _matrix_area_scale

    # Legacy RSPs can lack HDUCLAS3 and area units. Keep the explicit
    # matrix_includes_area convention for those files.
    response = read_rmf(path)
    area = _matrix_area_scale(response.header)
    if area is not None and not matrix_includes_area:
        raise ValueError("A full response already contains effective area")
    if matrix_includes_area and str(response.header.get("HDUCLAS3", "")).strip().upper() == "REDIST":
        raise ValueError("A redistribution matrix requires a separate ARF")
    if area not in (None, 1.0):
        response.matrix = response.matrix * area
    response.energ_lo *= _column_unit_scale(response.header, "ENERG_LO", u.keV)
    response.energ_hi *= _column_unit_scale(response.header, "ENERG_HI", u.keV)
    if response.e_min is not None:
        bounds = next(h.header for h in response.headers_dump.extensions if h.name.upper() == "EBOUNDS")
        for column in ("E_MIN", "E_MAX"):
            edges = getattr(response, column.lower()) * _column_unit_scale(bounds, column, u.keV)
            # Match grouping at exact FITS float32 channel edges.
            if str(_column_keyword(bounds, column, "TFORM")).endswith("E"):
                edges = edges.astype(np.float32)
            setattr(response, column.lower(), edges)
    return response


def _prepare_response(
    observation, response, energy_band, matrix_includes_area, quadrature_order, *,
    arf_mode, transmission=None, bin_transmission=None, group_starts=None,
):
    if transmission is not None and bin_transmission is not None:
        raise ValueError("Choose either transmission or bin_transmission")
    if arf_mode not in {"interpolate", "bin"}:
        raise ValueError("arf_mode must be bin or interpolate")
    if observation.exposure_s is None or not 0 < float(observation.exposure_s) < np.inf:
        raise ValueError("Native response folding requires a positive exposure_s")
    if not isinstance(quadrature_order, (int, np.integer)) or quadrature_order < 2:
        raise ValueError("quadrature_order must be at least 2")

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
        or np.any(energ_lo < 0)
        or np.any(energ_hi <= energ_lo)
    ):
        raise ValueError("RMF contains an invalid energy grid or response matrix")
    if matrix.shape[0] != energ_lo.size:
        raise ValueError("RMF energy grid and MATRIX row count do not match")

    nodes, weights = np.polynomial.legendre.leggauss(int(quadrature_order))
    centers = 0.5 * (energ_lo + energ_hi)
    half_widths = 0.5 * (energ_hi - energ_lo)
    energies = centers[:, None] + half_widths[:, None] * nodes[None, :]
    effective_area = 1.0 if matrix_includes_area else _effective_area(
        observation.arf_path, energies, energ_lo, energ_hi, arf_mode,
    )
    if transmission is not None or bin_transmission is not None:
        if transmission is not None:
            raw, size = transmission(energies.ravel()), energies.size
        else:
            raw, size = bin_transmission(energ_lo, energ_hi), energ_lo.size
        fraction = _values(raw, u.one, "transmission")
        if fraction.shape not in ((), (size,)) or np.any((fraction < 0) | (fraction > 1)):
            raise ValueError("Expected a scalar or one transmission in [0, 1] per node or bin")
        if fraction.ndim:
            fraction = fraction.reshape(energ_lo.size, -1)
        effective_area = effective_area * fraction
    mask = _channel_mask(matrix.shape[1], response.e_min, response.e_max, energy_band, observation)
    if not np.any(mask):
        raise ValueError("No selected response channels")
    if group_starts is not None:
        # Summation over selected channels commutes with the linear fold.
        # Project once, leaving every incident energy row in place.
        matrix = np.add.reduceat(matrix[:, mask], group_starts, axis=1)
    energies.setflags(write=False)
    mask.setflags(write=False)
    return PreparedResponse(
        energies.reshape(-1), float(observation.exposure_s), mask,
        matrix, half_widths, weights, effective_area, group_starts is not None,
    )


def _effective_area(arf_path, energies, energ_lo, energ_hi, mode):
    from jinwu.io import read_arf
    from jinwu.io.fits import _column_unit_scale

    if arf_path is None:
        raise ValueError("RMF folding requires arf_path unless matrix_includes_area=True")
    arf = read_arf(arf_path)
    lo = arf.energ_lo * _column_unit_scale(arf.header, "ENERG_LO", u.keV)
    hi = arf.energ_hi * _column_unit_scale(arf.header, "ENERG_HI", u.keV)
    values = arf.specresp * _column_unit_scale(arf.header, "SPECRESP", u.cm**2)
    if mode == "bin":
        from jinwu.ogip.validation import validate_arf_grid
        validate_arf_grid(energ_lo, energ_hi, lo, hi, values)
        return values[:, None]
    centers = 0.5 * (lo + hi)
    if (
        centers.ndim != 1 or not centers.size or values.shape != centers.shape
        or np.any(~np.isfinite(centers)) or np.any(np.diff(centers) <= 0)
        or np.any(hi <= lo) or np.any(~np.isfinite(values)) or np.any(values < 0)
    ):
        raise ValueError("ARF contains an invalid energy grid or effective area")
    area = np.interp(energies, centers, values)
    return np.where((energies >= lo.min()) & (energies <= hi.max()), area, 0.0)


def _select_template_channels(
    values: np.ndarray,
    *,
    e_min: np.ndarray | None,
    e_max: np.ndarray | None,
    energy_band: tuple[float, float],
    observation: UpperLimitObservation,
) -> np.ndarray:
    counts = np.asarray(values, dtype=float)
    mask = _channel_mask(counts.size, e_min, e_max, energy_band, observation)
    return counts[mask]


def _channel_mask(size, e_min, e_max, energy_band, observation):
    explicit_mask = observation.metadata.get("channel_mask")
    if explicit_mask is not None:
        raw = np.asarray(explicit_mask)
        if (np.ma.is_masked(explicit_mask) or raw.dtype.kind not in "biuf"
                or not np.all(np.isin(raw, (0, 1)))):
            raise ValueError("channel_mask must be a boolean selection without missing values")
        mask = np.asarray(raw, dtype=bool)
        if mask.shape != (size,):
            raise ValueError("observation.metadata['channel_mask'] shape does not match response")
        return mask.copy()
    if e_min is None or e_max is None:
        raise ValueError(
            "Cannot apply energy_band because neither the predicted PHA nor the "
            "response provides EBOUNDS; provide observation.metadata['channel_mask']"
        )
    if e_min.shape != (size,) or e_max.shape != (size,):
        raise ValueError("Response EBOUNDS shape does not match predicted channel counts")
    from jinwu.ogip.channels import energy_channel_mask

    return energy_channel_mask(e_min, e_max, energy_band, rule="overlap")


def _photon_density_values(values: Any) -> np.ndarray:
    if np.ma.is_masked(values):
        raise ValueError("Photon model returned masked densities")
    if hasattr(values, "unit") and hasattr(values, "to_value"):
        array = np.asarray(
            values.to_value(u.photon / (u.cm**2 * u.s * u.keV)),
            dtype=float,
        )
    else:
        array = np.asarray(values, dtype=float)
    if np.any(~np.isfinite(array)) or np.any(array < 0):
        raise ValueError("Photon model must return finite, non-negative density")
    return array
