"""Validate GBM PHA, background covariance and response data for count-space fitting."""

from __future__ import annotations

import logging
import math
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from jinwu.instruments.config import GBM
from jinwu.ogip.channels import ChannelRule, energy_channel_mask

from .response_selection import _gbm_response_matrices

logger = logging.getLogger(__name__)


def _find_ogip_table(
    hdul: Any,
    *,
    required_columns: set[str],
    preferred_names: Sequence[str] = (),
) -> Any:
    """Find an OGIP table by columns instead of relying on extension order."""
    preferred = {str(name).upper() for name in preferred_names}
    fallback = None
    for hdu in hdul:
        data = getattr(hdu, "data", None)
        names = {
            str(name).upper(): name
            for name in (getattr(data, "names", None) or ())
        }
        if not required_columns.issubset(names):
            continue
        if str(getattr(hdu, "name", "")).upper() in preferred:
            return hdu
        if fallback is None:
            fallback = hdu
    if fallback is None:
        joined = ", ".join(sorted(required_columns))
        raise ValueError(f"OGIP product lacks a table with columns: {joined}")
    return fallback


def _find_ogip_ebounds(hdul: Any) -> Any:
    """Find an EBOUNDS table by name, with a column-based compatibility fallback."""
    fallback = None
    for hdu in hdul:
        data = getattr(hdu, "data", None)
        names = {
            str(name).upper(): name
            for name in (getattr(data, "names", None) or ())
        }
        if {"E_MIN", "E_MAX"}.issubset(names):
            if str(getattr(hdu, "name", "")).upper() == "EBOUNDS":
                return hdu
            if fallback is None:
                fallback = hdu
    if fallback is None:
        raise ValueError("OGIP product lacks an EBOUNDS table")
    return fallback


def _ogip_exposure(hdu: Any, hdul: Any) -> float:
    """Read and validate an OGIP exposure, falling back to PRIMARY cards."""
    value = hdu.header.get("EXPOSURE")
    if value is None and len(hdul):
        value = hdul[0].header.get("EXPOSURE")
    try:
        exposure = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError("OGIP product lacks a finite positive EXPOSURE") from exc
    if not math.isfinite(exposure) or exposure <= 0:
        raise ValueError("OGIP product EXPOSURE must be finite and positive")
    return exposure


def read_ogip_products(
    pha_path: str | Path, bak_path: str | Path, rsp_path: str | Path, *,
    energy_range_keV: tuple[float, float] | None = None,
    channel_rule: ChannelRule = GBM.default_spectrum.channel_rule,
) -> dict[str, Any]:
    """Read one PHA/BAK pair aligned to the response channel grid.

    GDT writes the PHA with every detector channel plus ``QUALITY`` flags for
    the out-of-band channels, while the BAK carries only the in-band channels;
    the official RSP keeps the full detector grid.  The returned arrays are
    restricted to the in-band channels and ``channel_mask`` marks those same
    channels on the response grid so folded templates align. An optional
    energy range further restricts good channels, including the BAK covariance.
    """
    from astropy.io import fits

    pha_path = Path(pha_path)
    bak_path = Path(bak_path)
    rsp_path = Path(rsp_path)
    with fits.open(pha_path, memmap=False) as hdul:
        pha = _find_ogip_table(
            hdul,
            required_columns={"COUNTS", "QUALITY"},
            preferred_names=("SPECTRUM", "PHA"),
        )
        exposure = _ogip_exposure(pha, hdul)
        names = {str(name).upper(): name for name in (pha.data.names or ())}
        quality = np.asarray(pha.data[names["QUALITY"]], dtype=int)
        counts = np.asarray(pha.data[names["COUNTS"]], dtype=float)
        if quality.shape != counts.shape:
            raise ValueError("PHA QUALITY and COUNTS must have the same shape")
        if np.any(~np.isfinite(counts)) or np.any(counts < 0):
            raise ValueError("PHA COUNTS must be finite and non-negative")
        ebounds = _find_ogip_ebounds(hdul)
        e_names = {str(name).upper(): name for name in (ebounds.data.names or ())}
        p_lo = np.asarray(ebounds.data[e_names["E_MIN"]])
        p_hi = np.asarray(ebounds.data[e_names["E_MAX"]])
        if p_lo.shape != counts.shape or p_hi.shape != counts.shape:
            raise ValueError("PHA EBOUNDS and COUNTS must have the same shape")
    in_band = quality == 0
    if not np.any(in_band):
        raise ValueError("PHA has no quality==0 in-band channels")
    with fits.open(bak_path, memmap=False) as hdul:
        bak = _find_ogip_table(
            hdul,
            required_columns={"COUNTS", "STAT_ERR"},
            preferred_names=("SPECTRUM", "BACKGROUND", "BAK"),
        )
        bak_exposure = _ogip_exposure(bak, hdul)
        bak_names = {str(name).upper(): name for name in (bak.data.names or ())}
        bak_counts = np.asarray(bak.data[bak_names["COUNTS"]], dtype=float)
        bak_stat = np.asarray(bak.data[bak_names["STAT_ERR"]], dtype=float)
        if bak_counts.shape != bak_stat.shape:
            raise ValueError("BAK COUNTS and STAT_ERR must have the same shape")
        if (
            np.any(~np.isfinite(bak_counts))
            or np.any(bak_counts < 0)
            or np.any(~np.isfinite(bak_stat))
            or np.any(bak_stat < 0)
        ):
            raise ValueError("BAK COUNTS/STAT_ERR must be finite and non-negative")
        bak_sys = (
            np.asarray(bak.data[bak_names["SYS_ERR"]], dtype=float)
            if "SYS_ERR" in bak_names
            else None
        )
        ebounds = _find_ogip_ebounds(hdul)
        e_names = {str(name).upper(): name for name in (ebounds.data.names or ())}
        b_lo = np.asarray(ebounds.data[e_names["E_MIN"]], dtype=float)
        b_hi = np.asarray(ebounds.data[e_names["E_MAX"]], dtype=float)
        if b_lo.shape != bak_counts.shape or b_hi.shape != bak_counts.shape:
            raise ValueError("BAK EBOUNDS and COUNTS must have the same shape")
        background_covariance = _background_covariance_from_hdul(hdul, bak_counts.size)
    # The BAK must represent the source interval itself.  Do not rescale its
    # integrated counts to the PHA exposure: doing so hides boundary/GTI
    # mistakes and changes the fitted background normalization.  The exact
    # interval helper above writes the actual integrated exposure; grossly
    # inconsistent products are rejected below.
    exposure_ratio = bak_exposure / exposure
    if bak_exposure <= 0 or not 0.95 <= exposure_ratio <= 1.05:
        raise ValueError(f"BAK exposure {bak_exposure} grossly inconsistent with PHA {exposure}")
    # FIX(C4): relax tolerance to match float32 precision of FITS EBOUNDS
    # (consistent with PHA-RSP alignment which uses atol=0.01)
    if bak_counts.size != int(in_band.sum()) or not (
        np.allclose(b_lo, p_lo[in_band], rtol=1e-4, atol=0.01)
        and np.allclose(b_hi, p_hi[in_band], rtol=1e-4, atol=0.01)
    ):
        raise ValueError("BAK energy grid does not match the PHA in-band channels")
    if energy_range_keV is not None:
        # The BAK is indexed by the good PHA channels, not by detector channel.
        keep = energy_channel_mask(p_lo[in_band], p_hi[in_band], energy_range_keV, rule=channel_rule)
        if not keep.any():
            raise ValueError("No usable GBM channels in the configured energy range")
        in_band[in_band] = keep
        bak_counts, bak_stat = bak_counts[keep], bak_stat[keep]
        if bak_sys is not None:
            bak_sys = bak_sys[keep]
        if background_covariance is not None:
            background_covariance = background_covariance[np.ix_(keep, keep)]
    # FIX(M5): validate response matrix before returning
    with fits.open(rsp_path, memmap=False) as hdul:
        if len(_gbm_response_matrices(hdul)) > 1:
            raise ValueError(
                f"{rsp_path} contains multiple response matrices; select one with single_response()"
            )
        rsp_ebounds = _find_ogip_ebounds(hdul)
        e_names = {str(name).upper(): name for name in (rsp_ebounds.data.names or ())}
        r_lo = np.asarray(rsp_ebounds.data[e_names["E_MIN"]], dtype=float)
        r_hi = np.asarray(rsp_ebounds.data[e_names["E_MAX"]], dtype=float)
        if r_lo.shape != r_hi.shape or r_lo.ndim != 1 or r_lo.size == 0:
            raise ValueError("RSP EBOUNDS have invalid shape")
        if np.any(~np.isfinite(r_lo)) or np.any(~np.isfinite(r_hi)) or np.any(r_hi <= r_lo):
            raise ValueError("RSP EBOUNDS must be finite increasing intervals")
        detchans = int(rsp_ebounds.header.get("DETCHANS", r_lo.size))
        if detchans != r_lo.size:
            raise ValueError(
                f"RSP DETCHANS={detchans} does not match EBOUNDS channels={r_lo.size}"
            )
        matrix_hdu = _find_ogip_table(
            hdul,
            required_columns={"MATRIX"},
            preferred_names=("MATRIX", "SPECRESP MATRIX", "SPECRESP"),
        )
        matrix_names = {
            str(name).upper(): name for name in (matrix_hdu.data.names or ())
        }
        # Sparse OGIP rows must be expanded onto the EBOUNDS grid. Keep
        # the direct dense path for legacy inputs without group descriptors.
        sparse_groups = {"N_GRP", "F_CHAN", "N_CHAN"}.issubset(matrix_names) and any(
            int(groups) != 1
            or not np.array_equal(np.atleast_1d(channels)[:1], [detchans])
            for groups, channels in zip(
                matrix_hdu.data[matrix_names["N_GRP"]],
                matrix_hdu.data[matrix_names["N_CHAN"]],
                strict=True,
            )
        )
        if sparse_groups:
            from jinwu.io import read_rsp

            rsp_matrix = read_rsp(rsp_path).dense_matrix
        else:
            raw_matrix = matrix_hdu.data[matrix_names["MATRIX"]]
            # Variable-length FITS arrays come back as object arrays of rows.
            try:
                rsp_matrix = np.asarray(raw_matrix, dtype=float)
            except (TypeError, ValueError):
                rsp_matrix = np.asarray(
                    [np.asarray(row, dtype=float) for row in raw_matrix],
                    dtype=float,
                )
        if (
            rsp_matrix.ndim != 2
            or not np.all(np.isfinite(rsp_matrix))
            or np.any(rsp_matrix < 0)
        ):
            raise ValueError(
                "RSP MATRIX must be a finite non-negative two-dimensional array"
            )
        # RMF MATRIX rows are incident-photon energy bins (ENERG_LO/HI),
        # whereas EBOUNDS rows are detector channels.  They are normally
        # different lengths (for example 140 photon bins and 128 GBM
        # channels), so compare the matrix rows with its own energy grid.
        matrix_energy_rows = None
        if {"ENERG_LO", "ENERG_HI"}.issubset(matrix_names):
            matrix_energy_rows = np.asarray(
                matrix_hdu.data[matrix_names["ENERG_LO"]], dtype=float
            )
            matrix_energy_hi = np.asarray(
                matrix_hdu.data[matrix_names["ENERG_HI"]], dtype=float
            )
            if (
                matrix_energy_rows.ndim != 1
                or matrix_energy_hi.shape != matrix_energy_rows.shape
                or np.any(~np.isfinite(matrix_energy_rows))
                or np.any(~np.isfinite(matrix_energy_hi))
                or np.any(matrix_energy_hi <= matrix_energy_rows)
            ):
                raise ValueError("RSP MATRIX ENERG_LO/ENERG_HI grid is invalid")
        if matrix_energy_rows is not None and rsp_matrix.shape[0] != matrix_energy_rows.size:
            raise ValueError(
                "RSP MATRIX rows do not match its photon-energy grid: "
                f"{rsp_matrix.shape[0]} != {matrix_energy_rows.size}"
            )
        if rsp_matrix.shape[1] != detchans:
            raise ValueError(
                "RSP MATRIX detector-channel columns do not match DETCHANS: "
                f"{rsp_matrix.shape[1]} != {detchans}"
            )
        row_sums = rsp_matrix.sum(axis=1)
        if np.any(row_sums == 0):
            n_zero = int(np.sum(row_sums == 0))
            logger.warning("RSP has %d zero-response channels", n_zero)
    mask = np.zeros(detchans, dtype=bool)
    if p_lo.size == r_lo.size and np.allclose(p_lo, r_lo, atol=0.01) and np.allclose(p_hi, r_hi, atol=0.01):
        # Same channel grid up to CSPEC float32 rounding: map by index.
        mask[in_band] = True
    else:
        # FIX(M1): relax per-channel matching — if approximate grid match succeeds,
        # log warning instead of error for ambiguous (multi-hit) channels
        for lo, hi in zip(p_lo[in_band], p_hi[in_band]):
            hits = np.where((r_lo < hi) & (r_hi > lo))[0]
            if hits.size == 1:
                mask[hits[0]] = True
            elif hits.size > 1:
                # Multiple overlapping channels: pick the one with best energy overlap
                overlaps = np.minimum(hi, r_hi[hits]) - np.maximum(lo, r_lo[hits])
                best = hits[int(np.argmax(overlaps))]
                logger.warning(
                    "PHA channel %.1f-%.1f keV matches %d RSP channels; picking best overlap (channel %d)",
                    lo, hi, hits.size, best,
                )
                mask[best] = True
            else:
                raise ValueError(f"response channel for PHA bounds {lo}-{hi} keV not found")
    background_model = bak_counts
    background_sigma = bak_stat
    if background_covariance is None:
        if np.any(background_sigma <= 0):
            background_sigma = np.sqrt(np.clip(background_model, 0.0, None))
            # A zero-count background channel has no Gaussian variance.  Keep
            # a finite floor for the profile engine while recording that this
            # is a fallback, not a measured covariance.
            background_sigma = np.maximum(background_sigma, 1e-12)
            sigma_note = "background_sigma=sqrt(model_counts)"
        else:
            sigma_note = "background_sigma=bak_stat_err_propagated"
        # Keep the ordinary OGIP STAT_ERR path diagonal/analytic.  Building a
        # dense diagonal matrix here needlessly sends every real GBM spectrum
        # through the much slower correlated-background optimizer and can hit
        # its function-evaluation limit for 128 channels.  A full covariance
        # is reserved for a genuinely supplied COVARIANCE extension below.
        covariance = None
    else:
        covariance = background_covariance
        background_sigma = np.sqrt(np.maximum(np.diag(covariance), 0.0))
        background_sigma = np.maximum(background_sigma, 1e-12)
        sigma_note = "background_covariance=BAK covariance extension"
    if bak_sys is not None and background_covariance is None:
        if bak_sys.shape != background_model.shape or np.any(~np.isfinite(bak_sys)) or np.any(bak_sys < 0):
            raise ValueError("BAK SYS_ERR is invalid")
        # Keep the reported per-channel scale synchronized with the final
        # diagonal variance without materializing a dense matrix or passing
        # SYS_ERR a second time downstream.
        background_sigma = np.sqrt(
            np.maximum(background_sigma**2 + (np.abs(background_model) * bak_sys) ** 2, 0.0)
        )
    elif bak_sys is not None:
        # A full COVARIANCE extension is already the supplied Gaussian
        # nuisance covariance.  Adding BAK.SYS_ERR on top would double count
        # a systematics term when the writer has folded it into that matrix.
        if bak_sys.shape != background_model.shape or np.any(~np.isfinite(bak_sys)) or np.any(bak_sys < 0):
            raise ValueError("BAK SYS_ERR is invalid")
    return {
        "counts": counts[in_band],
        "background_model": background_model,
        "background_sigma": background_sigma,
        "background_covariance": covariance,
        "exposure_s": exposure,
        "background_exposure_s": bak_exposure,
        "channel_mask": mask,
        "sigma_note": sigma_note,
        "background_error_source": (
            "BAK.STAT_ERR"
            if bak_sys is None
            else "BAK covariance extension (BAK.SYS_ERR not added)"
            if background_covariance is not None
            else "BAK.STAT_ERR+BAK.SYS_ERR"
        ),
        "background_covariance_source": (
            "BAK covariance extension"
            if background_covariance is not None
            else "BAK.STAT_ERR diagonal"
        ),
        "systematic_error_applied": bool(
            bak_sys is not None and background_covariance is None
        ),
        "systematic_error_ignored_with_covariance": bool(
            bak_sys is not None and background_covariance is not None
        ),
    }


def _background_covariance_from_hdul(hdul: Any, channels: int) -> np.ndarray | None:
    """Read an optional channel covariance matrix from a BAK FITS file.

    OGIP background files usually carry only ``STAT_ERR``.  Some calibrated
    products additionally provide a ``COVARIANCE``/``COVAR`` extension or a
    matrix-valued table column.  When present it replaces the diagonal
    approximation; callers must not add ``STAT_ERR`` again.
    """
    candidates: list[np.ndarray] = []
    extension_names = {"COVARIANCE", "COVAR", "COV_MATRIX", "BACKGROUND_COVARIANCE"}
    for hdu in hdul:
        data = getattr(hdu, "data", None)
        if data is None:
            continue
        extname = str(getattr(hdu, "name", "")).upper()
        names = {str(name).upper(): name for name in (getattr(data, "names", None) or ())}
        for key in ("COVARIANCE", "COVAR", "COV_MATRIX", "MATRIX"):
            actual = names.get(key)
            if actual is None:
                continue
            try:
                values = np.asarray(data[actual], dtype=float)
            except (TypeError, ValueError):
                continue
            if values.ndim == 2 and values.shape == (channels, channels):
                candidates.append(values)
            elif values.ndim == 1 and values.size == channels * channels:
                candidates.append(values.reshape(channels, channels))
        if extname in extension_names:
            try:
                values = np.asarray(data, dtype=float)
            except (TypeError, ValueError):
                values = np.asarray([], dtype=float)
            if values.ndim == 2 and values.shape == (channels, channels):
                candidates.append(values)
    if not candidates:
        return None
    covariance = np.asarray(candidates[0], dtype=float)
    if np.any(~np.isfinite(covariance)) or not np.allclose(
        covariance, covariance.T, rtol=1e-8, atol=1e-12
    ):
        raise ValueError("BAK covariance must be finite and symmetric")
    try:
        np.linalg.cholesky(covariance)
    except np.linalg.LinAlgError as exc:
        raise ValueError("BAK covariance must be positive definite") from exc
    return covariance
