"""OGIP effective areas and response matrices."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar, Literal, Optional, overload

import numpy as np
from astropy import units as u

from .base import ArfBase, OgipMeta, ResponseMatrixBase, RmfBase
from .validation import OgipFitsBase, OgipResponseBase, ValidationReport

__all__ = ["ArfData", "RmfData", "RspData", "Rsp2Data"]


class ArfData(ArfBase):
    """Concrete ARF data class with local behavior implementation."""

    def validate(self) -> ValidationReport:  # type: ignore[override]
        # 委托基类（含 HDUCLAS/HDUVERS 检查），此处只补 ARF 专属列检查。
        rpt = OgipResponseBase.validate(self)
        colset = {c.upper() for c in self.columns}
        for c in ["ENERG_LO", "ENERG_HI", "SPECRESP"]:
            if c not in colset:
                rpt.add('ERROR', 'MISSING_COLUMN', f"ARF missing column {c}")
        rpt.ok = len(rpt.errors()) == 0
        return rpt

    def plot(
        self,
        ax: Optional[Any] = None,
        *,
        figsize: Optional[tuple[float, float]] = None,
        energy_unit: str = 'keV',
        yscale: str = 'linear',
        title: Optional[str] = None,
        **kwargs,
    ):
        import matplotlib.pyplot as _plt
        from jinwu.plotting.plotstyle import apply_style, fit_panel_aspect, resolve_layout, set_plot_title

        apply_style()
        mid_e = 0.5 * (np.asarray(self.energ_lo) + np.asarray(self.energ_hi))
        standalone = ax is None and not _plt.get_fignums()
        if ax is None:
            if not standalone:
                ax = _plt.gca()
            else:
                _, ax = _plt.subplots(**resolve_layout("single", figsize=figsize)["figure_kwargs"])
        assert ax is not None
        ax.plot(mid_e, self.specresp, **kwargs)
        ax.set_xlabel(f"Energy ({energy_unit})")
        ax.set_ylabel("Effective Area (cm$^2$)")
        ax.set_yscale(yscale)
        if title is None:
            title = Path(str(getattr(self, 'path', ''))).name or 'ARF'
        set_plot_title(ax, title)
        if standalone:
            fit_panel_aspect(ax, figsize=figsize)
        return ax

    def rebin(self, factor: int) -> 'ArfData':
        if factor <= 0:
            raise ValueError('factor must be > 0')
        from jinwu.ftools.ftrbnrmf import rebin_arf

        elo = np.asarray(self.energ_lo, dtype=float)
        ehi = np.asarray(self.energ_hi, dtype=float)
        area = np.asarray(self.specresp, dtype=float)
        n = elo.size
        groups = [(i, min(i + factor, n)) for i in range(0, n, factor)]
        new_elo = np.array([elo[s] for s, _ in groups], dtype=float)
        new_ehi = np.array([ehi[e - 1] for _, e in groups], dtype=float)
        new_area = rebin_arf(elo, ehi, area, new_elo, new_ehi)
        return ArfData(
            path=self.path,
            energ_lo=new_elo,
            energ_hi=new_ehi,
            specresp=new_area,
            columns=self.columns,
            header=self.header,
            meta=self.meta,
            headers_dump=self.headers_dump,
        )


def _rebuild_dense(response: ResponseMatrixBase) -> np.ndarray:
    """Expand sparse OGIP groups to rows in EBOUNDS channel order."""
    kind = response.kind.upper()
    if not response.matrix_loaded:
        raise ValueError(f"Rebuilding a dense {kind} requires read_matrix=True")
    n_e = response.energ_lo.size
    n_c = response.channel.size if response.channel is not None else response.det_chans
    groups = (response.n_grp, response.f_chan, response.n_chan)
    if kind == 'RMF' and response.matrix.ndim == 2 and not all(
        value is not None for value in (response.channel, response.e_min, response.e_max)
    ):
        return response.matrix
    if all(group is None for group in groups) or (kind == 'RMF' and any(group is None for group in groups)):
        matrix = response.matrix if kind == 'RMF' else np.asarray(response.matrix, dtype=float)
        if matrix.ndim != 2 or matrix.shape[0] != n_e or (n_c is not None and matrix.shape[1] != n_c):
            raise ValueError(f"{kind} dense MATRIX does not match the energy/channel grid")
        return matrix

    n_grp, f_chan, n_chan = groups
    if n_grp is None or f_chan is None or n_chan is None or n_c is None:
        raise ValueError(f"{kind} requires N_GRP, F_CHAN, N_CHAN and channel count to decode sparse MATRIX")
    if kind == 'RMF' and np.ndim(n_grp) == 0:
        n_grp = np.full(n_e, n_grp)
    if len(n_grp) != n_e or len(f_chan) != n_e or len(n_chan) != n_e or len(response.matrix) != n_e:
        raise ValueError(f"{kind} sparse MATRIX columns do not match the incident-energy grid")

    origin = getattr(response, 'f_chan_origin', None)
    if origin is None:
        if response.tlmin is not None:
            origin = response.tlmin
        elif response.channel is not None and response.channel.size:
            origin = int(response.channel[0])
        else:
            origin = 0

    out = np.zeros((n_e, n_c), dtype=float)
    for i, (ng, starts, widths, values) in enumerate(zip(n_grp, f_chan, n_chan, response.matrix)):
        if kind == 'RSP' and (not np.isfinite(ng) or ng != np.trunc(ng)):
            raise ValueError(f"{kind} invalid N_GRP at MATRIX row {i + 1}")
        size = int(ng)
        starts = np.atleast_1d(starts)
        widths = np.atleast_1d(widths)
        values = np.atleast_1d(np.asarray(values, dtype=float))
        if size < 0 or size > min(starts.size, widths.size):
            raise ValueError(f"{kind} invalid N_GRP at MATRIX row {i + 1}")
        cursor = 0
        previous_stop = 0
        for first, width in zip(starts[:size], widths[:size]):
            if kind == 'RSP' and (
                not np.isfinite(first) or not np.isfinite(width)
                or first != np.trunc(first) or width != np.trunc(width)
            ):
                raise ValueError(f"{kind} non-integer F_CHAN or N_CHAN at MATRIX row {i + 1}")
            start = int(first) - origin
            stop = start + int(width)
            if start < previous_stop or stop > n_c or stop <= start:
                raise ValueError(f"{kind} overlapping or invalid channel group at MATRIX row {i + 1}")
            end = cursor + int(width)
            if end > values.size:
                raise ValueError(f"{kind} MATRIX payload too short at row {i + 1}")
            out[i, start:stop] = values[cursor:end]
            cursor = end
            previous_stop = stop
        if np.any(values[cursor:] != 0):
            raise ValueError(f"{kind} unexpected values after the last MATRIX group at row {i + 1}")
    return out


class RmfData(RmfBase):
    """Concrete RMF data class with local behavior implementation."""

    def rebuild_dense(self) -> np.ndarray:
        return _rebuild_dense(self)

    def validate(self) -> ValidationReport:  # type: ignore[override]
        # 委托基类（含 HDUCLAS/HDUVERS 检查），此处只补 RMF 专属列与通道检查。
        rpt = OgipResponseBase.validate(self)
        if not self.matrix_loaded:
            rpt.add('ERROR', 'MATRIX_NOT_LOADED', 'Full RMF validation requires read_matrix=True.')
        colset = {c.upper() for c in self.columns}
        for c in ["ENERG_LO", "ENERG_HI", "MATRIX"]:
            if c not in colset:
                rpt.add('ERROR', 'MISSING_COLUMN', f"RMF missing column {c}")
        if self.channel is not None:
            for c in ["CHANNEL", "E_MIN", "E_MAX"]:
                if c not in colset:
                    rpt.add('WARN', 'MISSING_COLUMN', f"EBOUNDS expected column {c}")
        # 通道一致性（对齐 HEASoft 6.37 heasp::rmf 读入校验）：
        # F_CHAN+N_CHAN 不得越过 TLMIN+DETCHANS 声明的通道范围；
        # 0 基/1 基索引约定混乱的畸形文件在旧工具里会被静默读入。
        origin = self.tlmin
        if origin is None or self.det_chans is None:
            rpt.add('WARN', 'MISSING_CHANNEL_CONVENTION',
                    'TLMIN/DETCHANS unavailable; F_CHAN range consistency not checked.')
        elif self.f_chan is not None and self.n_chan is not None:
            try:
                fc, nc = self.f_chan, self.n_chan
                if isinstance(fc, np.ndarray) and fc.dtype == object:
                    last_chans = [
                        int((np.asarray(f, dtype=int) + np.asarray(n, dtype=int)).max())
                        for f, n in zip(fc, nc) if np.size(f) > 0
                    ]
                    max_last = max(last_chans) if last_chans else None
                else:
                    f_arr = np.atleast_1d(np.asarray(fc, dtype=int))
                    n_arr = np.atleast_1d(np.asarray(nc, dtype=int))
                    max_last = int((f_arr + n_arr).max()) if f_arr.size else None
                if max_last is not None:
                    last_legal = int(origin) + int(self.det_chans)
                    if max_last > last_legal:
                        rpt.add('ERROR', 'INCONSISTENT_CHANNELS',
                                f"F_CHAN+N_CHAN reaches channel {max_last} but "
                                f"TLMIN={origin} with DETCHANS={self.det_chans} "
                                f"allows only up to {last_legal} (possible 0/1-based indexing mismatch).")
            except Exception:
                pass
        # DETCHANS 与 EBOUNDS 行数一致性（不一致多为拼装的畸形响应）
        if self.det_chans is not None and self.e_min is not None:
            if int(self.det_chans) != int(np.asarray(self.e_min).size):
                rpt.add('WARN', 'DETCHANS_MISMATCH',
                        f"DETCHANS={self.det_chans} differs from EBOUNDS rows "
                        f"({int(np.asarray(self.e_min).size)}).")
        rpt.ok = len(rpt.errors()) == 0
        return rpt

    @property
    def dense_matrix(self) -> np.ndarray:
        return self.rebuild_dense()

    def plot(
        self,
        ax: Optional[Any] = None,
        *,
        figsize: Optional[tuple[float, float]] = None,
        kind: str = 'matrix',
        row: int = 0,
        yscale: str = 'linear',
        cmap: Optional[str] = None,
        title: Optional[str] = None,
        **kwargs,
    ):
        import matplotlib.pyplot as _plt
        from jinwu.plotting.plotstyle import (
            apply_style, fit_panel_aspect, get_style, resolve_layout, set_plot_title,
        )

        apply_style()
        if cmap is None:
            cmap = get_style()["cmap"]
        standalone = ax is None and not _plt.get_fignums()
        if ax is None:
            if not standalone:
                ax = _plt.gca()
            else:
                _, ax = _plt.subplots(**resolve_layout("single", figsize=figsize)["figure_kwargs"])
        assert ax is not None
        if kind == 'matrix':
            dm = self.dense_matrix
            im = ax.imshow(dm, aspect='auto', origin='lower', cmap=cmap, **kwargs)
            ax.set_xlabel('Channel')
            ax.set_ylabel('Energy bin')
            if title is None:
                title = Path(str(getattr(self, 'path', ''))).name or 'RMF'
            set_plot_title(ax, title)
            ax.figure.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label='Prob.')
        else:
            dm = self.dense_matrix
            row = max(0, min(dm.shape[0] - 1, int(row)))
            ax.plot(dm[row], **kwargs)
            ax.set_xlabel('Channel')
            ax.set_ylabel('Probability')
            ax.set_yscale(yscale)
            if title is None:
                title = f"RMF row {row}"
            set_plot_title(ax, title)
        if standalone:
            fit_panel_aspect(ax, figsize=figsize)
        return ax

    def rebin(self, factor: int) -> 'RmfData':
        if factor <= 0:
            raise ValueError('factor must be > 0')
        dense = self.rebuild_dense()
        n_e, _ = dense.shape
        groups = [(i, min(i + factor, n_e)) for i in range(0, n_e, factor)]
        new_rows = []
        new_elo = []
        new_ehi = []
        for s, e in groups:
            new_rows.append(np.sum(dense[s:e, :], axis=0))
            new_elo.append(float(self.energ_lo[s]))
            new_ehi.append(float(self.energ_hi[e - 1]))
        new_matrix = np.vstack(new_rows)
        return RmfData(
            path=self.path,
            energ_lo=np.asarray(new_elo, dtype=float),
            energ_hi=np.asarray(new_ehi, dtype=float),
            n_grp=None,
            f_chan=None,
            n_chan=None,
            matrix=new_matrix,
            channel=self.channel,
            e_min=self.e_min,
            e_max=self.e_max,
            columns=self.columns,
            header=self.header,
            meta=self.meta,
            headers_dump=self.headers_dump,
        )


@dataclass(slots=True, eq=False)
class RspData(ResponseMatrixBase):
    """Area-inclusive response in cm² with incident and channel energies in keV."""

    kind: ClassVar[Literal['rsp']] = 'rsp'
    # GBM F_CHAN can start at 1 even when EBOUNDS labels start at 0.
    f_chan_origin: Optional[int] = None

    def _check_grid(self) -> None:
        channel, e_min, e_max = self.channel, self.e_min, self.e_max
        if channel is None or e_min is None or e_max is None:
            raise ValueError("RSP requires EBOUNDS")
        if (
            channel.ndim != 1 or not channel.size
            or (self.det_chans is not None and self.det_chans != channel.size)
            or np.any(~np.isfinite(channel)) or np.any(channel != np.trunc(channel))
            or np.any(np.diff(channel) != 1)
            or e_min.shape != channel.shape or e_max.shape != channel.shape
        ):
            raise ValueError("RSP EBOUNDS must match DETCHANS and have consecutive channel labels")
        for lo, hi in ((self.energ_lo, self.energ_hi), (e_min, e_max)):
            if (
                lo.ndim != 1 or hi.shape != lo.shape or not lo.size or np.any(lo < 0)
                or np.any(~np.isfinite(lo)) or np.any(~np.isfinite(hi)) or np.any(hi <= lo)
                or np.any(lo[1:] < hi[:-1] - 1e-8)
            ):
                raise ValueError("RSP energy bins must be finite, ordered and nonoverlapping")

    def rebuild_dense(self) -> np.ndarray:
        """Return the validated incident-energy × EBOUNDS matrix in cm²."""
        if not self.matrix_loaded:
            raise ValueError("Rebuilding a dense RSP requires read_matrix=True")
        self._check_grid()
        matrix = _rebuild_dense(self)
        if np.any(~np.isfinite(matrix)) or np.any(matrix < 0):
            raise ValueError("RSP effective-area matrix must be finite and nonnegative")
        return matrix

    @property
    def dense_matrix(self) -> np.ndarray:
        return self.rebuild_dense()

    def fold(self, photon_flux_per_bin: u.Quantity) -> u.Quantity:
        """Fold integrated incident-bin flux [ph cm⁻² s⁻¹] into channel rates [ct s⁻¹]."""
        if not isinstance(photon_flux_per_bin, u.Quantity):
            raise TypeError("photon_flux_per_bin must be an astropy Quantity")
        flux = np.asarray(photon_flux_per_bin.to_value(u.ph / u.cm**2 / u.s), dtype=float)
        if flux.shape != self.energ_lo.shape or flux.ndim != 1 or np.any(~np.isfinite(flux)):
            raise ValueError("Photon flux must be finite with one value per incident-energy bin")
        return (flux @ self.dense_matrix) * (u.ct / u.s)

    def validate(self) -> ValidationReport:
        """Check response metadata, grids, sparse layout and effective areas."""
        report = OgipResponseBase.validate(self)
        try:
            self.rebuild_dense()
        except (TypeError, ValueError) as exc:
            report.add('ERROR', 'INVALID_RSP', str(exc))
        report.ok = not report.errors()
        return report


@dataclass(slots=True, eq=False)
class Rsp2Data(OgipFitsBase):
    """Native time-ordered responses and their original FITS clock metadata."""

    kind: ClassVar[Literal['rsp2']] = 'rsp2'
    meta: OgipMeta

    responses: tuple[RspData, ...]
    tstart: np.ndarray
    tstop: np.ndarray

    def __post_init__(self) -> None:
        self.responses = tuple(self.responses)
        self.tstart = np.asarray(self.tstart, dtype=float)
        self.tstop = np.asarray(self.tstop, dtype=float)
        self._check_windows()

    def _check_windows(self) -> None:
        shape = (len(self.responses),)
        if (
            not self.responses or self.tstart.shape != shape or self.tstop.shape != shape
            or np.any(~np.isfinite(self.tstart)) or np.any(~np.isfinite(self.tstop))
            or np.any(self.tstop <= self.tstart)
            or np.any(self.tstart[1:] < self.tstart[:-1])
        ):
            raise ValueError("RSP2 requires finite, ordered TSTART/TSTOP for each matrix")
        first = self.responses[0]
        for response in self.responses:
            if any(
                not np.array_equal(getattr(first, key), getattr(response, key))
                for key in ('channel', 'e_min', 'e_max')
            ):
                raise ValueError("RSP2 matrices must share the same EBOUNDS")

    def __len__(self) -> int:
        return len(self.responses)

    @overload
    def __getitem__(self, index: int) -> RspData: ...

    @overload
    def __getitem__(self, index: slice) -> tuple[RspData, ...]: ...

    def __getitem__(self, index: int | slice) -> RspData | tuple[RspData, ...]:
        return self.responses[index]

    def validate(self) -> ValidationReport:
        """Check response windows and every member matrix."""
        report = OgipFitsBase.validate(self)
        try:
            self._check_windows()
        except ValueError as exc:
            report.add('ERROR', 'INVALID_RSP2', str(exc))
        for i, response in enumerate(self.responses, start=1):
            for issue in response.validate().errors():
                report.add('ERROR', issue.code, f"Matrix {i}: {issue.message}")
        report.ok = not report.errors()
        return report
