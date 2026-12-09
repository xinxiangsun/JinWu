"""Light-curve slicing, rebinning, and adaptive time-bin selection."""

from __future__ import annotations

from pathlib import Path
from typing import Literal, Optional, Sequence, TYPE_CHECKING
import warnings

import numpy as np
from astropy.stats import bayesian_blocks

from jinwu.ogip import data as _data
from jinwu.ogip.bins import (
    _effective_exposure_from_lc,
    _infer_bin_geometry,
    _lc_to_counts,
    _positive_scalar_or_none,
    _project_by_overlap,
    _require_finite_projection,
    _resolve_alpha_for_src_bkg,
)
from jinwu.ogip.lightcurve import _slice_lightcurve
from jinwu.ogip.rebin import RebinBackend
from jinwu.statistics.significance import li_ma_snr
from jinwu.time import Time, TimeDelta

from .blocks import _bayesian_blocks_exposure

if TYPE_CHECKING:
    from jinwu.ogip.data import LightcurveData

__all__ = [
    "slice_lightcurve",
    "rebin_lightcurve",
    "rebin_events_to_lightcurve",
    "bayesian_blocks_exposure",
    "BayesianBlocksBinner",
    "bin_bblocks",
    "autobin",
]


def positive_scalar_or_none(v: object) -> Optional[float]:
    """Return the finite positive median of a scalar/array, else ``None``."""
    return _positive_scalar_or_none(v)


def _infer_binning_kind(width: np.ndarray) -> Literal['uniform', 'variable', 'unknown']:
    if width.size == 0:
        return 'unknown'
    med = float(np.median(width))
    return 'uniform' if np.allclose(width, med, rtol=1e-8, atol=1e-12) else 'variable'


def _ensure_lc_columns(columns: Optional[tuple[str, ...]], *, is_rate: bool) -> tuple[str, ...]:
    """Ensure LightcurveData columns include mandatory TIME and RATE/COUNTS tags."""
    base = tuple(columns or ())
    upper = {str(c).upper() for c in base}
    out = list(base)
    if "TIME" not in upper:
        out.append("TIME")
    if not any(k in upper for k in ("RATE", "COUNTS")):
        out.append("RATE" if is_rate else "COUNTS")
    return tuple(out)


def slice_lightcurve(
    lc: _data.LightcurveData,
    tmin: Optional[float | Time | TimeDelta] = None,
    tmax: Optional[float | Time | TimeDelta] = None,
) -> _data.LightcurveData:
    """按时间范围筛选光变曲线，返回新实例。

    参数
    - lc: 输入光变曲线数据
    - tmin/tmax: 时间下/上界（闭区间）；可为相对秒 (float) 或 astropy/jinwu 的 Time/TimeDelta；None 表示不限

    返回
    - 新的 LightcurveData 实例

    English
    Filter lightcurve by time range [tmin, tmax]; returns new instance.
    """
    return _slice_lightcurve(lc, tmin=tmin, tmax=tmax)


def rebin_lightcurve(
    lc: _data.LightcurveData,
    binsize: float,
    method: Literal['auto', 'sum', 'mean'] = 'auto',
    *,
    align_ref: Optional[float] = None,
    empty_bin: Literal['zero', 'nan'] = 'zero',
    backend: RebinBackend = "auto",
    event_path: str | Path | None = None,
) -> _data.LightcurveData:
    """Rebin from matching events when available, otherwise coadd whole bins.

    Bin width and optional grid phase are in seconds. See LightcurveData.rebin
    for backend selection. Counts are summed and rates are exposure-normalized.
    """
    return lc.rebin(binsize, method, align_ref=align_ref, empty_bin=empty_bin,
                    backend=backend, event_path=event_path)


def rebin_events_to_lightcurve(
    evt: _data.EventData,
    binsize: float,
    *,
    tmin: Optional[float] = None,
    tmax: Optional[float] = None,
    backend: RebinBackend = "auto",
) -> _data.LightcurveData:
    """Bin selected events into a light curve at the requested width in seconds."""
    from jinwu.ogip.extract import extract_lightcurve

    return extract_lightcurve(
        _data.EventData, evt._current_for_products(), binsize=binsize, tmin=tmin, tmax=tmax,
        backend=backend, replay=evt._extraction_selection(), rebin=True,
    )


# ==================== Bayesian Blocks Binning ====================


def bayesian_blocks_exposure(
    counts: np.ndarray | Sequence[float],
    exposure: np.ndarray | Sequence[float],
    *,
    p0: float = 0.05,
    gamma: Optional[float] = None,
    ncp_prior: Optional[float] = None,
) -> np.ndarray:
    """曝光加权的分箱 Bayesian Blocks（Scargle 2013）。

    移植自 HEASoft 6.37 ``burstcube/lib/bayesian_blocks.py``（其基于 astropy 版本修改）。
    相对 ``astropy.stats.bayesian_blocks`` 的差别（1–4 为原实现文件头注明，
    5 为 JinWu 修正；Scargle 2013 的适应度、先验与动态规划递推本体不改动）：

    1. 修复了 astropy#14017；
    2. 支持预分箱中的 0 计数箱；上游将其与逐事件 cell 的表示作区分，
       这不是 Scargle 方法的普遍限制；
    3. 适应函数用逐箱曝光量 ``T_k`` 而非等宽时间——对 GTI 间隙/帧效应导致的
       逐箱曝光变化（如 EP/WXT）是正确的处理；
    4. 返回变点处的 **箱索引**：第 ``i`` 个块覆盖 ``bins[idx[i]:idx[i+1]]``；
    5. 回溯解码改为从整段出发的变长回溯。上游用长度 n 的定长数组回溯，
       当最优分段块数等于箱数 n（含 n=1）时末边界 ``n`` 被截断丢失
       （实测 astropy 8.0.1：n=1 返回单个边界；n=2/3 全单块分段返回 n 个
       而非 n+1 个边界）；本实现返回首 0、尾 n 的全部 n+1 个边界。
       缺陷分析与参考见函数末尾回溯处注释。

    参数
    ----
    counts : 逐箱计数（允许 0）。
    exposure : 逐箱有效曝光（秒），与 ``counts`` 同形且有限、非负；正计数箱须有正曝光。
        零曝光且零计数的箱不含信息，可用于迭代背景转换。
    p0 : Scargle (2013) 先验经验式的标定参数；它不保证等于本数据实际假警率。
        输出变点不是经零假设模拟校准的显著性。与 ``gamma``/``ncp_prior`` 三选一（后者优先）。

    返回：变点箱索引数组（int），首尾分别为 0 与 ``n``。
    """
    return _bayesian_blocks_exposure(counts, exposure, p0=p0, gamma=gamma, ncp_prior=ncp_prior)


class BayesianBlocksBinner:
    """基于贝叶斯块的自适应分 bin。

    用法
    ----
        - 传入 `LightcurveData`（counts 或 rate），采用 `astropy.stats.bayesian_blocks`
            计算时间边界；输出块边界由 Bayesian Blocks 直接决定，不再做 SNR 阈值后合并。
        - `use_exposure=True` 时改用曝光加权的分箱贝叶斯块（`bayesian_blocks_exposure`，
            移植自 HEASoft burstcube），适应函数用逐箱曝光而非等宽时间，适合逐箱曝光变化显著的仪器（如 EP/WXT）。

    参数
    ----
    - p0: Scargle (2013) 块数先验惩罚的经验标定参数；并非未经零假设模拟校准的实际假警率
    - fitness: Bayesian Blocks 统计模型，可选：
      * 'events': 泊松事件（光子计数等）
      * 'regular_events': 规则采样的事件数据
      * 'measures': 带误差的测量值（高斯统计，适用于已分bin的光变）
    - use_exposure: 启用逐箱曝光加权变点检测（此时忽略 fitness，仅作用于 ``fit``）

    返回
    ----
    - `LightcurveData` 新实例（counts 或 rate 与输入一致），时间为块中心，
      值为每块的聚合值，误差按平方和开方传播；每块的 `bin_exposure` 为实际覆盖曝光。
    """

    def __init__(
        self,
        p0: float = 0.05,
        fitness: Literal['events', 'regular_events', 'measures'] = 'measures',
        use_exposure: bool = False,
        **kwargs,
    ) -> None:
        if 'min_snr' in kwargs:
            kwargs.pop('min_snr')
            warnings.warn(
                "BayesianBlocksBinner: 参数 min_snr 已移除并忽略。",
                RuntimeWarning,
                stacklevel=2,
            )
        if len(kwargs) > 0:
            unknown = ", ".join(sorted(str(k) for k in kwargs.keys()))
            raise TypeError(f"BayesianBlocksBinner() got unexpected keyword argument(s): {unknown}")
        self.p0 = float(p0)
        self.fitness: Literal['events', 'regular_events', 'measures'] = fitness
        self.use_exposure = bool(use_exposure)
        # 暴露接口：便于后续 Txx 计算使用原始或合并后的边界
        self.last_edges: Optional[np.ndarray] = None
        self.last_merged_indices: Optional[list[np.ndarray]] = None

    def _compute_snr(self, counts: np.ndarray, var: np.ndarray) -> float:
        # SNR = sum(counts) / sqrt(sum(var))；若输入为 rate，外层已换算为 counts 再计算
        s = float(np.sum(counts))
        v = float(np.sum(var))
        if v <= 0.0:
            return 0.0
        return s / float(np.sqrt(v))

    def fit(self, lc: 'LightcurveData') -> 'LightcurveData':
        lc_cls = type(lc)

        try:
            from astropy.stats import bayesian_blocks
        except Exception:
            raise RuntimeError("需要 astropy.stats.bayesian_blocks 支持，请安装 astropy>=4.0")

        if lc.value.ndim > 1:
            raise NotImplementedError("暂不支持多能段 LC 的贝叶斯块分 bin；请先按能段切片")

        t = np.asarray(lc.time, dtype=float)
        if t.size == 0:
            empty_cols = _ensure_lc_columns(getattr(lc, 'columns', ()), is_rate=lc.is_rate)
            return lc_cls(
                path=lc.path,
                time=np.array([], dtype=float),
                value=np.array([], dtype=float),
                error=None,
                dt=lc.dt,
                timezero=getattr(lc, 'timezero', 0.0),
                timezero_obj=getattr(lc, 'timezero_obj', None),
                tstart=getattr(lc, 'tstart', None),
                tseg=getattr(lc, 'tseg', None),
                exposure=lc.exposure,
                bin_exposure=None,
                is_rate=lc.is_rate,
                counts=(np.array([], dtype=float) if not lc.is_rate else None),
                rate=(np.array([], dtype=float) if lc.is_rate else None),
                counts_err=None,
                rate_err=None,
                err_dist=getattr(lc, 'err_dist', None),
                gti_start=getattr(lc, 'gti_start', None),
                gti_stop=getattr(lc, 'gti_stop', None),
                quality=getattr(lc, 'quality', None),
                fracexp=getattr(lc, 'fracexp', None),
                backscal=getattr(lc, 'backscal', None),
                areascal=getattr(lc, 'areascal', None),
                telescop=getattr(lc, 'telescop', None),
                timesys=getattr(lc, 'timesys', None),
                mjdref=getattr(lc, 'mjdref', None),
                header=lc.header,
                meta=lc.meta,
                headers_dump=lc.headers_dump,
                region=lc.region,
                columns=empty_cols,
                ratio=getattr(lc, 'ratio', None),
            )

        # 将输入统一到 counts 及其方差，便于块内聚合与 SNR 计算
        vals = np.asarray(lc.value, dtype=float)
        errs = np.asarray(lc.error, dtype=float) if lc.error is not None else None

        # 推断原始 bin 边界与每 bin 宽度（支持不等宽）
        left, right, width = _infer_bin_geometry(lc)
        orig_dt = float(np.median(width)) if width.size > 0 else 1.0
        eff_width = _effective_exposure_from_lc(lc, width)

        if lc.is_rate:
            counts = vals * eff_width
            err_counts = (errs * eff_width) if errs is not None else None
        else:
            counts = vals.copy()
            err_counts = errs.copy() if errs is not None else None

        if err_counts is None:
            err_counts = np.sqrt(np.maximum(counts, 0.0))

        var_counts = err_counts ** 2

        # 调用 bayesian_blocks 构建初始块边界
        # fitness 类型：'events'(泊松事件), 'regular_events'(规则采样事件), 'measures'(带误差测量)
        if self.use_exposure:
            # 曝光加权变点检测（burstcube 移植版）：逐箱曝光优先用 bin_exposure，
            # 否则退化为有效箱宽。变点索引→时间边界：块 i 覆盖 bins[cp[i]:cp[i+1]]。
            _orig_expo = getattr(lc, 'bin_exposure', None)
            expo_bins = np.asarray(_orig_expo if _orig_expo is not None else eff_width, dtype=float)
            cp = bayesian_blocks_exposure(counts, expo_bins, p0=self.p0)
            edges = np.concatenate(([left[int(cp[0])]], right[cp[1:] - 1]))
        elif self.fitness == 'regular_events':
            edges = bayesian_blocks(t, counts, fitness=self.fitness, p0=self.p0, dt=orig_dt)
        elif self.fitness == 'measures':
            edges = bayesian_blocks(t, counts, fitness=self.fitness, p0=self.p0, sigma=err_counts)
        else:
            edges = bayesian_blocks(t, counts, fitness=self.fitness, p0=self.p0)
        # heapy/ppsignal 的做法会扩展首末边界到原始范围；保持与之兼容。
        # use_exposure 路径的边界已覆盖全段，无需再拼接。
        # 注意：非曝光路径直接调用 astropy.stats.bayesian_blocks，其定长
        # 数组回溯在最优分段块数=箱数时会丢失末边界（见
        # bayesian_blocks_exposure 末尾注释）；本路径首末边界无条件重置为
        # full_left/full_right，该缺陷恰被补齐，块归属由箱中心 mask 决定，
        # 不受影响。
        full_left = float(left.min())
        full_right = float(right.max())
        if not self.use_exposure:
            if edges.size > 0:
                edges = np.concatenate(([full_left], edges, [full_right]))
            else:
                edges = np.asarray([full_left, full_right], dtype=float)
        self.last_edges = edges.copy()

        # 根据块边界，将原始 bins 分配到各块并聚合（不做 SNR 阈值后合并）
        nb = edges.size - 1
        block_slices = []
        for i in range(nb):
            a = edges[i]
            b = edges[i + 1]
            centers = (left + right) / 2
            mask = (centers >= a) & (centers < b)
            block_slices.append(np.where(mask)[0])
        merged_indices = [np.unique(ix) for ix in block_slices if ix.size > 0]

        # 保存以便 Txx 使用
        self.last_merged_indices = [np.asarray(ix, dtype=int) for ix in merged_indices]
        # 生成输出 LC：每个合并后的块 -> 一个点
        out_time = []
        out_val = []
        out_err = []
        out_expo = []
        out_dt = []
        out_left = []
        out_right = []

        # 计算每块的实际曝光：使用原始 bin_exposure 如有，否则用时间覆盖长度
        orig_expo = getattr(lc, 'bin_exposure', None)
        for idxs in merged_indices:
            a = float(np.min(left[idxs]))
            b = float(np.max(right[idxs]))
            # 聚合 counts/var
            csum = float(np.sum(counts[idxs]))
            vsum = float(np.sum(var_counts[idxs]))
            expo_blk = float(np.sum(orig_expo[idxs])) if orig_expo is not None else (b - a)
            denom = expo_blk if expo_blk > 0.0 else (b - a)
            # 值/误差空间：保留与输入一致（counts 或 rate）
            if lc.is_rate:
                val = csum / denom
                err = (np.sqrt(vsum) / denom) if vsum > 0 else 0.0
            else:
                val = csum
                err = (np.sqrt(vsum)) if vsum > 0 else 0.0
            out_time.append(0.5 * (a + b))
            out_val.append(val)
            out_err.append(err)
            out_dt.append(b - a)
            out_left.append(a)
            out_right.append(b)
            out_expo.append(expo_blk)

        out_time = np.asarray(out_time, dtype=float)
        out_val = np.asarray(out_val, dtype=float)
        out_err = np.asarray(out_err, dtype=float)
        if len(out_dt) > 0:
            out_dt = float(np.median(out_dt))
        else:
            _, _, w0 = _infer_bin_geometry(lc)
            out_dt = float(np.median(w0)) if w0.size > 0 else 0.0
        out_left_arr = np.asarray(out_left, dtype=float)
        out_right_arr = np.asarray(out_right, dtype=float)
        bin_exposure = np.asarray(out_expo, dtype=float)
        out_cols = _ensure_lc_columns(getattr(lc, 'columns', ()), is_rate=lc.is_rate)

        return lc_cls(
            path=lc.path,
            time=out_time,
            value=out_val,
            error=out_err,
            dt=out_dt,
            timezero=getattr(lc, 'timezero', 0.0),
            timezero_obj=getattr(lc, 'timezero_obj', None),
            bin_lo=out_left_arr,
            bin_hi=out_right_arr,
            bin_width=(out_right_arr - out_left_arr),
            binning=_infer_binning_kind(out_right_arr - out_left_arr),
            tstart=getattr(lc, 'tstart', None),
            tseg=getattr(lc, 'tseg', None),
            exposure=float(np.sum(bin_exposure)),
            bin_exposure=bin_exposure,
            is_rate=lc.is_rate,
            counts=None if lc.is_rate else out_val,
            rate=out_val if lc.is_rate else None,
            counts_err=None if lc.is_rate else out_err,
            rate_err=out_err if lc.is_rate else None,
            err_dist=getattr(lc, 'err_dist', None),
            gti_start=getattr(lc, 'gti_start', None),
            gti_stop=getattr(lc, 'gti_stop', None),
            quality=getattr(lc, 'quality', None),
            fracexp=getattr(lc, 'fracexp', None),
            backscal=getattr(lc, 'backscal', None),
            areascal=getattr(lc, 'areascal', None),
            telescop=getattr(lc, 'telescop', None),
            timesys=getattr(lc, 'timesys', None),
            mjdref=getattr(lc, 'mjdref', None),
            header=lc.header,
            meta=lc.meta,
            headers_dump=lc.headers_dump,
            region=lc.region,
            columns=out_cols,
            ratio=getattr(lc, 'ratio', None),
        )

    def fit_src_bkg(self, lc_src: 'LightcurveData', lc_bkg: 'LightcurveData', alpha: Optional[float] = None) -> 'LightcurveData':
        """对源与背景光变同时进行贝叶斯块分 bin，并按 Li&Ma 显著性过滤。

        - `alpha`: 源/背景缩放因子（如面积或BACKSCAL比值）。
          若未显式传入，会尝试从输入数据元信息（ratio/backscal/region.area）推断。
          若仍无法确定，则报错。
        - 初始块边界（fitness='measures'）基于净计数 N = S - alpha*B。
        - 净计数误差传播：sigma_N^2 = sigma_S^2 + alpha^2 * sigma_B^2。
        - 块合并阈值使用带符号 Li&Ma 显著性。
        """

        alpha_val = _resolve_alpha_for_src_bkg(
            alpha,
            lc_src,
            lc_bkg,
            context="fit_src_bkg",
        )

        lc_cls = type(lc_src)

        t_s, l_s, r_s, c_s, e_s, expo_s = _lc_to_counts(lc_src)
        t_b, l_b, r_b, c_b, e_b, expo_b = _lc_to_counts(lc_bkg)
        if t_s.size == 0:
            empty_cols = _ensure_lc_columns(getattr(lc_src, 'columns', ()), is_rate=lc_src.is_rate)
            return lc_cls(
                path=lc_src.path,
                time=np.array([], dtype=float),
                value=np.array([], dtype=float),
                error=None,
                dt=lc_src.dt,
                timezero=getattr(lc_src, 'timezero', 0.0),
                timezero_obj=getattr(lc_src, 'timezero_obj', None),
                tstart=getattr(lc_src, 'tstart', None),
                tseg=getattr(lc_src, 'tseg', None),
                exposure=lc_src.exposure,
                bin_exposure=None,
                is_rate=lc_src.is_rate,
                counts=(np.array([], dtype=float) if not lc_src.is_rate else None),
                rate=(np.array([], dtype=float) if lc_src.is_rate else None),
                counts_err=None,
                rate_err=None,
                err_dist=getattr(lc_src, 'err_dist', None),
                gti_start=getattr(lc_src, 'gti_start', None),
                gti_stop=getattr(lc_src, 'gti_stop', None),
                quality=getattr(lc_src, 'quality', None),
                fracexp=getattr(lc_src, 'fracexp', None),
                backscal=getattr(lc_src, 'backscal', None),
                areascal=getattr(lc_src, 'areascal', None),
                telescop=getattr(lc_src, 'telescop', None),
                timesys=getattr(lc_src, 'timesys', None),
                mjdref=getattr(lc_src, 'mjdref', None),
                header=lc_src.header,
                meta=lc_src.meta,
                headers_dump=lc_src.headers_dump,
                region=lc_src.region,
                columns=empty_cols,
                ratio=getattr(lc_src, 'ratio', None),
            )

        # 将背景投影到源时间网格：用于净计数初始边界与 alpha_i 估计
        b_on_s = _project_by_overlap(l_b, r_b, c_b, l_s, r_s, power=1.0)
        var_b_on_s = _project_by_overlap(l_b, r_b, e_b ** 2, l_s, r_s, power=2.0)
        expo_b_on_s = _project_by_overlap(l_b, r_b, expo_b, l_s, r_s, power=1.0)
        _require_finite_projection(b_on_s, "background counts")
        _require_finite_projection(expo_b_on_s, "background exposure")
        if self.fitness == 'measures':
            _require_finite_projection(var_b_on_s, "background variance")

        base_alpha = alpha_val
        with np.errstate(divide='ignore', invalid='ignore'):
            expo_ratio_i = np.where(expo_b_on_s > 0.0, expo_s / expo_b_on_s, 1.0)
        alpha_i = base_alpha * expo_ratio_i
        alpha_i = np.where(np.isfinite(alpha_i) & (alpha_i > 0.0), alpha_i, 1.0)

        net_for_edges = c_s - alpha_i * b_on_s
        sigma_net = np.sqrt(np.maximum((e_s ** 2) + (alpha_i ** 2) * var_b_on_s, 0.0))
        sigma_net = np.where(np.isfinite(sigma_net) & (sigma_net > 0.0), sigma_net, 1e-12)

        # 初始块边界：measures 用净计数，其余 fitness 保持源计数语义
        est_dt = float(np.median(r_s - l_s)) if r_s.size else 1.0
        if self.fitness == 'regular_events':
            edges = bayesian_blocks(t_s, c_s, fitness=self.fitness, p0=self.p0, dt=est_dt)
        elif self.fitness == 'measures':
            edges = bayesian_blocks(t_s, net_for_edges, fitness=self.fitness, p0=self.p0, sigma=sigma_net)
        else:
            edges = bayesian_blocks(t_s, c_s, fitness=self.fitness, p0=self.p0)
        # 对齐 heapy/ppsignal 的边界扩展策略
        full_left = float(l_s.min())
        full_right = float(r_s.max())
        if edges.size > 0:
            edges = np.concatenate(([full_left], edges, [full_right]))
        else:
            edges = np.asarray([full_left, full_right], dtype=float)
        self.last_edges = edges.copy()

        # 将源/背景原始 bins 分配到各块
        nb = edges.size - 1
        src_slices = []
        bkg_slices = []
        for i in range(nb):
            a = edges[i]
            b = edges[i + 1]
            src_slices.append(np.where(((l_s + r_s) / 2 >= a) & ((l_s + r_s) / 2 < b))[0])
            bkg_slices.append(np.where(((l_b + r_b) / 2 >= a) & ((l_b + r_b) / 2 < b))[0])

        merged = []
        for i in range(nb):
            src_unique = np.unique(src_slices[i])
            if src_unique.size == 0:
                continue
            bkg_unique = np.unique(bkg_slices[i])
            merged.append((src_unique, bkg_unique))

        # 输出 LC（以净计数或净率表示；误差按 var 的 sqrt）
        self.last_merged_indices = []
        out_time = []
        out_val = []
        out_err = []
        out_expo = []
        out_dt_list = []
        out_left = []
        out_right = []
        for src_idx, bkg_idx in merged:
            if src_idx.size == 0:
                continue
            a = float(np.min(l_s[src_idx]))
            b = float(np.max(r_s[src_idx]))
            S = float(np.sum(c_s[src_idx]))
            B = float(np.sum(c_b[bkg_idx]))
            expo_src_blk = float(np.sum(expo_s[src_idx])) if src_idx.size > 0 else 0.0
            expo_bkg_blk = float(np.sum(expo_b[bkg_idx])) if bkg_idx.size > 0 else 0.0
            if expo_bkg_blk > 0:
                expo_ratio_blk = expo_src_blk / expo_bkg_blk
            else:
                expo_ratio_blk = 1.0
            alpha_blk = alpha_val * expo_ratio_blk
            net = S - alpha_blk * B
            var_s = float(np.sum((e_s[src_idx]) ** 2)) if src_idx.size > 0 else 0.0
            var_b = float(np.sum((e_b[bkg_idx]) ** 2)) if bkg_idx.size > 0 else 0.0
            var = var_s + (alpha_blk ** 2) * var_b
            expo_blk = expo_src_blk if expo_src_blk > 0.0 else (b - a)
            denom = expo_blk if expo_blk > 0.0 else (b - a)
            # 输出空间：保持输入源 LC 的 is_rate 习惯
            if lc_src.is_rate:
                val = net / denom
                err = (np.sqrt(var) / denom) if var > 0 else 0.0
            else:
                val = net
                err = (np.sqrt(var)) if var > 0 else 0.0
            out_time.append(0.5 * (a + b))
            out_val.append(val)
            out_err.append(err)
            out_dt_list.append(b - a)
            out_left.append(a)
            out_right.append(b)
            out_expo.append(expo_blk)
            # 保存索引用于 Txx 接口
            self.last_merged_indices.append(np.asarray(src_idx, dtype=int))

        if len(out_time) == 0:
            empty_cols = _ensure_lc_columns(getattr(lc_src, 'columns', ()), is_rate=lc_src.is_rate)
            return lc_cls(
                path=lc_src.path,
                time=np.array([], dtype=float),
                value=np.array([], dtype=float),
                error=None,
                dt=lc_src.dt,
                timezero=getattr(lc_src, 'timezero', 0.0),
                timezero_obj=getattr(lc_src, 'timezero_obj', None),
                tstart=getattr(lc_src, 'tstart', None),
                tseg=getattr(lc_src, 'tseg', None),
                exposure=lc_src.exposure,
                bin_exposure=None,
                is_rate=lc_src.is_rate,
                counts=(np.array([], dtype=float) if not lc_src.is_rate else None),
                rate=(np.array([], dtype=float) if lc_src.is_rate else None),
                counts_err=None,
                rate_err=None,
                err_dist=getattr(lc_src, 'err_dist', None),
                gti_start=getattr(lc_src, 'gti_start', None),
                gti_stop=getattr(lc_src, 'gti_stop', None),
                quality=getattr(lc_src, 'quality', None),
                fracexp=getattr(lc_src, 'fracexp', None),
                backscal=getattr(lc_src, 'backscal', None),
                areascal=getattr(lc_src, 'areascal', None),
                telescop=getattr(lc_src, 'telescop', None),
                timesys=getattr(lc_src, 'timesys', None),
                mjdref=getattr(lc_src, 'mjdref', None),
                header=lc_src.header,
                meta=lc_src.meta,
                headers_dump=lc_src.headers_dump,
                region=lc_src.region,
                columns=empty_cols,
                ratio=getattr(lc_src, 'ratio', None),
            )

        out_time = np.asarray(out_time, dtype=float)
        out_val = np.asarray(out_val, dtype=float)
        out_err = np.asarray(out_err, dtype=float)
        if len(out_dt_list) > 0:
            out_dt = float(np.median(out_dt_list))
        else:
            _, _, w0 = _infer_bin_geometry(lc_src)
            out_dt = float(np.median(w0)) if w0.size > 0 else 0.0
        out_left_arr = np.asarray(out_left, dtype=float)
        out_right_arr = np.asarray(out_right, dtype=float)
        bin_exposure = np.asarray(out_expo, dtype=float)
        out_cols = _ensure_lc_columns(getattr(lc_src, 'columns', ()), is_rate=lc_src.is_rate)

        return lc_cls(
            path=lc_src.path,
            time=out_time,
            value=out_val,
            error=out_err,
            dt=out_dt,
            timezero=getattr(lc_src, 'timezero', 0.0),
            timezero_obj=getattr(lc_src, 'timezero_obj', None),
            bin_lo=out_left_arr,
            bin_hi=out_right_arr,
            bin_width=(out_right_arr - out_left_arr),
            binning=_infer_binning_kind(out_right_arr - out_left_arr),
            tstart=getattr(lc_src, 'tstart', None),
            tseg=getattr(lc_src, 'tseg', None),
            exposure=float(np.sum(bin_exposure)),
            bin_exposure=bin_exposure,
            is_rate=lc_src.is_rate,
            counts=None if lc_src.is_rate else out_val,
            rate=out_val if lc_src.is_rate else None,
            counts_err=None if lc_src.is_rate else out_err,
            rate_err=out_err if lc_src.is_rate else None,
            err_dist=getattr(lc_src, 'err_dist', None),
            gti_start=getattr(lc_src, 'gti_start', None),
            gti_stop=getattr(lc_src, 'gti_stop', None),
            quality=getattr(lc_src, 'quality', None),
            fracexp=getattr(lc_src, 'fracexp', None),
            backscal=getattr(lc_src, 'backscal', None),
            areascal=getattr(lc_src, 'areascal', None),
            telescop=getattr(lc_src, 'telescop', None),
            timesys=getattr(lc_src, 'timesys', None),
            mjdref=getattr(lc_src, 'mjdref', None),
            header=lc_src.header,
            meta=lc_src.meta,
            headers_dump=lc_src.headers_dump,
            region=lc_src.region,
            columns=out_cols,
            ratio=getattr(lc_src, 'ratio', None),
        )


def bin_bblocks(
    lc,
    background: Optional['LightcurveData'] = None,
    *,
    alpha: Optional[float] = None,
    p0: float = 0.05,
    **kwargs,
) -> 'LightcurveData':
    """贝叶斯块自适应分 bin，支持单独光变或源+背景联合处理。

    参数
    ----
    lc : LightcurveData | LightcurveDataset
        - 若为 `LightcurveData`：视为源光变；需配合 `background` 参数传入背景（可选）。
        - 若为 `LightcurveDataset`：自动提取 `.data` 作为源，`.background.data` 作为背景。
    background : LightcurveData, optional
        背景光变数据（仅当 `lc` 为 `LightcurveData` 时需要）。
        若 `lc` 为 `LightcurveDataset` 且已有 `.background`，此参数被忽略。
    alpha : float, optional
        源/背景缩放因子（面积或 BACKSCAL 比值）。
        若未显式传入，会依次尝试从 `dataset.area_ratio`、`ratio`、`BACKSCAL`
        与 `region.area` 推断；若仍失败则报错。
    p0 : float, default=0.05
        Bayesian Blocks 的假阳性率（控制分块敏感度）。

    返回
    ----
    LightcurveData
        分 bin 后的光变（若有背景则为净光变）。

    示例
    ----
    >>> # 1. 单独源光变（无背景）
    >>> lc_binned = bin_lightcurve_bblocks(lc_src, p0=0.05)
    >>>
    >>> # 2. 源+背景（直接传 LightcurveData）
    >>> lc_net = bin_lightcurve_bblocks(lc_src, background=lc_bkg, alpha=1.2, p0=0.05)
    >>>
    >>> # 3. 传入 LightcurveDataset（可从 area_ratio 自动获取）
    >>> ds = netdata(lc_src, lc_bkg, area_ratio=1.2)
    >>> lc_net = bin_lightcurve_bblocks(ds, p0=0.05)
    """
    if 'min_snr' in kwargs:
        kwargs.pop('min_snr')
        warnings.warn(
            "bin_bblocks: 参数 min_snr 已移除并忽略。",
            RuntimeWarning,
            stacklevel=2,
        )
    if len(kwargs) > 0:
        unknown = ", ".join(sorted(str(k) for k in kwargs.keys()))
        raise TypeError(f"bin_bblocks() got unexpected keyword argument(s): {unknown}")

    # 判断输入类型并提取源/背景/alpha
    try:
        # 尝试作为 LightcurveDataset（检查是否有 .data 属性和 LightcurveData 类型）
        if hasattr(lc, 'data') and isinstance(getattr(lc, 'data', None), LightcurveData):
            # LightcurveDataset 输入
            lc_src = lc.data
            lc_bkg = getattr(lc.background, 'data', None) if getattr(lc, 'background', None) is not None else None
            dataset_area_ratio = getattr(lc, 'area_ratio', None)
        else:
            # LightcurveData 输入
            lc_src = lc
            lc_bkg = background
            dataset_area_ratio = None
    except Exception:
        # 回退：当作 LightcurveData
        lc_src = lc
        lc_bkg = background
        dataset_area_ratio = None

    def _select_fitness(lc_in: 'LightcurveData') -> Literal['events', 'regular_events', 'measures']:
        """根据输入光变选择 bayesian_blocks 的 fitness。

        - `regular_events` 仅适用于每个时间 tick 取值为 0/1 的事件序列。
        - 常规已分 bin 光变（counts>1、或 rate）使用 `measures` 更稳健。
        """
        try:
            vals = np.asarray(lc_in.value, dtype=float)
        except Exception:
            return 'measures'

        if vals.size == 0:
            return 'measures'

        if lc_in.is_rate:
            _, _, width = _infer_bin_geometry(lc_in)
            width = _effective_exposure_from_lc(lc_in, width)
            counts_like = vals * width
        else:
            counts_like = vals

        finite = counts_like[np.isfinite(counts_like)]
        if finite.size == 0:
            return 'measures'

        int_like = np.all(np.isclose(finite, np.round(finite)))
        binary_like = np.all((np.round(finite) == 0) | (np.round(finite) == 1))
        non_negative = np.all(finite >= 0)

        if int_like and binary_like and non_negative:
            return 'regular_events'
        return 'measures'

    fitness: Literal['events', 'regular_events', 'measures'] = _select_fitness(lc_src)

    # 无背景：单独源光变分 bin
    if lc_bkg is None:
        return BayesianBlocksBinner(p0=p0, fitness=fitness).fit(lc_src)

    # 有背景：源+背景联合分 bin（支持从数据元信息推断 alpha）
    alpha_val = _resolve_alpha_for_src_bkg(
        alpha,
        lc_src,
        lc_bkg,
        context="bin_bblocks",
        dataset_area_ratio=dataset_area_ratio,
    )
    return BayesianBlocksBinner(p0=p0, fitness=fitness).fit_src_bkg(lc_src, lc_bkg, alpha=alpha_val)


def autobin(
    lc_src: 'LightcurveData',
    background: Optional['LightcurveData'] = None,
    *,
    alpha: Optional[float] = None,
    min_sigma: float = 3.0,
    burst_tstart: Optional[float] = None,
    burst_tstop: Optional[float] = None,
    p0: float = 0.05,
) -> 'LightcurveData':
    """按 Li&Ma 阈值做渐进累积分 bin（面向爆发窗）。

    规则
    ----
    - 在爆发窗内逐个累积原始 bin，直到满足 Li&Ma>=min_sigma 且净计数>0。
    - 满足后输出一个新 bin 并重置累积器。
    - 末尾若未达阈值但净计数>0，则保留并给出 warning。
    """

    lc_cls = type(lc_src)

    t_s, l_s, r_s, c_s, e_s, expo_s = _lc_to_counts(lc_src)
    if t_s.size == 0:
        raise ValueError("lc_src 为空，无法 autobin")

    if background is None:
        c_b = np.zeros_like(c_s)
        e_b = np.zeros_like(c_s)
        alpha_eff = 0.0
    else:
        if alpha is None:
            raise ValueError("提供 background 时必须显式传入 alpha")
        _, l_b, r_b, c_b_raw, e_b_raw, _ = _lc_to_counts(background)
        c_b = _project_by_overlap(l_b, r_b, c_b_raw, l_s, r_s, power=1.0)
        v_b = _project_by_overlap(l_b, r_b, e_b_raw ** 2, l_s, r_s, power=2.0)
        e_b = np.sqrt(np.maximum(v_b, 0.0))
        alpha_eff = float(alpha)

    if burst_tstart is None or burst_tstop is None:
        binner = BayesianBlocksBinner(p0=p0, fitness='measures')
        if background is None:
            _ = binner.fit(lc_src)
        else:
            _ = binner.fit_src_bkg(lc_src, background, alpha=alpha_eff)
        edges = binner.last_edges
        if edges is not None and edges.size >= 3:
            if burst_tstart is None:
                burst_tstart = float(edges[1])
            if burst_tstop is None:
                burst_tstop = float(edges[-2])

    if burst_tstart is None:
        burst_tstart = float(l_s.min())
    if burst_tstop is None:
        burst_tstop = float(r_s.max())

    in_burst = (l_s < float(burst_tstop)) & (r_s > float(burst_tstart))
    if not np.any(in_burst):
        raise ValueError("爆发区间内无数据，无法 autobin")

    # Outside the requested burst window these arrays do not enter S/N grouping.
    _require_finite_projection(np.where(in_burst, c_b, 0.0), "background counts")
    _require_finite_projection(np.where(in_burst, e_b, 0.0), "background error")

    idxs = np.where(in_burst)[0]
    groups: list[np.ndarray] = []
    run: list[int] = []

    for idx in idxs:
        run.append(int(idx))
        run_arr = np.asarray(run, dtype=int)
        src_sum = float(np.sum(c_s[run_arr]))
        bkg_sum = float(np.sum(c_b[run_arr]))
        net_sum = src_sum - alpha_eff * bkg_sum
        if alpha_eff > 0.0:
            sig = li_ma_snr(src_sum, bkg_sum, alpha_eff)
        else:
            sig = float(net_sum / np.sqrt(max(src_sum, 1e-12)))
        if (sig >= float(min_sigma)) and (net_sum > 0.0):
            groups.append(run_arr)
            run = []

    if len(run) > 0:
        run_arr = np.asarray(run, dtype=int)
        src_sum = float(np.sum(c_s[run_arr]))
        bkg_sum = float(np.sum(c_b[run_arr]))
        net_sum = src_sum - alpha_eff * bkg_sum
        if net_sum > 0.0:
            groups.append(run_arr)
            warnings.warn(
                "autobin: 保留了末尾低显著性但净计数为正的 tail bin。",
                RuntimeWarning,
                stacklevel=2,
            )

    if len(groups) == 0:
        raise ValueError("autobin 未生成有效 bin（无满足阈值或正净计数尾段）")

    out_time = []
    out_val = []
    out_err = []
    out_expo = []
    out_left = []
    out_right = []

    for g in groups:
        src_sum = float(np.sum(c_s[g]))
        bkg_sum = float(np.sum(c_b[g]))
        net_sum = src_sum - alpha_eff * bkg_sum
        var_sum = float(np.sum(e_s[g] ** 2 + (alpha_eff ** 2) * (e_b[g] ** 2)))
        left_g = float(np.min(l_s[g]))
        right_g = float(np.max(r_s[g]))
        expo_g = float(np.sum(expo_s[g]))

        out_left.append(left_g)
        out_right.append(right_g)
        out_expo.append(expo_g)
        out_time.append(0.5 * (left_g + right_g))

        if lc_src.is_rate:
            denom = expo_g if expo_g > 0.0 else (right_g - left_g)
            denom = max(denom, 1e-12)
            out_val.append(net_sum / denom)
            out_err.append(np.sqrt(max(var_sum, 0.0)) / denom)
        else:
            out_val.append(net_sum)
            out_err.append(np.sqrt(max(var_sum, 0.0)))

    out_time_arr = np.asarray(out_time, dtype=float)
    out_val_arr = np.asarray(out_val, dtype=float)
    out_err_arr = np.asarray(out_err, dtype=float)
    out_left_arr = np.asarray(out_left, dtype=float)
    out_right_arr = np.asarray(out_right, dtype=float)
    out_expo_arr = np.asarray(out_expo, dtype=float)
    out_width_arr = out_right_arr - out_left_arr

    return lc_cls(
        path=lc_src.path,
        time=out_time_arr,
        value=out_val_arr,
        error=out_err_arr,
        dt=(out_width_arr if out_width_arr.size > 1 else (float(out_width_arr[0]) if out_width_arr.size == 1 else 0.0)),
        timezero=getattr(lc_src, 'timezero', 0.0),
        timezero_obj=getattr(lc_src, 'timezero_obj', None),
        bin_lo=out_left_arr,
        bin_hi=out_right_arr,
        bin_width=out_width_arr,
        binning=_infer_binning_kind(out_width_arr),
        tstart=getattr(lc_src, 'tstart', None),
        tseg=getattr(lc_src, 'tseg', None),
        exposure=float(np.sum(out_expo_arr)),
        bin_exposure=out_expo_arr,
        is_rate=lc_src.is_rate,
        counts=None if lc_src.is_rate else out_val_arr,
        rate=out_val_arr if lc_src.is_rate else None,
        counts_err=None if lc_src.is_rate else out_err_arr,
        rate_err=out_err_arr if lc_src.is_rate else None,
        err_dist=getattr(lc_src, 'err_dist', None),
        gti_start=getattr(lc_src, 'gti_start', None),
        gti_stop=getattr(lc_src, 'gti_stop', None),
        quality=getattr(lc_src, 'quality', None),
        fracexp=getattr(lc_src, 'fracexp', None),
        backscal=getattr(lc_src, 'backscal', None),
        areascal=getattr(lc_src, 'areascal', None),
        telescop=getattr(lc_src, 'telescop', None),
        timesys=getattr(lc_src, 'timesys', None),
        mjdref=getattr(lc_src, 'mjdref', None),
        header=lc_src.header,
        meta=lc_src.meta,
        headers_dump=lc_src.headers_dump,
        region=lc_src.region,
        columns=_ensure_lc_columns(getattr(lc_src, 'columns', ()), is_rate=lc_src.is_rate),
        ratio=getattr(lc_src, 'ratio', None),
    )
