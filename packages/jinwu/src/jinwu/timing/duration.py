"""Analyze and plot event durations using the timing algorithms."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Dict, Literal, Optional, Tuple, Union, cast

import numpy as np

from jinwu.ogip.base import EventDataBase, LightcurveDataBase

from . import timescale as timescale_mod

__all__ = ["DurationAnalyzer"]

EventLike = Union[EventDataBase, LightcurveDataBase, str, Path]


class DurationAnalyzer:
    """事件时标分析器（独立于 EventData.plot）。

    负责调用 `timing.timescale.txx` 计算时标，并通过 `plot.plot_event_txx` 可视化。
    """

    def __init__(
        self,
        source: EventLike,
        *,
        background: Optional[EventLike] = None,
        alpha: Optional[float] = None,
        timezero: Optional[Any] = None,
    ) -> None:
        self.source = source
        self.background = background
        self.alpha = alpha
        self.timezero = timezero
        self.result: Optional[Dict[str, Any]] = None
        self.summary_text: Optional[str] = None
        self._event_path: str | Path | None = None
        self._background_event_path: str | Path | None = None

    _COMMON_RESULT_KEYS = {
        't100',
        't100_err',
        't100_value',
        't100_tstart',
        't100_tstop',
        't90',
        't90_err',
        't90_value',
        't90_tstart',
        't90_tstop',
        't50',
        't50_err',
        't50_value',
        't50_tstart',
        't50_tstop',
    }

    _VALUE_ERR_PACK_KEYS = {'t50', 't90', 't100'}

    @staticmethod
    def _as_err_low_high(err_any: Any) -> Dict[str, float]:
        err = np.asarray(err_any, dtype=float).reshape(-1)
        if err.size >= 2 and np.all(np.isfinite(err[:2])):
            return {
                'low': float(abs(err[0])),
                'high': float(abs(err[1])),
            }
        if err.size == 1 and np.isfinite(err[0]):
            e = float(abs(err[0]))
            return {
                'low': e,
                'high': e,
            }
        return {
            'low': float('nan'),
            'high': float('nan'),
        }

    def __getattr__(self, name: str) -> Any:
        # 允许直接访问 result 字典中的字段。
        # 对 t50/t90/t100，默认返回 value + err_low/err_high 的组合输出。
        res = self.result
        if isinstance(res, dict):
            if name.endswith('_value'):
                base = name[:-6]
                if base in self._VALUE_ERR_PACK_KEYS and (base in res):
                    return res[base]

            if name in self._VALUE_ERR_PACK_KEYS and (name in res):
                err_pair = self._as_err_low_high(
                    res.get(f'{name}_err', np.asarray([], dtype=float))
                )
                return {
                    'value': res[name],
                    'err_low': err_pair['low'],
                    'err_high': err_pair['high'],
                    'err': {
                        'low': err_pair['low'],
                        'high': err_pair['high'],
                    },
                }

            if name in res:
                return res[name]

        if name in self._COMMON_RESULT_KEYS:
            raise AttributeError(
                f"timescale.{name} 需要先运行 compute() 或 plot() 后再访问"
            )

        raise AttributeError(f"'{type(self).__name__}' object has no attribute '{name}'")

    def __dir__(self) -> list[str]:
        # 在自动补全中展示当前 result 可直接访问的字段。
        names = set(super().__dir__())
        res = self.result
        if isinstance(res, dict):
            names.update(
                k for k in res.keys() if isinstance(k, str) and k.isidentifier()
            )
            names.update(
                f'{k}_value'
                for k in self._VALUE_ERR_PACK_KEYS
                if k in res
            )
        return sorted(names)

    @staticmethod
    def _safe_float(val: Any, default: float = np.nan) -> float:
        try:
            out = float(val)
            if np.isfinite(out):
                return out
        except Exception:
            pass
        return float(default)

    def _resolve_timezero_seconds(self) -> float:
        tz = self.timezero
        if tz is None:
            return np.nan

        tz_num = self._safe_float(tz, np.nan)
        if np.isfinite(tz_num):
            return tz_num

        # 尝试将 astropy.time.Time 转换到事件时间标尺（秒）。
        if hasattr(tz, 'mjd'):
            src = self.source
            src_tz = self._safe_float(getattr(src, 'timezero', np.nan), np.nan)
            src_tz_obj = getattr(src, 'timezero_obj', None)

            # 当 source 是路径时，读取事件头以获得 timezero/timezero_obj 作为锚点。
            if ((not np.isfinite(src_tz)) or (src_tz_obj is None)) and isinstance(src, (str, Path)):
                try:
                    src_evt = timescale_mod._resolve_duration_event(
                        src, event_path=getattr(self, '_event_path', None), role='lc_src',
                    )
                    src_tz = self._safe_float(getattr(src_evt, 'timezero', np.nan), np.nan)
                    src_tz_obj = getattr(src_evt, 'timezero_obj', None)
                except Exception:
                    pass

            if np.isfinite(src_tz) and (src_tz_obj is not None):
                # 优先走 Time 差值到秒，避免不同 Time 格式直接读 mjd 带来的边界误差。
                try:
                    dt = tz - src_tz_obj
                    if hasattr(dt, 'to_value'):
                        dt_sec = self._safe_float(dt.to_value('sec'), np.nan)
                        if np.isfinite(dt_sec):
                            return src_tz + dt_sec
                    if hasattr(dt, 'sec'):
                        dt_sec = self._safe_float(dt.sec, np.nan)
                        if np.isfinite(dt_sec):
                            return src_tz + dt_sec
                except Exception:
                    pass

                # 兜底：mjd 差值。
                mjd_ref = self._safe_float(getattr(src_tz_obj, 'mjd', np.nan), np.nan)
                mjd_val = self._safe_float(getattr(tz, 'mjd', np.nan), np.nan)
                if np.isfinite(mjd_ref) and np.isfinite(mjd_val):
                    return src_tz + (mjd_val - mjd_ref) * 86400.0

        return np.nan

    @staticmethod
    def _as_asym_text(value: float, err_any: Any) -> str:
        err = np.asarray(err_any, dtype=float).reshape(-1)
        if err.size >= 2 and np.all(np.isfinite(err[:2])):
            lo = float(abs(err[0]))
            hi = float(abs(err[1]))
            return f'{value:.1f} (-{lo:.1f}/+{hi:.1f})'
        if err.size == 1 and np.isfinite(err[0]):
            e = float(abs(err[0]))
            return f'{value:.1f} (-{e:.1f}/+{e:.1f})'
        return f'{value:.1f}'

    def _format_txx_line(self, res: Dict[str, Any], key: str, *, tz_ref: float) -> str:
        label = key.upper()
        val = self._safe_float(res.get(key, np.nan), np.nan)
        if not np.isfinite(val):
            return f'{label}: N/A'

        main = self._as_asym_text(val, res.get(f'{key}_err', np.asarray([], dtype=float)))
        line = f'{label}: {main} s'
        if key in {'t90','t50'} and res.get(key+'_error_status') == 'unresolved_koshut_crossings':
            line += ' (Koshut error unresolved)'

        t_start = self._safe_float(res.get(f'{key}_tstart', np.nan), np.nan)
        t_stop = self._safe_float(res.get(f'{key}_tstop', np.nan), np.nan)
        if np.isfinite(t_start) and np.isfinite(t_stop):
            if np.isfinite(tz_ref):
                rs = t_start - tz_ref
                re = t_stop - tz_ref
                line += f'  [{rs:.1f}, {re:.1f}] s rel. timezero'
            else:
                line += f'  [{t_start:.1f}, {t_stop:.1f}] s'
        return line

    def _build_summary_text(self, res: Dict[str, Any]) -> str:
        tz_ref = self._resolve_timezero_seconds()
        lines = ['Timescale summary']

        tz_obj = self.timezero
        tz_line: Optional[str] = None
        if tz_obj is not None:
            try:

                tz_line = f'timezero = {tz_obj.utc.isot}'
            except Exception as e:
                raise ValueError(f'无法解析 timezero 对象为utc格式：{e}')

        if tz_line is None and np.isfinite(tz_ref):
            tz_line = f'timezero = {tz_ref:.6f} s (output uses relative boundaries)'

        if tz_line is not None:
            lines.append(tz_line)

        lines.append(self._format_txx_line(res, 't100', tz_ref=tz_ref))
        lines.append(self._format_txx_line(res, 't90', tz_ref=tz_ref))
        lines.append(self._format_txx_line(res, 't50', tz_ref=tz_ref))
        return '\n'.join(lines)

    def summary(self, result: Optional[Dict[str, Any]] = None) -> str:
        res = self.result if result is None else result
        if res is None:
            raise ValueError('timescale.summary 需要先运行 compute，或传入 result')
        text = self._build_summary_text(cast(Dict[str, Any], res))
        self.summary_text = text
        return text

    def compute(
        self,
        *,
        background: Optional[EventLike] = None,
        alpha: Optional[float] = None,
        method: Literal['aanda', 'iterbkg'] = 'aanda',
        **txx_kwargs: Any,
    ) -> Dict[str, Any]:
        """计算时标结果。

        参数
        ----
        method : 'aanda' | 'iterbkg'
            - ``'aanda'``（默认）：`timing.timescale.txx`，EXTraS 背景时间变换定窗、有符号累计，
              Koshut (1996) ON/OFF 适配误差；``nmc`` 为完整观测重选窗的模拟诊断次数。
            - ``'iterbkg'``：`timescale_mod.txx_iterbkg`，迭代背景自洽的分箱贝叶斯块法
              （burstcube 移植，支持 ``nsamples`` 全流水线重采样误差）。
            两种方法返回结构兼容，可用同一分析器先后调用做方法学对比。
        """
        _txx: Callable[..., dict[str, Any]]
        if method == 'aanda':
            _txx = timescale_mod.txx
        elif method == 'iterbkg':
            _txx = timescale_mod.txx_iterbkg
        else:
            raise ValueError(f"timescale.compute: 未知方法 {method!r}，可选 'aanda'/'iterbkg'")

        bkg = self.background if background is None else background
        if bkg is None and method == 'aanda' and txx_kwargs.get('background_event_path') is None:
            raise ValueError('timescale.compute 需要提供 background（EventData 或路径）')

        alpha_eff = self.alpha if alpha is None else alpha
        run_kwargs = dict(txx_kwargs)
        if alpha_eff is not None:
            run_kwargs['alpha'] = float(alpha_eff)

        res = cast(Dict[str, Any], _txx(self.source, background=bkg, **run_kwargs))

        # 记录用户用于计算的固定分箱宽度，便于绘图时恢复原始 light curve。
        if 'evt_binsize' in run_kwargs:
            try:
                bs = float(run_kwargs['evt_binsize'])
                if np.isfinite(bs) and bs > 0.0:
                    res.setdefault('evt_binsize', bs)
            except Exception:
                pass

        self.background = bkg
        self._event_path = run_kwargs.get('event_path')
        self._background_event_path = run_kwargs.get('background_event_path')
        if alpha_eff is not None:
            self.alpha = float(alpha_eff)
        self.result = res
        self.summary_text = self._build_summary_text(res)
        print(self.summary_text)
        return res

    def plot(
        self,
        result: Optional[Dict[str, Any]] = None,
        *,
        srcname: Optional[str] = None,
        title: Optional[str] = None,
        figsize: Optional[Tuple[float, float]] = None,
        out: Optional[Union[str, Path]] = None,
        binsize: Optional[float] = None,
        background: Optional[EventLike] = None,
        alpha: Optional[float] = None,
        forpaper: bool = False,
        for_paper: Optional[bool] = None,
        **txx_kwargs: Any,
    ):
        """绘制时标诊断图；若无 result 则内部先 compute。

        参数
        - binsize: 直方图分箱宽度（秒）。等价于传入 `evt_binsize` 给 `compute/ops.txx`。
          这样可以在不显式调用 `compute` 的情况下直接 `plot(..., binsize=...)`。
        - forpaper / for_paper: 去除 counts 面板，保留当前主题的字号和图例。
          ``for_paper`` 是兼容别名；默认画布遵循 paper_style，显式 figsize 优先。
        """
        from jinwu.plotting.libogip import _render_event_txx, _require_event
        from jinwu.plotting.plotstyle import apply_style

        if for_paper is not None:
            if forpaper and bool(for_paper) is not bool(forpaper):
                raise ValueError('forpaper and for_paper specify conflicting plot modes')
            forpaper = bool(for_paper)

        run_kwargs = dict(txx_kwargs)
        if 'timezero' in run_kwargs:
            raise ValueError('请在 timescale 初始化时设置 timezero，不要在 plot 中传入')
        if binsize is not None:
            if 'evt_binsize' in run_kwargs:
                raise ValueError('请只设置一个分箱参数：binsize 或 evt_binsize')
            run_kwargs['evt_binsize'] = float(binsize)

        if result is None:
            if self.result is not None and background is None and alpha is None and not run_kwargs:
                result_eff = self.result
            else:
                result_eff = self.compute(background=background, alpha=alpha, **run_kwargs)
        else:
            result_eff = cast(Dict[str, Any], result)
            self.result = result_eff

        bkg_eff = self.background if background is None else background
        alpha_eff = self.alpha if alpha is None else alpha

        def resolve_event(
            value: EventLike, path: str | Path | None, *, background: bool = False,
        ) -> EventDataBase:
            if isinstance(value, EventDataBase) and path is None:
                return _require_event(value, background=background)
            return timescale_mod._resolve_duration_event(
                value, event_path=path, role='background' if background else 'lc_src',
            )

        apply_style()
        event_path = run_kwargs.get('event_path', getattr(self, '_event_path', None))
        background_event_path = run_kwargs.get(
            'background_event_path', getattr(self, '_background_event_path', None) if background is None else None,
        )
        if bkg_eff is None:
            bkg_eff = background_event_path
        src_evt = resolve_event(self.source, event_path)
        bkg_evt = None if bkg_eff is None else resolve_event(bkg_eff, background_event_path, background=True)
        fig, axes = _render_event_txx(
            src_evt,
            result_eff,
            bkg_evt=bkg_evt,
            alpha=alpha_eff,
            srcname=srcname,
            title=title,
            figsize=figsize,
            out=out,
            timezero=self.timezero,
            forpaper=forpaper,
        )
        return fig, axes, result_eff
