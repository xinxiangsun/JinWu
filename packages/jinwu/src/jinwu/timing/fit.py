"""通用光变曲线拟合模块（Lightcurve Fitting Module）

本模块提供灵活、可扩展的光变曲线拟合框架，支持：
- 多种内置模型（幂律、broken power-law、指数衰减、高斯等）
- 自定义函数表达式
- 统一的拟合接口，接受 LightcurveData 或 LightcurveDataset
- 完整的拟合结果与误差估计

English
-------
General-purpose lightcurve fitting with built-in models (power-law, exponential,
Gaussian, etc.), custom expression support, and unified interface for both
LightcurveData and LightcurveDataset inputs.
"""


from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Callable, Dict, Literal, Optional, Sequence, Union
import warnings

import numpy as np
from astropy.modeling import Fittable1DModel, Parameter
from astropy.modeling.fitting import LMLSQFitter, TRFLSQFitter

from jinwu.ogip.data import LightcurveData
from jinwu.plotting.plotstyle import format_math_label
from jinwu.reporting.timing import render_lightcurve_fit

if TYPE_CHECKING:
    from jinwu.ogip.datasets import LightcurveDataset

__all__ = [
    "FitResult",
    "LightcurveFitter",
    "ModelRegistry",
    "PowerLawModel",
    "BrokenPowerLawModel",
    "SmoothlyBrokenPowerLawModel",
    "DoubleBrokenPowerLawModel",
    "SmoothlyDoubleBrokenPowerLawModel",
    "ExponentialModel",
    "GaussianModel",
    "ConstantModel",
    "LinearModel",
]


# ---------- 数据容器 ----------

@dataclass(slots=True)
class FitResult:
    """光变曲线拟合结果容器

    字段
    ----
    model_name : str
        模型名称
    params : np.ndarray
        最优参数值
    param_names : tuple[str, ...]
        参数名称列表
    covariance : np.ndarray | None
        协方差矩阵（若可用）
    errors : np.ndarray | None
        参数 1-sigma 误差（对称情况）
    errors_lower : np.ndarray | None
        参数下误差（非对称情况）
    errors_upper : np.ndarray | None
        参数上误差（非对称情况）
    chisq : float
        卡方值
    dof : int
        自由度
    reduced_chisq : float
        约化卡方
    success : bool
        拟合是否成功
    message : str
        拟合状态信息
    time : np.ndarray
        拟合所用时间数据
    data : np.ndarray
        拟合所用观测值
    data_err : np.ndarray | None
        拟合所用误差
    fitted_curve : np.ndarray
        模型预测值（对应 time）
    residuals : np.ndarray
        残差 (data - fitted_curve)
    model : Callable
        模型评估器，签名为 model(t, *params)，对 astropy 模型进行评估

    English
    -------
    Container for lightcurve fit results including parameters, errors,
    goodness-of-fit statistics, and residuals.
    """
    model_name: str
    params: np.ndarray
    param_names: tuple[str, ...]
    covariance: Optional[np.ndarray]
    errors: Optional[np.ndarray]
    errors_lower: Optional[np.ndarray] = None
    errors_upper: Optional[np.ndarray] = None
    chisq: float = 0.0
    dof: int = 0
    reduced_chisq: float = 0.0
    success: bool = False
    message: str = ""
    time: Optional[np.ndarray] = None
    data: Optional[np.ndarray] = None
    data_err: Optional[np.ndarray] = None
    fitted_curve: Optional[np.ndarray] = None
    residuals: Optional[np.ndarray] = None
    model: Optional[Callable] = None

    def __repr__(self) -> str:
        return (f"FitResult(model={self.model_name!r}, success={self.success}, "
                f"chisq={self.chisq:.6g}, dof={self.dof})")

    def summary(self) -> str:
        """返回拟合结果的文本摘要"""
        return render_lightcurve_fit(self)

    def evaluate(self, time: np.ndarray | float, model_func: Optional[Callable] = None) -> np.ndarray | float:
        """在给定时间点评估拟合模型

        参数
        ----
        time : array or float
            时间点
        model_func : callable, optional
            模型函数，签名为 model_func(t, *params)
            如果为 None，使用 self.model

        返回
        ----
        array or float : 模型预测值
        """
        func = model_func if model_func is not None else self.model
        if func is None:
            raise ValueError("No model function available. Provide model_func or set self.model.")

        # 确保输入是数组（模型函数通常期望数组）
        time_array = np.atleast_1d(time)
        result = func(time_array, *self.params)

        # 如果输入是标量，返回标量
        if np.isscalar(time):
            return float(result[0]) if result.size > 0 else float(result)
        return result

    def to_dict(self) -> dict:
        """JSON 安全的字典形式，用于结果落盘或结构化上报。"""
        def _optional_array(value: Optional[np.ndarray]) -> list | None:
            return None if value is None else np.asarray(value).tolist()

        return {
            "model_name": self.model_name,
            "success": self.success,
            "message": self.message,
            "param_names": list(self.param_names),
            "params": np.asarray(self.params).tolist(),
            "errors": _optional_array(self.errors),
            "errors_lower": _optional_array(self.errors_lower),
            "errors_upper": _optional_array(self.errors_upper),
            "covariance": _optional_array(self.covariance),
            "chisq": float(self.chisq),
            "dof": int(self.dof),
            "reduced_chisq": float(self.reduced_chisq),
        }

    def plot(
        self,
        *,
        model_func: Optional[Callable] = None,
        n_samples: int = 200,
        ax=None,
        figsize: Optional[tuple[float, float]] = None,
        show_residuals: bool = True,
        source_name: Optional[str] = None,
        xlabel: str = "Time (s)",
        ylabel: str = "Value",
        xscale: Literal["auto", "linear", "log"] = "auto",
        yscale: Literal["auto", "linear", "log"] = "auto",
        annotate_params: bool = True,
        annotation_loc: str = "best",
        annotation_alpha: float = 0.6,
        # 智能标签放置（可选，默认关闭以保持兼容）
        smart_labels: bool = False,
        show_norm_in_labels: bool = False,
        label_num_candidates: int = 80,
        label_padding_px: int = 3,
        label_min_gap_px: int = 2,
        label_fontsize: Optional[int] = None,
        **plot_kwargs,
    ):
        """Draw a fitted light curve and optional residuals without refitting.

        Return (main_axes, residual_axes). If ax is supplied or
        show_residuals=False, the second item is None. Each axis uses a log
        scale for strictly positive values and a linear scale otherwise.
        The parameter summary follows the legend by default. Set
        annotation_loc to a corner for a separate panel. Set ylabel to
        the measured quantity and units. Extra keywords go to errorbar.
        """
        if xscale not in ("auto", "linear", "log") or yscale not in ("auto", "linear", "log"):
            raise ValueError("Use 'auto', 'linear' or 'log' for xscale and yscale")
        try:
            import matplotlib.pyplot as plt
        except ImportError as exc:
            raise ImportError(
                "matplotlib is required for plotting; install it with `pip install matplotlib`"
            ) from exc
        from jinwu.plotting.plotstyle import (
            apply_style, fit_panel_aspect, get_style, resolve_layout, set_plot_title,
        )

        apply_style()
        palette = get_style()["palette"]
        if model_func is None:
            # 使用结果内的评估器（astropy 统一）
            model_func = self.model

        if ax is None:
            layout = resolve_layout(
                "residual" if show_residuals else "single",
                nrows=2 if show_residuals else 1, figsize=figsize,
                height_ratios=[3, 1] if show_residuals else None,
                fallback=(10, 8) if show_residuals else (10, 6),
            )
            if show_residuals:
                fig, (ax1, ax2) = plt.subplots(
                    2, 1, sharex=True, **layout["figure_kwargs"],
                    gridspec_kw=layout["gridspec_kw"],
                )
            else:
                fig, ax1 = plt.subplots(**layout["figure_kwargs"])
                ax2 = None
        else:
            ax1 = ax
            fig = ax1.get_figure()
            ax2 = None

        # 数据点（对数坐标要求正数，做掩码以避免报错）
        t_arr = np.asarray(self.time)
        y_arr = np.asarray(self.data)
        yerr_arr = np.asarray(self.data_err) if self.data_err is not None else None
        if xscale == "auto":
            xscale = "log" if np.all(t_arr > 0) else "linear"
        if yscale == "auto":
            yscale = "log" if np.all(y_arr > 0) else "linear"
        visible = np.isfinite(t_arr) & np.isfinite(y_arr)
        if xscale == "log":
            visible &= t_arr > 0
        if yscale == "log":
            visible &= y_arr > 0
        if yerr_arr is not None:
            visible &= np.isfinite(yerr_arr) & (yerr_arr >= 0)

        t_plot = t_arr[visible] if np.any(visible) else t_arr
        y_plot = y_arr[visible] if np.any(visible) else y_arr
        yerr_plot = yerr_arr[visible] if yerr_arr is not None and np.any(visible) else yerr_arr

        if "fmt" not in plot_kwargs:
            plot_kwargs["fmt"] = "o"
            if "color" not in plot_kwargs and "c" not in plot_kwargs:
                plot_kwargs["color"] = palette["data"]
        plot_kwargs.setdefault("label", "Data")
        plot_kwargs.setdefault("alpha", 0.7)
        ax1.errorbar(t_plot, y_plot, yerr=yerr_plot, **plot_kwargs)

        t_min, t_max = t_plot.min(), t_plot.max()
        if xscale == "linear":
            t_fine = np.linspace(t_min, t_max, n_samples)
        elif t_max > t_min > 0:
            t_fine = np.logspace(np.log10(t_min), np.log10(t_max), n_samples)
        else:
            t_fine = np.linspace(np.maximum(1e-12, t_arr.min()), t_arr.max(), n_samples)
        y_fine = self.evaluate(t_fine, model_func)
        ax1.plot(t_fine, y_fine, '-', color=palette["model"], label=f'Fit: {self.model_name}')

        ax1.set_xscale(xscale)
        ax1.set_yscale(yscale)
        ax1.set_ylabel(ylabel)
        legend = ax1.legend()
        detail = "unit weights" if self.data_err is None else f"χ²/dof = {self.reduced_chisq:.2f}"
        title_core = f'{self.model_name} Fit ({detail})'
        title = f'{source_name} - {title_core}' if source_name else title_core
        set_plot_title(ax1, title)

        # 可选：在图内添加一个不重叠的参数面板（mathtext 上/下标误差）
        if annotate_params and self.params is not None and self.param_names is not None:
            def _map_math_name(name: str) -> str:
                # 映射常用参数到数学符号
                if name == 'norm':
                    return r'\mathrm{norm}'
                if name.startswith('index'):
                    # index, index1, index2, index3 -> \alpha, \alpha_1, ...
                    if name == 'index':
                        return r'\alpha'
                    suffix = name.replace('index', '')
                    return rf'\alpha_{suffix}' if suffix else r'\alpha'
                if name == 't_break':
                    return r't_{\mathrm{break}}'
                if name.startswith('t_break'):
                    # t_break1, t_break2
                    suffix = name.replace('t_break', '')
                    return rf't_{{\mathrm{{break}}{suffix}}}'
                if name == 'smoothness':
                    return r'n'
                if name == 't0':
                    return r't_0'
                return rf'\mathrm{{{name}}}'

            def _format_math(name_math: str, val: float, lo: float | None, up: float | None) -> str:
                # 统一指数：当需要科学计数法时，将值与误差共同提取 10^e
                return format_math_label(name_math, val, lo, up)

            vals = np.asarray(self.params)
            names = list(self.param_names)
            if self.errors_lower is not None and self.errors_upper is not None:
                lo = np.asarray(self.errors_lower)
                up = np.asarray(self.errors_upper)
            elif self.errors is not None:
                lo = up = np.asarray(self.errors)
            else:
                lo = np.array([None]*len(vals), dtype=object)
                up = np.array([None]*len(vals), dtype=object)

            # 组装每行的 mathtext 文本
            lines = []
            for i, name in enumerate(names):
                mname = _map_math_name(name)
                v = vals[i]
                lo_i = (lo[i] if i < lo.size else None)
                up_i = (up[i] if i < up.size else None)
                lines.append(_format_math(mname, v, lo_i, up_i))
            panel_text = "\n".join(lines)

            if annotation_loc == "best":
                legend.set_title(panel_text)
            else:
                ha = 'right' if 'right' in annotation_loc else 'left'
                va = 'top' if 'upper' in annotation_loc else 'bottom'
                ax1.text(
                    0.98 if ha == 'right' else 0.02, 0.98 if va == 'top' else 0.02,
                    panel_text, transform=ax1.transAxes, ha=ha, va=va,
                    bbox=dict(boxstyle='round,pad=0.4', facecolor=plt.rcParams['axes.facecolor'],
                              alpha=annotation_alpha),
                    clip_on=False,
                )

        # 段内斜率和折断标签的排版集中在绘图模块。
        if smart_labels and self.params is not None and self.param_names is not None:
            from jinwu.plotting.plot import _place_lightcurve_fit_labels

            _place_lightcurve_fit_labels(
                ax1, self, t_plot, y_plot, yerr_plot, t_arr,
                show_norm_in_labels=show_norm_in_labels,
                label_num_candidates=label_num_candidates,
                label_padding_px=label_padding_px,
                label_min_gap_px=label_min_gap_px,
                label_fontsize=label_fontsize,
            )

        # 残差
        if show_residuals and ax2 is not None:
            ax2.errorbar(
                self.time,
                self.residuals,
                yerr=self.data_err,
                fmt='o',
                color=palette["residual"],
                alpha=0.6,
            )
            ax2.axhline(0, color=palette["reference"], linestyle='--', alpha=0.6)
            ax2.set_xscale(xscale)
            ax2.set_xlabel(xlabel)
            ax2.set_ylabel('Residuals')
        elif not show_residuals:
            ax1.set_xlabel(xlabel)

        if ax is None:
            fit_panel_aspect(ax1, figsize=figsize)

        # 返回结构与 master 一致：(ax1, ax2)；figure 用 ax1.figure 获取。
        return ax1, ax2


# ---------- Astropy 自定义模型类 ----------

class PowerLawModel(Fittable1DModel):
    """幂律模型: norm * (t/t0)^index"""
    norm = Parameter(default=1.0)
    index = Parameter(default=-1.0)
    t0 = Parameter(default=1.0, fixed=True)

    @staticmethod
    def evaluate(t, norm, index, t0):
        return norm * np.power(t / t0, index)

class BrokenPowerLawModel(Fittable1DModel):
    """分段幂律模型"""
    norm = Parameter(default=1.0)
    index1 = Parameter(default=-1.0)
    index2 = Parameter(default=-2.0)
    t_break = Parameter(default=100.0)

    @staticmethod
    def evaluate(t, norm, index1, index2, t_break):
        result = np.empty_like(t)
        mask1 = t < t_break
        mask2 = ~mask1
        result[mask1] = norm * np.power(t[mask1] / t_break, index1)
        result[mask2] = norm * np.power(t[mask2] / t_break, index2)
        return result

class SmoothlyBrokenPowerLawModel(Fittable1DModel):
    """平滑分段幂律（Willingale 2007 风格）"""
    norm = Parameter(default=1.0)
    index1 = Parameter(default=-1.0)
    index2 = Parameter(default=-2.0)
    t_break = Parameter(default=100.0)
    smoothness = Parameter(default=0.3)

    @staticmethod
    def evaluate(t, norm, index1, index2, t_break, smoothness):
        x = t / t_break
        s = smoothness
        term1 = np.power(x, -index1 * s)
        term2 = np.power(x, -index2 * s)
        return norm * np.power(term1 + term2, -1.0 / s)

class DoubleBrokenPowerLawModel(Fittable1DModel):
    """三段幂律（双折断）"""
    norm = Parameter(default=1.0)
    index1 = Parameter(default=0.0)
    index2 = Parameter(default=-2.0)
    index3 = Parameter(default=-1.0)
    t_break1 = Parameter(default=50.0)
    t_break2 = Parameter(default=200.0)

    @staticmethod
    def evaluate(t, norm, index1, index2, index3, t_break1, t_break2):
        result = np.empty_like(t)
        mask1 = t < t_break1
        mask2 = (t >= t_break1) & (t < t_break2)
        mask3 = t >= t_break2
        result[mask1] = norm * np.power(t[mask1] / t_break1, index1)
        result[mask2] = norm * np.power(t[mask2] / t_break1, index2)
        norm_late = norm * np.power(t_break2 / t_break1, index2)
        result[mask3] = norm_late * np.power(t[mask3] / t_break2, index3)
        return result

class SmoothlyDoubleBrokenPowerLawModel(Fittable1DModel):
    """平滑三段幂律（两次平滑折断）"""
    norm = Parameter(default=1e-9)
    index1 = Parameter(default=0.0)
    index2 = Parameter(default=-2.0)
    index3 = Parameter(default=-1.0)
    t_break1 = Parameter(default=50.0)
    t_break2 = Parameter(default=200.0)
    smoothness1 = Parameter(default=0.3)
    smoothness2 = Parameter(default=0.3)

    @staticmethod
    def evaluate(t, norm, index1, index2, index3, t_break1, t_break2, smoothness1, smoothness2):
        x1 = t / t_break1
        x2 = t / t_break2
        s1 = smoothness1
        s2 = smoothness2
        term1 = np.power(np.power(x1, -index1 * s1) + np.power(x1, -index2 * s1), -1.0 / s1)
        term2 = np.power(np.power(x2, -index2 * s2) + np.power(x2, -index3 * s2), -1.0 / s2)
        return norm * term1 * term2

class ExponentialModel(Fittable1DModel):
    """指数衰减模型"""
    norm = Parameter(default=1.0)
    decay = Parameter(default=0.1)
    t0 = Parameter(default=0.0)

    @staticmethod
    def evaluate(t, norm, decay, t0):
        return norm * np.exp(-decay * (t - t0))

class GaussianModel(Fittable1DModel):
    """高斯脉冲模型"""
    amplitude = Parameter(default=1.0)
    mean = Parameter(default=0.0)
    sigma = Parameter(default=1.0)

    @staticmethod
    def evaluate(t, amplitude, mean, sigma):
        return amplitude * np.exp(-0.5 * np.power((t - mean) / sigma, 2))

class ConstantModel(Fittable1DModel):
    """常数模型"""
    level = Parameter(default=1.0)

    @staticmethod
    def evaluate(t, level):
        return np.full_like(t, level)

class LinearModel(Fittable1DModel):
    """线性模型"""
    slope = Parameter(default=0.0)
    intercept = Parameter(default=0.0)

    @staticmethod
    def evaluate(t, slope, intercept):
        return slope * t + intercept


# 纯 astropy 模型实现，删除了函数式模型以统一接口


# ---------- 模型注册表 ----------

class ModelRegistry:
    """模型注册表：管理内置与自定义模型

    用法
    ----
    >>> registry = ModelRegistry()
    >>> registry.register("powerlaw", powerlaw, ["norm", "index", "t0"])
    >>> func, names = registry.get("powerlaw")
    """

    def __init__(self):
        # 注册表: 名称 -> (AstropyModelClass, param_names)
        self._models: Dict[str, tuple[type[Fittable1DModel], tuple[str, ...]]] = {}
        self._register_builtin()

    def _register_builtin(self):
        """注册内置 astropy 模型类"""
        self.register("powerlaw", PowerLawModel, ("norm", "index", "t0"))
        self.register("broken_powerlaw", BrokenPowerLawModel, ("norm", "index1", "index2", "t_break"))
        self.register("double_broken_powerlaw", DoubleBrokenPowerLawModel,
                      ("norm", "index1", "index2", "index3", "t_break1", "t_break2"))
        self.register("smoothly_broken_powerlaw", SmoothlyBrokenPowerLawModel,
                      ("norm", "index1", "index2", "t_break", "smoothness"))
        self.register("smoothly_double_broken_powerlaw", SmoothlyDoubleBrokenPowerLawModel,
                      ("norm", "index1", "index2", "index3", "t_break1", "t_break2", "smoothness1", "smoothness2"))
        self.register("exponential", ExponentialModel, ("norm", "decay", "t0"))
        self.register("gaussian", GaussianModel, ("amplitude", "mean", "sigma"))
        self.register("constant", ConstantModel, ("level",))
        self.register("linear", LinearModel, ("slope", "intercept"))

    def register(self, name: str, model_class: type[Fittable1DModel], param_names: tuple[str, ...]):
        """注册新 astropy 模型类"""
        self._models[name] = (model_class, param_names)

    def get(self, name: str) -> tuple[type[Fittable1DModel], tuple[str, ...]]:
        """获取 astropy 模型类与参数名"""
        if name not in self._models:
            raise ValueError(f"Unknown model '{name}'. Available: {list(self._models.keys())}")
        return self._models[name]

    def list_models(self) -> list[str]:
        """列出所有已注册模型"""
        return list(self._models.keys())


# 全局默认注册表
_default_registry = ModelRegistry()


# ---------- 拟合器主类 ----------

class LightcurveFitter:
    """通用光变曲线拟合器

    接受 LightcurveData、LightcurveDataset 或 (time, value[, error])。
    模型使用已注册名称或 Astropy Fittable1DModel 子类。

    >>> from jinwu.timing import LightcurveFitter
    >>> fitter = LightcurveFitter(([1, 2, 3, 4], [3, 5, 7, 9], [.2] * 4))
    >>> result = fitter.fit("linear")
    >>> print(result.summary())
    """

    def __init__(
        self,
        data: Union[
            LightcurveData,
            LightcurveDataset,
            tuple[np.ndarray, np.ndarray, Optional[np.ndarray]],
            tuple[Sequence[float], Sequence[float]],
            tuple[Sequence[float], Sequence[float], Optional[Sequence[float]]],
        ],
        registry: Optional[ModelRegistry] = None,
    ):
        """
        参数
        ----
        data : LightcurveData | LightcurveDataset
            光变曲线数据
        registry : ModelRegistry, optional
            模型注册表（默认使用全局注册表）
        """
        self.registry = registry or _default_registry
        from jinwu.ogip.datasets import LightcurveDataset

        # 统一提取时间、值、误差
        if isinstance(data, LightcurveDataset):
            self._dataset = data
            self.time = data.time
            self.value = data.value
            self.error = data.error
        elif isinstance(data, LightcurveData):
            self._dataset = None
            self.time = data.time
            self.value = data.value
            self.error = data.error
        elif isinstance(data, tuple):
            # 支持 (time, value) 或 (time, value, error) 原始数组输入
            if len(data) == 2:
                t, v = data
                e = None
            elif len(data) == 3:
                t, v, e = data
            else:
                raise TypeError("Tuple data must be (time, value) or (time, value, error)")
            self._dataset = None
            self.time = np.asarray(t, dtype=float)
            self.value = np.asarray(v, dtype=float)
            self.error = None if e is None else np.asarray(e, dtype=float)
        else:
            raise TypeError(
                f"data must be LightcurveData or LightcurveDataset, got {type(data).__name__}"
            )

        # 检查数据有效性
        if self.time.size == 0:
            raise ValueError("Empty lightcurve data")
        if self.time.size != self.value.size:
            raise ValueError("Time and value arrays must have the same length")
        if self.error is not None and self.error.size != self.time.size:
            raise ValueError("Error array must match time/value length")

    def fit(
        self,
        model: Union[str, Callable],
        p0: Optional[list[float] | np.ndarray] = None,
        param_names: Optional[tuple[str, ...]] = None,
        bounds: Optional[tuple[Sequence[float] | np.ndarray, Sequence[float] | np.ndarray]] = None,
        sigma: Optional[np.ndarray] = None,
        absolute_sigma: bool = False,
        fitter_method: Literal["lm", "trf"] = "lm",
        **kwargs,
    ) -> FitResult:
        """执行拟合

        参数
        ----
        model : str | callable
            - 若为 str：从注册表获取模型（如 "powerlaw"）
            - 若为 callable：astropy Fittable1DModel 子类
        p0 : array-like, optional
            初始参数猜测；若为 None 则尝试自动估计
        param_names : tuple[str, ...], optional
            参数名称（仅用于自定义模型类）
        bounds : 2-tuple of array-like, optional
            参数边界 (lower, upper)
        sigma : array, optional
            覆盖数据误差（默认使用 self.error）；内部会复制，不会修改原数组
        absolute_sigma : bool
            历史兼容参数。当前直接返回 Astropy 的参数协方差，此开关不做额外缩放。
        fitter_method : {"lm", "trf"}
            'lm' - Levenberg-Marquardt (LMLSQFitter，默认)
            'trf' - Trust Region Reflective (TRFLSQFitter，可选)
        **kwargs : 传递给底层拟合函数的额外参数

        返回
        ----
        FitResult : 拟合结果对象

        注记
        ----
        - 全面使用 astropy.modeling 拟合；支持 LM（默认）与 TRF
        """
        # 解析模型
        if isinstance(model, str):
            model_class, pnames = self.registry.get(model)
            model_name = model
        elif callable(model):
            # 支持用户传入自定义 astropy 模型类或可调用；若为函数，需提供 param_names
            if isinstance(model, type) and issubclass(model, Fittable1DModel):
                model_class = model
                model_name = getattr(model_class, "__name__", "custom_astropy")
                if param_names is None:
                    # 尝试从模型属性推断参数名
                    attrs = [a for a in dir(model_class) if isinstance(getattr(model_class, a), Parameter)]
                    pnames = tuple(attrs)
                else:
                    pnames = param_names
            else:
                raise TypeError("仅支持 astropy Fittable1DModel 子类或注册名称作为模型输入")
        else:
            raise TypeError("model must be str or astropy model class")

        # 准备误差
        if sigma is None:
            sigma = self.error if self.error is not None else np.ones_like(self.value)
        # Invalid measurement errors do not define a least-squares likelihood.
        # Reject them rather than inventing an uncertainty or extreme weight.
        if sigma is not None:
            sigma = np.array(sigma, dtype=float, copy=True)
            if sigma.shape != self.value.shape or np.any(~np.isfinite(sigma)) or np.any(sigma <= 0):
                raise ValueError("sigma must match the data and contain finite positive measurement errors")
        if not np.all(np.isfinite(self.time)) or not np.all(np.isfinite(self.value)):
            raise ValueError("Lightcurve fitting requires finite time and value arrays")

        # 初值估计
        if p0 is None:
            p0 = self._guess_initial_params(model_name, pnames)
        p0 = np.asarray(p0, dtype=float)

        # 边界估计：如果未提供，使用智能默认边界
        if bounds is None:
            bounds = self._get_default_bounds(model_name, pnames)

        # 统一使用 astropy 拟合
        return self._fit_astropy(
            model_class, model_name, pnames, p0, sigma, bounds,
            fitter_method, absolute_sigma, **kwargs
        )

    # 移除 SciPy 路径

    def _fit_astropy(
        self,
        model_class: type[Fittable1DModel],
        model_name: str,
        pnames: tuple[str, ...],
        p0: np.ndarray,
        sigma: np.ndarray,
        bounds: Optional[tuple],
        astropy_method: str = "lm",
        absolute_sigma: bool = False,
        **kwargs,
    ) -> FitResult:
        """使用 astropy.modeling 进行拟合

        参数
        ----
        astropy_method : str
            'lm' - Levenberg-Marquardt (LMLSQFitter, 默认)
            'trf' - Trust Region Reflective (TRFLSQFitter，可选)
        """
        try:
            # 创建模型实例并设置初始参数/边界
            model_instance = model_class()
            for i, name in enumerate(pnames):
                setattr(model_instance, name, p0[i])
                if bounds is not None:
                    param = getattr(model_instance, name)
                    min_val = bounds[0][i] if i < len(bounds[0]) else None
                    max_val = bounds[1][i] if i < len(bounds[1]) else None
                    if min_val is not None or max_val is not None:
                        param.bounds = (min_val, max_val)

            # 选择拟合器（默认 LM，可切换 TRF）
            if astropy_method == "trf":
                fitter = TRFLSQFitter()
            else:
                fitter = LMLSQFitter()
                astropy_method = "lm"

            # 执行拟合
            weights = 1.0 / sigma if sigma is not None else None
            fitted_model = fitter(model_instance, self.time, self.value, weights=weights, **kwargs)

            # 提取结果
            popt = np.array([getattr(fitted_model, name).value for name in pnames])

            # 计算误差（从协方差矩阵）。astropy 只对自由参数给出协方差，
            # 且顺序与模型参数定义顺序一致；必须按各参数的 fixed 标志
            # 对位填入，固定参数在中间时不能假设自由参数都排在前面。
            if hasattr(fitter, 'fit_info') and 'param_cov' in fitter.fit_info:
                pcov_raw = fitter.fit_info['param_cov']
                if pcov_raw is not None:
                    errors_raw = np.sqrt(np.diag(pcov_raw))
                    free_indices = [
                        i for i, name in enumerate(pnames)
                        if not getattr(fitted_model, name).fixed
                    ]
                    if errors_raw.size < len(pnames) and errors_raw.size == len(free_indices):
                        errors = np.zeros(len(pnames))
                        for free_pos, param_index in enumerate(free_indices):
                            errors[param_index] = errors_raw[free_pos]
                        pcov = np.zeros((len(pnames), len(pnames)))
                        for a, ia in enumerate(free_indices):
                            for b, ib in enumerate(free_indices):
                                pcov[ia, ib] = pcov_raw[a, b]
                    else:
                        errors = errors_raw
                        pcov = pcov_raw
                else:
                    errors = np.zeros(len(pnames))
                    pcov = None
            else:
                errors = np.zeros(len(pnames))
                pcov = None

            fitted = fitted_model(self.time)
            residuals = self.value - fitted

            # 计算卡方
            # 加权最小二乘 χ²=Σ((data-fitted)/σ)²。保留 Astropy 的协方差。
            # 参考：Bevington & Robinson 2003, Data Reduction and Error Analysis for the Physical Sciences, 3rd ed., McGraw-Hill（最小二乘与协方差缩放惯例）
            if sigma is not None:
                chisq = np.sum((residuals / sigma) ** 2)
            else:
                chisq = np.sum(residuals ** 2)

            dof = len(self.time) - len(popt)
            reduced_chisq = chisq / dof if dof > 0 else np.inf

            info = fitter.fit_info
            converged = bool(info.get('success', False))
            finite = (np.all(np.isfinite(popt)) and np.all(np.isfinite(fitted))
                      and np.all(np.isfinite(residuals)) and np.isfinite(chisq))
            success = bool(converged and finite)
            message = str(info.get('message', f"astropy {astropy_method} termination status unavailable"))
            if not finite:
                message += "; nonfinite parameters, model, residuals or fit statistic"
            if not success:
                pcov = None
                errors = np.full(len(pnames), np.nan)

        except Exception as e:
            warnings.warn(f"astropy fitting failed: {e}")
            popt = p0
            pcov = None
            errors = np.zeros(len(pnames))
            # 失败时用初值评估
            fitted = model_instance(self.time)
            residuals = self.value - fitted

            if sigma is not None:
                chisq = np.sum((residuals / sigma) ** 2)
            else:
                chisq = np.sum(residuals ** 2)

            dof = len(self.time) - len(p0)
            reduced_chisq = chisq / dof if dof > 0 else np.inf
            success = False
            message = f"astropy fitting error: {str(e)}"

        return FitResult(
            model_name=model_name,
            params=popt,
            param_names=pnames,
            covariance=pcov,
            errors=errors,
            errors_lower=None,
            errors_upper=None,
            chisq=chisq,
            dof=dof,
            reduced_chisq=reduced_chisq,
            success=success,
            message=message,
            time=self.time.copy(),
            data=self.value.copy(),
            data_err=sigma.copy() if sigma is not None else None,
            fitted_curve=fitted,
            residuals=residuals,
            # 提供一个评估器，使得 FitResult.evaluate(t, *params) 工作
            model=lambda t, *params: self._evaluate_astropy_model(model_class, pnames, params, t),
        )

    # 移除 MCMC 路径

    def _evaluate_astropy_model(self, model_class: type[Fittable1DModel], pnames: tuple[str, ...], params: Sequence[float], t: np.ndarray) -> np.ndarray:
        """辅助: 使用给定参数评估 astropy 模型类"""
        m = model_class()
        for i, name in enumerate(pnames):
            setattr(m, name, params[i])
        return m(t)

    def _guess_initial_params(self, model_name: str, param_names: tuple[str, ...]) -> np.ndarray:
        """智能初值猜测启发式

        基于数据统计量为各模型提供合理的初值估计
        """
        n = len(param_names)
        p0 = np.ones(n)

        # 数据统计量
        t_min, t_max = self.time.min(), self.time.max()
        t_mid = np.median(self.time)
        t_span = t_max - t_min
        v_mean = np.mean(self.value)
        v_max = np.max(self.value)
        v_min = np.min(self.value)

        # 估计衰减趋势（用于判断是上升还是下降）
        if len(self.time) > 1:
            # 用前20%和后20%的均值比较
            n_pts = len(self.time)
            n_early = max(1, n_pts // 5)
            early_mean = np.mean(self.value[:n_early])
            late_mean = np.mean(self.value[-n_early:])
            is_declining = early_mean > late_mean
        else:
            is_declining = True

        if model_name == "powerlaw":
            # norm, index, t0
            # index: 通常负值表示衰减，正值表示上升
            index_guess = -1.5 if is_declining else 0.5
            p0 = np.array([v_max, index_guess, 1.0])

        elif model_name == "broken_powerlaw":
            # norm, index1, index2, t_break
            # 早期较平，后期较陡
            idx1 = -0.5 if is_declining else 0.5
            idx2 = -2.0 if is_declining else 1.0
            p0 = np.array([v_max, idx1, idx2, t_mid])

        elif model_name == "double_broken_powerlaw":
            # norm, index1, index2, index3, t_break1, t_break2
            # 典型GRB: 平台期(~0) -> 快衰减(-1.5~-2.5) -> 慢衰减(-1.0)
            t1 = np.percentile(self.time, 25)
            t2 = np.percentile(self.time, 75)
            if is_declining:
                p0 = np.array([v_max, 0.0, -2.0, -1.0, t1, t2])
            else:
                p0 = np.array([v_min, 0.5, 1.5, 0.5, t1, t2])

        elif model_name == "smoothly_broken_powerlaw":
            # norm, index1, index2, t_break, smoothness
            idx1 = -0.5 if is_declining else 0.5
            idx2 = -2.0 if is_declining else 1.0
            p0 = np.array([v_max, idx1, idx2, t_mid, 0.5])

        elif model_name == "smoothly_double_broken_powerlaw":
            # norm, index1, index2, index3, t_break1, t_break2, smoothness1, smoothness2
            t1 = np.percentile(self.time, 25)
            t2 = np.percentile(self.time, 75)
            if is_declining:
                p0 = np.array([v_max, 0.0, -2.0, -1.0, t1, t2, 0.5, 0.5])
            else:
                p0 = np.array([v_min, 0.5, 1.5, 0.5, t1, t2, 0.5, 0.5])

        elif model_name == "exponential":
            # norm, decay, t0
            decay_guess = 2.0 / t_span if t_span > 0 else 0.1
            p0 = np.array([v_max, decay_guess, t_min])

        elif model_name == "gaussian":
            # amplitude, mean, sigma
            sigma_guess = t_span / 6.0  # ~3-sigma覆盖
            p0 = np.array([v_max - v_min, t_mid, sigma_guess])

        elif model_name == "constant":
            # level
            p0 = np.array([v_mean])

        elif model_name == "linear":
            # slope, intercept
            if len(self.time) > 1:
                slope = (self.value[-1] - self.value[0]) / (self.time[-1] - self.time[0])
            else:
                slope = 0.0
            intercept = v_mean - slope * t_mid
            p0 = np.array([slope, intercept])

        return p0

    def _get_default_bounds(self, model_name: str, param_names: tuple[str, ...]) -> tuple:
        """为各模型生成智能默认边界

        参数
        ----
        model_name : str
            模型名称
        param_names : tuple[str, ...]
            参数名称列表

        返回
        ----
        bounds : tuple of (lower, upper)
            参数下界和上界的元组

        注记
        ----
        幂律指数范围统一设为 [-10, 3]，覆盖常见天体物理情况
        """
        t_min, t_max = self.time.min(), self.time.max()
        v_min, v_max = self.value.min(), self.value.max()
        v_range = v_max - v_min
        t_range = t_max - t_min

        # 振幅/归一化的通用边界：从 0 到无穷
        norm_lower = 0.0
        norm_upper = np.inf

        # 时间参数的通用边界
        t_lower = max(t_min * 0.1, t_min - t_range)
        t_upper = min(t_max * 10, t_max + t_range)

        # 幂律指数边界：[-10, 3] 覆盖绝大多数情况
        index_lower = -10.0
        index_upper = 3.0

        if model_name == "powerlaw":
            # norm, index, t0
            lower = [norm_lower, index_lower, 1e-10]
            upper = [norm_upper, index_upper, np.inf]

        elif model_name == "broken_powerlaw":
            # norm, index1, index2, t_break
            lower = [norm_lower, index_lower, index_lower, t_min]
            upper = [norm_upper, index_upper, index_upper, t_max]

        elif model_name == "double_broken_powerlaw":
            # norm, index1, index2, index3, t_break1, t_break2
            # 确保 t_break2 > t_break1
            t_mid = (t_min + t_max) / 2
            lower = [norm_lower, index_lower, index_lower, index_lower, t_min, t_mid]
            upper = [norm_upper, index_upper, index_upper, index_upper, t_mid, t_max]

        elif model_name == "smoothly_broken_powerlaw":
            # norm, index1, index2, t_break, smoothness
            lower = [norm_lower, index_lower, index_lower, t_min, 0.01]
            upper = [norm_upper, index_upper, index_upper, t_max, 5.0]

        elif model_name == "smoothly_double_broken_powerlaw":
            # norm, index1, index2, index3, t_break1, t_break2, smoothness1, smoothness2
            t_mid = (t_min + t_max) / 2
            lower = [norm_lower, index_lower, index_lower, index_lower, t_min, t_mid, 0.01, 0.01]
            upper = [norm_upper, index_upper, index_upper, index_upper, t_mid, t_max, 5.0, 5.0]

        elif model_name == "exponential":
            # norm, decay, t0
            lower = [0.0, 0.0, t_lower]
            upper = [norm_upper, 100.0 / (t_range if t_range > 0 else 1.0), t_upper]

        elif model_name == "gaussian":
            # amplitude, mean, sigma
            lower = [0.0, t_min, 0.0]
            upper = [norm_upper * 2, t_max, t_range * 2]

        elif model_name == "constant":
            # level
            lower = [-np.inf]
            upper = [np.inf]

        elif model_name == "linear":
            # slope, intercept
            # 允许任意斜率和截距
            lower = [-np.inf, -np.inf]
            upper = [np.inf, np.inf]

        else:
            # 未知模型：返回无约束边界
            n = len(param_names)
            lower = [-np.inf] * n
            upper = [np.inf] * n

        return (lower, upper)

    # 删除对数空间拟合（SciPy）路径，全面改为 astropy

    def plot_fit(
        self,
        result: FitResult,
        *,
        model_func: Optional[Callable] = None,
        n_samples: int = 200,
        ax=None,
        figsize: Optional[tuple[float, float]] = None,
        show_residuals: bool = True,
        source_name: Optional[str] = None,
        xlabel: str = "Time (s)",
        ylabel: str = "Flux (erg/cm2/s)",
        annotate_params: bool = True,
        annotation_loc: str = "upper right",
        annotation_alpha: float = 0.6,
        # 智能标签放置（可选，默认关闭以保持兼容）
        smart_labels: bool = False,
        show_norm_in_labels: bool = False,
        label_num_candidates: int = 80,
        label_padding_px: int = 3,
        label_min_gap_px: int = 2,
        label_fontsize: Optional[int] = None,
        **plot_kwargs,
    ):
        """Plot a completed fit. Equivalent to result.plot with the legacy flux label."""
        plot_kwargs.setdefault("xscale", "log")
        plot_kwargs.setdefault("yscale", "log")
        return result.plot(
            model_func=model_func, n_samples=n_samples, ax=ax, figsize=figsize,
            show_residuals=show_residuals, source_name=source_name, xlabel=xlabel, ylabel=ylabel,
            annotate_params=annotate_params, annotation_loc=annotation_loc,
            annotation_alpha=annotation_alpha, smart_labels=smart_labels,
            show_norm_in_labels=show_norm_in_labels, label_num_candidates=label_num_candidates,
            label_padding_px=label_padding_px, label_min_gap_px=label_min_gap_px,
            label_fontsize=label_fontsize, **plot_kwargs,
        )
