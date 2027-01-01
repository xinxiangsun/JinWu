"""Count likelihoods and fixed-shape amplitude fits for Poisson and Gaussian backgrounds."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import math
from typing import Any

import numpy as np
from scipy.linalg import cho_solve
from scipy.optimize import brentq, minimize, minimize_scalar
from scipy.special import xlogy

from ._counts import _onoff_profile_background, _poisson_relative_loglike, _positive_root
from .upperlimit import OneSidedLevel


# ============================================================================
# Poisson TS 归一化快速拟合（移植自 HEASoft burstcube 的 FastNormFit）
# 方法：固定背景的 Poisson 似然比（Cash C-stat 差分）快速拟合；欠涨分支按 Taylor 展开
#       修正原实现的 TS 符号（parabola 极大值处 TS = -dts0^2/(2*ddts0) > 0，原版为负、已验证错误）；
#       Newton 收敛判据收紧为 norm>0 且 |step/norm|<tol（原版 step/norm<tol 会被任何负步长
#       立即误判收敛，已对照 burstcube 原文件核验）；
#       upper_limit 解 TS(N_up) = TS_best - DeltaTS，DeltaTS 取 chi^2(1) 分位数（XSPEC 惯例，90% -> 2.7055）
# 关键式：TS(N) = 2 * sum_i [ d_i * ln((b_i + N e_i)/b_i) - N e_i ]
# 参考：Cash, 1979, ApJ 228, 939 (doi:10.1086/156922)；HEASoft 6.37 burstcube/lib/fast_norm_fit.py；
#       XSPEC 12 Manual "error"（delta=2.706 = chi2.ppf(0.90,1)）；Wilks, 1938, Ann. Math. Statist. 9, 60
# ============================================================================


class FastNormFit:
    """固定背景上的源归一化 Poisson 似然比（TS）快速拟合。

    移植自 HEASoft 6.37 ``burstcube/lib/fast_norm_fit.py``（纯 numpy，无 GDT 依赖），
    相对原版做了两点改进：全面向量化（原版逐道 Python 循环）；欠涨分支的 TS
    按 Taylor 展开取正确符号（原实现符号为负）。

    似然比定义为（对全部道/时间 bin 求和）

    .. math::

        TS(N) = 2 \\sum_i \\left[ d_i \\ln\\frac{b_i + N e_i}{b_i} - N e_i \\right]

    其中 ``d`` 为观测计数，``b`` 为固定的背景预期计数，``e`` 是单位归一化的预期
    超出计数（即总超出计数恰为 ``N``）。数学性质：

    - ``TS(N)`` 具有任意阶解析导数（见 :meth:`dts`），Newton 法从 ``N=0`` 出发保证收敛；
    - 欠涨情形（``dTS(0) < 0``，背景向上涨落）走解析分支，无需迭代；
    - 归一化误差由 ``ΔTS=1`` 抛物线近似给出，仅在渐近（高斯）区有效；
      ``TS`` 与 ``norm`` 本身在 Poisson 区仍然有效。

    假设背景固定不参与浮动（背景估计误差远小于背景自身涨落）。典型用途：
    瞬变源搜索的定量确认、弱源流量与泊松精确区上限（见 :meth:`upper_limit`）。

    参数
    ----
    data : array
        观测计数（逐道或逐时间 bin）。
    bkg : array
        背景预期计数，与 ``data`` 同形，每个元素必须 > 0。
    unit_excess : array
        单位归一化的预期超出计数（如源模型计数模板），与 ``data`` 同形。
    max_iter / conv_frac_tol / zero_ts_tol / allow_negative :
        迭代与数值容差参数，含义同原实现；``allow_negative`` 仅在渐近区有意义。
    """

    def __init__(
        self,
        data: Sequence[float] | np.ndarray,
        bkg: Sequence[float] | np.ndarray,
        unit_excess: Sequence[float] | np.ndarray,
        *,
        max_iter: int = 1000,
        conv_frac_tol: float = 1e-3,
        zero_ts_tol: float = 1e-5,
        allow_negative: bool = False,
    ) -> None:
        self.data = np.asarray(data, dtype=float).ravel()
        self.bkg = np.asarray(bkg, dtype=float).ravel()
        self.unit_excess = np.asarray(unit_excess, dtype=float).ravel()
        if not (self.data.size == self.bkg.size == self.unit_excess.size):
            raise ValueError("data, bkg, unit_excess 必须等长")
        if self.data.size == 0:
            raise ValueError("data 不能为空")
        if np.any(self.bkg <= 0.0):
            raise ValueError("bkg 的每个元素必须 > 0")
        if np.any(self.unit_excess < 0.0):
            raise ValueError("unit_excess 不能为负")
        self.max_iter = int(max_iter)
        self.conv_frac_tol = float(conv_frac_tol)
        self.zero_ts_tol = float(zero_ts_tol)
        self.allow_negative = bool(allow_negative)

    def ts(self, norm: float | np.ndarray) -> float | np.ndarray:
        """计算给定归一化处的似然比 ``TS(N)``（支持标量或数组广播）。

        用 ``log1p(e/b)`` 计算 ``ln((b+e)/b)``，避免弱源时 ``e≪b`` 的舍入损失。
        ``d=0`` 的道由统一公式自然给出 ``-e`` 项（``d·log1p`` 为 0），无需分支。
        """
        norm_arr = np.asarray(norm, dtype=float)
        # e 的形状: norm 各维 + 道维；对道求和得每个 norm 的 TS
        e = norm_arr[..., np.newaxis] * self.unit_excess
        term = self.data * np.log1p(e / self.bkg) - e
        out = 2.0 * term.sum(axis=-1)
        return float(out) if out.ndim == 0 else out

    def dts(self, norm: float | np.ndarray, order: int = 1) -> float | np.ndarray:
        """``TS`` 对归一化的 ``order`` 阶解析导数（任意阶）。

        一阶：``2 [Σ d_i e_i/(b_i+e_i) - Σ e_i]``（``e_i`` 为单位超出）；
        高阶：``2 (-1)^{n-1} (n-1)! Σ d_i (e_i/(b_i+e_i))^n``。
        """
        if order < 1:
            raise ValueError("order 必须 >= 1")
        norm_arr = np.asarray(norm, dtype=float)
        e = norm_arr[..., np.newaxis] * self.unit_excess
        frac = self.unit_excess / (self.bkg + e)
        if order == 1:
            out = 2.0 * ((self.data * frac).sum(axis=-1) - self.unit_excess.sum())
        else:
            out = (
                2.0
                * ((-1.0) ** (order - 1))
                * math.factorial(order - 1)
                * (self.data * frac**order).sum(axis=-1)
            )
        return float(out) if out.ndim == 0 else out

    def solve(self) -> tuple[float, float, float, bool]:
        """求最大 TS、最佳归一化及其误差（``ΔTS=1``）。

        返回 ``(ts, norm, norm_err, failed)``；``failed=False`` 表示结果可信。
        欠涨时：不允许负归一化则解析给出 ``TS=0, norm=0`` 及单侧误差；
        ``allow_negative=True`` 时用 Taylor 展开解析外推（仅渐近区有效）。
        """
        dts0 = float(self.dts(0.0, 1))

        if dts0 < 0.0:
            # 欠涨：背景向上涨落，最优归一化在边界附近，解析处理。
            ddts0 = float(self.dts(0.0, 2))
            if self.allow_negative:
                # TS ≈ dts0*N + ddts0*N^2/2，极值点 N* = -dts0/ddts0
                norm = -dts0 / ddts0
                ts = -0.5 * dts0 * dts0 / ddts0
                norm_err = math.sqrt(-2.0 / ddts0)
            else:
                ts = 0.0
                norm = 0.0
                if ddts0 == 0.0:
                    norm_err = -1.0 / dts0
                else:
                    # 由 DeltaTS=1 的抛物线方程解出单侧 1sigma 误差：欠涨时 TS_best=TS(0)=0
                    # 且 TS(N) 随 N 单调下降，故方程为 TS(N) = TS_best - 1 = -1（非 TS(N)=1；
                    # 同原实现；已数值验证 parabola TS(err) = -1.000000）
                    norm_err = -(math.sqrt(dts0 * dts0 - 2.0 * ddts0) + dts0) / ddts0
            return (ts, norm, norm_err, False)  # 解析结果，永不失败

        # 过涨：Newton 法（从 N=0 出发保证收敛）
        norm = 0.0
        converged = False
        iteration = 0
        while not converged and iteration < self.max_iter:
            step = -float(self.dts(norm, 1)) / float(self.dts(norm, 2))
            norm += step
            if norm > 0.0 and abs(step / norm) < self.conv_frac_tol:
                converged = True
            iteration += 1

        # 补一步 Halley 法，消除 Newton 在有限迭代下的残余偏置（同原实现）
        f = float(self.dts(norm, 1))
        fp = float(self.dts(norm, 2))
        fpp = float(self.dts(norm, 3))
        denom = 2.0 * fp * fp - f * fpp
        if denom != 0.0:
            norm -= 2.0 * f * fp / denom

        ts = float(self.ts(norm))
        norm_err = math.sqrt(-2.0 / float(self.dts(norm, 2)))
        failed = (norm < 0.0) or (iteration >= self.max_iter)
        if ts < -self.zero_ts_tol:
            failed = True  # 解析上 TS>=0，明显为负说明数值异常
        elif ts < 0.0:
            ts = 0.0  # 视为数值噪声
        return (ts, norm, norm_err, failed)

    def upper_limit(self, confidence: float = 0.9) -> tuple[float, float]:
        """泊松精确区的归一化上限：解 ``TS(N_up) = TS_best - ΔTS``。

        ``ΔTS`` 采用 XSPEC 惯例取 ``confidence`` 对应的卡方分位数（双侧中心区间，
        单侧使用时即上限判据），默认 90% → ``ΔTS=2.7055``。求解用 Brent 法，
        从最佳归一化向右单调下降段搜根，不依赖渐近近似，低计数区同样有效。

        返回 ``(norm_upper, delta_ts)``；欠涨（最佳归一化为 0）时从 0 起算。
        """
        from scipy.stats import chi2

        if not 0.0 < confidence < 1.0:
            raise ValueError("confidence 必须在 (0, 1) 内")
        delta_ts = float(chi2.ppf(confidence, df=1))

        _ts_best, norm_best, _err, _failed = self.solve()
        ts_best = float(self.ts(max(norm_best, 0.0)))

        def _f(n: float) -> float:
            # _f 在 lo 处为 +delta_ts > 0，随 N 单调下降，根即上限。
            return float(self.ts(n)) - ts_best + delta_ts

        lo = max(norm_best, 0.0)
        if _f(lo) <= 0.0:
            return (lo, delta_ts)  # 已在阈值之下（理论上 _f(lo)=delta_ts>0，不会进入）
        # 从抛物线近似的 20σ 处起步，倍增直到 _f 变负（即 TS 跌破阈值）
        norm_err = max(float(_err) if math.isfinite(float(_err)) else 0.0, 1e-6)
        hi = lo + max(20.0 * norm_err, 1.0)
        for _ in range(100):
            if _f(hi) < 0.0:
                break
            hi *= 2.0
        else:
            raise RuntimeError("FastNormFit.upper_limit: 未能定位上限搜索区间")
        return (float(brentq(_f, lo, hi, xtol=1e-10)), delta_ts)


@dataclass(frozen=True, slots=True)
class _PreparedObservation:
    name: str
    source_counts: np.ndarray
    unit_source_counts: np.ndarray
    background_counts: np.ndarray | None
    alpha: np.ndarray | None
    background_model: np.ndarray | None
    background_sigma: np.ndarray | None
    background_covariance: np.ndarray | None
    background_cholesky: tuple[np.ndarray, bool] | None
    background_covariance_condition: float | None
    exposure_s: float | None
    response_path: str | None
    arf_path: str | None
    metadata: Mapping[str, Any]


@dataclass(frozen=True, slots=True)
class _ProfileFitState:
    amplitude_mle: float
    maximum_loglike: float
    amplitude_scale: float
    fit_statistic: float
    null_statistic: float


def _canonical_background_likelihood(name: str) -> str:
    """Map public likelihood labels to the internal likelihood engine.

    ``gaussian_net_rate`` is the semantic label used by the BAT survey rate
    product, while ``poisson_gaussian_profile`` describes a source-Poisson,
    Gaussian-background nuisance profile used by GBM/GECAM.  The generic
    count-spectrum engine historically called both paths ``gaussian_model``;
    retaining that internal key keeps older callers and serialized configs
    compatible while preserving the explicit public provenance label.
    """
    aliases = {
        "gaussian_net_rate": "gaussian_model",
        "poisson_gaussian_profile": "gaussian_model",
    }
    return aliases.get(str(name), str(name))


class _ProfileLikelihood:
    def __init__(
        self, observations: Sequence[_PreparedObservation], likelihood: str | Sequence[str],
    ):
        self.observations = tuple(observations)
        names = (likelihood,) * len(observations) if isinstance(likelihood, str) else likelihood
        if not observations or len(names) != len(observations):
            raise ValueError("Supply a background likelihood for each count spectrum")
        self._terms = tuple(zip(
            self.observations, map(_canonical_background_likelihood, names), strict=True,
        ))
        kinds = {kind for _, kind in self._terms}
        self.likelihood = self._terms[0][1] if len(kinds) == 1 else "mixed"

    def loglike(self, amplitude: float) -> float:
        """Log likelihood with the historical data-only constant restored."""
        return self.relative_loglike(amplitude) + self.saturated_loglike()

    def relative_loglike(self, amplitude: float) -> float:
        """Use the saturated count likelihood as a common zero for all shapes."""
        amplitude = float(amplitude)
        if not math.isfinite(amplitude) or amplitude < 0:
            return -math.inf
        total = 0.0
        for observation, kind in self._terms:
            signal = amplitude * observation.unit_source_counts
            if kind == "poisson_onoff":
                total += _onoff_profile_loglike(observation, signal)
            elif kind == "gaussian_model":
                total += _gaussian_background_profile_loglike(observation, signal)
            elif kind == "known_background":
                assert observation.background_model is not None
                total += _poisson_relative_loglike(
                    observation.source_counts,
                    signal + observation.background_model,
                )
            else:  # pragma: no cover - config validation protects this
                raise ValueError(f"Unsupported background likelihood: {kind}")
        return float(total)

    # 方法：Cash C-stat 与似然比检验统计量：fit_statistic = 2*(lnL_saturated - lnL_max)（C-stat 定义），
    #       null_statistic = 2*(lnL_max - lnL(0)) = TS（振幅边界 0 处的似然比；sqrt(TS) 即单侧显著度）；
    #       关键式：C = 2*(lnL_sat - lnL_max)；TS = DeltaC(A=0)
    # 参考：Cash, 1979, ApJ 228, 939 (doi:10.1086/156922)；
    #       Cowan, Cranmer, Gross & Vitells, 2011, Eur. Phys. J. C 71, 1554 (arXiv:1007.1727) Eq.(55)：Z = sqrt(q0)
    def fit(self) -> _ProfileFitState:
        scale = _amplitude_scale(self.observations)
        # Work in units of the estimated amplitude. An absolute tolerance in
        # model units can exceed the entire confidence set after rescaling.
        high = 4.0
        for _ in range(12):
            candidate = minimize_scalar(
                lambda value: -self.relative_loglike(float(value) * scale),
                bounds=(0.0, high),
                method="bounded",
                options={"xatol": 1e-11},
            )
            if not candidate.success:
                raise RuntimeError(f"Amplitude optimization failed: {candidate.message}")
            if candidate.x < 0.95 * high:
                break
            high *= 4.0
        else:
            raise RuntimeError("Could not bracket the profile-likelihood amplitude maximum")
        amplitude = float(candidate.x) * scale
        loglike = self.relative_loglike(amplitude)
        if not math.isfinite(loglike):
            raise RuntimeError("Amplitude optimization produced a non-finite likelihood")
        boundary_loglike = self.relative_loglike(0.0)
        if boundary_loglike >= loglike - max(1e-10, 8 * math.ulp(loglike)):
            amplitude = 0.0
            loglike = boundary_loglike
        return _ProfileFitState(
            amplitude_mle=amplitude,
            maximum_loglike=self.saturated_loglike() + loglike,
            amplitude_scale=scale,
            fit_statistic=max(0.0, -2.0 * loglike),
            null_statistic=max(0.0, 2.0 * (loglike - boundary_loglike)),
        )

    def fit_amplitude(self) -> tuple[float, float]:
        """Compatibility wrapper returning the fitted amplitude and log likelihood."""
        state = self.fit()
        return state.amplitude_mle, state.maximum_loglike

    def delta_stat(self, amplitude: float, fit_state: _ProfileFitState) -> float:
        value = -2.0 * self.relative_loglike(amplitude) - fit_state.fit_statistic
        tolerance = max(1e-8, 16 * math.ulp(fit_state.fit_statistic))
        if value < -tolerance:
            raise RuntimeError(
                "Profile likelihood exceeds the stored maximum; amplitude optimization "
                "and likelihood scan are inconsistent"
            )
        return max(0.0, float(value))

    # 方法：profile-likelihood 单侧观测上限：解 DeltaC(A_up) = level.delta_stat（brentq 在单调下降段求根）；
    #       关键式：DeltaC(A_up) = 2*(lnL_max - lnL(A_up)) = z^2，z = Phi^-1(CL_one_sided)；
    #       边界（A >= 0）下 DeltaC ~ 0.5*delta_0 + 0.5*chi^2_1（Chernoff），临界值仍为 z^2
    # 参考：Wilks, 1938, Ann. Math. Statist. 9, 60；Chernoff, 1954, Ann. Math. Statist. 25, 573；
    #       Cowan, Cranmer, Gross & Vitells, 2011, Eur. Phys. J. C 71, 1554 (arXiv:1007.1727) Eq.(61)
    def upper_bound(
        self,
        level: OneSidedLevel,
        *,
        fit_state: _ProfileFitState | None = None,
    ) -> tuple[float, float, float, float]:
        state = self.fit() if fit_state is None else fit_state

        def crossing(value: float) -> float:
            return self.delta_stat(value * state.amplitude_scale, state) - level.delta_stat

        lower = state.amplitude_mle / state.amplitude_scale
        upper = max(lower + 1.0, 2.0 * lower)
        for _ in range(80):
            value = crossing(upper)
            if math.isfinite(value) and value >= 0:
                break
            upper *= 2.0
        else:
            raise RuntimeError("Could not bracket the profile-likelihood upper bound")

        amplitude_upper = state.amplitude_scale * brentq(crossing, lower, upper, xtol=1e-12, rtol=1e-10)
        return (
            state.amplitude_mle,
            amplitude_upper,
            state.fit_statistic,
            state.null_statistic,
        )

    def detection_statistic(self) -> float:
        return self.fit().null_statistic

    def saturated_loglike(self) -> float:
        """Return the data-only saturated log likelihood, omitting constants."""
        total = 0.0
        for observation, kind in self._terms:
            counts = observation.source_counts
            total += float(np.sum(xlogy(counts, counts) - counts))
            if kind == "poisson_onoff":
                off = observation.background_counts
                total += float(np.sum(xlogy(off, off) - off))
        return total


def _onoff_profile_loglike(observation: _PreparedObservation, signal: np.ndarray) -> float:
    assert observation.background_counts is not None and observation.alpha is not None
    background = _onoff_profile_background(
        observation.source_counts,
        observation.background_counts,
        observation.alpha,
        signal,
    )
    return _poisson_relative_loglike(
        observation.source_counts, signal + observation.alpha * background
    ) + _poisson_relative_loglike(observation.background_counts, background)


def _gaussian_background_profile_loglike(
    observation: _PreparedObservation,
    signal: np.ndarray,
) -> float:
    """Profile a nonnegative background with a Gaussian measurement.

    For independent errors the score gives b² + (s + v - m)b =
    v*n - (v - m)*s, where v is the variance and m the measured background.
    Solve directly for b to retain small backgrounds even at large s.
    See Rolke, López & Conrad (2005), arXiv:physics/0403059.
    """
    counts = observation.source_counts
    measured = observation.background_model
    assert measured is not None
    sigma = observation.background_sigma
    variance = sigma**2 if sigma is not None else np.diag(observation.background_covariance)
    offset = variance - measured
    initial = _positive_root(
        1.0, signal + offset, np.maximum(0.0, counts * variance - signal * offset),
    )
    if sigma is not None:
        penalty = 0.5 * np.sum(((measured - initial) / sigma) ** 2)
        return _poisson_relative_loglike(counts, signal + initial) - float(penalty)

    cholesky = observation.background_cholesky
    assert cholesky is not None
    # Scale by local curvature. Use an analytic gradient because a numerical
    # difference can step into a zero Poisson mean with positive counts.
    ratio = np.divide(np.sqrt(counts), signal + initial, out=np.zeros_like(signal), where=counts > 0)
    scale = 1 / np.sqrt(1 / variance + ratio**2)
    start = initial / scale
    lower = np.where((signal == 0) & (counts > 0), start * np.finfo(float).eps, 0.0)

    def objective(x):
        background = x * scale
        mean = signal + background
        difference = background - measured
        solved = cho_solve(cholesky, difference, check_finite=False)
        value = 0.5 * (difference @ solved) - _poisson_relative_loglike(counts, mean)
        gradient = 1.0 - np.divide(counts, mean, out=np.zeros_like(mean), where=counts > 0)
        return value, (gradient + solved) * scale

    fitted = minimize(
        objective, start, method="L-BFGS-B", jac=True, bounds=[(v, None) for v in lower],
        options={"ftol": 1e-16, "gtol": 1e-9, "maxls": 60},
    )
    # A relative change in the objective can be small far from the optimum.
    # Check first-order stationarity including components on the lower bound.
    residual = np.max(np.abs(np.minimum(fitted.x - lower, fitted.jac)))
    if not fitted.success or not residual <= 1e-5:
        raise RuntimeError(
            f"Gaussian background profiling failed: {fitted.message} (projected gradient {residual:g})"
        )
    return -float(fitted.fun)


def _amplitude_scale(observations: Sequence[_PreparedObservation]) -> float:
    """Estimate a common normalization scale using each prepared background."""
    template_total = sum(float(np.sum(item.unit_source_counts)) for item in observations)
    if not 0 < template_total < math.inf:
        raise ValueError("The combined source count template must be positive and finite")
    excess = 0.0
    noise_counts = 0.0
    for observation in observations:
        source_total = float(np.sum(observation.source_counts))
        if observation.background_counts is not None:
            assert observation.alpha is not None
            estimated_background = float(
                np.sum(observation.alpha * observation.background_counts)
            )
        else:
            assert observation.background_model is not None
            estimated_background = float(np.sum(np.maximum(observation.background_model, 0.0)))
        excess += source_total - estimated_background
        noise_counts += source_total + estimated_background
    scale = max(excess, math.sqrt(max(1.0, noise_counts))) / template_total
    if not 0 < scale < math.inf:
        raise ValueError("Rescale the model normalization to a finite amplitude scale")
    return scale
