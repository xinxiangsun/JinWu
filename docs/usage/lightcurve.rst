光变拟合
============

已有脉冲想先看一个完整例子，可直接打开 :ref:`拟合与残差 <quick-fit>`。
还没决定拟合哪一种模型时，可先用 ``jw.pulse`` 测半高全宽。

.. list-table:: 按数据形式选择入口
   :header-rows: 1
   :widths: 32 41 27

   * - 手上的数据
     - 调用
     - 读取结果
   * - 采样时刻、数值、标准差
     - ``fit = jw.fit_lc(t, y, dy, model="linear")``
     - ``fit.summary()``
   * - 已扣背景的单脉冲光变对象
     - ``p = jw.pulse(curve)``
     - ``p.status``、``p.fwhm``
   * - 对齐的源区、背景区光变文件
     - ``net = jw.net_lc(src, bkg, alpha=scale)``
     - ``net.net_rate``、``net.net_error``
   * - 起止时间、观测值、两侧误差和有效曝光
     - ``fit = jw.fit_binned_lc(bins, model=model, gtis=gtis)``
     - ``fit.summary``、``fit.predictions``

上表均先执行 ``import jinwu as jw``。``fit_lc`` 的 ``summary()`` 是方法，
``fit_binned_lc`` 的 ``summary`` 是字典。分箱示例见 :doc:`afterglow`。

从数组或已有光变拟合
--------------------

``jw.fit_lc(time, value, error, model=...)`` 可直接使用数组。时间裸数为秒，
时间量转换为秒，误差换算到观测值的单位。标量误差应用于每个点。
传 ``jw.read_lc`` 或 ``jw.net_lc`` 的结果时，直接用 ``jw.fit_lc(curve, model=...)``。
沿用光变对象的时间原点，净光变使用扣背景后的率和传播误差。
没有任何误差输入时，后端使用等权重。``jw.fit_lc`` 不把单位权重画成数据误差棒，
表中相应的参数误差标为 ``unit_weights``，它们假设散布为一个观测值单位。
给定的误差必须为正有限值。时间箱较宽或活曝光不连续时，使用
``jw.fit_binned_lc(bins, model=..., gtis=...)`` 显式按曝光积分。

``jw.net_lc(source, background, alpha=...)`` 要求源和背景光变的时间参考、时间箱与
曝光比例相同。读取变宽时间箱时优先使用 ``TIMEDEL`` 列。对 ``COUNTS`` 数据，
先按每箱有效曝光换算计数率和误差，再扣除 ``alpha`` 倍的背景计数率。
这里的 ``alpha`` 是计数率缩放因子。两个独立测量的方差按 ``var_on + alpha**2 * var_off`` 合并。

新入口默认 ``method="trf"``。复现原有 ``LightcurveFitter.fit`` 默认设置时，
改用 ``method="lm"``。旧参数 ``absolute_sigma`` 保留兼容，两种写法都直接使用
Astropy 返回的协方差，不因该参数再做缩放。

复现历史结果时，请同时记录拟合方法、初值、参数边界和 NumPy、SciPy、Astropy 版本。
`Astropy 8.0.2 <https://docs.astropy.org/en/stable/changelog.html#version-8-0-2-2026-10-15>`_
修正了非线性拟合器估计雅可比矩阵时使用的差分步长。模型使用数值导数时，
升级前后的最优参数和协方差可能略有变化。比较新旧入口时请使用同一环境。

选择模型与后端
--------------

``LightcurveFitter`` 接受 ``LightcurveData``、``LightcurveDataset`` 或
``(time, value, error)`` 数组，支持 Astropy ``Fittable1DModel`` 子类。
注册表提供 powerlaw、broken/double-broken/smoothly-broken powerlaw、
exponential、gaussian、constant 和 linear。
默认 ``lm`` 与 ``trf`` 适用性不同；有参数边界时显式选择合适后端并核查诊断。

可运行示例
------------

这里的下降幂律为合成输入，内置模型使用 ``norm * (t/t0)**index``，
所以下降对应负 index。

.. code-block:: python

   import numpy as np
   import jinwu as jw

   t = np.logspace(-1, 1, 30)
   y = 100.0 * t**(-1.5)
   error = np.full(t.size, 0.5)
   result = jw.fit_lc(
       t, y, error, model="powerlaw", p0=[90.0, -1.4, 1.0],
       bounds=([0.0, -5.0, 0.1], [np.inf, 0.0, 10.0]),
   )
   assert np.all(np.isfinite(result.params))
   assert np.isfinite(result.chisq)
   print(result.summary())
   ax, ax_res = result.plot(ylabel="Rate (counts/s)")
   jw.save_figure(ax.figure, "fit.png")

内置 ``powerlaw`` 固定参考时刻 ``t0``，上例取 1 s。不能将它当作自由参数的测量值。

.. warning::

   0.2.2 起 ``result.success`` 同时核验后端收敛与有限模型/统计量；非法误差会抛出异常。
   检查警告、有限数值、残差、边界、参数退化和模型域；需要科学区间时不能仅依赖
   局部 covariance。净计数的负值应保留，幂律的有效时间域需单独选择。

结果与绘图
------------

``param_names`` / ``params`` 给出对应参数，``errors`` / ``covariance`` 可能不可用。
``summary()``、``evaluate(t)`` 和 ``to_dict()`` 用于查看、预测和保存。
``result.plot()`` 返回 ``(ax, ax_res)``，figure 为 ``ax.figure``。各轴只在数据全为
正值时默认使用对数刻度。可用 ``xscale="linear"`` 或 ``yscale="linear"`` 手动选择。
参数默认跟随图例，``annotation_loc="upper right"`` 可单独指定位置。
原有 ``fitter.plot_fit(result)`` 保持双对数坐标和独立参数框。
多对象叠加与 panel 见 :doc:`visualization`。

平滑双幂律有五个参数 ``norm, index1, index2, t_break, smoothness``，
bounds 和 p0 均须按该顺序给出五项；不能照搬普通 broken powerlaw 的四项边界。
API：:mod:`jinwu.timing.fit`。


重分箱
------

给 ``EventData`` 做 ``rebin()`` 会为事件行添加时间箱标签。从已有事件直接生成
计数光变时，调用 ``jinwu.timing.rebin_events_to_lightcurve(event, binsize)``。
若需按天区提取，则可先在 XSELECT 会话中应用区域，再调用 ``extract_lightcurve()``。

``curve.rebin(binsize, event_path="screened.evt")`` 会验证提供的 EVT 是否匹配原光变的
筛选与曝光。通过事件提取生成的光变也可携带源事件。匹配时按事件时间重新计数，
可请求比旧箱更窄的宽度。从磁盘重读独立 LC 时，请显式提供匹配的 EVT 路径。

只有光变时，默认使用 HEASoft ``lcurve``。若外部工具不可用或无法表达请求的网格，
``backend="auto"`` 会提示并由 Python 按旧箱中心归箱。每个有曝光的旧箱整体进入一个
新箱。计数和有效曝光相加，独立误差按方差相加，计数率用总计数除以总曝光。
非整数倍箱宽下，有效曝光可能超过新箱的几何宽度。``empty_bin="nan"`` 可将无曝光
的输出箱标记为 NaN。请求比最长旧箱更窄时，需要匹配的 EVT。每次重分箱的警告会说明
所用方法、箱宽和建议。
