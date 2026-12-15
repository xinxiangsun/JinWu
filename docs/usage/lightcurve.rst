光变拟合
============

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
   from jinwu.timing.fit import LightcurveFitter
   from jinwu.plotting.plotstyle import save_figure

   t = np.logspace(-1, 1, 30)
   y = 100.0 * t**(-1.5)
   error = np.full(t.size, 0.5)
   fitter = LightcurveFitter((t, y, error))
   result = fitter.fit(
       'powerlaw', p0=[90.0, -1.4, 1.0],
       bounds=([0.0, -5.0, 0.1], [np.inf, 0.0, 10.0]),
       fitter_method='trf',
   )
   assert np.all(np.isfinite(result.params))
   assert np.isfinite(result.chisq)
   print(result.summary())
   ax, ax_res = fitter.plot_fit(result)
   save_figure(ax.figure, 'fit.png')

``powerlaw`` 中 norm 与 t0 有尺度退化，上例验证程序调用，不能用于独立约束三者。
观测拟合可使用固定 t0 的自定义 Astropy 模型，或依据物理先验选取可辨识参数化。

.. warning::

   0.2.2 起 ``result.success`` 同时核验后端收敛与有限模型/统计量；非法误差会抛出异常。
   检查警告、有限数值、残差、边界、参数退化和模型域；需要科学区间时不能仅依赖
   局部 covariance。净计数的负值应保留，幂律的有效时间域需单独选择。

结果与绘图
------------

``param_names`` / ``params`` 给出对应参数，``errors`` / ``covariance`` 可能不可用。
``summary()``、``evaluate(t)`` 和 ``to_dict()`` 用于查看、预测和保存。
``plot_fit`` 返回 ``(ax, ax_res)``，figure 为 ``ax.figure``。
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
