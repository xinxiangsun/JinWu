JinWu 使用手册
==============

用 JinWu 读取 FITS、测脉宽、拟合光变和能谱、计算 GRB 本征量。
已有文件时用 :ref:`通用读取入口 <readfits-guide>` ``data = jw.readfits(path)``。
没有观测数据也可以 :doc:`安装核心包 <installation>`，先试一条模拟光变。

.. literalinclude:: quickstart.py
   :language: python
   :start-after: # %% 测量脉冲
   :end-before: # %% 拟合与残差

采样峰时为 **0 秒**，半高全宽为 **3.1 秒**。
用同一组数据调用 ``jw.fit_lc`` 即可拟合、画残差、导出参数表。

:doc:`快速入门 <quickstart>` · :download:`下载脚本 <quickstart.py>` · :ref:`函数速查 <daily-api>`

从手上的数据开始
----------------

.. container:: jinwu-start-grid

   .. container:: jinwu-start-card

      **数组或光变文件**

      用 ``jw.readfits`` 读文件，``jw.pulse`` 测脉宽，``jw.fit_lc`` 拟合。
      有源区和背景区文件时，先用 ``jw.net_lc``。

      :ref:`读光变和扣背景 <quick-files>` · :ref:`拟合与导表 <quick-fit>`

   .. container:: jinwu-start-card

      **事件或分能段计数**

      用 ``jw.txx`` 量 T50 / T90，``jw.snr`` 算计数显著性，
      ``jw.lags`` 量能段间的时滞。

      :ref:`显著性示例 <quick-snr>` · :doc:`时标 <usage/duration>` · :doc:`时滞 <usage/spectral_lags>`

   .. container:: jinwu-start-card

      **PHA 谱和响应**

      用 ``jw.spectrum`` 准备一次，交给 ``jw.scan``
      扫描谱峰，或用 ``jw.fit_spectrum`` 调用 XSPEC。

      :ref:`准备与扫描 <quick-spectrum>` · :doc:`XSPEC 拟合 <usage/spectral>`

   .. container:: jinwu-start-card

      **红移、谱形或后验样本**

      用 ``jw.rest_epeak`` 换算谱峰，``jw.energetics``
      计算能段修正、各向同性等效能量和光度。

      :ref:`单次测量 <quick-energy>` · :doc:`联合样本与误差传播 <usage/energetics>`

按观测号处理数据
----------------

装好 ``jinwu[ep]`` 后可用 :ref:`jw.ep.observe <ep-local-observe>` 处理 WXT 或 FXT 本地产品。
Fermi GBM、GECAM、Swift 和 GW 也有各自的 :doc:`仪器入口 <pipelines>`。
只做通用分析时，用核心包即可。详见 :doc:`installation`。

更多分析
--------

* :doc:`光学消光与暗暴 <usage/optical>` · :doc:`余辉起始与闭合关系 <usage/afterglow>` · :doc:`脉冲、谱演化和背景稳健性 <usage/transient_diagnostics>`
* :doc:`上限 <usage/upperlimits>` · :doc:`多事件叠加 <usage/stacking>` · :doc:`GRB 经验关系 <usage/relations>` · :doc:`吸收成分 <usage/absorption_budget>`
* :doc:`结果比较与论文表格 <usage/results>` · :doc:`绘图 <usage/visualization>` · :doc:`全部分析指南 <user_guide>`

采用结果前检查时间参考、能段、背景和误差状态。遇到 ``needs_review``、
部分完成或数据缺失时，请查看 :doc:`流程与能力范围 <overview>` 和 :doc:`known_issues`。

.. toctree::
   :maxdepth: 2
   :hidden:

   getting_started
   user_guide
   pipelines
   api
   development
   release_notes

.. rubric:: 索引

:ref:`genindex` · :ref:`modindex` · :doc:`科学约定 <conventions>`
