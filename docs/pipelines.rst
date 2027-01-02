仪器与可恢复流程
================

**已经有光变或能谱文件？** 从 :ref:`光变 <quick-files>` 或 :ref:`能谱 <quick-spectrum>` 开始。
要从观测号或整套产品开始分析，按下表选择入口。原始观测与本次产物分目录保存。

先执行 ``import jinwu as jw``。安装相应插件后，``jw.ep``、``jw.fermi``、
``jw.gecam`` 和 ``jw.gw`` 在首次访问时加载。详见 :doc:`installation`。

.. list-table::
   :header-rows: 1
   :widths: 20 35 45

   * - 仪器/任务
     - 入口
     - 结果与边界
   * - EP WXT / FXT 观测号
     - :ref:`jw.ep.observe <ep-local-observe>`
     - 从本地产品开始，先看 ``status``、``pending`` 和 ``products``
   * - EP WXT 指向观测
     - :ref:`WXTPointingPipeline <wxt-pointing-input>`
     - 检查区域、曝光后继续提取事件、光变和能谱
   * - EP FXT 后随产品
     - :ref:`FXTPipeline <fxt-spectral-input>`
     - 从已有产品中配对 A/B 模块、背景和响应，逐次分析
   * - Swift BAT + XRT GRB
     - SwiftGRBPipeline
     - 单 GRB 目录、光变、分段、谱和报告
   * - Swift BAT survey
     - BATSurveyPipeline
     - 编码掩模净率、谱、条件上限；灵敏度另需校准
   * - Fermi GBM 连续数据
     - :doc:`GBMPipeline <usage/fermi_gbm>`
     - 覆盖、探测器、背景、PHA/BAK/RSP、条件上限
   * - GBM 外部触发搜索
     - GBMTargetedSearchPipeline
     - 候选与排序；显著性需匹配的 off-source 校准
   * - GBM Haar MVT
     - run_gbm_mvt / compute_mvt
     - TTE 或均匀计数光变、重采样、分类与诊断
   * - GECAM GRD EVT
     - :doc:`GECAMPipeline <usage/gecam>`
     - GECAMTools 原生光变、可选谱与本底；显式提供响应后可做谱拟合
   * - 同源多仪器
     - SourceAnalysisPipeline
     - 显式同历元联合谱、各历元独立拟合、统一 UTC 光变与共同能段通量；保留科学审查状态
   * - GW 定位与覆盖
     - jinwu-gw plot
     - 天区概率与几何覆盖；不输出已验证的能谱/曝光

.. toctree::
   :maxdepth: 1

   usage/pipeline_framework
   usage/ep_wxt_fxt
   usage/swift_grb
   usage/bat_survey
   usage/fermi_gbm
   usage/gbm_subthreshold
   usage/gbm_mvt
   usage/gw_coverage
   usage/gecam
   usage/source_analysis
   usage/transient_analysis
