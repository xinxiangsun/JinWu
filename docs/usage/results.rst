比较两次流程与导出参数表
========================

比较已有工作区
--------------

``compare_runs(old, new)`` 接收两个流程输出目录（内含 ``.pipeline``），
也可直接传两个 ``.pipeline`` 目录、两个 JSON 文件或两份已序列化的字典。
它只读保存的阶段清单，不重跑仪器流程，也不打开清单内记录的外部路径。
以下用两份简化的记录演示。

.. code-block:: python

   import jinwu as jw

   old = {"config": {"order": 1}, "response": {"rmf": "a.rmf"},
          "fit": {"gamma": 1.85, "status": "needs_review"}}
   new = {"config": {"order": 2}, "response": {"rmf": "b.rmf"},
          "fit": {"gamma": 1.82, "status": "needs_review"}}
   changes = jw.compare_runs(old, new)
   print(changes["category", "field", "change", "before", "after", "delta"])
   print(changes.meta["counts"])

``category`` 区分配置、响应、科学量、状态、产物和运行信息。
``field`` 使用 JSON Pointer 路径，数组按从零开始的位置比较。处理能谱、时段或探测器列表前，
应核对各行是否对应同一对象。``before`` 和 ``after`` 为 JSON 字面量，缺失字段用空白，
与显式 ``null`` 区分。数值差为新减旧，相对变化再除以旧值，旧值为零时留为 NaN。
默认严格比较，可用 ``rtol``、``atol`` 指定数值容差。``include_unchanged=True``
同时返回不变项，适合检查 ``needs_review`` 等仍未解除的状态。

目录模式将各自输出根目录下的绝对路径转换为相对路径，比较保存的响应摘要和文件指纹。
文件哈希变化只能说明字节不同，不能直接判断标定影响。清单若只保存配置指纹，
应再对比两次留存的实际配置字典才能看到参数取值。模型、单位、背景、能段或参考系
不一致时，数值差只是记录上的变化，需统一定义后重新比较。

导出论文和机器可读表格
----------------------

``jw.table`` 把参数记录转成一行一个参数的 Astropy 表。
可直接传入 ``jw.fit_lc`` 或 ``jw.fit_binned_lc`` 的结果、含 ``parameters`` 的
JinWu XSPEC 结果或显式测量。普通光变拟合未收敛时拒绝导出。
没有可用误差时保留空值，不能把固定参数的占位零解释为零误差。
数值参数的单位需要显式指定，例见 :doc:`../quickstart`。下面用模拟数据写入临时目录。

.. code-block:: python

   from pathlib import Path
   from tempfile import TemporaryDirectory
   import astropy.units as u
   import jinwu as jw

   values = {
       "E_peak": {"value": 220*u.keV, "error": (.04*u.MeV, .05*u.MeV)},
       "F_gamma": {"value": 2.1e-10*u.erg/(u.cm**2*u.s),
                   "limit": "upper", "confidence": .95},
       "beta": {"value": -2.3, "fixed": True},
   }
   params = jw.table(values)
   print(params)
   with TemporaryDirectory() as tmp:
       paths = jw.export_table(params, Path(tmp)/"parameters",
                               caption="Prompt constraints", label="tab:prompt")
       print(paths["aastex"].read_text())

实际使用时将 ``Path(tmp)/"parameters"`` 改为自己的输出文件名前缀，并在临时目录外运行。
默认拒绝覆盖已有文件。可选 ``formats=("ecsv", "aastex")`` 等子集。

* ``aastex`` 输出 ``.tex`` 的 ``deluxetable*`` 片段，可在 AASTeX 正文中用
  ``\input{parameters.tex}`` 引用。名称和标题按普通文字转义，
  小数位由 ``digits`` 控制的有效数字决定。误差、上下限及置信水平使用已有的参数格式化规则。
* ``ecsv`` 保留未按论文精度舍入的数值、单位、掩码和状态。混合物理量的单位逐行存于
  ``unit``，未提供单位写为 ``---``，明确无量纲写为 ``1``。
* ``mrt`` 用 Astropy 输出 AAS 机器可读的定宽参数表，省略整列缺失的可选字段。
  该格式需 ASCII 文本，可用 ``Table.read(path, format="ascii.cds")`` 读回。
  提交前按期刊要求补充论文题目、作者和表格说明，参见
  `AAS 作者指南 <https://journals.aas.org/aastexguide/>`_。

``error`` 可以是对称误差或正距离 ``(minus, plus)``，不要直接传入区间端点。
``limit`` 可取 ``upper`` 或 ``lower``，与误差互斥。``confidence`` 是给定概率，不重算置信区间。
裸数默认沿用指定单位。显式传 ``units={"cflux.Emin": "keV", ...}`` 可指定输出单位。
若已给出带单位的原始值，裸数误差沿用原始单位后一起转换。

导出 XSPEC 结果时传完整结果字典，以便检查全局误差计算状态。
固定、联结、触边或误差计算失败的参数不会获得伪造的双侧误差。
请在表题或注释中写明观测时窗、选道与积分能段、吸收处理、误差口径及拟合质量。
