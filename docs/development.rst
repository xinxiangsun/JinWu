开发与文档维护
==============

多包结构
------------

``packages/jinwu`` 提供共享分析，``jinwu-ep``、``jinwu-swift``、``jinwu-fermi``、``jinwu-gw``、``jinwu-gecam``、``jinwu-coordination``
提供仪器/任务扩展，共享 namespace。Rust 扩展 ``jinwurs`` 为可选加速。
新增逻辑前先检查现有 API；公共函数记录参数、返回、单位与方法来源，
新增可复用函数在仓库 ``REUSABLE_FUNCTIONS.md`` 登记。

核心发行包独占 ``jinwu/__init__.py``，用
`pkgutil.extend_path <https://docs.python.org/3/library/pkgutil.html#pkgutil.extend_path>`_
保留不同安装目录中的子包。插件只交付自己的 ``jinwu/<子包>``，不写根初始化文件。
插件可从 ``jw.<子包>`` 按需导入，不加入根包的 ``__all__``。
这种 `混合命名空间 <https://peps.python.org/pep-0420/#migrating-from-legacy-namespace-packages>`_
在根包导入时确定搜索路径。核对安装时，使用新进程分别检查核心包、单插件和混合安装。

核心与在维护的 Python 插件使用 ``setuptools>=77.0.3`` 构建，
支持 ``pyproject.toml`` 的 SPDX 许可证表达式。安装已构建的 wheel 时无需额外安装 setuptools。

日常入口 :mod:`jinwu` 和 ``jinwu.api`` 共用 ``api.py`` 中的 ``_EXPORTS``。
只缩短名字时指向原函数，同步维护 ``TYPE_CHECKING`` 导入和 :ref:`daily-api`。
包内部直接导入定义处。涉及单位、选道或输入转换时，由所属领域模块处理。

分层与依赖
------------

任务包负责仪器 I/O、校准与流程编排，共享层承载任务无关的数据、统计和物理语义。
依赖从任务流程指向共享能力；新增通用算法不应反向依赖任务包。
已有 HEASoft、XSPEC 等集成保留明确边界：按需加载外部运行时，缺失时给出可操作的错误。
标准事件、PHA、RMF、ARF 等产品是任务处理与共享分析之间的主要边界。

``jinwu.ogip`` 提供标准数据类型、校验、读写和操作。``jinwu.timing`` 处理分箱、时标
与光变拟合，``jinwu.spectral`` 负责谱准备、拟合分发和模型选择。
``jinwu.statistics`` 提供独立的统计推断与观测上限计算。
``jinwu.integrations`` 管理 HEASoft、XSELECT 等外部程序，以及 PyXspec 的会话、准备、执行与产物。
MLE 和 BXA 共用 PyXspec 的谱与模型准备，并各自配置统计量、误差或后验采样。
``jinwu.workflows`` 编排流程与共享产物，``jinwu.plotting`` 提供绘图和样式。
仪器扫描与配置入口位于 ``jinwu.instruments``，通用设置和序列化工具分别位于 ``jinwu.settings`` 与 ``jinwu.utils.provenance``。

一般源模型放共享层；仅仪器专属的前向或校准模型属于任务包。
优先复用成熟科学实现，通过显式适配接入；替换算法需说明数值、性能或科学收益。
保持公共接口兼容，迁移时在相同输入与设置下比较原实现、中间量和最终结果，
将算法修正与纯接口迁移分开验收。新抽象应有当前调用者或清楚的独立职责。

计数谱的依赖方向
~~~~~~~~~~~~~~~~

``spectral.prepared`` 定义谱产品与计数输入。原生扫描、XSPEC 和 BXA 共用谱产品的
就绪检查。文件分组与仪器扫描仍由 ``spectral.spectrum_prep`` 负责。
``spectral.folding`` 准备响应和积分节点，调用者持有准备结果，改变曝光、选道或响应后重新准备。
同一谱形的多台探测器可以有不同的背景，``spectral.count_data`` 只校验和缩放一次。
计数统计归 ``statistics`` 所有，不读取 FITS、不选择仪器、不调用拟合后端。

固定谱形的振幅与通量似然由 ``spectral.likelihood`` 提供，
``spectral.upperlimit`` 负责上限构造、灵敏度和历史入口。
``spectral.profiles`` 遍历谱形，在各点复用同一振幅求解器。
这让 :doc:`usage/spectral_profiles` 可以直接使用已有谱产品，避免反复读响应，
也不要求仪器预先配置上限策略。修改共享实现时一起核查 ``workflows.dependencies`` 的阶段指纹。

EP 日常应用层
--------------

``jinwu.ep.EPPipeline`` 调用 WXT/FXT 仪器流程生成标准产品。``jinwu.ep.epta.TApipeline``
复用产品和阶段缓存，执行按源组织的拟合、演化汇总及天区关联。``cli.py`` 集中处理
``jinwu-ep`` 命令的解析、输出和退出状态。``daily_observation`` 负责观测定位和
eptools 产品接入。旧 ``daily_service.run_config`` 配置继续由同一套提取、拟合和绘图实现处理。

本次变更涉及核心、EP 和 Fermi。开发时从同一份源码安装这三个 wheel。
下一次发布时需同步更新插件依赖下限，并验证安装后的公共入口。

按阶段维护依赖
--------------

``jinwu.ep.wxt.pipeline`` 和 ``jinwu.fermi.gbm.pipeline`` 保留原有导入入口，
编排阶段和处理复核。独立计算应当可以直接从其所属模块调用。

* WXT 由 ``observation`` 解析产品，``regions`` 核对区域与响应，``geometry``
  构建掩膜，``exposure`` 计算背景比例，``extraction`` 管理成对的 XSELECT
  调用。时标与光变在 ``timing`` 和 ``lightcurves``，谱校验、拟合、通量和报告
  分别在 ``spectra``、``fitting``、``flux`` 和 ``report``。
* GBM 连续数据和成品谱复用 ``product_times`` 的时间检查、``response_selection``
  的响应选择、``ogip`` 的计数谱读取和 ``fitting`` 的似然计算。连续流程另有
  ``archive``、``coverage``、``intervals``、``background``、``extraction``
  和 ``response_generation``。阶段源码依赖集中在 ``gbm.dependencies``。
* ``jinwu.timing.timescale`` 保留两种时标入口，输入和分位计算由
  ``duration_inputs``、``duration_quantiles`` 共用，迭代背景在 ``iterative``。
  ``jinwu.spectral.upperlimit`` 保留上限接口，计数轮廓似然在
  ``jinwu.statistics.count_profile``，预测、灵敏度和结果表示在
  ``count_models``、``sensitivity`` 和 ``limit_results``。
  ``jinwu.workflows.lightcurve`` 负责净光变、曝光、误差与读写，
  ``jinwu.workflows.flux`` 从这些测量或拟合结果构造通量。原来的
  ``workflows.products`` 导入仍可用。仅收集软件版本或文件指纹时不加载光变和通量模块。

默认缓存身份包含具体流水线的整个实现文件。WXT 和 GBM 采用
``stage_local_code = True``，分别跟踪直接定义的 ``_stage_<name>`` 函数字节，
其余共享代码仍影响全部阶段。无法明确匹配时退回整文件校验。仅改报告函数或
报告模块时，上游科学结果仍可复用。首次切换实现会更新旧清单。

修改阶段时，在 ``PipelineStage`` 声明读取的上游结果，在
``stage_config_dependencies`` 声明配置，在 ``stage_code_dependencies``
登记直接使用的外部模块，在 ``stage_input_dependencies`` 声明外部文件。
核心模块的传递依赖在 ``jinwu.workflows.dependencies`` 维护。
EPTA 分别为 WXT 数据准备、拟合、通量曲线和报告保留版本，避免仅修改报告时
重建拟合或覆盖既有报告。

天区与多信使分层
~~~~~~~~~~~~~~~~

* 核心 ``jinwu.localization`` 定义点位、区域与概率图，负责 MOC、可信区和逐方向积分。
  ``jinwu.plotting.sky`` 在调用者的 Mollweide 或 WCSAxes 上画图，供 GW 旧图和 EP 找源图共用。
  ``jinwu.statistics`` 管理时间平移、空间符合和无探测样本的比例上界。
* ``jinwu.coordination`` 编排多仪器天图和时间轴，处理 GTI、曝光并交、灵敏度和目录指向。
  输入为标准坐标、时间、FITS 或预先构建的掩膜，不导入任何卫星插件或 GW。
* EP 依观测文件名选曝光产品。Fermi 负责姿态、轨道回推、探测器朝向、地球遮挡和 GBM 搜索。
  两者均可独立使用。预测的历史状态不能进入实测曝光并集。
* ``jinwu.gw`` 解释 LVK 公告与版本、GWTC、GWOSC、距离后验和 GW 触发流程。
  ``GWEvent`` 保存数据。查询、搜索、快报、出图由各自模块完成。
  原有 ``jinwu.gw.models``、``layers``、``skymap`` 和包顶层公共路径继续可用。
  安装 GW 仍带 Fermi，执行 GBM 任务时加载。联合报告按需导入协调包。

构建本手册
------------

从仓库根目录使用独立环境，安装当前七个 Python 包和锁定的文档依赖：

.. code-block:: bash

   python -m venv /tmp/jinwu-docs-env
   /tmp/jinwu-docs-env/bin/python -m pip install -r docs/requirements.txt
   /tmp/jinwu-docs-env/bin/python -m pip install \
       ./packages/jinwu ./packages/jinwu-ep ./packages/jinwu-swift \
       ./packages/jinwu-fermi ./packages/jinwu-gw ./packages/jinwu-gecam ./packages/jinwu-coordination
   /tmp/jinwu-docs-env/bin/python -m sphinx -b html -W --keep-going docs docs/_build/html
   /tmp/jinwu-docs-env/bin/python -m http.server --directory docs/_build/html 8000

``.readthedocs.yaml`` 配置 Ubuntu 24.04 / Python 3.12，先安装
``docs/requirements.txt``，再安装每个子包；warning 会使构建失败。
配置依据 `Read the Docs v2 配置说明 <https://docs.readthedocs.com/platform/stable/config-file/v2.html>`_。
实际上线还需要 RTD 项目连接该仓库和分支，不能以本地构建代替远端部署确认。

Python 3.12 的文档构建使用 Sphinx 9.1.1，3.13 及以上使用 9.2.0。
Python 3.11 保留 8.2.3。9.0 系列及 9.1.0 生成的搜索脚本引用了未定义的
``ChineseStemmer``。请先安装 ``docs/requirements.txt`` 中的依赖，包括用于中文分词的 jieba。
升级工具链时需要实际验证中文和英文/API 搜索，严格构建通过不能证明搜索脚本可用。

API 与导航
------------

``docs/_ext/jinwu_docs.py`` 在构建前扫描各包的 AST，生成规范定义模块的 API 页，
同时输出 ``docs/api/inventory.json`` 记录模块、公共定义和排除原因。
API 签名来自当前安装源码。历史模块链接与对象锚点由 Sphinx 的 Python 对象索引生成，
指向规范定义的签名与说明。兼容入口见 :doc:`compatibility`。

API 生成文件、构建产物、临时测试与审查证据保留在 gitignore 内；
用户维护的已跟踪测试不会因为 ignore 规则自动取消跟踪。
新增功能同时更新功能地图、方法/仪器指南与可运行示例，避免只添加 API 名称。

验证与记录
------------

文档改动检查严格构建、内部链接、代码块语法、实际接口、桌面与窄屏页面。
涉及科学行为的源码改动需要代表性真实数据流程和中间/最终产物检查，
静态检查或 API 构建不能替代这项验收。
重要里程碑在 Obsidian Progress 中记录范围、环境、证据与 AI 署名。
