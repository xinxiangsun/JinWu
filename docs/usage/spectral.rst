XSPEC 能谱拟合
==============

先核查源/背景 PHA、响应、曝光与区域缩放，再准备能谱并拟合候选模型。
记录统计量、NH / redshift、误差状态、模型选择与 flux 来源；运行需要真实 PyXspec。
同一份已准备谱也可以用于 :doc:`spectral_profiles`。内置连续谱可直接在核心包中折叠响应。

直接使用已有 PHA
----------------

如果源谱已记录配套文件名，只需指定能段和准备目录。下面的能段和银河系柱密度
是演示值，使用前请按实际数据修改。``fit_spectrum`` 需要 PyXspec。

.. code-block:: python

   import jinwu as jw

   spec = jw.spectrum("source.pha", band=(0.5, 4), outdir="prepared")
   print(spec.diagnostics)
   fit = jw.fit_spectrum(
       spec, model="tbabs*powerlaw", method="mle", outdir="fit",
       galactic_nh_1e22=0.05, stat_method="cstat",
   )
   print(fit["statistics"])
   print(jw.table(fit))

``band`` 可以是 keV 数值对或带能量单位的数组。``outdir`` 须为新目录或空目录。
``jw.spectrum`` 复用 :func:`jinwu.spectral.spectrum_prep.prepare_ogip_spectrum` 的校验，
保留已有分组。它从源谱读取 ``INSTRUME``、``OBS_ID``、``DETNAM`` 和
``RESPFILE``、``BACKFILE``、``ANCRFILE``。只自动使用源文件同目录的文件名。
若路径过期或跨目录，显式传 ``response=``、``background=``、``arf=``。
不会在目录中挑选相似名字。缺少仪器名时传 ``instrument=``。
Type II 文件仍要指定从 1 开始的 ``source_row`` 和 ``background_row``。
详见 `OGIP 谱文件约定 <https://heasarc.gsfc.nasa.gov/docs/heasarc/ofwg/docs/spectra/ogip_92_007.pdf>`_。

``jw.fit_spectrum`` 也接受谱列表，``method`` 可选 ``"mle"``、``"chain"`` 或 ``"bxa"``。
``model`` 与原有 ``model_name`` 只传一个。拟合时保留各谱的选道与曝光信息。
批量发现仪器产品仍用下面的 ``prepare_spectra`` 流程。

JinWu provides a Pythonic wrapper around XSPEC/PyXspec for spectral fitting,
supporting:

- Standard models (power-law, absorbed power-law, blackbody, etc.)
- Multi-candidate model comparison ranked by AIC/AICc/BIC
- Per-parameter profile-error status in fit results
- Upper limit computation (Feldman-Cousins, Bayesian, inverse Li-Ma)

XSPEC/PyXspec must be importable in the current environment (HEASOFT
installation); these functions raise ``ImportError`` otherwise.

Prepare and Fit
~~~~~~~~~~~~~~~

The canonical flow is ``prepare_spectra`` → ``fit_prepared`` (single spectrum)
or ``fit_xray_models`` (multi-candidate comparison):

An explicit missing ``BACKFILE``/``RESPFILE``/``ANCRFILE`` reference blocks
automatic pairing with a different file. Preparation also checks the ARF's
finite nonnegative effective areas and its incident-energy grid against the
RMF (relative tolerance 1e-6, absolute tolerance 1e-8 keV). Mismatched grids
require an explicit, validated rebin before fitting. A new prepared fit clears
previous XSPEC chains; joint data groups share the Galactic absorption column.
``freeze_galactic_nh`` applies even when no replacement value is supplied, in
which case it freezes the model's initial column rather than estimating one.

.. code-block:: python

    from jinwu.spectral.spectrum_prep import prepare_spectra
    from jinwu.spectral import fit_prepared, fit_xray_models

    catalog = ...  # jinwu.instruments.Catalog built by scan() or by hand
    prepared_catalog = prepare_spectra(catalog, outdir="fit/prepared")
    prepared = prepared_catalog.spectra[0]

    # 单谱拟合：结果 dict 含 parameters / flux_abs / statistics /
    # error_status（每个自由参数的 profile 误差状态）
    result = fit_prepared(
        prepared,
        outdir="fit",
        model_name="tbabs*ztbabs*cflux*powerlaw",
        redshift=0.0,
        galactic_nh_1e22=0.05,
    )
    for name, parameter in result["parameters"].items():
        print(name, parameter["value"], parameter.get("error_status"))

    # 多候选模型比较（AICc 排序，自动采纳）
    comparison = fit_xray_models(
        prepared,
        outdir="fit",
        galactic_nh_1e22=0.05,
    )
    print(comparison.adopted_key, comparison.adopted_reason)
    print(comparison.to_dict()["ranking"])

.. _spectral-channel-selection:

按仪器选道
~~~~~~~~~~

先配置仪器，再执行 ``scan(..., config=cfg)``。每份谱都保存扫描时的谱设置。
联合拟合时分别扫描各仪器，直接把多个 Catalog 交给 ``fit``。单台仪器可以在
``prepare_spectra``、``fit`` 或 ``run_bxa_pipeline`` 传入 ``config`` 覆盖扫描设置。

.. code-block:: python

    from dataclasses import replace
    from jinwu.instruments import instrument, scan
    from jinwu.spectral.fit import fit

    wxt = instrument("WXT")
    fxt = instrument("FXT")
    fxt.spectrum = replace(fxt.spectrum, group_channel_range="fit", channel_rule="overlap")
    w = scan("data/wxt", config=wxt).select_source("s1")
    f = scan("data/fxt", config=fxt)
    result = fit(w, f, prepare_outdir="work/pha", outdir="work/fit",
                 shared_absorption_only=True, flux_band_keV=(0.5, 4.0))

``cfg.spectrum.group_channel_range`` 决定如何准备待分组的 Type I 谱。

* ``"fit"`` 根据当前响应的 ``EBOUNDS`` 在分组前选道。
  ``channel_rule="contained"`` 要求两端都落在拟合范围内。
  ``"overlap"`` 接受有正长度交集的道，仅在端点相接的道不入选。
  要求响应能量列标明 keV，读入时按各列的存储精度比较。
* ``(lo, hi)`` 指定含两端的原始 ``CHANNEL`` 号，只适用于已核对过的通道网格。
* 配置中的 ``None`` 保留全道分组、由 XSPEC 按能量筛选的流程。
  调用 ``prepare_spectra`` 时省略此参数会继承仪器设置。

WXT、FXT 和 GRM 默认先按 ``"fit"`` 和 ``"contained"`` 限道，再分组。
WXT 在 0.5–4.0 keV 以每份谱 20 组为目标。FXT 在 0.3–10 keV
以每模块 50–100 组为目标。GRM 在 30–5000 keV 仍采用每组至少 5 个计数。
上例显式选择了 FXT 的部分交叠规则。复现旧版全道分组时，在扫描前设置
``cfg.spectrum = replace(cfg.spectrum, group_channel_range=None)``。

分组前在临时谱中保留源和背景的原始坏道，把带外好道标为 ``QUALITY=5``，
再对连续好道逐段分组。动态模式用带内原始 ON 计数搜索整数门槛，
取实际组数最接近目标区间中点的方案。每段尾部并回本段的最后一组，
孤立的短段单独保留。实际可分组数受计数、能道和原生坏道限制。
固定模式保留 ``ftgrouppha`` 给不足门槛尾道的 ``QUALITY=2``。
切勿跨不同数据分组直接比较 W、AIC 或 BIC 来决定模型优劣。

.. code-block:: python

    # 在扫描前替换仪器预设。固定模式也可在 prepare_spectra 时传 group_min。
    wxt.spectrum = replace(wxt.spectrum, group_target_bins=(20, 20))
    fxt.spectrum = replace(fxt.spectrum, group_target_bins=(50, 100))
    fixed = replace(fxt.spectrum, group_target_bins=None, group_min_counts=3)

动态模式以 ``group_target_bins`` 为准。``group_min_counts`` 是固定模式的门槛。
每份动态谱的 ``group_min`` 是最终选定的整数，``grouped_bins`` 是预计进入
XSPEC 的实际组数。分组时核实 HEASoft 输出，装谱后再核实 ``ignore bad`` 后的组数。
若使用全道旧模式，目标组数自动停用。

PHA 的 ``CHANNEL`` 对应 RMF 的 ``EBOUNDS.CHANNEL``。ARF 逐行对应
RMF 的 ``MATRIX.ENERG_LO/HI`` 入射能量网格，两个网格长度可以不同。
只在测量通道上筛选，保留完整响应参与前向折叠。
参见 `OGIP CAL/GEN/92-002 <https://heasarc.gsfc.nasa.gov/docs/heasarc/caldb/docs/memos/cal_gen_92_002/cal_gen_92_002.html>`_。
GRM 转换谱若缺少 ``EBOUNDS`` 能量单位，请先与原始响应核对道号和能量边界，
确认后在副本中补全单位。程序不会静默退回全道分组。
GBM 原生流程见 :doc:`fermi_gbm`，保留上游分组的成品谱见 :doc:`gecam`。

``fit`` 的 ``emin`` 和 ``emax``、逐谱 ``energy_ranges``，以及
``run_bxa_pipeline`` 的同名 ``backend_kwargs`` 都在分组前解析。
逐谱映射与全局上下限互斥，键与拟合输出一致，例如 ``"00000000002:FXTA"``。
``flux_band_keV`` 单独指定观测者系通量积分范围。
对 JinWu 已按能段分组的谱，MLE 和 BXA 修改拟合能段后会从原始 PHA
重新准备独立的 ``regrouped-*`` 目录，保留显式指定的原始道限制。
外部自行分组的成品只能按整个谱组筛选，改变能段边界时应从原生谱重新制备。
XSPEC 的 `ignore <https://heasarc.gsfc.nasa.gov/docs/software/xspec/manual/XSignore.html>`_
与 `notice <https://heasarc.gsfc.nasa.gov/docs/software/xspec/manual/node101.html>`_
用整数指定当前数据的通道索引，用实数指定能量或波长。原始 PI、分组后
的索引和能量边界不能互换。
``input_files`` 记录选道范围与规则，``noticed_energy_ranges`` 和
``noticed_group_counts`` 记录 XSPEC 实际采用的范围和组数。
坏道和不满足最小计数要求的尾组可能让实际范围变窄。

结果文字与模型比较
~~~~~~~~~~~~~~~~~~

``fit_prepared`` 返回的 ``result["text"]`` 与 ``*_fit.txt`` 来自
:mod:`jinwu.reporting`。可在没有 PyXspec 会话时，用保存的拟合字典重建文字。
完整命令输出只在传入原始日志时才能恢复。测量片段可用于 :ref:`epta-briefing`。

.. code-block:: python

    from jinwu.reporting import (
        format_spectrum, render_xspec_summary, render_xspec_report,
        render_xray_candidate, render_model_comparison,
    )

    print(render_xspec_summary(result))
    print(render_xspec_report(result))
    print(format_spectrum(comparison.adopted_fit, instrument="WXT", fmt="md"))
    print(render_xray_candidate(comparison.adopted_fit))
    print(render_model_comparison(comparison.to_dict()))

统计量优先显示 ``effective_statistic``，并区分 XSPEC 请求的统计方法。
自由参数的 ``error_lo`` 和 ``error_hi`` 是到最佳值的距离。
只有整体误差扫描有效、逐参数 ``error_status="ok"`` 且两侧距离有效时
才展示双侧区间。``boundary`` 记录即使有数值，也保留触边提示。
``render_model_comparison`` 使用已有排序和权重，BXA 比较沿用证据表。
BXA 的 ``best_fit`` 展示最大似然点，后验样本和边缘分布单独保留。
若要摘要原始 BXA 结果，可传入 ``render_xspec_summary(bxa_result.best_fit)``。
``render_upper_limit(result)`` 单独列出观测上限和探测灵敏度。

Chain Analysis
~~~~~~~~~~~~~~

.. code-block:: python

    from jinwu.spectral import run_xspec_chain

    # 在已加载光谱与模型的 XSPEC 会话上运行 MCMC 链
    # （先 xspec.AllData(...) 加载谱、xspec.Model(...) 定义模型并 fit）
    chain = run_xspec_chain(
        chain_path="chain.fits",
        chain_length=50000,
        chain_burn=10000,
    )
    payload = chain.to_dict()   # JSON 安全的结构化结果
