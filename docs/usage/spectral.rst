XSPEC 能谱拟合
==============

先核查源/背景 PHA、响应、曝光与区域缩放，再准备能谱并拟合候选模型。
记录统计量、NH / redshift、误差状态、模型选择与 flux 来源；运行需要真实 PyXspec。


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
