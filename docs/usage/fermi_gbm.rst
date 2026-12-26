Fermi GBM 连续数据与成品谱
============================

以坐标、UTC 区间、POSHIST 与 TTE/CSPEC 为输入，选择探测器、拟合背景、
提取谱并生成响应，给出固定谱形的上限与质量状态。缺失覆盖/响应不能解释为源未探测。

单台探测器的触发 TTE 可用 :doc:`spectral_lags` 测量多个能段的时滞，
独立指定源区间和背景区间，无需准备能谱或生成响应。

:mod:`jinwu.fermi.gbm` provides a resumable, single-target pipeline for
Fermi/GBM continuous (TTE/CSPEC) data, registered as ``"fermi.gbm"`` and
built on `astro-gdt <https://astro-gdt.readthedocs.io/>`_ and the generic
:mod:`jinwu.workflows.pipeline` machinery.

Installation
~~~~~~~~~~~~

.. code-block:: bash

   pip install jinwu-fermi
   pip install "jinwu-fermi[rsp]"   # optional: pure-Python response stack (gbm_drm_gen)

Two response generators are supported (see `Response backends`_); the
official one additionally needs the HEASARC ``SA_GBM_RSP_Gen.pl`` Perl
environment, while the ``rsp`` extra needs the BALROG detector database
(``BALROG_DB``).  The ``fit`` stage requires a working HEASoft/PyXspec
environment.

Stages
~~~~~~~~~~~~

::

   preflight → coverage → detectors → download → windows
                                                 ↙        ↘
                           lightcurve    spectra → response → fit → report

* **preflight** — check for ``gdt-data``, both response generators and
  PyXspec, and write ``preflight.json``; missing tools do not fail the
  run, they gate later stages.
* **coverage** — locate (optionally download) position-history files and
  run visibility / spacecraft-state / GTI coverage checks.  A ``none`` or
  ``data_missing`` outcome is recorded as ``needs_review``, never as a
  non-detection.
* **detectors** — select the best NaI (default angle limit 60°, at most
  3) and BGO (90°, at most 2) detectors geometrically.
* **download** — fetch TTE/CSPEC only for the selected detectors, with
  HTTP-range resume; the download range automatically covers the largest
  background window.  Local-first: nothing is fetched unless
  ``--download`` is given.  File presence alone is insufficient: merged TTE
  GTIs must cover the required source and background windows.  Missing coverage
  triggers a download when enabled, then another check; remaining gaps stop
  the run with ``needs_review`` and are listed in ``data_manifest.json``.
  Coverage also respects the existing GDT event-merge policy: a file that
  only fills an earlier file's internal gap cannot be accepted if that merge
  would discard its photons. Supply a complete replacement product in this case.
* **windows** — source window (from the covered segment or explicit
  ``--window``) plus tight polynomial background windows before and
  after the burst (10 s guard, 300–1800 s per side, truncated by data
  coverage).  GTIs are checked again for the chosen windows, without requiring
  data in unused guard intervals.  Resume fingerprints include the selected
  TTE/CSPEC files, so changed or removed inputs cannot reuse a completed gate.
* **lightcurve** — binned lightcurves per detector in the analysis band
  (NPZ + PNG); bins start at the selected source window and the final bin
  stops at its end. NPZ includes exact ``time_edges`` and dead-time-corrected
  ``exposure``; coincident photons are retained. Product failures degrade to warnings.
* **spectra** — per-detector OGIP PHA/BAK from TTE, with an AICc-based
  automatic choice among polynomial background orders 0–2. Events are binned
  before selecting the energy band, preserving same-time event multiplicity
  in both source spectra and background training data. Exposure includes
  dead time from all native channels, using the existing TTE/GDT settings.
  Source exposure uses the requested interval; background bins retain the
  time origin set by the first in-band event in the fitting span.
* **response** — see `Response backends`_.
* **fit** — per detector group (nai/bgo) × photon-index grid (2.0 main
  value + 1.5/2.5 sensitivity) fixed-shape power-law profile upper limits
  via :func:`jinwu.spectral.upperlimit.estimate_upper_limit`.  Source counts
  stay Poisson; the BAK ``STAT_ERR`` (plus explicit covariance
  extensions) enters as a Gaussian background nuisance.  No uncalibrated
  5% systematic error is added by default.
* **report** — ``report/gbm_summary.json`` + ``summary_row.csv``.

Command line
~~~~~~~~~~~~

.. code-block:: bash

   python -m jinwu.fermi.gbm Mrk421 \
       --ra 166.1138 --dec 38.2088 \
       --start 2024-07-16T12:00:00 --stop 2024-07-16T12:00:30 \
       --root ~/data/gbm-cache --output /tmp/mrk421_gbm --download

``python -m jinwu.fermi.gbm.pipeline`` is an equivalent entry point.
Required arguments are ``--ra``, ``--dec``, ``--start``, ``--stop``
(UTC ISO 8601) and the local-first data search root ``--root``.  Other
useful options:

``--window START STOP``
    Explicit source window (otherwise taken from the covered segment).
``--background-window START STOP``
    Override an automatically chosen background window; repeatable.
``--poshist FILE``
    Explicit position-history file (repeatable).
``--response-backend {auto,official,gbm_drm_gen}``
    Override the configured response backend.
``--download``
    Fetch missing archive products.
``--until STAGE``
    Stop after the given stage (e.g. ``--until windows``).
``--no-resume``
    Ignore cached stage manifests.
``--verbose``
    More logging.

Exit codes: ``0`` = completed, ``2`` = finished with
``needs_review`` outcomes that require human judgement, ``1`` = failure.

Python API
~~~~~~~~~~~~

The :class:`jinwu.instruments.config.GBMContinuous` preset carries the
instrument configuration; analysis parameters (detector angle limits,
background windows, photon-index grid, energy band, significance
threshold, …) are centralised in ``GBMAnalysisConfig`` and can be
overridden with keywords such as
``GBMContinuous(lc_bin_s=0.5, response_backend="gbm_drm_gen")``.

.. code-block:: python

   from jinwu.instruments.config import GBMContinuous
   from jinwu.workflows.pipeline import pipeline
   from jinwu.fermi.gbm import GBMPipelineInput

   result = pipeline(
       GBMContinuous(),
       GBMPipelineInput(target_id="Mrk421", root="~/data/gbm-cache",
                        output_root="/tmp/mrk421_gbm",
                        source_name="Mrk421", ra_deg=166.1138, dec_deg=38.2088,
                        start_utc="2024-07-16T12:00:00",
                        stop_utc="2024-07-16T12:00:30",
                        download=True),
   ).run()
   print(result.science_status, result.science_result, result.products["report"])

``root`` is the read-only search root for already-downloaded GBM products
(for example a shared Fermi archive cache); new downloads always go to
``<output>/cache``.  Interrupted runs resume from the workspace
``.pipeline/`` manifest when the same command is rerun.

从扫描结果运行
~~~~~~~~~~~~~~

``GBMContinuous`` 从扫描结果读取 TTE、CSPEC 和共用的 POSHIST。
流水线继续根据目标坐标和姿态选择探测器，核对实际源窗和背景窗的 GTI 覆盖。

.. code-block:: python

   from jinwu.instruments import instrument, scan
   from jinwu.workflows.pipeline import pipeline

   cfg = instrument("GBMContinuous")
   catalog = scan(data_dir, config=cfg)
   job = pipeline(
       cfg, catalog, target_name="Mrk 421", ra_deg=ra, dec_deg=dec,
       start_utc=start_utc, stop_utc=stop_utc, output_root=output_dir,
   )
   result = job.run()

``Catalog`` 确定这次使用的本地档案文件。``download=True`` 允许将本次取得的产品
补入输出工作区的缓存，并重新检查覆盖。显式使用旧 ``GBMPipelineInput`` 时，
流水线仍可从目录发现产品。

使用已有成品谱
~~~~~~~~~~~~~~

成品谱目录包含一个分析时段的 Type I 源 PHA、背景 PHA/BAK 和完整 RSP 或 RSP2。
使用 ``GBMSpectra`` 根据探测器、时段和源谱中的背景、响应引用配对。
多个候选会列入清单的诊断，供选择实际文件。

.. code-block:: python

   cfg = instrument("GBMSpectra")
   catalog = scan(spectra_dir, config=cfg)
   result = pipeline(
       cfg, catalog, target_name="Mrk 421", output_root=output_dir,
   ).run()

含有连续档案和成品谱的目录可用 ``config=cfg`` 指定本次分析。
成品谱入口直接使用已有响应。分时 RSP2 使用源谱的 GTI 选择或合成单矩阵。
若成品缺少 GTI 和起止时间，可提供已核实的提取窗口 ``source_windows_met``，
单位为绝对 Fermi MET 秒。时间参考、覆盖或探测器信息不一致时，
检查 ``needs_review`` 和响应诊断。
``GBMContinuous`` 和 ``GBMSpectra`` 的 ``cfg.spectrum.channel_rule`` 默认为
``"overlap"``。用 ``cfg.spectrum = replace(cfg.spectrum, channel_rule="contained")``
可仅选完整落在带内的道，``replace`` 来自 ``dataclasses``。
``cfg.gbm_analysis.nai_band_keV`` 和 ``bgo_band_keV`` 分别给出两类探测器的能段。
原生流程直接选择探测器道，连续数据的光变和谱、背景、响应折叠共用选道规则。
成品谱只会进一步筛选已有好道，背景误差和协方差按相同索引选取。
``group_channel_range`` 用于通用 Type I 谱的重新分组。

拟合复用连续流程的通道对齐、NaI/BGO 能段、背景误差处理与固定谱形轮廓似然。
时序 CSPEC PHA-II 适用上面的连续数据入口。

Response backends
~~~~~~~~~~~~~~~~~

The response-generator helpers accept canonical ``n0``--``nb``, ``b0``/``b1``
names and zero-based FITS aliases ``NAI_00``--``NAI_11``, ``BGO_0``/``BGO_1``.
Older one-based aliases must be migrated to canonical names: in particular,
``BGO_2`` is invalid, and ``NAI_05`` selects ``n5``. The separate historical
``GBM(detector=...)`` configuration convention does not change these helpers.

The two response backends have different time assumptions.

* **official** uses ``SA_GBM_RSP_Gen.pl`` with CSPEC and position history.
  JinWu checks the union of the returned DRM windows against the source
  interval. If a window boundary falls short, JinWu retries once with a
  wider generator interval. The margin on each side equals the measured
  shortfall on that side plus ``rsp2_delta_time_s``. The PHA, background
  windows and GTIs remain unchanged. A remaining gap stops the fit with
  ``needs_review``. The initial and final windows and generator request
  are recorded in ``response/response.json`` for accepted responses.
  For multiple DRMs, JinWu retains the midpoint approximation only when
  its folded rate agrees with the GTI-weighted response to within 1%.
* **gbm_drm_gen** uses ``DRMGenTTE`` to generate a single matrix at the
  segment midpoint. This path has no time-resolved matrices for comparison.

Both branches produce normalised products (1-based ``CHANNEL``
renumbering, ``MATRIX`` extension name) that are consistency-checked
through :func:`jinwu.fermi.gbm.read_ogip_products`.

Scientific gating
~~~~~~~~~~~~~~~~~

No stage publishes a flux or an upper limit without a validated
PHA/BAK/RSP triple; a missing gate is recorded as ``needs_review`` with
the next-step requirement written into the report, instead of fabricating
a non-detection. Candidate background models use Poisson deviance for
held-out scoring. A separate gate checks residual mean, time trend and
68/95% coverage in the fitted source-free windows. That gate currently uses
``(N-mu)/sqrt(max(N,1))`` with normal-reference thresholds; its low-count
calibration is unresolved (see :doc:`../known_issues`). If a check fails,
the report keeps the conditional profile values but marks
``analysis_status`` as ``needs_review``. The BAK
``EXPOSURE`` is checked for compatibility with the source PHA exposure.
Source exposure comes from the requested interval and raw-event dead time;
BAK exposure retains GDT's binned live-time estimate, so their difference
need not be only floating-point rounding. Record and inspect that difference;
source counts are never rescaled to force agreement. ``sqrt(null_statistic)``
is reported as a fixed-position model-significance diagnostic, and the
conditional upper limit is only quoted below the significance threshold.

Spectral extraction preserves same-time event rows in source and background bins.
Source exposure uses the requested interval and all-channel dead time; background
bins retain their existing event-based origin and final-bin policy. This correction
does not validate the polynomial background, response calibration or flux limit:
failed residual checks still require review.

See also
~~~~~~~~~~~~

* :doc:`upperlimits` — the ``poisson_gaussian_profile`` statistics shared
  with BAT survey upper limits.
* :doc:`bxa_fitting` — Bayesian fitting of the extracted spectra.
* :doc:`../api` — auto-generated API reference for
  :mod:`jinwu.fermi.gbm`.
