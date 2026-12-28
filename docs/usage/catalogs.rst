对应体、宿主星系、星表与聚类
============================

.. _counterpart-catalogs:

按定位核查对应体
----------------

日常值班入口见 :ref:`epta-counterparts`。单独处理目录时，可用
``jinwu.localization.catalogs.query_simbad(coord, radius)`` 查询标识、类型、测光、
视差和文献距离，再用 ``jinwu.localization.counterparts.rank_counterparts`` 排序。
输入为目录 ID 到 Astropy 表的映射、一个 ``SkyCoord`` 和带单位的角半径。
传入 ``time_utc`` 时，把有自行的候选外推至该历元检查是否在圈内。

只查一个目录可直接调用 ``jinwu.localization.catalogs.query_catalog``。
原有 ``HostGalaxyFinder.query_catalog`` 仍可使用。

.. code-block:: python

   from astropy import units as u
   from astropy.coordinates import SkyCoord
   from jinwu.localization.catalogs import GAIA, query_catalog

   center = SkyCoord(17.8019, 1.8008, unit="deg")
   gaia = query_catalog(center, 10 * u.arcsec, GAIA)

* `SIMBAD <https://scixplorer.org/abs/2000A%26AS..143....9W/abstract>`_ 同一标识的多条
  ``mesDistance`` 合为一条候选，保留原单位和文献号。匹配 Gaia 优先采用明确的
  DR3 或 EDR3 标识。缺少标识时在 J2000 位置上做双向唯一近邻核对。
  默认容差 1″。SIMBAD 服务失败时，默认配置另查
  `STONKS <https://scixplorer.org/abs/2024A%26A...687A.250Q/abstract>`_ 所收历史记录，
  保留其目录来源和 SIMBAD 失败状态。
* Gaia DR3（``I/355/gaiadr3``）和 `Bailer-Jones 等 2021 <https://doi.org/10.3847/1538-3881/abd806>`_
  （``I/352/gedr3dis``）用完整整数 ``Source`` 联接。``separation_arcsec`` 是角距，
  ``rgeo_pc`` 是恒星几何距离中位数，另列 16 和 84 分位、G 星等、视差、视差误差、
  RUWE 及可用的 GSP-Phot 距离。负视差原样保留。仅在有恒星类型依据、
  视差信噪比至少 5 且 RUWE 在 (0, 1.4] 时突出显示几何距离。Gaia 独立记录
  和已有光学候选采用 ``PSS >= 0.9`` 辅助筛查。这些是值班显示条件，
  ``distance_review`` 提示需要核查。不能把 Gaia 恒星距离直接用于星系。
* `2RXS <https://heasarc.gsfc.nasa.gov/W3Browse/rosat/rass2rxs.html>`_ 与
  `eRASS1 <https://erosita.mpe.mpg.de/dr1/AllSkySurveyData_dr1/Catalogues_dr1/MerloniA_DR1/eRASS1_Main.html>`_
  的近邻搜索默认分别使用 30″ 和 5″，与 EP 定位半径无关。可调
  ``rosat_match_arcsec``、``erass_match_arcsec`` 和 ``gaia_match_arcsec``。
  用切平面自行近似外推至 1991、2020 年进行历史源核对，不含视向速度效应。
  对有自行的候选，eRASS1 光变沿用排序时的 2020 年搜索中心，
  另存为 ``request.erass_center_deg``。其余测光仍用所选坐标。
  ``margin_arcsec`` 默认向外多查 30″，自行很大时需按历元差增大余量。
  同一 X 射线源可能邻近多个对象，表内保留最近记录、角距、匹配数和 ``shared_xray``。
* 核查顺序按近邻巡天数（2RXS 要求 ``Sflag=0``）、SIMBAD、已报告候选、
  距圈心角距排列。没有光学候选的历史 X 射线源也可单独列出。
  DR11 和 Pan-STARRS 只补充位置附近的形态、测光和标记。排序没有使用背景源密度或
  位置似然，不能当作关联概率。亮度和距离留给值班人员结合源类型判断。

巡天光变的测量口径
~~~~~~~~~~~~~~~~~~

``jinwu.localization.lightcurves`` 保留各服务的原始观测口径。

* ``read_atlas`` 和 ``query_atlas`` 读取
  `ATLAS 强制差分测光 <https://fallingstar-data.com/forcedphot/resultdesc/>`_。
  保留负值和每次曝光的误差，按滤镜及相机显示。默认展示 ``err=0``、
  误差为正且数值有限的点。紫色点线标出所选数据跨越的已知参考图更换时间。
  `ATLAS 服务公告 <https://fallingstar-data.com/forcedphot/resultdesc/>`_ 将 c、o 波段
  更换时间列为 2026-12-17 19:45 UTC。`ATLAS FAQ <https://fallingstar-data.com/forcedphot/faq/>`_
  另列约 MJD 58417、58882 两次早期更换。``reference_changes`` 记录时间和出处。
  这份记录不完整，实际分析请核查原始影像的 ``WPDATE``、``WPDIR`` 以及非差分测光。
* ``query_ztf`` 使用 `IRSA ZTF <https://irsa.ipac.caltech.edu/docs/program_interface/ztf_lightcurve_api.html>`_
  的 2″ 锥选光变。展示 ``catflags=0`` 且有有效误差的 PSF 星等，按滤镜和
  ``oid`` 分列。邻近对象的不同光变不能自动合并。光学筛选结果标在 ``usable`` 列。
* ``query_hiligt`` 的 `ESA HILIGT <https://xmmuls.esac.esa.int/hiligt/>`_ 请求默认
  优先采用星表值，转换模型为光子指数 2 的幂律、吸收柱密度
  :math:`3\times10^{20}\,\mathrm{cm}^{-2}`，请求 2σ 上限。
  以服务返回的能段、模型和上限水平为准，时间采用观测区间中点。
  eRASS1 取 0.2–2.3 keV 的 ``MLFlux1`` 和目录误差，MJD 表示最靠近光轴的时刻。
  ROSAT 天图为计数图，2RXS 计数率以 ct/s 给出，两者都不会直接充当能量流量。

宿主候选查询
------------

``jinwu.localization.host.HostGalaxyFinder`` 提供候选星系查询、匹配与展示。
需要 ``jinwu[crossmatch]``：pandas、astroquery、ipyaladin、plotly、regions 与 requests。
网络查询应保存服务、查询范围、时间和原始表。候选空间重合不能独自确定物理宿主关联。

DESI Legacy Imaging Surveys DR11
--------------------------------

用光学位置或暂现源定位做圆锥搜索时，``ls-dr11`` 可以独立于 CDS 运行。
只需星表时可直接传入 ``SkyCoord`` 和带单位的搜索半径。

.. code-block:: python

   import astropy.units as u
   from astropy.coordinates import SkyCoord
   from jinwu.localization.catalogs import query_desi_dr11

   center = SkyCoord(84.435, -31.325, unit="deg")
   sources = query_desi_dr11(center, 60 * u.arcsec)
   hosts = sources[sources["classification"] == "Galaxy"]
   print(hosts["LS_ID_DR11", "TYPE", "separation_arcsec", "rmag",
               "redshift", "redshift_field", "redshift_std"][:10])
   sources.write("dr11.ecsv")

在交互查找器中，``query_desi_dr11()`` 返回全部匹配的 DataFrame。
需要底图和候选标记时可直接运行下面的完整流程，半径裸数按角秒解释。

.. code-block:: python

   from jinwu.localization.host import HostGalaxyFinder

   finder = HostGalaxyFinder(coord=center, error_radius=10, search_radius=60)
   finder.run(dr11_only=True)
   inside = finder.desi_df.query("InErrorCircle and Type == 'Galaxy'")
   print(finder.plotly_html_path)

默认多星表流程也包含 DR11。``dr11_only=True`` 跳过 NED、VizieR 和 Aladin，
Plotly 直接使用 Legacy Viewer 的 grz 切图。只查一个目录也可使用
``finder.catalog_table("ls-dr11")``。重放本地 Tractor 或已联接红移的 Sweep 表时，
可调用 ``match_desi_dr11(table, center, 60 * u.arcsec)``。

普通 ``finder.run()`` 的 Plotly 底图按实际搜索范围下载，自动尝试其他巡天，
不依赖 Jupyter 的异步截图。``finder.image_query`` 给出选择和失败原因。
只需要天图时使用 :mod:`jinwu.localization.images` 中的
``download_cutout(center, 3 * u.arcmin, "field.fits")``。指定
``surveys=("RASS",)`` 可单独取 ROSAT 图。请使用新路径，并检查返回的 ``status``。
裁剪已有底图时指定视场全宽，WCS 随裁剪更新。``image.pixels`` 用于显示，测量请使用原始 FITS。

.. code-block:: python

   from jinwu.localization.images import SkyImage

   image = SkyImage.read("field.fits")
   detail = image.crop(center, 30 * u.arcsec)

* 主查询通过 `NOIRLab Astro Data Lab <https://datalab.noirlab.edu/data/legacy-surveys>`_
  的 TAP 服务，按 64 位整数 ``LS_ID_DR11`` 左联接 ``ls_dr11.tractor`` 和
  ``ls_dr11.photo_z``。保留主记录，按 ICRS 天球角距离筛选并排序。
  主查询超时、报错或截断时改用 Legacy Viewer 的 DR11 Tractor FITS。
  备用表缺少红移，查看 ``sources.meta`` 中的 ``service``、``fallback_reason``
  和 ``photo_z_available``。两处均失败会报错。空表本身不能证明完整覆盖或未探测。
* `Tractor 形态 <https://www.legacysurvey.org/dr11/catalogs/>`_ 中的
  ``REX/EXP/DEV/SER`` 作为扩展源候选。``PSF`` 是点源，
  还需 ``GAIA_POINTSOURCE`` 或 ``TYCHO2`` 标记才列为恒星候选。
  ``DUP`` 仅保留为重合记录。检查 `质量标记 <https://www.legacysurvey.org/dr11/bitmasks/>`_
  和邻源污染 ``FRACFLUX_*``，尤其留意 ``ITERATIVE`` 迭代检出。
* ``FLUX_*`` 单位为 nanomaggies。``gmag/rmag/imag/zmag`` 为未校正银河消光的
  AB 星等，仅在通量和逆方差均为正时计算。``e_rmag`` 等为一阶传播误差。
  低信噪比时应结合原始通量、逆方差和 ``snr_r`` 等判断，不能将正通量都视为显著探测。
* `红移表 <https://www.legacysurvey.org/dr11/files/>`_ 的 ``Z_SPEC`` 为参考红移，
  需核对来源 ``SURVEY``，其中 −99 表示缺失。缺少参考红移的扩展源优先列出
  含 i 波段的 ``Z_PHOT_MEAN_I``，缺失时用 ``Z_PHOT_MEAN``。
  ``redshift_std`` 是对应测光红移分布的标准差。北天没有 i 波段数据。
  候选红移不会自动成为暂现源的采用红移。

聚类
------------

``jinwu.cluster.cluster.ClusterAnalyzer`` 提供聚类与可视化辅助，
需要 ``jinwu[cluster]`` 的 pandas、seaborn 和 scikit-learn。
明确特征、缺失值、缩放、算法参数与随机状态。
聚类分组是探索结果，需独立验证选择效应与物理含义。

这些工具是分析辅助，当前不提供可直接采纳的宿主概率或完整物理分类 pipeline。
API：:mod:`jinwu.localization.catalogs`、:mod:`jinwu.localization.host`、:mod:`jinwu.cluster.cluster`。
