宿主星系、星表与聚类
====================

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
