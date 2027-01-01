按源组织的暂现源分析
====================

从同一份源和观测配置运行 EP/WXT 与 EP/FXT。Python 与 CLI 使用同一入口。
数据目录可以按仪器指定。亦可复用已经保存的 eptools 任务。下例时间以给定
UTC T0 为参考，FXT 只在批准共用谱响应的时窗内自动抽谱。
下面采用 `EP261122b 公开定位和起始时刻 <https://gcn.nasa.gov/circulars/46356>`_。
观测号、柱密度和时间窗均为示例，须按本地资料替换。

.. code-block:: python

   from jinwu.ep.epta import TApipeline

   name = "EP261122b"
   cloud = False
   pipeline = TApipeline.for_target(
       name=name, ra_deg=17.8019, dec_deg=1.8008,
       trigger_time_utc="2026-11-22T08:59:04",
       wxt_obsids="00000000001", fxt_obsids="00000000002",
       wxt_data_root="data/wxt", fxt_data_root="data/fxt",
       galactic_nh_1e22=0.03, output=f"analysis/{name}",
       fxt_response_compatible=True, fxt_segment_seconds=350.0,
       fxt_segment_window_s=(300.0, 1350.0),
       spectral_models=("powerlaw_fixed_gal", "powerlaw_free_single"),
       lightcurve_model="powerlaw",
   )
   result = pipeline.run(cloud=cloud)

单仪器观测可使用 ``observe(...)``。从已分好区域的 WXT 事件重抽谱时，将
``WXTEventInput(source_event=..., background_event=..., source_pha=..., background_pha=...,
rmf=..., arf=..., intervals=..., response_compatible=True)`` 赋给 ``wxt_events``。
多个时段的边界相对于 EP MET，或以 ``time_basis="trigger"`` 表示相对于 UTC T0 秒数。

分别配置 WXT 和 FXT
--------------------

以下 TOML 片段可以合入已有的观测配置。JSON 中使用同名嵌套字段。
Python 的 ``TApipeline.for_target`` 和 ``EPPipeline.for_target`` 接受
``wxt_spectrum``、``fxt_spectrum`` 字典。省略的字段沿用各仪器的预设。
各自的 ``group_min_counts`` 优先于共享的 ``observation.group_min``。
默认采用动态分组。配置文件中单独设置固定计数门槛会关闭动态分组。
如需覆盖共享固定门槛，按仪器设置 ``group_target_bins``。

.. code-block:: toml

    [observation.wxt_spectrum]
    fit_energy_range_keV = [0.5, 4.0]
    group_channel_range = "fit"
    channel_rule = "contained"
    group_target_bins = [20, 20]

    [observation.fxt_spectrum]
    fit_energy_range_keV = [0.3, 10.0]
    group_channel_range = "fit"
    channel_rule = "contained"
    group_target_bins = [50, 100]

各预设的默认行为见 :ref:`spectral-channel-selection`。
``wxt_events`` 可以用 ``energy_band_keV``、``channel_rule``、``group_target_bins`` 或 ``group_min``
覆盖仪器配置。联合演化图默认使用统一的观测者系 0.5–4 keV 通量。
独立 ``[events]`` 的通量默认在事件能段内积分，可用 ``flux_band_keV`` 单独指定。
事件重抽谱和 Larry 归档产品按拟合能段预选道。Larry 的配套光变固定为
0.5–4 keV，必须保留该能段并通过原始 ON/OFF 核对。

.. _epta-briefing:

值班简报与手工补充
------------------

``TApipeline`` 每版在结果目录写入 ``summary_zh.txt``。返回字典里的
``summary_zh`` 是正文，``products["summary_zh"]`` 是路径。使用预制品得到的
``TAResult`` 则读 ``result.summary_zh`` 和 ``result.products["summary_zh"]``。
可直接生成纯文本、Markdown 或 LaTeX，不会重新拟合或发送消息。

.. code-block:: python

   from jinwu.reporting import render_ta_report

   print(result["summary_zh"])
   print(render_ta_report(result, fmt="md", max_intervals=None))
   print(render_ta_report(result, fmt="latex", flux_kind="absorbed"))

   draft = render_ta_report(
       result,
       opening="各位老师好，以下是本次暂现源观测的分析进展。",
       notes=["对应体仍在核查。"],
       closing="随附光变和能谱图。",
   )

默认报告采用模型的未吸收流量，``flux_kind="absorbed"`` 读取同一拟合的吸收后流量。
两种流量都使用各自记录的积分能段。若没有所选流量，简报提示缺失。
WXT 光变使用不同的参考谱换算时，简报会另行标明。
固定谱形上限保留原有口径和已记录的置信水平。每台仪器默认最多显示三个时段，
更长的序列列出前两个及末个，并说明总数。``max_intervals=None`` 会列出全部时段。

光学汇报使用原报星等或谱密度以及实际的中点、开始或结束时间。
例如星等下限写作 ``r > 22.8``，谱密度上限用小于号。只有给出触发时刻才计算触发前后时差。
提供定位时，优先报告 FXT 地面位置，再取 FXT 北斗位置。
输入的提取中心不会充当定位结果。工作流默认半径仅用于搜索。
候选恒星和对应体的角距离不能单独确认物理关联。

只有警报时，可先独立拼接一条消息。以下均为示意数据，通知状态按实际情况填写。

.. code-block:: python

   from jinwu.reporting import render_ep_alert, format_luminosity

   alert = render_ep_alert(
       "00123456789", cmos=45, autonomous_followup=True, gcn_notice=True,
       wxt_flux=1e-10, fxt_flux=1e-11, fxt_position=(13.6710, 34.5768),
   )
   luminosity = format_luminosity(4.3e31, name=None)
   print(alert + f"若采用候选恒星的距离，估计耀发光度为 {luminosity}。")

``format_luminosity`` 仅排版给定值。光变形态、视差可靠性、物理判断和通报计划
由分析者核对后通过 ``notes`` 补充。新报告的 ``briefing`` 字段保留重排所需的
能谱参数、流量和光学原始测量。可用下面的方式打开自己此前的观测报告。
旧版 JSON 需要其记录的本地拟合文件和测光表，读取不会改写原件。

.. code-block:: python

   from jinwu.ep.reporting import load_ta_report

   saved = load_ta_report("analysis/EP261122b/observation_result.json")
   print(render_ta_report(saved, fmt="txt"))

Notebook 值班与历次结果
-----------------------

:download:`下载 EPTA 值班 Notebook <../examples/epta_duty.ipynb>`。每个源使用同一个
工作目录。最早只有 WXT 时，用 ``TApipeline.for_target(...).run()`` 建立首版。
新资料到达后，调用 ``ta.update(fxt_obsids=..., fxt_data_root=...)``，或一次传入光学
坐标、``OpticalObservation``、采用的红移及其出处。交班后用
``TApipeline.open(workdir)`` 重新打开。``ta.history()`` 查看各版输入和状态，
``ta.latest`` 返回最近完成版。``ta.run(resume=True)`` 接续未完成的更新。
旧单元格可重复运行。显式恢复先前记录的红移或坐标时，调用
``ta.update(..., force_revision=True)`` 保存新的版本。

每版的 ``flux_density.png`` 和 ``flux_density.ecsv`` 使用观测者系相对 T0 的时间。
WXT/FXT 给出去吸收的 1 keV 谱密度，光学按实际滤镜标明。
``jinwu.photometry.OpticalObservation`` 保留原报星等或 Fν、误差、上限及出处。
AB 换算使用有出处的同滤镜转换值或零点。默认保留原报的消光口径，
显式传入 ``correct_galactic_extinction=True`` 才应用有出处的逐滤镜银河消光。
对已标定的记录，可以按 :doc:`optical` 计算同历元暗暴判据或联合检查光学颜色与非探测。
光学候选坐标可单独更新，与 X 射线提取坐标独立。
更新对应体坐标后，尚未关联的测光仍在图表中标明。

.. _epta-counterparts:

值班时查对应体和历史光变
------------------------

只有定位时可以直接使用 ``run_sky``，无需先准备 WXT/FXT 数据。
``mode="counterpart"`` 查任意类型的对应体，``"both"`` 还会生成宿主和恒星候选图。
原有调用默认使用 ``"host"``。请同时使用本版 ``jinwu`` 和 ``jinwu-ep[epta]``。

.. code-block:: python

   from astropy.table import Table
   from jinwu.ep.epta import run_sky

   sky = {
       "mode": "counterpart", "online": True, "lightcurves": True,
       "localizations": [
           dict(kind="wxt", ra_deg=17.789, dec_deg=1.794,
                source="https://gcn.nasa.gov/circulars/46343"),
           dict(kind="fxt", ra_deg=17.8019, dec_deg=1.8008,
                source="https://gcn.nasa.gov/circulars/46356"),
       ],
       "counterparts": [dict(name="NOT optical candidate", ra_deg=17.80070833,
                             dec_deg=1.80052778, source="https://gcn.nasa.gov/circulars/46335")],
   }
   field = run_sky(sky, "analysis/EP261122b/sky", target={"name": "EP261122b"})
   print(field["status"], field["aladin"], field["report"])
   candidates = Table.read(field["counterpart_search"]["table"])
   print(candidates["rank", "source_id", "separation_arcsec", "simbad_Vmag",
                    "gaia_Gmag", "rgeo_pc", "rosat_id"][:5])
   print(field["lightcurves"].get("plot"), field["lightcurves"].get("services"))

这里使用 `WXT <https://gcn.nasa.gov/circulars/46343>`_、
`FXT <https://gcn.nasa.gov/circulars/46356>`_ 和
`NOT <https://gcn.nasa.gov/circulars/46335>`_ 分别报告的位置。
WXT 默认半径 3′，FXT 默认 10″，可分别覆盖 ``radius_arcsec``。
程序按最小圈选取候选，保留其余误差圈作参照。``counterparts.ecsv`` 是核查顺序，
``candidates.ecsv`` 是各星表原坐标的逐圈记录。排序、距离和交叉匹配限制见
:ref:`counterpart-catalogs`。有触发时间时请提供 ``trigger_time_utc``，用于自行校正和光变标线。

* 浏览器打开 ``aladin.html`` 即可切换光学、FXT 放大图与 ROSAT/RASS 计数图。
  页面内嵌已取得的 FITS 影像和 WCS，可离线看图、选候选。启用 Aladin Lite 交互需要联网。
  页面下方的光变图固定在本次查询坐标，切换天图中的候选不会重新发起测光。
  ``figures`` 里的 ``counterparts`` 和 ``rosat`` 保存对应 PNG。按需设
  ``aladin=False`` 或 ``rosat=False`` 关闭网页或 ROSAT 天图，后者不影响 2RXS 星表。
* 默认逐圈检查中心、内部和边界的有效像素，并检查已报对应体位置。抽样通过不代表每个像素均有曝光。
  对应体模式优先使用所选底图，失败或覆盖不全时依次尝试其他可用的 DR11、Pan-STARRS、
  SDSS、DSS2 和 SkyView DSS2。``survey`` 记录实际采用的底图。
  ``image_query.attempts`` 区分 ``no_coverage``、``partial_coverage`` 和服务错误 ``failed``。
  锁定单个服务时同时指定 ``survey`` 和 ``fallback=False``。本地 ``image_fits``、
  ``detail_image_fits``、``rosat_image_fits`` 应包含天球 WCS。
* 天区、各目录及光变分别记录状态。``partial`` 可伴随可用的图和数据，
  空表或查询失败不能推导出上限。``cloud=False`` 的值班流程默认只读本地数据和缓存，
  显式设置 ``sky["online"]=True`` 可单独联网查巡天，不会提交 EP 数据处理任务。

更新已有值班目录
~~~~~~~~~~~~~~~~

同一份 ``sky`` 可传给 ``TApipeline.for_target``，也可写在 ``jinwu-ep run`` 配置的
``sky`` 节。只有天区信息时仍需提供 ``target`` 的名称、坐标和输出目录。
在同一目标的既有值班目录上，``ta.update`` 合并 ``sky`` 的顶层选项，整项替换
``lightcurves``。只更新天区会复用上一版的 X 射线测量。

.. code-block:: python

   from jinwu.ep.epta import TApipeline

   ta = TApipeline.open("analysis/EP261122b")
   revision = ta.update(sky={**sky, "enabled": True})
   print(revision["summary_zh"])
   if revision["sky"]["lightcurves"].get("plot"):
       display(revision.plot_lightcurves())  # Jupyter

   # 先核对候选表，再指定要查询的源。可换成表中其他名称或 C2 等序号。
   revision = ta.update(sky={"lightcurves": {
       "target": "NOT optical candidate", "ztf": True, "hiligt": ["RosatSurvey"],
   }})

``lightcurves=True`` 查询 HILIGT 的 ROSAT 巡天结果，并使用已有的 eRASS1 星表与 EP 流量。
传字典时只增加明确指定的服务。默认使用唯一的已报对应体，没有已报坐标时取 C1。
若有多个已报坐标或找不到唯一目标，返回 ``needs_target``。C1 随定位和目录更新可能改变，
持续跟踪同一源时优先用有出处的名称和坐标。已知位置还可跳过天区搜索。

.. code-block:: python

   from astropy.coordinates import SkyCoord
   from jinwu.ep.epta import run_lightcurves

   pos = SkyCoord(29.86137, 30.72672, unit="deg")
   curves = run_lightcurves(pos, "analysis/photometry", name="AT2020wol",
                            atlas_file="job01088.txt", ztf=True,
                            mjd_min=59101, mjd_max=59153, hiligt=["RosatSurvey"])
   print(curves["services"], curves["report"])

``atlas_file`` 可使用 `公开的 ATLAS 示例 <https://github.com/thespacedoctor/plot-results-from-atlas-force-photometry-service/blob/master/job01088.txt>`_。
联网强制测光需显式设 ``atlas=True``，令牌只从环境变量 ``ATLAS_TOKEN`` 读取。
给出光学 UTC MJD 起止值或 T0，在线 ATLAS 默认查询 T0 前 30 天至后 1 天。
``wait_seconds`` 默认 60，超时返回 ``pending``。在原目录使用相同坐标和时间窗重试会接续已保存的任务。
已完成的值班版本用 ``ta.update(sky=..., force_revision=True)`` 新建重试版本。
离线可传 ``ztf_file`` 和 ``hiligt_files={"RosatSurvey": "rass.json"}``。
如文件带查询标签 ``_label``，应与对应的任务名一致。单独调用 ``run_lightcurves``
时也可传 ``erass1`` 原始表和有自行时的 ``erass_center``（2020 年的 ``SkyCoord``）。

``lightcurves.png`` 对比观测者系的各自能段、误差和上限。光学起止时间不裁掉历史 X 射线。
``xray.ecsv`` 保留原能段、模型、上限标记和返回的置信信息。箭头标出限值，空心符号提示形状需复核
或误差缺失。拟合状态不可用的点留在表内并设为 ``usable=False``。外部点不参与 EP 拟合，
不能直接用不同能段或不同吸收口径的流量推算增亮倍数。

光学定位图与宿主候选
--------------------

TA 默认启用天区分析。配置中的 ``sky.localizations`` 为带出处的 ICRS
位置列表。每项提供 ``kind``、``ra_deg``、``dec_deg`` 和 ``source``。
``kind`` 可取 ``wxt_ground``、``fxt_beidou``、``fxt_ground``，默认半径
分别为 180、20、10 角秒。明确给出的 ``radius_arcsec`` 优先，可用
``confidence`` 记录已知的置信度，例如 ``0.9``。缺少定位来源时在配置中补充定位表。
``sky.counterparts`` 支持已有对应体的名称、坐标和出处。

天区联网依赖通过 ``pip install 'jinwu-ep[epta]'`` 安装。默认星表加入 DESI
Legacy Imaging Surveys DR11。CDS 不可用时，把星表和底图都指定为 ``ls-dr11``，
即可独立运行。这段 ``sky`` 配置也可直接传给 ``TApipeline.for_target``。

.. code-block:: python

   from jinwu.ep.epta.sky import run_sky

   sky = {
       "localizations": [{"kind": "fxt_ground", "ra_deg": 84.435,
                          "dec_deg": -31.325, "radius_arcsec": 10,
                          "source": "Example position"}],
       "catalogs": ["ls-dr11"],
       "survey": "ls-dr11",
   }
   result = run_sky(sky, "analysis/sky")
   print(result["catalogs"]["ls-dr11"], result["candidates"])

查询 DR11 时优先用 Legacy Viewer 的 grz 图，宽场降采样后另取 FXT 局部切图。
未指定底图时还可使用 Pan-STARRS DR1、SDSS DR9 和 DSS2。宿主模式显式指定 ``sky.survey`` 时默认
只访问该底图服务。离线可传入 ``sky.image_fits`` 和 ``sky.catalog_files``，
后者按目录名映射到本地表路径。DR11 支持原始 Tractor FITS 或已保存的 ECSV。
形态、测光和红移字段见 :doc:`catalogs`。

宿主候选和近邻恒星分别输出 PNG。每张图保留定位圈和已知光学对应体，
最多标出距离最精确 X 射线位置最近的五个对象。这里的距离指天球角距离。
Gaia 恒星标记使用有明确的 DSC-Combmod 恒星概率且概率至少为 0.9 的记录。
候选 ECSV 逐圈保留所有匹配以及分类证据。``separation_arcsec`` 为到该圈中心的距离。
给出 ``sky.counterparts`` 时，``nearest_counterpart`` 和
``counterpart_separation_arcsec`` 另列最近的光学候选及其角距离，不改变筛选半径。
目录数据和服务状态
保存在天区报告中。计划外观测和无网环境可设 ``sky.enabled=false``。
宿主物理关联须结合独立观测证据。天区阶段可用 ``jinwu.ep.epta.sky.run_sky``
在原输出的 ``sky/`` 下单独重试。

CLI 文件兼容入口
----------------

.. code-block:: json

   {
     "target": {
       "name": "EP261122b",
       "ra_deg": 17.8019,
       "dec_deg": 1.8008,
       "trigger_time_utc": "2026-11-22T08:59:04",
       "output": "analysis/EP261122b"
     },
     "observation": {
       "cloud": false,
       "wxt_obsids": ["00000000001"],
       "fxt_obsids": ["00000000002"],
       "wxt_data_root": "data/wxt",
       "fxt_data_root": "data/fxt",
       "galactic_nh_1e22": 0.03
     },
     "transient": {
       "fxt": {
         "response_compatible": true,
         "segment_seconds": 350.0,
         "segment_window_s": [300.0, 1350.0]
       }
     },
     "fit": {"models": ["powerlaw_fixed_gal", "powerlaw_free_single"]},
     "lightcurve": {"model": "powerlaw", "observable": "flux"}
   }

将示例保存为 ``target.json``，在终端运行 ``jinwu-ep run target.json``。也可继续使用原有 TOML。
文件内相对路径从配置文件所在目录解析，Python 具名参数中的路径相对当前工作目录。
用 ``run(resume=True)`` 恢复任务。
同一科学配置可在 Python 与 CLI 之间续跑，输出目录和云端连接设置不计入科学请求。
Larry 和显式 WXT 事件阶段通过文件指纹验证已完成产物。一次执行中断或文件发生变化时，
续跑会在同一分析目录建立带编号的新尝试，报告指向新的产物目录。此前无内容清单的
旧产物作为历史保留，首次续跑创建一次可验证的新尝试。
定点 WXT 需要手动复核区域时，可访问 ``pipeline.wxt_pipelines`` 中相应的分析对象。

已经构造 ``TAInput`` 的调用可以使用 ``TApipeline(TAInput(...)).run()``，返回
``TAResult``。已有的 ``TAPipeline`` 和 ``analyze_transient(...)`` 调用继续可用。

本地观测与远端任务
------------------

* **手动指定本地目录。** 用 ``observation.wxt_data_root`` 和
  ``observation.fxt_data_root`` 分别指向观测产物目录，也可以用 ``observation.data_root``
  指定共同父目录。WXT 也接受 Larry 归档 ZIP，FXT 可直接选二轮 ``l22`` 产物目录。
  观测号按 11 位字符串传入。已经明确选好输入时，也可直接在 ``wxt`` 列表或 ``fxt``
  对象中指定该仪器的 ``root``，或者用 ``wxt_events`` 指定源和背景事件对。
* **用一个开关选择处理位置。** 安装 ``jinwu-ep`` 时会装入
  ``eptatools``（Python 导入名 ``eptools``）。把 ``cloud`` 改为 ``True``，
  即可为缺少产物的观测提交处理。``False`` 使用本地目录和已验证下载，
  全程离线。也可在配置文件中设置 ``observation.cloud``。
  Python 的 ``cloud=`` 和 CLI 的 ``--cloud`` / ``--no-cloud`` 优先于文件中的设置。
  省略开关时沿用原有的本地查询和已有任务恢复行为。
  WXT 需提供 CMOS 和触发时刻，FXT 按坐标和触发时刻查询，在取回后核对观测号。
  可以混用一台仪器的本地目录和另一台仪器的远端任务。同一仪器的远端任务需覆盖
  本次配置选择的观测。
* **恢复已有任务和取回产物。** 将 eptools UUID 写入 ``observation.jobs`` 的
  ``wxt`` 或 ``fxt`` 字段，沿用原参数和输出目录。任务若等待区域或堆积复核，
  ``result["pending"]`` 记录任务和状态。例如，向 WXT 任务提交复核文件可用
  ``jinwu-ep resume wxt JOB_ID --review-file background.reg``，FXT 使用 ``fxt``。
  再用 ``pipeline.run(cloud=True, resume=True)`` 或 ``jinwu-ep run target.json --cloud --resume``
  继续，完成的产物会自动取回。``wait=False`` 或 ``--no-wait`` 可在查询状态后返回。

独立的远程连接配置
------------------

将本机的 SSH 设置保存在独立的 ``connections.json``。同一份事件配置可交给使用不同
服务器、账号或 SSH 别名的合作者。事件中的 ``remote.wxt`` 和 ``remote.fxt``
继续用于仪器的任务参数。

.. code-block:: json

   {
     "hosts": {
       "wxt": {
         "alias": "wxt-example",
         "hostname": "wxt.example.org",
         "port": 2222,
         "username": "wxt-user",
         "key_filename": "keys/wxt"
       },
       "fxt": "fxt-example"
     },
     "remote_job_roots": {
       "wxt": "/srv/eptools/wxt-jobs"
     }
   }

``hosts`` 与 ``remote_job_roots`` 均可省略，也可只设置一台仪器。仪器的主机配置
接受 SSH 别名或对象。显式 ``alias`` 优先于 ``EPTAT_WXT_HOST`` / ``EPTAT_FXT_HOST``，
未设置时采用 eptools 的默认别名。eptools 使用 ``~/.ssh/config``
补充省略的连接字段。未设置的任务根目录沿用 eptools 默认值，显式根目录须是远端
共享目录的绝对 POSIX 路径。JSON 中的相对 ``key_filename`` 从 JSON 所在目录解析，
传入 Python 字典时从当前工作目录解析。

Python 的 ``TApipeline.run`` 和 ``observe`` 接受 ``remote_config``。
多个事件可重复传入同一个配置对象。

.. code-block:: python

   from jinwu.ep import HostProfile, RemoteConfig

   wxt_host = HostProfile(alias="wxt-example", port=2222, key_filename="keys/wxt")
   connection = RemoteConfig.from_hosts(wxt=wxt_host, fxt="fxt-example",
                                        wxt_job_root="/srv/eptools/wxt-jobs")
   result = pipeline.run(cloud=True, remote_config=connection)

已有文件可用 ``RemoteConfig.load`` 读取。CLI 的
``run``、``observe``、``submit``、``status``、``download``、
``resume`` 和 ``captcha`` 均支持 ``--remote-config connections.json``。

.. code-block:: bash

   jinwu-ep run target.json --cloud --remote-config connections.json
   jinwu-ep resume wxt JOB_ID --review-file background.reg --remote-config connections.json

可用 ``--ssh-password``（Python 中为 ``ssh_password=True``）交互输入 SSH 密码。
连接配置也可提供 ``hosts.<instrument>.password``。FXT 数据中心账号与密码
通过原有的 ``EPTAT_EP_USERNAME``、``EPTAT_EP_PASSWORD`` 或提交前的提示提供。
恢复源分析时，任务状态核对主机名、端口、SSH 账号和任务根目录。旧状态按已记载
的 SSH 别名恢复，随后记下当前连接身份。分析报告与任务状态均只记录所需的
非密码字段。使用 ``cloud=False`` 或 ``--no-cloud`` 时，直接从本地输入和已验证
的下载继续工作。

本机 Docker 归约
----------------

``LocalDockerConfig`` 为两台仪器复用本地工作目录和 Docker context。图像使用
已载入的镜像标签，CALDB 由 runner 只读挂载。原始观测与输出使用工作目录中的不同路径。

.. code-block:: python

   from jinwu.ep import LocalDockerConfig

   local = LocalDockerConfig(
       workspace="/shared/ep", context="desktop-linux",
       wxt_image="wxt:local", wxt_caldb="/caldb/wxt",
       fxt_image="fxt:local", fxt_caldb="/caldb/fxt",
   )
   local.wxt_runner().run_pipeline("raw/wxt-obs", "reduced/wxt-obs")
   local.fxt_runner().run_chain("raw/fxt-obs", "reduced/fxt-obs")

归约完成并核对仪器需要的区域、响应与复核设置后，将本机产物目录分别传给
``wxt_data_root`` 和 ``fxt_data_root``，使用 ``pipeline.run(cloud=False)`` 做后续分析。

仪器处理与源级汇总
------------------

* WXT 定点事件适用原有时标、Bayesian Blocks 和分段抽谱流程。已分好区域的
  WXT 事件可将当前 ``events`` 配置改为 ``wxt_events`` 与 FXT 一起处理，
  分段边界由 ``wxt_events.intervals`` 给出。Larry 已归档光变按 T100 谱定标，
  T100 谱形在图中仅显示一次。
* FXT 对同一时段保留 FXTA/B 各自的响应和本底。``segment_seconds`` 按源区、
  背景区及参与模块的共同有效时段切分，保存 GTI 及实际分段。明确指定的
  ``intervals`` 按观测号优先采用。时间窗相对于目标 T0，无 T0 时为 EP MET。
  分段失败保留诊断。通量上限遵循显式的非探测与假设谱形配置。
* ``evolution/spectral_evolution.json`` 保存观测者系通量、可用的单幂律光子指数
  和吸收参数，并记录各拟合的能段、模型、状态与报告来源。配套 PNG 使用共同 T0。
  吸收区分固定银河柱密度、指定红移的额外柱密度和零红移总等效柱密度。共享柱密度
  只在联立拟合的支持窗中展示一次。折断幂律的两段指数在候选谱报告中查阅。
  EP 的共同展示通量采用观测者系 0.5–4 keV 去吸收定义。
* 独立设定时间模型。默认按光变产品拟合。使用
  ``transient.joint_flux_fit`` 可对互不重叠的分段谱通量启用共同拟合，
  此时 Larry 的条件定标通量仅保留在图和表中。各拟合继续记录误差近似和上限使用规则。
  对已有分箱的其他仪器可直接调用
  ``jinwu.timing.temporal_fit.fit_binned_lightcurve``。输入依次为箱起止时间、测量值、
  下误差、上误差和曝光时间，时间量均为秒。可选的 GTI 与箱边界使用同一时间轴。
  ``save_binned_lightcurve_fit`` 输出逐箱预测和 PNG。
  EP 的常规时序模型用于通量。计数率保留图和表，横纵轴均为线性，无需拟合。
  通量图的横纵轴采用对数刻度，范围触及零的轴使用对称对数刻度。

扩展边界
--------

通用分析入口见 :doc:`../compatibility`。通用分阶段基类是 ``InstrumentPipeline``，
``SourceAnalysisPipeline`` 消费已归约的 OGIP 谱和带单位光变，复用
``fit_prepared``、``fit_binned_lightcurve`` 与 ``plotstyle``。
EP 的源级入口也调用这些共享拟合与绘图接口。EP 插件负责观测查找、时间基准、
事件归约、响应选择及仪器定标，``RemoteConfig`` 和 eptools 只由 EP 侧使用。
同历元联合和同一源不同历元的汇总各有自己的选择规则。

实现原型时比较了直接扩展 EP 的 TA、由源级入口编排现有仪器流程、将原始数据
发现加入 ``SourceAnalysisPipeline``。当前选择源级编排，便于保留 WXT 跨箱共享吸收
和 FXT 同窗模块联合，也便于以后用另一个真实仪器来检验配置边界。
已有插件的仪器与数据格式可由配置选择。新的数据格式或校准规则需要先提供相应的
仪器实现或转换成已有输入契约。

``EFXT_WXT_data_processing``（``dd5a3f5``）分开运行事件归约和源分析，分别设置
光变 S/N 分箱和抽谱计数阈值，输出全暴、峰值及分段 PHA。JinWu 在定点事件路径中
由 WXT 插件管理时标和抽谱，也可以对 Larry 已归档光变和 T100 谱定标。
``EFXT_FXT_data_processing``（``419b7a2``）分开处理初始归约、区域、堆积复核、
亮源环区和响应重算。已有二轮 ``l22`` 产物可通过 ``observation.fxt_data_root``
使用，按同一观测的 FXTA/B 产品分别保留背景和响应。需要分段重抽谱时，在配置中
注明堆积复核情况和响应能否在指定时窗内共用。

可选光学测光沿用 ``LightcurveProduct`` 的带单位 ECSV 路径接入同一时间轴。
滤镜、测光系统、消光和单位单独保留。各波段的物理量和能带不同，是否联合做
物理拟合由对应波段的模型决定。

`eptools <https://pypi.org/project/eptatools/>`__ 提供已支持的远端提交、暂停与下载，
由 EP 产品获取层调用。

EPTools（Copyright (c) 2024 LAujust，MIT）提供方法和流程参考。源级入口参考 EPTA，
单观测对照参考其 XSELECT 和 PyXspec 工作流。WXT 单帧筛查参考 EPTools 的
``utils.check_cosmic_ray`` 方法。JinWu EP 的分发包含署名和完整 MIT 许可文本。
`EPTools 源码 <https://github.com/LAujust/EPTools/tree/1a2b6c0fa29da6f843767428c98214a950e4fcfb>`__ ·
`上游 MIT 许可 <https://github.com/LAujust/EPTools/blob/1a2b6c0fa29da6f843767428c98214a950e4fcfb/LICENSE>`__。
