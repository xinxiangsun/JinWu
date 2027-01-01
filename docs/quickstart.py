"""JinWu 快速上手。模拟数据，可用 python docs/quickstart.py 或在 Jupyter 中 %run。"""

# %% 在仓库内优先使用当前源码。已经安装对应版本时，只需 import jinwu as jw。
from pathlib import Path
import sys

here = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
for root in (here, here.parent):
    src = root / "packages/jinwu/src"
    if (src / "jinwu/__init__.py").is_file():
        if str(src) not in sys.path:
            sys.path.insert(0, str(src))
        break

import jinwu as jw

# %% 拟合净计数率。时间为秒，误差与计数率同为 ct/s。
time = [0, 1, 2, 3, 4]
rate = [-0.2, 1.1, 1.9, 2.8, 4.1]
fit = jw.fit_lc(time, rate, error=0.2, model="linear")
print(fit.summary())
parameters = jw.table(fit, units={"slope": "ct / s2", "intercept": "ct / s"})
print(parameters)
ax, residual = fit.plot(ylabel="Net rate (counts/s)")

# %% 测量另一个已扣背景的脉冲。缺少一侧半高点时，宽度为 None。
pulse = jw.pulse(time, [0, 2, 8, 4, 0])
print("FWHM", pulse.fwhm, "asymmetry", pulse.asymmetry)

# %% 计算静止系谱峰和各向同性等效能量。输入能量为 keV，fluence 为 erg/cm²。
burst = jw.energetics(
    redshift=2, observer_band=(10, 1000), fluence=2e-6,
    alpha=-1, beta=-2.3, epeak=150,
)
print(burst.samples["epeak_rest", "eiso", "extrapolated_fraction"])

# %% 审核结果后可选保存。图片可覆盖同名文件，导表默认拒绝覆盖。
# jw.save_figure(ax.figure, "lightcurve")
# jw.export_table(parameters, "parameters")
