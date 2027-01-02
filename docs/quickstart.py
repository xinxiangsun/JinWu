"""用模拟数据运行 JinWu。可逐段执行，默认不写文件。"""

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

# %% 测量脉冲
import jinwu as jw

time = range(-5, 6)  # 相对触发时刻的秒数
rate = [
    0.2, -0.3, 0.5, 2.6, 5.4, 8,
    6.4, 2.4, 1.1, 0.1, -0.4,
]
pulse = jw.pulse(time, rate)
print(pulse.peak_time, pulse.fwhm)

# %% 拟合与残差
fit = jw.fit_lc(
    time, rate,
    error=0.3, model="gaussian",
)
print(fit.summary())
ax, residual = fit.plot(
    ylabel="Net rate (counts/s)"
)

# %% 生成参数表
units = {
    "amplitude": "ct / s",
    "mean": "s", "sigma": "s",
}
parameters = jw.table(fit, units=units)
print(parameters[
    "parameter", "value", "unit",
    "minus", "plus",
])

# %% 独立的源区与背景区计数示例
snr = jw.snr(
    20, 80, method="pp", alpha=0.1
)
print(round(snr, 2))

# %% 另一个示例，已知红移和观测谱峰
print(jw.rest_epeak(150, redshift=2))
print(jw.rest_duration(30, redshift=2))

# %% 由能量注量和 Band 谱计算各向同性等效能量
burst = jw.energetics(
    redshift=2, observer_band=(10, 1000),
    fluence=2e-6,
    alpha=-1, beta=-2.3, epeak=150,
)
print(burst.samples["k_correction"])
print(burst.samples["eiso"])
print(burst.samples["extrapolated_fraction"])

# %% 按需取消注释。图片会覆盖同名文件，导表默认拒绝覆盖。
# images = jw.save_figure(ax.figure, "results/pulse")
# files = jw.export_table(parameters, "results/parameters")

# %% 有本地 OGIP 文件时，换成实际路径再取消注释。
# data = jw.readfits("source.lc")
# print(data.kind)
