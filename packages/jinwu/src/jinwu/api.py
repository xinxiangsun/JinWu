"""JinWu 常用分析函数。推荐 ``import jinwu as jw``，原有 ``jinwu.api`` 仍可用。

读取
    ``jw.readfits(path)`` 是通用读取入口，返回事件、光变、能谱或响应对象。
光变
    read_lc、net_lc、fit_lc、pulse、lags、txx、snr、check_background。
能谱
    spectrum 准备文件，scan 扫描谱形，fit_spectrum 运行 XSPEC 或 BXA。
物理量
    kcorr、eiso、liso、rest_epeak、energetics、beta_ox、gamma0、closure。
输出
    table、export_table、save_figure、compare_runs。

例如，``jw.fit_lc([1, 2, 3, 4], [3, 5, 7, 9], .2, model="linear")``。
用 ``help(jw.fit_lc)`` 查看具体参数。各入口按需加载，长名称仍可从原模块导入。
"""

from typing import TYPE_CHECKING as _TYPE_CHECKING

from jinwu._exports import _lazy_exports

if _TYPE_CHECKING:
    from jinwu.time import Time
    from jinwu.io.api import readfits, read_evt, read_lc, read_pha
    from jinwu.io.response import read_rmf, read_arf, read_rsp
    from jinwu.workflows.lightcurve import build_net_lightcurve as net_lc, fit_lc, pulse
    from jinwu.timing.temporal_fit import fit_binned_lightcurve as fit_binned_lc
    from jinwu.timing.timescale import txx
    from jinwu.timing.lags import spectral_lags as lags
    from jinwu.statistics.significance import snr
    from jinwu.timing.morphology import classify_spectral_evolution as spectral_trend
    from jinwu.timing.background import background_stability as check_background
    from jinwu.spectral.spectrum_prep import spectrum
    from jinwu.spectral.fit import fit_spectral as fit_spectrum
    from jinwu.spectral.profiles import scan, ProfileScan
    from jinwu.spectral.upperlimit import estimate_upper_limit as upper_limit
    from jinwu.instruments.config import instrument
    from jinwu.physics.energetics import (
        energetics,
        k_correction as kcorr,
        eiso,
        liso,
        restframe_epeak as rest_epeak,
        restframe_duration as rest_duration,
        restframe_lightcurve as rest_lc,
        fluence_ratio,
        photon_to_fnu,
    )
    from jinwu.physics.optical import (
        Bandpass,
        band_extinction as extinction,
        deredden,
        beta_ox,
        lyman_break_scan as lyman_break,
    )
    from jinwu.physics.afterglow import (
        afterglow_peak,
        initial_lorentz_factor as gamma0,
        closure_relations as closure,
    )
    from jinwu.physics.relations import GRB_RELATIONS as relations
    from jinwu.statistics.stacking import (
        FluxLikelihood,
        FluxRatioEvent,
        stack_flux_ratio as stack_ratio,
    )
    from jinwu.workflows.comparison import compare_runs
    from jinwu.reporting.tables import (
        parameter_table as table,
        export_parameter_table as export_table,
    )
    from jinwu.plotting.plotstyle import save_figure

_EXPORTS = {
    # 数据与光变
    "Time": "jinwu.time",
    "readfits": "jinwu.io.api",
    "read_evt": "jinwu.io.api",
    "read_lc": "jinwu.io.api",
    "read_pha": "jinwu.io.api",
    "read_rmf": "jinwu.io.response",
    "read_arf": "jinwu.io.response",
    "read_rsp": "jinwu.io.response",
    "net_lc": ("jinwu.workflows.lightcurve", "build_net_lightcurve"),
    "fit_lc": "jinwu.workflows.lightcurve",
    "pulse": "jinwu.workflows.lightcurve",
    "fit_binned_lc": ("jinwu.timing.temporal_fit", "fit_binned_lightcurve"),
    "txx": "jinwu.timing.timescale",
    "lags": ("jinwu.timing.lags", "spectral_lags"),
    "snr": "jinwu.statistics.significance",
    "spectral_trend": ("jinwu.timing.morphology", "classify_spectral_evolution"),
    "check_background": ("jinwu.timing.background", "background_stability"),
    # 能谱
    "spectrum": "jinwu.spectral.spectrum_prep",
    "fit_spectrum": ("jinwu.spectral.fit", "fit_spectral"),
    "scan": "jinwu.spectral.profiles",
    "ProfileScan": "jinwu.spectral.profiles",
    "upper_limit": ("jinwu.spectral.upperlimit", "estimate_upper_limit"),
    "instrument": "jinwu.instruments.config",
    # 本征物理量
    "energetics": "jinwu.physics.energetics",
    "kcorr": ("jinwu.physics.energetics", "k_correction"),
    "eiso": "jinwu.physics.energetics",
    "liso": "jinwu.physics.energetics",
    "rest_epeak": ("jinwu.physics.energetics", "restframe_epeak"),
    "rest_duration": ("jinwu.physics.energetics", "restframe_duration"),
    "rest_lc": ("jinwu.physics.energetics", "restframe_lightcurve"),
    "fluence_ratio": "jinwu.physics.energetics",
    "photon_to_fnu": "jinwu.physics.energetics",
    # 光学与余辉
    "Bandpass": "jinwu.physics.optical",
    "extinction": ("jinwu.physics.optical", "band_extinction"),
    "deredden": "jinwu.physics.optical",
    "beta_ox": "jinwu.physics.optical",
    "lyman_break": ("jinwu.physics.optical", "lyman_break_scan"),
    "afterglow_peak": "jinwu.physics.afterglow",
    "gamma0": ("jinwu.physics.afterglow", "initial_lorentz_factor"),
    "closure": ("jinwu.physics.afterglow", "closure_relations"),
    # 样本与输出
    "relations": ("jinwu.physics.relations", "GRB_RELATIONS"),
    "FluxLikelihood": "jinwu.statistics.stacking",
    "FluxRatioEvent": "jinwu.statistics.stacking",
    "stack_ratio": ("jinwu.statistics.stacking", "stack_flux_ratio"),
    "compare_runs": "jinwu.workflows.comparison",
    "table": ("jinwu.reporting.tables", "parameter_table"),
    "export_table": ("jinwu.reporting.tables", "export_parameter_table"),
    "save_figure": "jinwu.plotting.plotstyle",
}

__all__ = list(_EXPORTS)
__getattr__, __dir__ = _lazy_exports(globals(), _EXPORTS)
