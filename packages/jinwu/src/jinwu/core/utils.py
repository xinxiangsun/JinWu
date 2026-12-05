'''
Date: 2025-05-30 17:43:59
LastEditors: Xinxiang Sun sunxx@nao.cas.cn
LastEditTime: 2025-11-07 14:35:02
LastEditTime: 2025-09-25 20:34:19
FilePath: /research/jinwu/src/jinwu/core/utils.py
'''
from importlib import import_module as _import_module

# Retain names exported by the historical wildcard API.
from pathlib import Path
from typing import Optional, Union
import gzip
import os
import shutil

import numpy as np

from jinwu._lf_compat import lf_installed as _lf_installed
from jinwu.integrations.nhtot import _parse_nhtot_response, nhtot
from jinwu.physics.basic import HydroDynamics, SFH
from jinwu.statistics.significance import li_ma_snr, snr


def generate_download_url(isot_time):
    """GBM poshist URL 的兼容入口 / Deprecated compatibility wrapper for a GBM URL.

    isot_time 传给 jinwu.fermi.gbm.generate_download_url，返回其结果。
    调用时发 DeprecationWarning，需安装相应 Fermi 插件；不下载文件。
    Forward isot_time and return the Fermi implementation's result. Emit
    DeprecationWarning; require the instrument plugin. No file is downloaded.

    .. deprecated:: 0.2.0
        使用 / Use ``jinwu.fermi.gbm.generate_download_url``."""
    import warnings

    warnings.warn(
        "jinwu.core.utils.generate_download_url is deprecated since 0.2.0; "
        "use jinwu.fermi.gbm.generate_download_url instead "
        "(install the 'jinwu[fermi]' extra).",
        DeprecationWarning,
        stacklevel=2,
    )
    from jinwu.fermi.gbm import generate_download_url as _gbm_generate_download_url

    return _gbm_generate_download_url(isot_time)


_MOVED = {
    "extract_all_gz_recursive": "jinwu.utils.compression",
    "gunzip": "jinwu.utils.compression",
    "positive_scalar_or_none": "jinwu.timing.binning",
    "format_math_label": "jinwu.plotting.plotstyle",
    "needs_sci": "jinwu.plotting.plotstyle",
    "get_asym_err": "jinwu.integrations.xspec.results",
    "flux_err_from_log10": "jinwu.integrations.xspec.results",
    "generate_xspec_result": "jinwu.integrations.xspec.results",
}
_TRIGGER_EXPORTS = {"BackgroundSimple", "LightcurveSNREvaluator", "TriggerDecider"}


def __getattr__(name: str):
    if name in _TRIGGER_EXPORTS:
        from jinwu._lf_compat import lf_module

        module = lf_module("trigger")
    elif name in _MOVED:
        module = _import_module(_MOVED[name])
    else:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(module, name)
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()) | _MOVED.keys() | _TRIGGER_EXPORTS)


__all__ = [name for name in globals() if not name.startswith("_")] + list(_MOVED)
if _lf_installed():
    __all__.extend(sorted(_TRIGGER_EXPORTS))
