'''
Date: 2025-05-30 17:43:59
LastEditors: Xinxiang Sun sunxx@nao.cas.cn
LastEditTime: 2025-11-07 14:35:02
LastEditTime: 2025-09-25 20:34:19
FilePath: /research/jinwu/src/jinwu/core/utils.py
'''
from jinwu.physics.basic import HydroDynamics, SFH
from jinwu.integrations.nhtot import _parse_nhtot_response, nhtot

import numpy as np
from typing import Optional, Union
import os
import gzip
import shutil
from pathlib import Path


def positive_scalar_or_none(v: object) -> Optional[float]:
    """Return the finite positive median of a scalar/array, else ``None``."""
    if v is None:
        return None
    try:
        arr = np.asarray(v, dtype=float).reshape(-1)
    except Exception:
        return None
    if arr.size == 0:
        return None
    val = float(np.nanmedian(arr))
    if (not np.isfinite(val)) or val <= 0.0:
        return None
    return val


def needs_sci(x: float) -> bool:
    """Return True when a label value is better shown with scientific notation."""
    ax = abs(x)
    if ax == 0 or not np.isfinite(ax):
        return False
    exponent = int(np.floor(np.log10(ax)))
    return exponent <= -3 or exponent >= 4


def format_math_label(name_math: str, val: float, lo: float | None, up: float | None) -> str:
    """Format a Matplotlib mathtext value with optional asymmetric errors."""
    use_sci = needs_sci(val)
    if lo is not None and up is not None and np.isfinite(lo) and np.isfinite(up) and (lo > 0 or up > 0):
        if use_sci:
            exponent = int(np.floor(np.log10(abs(val)))) if val != 0 else 0
            scale = 10.0 ** exponent
            value, upper, lower = val / scale, up / scale, lo / scale
            return f"${name_math} = {value:.3g}^{{+{upper:.2g}}}_{{-{lower:.2g}}} \\times 10^{{{exponent}}}$"
        return f"${name_math} = {val:.3g}^{{+{up:.2g}}}_{{-{lo:.2g}}}$"
    if use_sci and val != 0:
        exponent = int(np.floor(np.log10(abs(val))))
        value = val / (10.0 ** exponent)
        return f"${name_math} = {value:.3g} \\times 10^{{{exponent}}}$"
    return f"${name_math} = {val:.3g}$"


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


def extract_all_gz_recursive(root_path: Union[str, os.PathLike, Path], 
                             remove_gz: bool = True,
                             verbose: bool = True) -> int:
    """递归解压 gzip 文件 / Recursively extract .gz files under a directory.
    
    root_path 须为存在目录，否则抛 FileNotFoundError/NotADirectoryError。
    输出路径仅移除最后 .gz 后缀，以 wb 写入，已有同名输出会覆盖。
    remove_gz=True（默认）在解压后删除压缩文件；verbose 控制进度打印。
    Require an existing directory, otherwise raise FileNotFoundError or
    NotADirectoryError. Remove the final .gz suffix for output; existing output
    files are overwritten. Default remove_gz=True deletes compressed originals
    after extraction. verbose controls routine progress printing.
    
    返回成功完成处理的文件数。逐文件异常打印后跳过，不回滚已写文件，
    即使 verbose=False 也会打印错误。不会核验解压后科学产品内容。
    Return successfully processed file count. Per-file failures are printed and
    skipped without rollback, even when verbose=False; partially written outputs
    can remain. Scientific product contents are not validated."""
    
    # 统一转换为 pathlib.Path 对象
    root = Path(root_path)
    
    if not root.exists():
        raise FileNotFoundError(f"路径不存在: {root}")
    
    if not root.is_dir():
        raise NotADirectoryError(f"不是目录: {root}")
    
    count = 0
    
    # 递归查找所有 .gz 文件
    for gz_file in root.rglob('*.gz'):
        try:
            # 生成输出文件路径（移除 .gz 后缀）
            output_file = gz_file.with_suffix('')
            
            if verbose:
                print(f"解压: {gz_file} -> {output_file}")
            
            # 解压
            with gzip.open(gz_file, 'rb') as f_in:
                with open(output_file, 'wb') as f_out:
                    shutil.copyfileobj(f_in, f_out)
            
            # 删除原 .gz 文件
            if remove_gz:
                gz_file.unlink()
                if verbose:
                    print(f"  已删除: {gz_file}")
            
            count += 1
            
        except Exception as e:
            print(f"❌ 错误处理 {gz_file}: {e}")
            continue
    
    if verbose:
        print(f"\n✅ 总共解压 {count} 个文件")
    
    return count


# 便捷别名
def gunzip(root_path, remove_gz=True, verbose=True):
    """递归解压的别名 / Delegate to extract_all_gz_recursive with identical arguments.

    默认删除压缩原件、可覆盖既有输出；返回成功处理数，行为同主函数。
    Defaults delete .gz originals and may overwrite outputs; return the same count."""
    return extract_all_gz_recursive(root_path, remove_gz, verbose)


# Legacy LF/redshift extrapolator moved out of core utilities.

def get_asym_err(param):
    """读取 XSPEC 参数端点距离 / Return absolute distances to XSPEC error endpoints.

    从 param.error[:2] 减去 param.values[0]，返回 (low_distance, high_distance)。
    单位同参数原生单位；读取失败抛 RuntimeError。当前不检查 XSPEC 的
    误差状态、端点顺序或是否完成 error 扫描，不能据此认证可信区间有效。
    Subtract the parameter value from the first two error endpoints and return
    absolute distances in native units. Access failures raise RuntimeError. Error
    status, endpoint ordering and completed profiling are not checked, so returned
    numbers alone do not certify a valid uncertainty interval."""
    try:
        array = np.array(param.error[:2]) - param.values[0]
        return abs(array[0]), abs(array[1])
    except Exception as e:
        raise RuntimeError(f"Error getting asymmetric error for parameter {param.name}: {e}")


def flux_err_from_log10(lgflux, log_err_low, log_err_high):
    """将 log10 通量误差转为线性误差 / Convert log10-flux distances to linear errors.

    lgflux=log10(F)，low/high 为正向定义的对数距离，计算
    (F-10**(lgflux-low), 10**(lgflux+high)-F)。输出使用输入对数隐含的
    线性通量单位，不携带 Quantity，也不检查误差正值或置信度。
    For lgflux=log10(F) and logarithmic low/high distances, return
    (F-10**(lgflux-low), 10**(lgflux+high)-F) in the implied linear flux unit.
    No Quantity, positivity check or confidence interpretation is supplied.

    任何输入 None 或换算异常返回 (None, None)，不代替缺失值。
    Missing inputs or conversion failures return (None, None)."""
    try:
        if lgflux is None or log_err_low is None or log_err_high is None:
            return None, None
        err_low = 10.0 ** lgflux - 10.0 ** (lgflux - float(log_err_low))
        err_high = 10.0 ** (lgflux + float(log_err_high)) - 10.0 ** lgflux
        return err_low, err_high
    except Exception:
        return None, None


def generate_xspec_result(model, spectrum) -> dict:
    """委托生成 XSPEC 结果字典 / Delegate structured XSPEC result extraction.

    model/spectrum 为已加载的 PyXspec 对象，调用 fit._generate_xspec_result
    并返回 dict，复用其参数与误差状态处理。本兼容入口不传入 flux_range、
    warnings_list 或 errors_computed，因此使用委托函数的默认设置。
    Use loaded PyXspec model/spectrum objects and return the delegated result dict,
    including parameter/error-status handling. This compatibility wrapper does not
    supply flux_range, warnings_list or errors_computed and therefore uses defaults.

    部分提取问题可能作为运行时警告或缺失字段体现；调用者须检查结果
    及诊断。函数不执行拟合，结果字典不证明误差扫描或科学验收已成功。
    Some extraction issues appear as runtime warnings or absent fields. Inspect
    results/diagnostics; this function does not fit or certify completed error scans."""
    from jinwu.integrations.xspec.results import _generate_xspec_result

    return _generate_xspec_result(model, spectrum)


# NOTE for future AI / maintainers:
#   RedshiftExtrapolator was moved to jinwu.lf.legacy_redshift.
#   Do NOT re-add a top-level import of anything under jinwu.lf here —
#   it creates a circular import (core.utils -> lf -> detectability -> core.utils).
#   Users who need the legacy class should import it directly:
#       from jinwu.lf.legacy_redshift import RedshiftExtrapolator

# ======================================================================
# Li & Ma SNR 和触发判断工具
# ======================================================================

from .significance import li_ma_snr, snr  # noqa: F401
from jinwu.timing.trigger import BackgroundSimple, LightcurveSNREvaluator, TriggerDecider  # noqa: F401
