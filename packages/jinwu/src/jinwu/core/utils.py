'''
Date: 2025-05-30 17:43:59
LastEditors: Xinxiang Sun sunxx@nao.cas.cn
LastEditTime: 2025-11-07 14:35:02
LastEditTime: 2025-09-25 20:34:19
FilePath: /research/jinwu/src/jinwu/core/utils.py
'''
from importlib import import_module as _import_module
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


_MOVED = {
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
