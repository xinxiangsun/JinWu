"""JinWu 日常分析入口。使用 ``import jinwu as jw``，输入 ``jw.`` 查看补全。

从一条已扣背景的光变开始，时间单位为秒。

>>> import jinwu as jw
>>> pulse = jw.pulse([0, 1, 2, 3, 4], [0, 2, 4, 2, 0])
>>> print(pulse.fwhm)
2.0 s

按输入选择函数
--------------
* 本地 FITS 产品先用 ``data = jw.readfits(path)``，用 ``data.kind`` 查看类型。
* 光变数组或文件用 ``jw.fit_lc``。源和背景分开存放时，先用 ``jw.net_lc``。
* 本地 PHA 用 ``jw.spectrum`` 准备，再用 ``jw.scan`` 或 ``jw.fit_spectrum``。
* GRB 测量值或后验样本用 ``jw.energetics``。只换算谱峰可用 ``jw.rest_epeak``。
* 拟合结果可交给 ``jw.table`` 和 ``jw.export_table``，图用 ``jw.save_figure`` 保存。

输入 ``help(jw.fit_lc)`` 查看用法。函数和已安装的仪器子包在首次访问时加载。
例如安装 ``jinwu[ep]`` 后，可直接调用 ``jw.ep.observe``。
"""

from importlib import import_module as _import_module
from importlib.util import find_spec as _find_spec
from pkgutil import extend_path as _extend_path
from typing import TYPE_CHECKING as _TYPE_CHECKING

from ._exports import _lazy_exports
from .api import _EXPORTS

# Only core owns this file. Plugin distributions may live in other src roots.
__path__ = _extend_path(__path__, __name__)

if _TYPE_CHECKING:
    from .api import *

__all__ = list(_EXPORTS)
_get_export, __dir__ = _lazy_exports(globals(), _EXPORTS)


def __getattr__(name):
    """Resolve installed subpackages without registering or preloading plugins."""
    if name not in _EXPORTS and name.isidentifier() and not name.startswith("_"):
        module = f"{__name__}.{name}"
        if _find_spec(module) is not None:
            return _import_module(module)
    return _get_export(name)
