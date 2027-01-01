"""JinWu 日常分析入口。使用 ``import jinwu as jw``，输入 ``jw.`` 查看补全。

常用分析函数和已安装的仪器子包在首次访问时加载。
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
