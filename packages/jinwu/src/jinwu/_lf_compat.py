"""Resolve optional LF capabilities from historical JinWu import paths."""

from importlib import import_module
from importlib.util import find_spec
import sys
from types import ModuleType


def lf_installed() -> bool:
    return find_spec("jinwu.lf") is not None


def lf_module(name: str) -> ModuleType:
    try:
        return import_module(f"jinwu.lf.{name}")
    except ModuleNotFoundError as error:
        if error.name != "jinwu.lf":
            raise
        raise ModuleNotFoundError(
            "This JinWu feature requires jinwu-lf. Install it with "
            "`pip install 'jinwu[lf]'`.",
            name="jinwu.lf",
        ) from error


def alias_lf_module(legacy_name: str, name: str, *, allow_missing: bool = False) -> None:
    try:
        sys.modules[legacy_name] = lf_module(name)
    except ModuleNotFoundError as error:
        if not allow_missing or error.name != "jinwu.lf":
            raise

        def __getattr__(attribute):
            if attribute.startswith("__") and attribute != "__all__":
                raise AttributeError(f"module {legacy_name!r} has no attribute {attribute!r}")
            return getattr(lf_module(name), attribute)

        sys.modules[legacy_name].__getattr__ = __getattr__
