"""Lazy public imports shared by JinWu packages (PEP 562)."""

from importlib import import_module


def _lazy_exports(namespace, exports):
    """Resolve public names on demand. A (module, attribute) pair gives an alias."""
    package = namespace["__name__"]

    def __getattr__(name):
        target = exports.get(name)
        if target is None:
            raise AttributeError(f"module {package!r} has no attribute {name!r}")
        target, attribute = target if isinstance(target, tuple) else (target, name)
        module = import_module(target if target.startswith("jinwu.") else f".{target}", package)
        value = module if attribute == target else getattr(module, attribute)
        namespace[name] = value
        return value

    def __dir__():
        return sorted(set(namespace) | set(exports))

    return __getattr__, __dir__
