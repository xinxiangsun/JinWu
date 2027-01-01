"""PyXspec integration and process-wide session ownership."""

from jinwu._exports import _lazy_exports

_EXPORTS = {"xspec_session": "session", "XspecAbsorption": "absorption"}

__all__ = list(_EXPORTS)
__getattr__, __dir__ = _lazy_exports(globals(), _EXPORTS)
