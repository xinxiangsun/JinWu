"""Physics models and utilities for astrophysics.

Use ``jinwu.physics.energetics`` for cosmological band and time conversions.
``GeneralRelativity`` implements experimental special-relativistic kinematics.
The optional ``radiation`` module exposes naima radiation models.

Example:
    >>> from jinwu.physics import GeneralRelativity
    >>> gr = GeneralRelativity()
"""

from importlib.util import find_spec

from jinwu._exports import _lazy_exports

_EXPORTS = {"GeneralRelativity": "gr"}
if find_spec("naima") is not None:
    _EXPORTS["radiation"] = "radiation"

__all__ = list(_EXPORTS)
__getattr__, __dir__ = _lazy_exports(globals(), {**_EXPORTS, "gr": "gr"})
