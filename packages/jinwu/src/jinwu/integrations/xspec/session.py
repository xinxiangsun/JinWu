"""Ownership boundary for the process-global PyXspec session."""

from contextlib import contextmanager
from threading import RLock

__all__ = ["xspec_session"]

_SESSION = RLock()


@contextmanager
def xspec_session():
    """Hold the current process's XSPEC session across one or more operations.

    The lock is reentrant so fits can call other guarded operations. Wrap a
    sequence such as loading an XCM and plotting it when both must see the
    same state. The lock also coordinates JinWu's temporary XSPEC working
    directories. It does not import XSPEC, restore its state, or coordinate
    external callers that operate on PyXspec directly without this guard.
    """
    with _SESSION:
        yield


def _require_xspec():
    """检查XSPEC是否可用"""
    try:
        import xspec
        return xspec
    except ImportError:
        raise ImportError(
            "xspec (PyXspec) module is required for spectral fitting. "
            "Install HEASOFT with XSPEC and make sure its python/xspec "
            "package is importable in this environment."
        )
