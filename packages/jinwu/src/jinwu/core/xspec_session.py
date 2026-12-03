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
