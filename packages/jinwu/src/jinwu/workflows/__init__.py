"""Analysis workflows and scientific products."""

from jinwu._exports import _lazy_exports

__all__ = ["compare_runs"]
__getattr__, __dir__ = _lazy_exports(globals(), {
    "compare_runs": "comparison",
    "comparison": "comparison",
})
