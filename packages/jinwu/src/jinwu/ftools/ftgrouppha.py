"""HEASoft FTGROUPPHA and its historical in-memory compatibility entry."""

from ..core.grouping import group_min_counts_python
from ..core.heasoft_grouping import ftgrouppha

# Existing notebooks importing group_min_counts still get the Python rebin.
group_min_counts = group_min_counts_python

__all__ = ["ftgrouppha", "group_min_counts_python", "group_min_counts"]
