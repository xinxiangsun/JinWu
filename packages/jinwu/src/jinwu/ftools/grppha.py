"""Compatibility imports for the historical Python grppha interface."""

from jinwu.ogip.grouping import (
    _derived_pha, _group_flags_to_ids, _grouping_from_ranges, _load_min_groups, _sum_group_columns,
    compute_grouping_by_min_counts, fold_group_quality, min_counts_group_quality, read_groupfile,
)
from .grouping_python import grppha_python as grppha, write_grouped_pha

__all__ = [
    "compute_grouping_by_min_counts", "min_counts_group_quality", "fold_group_quality",
    "read_groupfile", "grppha", "write_grouped_pha",
]
