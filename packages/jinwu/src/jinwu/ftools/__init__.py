"""HEASoft adapters and lightweight Python implementations for FITS workflows.

Modules:
    - fits_files: Copy, filter and edit FITS files with HEASoft
    - fextract: Extract events into PHA spectra (fextract equivalent)
    - ftgrouppha: Run the HEASoft ftgrouppha executable
    - ftrbnpha: Rebin PHA to desired channel count (ftrbnpha equivalent)
    - ftrbnrmf: Rebin ARF/RMF to new energy bins (ftrbnrmf equivalent)
    - ftselect: Simple expression filtering for event tables
    - region: DS9 region parsing and point-in-region filtering
    - grouping_python: In-memory grouping and physical PHA rebinning
    - grppha: Compatibility module for the earlier Python grouping
    - grppha_hsp: HEASoft grppha wrapper (**deprecated** — use ftgrouppha)
    - teldef: Teldef parsing and coordinate transformations
    - rmf_mapping: RMF to energy mapping
    - xselect_mdb: XSELECT mission database reader and subprocess environment

Example:
    >>> from jinwu.ftools.ftgrouppha import ftgrouppha
    >>> result = ftgrouppha("source.pha", "grouped.pha", min_counts=10)
"""

from __future__ import annotations

from importlib import import_module

__all__ = [
    'fits_files',
    'fextract',
    'ftgrouppha',
    'ftrbnpha',
    'ftrbnrmf',
    'ftselect',
    'region',
    'grppha',
    'grouping_python',
    'grppha_hsp',
    'teldef',
    'rmf_mapping',
    'teldef_helpers',
    'xselect_mdb',
]


def __getattr__(name: str):
    if name not in __all__:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    return import_module(f".{name}", __name__)


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
