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

Example:
    >>> from jinwu.ftools.ftgrouppha import ftgrouppha
    >>> result = ftgrouppha("source.pha", "grouped.pha", min_counts=10)
"""

from __future__ import annotations

from . import fits_files
from . import fextract
from . import ftgrouppha
from . import ftrbnpha
from . import ftrbnrmf
from . import ftselect
from . import region
from . import grppha
from . import grouping_python
from . import grppha_hsp  # deprecated: use ftgrouppha instead
from . import teldef
from . import rmf_mapping
from . import teldef_helpers
from . import xselect_mdb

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
