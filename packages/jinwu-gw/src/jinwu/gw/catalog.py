"""Read GWTC candidate tables and normalize public event list responses."""

from pathlib import Path

import numpy as np
from astropy.table import Table
from jinwu.utils.provenance import sha256_file

from .gracedb import GraceDBClient


def read_gwtc(path):
    """Read LVK SearchSummaryTable.hdf5 (Zenodo 20348004), GPS seconds and FAR in Hz."""
    import h5py

    path = Path(path).resolve()
    with h5py.File(path) as f:
        table = Table(f["search_summary"][:])
    table.convert_bytestring_to_unicode()
    table.meta.update(source=str(path), sha256=sha256_file(path))
    return table


def _gwosc_rows():
    from gwosc.api.v2 import produce_fetched_objects

    events = produce_fetched_objects("https://gwosc.org/api/v2/catalogs/GWTC/events?pagesize=500")
    return [(d["shortName"], d["gps"], np.nan, d["catalog"]) for d in events]


def candidate_table(catalog, start=None, stop=None, *, client=None):
    """Read a catalog, querying GraceDB only in the requested GPS seconds."""
    if isinstance(catalog, Table):
        return catalog
    if catalog == "gwosc":
        rows = _gwosc_rows()
    elif catalog == "gracedb":
        a, b = int(np.floor(start)), int(np.ceil(stop))
        data = (client or GraceDBClient()).search(f"{a} .. {b}", max_results=1001)
        if len(data) >= 1001:
            raise ValueError("GraceDB result truncated; narrow the time window")
        rows = [(d["superevent_id"], d["t_0"], d.get("far"), ",".join(d.get("labels") or [])) for d in data]
    else:
        return read_gwtc(catalog)
    table = Table(
        names=("superevent_id", "gps_time", "far", "labels"),
        dtype=("U100", float, float, "U1024"),
        meta={"source": catalog},
    )
    for sid, gps, far, label in rows:
        table.add_row((sid, gps, far if far is not None else np.nan, label))
    return table
