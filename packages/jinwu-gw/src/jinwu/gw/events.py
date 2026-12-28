"""Inspect public GW notice revisions and their corresponding sky maps."""

from dataclasses import replace
from pathlib import Path

from astropy.coordinates import SkyCoord
from astropy.io import fits
from jinwu.localization import match_positions

from .alert import _gracedb_event, read_notice, skymap_from_notice
from .gracedb import GraceDBClient, normalize_superevent_id, ordered_notices
from .layers import integrate_layers, layer_role, load_layers
from .skymap import credible_region_stats, load_skymap


def _map_summary(skymap, digest):
    header = fits.getheader(skymap.source, 1)
    meta = dict(
        map_sha256=digest, distance_mpc=header.get("DISTMEAN"), distance_std_mpc=header.get("DISTSTD")
    )
    for level in (0.5, 0.9):
        meta[f"area{int(100 * level)}_deg2"] = credible_region_stats(skymap, level)["area_deg2"]
    return meta


def inspect_notice(*, notice=None, event_id=None, client=None, download=False, fields=(),
                   notice_version=None, allow_proxy_dns=False, offline=False, cache=None):
    """Return (GWEvent, SkyMap or None) for one local JSON path or public event ID.

    Read the embedded GW-only map. URL-only maps require download=True.
    A missing localization or retraction yields None. No POSHIST or event
    files are requested. Use event_history for persistent, versioned FITS.

    Optional fields are time-tagged SkyFootprints or a GW layers JSON path.
    Integrate each instrument union only for sourced masks valid at T0.
    """
    from tempfile import TemporaryDirectory

    if (notice is None) == (event_id is None):
        raise ValueError("supply exactly one of notice or event_id")
    if notice is not None:
        event, payload = read_notice(notice)
    else:
        sid = normalize_superevent_id(event_id)
        api = client or GraceDBClient(allow_proxy_dns=allow_proxy_dns)
        if offline or cache is not None or notice_version:
            record = api.select_notice(sid, notice_version, offline=offline, cache=cache)
        else:
            record = api.select_notice(sid)
        event, payload = _gracedb_event(record, sid), record.payload
    if event.status == "retracted":
        return event, None
    with TemporaryDirectory() as folder:
        path, source = skymap_from_notice(event, payload, folder, download=download and not offline,
                                          allow_proxy_dns=allow_proxy_dns)
        if path is None:
            return event, None
        sky = load_skymap(path)
        summary = _map_summary(sky, source["sha256"])
        if isinstance(fields, (str, Path)):
            notes = []
            fields = load_layers(fields, at=event.event_time, warnings=notes)
            if notes:
                summary["layer_warnings"] = notes
        fields = tuple(fields)
        if fields:
            active = [f for f in fields if layer_role(f, event.event_time)[0] == "provided"]
            _, sums, _ = integrate_layers(sky, active)
            summary["instantaneous_geometry"] = {
                name: value.value for name, value in sums.items() if not name.startswith("field:")
            }
        # Never return the name of a deleted temporary FITS as provenance.
        if not source.get("local"):
            sky = replace(sky, source=source.get("source_url") or event.notice_source)
        return replace(event, metadata={**event.metadata, **summary}), sky


def event_history(event_id, *, cache, client=None, fields=(), position=None, allow_proxy_dns=False):
    """Return revisions and comparable 2D sky ranks, even for a candidate with a distance."""
    if position is not None:
        if not position.isscalar:
            raise ValueError("expected one candidate position")
        direction = position.icrs
        position = SkyCoord(direction.ra, direction.dec)
    fields = tuple(fields)
    if len({f.name for f in fields}) != len(fields):
        raise ValueError("use distinct names for comparison masks")
    sid = normalize_superevent_id(event_id)
    notices = (
        GraceDBClient(allow_proxy_dns=allow_proxy_dns).notices(sid, versions_only=True, cache=Path(cache) / sid / "notices")
        if client is None
        else client.notices(sid)
    )
    history = []
    summaries = {}
    for notice in ordered_notices(notices):
        e = _gracedb_event(notice, sid)
        meta = dict(e.metadata)
        path = None
        if e.status != "retracted":
            path, source = skymap_from_notice(e, notice.payload, Path(cache) / sid, allow_proxy_dns=allow_proxy_dns)
            if path:
                # Consecutive publications often retain an identical map.
                digest = source["sha256"]
                key = (digest, e.event_time.utc.jd1, e.event_time.utc.jd2)
                if key not in summaries:
                    sky = load_skymap(path)
                    summary = _map_summary(sky, digest)
                    active = [f for f in fields if layer_role(f, e.event_time)[0] == "provided"]
                    _, sums, _ = integrate_layers(sky, active)
                    summary["coverage"] = [(f.name, sums["field:" + f.name].value) for f in active]
                    if position is not None:
                        summary["searched_prob"] = float(match_positions(sky, position)["searched_prob"][0])
                    summaries[key] = summary
                meta.update(summaries[key])
        history.append(replace(e, metadata=meta, skymap_source=str(path) if path else None))
    if not history:
        raise FileNotFoundError(f"no notices for {sid}")
    return history
