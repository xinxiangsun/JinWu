"""LVK alert and GraceDB sky-map acquisition."""

from __future__ import annotations

import base64
import hashlib
import json
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import requests
from jinwu.time import Time
from jinwu.utils.http import public_get
from jinwu.utils.http import validate_http_url as _validate_http_url  # noqa: F401 (compatibility)
from jinwu.utils.provenance import sha256_file as _sha256
from jinwu.utils.provenance import write_json
from urllib3.exceptions import ProtocolError, ReadTimeoutError

from .gracedb import GraceDBClient, GraceDBNotice, normalize_superevent_id
from .models import GWEvent, scalar_time


def _versioned_path(path: Path, digest: str) -> Path:
    """Keep a prior alert/map file when the same logical name is updated."""
    if not path.exists() or _sha256(path) == digest:
        return path
    name = path.name
    for suffix in (".fits.gz", ".fit.gz", ".fits", ".fit"):
        if name.lower().endswith(suffix):
            stem = name[: -len(suffix)]
            return path.with_name(f"{stem}_{digest[:12]}{suffix}")
    return path.with_name(f"{path.stem}_{digest[:12]}{path.suffix}")


def _event_from_notice(payload: dict[str, Any], *, source: str | None = None) -> GWEvent:
    alert = str(payload.get("alert_type", "")).upper()
    event = {} if alert in {"RETRACTION", "RETRACTED", "WITHDRAWAL"} else (payload.get("event") or {})
    if not isinstance(event, dict):
        raise ValueError("notice event must be a JSON object or null")
    sid = str(payload.get("superevent_id") or payload.get("superevent") or event.get("superevent_id") or "local")
    if not sid.strip() or sid in {".", ".."} or Path(sid).name != sid or "\\" in sid:
        raise ValueError("invalid notice identifier")
    time_value = (
        event.get("time")
        or event.get("event_time")
        or payload.get("time")
        or payload.get("event_time")
    )
    alert_type = str(payload.get("alert_type") or ("SUPEREVENT" if payload.get("t_0") is not None else "UNKNOWN"))
    labels = payload.get("labels") or ()
    if isinstance(labels, str):
        labels = (labels,)
    normalized_labels = {str(label).upper() for label in labels}
    declared_status = str(payload.get("status") or event.get("status") or "").lower()
    status = (
        "retracted"
        if alert_type.upper() in {"RETRACTION", "RETRACTED", "WITHDRAWAL"}
        or normalized_labels.intersection({"RETRACTED", "RETRACTION", "WITHDRAWN", "WITHDRAWAL"})
        or declared_status in {"retracted", "withdrawn", "withdrawal"}
        else "active"
    )
    if status == "retracted":
        # A top-level publication timestamp is not a trigger time.
        time_value = payload.get("event_time")
    if time_value is None and payload.get("t_0") is not None:
        # GraceDB superevent serializations carry the event time as GPS
        # seconds under ``t_0`` instead of the GCN notice's ISO ``event.time``.
        time_value = Time(float(payload["t_0"]), format="ligo", scale="utc")
    if time_value is None and status != "retracted":
        raise ValueError("alert JSON does not contain an event time")
    # Copy compact information for operators. Neither the GW map nor a
    # possibly correlated external map belongs in a status summary.
    metadata = {k: v for k, v in payload.items() if k not in {"event", "skymap", "external_coinc"}}
    for key in ("far", "significant", "instruments", "group", "pipeline", "search", "properties",
                "classification", "mchirp_source", "duration", "central_frequency"):
        if key in event:
            metadata[key] = event[key]
    external = payload.get("external_coinc")
    if external:
        metadata["external_coinc"] = {k: v for k, v in external.items() if k != "combined_skymap"}
        metadata["has_combined_skymap"] = bool(
            external.get("combined_skymap") or (payload.get("urls") or {}).get("combined_skymap")
        )
    if time_value is not None:
        metadata["event_time_source"] = "event.time" if event.get("time") else (
            "t_0" if payload.get("t_0") is not None else "event_time"
        )
    return GWEvent(
        superevent_id=sid,
        event_time=scalar_time(time_value) if time_value is not None else None,
        alert_type=alert_type,
        status=status,
        notice_version=str(
            payload.get("version")
            or payload.get("alert_version")
            or payload.get("time_created")
            or payload.get("created")
            or ""
        ) or None,
        notice_source=source,
        metadata=metadata,
    )


def _gracedb_event(notice: GraceDBNotice, sid: str) -> GWEvent:
    """Bind the immutable file identity and checksum to one validated revision."""
    event = _event_from_notice(notice.payload, source=notice.url)
    if event.superevent_id != sid:
        raise ValueError("notice ID mismatch")
    return replace(
        event,
        notice_version=notice.filename,
        metadata=dict(event.metadata, created=notice.created.utc.isot,
                      sha256=hashlib.sha256(notice.content).hexdigest()),
    )


def read_notice(path: str | Path) -> tuple[GWEvent, dict[str, Any]]:
    """Read one JSON alert notice from disk."""
    path = Path(path).expanduser().resolve()
    raw = path.read_bytes()
    payload = json.loads(raw)
    if not isinstance(payload, dict):
        raise ValueError("alert notice must be a JSON object")
    event = _event_from_notice(payload, source=str(path))
    return replace(event, metadata=dict(event.metadata, sha256=hashlib.sha256(raw).hexdigest())), payload


def fetch_http_bytes(
    url: str,
    *,
    session: requests.Session | None = None,
    timeout: float = 30.0,
    max_redirects: int = 5,
    retries: int = 3,
    allow_proxy_dns: bool = False,
) -> tuple[bytes, str]:
    """Fetch public bytes while validating every redirect destination.

    Each request has a bounded timeout and transient connection failures are
    retried at the same already-validated URL.  Redirects are never delegated
    to Requests, so every hop receives an independent public-address check.
    """
    if session is None:
        with requests.Session() as client:
            client.trust_env = False
            client.auth = lambda request: request
            return fetch_http_bytes(url, session=client, timeout=timeout, max_redirects=max_redirects,
                                    retries=retries, allow_proxy_dns=allow_proxy_dns)
    response = public_get(url, get=session.get, allow_proxy_dns=allow_proxy_dns, timeout=timeout,
                          max_redirects=max_redirects, retries=retries)
    try:
        return bytes(response.content), response.url
    finally:
        response.close()


def fetch_skymap_url(
    url: str,
    destination: str | Path,
    *,
    session: requests.Session | None = None,
    timeout: float = 30.0,
    filename: str | None = None,
    allow_proxy_dns: bool = False,
) -> tuple[Path, dict[str, Any]]:
    """Download one FITS sky map and return its checksum provenance."""
    destination = Path(destination).expanduser().resolve()
    destination.mkdir(parents=True, exist_ok=True)
    content, final_url = fetch_http_bytes(url, session=session, timeout=timeout, allow_proxy_dns=allow_proxy_dns)
    name = filename or Path(urlparse(url).path).name or "skymap.fits"
    if name != Path(name).name or name in {".", ".."}:
        raise ValueError("expected a file name")
    if not name.lower().endswith((".fits", ".fit", ".fits.gz", ".fit.gz")):
        name = f"{name}.fits"
    digest = hashlib.sha256(content).hexdigest()
    path = _versioned_path(destination / name, digest)
    path.write_bytes(content)
    return path, {"source_url": final_url, "requested_url": url, "sha256": digest, "filename": path.name,
                  "map_downloaded_at_utc": datetime.now(timezone.utc).isoformat()}


def fetch_superevent(
    superevent_id: str,
    destination: str | Path,
    *,
    session: requests.Session | None = None,
    timeout: float = 30.0,
    notice_version: str | None = None,
    client: GraceDBClient | None = None,
    cache: Path | None = None,
    offline: bool = False,
    allow_proxy_dns: bool = False,
) -> tuple[GWEvent, Path | None, dict[str, Any]]:
    """Fetch a requested or newest public GraceDB alert and its sky map."""
    destination = Path(destination).expanduser().resolve()
    destination.mkdir(parents=True, exist_ok=True)
    sid = normalize_superevent_id(superevent_id)
    api = client or GraceDBClient(allow_proxy_dns=allow_proxy_dns, timeout=timeout)
    if cache is None and not offline:
        notice = api.select_notice(sid, notice_version)
    else:
        notice = api.select_notice(sid, notice_version, cache=cache, offline=offline)
    event = _gracedb_event(notice, sid)
    digest = event.metadata["sha256"]
    notice_path = _versioned_path(destination / "notice.json", digest)
    notice_path.write_bytes(notice.content)
    notice_provenance = {
        "notice_path": str(notice_path),
        "selection": "offline_pinned" if offline else ("pinned" if notice_version else "latest_public"),
        "notice_url": notice.url,
        "notice_filename": notice.filename,
        "notice_sha256": event.metadata["sha256"],
        "notice_downloaded_at_utc": notice.downloaded_at,
    }
    if event.status == "retracted":
        return event, None, notice_provenance
    binding = cache / f"{digest}.map.json" if cache else None
    previous = json.loads(binding.read_text()) if binding and binding.is_file() else {}
    path, map_provenance = skymap_from_notice(
        event, notice.payload, destination, session=session, timeout=timeout,
        download=not offline, allow_proxy_dns=allow_proxy_dns,
    )
    if offline and path is None and previous.get("sha256") and cache:
        saved = cache / (digest + ".fits")
        if saved.is_file() and _sha256(saved) == previous["sha256"]:
            path = saved
            map_provenance = previous

    if path is None:
        raise FileNotFoundError(
            f"GraceDB notice {notice.filename} has no supported sky map; use --skymap"
        )
    # A JSON alert may contain no FITS filename at all. Never substitute a
    # different localization. Associate a public version only by byte identity.
    sha = map_provenance["sha256"]
    if previous.get("sha256") == sha and "map_version" in previous:
        map_provenance.update(map_version=previous["map_version"], map_url=previous["map_url"],
                              map_downloaded_at_utc=previous.get("map_downloaded_at_utc"))
    elif map_provenance.get("embedded") and not offline:
        for name, url in notice.map_files:
            try:
                data = api.file_bytes(sid, name)
            except (OSError, requests.RequestException, ProtocolError, ReadTimeoutError) as exc:
                map_provenance.setdefault("unverified_files", []).append(f"{name}: {type(exc).__name__}")
                continue
            if hashlib.sha256(data).hexdigest() == sha:
                map_provenance.update(map_version=name, map_url=url, map_downloaded_at_utc=datetime.now(timezone.utc).isoformat())
                break
    if binding and not offline:
        if not map_provenance.get("embedded"):
            (cache / (digest + ".fits")).write_bytes(path.read_bytes())
        write_json(binding, map_provenance)
    return event, path, {**notice_provenance, **map_provenance}


def skymap_from_notice(
    event: GWEvent,
    payload: dict[str, Any],
    destination: str | Path,
    *,
    session: requests.Session | None = None,
    timeout: float = 30.0,
    download: bool = True,
    allow_proxy_dns: bool = False,
) -> tuple[Path | None, dict[str, Any]]:
    """Resolve an embedded, URL, or GraceDB-referenced map in a notice."""
    destination = Path(destination).expanduser().resolve()
    destination.mkdir(parents=True, exist_ok=True)
    if event.status == "retracted":
        return None, {}
    event_data = payload.get("event") or {}
    # Prefer the embedded GW-only map. IR1 also provides a download URL.
    value = event_data.get("skymap") or payload.get("skymap") or (payload.get("urls") or {}).get("skymap")
    if isinstance(value, dict):
        value = value.get("url") or value.get("data")
    if isinstance(value, str) and value.startswith(("http://", "https://")):
        if not download:
            return None, {"source": value}
        return fetch_skymap_url(
            value,
            destination,
            session=session,
            timeout=timeout,
            filename=f"{event.superevent_id}_skymap.fits",
            allow_proxy_dns=allow_proxy_dns,
        )
    if isinstance(value, str) and value.strip():
        source = event.notice_source
        if source and not urlparse(source).scheme and len(value) < 4096:
            local_candidate = Path(source).parent / Path(value).expanduser()
            try:
                if local_candidate.is_file():
                    path = local_candidate.resolve()
                    return path, {"source": str(path), "sha256": _sha256(path), "local": True}
            except OSError:
                pass  # Base64 is not necessarily a valid file name.
        encoded = "".join(value.split(",", 1)[-1].split())
        try:
            data = base64.b64decode(encoded, validate=True)
        except Exception as exc:
            raise ValueError("notice sky map is neither a URL nor valid Base64") from exc
        digest = hashlib.sha256(data).hexdigest()
        path = _versioned_path(destination / f"{event.superevent_id}_skymap.multiorder.fits", digest)
        path.write_bytes(data)
        return path, {"embedded": True, "sha256": digest, "filename": path.name}
    return None, {}
