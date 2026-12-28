"""Read-only public GraceDB access used by :mod:`jinwu.gw`.

The wrapper deliberately exposes only read operations.  It uses the official
``ligo-gracedb`` client for GraceDB discovery while keeping notice selection
and provenance in jinwu's explicit data contracts.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from itertools import islice
from pathlib import Path
from typing import Any, Iterable
from urllib.parse import urlparse

import requests
from jinwu.utils.http import public_get

from .models import scalar_time

_SUPEREVENT_PATTERN = re.compile(r"^(?:MS|TS|S)\d{6}[a-z]+$", re.IGNORECASE)
_NOTICE_PATTERN = re.compile(
    r"^(?P<sid>(?:MS|TS|S)\d{6}[a-z]+)-(?P<kind>earlywarning|preliminary|initial|update|retraction)\.json(?:,(?P<version>\d+))?$",
    re.IGNORECASE,
)


def normalize_superevent_id(value: str) -> str:
    """Return a validated GraceDB superevent ID from an ID or public URL."""
    text = str(value).strip()
    parsed = urlparse(text)
    if parsed.scheme:
        if (parsed.scheme != "https" or parsed.hostname != "gracedb.ligo.org"
                or parsed.username is not None or parsed.port not in (None, 443)):
            raise ValueError("expected an official GraceDB superevent URL")
        parts = [part for part in parsed.path.split("/") if part]
        try:
            text = parts[parts.index("superevents") + 1]
        except (ValueError, IndexError) as exc:
            raise ValueError(f"not a GraceDB superevent URL: {value!r}") from exc
    if not _SUPEREVENT_PATTERN.fullmatch(text):
        raise ValueError(f"invalid GraceDB superevent ID: {value!r}")
    return text[:2].upper() + text[2:].lower() if text[:2].upper() in {"MS", "TS"} else "S" + text[1:].lower()


@dataclass(frozen=True, slots=True)
class GraceDBNotice:
    """One public JSON alert notice plus immutable file identity."""

    filename: str
    url: str
    payload: dict[str, Any]
    content: bytes
    downloaded_at: str | None = None
    map_files: tuple[tuple[str, str], ...] = ()

    @property
    def created(self):
        value = self.payload.get("time_created") or self.payload.get("created")
        if value is None:
            raise ValueError(f"GraceDB notice {self.filename} has no time_created")
        return scalar_time(value)


def notice_order(created, alert_type, version):
    """Return (UTC, stage rank, numeric revision), the public three-item contract."""
    stages = ("EARLYWARNING", "PRELIMINARY", "INITIAL", "UPDATE", "RETRACTION")
    stage = str(alert_type).upper()
    suffix = str(version).partition(",")[2]
    return (
        scalar_time(created),
        stages.index(stage) if stage in stages else -1,
        int(suffix) if suffix.isdigit() else -1,
    )


def _revision_key(created, alert_type, version):
    """Compare revision numbers only within the same filename."""
    time, stage, number = notice_order(created, alert_type, version)
    filename, sep, _ = str(version).partition(",")
    return time, stage, filename if sep else "", number


def ordered_notices(notices: Iterable[GraceDBNotice]) -> list[GraceDBNotice]:
    """Keep immutable revisions, ignoring redundant aliases. A tied retraction wins."""
    notices = list(notices)
    versioned = {n.filename.partition(",")[0] for n in notices if "," in n.filename}
    return sorted(
        (n for n in notices if n.filename not in versioned),
        key=lambda n: _revision_key(n.created, n.payload.get("alert_type"), n.filename),
    )


class GraceDBClient:
    """Small read-only façade over :class:`ligo.gracedb.rest.GraceDb`.

    ``backend`` is injectable for offline tests.  With its default, public
    anonymous access is used and no credential discovery is required.
    """

    def __init__(self, *, backend: Any | None = None, max_results: int = 100,
                 allow_proxy_dns: bool = False, timeout: float = 30.):
        if backend is None:
            try:
                from ligo.gracedb.rest import GraceDb
            except ImportError as exc:  # pragma: no cover - package dependency
                raise RuntimeError("jinwu-gw needs ligo-gracedb for GraceDB access") from exc

            class AnonymousGraceDb(GraceDb):
                # GraceDb.request forces redirects on. Use its templates, session,
                # streaming and response hooks, with explicit per-hop GET policy.
                def request(self, method, url, **kwargs):
                    if method.upper() != "GET":
                        raise ValueError("anonymous GraceDB transport is read-only")
                    kwargs.pop("allow_redirects", None)
                    kwargs.pop("timeout", None)
                    kwargs["auth"] = lambda request: request  # no implicit netrc

                    def get(target, **options):
                        return requests.Session.request(self, "GET", target, **options)

                    return public_get(url, get=get, allow_proxy_dns=allow_proxy_dns,
                                      timeout=timeout, **kwargs)

            backend = AnonymousGraceDb(force_noauth=True, retries=0)
            backend.trust_env = False
        self._backend = backend
        self.max_results = int(max_results)
        if self.max_results <= 0:
            raise ValueError("max_results must be positive")

    def search(self, query: str = "", *, max_results: int | None = None) -> list[dict[str, Any]]:
        """Search public superevents, returning at most ``max_results`` rows."""
        limit = self.max_results if max_results is None else int(max_results)
        if limit <= 0:
            raise ValueError("max_results must be positive")
        response = self._backend.superevents(query=query, max_results=limit)
        if not hasattr(response, "json"):
            # The official generator follows links.next. Stop before it fetches
            # an additional page whose rows would all be discarded.
            return [dict(row) for row in islice(response, limit)]
        rows = []
        visited = set()
        while len(rows) < limit:
            payload = response.json()
            if not isinstance(payload, dict):
                rows.extend(payload)
                break
            rows.extend(payload.get("superevents", payload.get("results", ())))
            url = payload.get("links", {}).get("next") or payload.get("next")
            if not url or len(rows) >= limit:
                break
            if url in visited:
                raise ValueError("repeated GraceDB pagination URL")
            visited.add(url)
            response = self._backend.get(url)
        return [dict(row) for row in rows[:limit]]

    def metadata(self, superevent_id: str) -> dict[str, Any]:
        """Return the public superevent representation."""
        response = self._backend.superevent(normalize_superevent_id(superevent_id))
        payload = response.json()
        if not isinstance(payload, dict):
            raise ValueError("GraceDB superevent response is not an object")
        return dict(payload)

    def files(self, superevent_id: str) -> dict[str, str]:
        """Return public file names and their immutable download URLs."""
        sid = normalize_superevent_id(superevent_id)
        # GraceDB's public ``files`` decorator infers a superevent from its
        # S/MS/TS identifier.  Passing ``is_superevent`` again conflicts with
        # ligo-gracedb 2.x's wrapper, so keep this call positional.
        response = self._backend.files(sid)
        payload = response.json()
        if not isinstance(payload, dict):
            raise ValueError("GraceDB file listing is not an object")
        return {str(name): str(url) for name, url in payload.items()}

    def file_bytes(self, superevent_id: str, filename: str) -> bytes:
        """Read one public GraceDB file through the official client."""
        sid = normalize_superevent_id(superevent_id)
        if not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.+-]*(?:,[0-9]+)?", filename):
            raise ValueError("expected a GraceDB file name, optionally followed by ,version")
        from urllib3.exceptions import ProtocolError, ReadTimeoutError

        # GraceDB's retries stop at the HTTP headers. Retry a dropped streamed
        # body once, reopening the requested immutable file from byte zero.
        for attempt in range(2):
            response = self._backend.files(sid, filename)
            try:
                payload = getattr(response, "content", None)
                if payload is None:
                    payload = getattr(response, "data", None)
                if payload is None and hasattr(response, "read"):
                    payload = response.read()
                if payload is None:
                    raise ValueError(f"GraceDB file response for {filename!r} has no byte payload")
                return bytes(payload)
            except (ProtocolError, ReadTimeoutError) as exc:
                if attempt:
                    exc.add_note(f"reading {sid} / {filename}")
                    raise
            finally:
                if hasattr(response, "close"):
                    response.close()

    def notices(
        self,
        superevent_id: str,
        *,
        versions_only: bool = False,
        filename: str | None = None,
        cache: Path | None = None,
        offline: bool = False,
    ) -> list[GraceDBNotice]:
        """Read public JSON notices, optionally skipping aliases or selecting one filename."""
        sid = normalize_superevent_id(superevent_id)
        result: list[GraceDBNotice] = []
        if filename is not None:
            match = _NOTICE_PATTERN.fullmatch(filename)
            if not match or not match["version"] or normalize_superevent_id(match["sid"]) != sid:
                raise ValueError("lock a notice with its full filename,version for this event")
        if offline:
            if not filename or cache is None:
                raise ValueError("offline GraceDB requires a pinned --notice-version and a cache")
            listing = {filename: f"https://gracedb.ligo.org/api/v2/superevents/{sid}/files/{filename}"}
        else:
            listing = self.files(sid)
        maps = tuple((name, url) for name, url in listing.items()
                     if re.fullmatch(r"[A-Za-z0-9_+.-]+\.multiorder\.fits,\d+", name, re.I))
        if filename is not None:
            listing = {filename: listing[filename]} if filename in listing else {}
        aliases = {name.partition(",")[0] for name in listing if "," in name} if versions_only else set()
        for filename, url in listing.items():
            downloaded_at = None
            if filename in aliases:
                continue
            match = _NOTICE_PATTERN.fullmatch(filename)
            if match is None or normalize_superevent_id(match.group("sid")) != sid:
                continue
            # Always refresh the listing. Only immutable revisions can be reused.
            content = None
            can_cache = cache is not None and match.group("version") is not None
            if can_cache:
                for saved in cache.glob(f"{filename}.*.json"):
                    raw = saved.read_bytes()
                    if hashlib.sha256(raw).hexdigest() == saved.stem.split(".")[-1]:
                        content = raw
                        downloaded_at = datetime.fromtimestamp(saved.stat().st_mtime, timezone.utc).isoformat()
                        break
            cached = content is not None
            if not cached:
                if offline:
                    raise FileNotFoundError(f"no verified offline copy of {filename}")
                content = self.file_bytes(sid, filename)
                downloaded_at = datetime.now(timezone.utc).isoformat()
            try:
                payload = json.loads(content.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise ValueError(f"invalid GraceDB notice {filename}") from exc
            if not isinstance(payload, dict):
                raise ValueError(f"GraceDB notice {filename} is not a JSON object")
            if payload.get("superevent_id") != sid:
                raise ValueError(f"notice ID mismatch for {filename}")
            if can_cache and not cached:
                cache.mkdir(parents=True, exist_ok=True)
                (cache / f"{filename}.{hashlib.sha256(content).hexdigest()}.json").write_bytes(content)
            result.append(GraceDBNotice(filename, url, payload, content, downloaded_at, maps))
        return result

    def select_notice(self, superevent_id: str, notice_version: str | None = None, *,
                      cache: Path | None = None, offline: bool = False) -> GraceDBNotice:
        """Choose a requested notice, or the newest by public creation time."""
        notices = self.notices(superevent_id, versions_only=notice_version is None,
                               filename=notice_version, cache=cache, offline=offline)
        if notice_version is not None:
            if notices:
                return notices[0]
            raise FileNotFoundError(f"GraceDB notice {notice_version!r} is not available")
        if not notices:
            raise FileNotFoundError(f"no supported public JSON notices for {superevent_id}; use --skymap with --time")
        return ordered_notices(notices)[-1]
