"""Offline security and provenance regressions for :mod:`jinwu.gw.alert`.

Covers the public-host SSRF gate (``_validate_http_url``) required for
server-side URL fetches, and the GraceDB superevent JSON contract (GPS
``t_0`` event times, RETRACTED labels).  All tests are offline: DNS is
monkeypatched and no HTTP request is attempted.

Run in the ``hea`` environment::

    conda run -n hea python -m pytest test/test_gw_alert_security.py -q -p no:cacheprovider
"""

from __future__ import annotations

import socket
from urllib.parse import urlparse

import pytest
from jinwu.gw.alert import _event_from_notice, _validate_http_url
from jinwu.gw.gracedb import GraceDBClient
from jinwu.gw.models import scalar_time
from jinwu.time import Time


def _fake_resolution(monkeypatch, address: str):
    parsed_host = None

    def fake_getaddrinfo(host, port, *args, **kwargs):
        nonlocal parsed_host
        parsed_host = host
        family = 6 if ":" in address else 2
        return [(family, socket.SOCK_STREAM, 6, "", (address, port or 0))]

    monkeypatch.setattr(socket, "getaddrinfo", fake_getaddrinfo)
    return lambda: parsed_host


def test_validate_http_url_accepts_public_host(monkeypatch):
    host = _fake_resolution(monkeypatch, "93.184.216.34")
    _validate_http_url("https://example.org/sky.multiorder.fits")
    assert urlparse("https://example.org").hostname == "example.org"
    assert host() == "example.org"


@pytest.mark.parametrize("address", [
    "127.0.0.1",       # loopback
    "10.1.2.3",        # private
    "172.16.0.9",      # private
    "192.168.1.1",     # private
    "169.254.1.1",     # link-local
    "0.0.0.0",         # unspecified
    "100.64.0.1",      # shared address space
    "192.0.2.1",       # documentation (reserved)
    "::1",             # IPv6 loopback
    "fc00::1",         # IPv6 unique local
])
def test_validate_http_url_rejects_non_public_addresses(monkeypatch, address):
    _fake_resolution(monkeypatch, address)
    with pytest.raises(ValueError, match="non-public"):
        _validate_http_url("https://internal.example.test/sky.fits")


def test_validate_http_url_rejects_non_http_scheme():
    with pytest.raises(ValueError, match="http"):
        _validate_http_url("file:///etc/passwd")
    with pytest.raises(ValueError, match="http"):
        _validate_http_url("ftp://example.org/sky.fits")


def test_superevent_t0_gps_time_becomes_event_time():
    gps = 1386502263.0  # arbitrary GPS epoch seconds
    payload = {
        "superevent_id": "S240422ed",
        "t_0": gps,
        "labels": ["GW150914LIKE"],
        "created": "2024-04-22T12:34:56Z",
    }
    event = _event_from_notice(payload, source="https://gracedb.ligo.org/api/superevents/S240422ed")
    assert event.event_time == Time(gps, format="ligo", scale="utc")
    assert event.alert_type == "SUPEREVENT"
    assert event.status == "active"
    assert event.notice_version == "2024-04-22T12:34:56Z"


def test_superevent_retracted_label_sets_status():
    payload = {"superevent_id": "S240101abc", "t_0": 1000000000.0, "labels": ["RETRACTED"]}
    event = _event_from_notice(payload)
    assert event.status == "retracted"


def test_retraction_notice_without_event_has_no_invented_event_time():
    event = _event_from_notice({
        "superevent_id": "S240101abc",
        "alert_type": "RETRACTION",
        "time_created": "2024-01-02T00:00:00Z",
        "event": None,
    })
    assert event.status == "retracted"
    assert event.event_time is None


def test_gracedb_client_selects_newest_notice_before_choosing_its_skymap():
    class Backend:
        def superevent(self, superevent_id):
            return type("Response", (), {"json": lambda self: {"superevent_id": superevent_id, "t_0": 1386502263.0}})()

        def files(self, superevent_id, filename="", **kwargs):
            listings = {
                "": {
                    "S240101abc-preliminary.json,0": "https://example.org/preliminary.json",
                    "S240101abc-update.json,0": "https://example.org/update.json",
                },
                "S240101abc-preliminary.json,0": {
                    "alert_type": "PRELIMINARY", "time_created": "2024-01-01T00:00:00Z",
                    "superevent_id": superevent_id, "event": {"time": "2024-01-01T00:00:00Z", "skymap": "old"},
                },
                "S240101abc-update.json,0": {
                    "alert_type": "UPDATE", "time_created": "2024-01-02T00:00:00Z",
                    "superevent_id": superevent_id, "event": {"time": "2024-01-01T00:00:00Z", "skymap": "new"},
                },
            }
            value = listings[filename]
            return type("Response", (), {
                "json": lambda self: value,
                "content": __import__("json").dumps(value).encode(),
            })()

    client = GraceDBClient(backend=Backend())
    notice = client.select_notice("S240101abc")
    assert notice.filename == "S240101abc-update.json,0"
    assert notice.payload["event"]["skymap"] == "new"


def test_notice_without_any_time_is_rejected():
    with pytest.raises(ValueError, match="event time"):
        _event_from_notice({"superevent_id": "S240101abc"})


def test_optional_gwpy_gps_time_interoperates_with_jinwu_time():
    """GWpy remains optional; when installed its GPS scalar is accepted."""
    gwpy_time = pytest.importorskip("gwpy.time")
    gps = gwpy_time.to_gps("2024-01-01T00:00:00Z")
    assert scalar_time(gps).to_value("ligo") == pytest.approx(float(gps), abs=1e-6)


def test_versioned_gracedb_notices_retry_body_and_reuse_only_verified_bytes(tmp_path):
    from types import SimpleNamespace

    from urllib3.exceptions import ProtocolError

    sid = "S240101abc"
    name = sid + "-earlywarning.json"
    calls = []
    raw = b'{"superevent_id":"S240101abc","alert_type":"EARLYWARNING","time_created":"2024-01-01T01:00:00Z"}'

    class Stream:
        @property
        def data(self):
            if len(calls) == 1:
                raise ProtocolError("interrupted")
            return raw

    def files(event_id, filename=None):
        assert event_id == sid
        if not filename:
            return SimpleNamespace(json=lambda: {name: "alias", name + ",0": "original"})
        calls.append(filename)
        return Stream()

    client = GraceDBClient(backend=SimpleNamespace(files=files))
    for _ in range(2):
        notices = client.notices(sid, versions_only=True, cache=tmp_path)
        assert len(notices) == 1 and notices[0].content == raw
    assert calls == [name + ",0", name + ",0"]
    next(tmp_path.iterdir()).write_bytes(b"incomplete")
    assert client.notices(sid, versions_only=True, cache=tmp_path)[0].content == raw
    assert len(calls) == 3


def test_checked_transport_validates_redirects_even_in_official_client(monkeypatch):
    import requests
    from jinwu.gw.alert import fetch_http_bytes

    calls = []

    def resolve(host, *args, **kwargs):
        ip = "93.184.216.34" if host == "gracedb.ligo.org" else "127.0.0.1"
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (ip, 443))]

    def send(self, request, **options):
        assert options["timeout"] == 30 and options["allow_redirects"] is False
        calls.append(request.url)
        response = requests.Response()
        response.url = request.url
        response.status_code = 302
        response._content = b""
        response._content_consumed = True
        response.headers["Location"] = "/other" if request.url.endswith("/start") else "https://localhost/a"
        return response

    monkeypatch.setattr(socket, "getaddrinfo", resolve)
    monkeypatch.setattr(requests.Session, "send", send)
    url = "https://gracedb.ligo.org/start"
    with pytest.raises(ValueError, match="non-public"):
        fetch_http_bytes(url)
    with pytest.raises(ValueError, match="non-public"):
        GraceDBClient()._backend.get(url)
    assert calls == [url, "https://gracedb.ligo.org/other"] * 2


def test_proxy_opt_in_is_explicit_and_not_for_literal_addresses(monkeypatch):
    _fake_resolution(monkeypatch, "198.18.0.1")
    monkeypatch.setenv("JINWU_GW_ALLOW_PROXY_DNS", "1")
    with pytest.raises(ValueError, match="non-public"):
        _validate_http_url("https://example.org")
    _validate_http_url("https://example.org", allow_proxy_dns=True)
    with pytest.raises(ValueError, match="non-public"):
        _validate_http_url("https://198.18.0.1", allow_proxy_dns=True)


def test_gracedb_pagination_stops_before_unneeded_pages():
    from types import SimpleNamespace

    from jinwu.gw.gracedb import normalize_superevent_id

    def rows(**kwargs):
        assert kwargs["max_results"] == 100
        yield from ({"index": i} for i in range(100))
        pytest.fail("requested an unnecessary page")

    assert GraceDBClient(backend=SimpleNamespace(superevents=rows)).search()[-1] == {"index": 99}

    def page(n):
        return SimpleNamespace(json=lambda: {"superevents": [{"index": n}], "links": {"next": n + 1}})

    backend = SimpleNamespace(superevents=lambda **kw: page(0), get=page)
    assert GraceDBClient(backend=backend).search(max_results=2) == [{"index": 0}, {"index": 1}]
    assert normalize_superevent_id("https://gracedb.ligo.org/superevents/S251014cn/view/") == "S251014cn"
    with pytest.raises(ValueError, match="official"):
        normalize_superevent_id("https://other.example/superevents/S251014cn/view/")


def test_http_retry_limit_and_offline_cache(tmp_path, monkeypatch):
    import json
    from types import SimpleNamespace

    import requests
    from jinwu.gw.alert import fetch_http_bytes

    _fake_resolution(monkeypatch, "93.184.216.34")
    calls = []

    def get(url, **kw):
        calls.append(url)
        if len(calls) == 1:
            raise requests.Timeout()
        return SimpleNamespace(url=url, status_code=302, headers={"Location": "/next"},
                               raise_for_status=lambda: None, close=lambda: None)

    with pytest.raises(requests.TooManyRedirects):
        fetch_http_bytes("https://example.org", session=SimpleNamespace(get=get))
    assert len(calls) == 7
    name = "S251014cn-retraction.json,0"
    raw = json.dumps(dict(superevent_id="S251014cn", event=None, alert_type="RETRACTION",
                          time_created="2025-10-14T12:00:00Z")).encode()

    def files(sid, filename=None):
        return SimpleNamespace(json=lambda: {name: "https://example.org/" + name}, content=raw)

    client = GraceDBClient(backend=SimpleNamespace(files=files))
    assert client.select_notice("S251014cn", cache=tmp_path).content == raw
    client._backend.files = lambda *a: pytest.fail("attempted offline HTTP")
    assert client.select_notice("S251014cn", name, cache=tmp_path, offline=True).content == raw
    with pytest.raises(ValueError, match="pinned"):
        client.select_notice("S251014cn", cache=tmp_path, offline=True)
    next(tmp_path.glob("*.json")).write_bytes(b"corrupted")
    with pytest.raises(FileNotFoundError, match="verified"):
        client.select_notice("S251014cn", name, cache=tmp_path, offline=True)
