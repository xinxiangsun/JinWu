"""Bounded, anonymous GETs for public notices, FITS and archive indexes."""
from __future__ import annotations

import ipaddress
import math
import socket
from urllib.parse import urljoin, urlsplit

import requests


def validate_http_url(url: str, *, allow_proxy_dns: bool = False) -> None:
    """Require HTTP(S) and public addresses on every hop, including pagination."""
    parsed = urlsplit(requests.utils.requote_uri(str(url)))
    if parsed.scheme not in {"http", "https"} or not parsed.hostname or parsed.username is not None:
        raise ValueError("expected a public http(s) URL without credentials")
    # Validate the actual normalized Requests hostname, including IDNA.
    parsed = urlsplit(requests.Request("GET", str(url)).prepare().url)
    host = parsed.hostname
    try:
        addresses = socket.getaddrinfo(host, parsed.port, type=socket.SOCK_STREAM)
    except socket.gaierror as exc:
        raise ValueError(f"cannot resolve host {host!r}: {exc}") from exc
    if not addresses:
        raise ValueError(f"cannot resolve host {host!r}")
    for info in addresses:
        address = ipaddress.ip_address(info[4][0])
        if address.is_global and not address.is_multicast:
            continue
        # Explicit opt-in for the synthetic DNS range of a local proxy.
        if allow_proxy_dns and address in ipaddress.ip_network("198.18.0.0/15"):
            try:
                ipaddress.ip_address(host)
            except ValueError:
                continue
        raise ValueError(f"host {host!r} resolves to the non-public address {address}")


def public_get(url, *, get, allow_proxy_dns=False, timeout=30., max_redirects=5, retries=3, **kwargs):
    """Return a checked response; the caller owns it. Retry transient GETs only."""
    if not math.isfinite(timeout) or timeout <= 0 or not 0 <= max_redirects <= 5 or not 1 <= retries <= 3:
        raise ValueError("require a finite positive timeout, at most 5 redirects and 1–3 attempts")
    transient = {408, 429, 500, 502, 503, 504}
    for hop in range(max_redirects + 1):
        for attempt in range(retries):
            validate_http_url(url, allow_proxy_dns=allow_proxy_dns)
            try:
                response = get(url, timeout=timeout, allow_redirects=False, **kwargs)
                response.raise_for_status()
            except requests.RequestException as exc:
                if exc.response is not None:
                    exc.response.close()
                    if exc.response.status_code not in transient:
                        raise
                elif not isinstance(exc, (requests.ConnectionError, requests.Timeout,
                                          requests.exceptions.ChunkedEncodingError)):
                    raise
                if attempt + 1 == retries:
                    raise
            else:
                break
        if not 300 <= response.status_code < 400:
            return response
        location = response.headers.get("Location")
        response.close()
        if not location or hop == max_redirects:
            raise requests.TooManyRedirects(f"invalid redirect or too many redirects at {url!r}")
        url = urljoin(response.url, location)
        kwargs.pop("params", None)
