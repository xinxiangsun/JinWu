"""Explicit, cached GWOSC v2 and Zenodo access for published GW events."""

from __future__ import annotations

import hashlib
import json
import math
import re
import tarfile
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.parse import urlsplit

import requests
from jinwu.time import scalar_time
from jinwu.utils.http import public_get
from jinwu.utils.provenance import sha256_file, write_json

from .alert import fetch_http_bytes
from .gracedb import GraceDBClient, normalize_superevent_id
from .observation import _window

_GWOSC = "https://gwosc.org/api/v2"
GW_NAME = re.compile(r"GW\d{6}(?:_\d{6})?(?:-v[1-9]\d*)?")


def _pages(url, allow_proxy_dns):
    seen = set()
    while url:
        if url in seen or not url.startswith(_GWOSC + "/"):
            raise ValueError("invalid GWOSC pagination link")
        seen.add(url)
        page = json.loads(fetch_http_bytes(url, allow_proxy_dns=allow_proxy_dns)[0])
        yield from page["results"]
        url = page.get("next")


class CatalogEvent:
    """One pinned release in a local cache. All large files are fetched on demand."""

    def __init__(self, event, root, *, offline=False, allow_proxy_dns=False, time=None):
        key = event if GW_NAME.fullmatch(event) else normalize_superevent_id(event)
        self.cache = Path(root) / "gwtc"
        self.allow_proxy_dns = allow_proxy_dns
        self.offline = offline
        index = self.cache / f"{key}.json"
        if index.exists():
            info = json.loads(index.read_bytes())
        elif offline:
            raise FileNotFoundError(f"missing pinned GWOSC metadata: {index}")
        else:
            info = self._resolve(key)
        self.name = info["name"]
        self.version = f"{self.name}-v{info['version']}"
        if (not GW_NAME.fullmatch(self.version) or not re.fullmatch(r"O[1-9][a-z]?", info["run"])
                or key not in (self.name, self.version, info.get("grace_id"))):
            raise ValueError("GWOSC event identity mismatch")
        self.info = info
        self.time = scalar_time(info.get("trigger_gps", info["gps"]))
        if (abs(self.time.gps - info["gps"]) > 1
                or (time is not None and abs(scalar_time(time).gps - self.time.gps) > 1)):
            raise ValueError("event time disagrees with catalog")
        if not index.exists():
            write_json(index, info)
            for alias in (self.version, self.name, info.get("grace_id")):
                if not alias or not (GW_NAME.fullmatch(alias) or re.fullmatch(r"S\d{6}[a-z]+", alias)):
                    continue
                # Explicit older versions may be loaded alongside a newer default.
                if "-v" in key and alias != self.version:
                    continue
                target = self.cache / f"{alias}.json"
                if not target.exists():
                    write_json(target, info)

    def _resolve(self, key):
        def detail(name):
            if not GW_NAME.fullmatch(name):
                raise ValueError("invalid GWOSC name")
            data, _ = fetch_http_bytes(f"{_GWOSC}/event-versions/{name}?format=json",
                                       allow_proxy_dns=self.allow_proxy_dns)
            return json.loads(data)

        # GWOSC rounds GPS to tenths of a second. Use the linked GraceDB
        # epoch for both spellings, so the Welch and filter grids cannot drift.
        if GW_NAME.fullmatch(key):
            record = detail(key)
            sid = record.get("grace_id")
            if not sid or not sid.startswith("S"):
                return record
        else:
            sid = key
        metadata = GraceDBClient(allow_proxy_dns=self.allow_proxy_dns).metadata(sid)
        if metadata["superevent_id"] != sid:
            raise ValueError("GraceDB event identity mismatch")
        gps = scalar_time(metadata["t_0"]).gps
        if GW_NAME.fullmatch(key):
            return dict(record, trigger_gps=float(gps))
        # Narrow the candidates by time but accept only a matching GraceDB ID.
        for row in _pages(f"{_GWOSC}/catalogs/GWTC/events?pagesize=500&format=json", self.allow_proxy_dns):
            if abs(row["gps"] - gps) <= 1:
                record = detail(row["shortName"])
                if record.get("grace_id") == key:
                    return dict(record, trigger_gps=float(gps))
        raise LookupError(f"no public GWTC counterpart for {key}")

    def _file(self, url, *, md5=None, size=None):
        """Stream one official file, publishing only complete downloads."""
        parsed = urlsplit(url)
        if parsed.scheme != "https" or parsed.hostname not in {"gwosc.org", "zenodo.org"}:
            raise ValueError("expected an official GWOSC or Zenodo download")
        name = Path(parsed.path.removesuffix("/content")).name
        if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.:-]+", name):
            raise ValueError("invalid archive filename")
        dest = self.cache / "files" / name
        receipt = dest.with_name(name + ".json")
        if dest.is_file():
            meta = json.loads(receipt.read_bytes())
            if (meta["url"] != url or meta["md5"] != md5 or meta["sha256"] != sha256_file(dest)
                    or dest.stat().st_size != meta["size"]):
                raise ValueError(f"cached release mismatch: {dest}")
            return dest
        if self.offline:
            raise FileNotFoundError(f"offline GWTC product unavailable: {dest}")
        dest.parent.mkdir(parents=True, exist_ok=True)
        with requests.Session() as session:
            session.trust_env = False
            with public_get(url, get=session.get, stream=True, timeout=60,
                            allow_proxy_dns=self.allow_proxy_dns) as response:
                if size is None and response.headers.get("Content-Length") and "Content-Encoding" not in response.headers:
                    size = int(response.headers["Content-Length"])
                with NamedTemporaryFile(dir=dest.parent, delete=False) as stream:
                    tmp = Path(stream.name)
                    digest = hashlib.md5(usedforsecurity=False)
                    try:
                        for chunk in response.iter_content(1024 * 1024):
                            stream.write(chunk)
                            digest.update(chunk)
                        stream.close()
                        count = tmp.stat().st_size
                        if not count or (size is not None and count != size) or (md5 and digest.hexdigest() != md5):
                            raise ValueError(f"size or checksum mismatch: {name}")
                        write_json(receipt, dict(url=url, md5=md5, sha256=sha256_file(tmp), size=count))
                        tmp.replace(dest)
                    finally:
                        tmp.unlink(missing_ok=True)
        return dest

    def strain_files(self, window, detectors):
        """Resolve run-level HDF5 files even for empty event-level file lists."""
        if isinstance(detectors, str):
            detectors = (detectors,)
        a, b = _window(self.time, window)
        start, end = math.floor(a.gps), math.ceil(b.gps)
        directory = self.cache / self.version
        path = directory / f"strain-{start}-{end}.json"
        # A shorter window can use a previously cached superset offline.
        if not path.exists():
            for listing in directory.glob("strain-*.json"):
                hit = re.fullmatch(r"strain-(\d+)-(\d+)\.json", listing.name)
                if hit and int(hit[1]) <= start and end <= int(hit[2]):
                    path = listing
                    break
        if path.exists():
            rows = json.loads(path.read_bytes())
        elif self.offline:
            raise FileNotFoundError(f"missing GWOSC interval listing: {path}")
        else:
            url = f"{_GWOSC}/runs/{self.info['run']}/strain-files?start={start}&stop={end}&sample-rate=4&format=json"
            rows = list(_pages(url, self.allow_proxy_dns))
            if rows:
                write_json(path, rows)
        result = {d: [] for d in detectors}
        for row in rows:
            if (row["detector"] in result and row["sample_rate_kHz"] == 4
                    and row["gps_start"] < end and row["gps_start"] + 4096 > start):
                url = row["hdf5_url"].split("?")[0]
                result[row["detector"]].append(self._file(url))
        if missing := [d for d in result if not result[d]]:
            raise FileNotFoundError(f"no public GWOSC 4 kHz strain for {missing} in this window")
        return result

    def _release(self):
        dest = self.cache / self.version / "release.json"
        if dest.exists():
            return json.loads(dest.read_bytes())
        if self.offline:
            raise FileNotFoundError(f"missing PE release metadata: {dest}")
        rows = _pages(self.info["parameters_url"], self.allow_proxy_dns)
        pe = next((r for r in rows if r["is_preferred"] and r["data_url"]), None)
        if pe is None:
            raise LookupError(f"no preferred PE release for {self.version}")
        # Old GWTC records link to a legacy /api/files UUID. Resolve the DOI
        # record instead, preserving both the exact filename and its checksum.
        record = next((m[1] for link in pe["links"]
                       if (m := re.search(r"zenodo\.(\d+)$", link["url"]))), None)
        if not record:
            raise LookupError("no Zenodo DOI in the GWOSC PE record")
        url = f"https://zenodo.org/api/records/{record}"
        raw, _ = fetch_http_bytes(url, allow_proxy_dns=self.allow_proxy_dns)
        bundle = dict(pe=pe, record=record, files=json.loads(raw)["files"])
        write_json(dest, bundle)
        return bundle

    def _zenodo(self, file):
        return self._file(file["links"]["self"], size=file["size"], md5=file["checksum"].removeprefix("md5:"))

    def posterior_path(self):
        """Return the official PESummary HDF5 path and GWOSC-preferred label."""
        release = self._release()
        pe = release["pe"]
        key = Path(urlsplit(pe["data_url"]).path.removesuffix("/content")).name
        file = next((f for f in release["files"] if f["key"] == key), None)
        if file is None or self.name not in key or not key.endswith((".h5", ".hdf5")):
            raise LookupError(f"no unambiguous posterior file for {self.version}")
        return self._zenodo(file), pe["waveform_family"]

    def skymap_path(self, label=None):
        """Select the exact GWTC-2.1 or GWTC-5.0 sky FITS for one analysis."""
        release = self._release()
        label = label or release["pe"]["waveform_family"]
        if not re.fullmatch(r"[A-Za-z0-9_]+:[a-zA-Z0-9_-]+", label):
            raise ValueError("expected a complete analysis label, e.g. C00:IMRPhenomXPHM-SpinTaylor")
        archives = [f for f in release["files"] if "skymap" in f["key"].lower() and f["key"].endswith(".tar.gz")]
        if len(archives) != 1:
            raise LookupError("expected one official sky-map archive, supply a local FITS")
        archive = self._zenodo(archives[0])
        if label.partition(":")[0] != release["pe"]["waveform_family"].partition(":")[0]:
            raise LookupError(f"wrong calibration release for {self.version}: {label}")
        suffixes = (f"_{label}.fits", f"-{label.split(':')[-1].replace('-', '_')}_Skymap_PEDataRelease.fits.gz")
        with tarfile.open(archive, "r|gz") as tar:
            found = None
            for entry in tar:
                if (entry.isfile() and re.search(rf"-{self.name}(?:_\d{{6}})?[-_]", entry.name)
                        and entry.name.endswith(suffixes)):
                    if found is not None:
                        raise LookupError(f"ambiguous sky maps for {self.version}, {label}")
                    # Read one ordinary file. Never unpack archive paths or links.
                    found = Path(entry.name).name, tar.extractfile(entry).read()
        if found is None:
            raise LookupError(f"no sky map for {self.version}, {label}")
        name, data = found
        out = self.cache / self.version / name
        if out.exists():
            if out.read_bytes() != data:
                raise ValueError(f"sky map differs from release: {out}")
        else:
            with NamedTemporaryFile(dir=out.parent, delete=False) as tmp:
                tmp.write(data)
            Path(tmp.name).replace(out)
        return out, label
