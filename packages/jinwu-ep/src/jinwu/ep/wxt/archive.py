"""Resolve a trigger to measured EP auxiliary files, never to a nominal FXT aperture."""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory

import astropy.units as u
import numpy as np
from astropy.table import Table
from jinwu.time import scalar_time
from jinwu.utils.provenance import sha256_file, write_json

from ..attitude import EPAttitude, EPTimeError

__all__ = ["WXTAuxiliary", "WXTDataUnavailable", "fetch_wxt_auxiliary"]

_PRODUCTS = {"attitude": "att", "orbit": "orb", "mkf": "mkf"}


class WXTDataUnavailable(RuntimeError):
    """No unambiguous, validated EP auxiliary bundle for the requested epoch."""


@dataclass(frozen=True)
class WXTAuxiliary:
    """One verified observation. Paths refer to immutable local cache files."""

    obs_id: str
    attitude: Path
    orbit: Path
    mkf: Path
    manifest: Path
    provenance: dict

    def layer(self, caldb):
        """Return a directly reusable WXT attitude record for jinwu.gw."""
        return dict(
            kind="wxt_attitude",
            caldb=str(Path(caldb).expanduser().resolve()),
            **{key: str(getattr(self, key)) for key in _PRODUCTS},
        )


def _ids(rows, mjd):
    # ESA returns product rows, often several with the same mission ObsID.
    found = set()
    for row in rows:
        if np.ma.is_masked(row["t_min"]) or np.ma.is_masked(row["t_max"]):
            continue
        if float(row["t_min"]) <= mjd < float(row["t_max"]):
            obs = str(row["obs_id"]).strip()
            if not re.fullmatch("[0-9]{11}", obs):
                raise ValueError("expected an 11-digit EP obs_id including leading zeros")
            found.add(obs)
    return sorted(found)


def _paths(folder, obs):
    return {key: folder / "auxil" / f"ep{obs}.{ext}" for key, ext in _PRODUCTS.items()}


def _validate(paths, obs, when, gap):
    att = EPAttitude.open(paths["attitude"], orbit=paths["orbit"], mkf=paths["mkf"], max_gap=gap)
    if any(src["obs_id"] != obs for src in att.sources.values()):
        raise ValueError("auxiliary OBS_ID differs from requested observation")
    frame = att.at(when)
    times = att.times
    return dict(
        first_ep_s=float(times[0].ep),
        last_ep_s=float(times[-1].ep),
        flags=frame.flags,
        mkf_sample={key: frame.sources["mkf"][key] for key in ("sample_utc", "offset_s", "lon_deg", "lat_deg")
                    if key in frame.sources["mkf"]},
        offsets_s={k: v["applied_offset_s"] for k, v in att.sources.items()},
    )


def _copy_auxiliary(archive, obs, paths):
    """Use one authenticated SFTP session or read a mounted archive. No remote command."""
    if ":" in archive:
        from eptools import HostProfile
        from eptools.transport import SSHTransport
        from paramiko import AuthenticationException, BadHostKeyException, SSHException

        alias, root = archive.split(":", 1)
        for attempt in range(2):
            try:
                with SSHTransport(HostProfile(alias=alias)) as remote:
                    remote.sftp.get_channel().settimeout(60)
                    for dest in paths.values():
                        remote.get_file(str(PurePosixPath(root) / obs / "auxil" / dest.name), dest)
                return "sftp"
            except (AuthenticationException, BadHostKeyException) as exc:
                raise WXTDataUnavailable("SFTP identity or permission check failed") from exc
            except (TimeoutError, ConnectionError, EOFError, SSHException) as exc:
                if attempt or (isinstance(exc, SSHException) and "banner" not in str(exc)):
                    raise WXTDataUnavailable(f"SFTP transfer failed ({type(exc).__name__})") from exc
                time.sleep(1)
    for dest in paths.values():
        shutil.copyfile(Path(archive).expanduser() / obs / "auxil" / dest.name, dest)
    return "local"


def fetch_wxt_auxiliary(
    at, cache, *, archive=None, obs_id=None, index=None, offline=False, client=None, max_gap=2 * u.s
) -> WXTAuxiliary:
    """Find an EP observation at UTC/GPS/Time and fetch just ATT, ORB and MKF.

    The default catalogue is ESA EMDS. For unreleased data pass an observation
    index (Table or CSV with string obs_id and UTC MJD t_min, t_max) or an
    explicit 11-digit obs_id. The archive is the parent of ObsID directories
    on disk or "ssh-alias:/absolute/path" using the caller's SSH configuration.
    No remote path, host or credentials are inferred from a notice or index.

    Validate all candidates against measured samples at the requested instant.
    Reject ambiguous telemetry, gaps longer than max_gap and extrapolation.
    Use content-addressed cache entries. Offline mode never contacts ESA or SSH.
    Raises WXTDataUnavailable if no usable candidate is available.
    """
    from ..observation import query_pointings

    when = scalar_time(at)
    cache = Path(cache).expanduser().resolve()
    if not max_gap.isscalar or not np.isfinite(max_gap.to_value(u.s)) or max_gap <= 0 * u.s:
        raise ValueError("max_gap must be a finite positive duration")
    if obs_id is not None and index is not None:
        raise ValueError("choose either obs_id or index")
    query = {
        "time_utc": when.utc.isot,
        "time_ep_s": float(when.ep),
        "max_gap_s": float(max_gap.to_value(u.s)),
    }
    if archive is not None:
        archive = str(archive)
        if not archive.strip():
            raise ValueError("empty WXT archive")
        if ":" not in archive:
            archive = str(Path(archive).expanduser().resolve())
        elif not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.-]*:/[^\r\n]*", archive):
            raise ValueError("expected a local path or SSH-alias:/absolute/path")
    origin = hashlib.sha256(archive.encode()).hexdigest() if archive else None
    if obs_id is not None:
        if not isinstance(obs_id, str) or not re.fullmatch("[0-9]{11}", obs_id):
            raise ValueError("obs_id must be an 11-digit string")
        candidates = [obs_id]
        query["catalogue"] = "explicit"
    elif index is not None:
        if isinstance(index, Table):
            rows = index
            query["catalogue"] = "provided table"
        else:
            path = Path(index).expanduser()
            rows = Table.read(path, format="ascii.csv", converters={"obs_id": [str]})
            query.update(catalogue="local CSV", index_sha256=sha256_file(path))
        candidates = _ids(rows, when.utc.mjd)
    elif offline:
        query["catalogue"] = "verified cache"
        candidates = sorted(p.name for p in cache.glob("[0-9]*") if re.fullmatch("[0-9]{11}", p.name))
    else:
        query["catalogue"] = "ESA EMDS einsteinprobe.obscore_extended"
        query["utc_mjd"] = float(when.utc.mjd)
        try:
            rows = query_pointings(when, client=client)
        except ImportError as exc:
            raise ImportError("install jinwu-ep[archive] for ESA discovery") from exc
        except Exception as exc:
            # Upstream TAP errors may include request details. Never persist private URLs.
            raise WXTDataUnavailable(f"ESA observation query failed ({type(exc).__name__})") from exc
        candidates = _ids(rows, when.utc.mjd)
        query["matching_product_rows"] = len(rows)
    if not offline or index is not None or obs_id is not None:
        query["candidates"] = candidates
    if not candidates:
        raise WXTDataUnavailable(f"{query['catalogue']}: no candidate ObsID at {when.utc.isot} UTC")
    matches = []
    failures = []
    invalid = (OSError, ValueError, KeyError, TypeError, IndexError, EOFError, WXTDataUnavailable)
    for obs in candidates:
        parent = cache / obs
        found = {}
        for manifest in sorted(parent.glob("*/manifest.json")):
            if manifest.parent.name.startswith("."):
                continue
            try:
                meta = json.loads(manifest.read_bytes())
                if origin and origin != meta["archive_key"]:
                    continue
                if not meta["first_ep_s"] - 1e-6 <= when.ep <= meta["last_ep_s"] + 1e-6:
                    continue
                paths = _paths(manifest.parent, obs)
                if meta["source"] not in ("sftp", "local") or not meta["acquired_utc"]:
                    raise ValueError("invalid archive metadata")
                if meta["obs_id"] != obs or any(
                    sha256_file(p) != meta["sha256"][k] for k, p in paths.items()
                ):
                    raise ValueError("cache checksum mismatch")
                frame = _validate(paths, obs, when, max_gap)
                found[tuple(meta["sha256"][k] for k in _PRODUCTS)] = WXTAuxiliary(
                    obs, **paths, manifest=manifest, provenance={**query, **meta, **frame}
                )
            except invalid as exc:
                reason = str(exc) if isinstance(exc, EPTimeError) else "invalid cache entry"
                failures.append(f"{obs}: {reason}")
        if found:
            matches.extend(found.values())
            continue
        if offline or archive is None:
            if not offline:
                failures.append(f"{obs}: provide an EP L1 archive")
            continue
        try:
            parent.mkdir(parents=True, exist_ok=True)
            with TemporaryDirectory(dir=parent, prefix=".partial-") as temp:
                folder = Path(temp)
                (folder / "auxil").mkdir()
                paths = _paths(folder, obs)
                source = _copy_auxiliary(archive, obs, paths)
                frame = _validate(paths, obs, when, max_gap)
                sums = {k: sha256_file(p) for k, p in paths.items()}
                key = hashlib.sha256((origin + "".join(sums.values())).encode()).hexdigest()[:24]
                meta = dict(
                    obs_id=obs,
                    source=source,
                    archive_key=origin,
                    acquired_utc=datetime.now(timezone.utc).isoformat(),
                    sha256=sums,
                    first_ep_s=frame["first_ep_s"],
                    last_ep_s=frame["last_ep_s"],
                )
                write_json(folder / "manifest.json", meta)
                target = parent / key
                if target.exists():
                    # Keep damaged historical inputs for investigation.
                    target = parent / (key + "-" + folder.name.split("-")[-1])
                folder.rename(target)
                matches.append(
                    WXTAuxiliary(
                        obs,
                        **_paths(target, obs),
                        manifest=target / "manifest.json",
                        provenance={**query, **meta, **frame},
                    )
                )
        except invalid as exc:
            reason = str(exc) if isinstance(exc, (EPTimeError, WXTDataUnavailable)) else type(exc).__name__
            failures.append(f"{obs}: {reason}")
    if len(matches) > 1:
        raise WXTDataUnavailable(
            "overlapping EP telemetry; select one ObsID or explicit files: "
            + ", ".join(m.obs_id for m in matches)
        )
    if not matches:
        detail = " | ".join(failures[:8]) or "no matching cached samples"
        raise WXTDataUnavailable(f"no verified EP telemetry at target time. {detail}")
    if failures and not offline:
        matches[0].provenance["rejected_candidates"] = failures
    return matches[0]
