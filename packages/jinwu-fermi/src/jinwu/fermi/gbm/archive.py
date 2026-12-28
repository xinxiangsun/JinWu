"""Discover and fetch time-indexed GBM archive files."""

from __future__ import annotations

from datetime import date, datetime, timedelta, timezone
import re
from tempfile import TemporaryDirectory
import logging
import math
from pathlib import Path
from typing import Any, Iterable, Literal, Sequence
import warnings

import astropy.units as u
from astropy.time import TimeDelta

from jinwu.time import Time
from jinwu.utils.provenance import sha256_file as _sha256

from .products import GBMDataManifest, GBMFlareInterval, _as_scalar_time

logger = logging.getLogger(__name__)


def _utc_date(when):
    """Preserve sub-millisecond instants near midnight, including leap seconds."""
    return date(*(int(n) for n in tuple(when.utc.ymdhms)[:3]))


def _poshist_paths_for_day(cache: Path, when: Time) -> list[Path]:
    day = _utc_date(when)
    directory = cache / "daily" / f"{day:%Y/%m/%d}" / "current"
    return sorted(path for path in directory.glob(f"glg_poshist_all_{day:%y%m%d}_v*.fit*")
                  if path.name.endswith((".fit", ".fits", ".fit.gz")) and _is_valid_fits(path))


def _download_poshist_for_day(cache: Path, when: Time, *, verbose=False, allow_proxy_dns=False):
    """Resolve the public daily index and atomically cache a complete POSHIST."""
    import requests
    from jinwu.utils.http import public_get
    from jinwu.utils.provenance import write_json
    from .urls import generate_download_url

    day = Time(_utc_date(when).isoformat(), scale="utc")
    url = generate_download_url(day)
    directory = cache / "daily" / day.strftime("%Y/%m/%d") / "current"
    directory.mkdir(parents=True, exist_ok=True)
    with requests.Session() as session:
        session.trust_env = False
        session.auth = lambda request: request
        with public_get(url + "/", get=session.get, allow_proxy_dns=allow_proxy_dns) as listing:
            pattern = rf'glg_poshist_all_{day.strftime("%y%m%d")}_v[0-9]+\.fit(?:\.gz)?'
            names = sorted(set(re.findall(pattern, listing.text)), reverse=True)
        for name in names:
            path = directory / name
            if _is_valid_fits(path):
                return [path]
            with TemporaryDirectory(dir=directory) as folder:
                candidate = Path(folder) / name
                with public_get(f"{url}/{name}", get=session.get, timeout=60.,
                                allow_proxy_dns=allow_proxy_dns) as response:
                    candidate.write_bytes(response.content)
                if _is_valid_fits(candidate):
                    candidate.replace(path)
                    write_json(path.with_suffix(".source.json"), {
                        "url": response.url, "sha256": _sha256(path),
                        "downloaded_at_utc": datetime.now(timezone.utc).isoformat(),
                    })
                    if verbose:
                        print(f"GBM POSHIST: {path}")
                    return [path]
    return []


def fetch_gbm_continuous_products(
    interval: GBMFlareInterval,
    *,
    destination: str | Path,
    detectors: Iterable[str] = (),
    products: Sequence[Literal["poshist", "tte", "cspec"]] = ("poshist",),
    context_s: float = 0.0,
    verbose: bool = False,
    allow_proxy_dns: bool = False,
) -> GBMDataManifest:
    """Fetch only continuous GBM products covering an interval.

    Existing files are reused by filename and never overwritten.  TTE files
    are queried hour-by-hour because the Fermi archive serves continuous TTE in
    hourly chunks, while CSPEC and position history are daily products.
    """
    return fetch_gbm_products_for_interval(
        interval.start, interval.stop, destination=destination, detectors=detectors,
        products=products, context=context_s * u.s, verbose=verbose, allow_proxy_dns=allow_proxy_dns,
    )


def fetch_gbm_products_for_interval(
    start: Time | str,
    stop: Time | str,
    *,
    destination: str | Path,
    detectors: Iterable[str] = (),
    products: Sequence[Literal["poshist", "tte", "cspec"]] = ("poshist",),
    context: u.Quantity = 0 * u.s,
    verbose: bool = False,
    allow_proxy_dns: bool = False,
) -> GBMDataManifest:
    """Download continuous GBM products without requiring a sky position.

    Parameters are absolute scalar times (or UTC strings), a destination,
    detector/product names, and a nonnegative time ``context`` Quantity.
    Returns a :class:`GBMDataManifest`; existing validated FITS are reused.
    """
    start, stop = _as_scalar_time(start), _as_scalar_time(stop)
    if not start < stop:
        raise ValueError("stop must follow start")
    requested = set(products)
    invalid = requested.difference({"poshist", "tte", "cspec"})
    if invalid:
        raise ValueError(f"Unknown GBM products: {sorted(invalid)}")
    context = float(context.to_value(u.s))
    if not math.isfinite(context) or context < 0:
        raise ValueError("context_s must be finite and non-negative")
    root = Path(destination).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    detector_names = tuple(str(item).lower() for item in detectors)
    start = start - TimeDelta(context, format="sec")
    stop = stop + TimeDelta(context, format="sec")
    from gdt.missions.fermi.gbm.finders import ContinuousFinder

    downloaded: list[Path] = []
    reused: list[Path] = []
    poshist_paths: list[Path] = []
    tte_paths: list[Path] = []
    cspec_paths: list[Path] = []
    for day in _utc_days(start, stop):
        day_dir = root / "daily" / day.datetime.strftime("%Y/%m/%d") / "current"
        day_dir.mkdir(parents=True, exist_ok=True)
        if "poshist" in requested:
            cached = _poshist_paths_for_day(root, day)
            paths = _download_poshist_for_day(root, day, verbose=verbose, allow_proxy_dns=allow_proxy_dns)
            for path in paths:
                (reused if path in cached else downloaded).append(path)
            poshist_paths.extend(paths)
        if "cspec" in requested:
            finder = ContinuousFinder(day)
            names = _filter_detector_filenames(finder.ls_cspec(), detector_names)
            paths, was_downloaded = _fetch_named_files(finder, names, day_dir, verbose=verbose)
            cspec_paths.extend(paths)
            (downloaded if was_downloaded else reused).extend(paths)
    if "tte" in requested:
        for hour in _utc_hours(start, stop):
            finder = ContinuousFinder(hour)
            hour_dir = root / "daily" / hour.datetime.strftime("%Y/%m/%d") / "current"
            hour_dir.mkdir(parents=True, exist_ok=True)
            names = _filter_detector_filenames(finder.ls_tte(), detector_names)
            paths, was_downloaded = _fetch_named_files(finder, names, hour_dir, verbose=verbose)
            tte_paths.extend(paths)
            (downloaded if was_downloaded else reused).extend(paths)
    return GBMDataManifest(
        root=root,
        poshist_paths=tuple(_unique_paths(poshist_paths)),
        tte_paths=tuple(_unique_paths(tte_paths)),
        cspec_paths=tuple(_unique_paths(cspec_paths)),
        downloaded_paths=tuple(_unique_paths(downloaded)),
        reused_paths=tuple(_unique_paths(reused)),
    )


def _utc_days(start: Time, stop: Time) -> list[Time]:
    current = Time(start.datetime.date().isoformat(), format="iso", scale="utc")
    end = Time(stop.datetime.date().isoformat(), format="iso", scale="utc")
    result = []
    while current <= end:
        result.append(current)
        current += TimeDelta(86400.0, format="sec")
    return result


def _utc_hours(start: Time, stop: Time) -> list[Time]:
    start_dt = start.datetime.replace(minute=0, second=0, microsecond=0)
    stop_dt = stop.datetime.replace(minute=0, second=0, microsecond=0)
    result = []
    current = start_dt
    while current <= stop_dt:
        result.append(Time(current, scale="utc"))
        current += timedelta(hours=1)
    return result


def _filter_detector_filenames(names: Sequence[str], detectors: Sequence[str]) -> list[str]:
    if not detectors:
        return list(names)
    requested = {str(detector).lower() for detector in detectors}
    return [name for name in names if any(f"_{detector}_" in name.lower() for detector in requested)]


def _fetch_named_files(finder: Any, names: Sequence[str], destination: Path, *, verbose: bool) -> tuple[list[Path], bool]:
    if not names:
        return [], False
    existing = []
    fetched = []
    for name in names:
        path = destination / Path(name).name
        if path.is_file() and _is_valid_fits(path):
            existing.append(path)
        else:
            was_downloaded = _resume_archive_file(finder, name, path, verbose=verbose)
            if was_downloaded and _is_valid_fits(path):
                fetched.append(path)
            # FIX(H5): log and remove corrupt downloads so next run retries
            elif was_downloaded:
                logger.warning("downloaded file failed FITS validation: %s", path)
                path.unlink(missing_ok=True)
    valid_fetched = [path for path in fetched if _is_valid_fits(path)]
    return [*existing, *valid_fetched], bool(valid_fetched)


def _unique_paths(paths: Iterable[Path]) -> list[Path]:
    result: list[Path] = []
    seen: set[Path] = set()
    for path in paths:
        resolved = path.resolve()
        if resolved not in seen:
            seen.add(resolved)
            result.append(resolved)
    return result


def _is_valid_fits(path: Path) -> bool:
    """Return whether a cached Fermi product is a non-empty readable FITS file."""
    if not path.is_file() or path.stat().st_size < 2880:
        return False
    try:
        from astropy.io import fits

        with warnings.catch_warnings():
            warnings.filterwarnings("error", message=".*(?:truncated|Truncated).*")
            with fits.open(path, memmap=True, lazy_load_hdus=False) as hdul:
                hdul.verify("exception")
                if len(hdul) < 2:
                    return False
                for hdu in hdul:
                    info = hdu.fileinfo()
                    if info and not path.name.lower().endswith('.gz'):
                        if info['datLoc'] + info['datSpan'] > path.stat().st_size:
                            return False
                    # Access each data block, not merely the primary header.
                    if hdu.data is not None:
                        _ = hdu.data.shape
                return len(hdul) > 0
    except (OSError, TypeError, ValueError, EOFError, Warning, fits.verify.VerifyError):
        return False


def _resume_archive_file(finder: Any, name: str, destination: Path, *, verbose: bool) -> bool:
    """Download one archive file with HTTP Range resume support.

    GDT's finder is still the authoritative source for the date directory and
    filenames.  This small transport wrapper preserves partial bytes across
    interrupted interactive runs, rather than treating them as a finished file
    or repeatedly starting a multi-megabyte transfer from zero.
    """
    import requests

    base_url = getattr(getattr(finder, "_protocol", None), "_url", None)
    cwd = getattr(finder, "_cwd", None)
    if not base_url or not cwd:
        raise RuntimeError("GDT finder does not expose an HTTP archive location")
    url = f"{str(base_url).rstrip('/')}/{str(cwd).strip('/')}/{name}"
    offset = destination.stat().st_size if destination.is_file() else 0
    headers = {"Range": f"bytes={offset}-"} if offset else {}
    try:
        with requests.get(url, headers=headers, stream=True, timeout=(20.0, 180.0)) as response:
            # FIX(H4): handle HTTP 416 by removing stale partial download and retrying
            if response.status_code == 416:
                response.close()
                destination.unlink(missing_ok=True)
                with requests.get(url, stream=True, timeout=(20.0, 180.0)) as retry_resp:
                    retry_resp.raise_for_status()
                    with destination.open("wb") as fh:
                        for chunk in retry_resp.iter_content(chunk_size=1024 * 1024):
                            if chunk:
                                fh.write(chunk)
                return True
            if offset and response.status_code == 200:
                offset = 0
            response.raise_for_status()
            mode = "ab" if offset and response.status_code == 206 else "wb"
            with destination.open(mode) as handle:
                for block in response.iter_content(chunk_size=1024 * 1024):
                    if block:
                        handle.write(block)
        if verbose:
            print(f"GBM archive {name}: {destination.stat().st_size} bytes")
        logger.info("GBM archive %s: %d bytes", name, destination.stat().st_size)
        return True
    # FIX(H13): catch OSError from disk write failures (e.g. disk full)
    except (requests.RequestException, OSError) as exc:
        if verbose:
            print(f"GBM archive transfer interrupted for {name}: {exc}")
        logger.warning("GBM archive transfer interrupted for %s: %s", name, exc)
        return False


def _detector_of(filename: str) -> str | None:
    import re

    match = re.search(r"glg_(?:tte|cspec)_([a-z0-9]{1,2})_", filename)
    return match.group(1) if match else None
