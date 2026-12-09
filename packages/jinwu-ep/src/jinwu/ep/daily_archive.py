"""Read the Larry WXT archive layout for discovery and product analysis."""

from contextlib import contextmanager
import csv
from pathlib import Path, PurePosixPath
import re
import shutil
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from jinwu.utils.provenance import sha256_file

LARRY_PRODUCT_SUFFIXES = {".csv", ".npz", ".pha", ".rmf", ".arf"}

@contextmanager
def open_archive(path):
    """Yield an extracted Larry product root for the duration of the context."""
    path = Path(path)
    if path.is_dir():
        yield path
        return
    if not path.is_file() or path.suffix.lower() != ".zip":
        raise ValueError(f"Expected a Larry ZIP or extracted product directory: {path}")
    with TemporaryDirectory(prefix="jinwu-wxt-products-") as temporary, ZipFile(path) as archive:
        root = Path(temporary)
        for entry in archive.infolist():
            member = PurePosixPath(entry.filename)
            if entry.is_dir() or member.suffix.lower() not in LARRY_PRODUCT_SUFFIXES:
                continue
            if any(part.startswith(".") or part == "__MACOSX" for part in member.parts):
                continue
            if member.is_absolute() or "\\" in entry.filename:
                raise ValueError(f"Invalid ZIP member: {entry.filename}")
            destination = root.joinpath(*member.parts)
            destination.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(entry) as src, destination.open("xb") as dst:
                shutil.copyfileobj(src, dst)
        yield root


def stage_larry_archive(path, output):
    """Keep an extracted, content-addressed copy for downstream consumers."""
    path = Path(path)
    if path.is_dir():
        return path
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    destination = output / sha256_file(path)
    if not destination.is_dir():
        with open_archive(path) as source, TemporaryDirectory(dir=output) as temporary:
            staging = Path(temporary) / "archive"
            shutil.copytree(source, staging)
            staging.rename(destination)
    return destination


def iter_larry_cases(root, *, exclude_observation_state=False):
    """Yield case directory, target name, CSV row, and the metadata file."""
    for metadata in sorted(root.rglob("results.csv")):
        if exclude_observation_state and ".observation" in metadata.relative_to(root).parts:
            continue
        case = metadata.parent.parent
        if not (case / "spec_new").is_dir() or not (case / "lc_data_new").is_dir():
            continue
        with metadata.open(encoding="utf-8-sig", newline="") as stream:
            for row in csv.DictReader(stream):
                name = row.get("") or row.get("target") or row.get("name")
                if name:
                    yield case, name, row, metadata


def larry_input_files(path, target):
    """List the archive or source metadata, spectra, and light-curve inputs."""
    path = Path(path)
    if path.is_file():
        return (path,)
    files = set()
    for case, name, _, metadata in iter_larry_cases(path, exclude_observation_state=True):
        if name != target:
            continue
        files.add(metadata)
        files.update(item for item in (case / "spec_new" / name).rglob("*")
                     if item.is_file() and item.suffix.lower() in LARRY_PRODUCT_SUFFIXES)
        files.update(item for item in (case / "lc_data_new").glob("*.npz")
                     if item.is_file() and item.stem.startswith(name + "_lc_"))
    return tuple(sorted(files))


def is_larry_target_name(name):
    """Check that a metadata name can select a single archive directory."""
    return re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._+-]*", name) is not None
