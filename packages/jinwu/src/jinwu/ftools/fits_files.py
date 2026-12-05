"""File-to-file FITS copy, row selection and header edits through HEASoft."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from jinwu.integrations.heasoft import heasoft_tool_environment

__all__ = ["copy_fits", "edit_fits_header"]


@contextmanager
def _staged_fits(source: Path, target: Path, *, overwrite: bool) -> Iterator[Path]:
    """Keep the source read-only and publish only a completed output."""
    if source == target.resolve():
        raise ValueError("The output path must differ from the input FITS path")
    if not overwrite and (target.exists() or target.is_symlink()):
        raise FileExistsError(target)
    with TemporaryDirectory(prefix=".jinwu-fits-", dir=target.parent) as directory:
        workspace = Path(directory).resolve()
        # Use neutral filenames so CFITSIO interprets only the supplied HDU and filter.
        (workspace / "input.fits").symlink_to(source)
        staged = workspace / ("output.fits.gz" if target.suffix.lower() == ".gz" else "output.fits")
        yield staged
        if overwrite:
            staged.replace(target)
        else:
            target.hardlink_to(staged)


def _run_ftool(workspace: Path, timeout: float, command: str, *args: str) -> str:
    result = subprocess.run(
        [command, *args, "mode=h"] if command != "pget" else [command, *args],
        cwd=workspace,
        env=heasoft_tool_environment(workspace / "pfiles"),
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        errors="replace",
        timeout=timeout,
        check=False,
    )
    if result.returncode:
        log = (result.stdout + result.stderr).strip()
        raise RuntimeError(f"{command} exited with status {result.returncode}\n{log}")
    return result.stdout


def copy_fits(
    infile: str | Path,
    outfile: str | Path,
    *,
    hdu: int | str | None = None,
    row_filter: str | None = None,
    copyall: bool = True,
    overwrite: bool = False,
    timeout: float = 120,
) -> Path:
    """Copy a FITS file or select table rows with HEASoft ``ftcopy``.

    ``hdu`` is an extension name or a zero-based HDU index. ``row_filter`` is
    a CFITSIO expression for that table, such as ``PI > 20``. Other HDUs are
    copied by default. GTIs and exposure are carried through, so use XSELECT
    when a time selection must recompute those quantities. The output parent
    must exist. ``timeout`` is measured in seconds.
    """
    source = Path(infile).expanduser().resolve(strict=True)
    target = Path(outfile).expanduser().absolute()
    if row_filter is not None and hdu is None:
        raise ValueError("Specify a table HDU when applying a row filter")
    selection = "input.fits" if hdu is None else f"input.fits[{hdu}]"
    if row_filter is not None:
        selection += f"[{row_filter}]"
    with _staged_fits(source, target, overwrite=overwrite) as staged:
        workspace = staged.parent
        # CFITSIO cannot update checksums in-place in a gzip stream.
        product = staged.with_suffix("") if row_filter is not None and staged.suffix == ".gz" else staged
        _run_ftool(
            workspace, timeout, "ftcopy", f"infile={selection}",
            f"outfile={product.name}", f"copyall={'yes' if copyall else 'no'}", "history=no",
        )
        if row_filter is not None:
            _run_ftool(workspace, timeout, "ftchecksum", f"infile={product.name}", "update=yes")
        if product != staged:
            _run_ftool(workspace, timeout, "ftcopy", f"infile={product.name}", f"outfile={staged.name}", "history=no")
    return target


def edit_fits_header(
    infile: str | Path,
    outfile: str | Path,
    *,
    hdu: int | str,
    updates: Mapping[str, str | int | float | bool],
    overwrite: bool = False,
    timeout: float = 120,
) -> Path:
    """Set header values in a new uncompressed FITS using HEASoft ``fthedit``.

    ``hdu`` is an extension name or a zero-based HDU index. Values retain their
    FITS scalar type and structural keywords stay protected by ``fthedit``.
    The copy is checksummed and verified before publication. The output parent
    must exist. ``timeout`` is in seconds per HEASoft task.
    """
    source = Path(infile).expanduser().resolve(strict=True)
    target = Path(outfile).expanduser().absolute()
    if target.suffix.lower() in {".gz", ".bz2", ".xz", ".zip", ".z"}:
        raise ValueError("Header editing requires an uncompressed FITS output path")
    with _staged_fits(source, target, overwrite=overwrite) as staged:
        workspace = staged.parent
        _run_ftool(workspace, timeout, "ftcopy", "infile=input.fits", f"outfile={staged.name}", "history=no")
        for key, value in updates.items():
            if isinstance(value, str):
                literal = "'" + value.replace("'", "''") + "'"
            elif isinstance(value, bool):
                literal = "T" if value else "F"
            else:
                literal = str(value)
            _run_ftool(
                workspace, timeout, "fthedit", f"infile={staged.name}[{hdu}]", f"keyword={key}",
                "operation=add", f"value={literal}", "protect=yes", "longstring=yes",
            )
        _run_ftool(workspace, timeout, "ftchecksum", f"infile={staged.name}", "update=yes")
        report = _run_ftool(workspace, timeout, "ftverify", f"infile={staged.name}")
        errors = int(_run_ftool(workspace, timeout, "pget", "ftverify", "numerrs").strip())
        if errors:
            raise RuntimeError(f"ftverify found {errors} FITS errors\n{report.strip()}")
    return target
