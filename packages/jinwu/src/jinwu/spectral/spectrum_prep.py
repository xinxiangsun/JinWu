"""Prepared spectrum inputs built from scanned instrument products."""

from __future__ import annotations

from dataclasses import replace
from numbers import Integral
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory, mkdtemp
from typing import Literal, Mapping, Sequence

from jinwu.instruments.config import InstrumentConfig, _instrument_class, instrument
from jinwu.instruments import Catalog, Manifest, SpectrumBundle
from jinwu.integrations.heasoft_grouping import ftgrouppha
from jinwu.ogip.channels import CHANNEL_RULES, ChannelRule, channel_mask_for_band
from jinwu.settings import SpectrumConfig
from jinwu.spectral.parameters import _prepared_spectrum_key, _validate_energy_band

from .prepared import PreparedCatalog, PreparedJointSpectrum, PreparedSpectrum

__all__ = [
    "PreparedSpectrum",
    "PreparedJointSpectrum",
    "PreparedCatalog",
    "prepare_spectra",
    "prepare_ogip_spectrum",
    "spectrum",
]


def _scan_root(data: Catalog | Manifest) -> Path:
    """返回扫描根路径 / Return the scanned root path without resolving it."""
    return data.root


def _default_outdir(data: Catalog | Manifest) -> Path:
    """推导独立准备目录 / Derive a sibling directory for prepared spectra.

    解析扫描根目录，返回同级的 <root-name>_jinwu_fit，不创建目录。
    Resolve the scan root and return sibling <root-name>_jinwu_fit; no mkdir.
    """
    root = _scan_root(data).expanduser().resolve()
    return root.parent / f"{root.name}_jinwu_fit"


def _group_directory(root: Path, bundle: SpectrumBundle, *, instrument_name: str) -> Path:
    """按观测和仪器作用域组织目录 / Derive an observation-scoped output path.

    FXT 用 obsid/module，其他仪器用 obsid/detector/source_id；缺失身份
    使用显式占位名。本函数不创建目录。
    FXT uses obsid/module; others use obsid/detector/source_id. Missing identity
    uses placeholder names. Return a path without creating directories.
    """
    obsid = bundle.obsid or "unknown_obsid"
    if instrument_name.upper() == "FXT":
        return root / obsid / (bundle.module or "FXT")
    return root / obsid / (bundle.detector or bundle.module or instrument_name) / (bundle.source_id or "source")


def _stage_ancillary_file(
    directory: Path,
    source: Path,
    *,
    name: str,
) -> Path:
    """在准备目录链接或复制辅助文件 / Stage one ancillary link or copy.

    同名目标已指向 source 时复用；否则移除旧目标再建立符号链接，链接
    失败则 copy2。directory 必须已存在。返回 staged 路径并修改磁盘。
    Reuse a same-source target, otherwise replace it with a symlink or copy2
    fallback. The directory must already exist. Return the staged path and
    modify disk.
    """
    source = source.resolve()
    staged = directory / name
    if staged.exists() or staged.is_symlink():
        try:
            if staged.resolve() == source.resolve() or staged.samefile(source):
                return staged
        except (OSError, RuntimeError):
            # A broken or looping old symlink is stale and must be replaced.
            pass
        staged.unlink()
    try:
        staged.symlink_to(source)
    except OSError:
        shutil.copy2(source, staged)
    return staged


def _stage_ancillary_files(
    directory: Path,
    *,
    background: Path | None,
    arf: Path | None,
    response: Path,
) -> dict[str, Path]:
    """Stage each supplied ancillary file next to the grouped PHA."""
    inputs = {"BACKFILE": background, "ANCRFILE": arf, "RESPFILE": response}
    files = {key: path for key, path in inputs.items() if path is not None}
    names = {path.name: path.resolve() for path in files.values()}
    if any(names[path.name] != path.resolve() for path in files.values()):
        raise ValueError("Distinct ancillary files share a basename")
    return {
        key: _stage_ancillary_file(directory, path, name=path.name)
        for key, path in files.items()
    }


def _validate_grouped_header_links(grouped_pha: Path, staged_files: dict[str, Path]) -> None:
    """检查分组谱辅助文件链接 / Verify grouped PHA ancillary header links.

    打开 SPECTRUM 扩展，检查各目标是文件且头值等于 staged.name。
    成功返回 None；扩展缺失/头值不符抛 ValueError，目标缺失抛
    FileNotFoundError。不校验响应内容或科学适用性。
    Read SPECTRUM and require existing targets plus matching basenames.
    Return None on success; missing extension/wrong values raise ValueError,
    absent files raise FileNotFoundError. No calibration/content validation.
    """
    from astropy.io import fits

    with fits.open(grouped_pha) as hdus:
        try:
            header = hdus["SPECTRUM"].header
        except KeyError as exc:
            raise ValueError("grouped PHA has no SPECTRUM extension") from exc
        for keyword in ("BACKFILE", "ANCRFILE", "RESPFILE"):
            staged = staged_files.get(keyword)
            expected = staged.name if staged is not None else "NONE"
            if staged is not None and not staged.is_file():
                raise FileNotFoundError(f"Staged {keyword} target does not exist: {staged}")
            actual = header.get(keyword)
            if str(actual).strip() != expected:
                raise ValueError(f"SPECTRUM {keyword}={actual!r}; expected {expected!r}")


def _fit_response_kind(path: Path, *, has_arf: bool) -> str:
    from jinwu.io import guess_ogip_kind

    kind = guess_ogip_kind(path)
    if kind == "rsp2":
        raise ValueError("Select a single response from the time-dependent RSP2 before fitting")
    if kind not in {"rmf", "rsp"}:
        raise ValueError(f"Expected an OGIP response at {path}, got {kind!r}")
    if kind == "rsp" and has_arf:
        raise ValueError("The RSP already includes effective area; omit the separate ARF")
    return kind


def _grouping_settings(
    bundle: SpectrumBundle,
    instrument_name: str,
    config: InstrumentConfig | None,
    *,
    group_min: int | None,
    group_channel_range: tuple[int, int] | Literal["fit"] | None,
    fit_band: tuple[float | None, float | None] | None,
) -> SpectrumConfig:
    """Resolve scan defaults and fit overrides before touching a PHA."""
    if config is not None:
        policy = config.spectrum_for_detector(bundle.detector)
    elif bundle.spectrum_config is not None:
        policy = bundle.spectrum_config
    elif group_min is not None and fit_band is not None and None not in fit_band:
        # An explicitly calibrated detector may have no zero-argument preset.
        factory = _instrument_class(instrument_name)
        policy = factory.default_spectrum if factory else SpectrumConfig()
    else:
        policy = instrument(instrument_name).spectrum_for_detector(bundle.detector)

    lo, hi = policy.fit_energy_range_keV or (None, None)
    if fit_band is not None:
        lo = lo if fit_band[0] is None else fit_band[0]
        hi = hi if fit_band[1] is None else fit_band[1]
    if lo is None or hi is None:
        raise ValueError(f"{instrument_name} requires a calibrated fit band")
    return replace(
        policy, fit_energy_range_keV=(lo, hi),
        group_min_counts=policy.group_min_counts if group_min is None else group_min,
        group_target_bins=policy.group_target_bins if group_min is None else None,
        group_channel_range=policy.group_channel_range if group_channel_range is None else group_channel_range,
    )


def _prepared_from_bundle(
    bundle: SpectrumBundle,
    *,
    instrument_name: str,
    policy: SpectrumConfig,
    outdir: Path,
    overwrite: bool,
    timeout: float | None,
) -> PreparedSpectrum:
    """Group a single PHA using the already resolved instrument settings."""
    source = bundle.source_pha.path if bundle.source_pha else None
    background = bundle.background_pha.path if bundle.background_pha else None
    arf = bundle.arf.path if bundle.arf else None
    rmf = bundle.rmf.path if bundle.rmf else None
    rsp = bundle.rsp.path if bundle.rsp else None
    response = rsp or rmf
    group_channel_range = policy.group_channel_range
    resolved_group_min = policy.group_min_counts
    diagnostics = list(bundle.diagnostics)
    prepared = PreparedSpectrum(
        instrument=instrument_name,
        obsid=bundle.obsid,
        module=bundle.module,
        detector=bundle.detector,
        source_id=bundle.source_id,
        source_pha=source,
        grouped_pha=None,
        background_pha=background,
        arf=arf,
        rmf=response,
        rsp=rsp,
        group_min=resolved_group_min,
        group_target_bins=policy.group_target_bins if group_channel_range is not None else None,
        manual_channel_range=group_channel_range if isinstance(group_channel_range, tuple) else None,
        energy_range_keV=policy.fit_energy_range_keV,
        diagnostics=diagnostics,
    )

    if getattr(bundle, "rsp2", None) is not None:
        diagnostics.append("select a single response for the source GTI before grouping an RSP2 spectrum")
        prepared.status = "partial"
        return prepared

    if not bundle.ready or source is None or response is None or (
        rsp is None and (arf is None or background is None)
    ):
        diagnostics.append("spectrum bundle is not ready for grouping")
        prepared.status = "partial"
        return prepared

    if rsp is not None and rmf is not None:
        diagnostics.append("A full RSP must be the sole response")
        prepared.status = "failed"
        return prepared
    directory = _group_directory(outdir, bundle, instrument_name=instrument_name)
    return _group_selected_pha(prepared, policy, directory, overwrite=overwrite, timeout=timeout)


def _group_selected_pha(prepared, policy, grouped_dir, *, overwrite, timeout):
    """Write a fresh grouped product from the native source and associated files."""
    from astropy.io import fits
    import numpy as np
    from jinwu.io import read_arf, read_pha, read_rmf, read_rsp
    from jinwu.ogip.validation import check_response_compatibility

    source, background = prepared.source_pha, prepared.background_pha
    response, arf, rsp = prepared.rmf, prepared.arf, prepared.rsp
    diagnostics = prepared.diagnostics
    group_channel_range = policy.group_channel_range
    resolved_group_min = policy.group_min_counts
    target = prepared.group_target_bins
    try:
        response_kind = _fit_response_kind(response, has_arf=arf is not None)
        if group_channel_range is not None:
            with fits.open(response, memmap=False) as hdus:
                ebounds = hdus["EBOUNDS"]
                selected = channel_mask_for_band(ebounds, prepared.energy_range_keV, rule=policy.channel_rule)
                prepared.channel_rule = policy.channel_rule
                grid = ebounds.data["CHANNEL"]
                if group_channel_range != "fit":
                    lo, hi = group_channel_range
                    selected &= (grid >= lo) & (grid <= hi)
                channels = grid[selected]
                if not len(channels):
                    raise ValueError("No selected channels inside the requested fit band")
                with fits.open(source, memmap=False) as pha:
                    if not np.array_equal(pha["SPECTRUM"].data["CHANNEL"], grid):
                        raise ValueError("PHA CHANNEL grid does not match response EBOUNDS")
                group_channel_range = (int(channels[0]), int(channels[-1]))
        prepared.group_channel_range = group_channel_range
        if rsp is not None and response_kind != "rsp":
            raise ValueError("A full RSP must supply effective area and be the sole response")
        if background is None:
            header = fits.getheader(source, "SPECTRUM")
            if str(header.get("BACKFILE", "NONE")).strip().upper() not in {"", "NONE", "NULL"}:
                raise ValueError("Supply the associated background file explicitly")
        elif rsp is not None and not np.array_equal(read_pha(source).channels, read_pha(background).channels):
            raise ValueError("Source/background channels do not match for the full RSP")
    except (OSError, KeyError, ValueError) as exc:
        diagnostics.append(f"cannot prepare grouped response: {exc}")
        prepared.status = "failed"
        return prepared

    tag = f"auto{target[0]}-{target[1]}" if target else f"g{resolved_group_min}"
    grouped_pha = grouped_dir / f"grouped_{tag}.pha"
    if grouped_pha.exists() and not overwrite:
        raise FileExistsError(f"Prepared grouped PHA already exists: {grouped_pha}")
    grouped_dir.mkdir(parents=True, exist_ok=True)
    staged_files = _stage_ancillary_files(
        grouped_dir, background=background, arf=arf, response=response,
    )
    result = ftgrouppha(
        infile=source,
        outfile=grouped_pha,
        min_counts=resolved_group_min,
        target_bins=target,
        channel_range=group_channel_range,
        rmf=staged_files["RESPFILE"],
        arf=staged_files.get("ANCRFILE", Path("NONE")),
        bkg=staged_files.get("BACKFILE", Path("NONE")),
        clobber=overwrite,
        timeout=timeout if timeout is not None else 60,
    )
    prepared.grouped_pha = grouped_pha
    if not bool(result.get("success")):
        diagnostics.append(f"ftgrouppha failed for {source.name}: {result.get('error') or result.get('message')}")
        prepared.status = "failed"
        return prepared

    if target is not None:
        prepared.group_min = int(result["group_min"])
        prepared.grouped_bins = int(result["groups"])
        if not target[0] <= prepared.grouped_bins <= target[1]:
            diagnostics.append(f"Closest attainable bin count {prepared.grouped_bins} outside target {target}")
    output = Path(str(result.get("outfile", grouped_pha))).expanduser().resolve()
    prepared.grouped_pha = output
    try:
        _validate_grouped_header_links(output, staged_files)
    except Exception as exc:
        diagnostics.append(f"failed to validate grouped PHA ancillary links: {exc}")
        prepared.status = "partial"

    try:
        read_response = read_rsp if response_kind == "rsp" else read_rmf
        compatibility = check_response_compatibility(
            read_pha(output), read_response(staged_files["RESPFILE"]),
            arf=read_arf(staged_files["ANCRFILE"]) if arf is not None else None,
        )
        diagnostics.extend(
            f"response compatibility {message.level.lower()} [{message.code}]: {message.message}"
            for message in compatibility.messages
        )
        if not compatibility.ok:
            prepared.status = "failed"
        elif any(
            message.level == "WARN" or message.code == "COMPAT_NOT_CHECKED"
            for message in compatibility.messages
        ):
            prepared.status = "partial"
    except Exception as exc:
        diagnostics.append(f"failed to check grouped PHA and response compatibility: {exc}")
        prepared.status = "partial"
    return prepared


def regroup_for_fit(spectra, fit_ranges, output: Path) -> list[PreparedSpectrum]:
    """Rebuild JinWu band-limited groups if a fit changes the requested keV band.

    Preserve manual PI bounds, never regroup a previously grouped PHA and
    leave externally supplied native grouping and full-grid legacy mode alone.
    """
    result = []
    for spectrum in spectra:
        band = fit_ranges[_prepared_spectrum_key(spectrum)]
        if (getattr(spectrum, "group_channel_range", None) is None or spectrum.channel_rule is None
                or band == tuple(spectrum.energy_range_keV)):
            result.append(spectrum)
            continue
        if spectrum.source_pha is None or Path(spectrum.source_pha).resolve() == Path(spectrum.grouped_pha).resolve():
            raise ValueError("Changing the energy band requires the original ungrouped source PHA")
        policy = SpectrumConfig(
            group_min_counts=spectrum.group_min, group_target_bins=spectrum.group_target_bins,
            group_channel_range=spectrum.manual_channel_range or "fit",
            fit_energy_range_keV=band, channel_rule=spectrum.channel_rule,
        )
        fresh = replace(spectrum, energy_range_keV=band, grouped_pha=None, grouped_bins=None, diagnostics=[])
        directory = Path(mkdtemp(prefix="regrouped-", dir=output))
        _group_selected_pha(fresh, policy, directory, overwrite=False, timeout=60)
        if not fresh.ready:
            raise ValueError(f"Cannot regroup {spectrum.source_pha}: {fresh.diagnostics}")
        result.append(fresh)
    return result


def prepare_spectra(
    data: Catalog | Manifest,
    *,
    config: InstrumentConfig | None = None,
    outdir: str | Path | None = None,
    group_min: int | None = None,
    group_channel_range: tuple[int, int] | Literal["fit"] | None = None,
    fit_energy_range_keV: tuple[float | None, float | None] | None = None,
    energy_ranges: Mapping[str, tuple[float, float]] | None = None,
    overwrite: bool = False,
) -> PreparedCatalog:
    """准备已扫描的能谱供拟合 / Group scanned spectra into prepared inputs.

    Parameters
    ----------
    data : Catalog or Manifest
        scan 得到的产品清单，响应可为 RMF+ARF 或已选定的单窗口 RSP。
        Scanned catalog or manifest with RMF+ARF or selected single RSP per bundle.
    config : InstrumentConfig or None
        当前运行的仪器配置。显式分组和拟合能段参数优先。缺省按仪器名取默认配置。
        Active instrument configuration. Explicit grouping and fit-band options win.
        If omitted, use each bundle's frozen scan settings, then its instrument preset.
    outdir : str or Path or None
        独立输出目录；默认扫描根目录的同级 <name>_jinwu_fit。
        Output root; defaults to sibling <scan-root-name>_jinwu_fit.
    group_min : int or None
        显式指定每组最低计数时关闭动态分组。None 使用仪器配置。
        Fixed minimum overriding adaptive grouping. None follows the instrument preset.
    group_channel_range : tuple of int, "fit" or None
        限定分组的原生道范围，包含两端。None uses the instrument policy.
        "fit" applies the instrument's EBOUNDS channel rule before grouping.
        A numeric pair specifies inclusive native channels. To group the full
        grid, set the instrument's spectrum.group_channel_range to None.
    fit_energy_range_keV : tuple of float or None
        记录供下游拟合使用的能段。None 使用仪器配置。
        Resolve the fit range before grouping. None limits use the instrument defaults.
    energy_ranges : mapping or None
        Per-spectrum fit bands in keV, keyed as in fit_prepared. May not be
        combined with fit_energy_range_keV.
    overwrite : bool
        默认 False，已有分组谱会报 FileExistsError；True 允许工具覆盖。
        Default False rejects existing grouped PHA; True permits tool overwrite.

    Returns
    -------
    PreparedCatalog
        包含单谱、同观测 FXTA/B 联合谱及诊断。全部单谱 ready 且非空才
        总体 ready；存在 failed 则 failed；其余 partial。检查逐谱状态。
        Single/joint spectra and diagnostics. Overall ready requires nonempty,
        all-ready spectra; any failed gives failed, otherwise partial. Inspect
        individual statuses. This function writes products but does not fit them.
    """
    if fit_energy_range_keV is not None and energy_ranges:
        raise ValueError("energy_ranges cannot be combined with global fit_energy_range_keV")
    if fit_energy_range_keV is not None and len(fit_energy_range_keV) != 2:
        raise ValueError("fit_energy_range_keV must contain two limits")
    target_root = Path(outdir).expanduser().resolve() if outdir is not None else _default_outdir(data)
    catalog = data if isinstance(data, Catalog) else Catalog(data.root, [data])
    joint_bundles = catalog.joint_bundles
    by_bundle: dict[int, PreparedSpectrum] = {}
    spectra: list[PreparedSpectrum] = []
    warnings = list(catalog.warnings)
    diagnostics: list[str] = []

    # Validate all overrides before writing products, including overwrite=True.
    pending = set(energy_ranges or ())
    requests = []
    for manifest in catalog.manifests:
        warnings.extend(manifest.warnings)
        diagnostics.extend(manifest.diagnostics)
        for bundle in manifest.bundles:
            name = bundle.source_pha.instrument if bundle.source_pha else manifest.instrument
            band = fit_energy_range_keV
            if energy_ranges:
                key = _prepared_spectrum_key(bundle, instrument_name=name)
                if key in energy_ranges:
                    if key not in pending:
                        raise ValueError(f"Ambiguous prepared energy range key: {key}")
                    pending.remove(key)
                    band = _validate_energy_band(energy_ranges[key])
            policy = _grouping_settings(
                bundle, name, config, group_min=group_min,
                group_channel_range=group_channel_range, fit_band=band,
            )
            requests.append((bundle, name, policy))
    if pending:
        raise ValueError(f"Unknown prepared energy range keys: {sorted(pending)}")
    names = {name for _, name, _ in requests}
    if len(names) > 1 and (config is not None or isinstance(group_channel_range, (list, tuple))):
        raise ValueError("For mixed instruments, set config and native channel limits separately at scan time")
    if config is not None and names:
        name, = names
        preset = _instrument_class(name)
        if (preset and not isinstance(config, preset) and name != config.name
                and name.casefold() != (config.scanner or "").casefold()):
            raise ValueError(f"{config.name} configuration does not match {name} spectra")

    for bundle, name, policy in requests:
        spectrum = _prepared_from_bundle(
            bundle, instrument_name=name, policy=policy, outdir=target_root, overwrite=overwrite,
            timeout=config.execution.command_timeout_s if config is not None else None,
        )
        spectra.append(spectrum)
        by_bundle[id(bundle)] = spectrum

    joint_spectra = []
    for joint in joint_bundles:
        members = tuple(by_bundle[id(bundle)] for bundle in joint.bundles)
        if all(member.ready for member in members):
            joint_spectra.append(PreparedJointSpectrum(members, joint.obsid, joint.modules))

    if not spectra:
        diagnostics.append("no spectrum bundles found in scanned data")
    diagnostics.extend(
        diagnostic
        for spectrum in spectra
        for diagnostic in spectrum.diagnostics
        if diagnostic not in diagnostics
    )
    status = "ready" if spectra and all(spectrum.ready for spectrum in spectra) else "partial"
    if any(spectrum.status == "failed" for spectrum in spectra):
        status = "failed"
    return PreparedCatalog(
        root=target_root,
        spectra=spectra,
        joint_spectra=joint_spectra,
        warnings=warnings,
        diagnostics=diagnostics,
        status=status,
    )


def _ogip_type1(path: Path, row: int | None):
    """Copy one spectrum, retaining double precision and native grouping flags."""
    import numpy as np
    from astropy.io import fits

    with fits.open(path) as hdus:
        original = hdus["SPECTRUM"]
        data = original.data
        channels = data["CHANNEL"]
        is_type2 = (
            original.header.get("HDUCLAS4", "").upper() == "TYPE:II"
            or "SPEC_NUM" in original.columns.names
            or (len(channels) and np.ndim(channels[0]) != 0)
        )
        if is_type2:
            if not isinstance(row, Integral) or isinstance(row, bool) or not 1 <= row <= len(data):
                raise ValueError(f"Explicit 1-based spectrum row required for {path}")
            selected = data[int(row) - 1]
            selected_channels = np.atleast_1d(selected["CHANNEL"])
            columns = []
            for name in ("CHANNEL", "COUNTS", "RATE", "STAT_ERR", "SYS_ERR", "QUALITY", "GROUPING", "AREASCAL", "BACKSCAL"):
                if name not in original.columns.names:
                    continue
                values = np.asarray(selected[name])
                if values.ndim == 0 and name in {"SYS_ERR", "QUALITY", "GROUPING", "AREASCAL", "BACKSCAL"}:
                    continue
                values = np.atleast_1d(values)
                if values.shape != selected_channels.shape:
                    raise ValueError(f"Invalid {name} vector in {path}")
                fmt = "J" if name in {"CHANNEL", "QUALITY", "GROUPING"} else "D"
                columns.append(fits.Column(name=name, format=fmt, unit=original.columns[name].unit, array=values))
            spectrum = fits.BinTableHDU.from_columns(columns, name="SPECTRUM")
            # Non-structural metadata belongs to the selected spectrum.
            for key, value in original.header.items():
                if key and key not in spectrum.header and not key.startswith(
                    ("TFORM", "TTYPE", "TUNIT", "TDIM", "TLMIN", "TLMAX", "TSCAL", "TZERO", "TNULL", "TDISP",
                     "CHECKSUM", "DATASUM", "THEAP")
                ):
                    spectrum.header[key] = value
            for key in ("EXPOSURE", "BACKSCAL", "AREASCAL", "RESPFILE", "ANCRFILE", "BACKFILE", "POISSERR",
                        "TIME", "TIMEDEL", "QUALITY", "GROUPING", "SYS_ERR", "CORRFILE", "CORRSCAL"):
                if key in original.columns.names and np.ndim(selected[key]) == 0:
                    spectrum.header[key] = selected[key].item() if isinstance(selected[key], np.generic) else selected[key]
        else:
            if row is not None:
                raise ValueError(f"A row selector is only valid for type-II spectra: {path}")
            spectrum = original.copy()
        header = spectrum.header
        header["HDUCLASS"], header["HDUCLAS1"] = "OGIP", "SPECTRUM"
        header["HDUCLAS4"], header["HDUVERS"] = "TYPE:I", "1.2.1"
        if not len(spectrum.data) or ("COUNTS" in spectrum.columns.names) == ("RATE" in spectrum.columns.names):
            raise ValueError(f"Expected nonempty COUNTS or RATE spectrum in {path}")
        header["HDUCLAS3"] = "COUNT" if "COUNTS" in spectrum.columns.names else "RATE"
        header["DETCHANS"] = int(original.header.get("DETCHANS", len(spectrum.data)))
        original_channel_index = original.columns.names.index("CHANNEL") + 1
        channel_index = spectrum.columns.names.index("CHANNEL") + 1
        for limit, channel in (("TLMIN", spectrum.data["CHANNEL"].min()), ("TLMAX", spectrum.data["CHANNEL"].max())):
            header[f"{limit}{channel_index}"] = int(original.header.get(f"{limit}{original_channel_index}", channel))
        for key in ("EXPOSURE", "BACKSCAL", "AREASCAL"):
            default = 1.0 if key != "EXPOSURE" else np.nan
            if key in spectrum.columns.names:
                values = spectrum.data[key]
            else:
                values = header.get(key, hdus[0].header.get(key, default))
                header[key] = values
            if np.any(~np.isfinite(values)) or np.any(np.asarray(values) <= 0):
                raise ValueError(f"Invalid {key} in {path}")
        copies = [hdus[0].copy(), spectrum]
        for hdu in hdus[1:]:
            if hdu.name == "SPECTRUM":
                continue
            if isinstance(hdu, fits.BinTableHDU) and hdu.data is not None:
                # Resolve variable-length fields before copying their FITS heap.
                for column in hdu.columns:
                    if column.format.format in {"P", "Q"}:
                        _ = hdu.data[column.name]
            copies.append(hdu.copy())
        return fits.HDUList(copies)


def _exclude_channels(spectra, requested):
    """Require exact detector labels and preserve native bad-channel evidence."""
    import numpy as np
    from jinwu.ogip.channels import _quality, _set_quality

    channels = spectra[0]["SPECTRUM"].data["CHANNEL"]
    labels = list(requested)
    if any(not isinstance(i, Integral) or isinstance(i, bool) for i in labels):
        raise ValueError("exclude_channels requires integer CHANNEL labels")
    if len(set(labels)) != len(labels) or not np.all(np.isin(labels, channels)):
        raise ValueError("Excluded CHANNEL labels must be unique and present in the PHA")
    mask = np.isin(channels, labels)
    source = spectra[0]["SPECTRUM"]
    if "GROUPING" in source.columns.names:
        continued = source.data["GROUPING"][1:] == -1
        if np.any(continued & (mask[1:] != mask[:-1])):
            raise ValueError("Exclude whole PHA groups or prepare an ungrouped spectrum")
    notes = []
    for i in labels:
        reason = requested[i] if isinstance(requested, Mapping) else "explicit selection"
        if not isinstance(reason, str) or not reason.strip():
            raise ValueError("Provide a nonempty exclusion reason for each CHANNEL")
        notes.append(f"Excluded CHANNEL {i} ({' '.join(reason.split())})")
    already_bad = mask.copy()
    good = ~mask
    for hdus in spectra:
        quality = _quality(hdus["SPECTRUM"])
        already_bad &= quality > 0
        good &= quality == 0
        quality[mask & (quality == 0)] = 5
        hdu = _set_quality(hdus, quality)
        for note in notes:
            hdu.header.add_history("JinWu " + note.encode("ascii", "backslashreplace").decode())
    if not good.any():
        raise ValueError("No good channels remain after exclusions")
    return channels[already_bad], notes


def spectrum(
    source: str | Path, *, band, outdir: str | Path,
    response: str | Path | None = None, background: str | Path | None = None,
    arf: str | Path | None = None, instrument: str | None = None, **options,
) -> PreparedSpectrum:
    """从本地 PHA 准备能谱副本，供 ``jw.scan`` 或 ``jw.fit_spectrum`` 重复使用。

    Parameters
    ----------
    source : str or Path
        源谱路径。Type II 文件要另给从 1 开始的 ``source_row``。
    band : pair of energies
        观测者系能段的下、上界。裸数按 keV 解释，也可传能量 Quantity。
    outdir : str or Path
        用于存放副本的新目录或空目录。保留原始文件和已有分组。
    response, background, arf : str or Path, optional
        显式路径优先。未传入时只跟随源谱头 RESPFILE、BACKFILE、ANCRFILE
        指定的同目录文件名。跨目录请提供实际路径。全响应已含有效面积时无需另给 ARF。
    instrument : str, optional
        仪器名，默认从源谱读取。源谱缺少该信息时显式传入。
    **options
        传给 ``prepare_ogip_spectrum``，包括 ``background_row``、``channel_rule``
        和 ``exclude_channels``。这里只准备输入，不重新分组或拟合。

    Returns
    -------
    PreparedSpectrum
        检查 ``ready``、``diagnostics``、``energy_range_keV`` 和配套文件路径。
        ``ready`` 只反映准备状态，仍需核对观测、提取区域和响应是否匹配。

    Examples
    --------
    源谱已关联同目录响应和背景时，可用以下调用。请按观测修改能段和路径。

    .. code-block:: python

        import jinwu as jw

        spec = jw.spectrum("source.pha", band=(0.5, 4), outdir="prepared")
        print(spec.ready, spec.diagnostics)
    """
    import astropy.units as u
    from jinwu.utils._units import _values

    return prepare_ogip_spectrum(
        source, outdir=outdir, energy_range=_values(band, u.keV, "band") * u.keV,
        response=response, background=background, arf=arf, instrument=instrument,
        use_header=True, **options,
    )


def _local_links(source, header, *, response, background, arf):
    """Use exact local links from the selected spectrum, never directory guesses."""
    notes = []

    def companion(path, keyword, argument):
        value = str(header.get(keyword) or "").strip()
        if path is not None or not value or value.upper() == "NONE":
            return path
        name = Path(value)
        if name.parent == Path(".") and name.name not in ("", ".."):
            local = (source.parent / name).resolve()
            if local.parent == source.parent and local.is_file():
                notes.append(f"{keyword} from source spectrum: {local.name}")
                return local
        raise ValueError(
            f"{source.name}: {keyword}={value!r} is not a local companion file. "
            f"Supply {argument}= explicitly"
        )

    return (companion(response, "RESPFILE", "response"),
            companion(background, "BACKFILE", "background"),
            companion(arf, "ANCRFILE", "arf"), notes)


def prepare_ogip_spectrum(
    source: str | Path, *, outdir: str | Path, instrument: str | None,
    response: str | Path | None, energy_range, background: str | Path | None = None,
    arf: str | Path | None = None, source_row: int | None = None,
    background_row: int | None = None, source_poisson: bool | None = None,
    background_poisson: bool | None = None, obsid: str | None = None,
    detector: str | None = None, source_id: str | None = None,
    spectrum_key: str | None = None,
    channel_rule: ChannelRule | None = None,
    exclude_channels: Sequence[int] | Mapping[int, str] = (),
    use_header: bool = False,
) -> PreparedSpectrum:
    """Prepare existing OGIP products, including one explicitly selected type-II row.

    ``energy_range`` is a two-element Quantity convertible to keV. ``source_row``
    and ``background_row`` are 1-based for type-II files and None for type-I.
    Explicit response/background/ARF paths override header associations.
    Optionally pass detector CHANNEL labels or a label-to-reason mapping in
    exclude_channels. Only whole groups may be excluded. The copies mark
    newly excluded good channels with QUALITY=5 and record HISTORY. A PHA
    energy-edge mismatch is tolerated only for explicitly excluded labels
    already flagged bad by all inputs, or the existing bad zero-width bins.
    Supply either a single RSP with effective area, or an RMF with an optional
    separate ARF. Select a single response from a time-dependent RSP before fitting.
    An existing background association may not silently be discarded: supply its
    file explicitly or opt into local file associations with use_header=True.
    In that mode, omitted paths and instrument metadata come from the selected
    spectrum. No regrouping, fitting, or count correction is performed.
    Original counts, errors, exposure, channel numbers and grouping are retained;
    type-II vectors are written as type-I doubles (the generic PHA writer uses
    single precision). ``outdir`` must be new or empty. Source and background
    Poisson flags may be explicitly supplied when an upstream producer omits
    them, but count data are checked before accepting ``True``.
    Set ``spectrum_key`` when observation and detector metadata would identify
    more than one spectrum with the same key. ``channel_rule`` selects entire
    existing groups after ignoring bad channels. None uses XSPEC's energy cut.
    """
    import astropy.units as u
    import numpy as np
    from jinwu.io import read_arf, read_pha, read_rmf, read_rsp
    from jinwu.ogip.validation import check_response_compatibility

    if channel_rule not in (None, *CHANNEL_RULES):
        raise ValueError("channel_rule must be 'contained', 'overlap' or None")
    if not isinstance(energy_range, u.Quantity):
        raise TypeError("energy_range must be a Quantity")
    band = np.asarray(energy_range.to_value(u.keV))
    if band.shape != (2,) or not np.all(np.isfinite(band)) or not 0 < band[0] < band[1]:
        raise ValueError("energy_range must contain positive increasing limits")
    source = Path(source).expanduser().resolve(strict=True)
    output = Path(outdir).expanduser().resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Use a new or empty prepared directory: {output}")
    spectra = [_ogip_type1(source, source_row)]
    header = spectra[0]["SPECTRUM"].header
    links = []
    if use_header:
        response, background, arf, links = _local_links(
            source, header, response=response, background=background, arf=arf,
        )
        if instrument is None:
            instrument = str(header.get("INSTRUME") or "").strip()
        if obsid is None:
            obsid = str(header.get("OBS_ID") or "").strip() or None
        if detector is None:
            detector = str(header.get("DETNAM") or "").strip() or None
    if response is None:
        raise ValueError(f"{source.name}: missing response. Supply response= explicitly")
    if not instrument or not instrument.strip():
        raise ValueError(f"{source.name}: missing instrument. Supply instrument= explicitly")
    response = Path(response).expanduser().resolve(strict=True)
    background = Path(background).expanduser().resolve(strict=True) if background is not None else None
    arf = Path(arf).expanduser().resolve(strict=True) if arf is not None else None
    response_kind = _fit_response_kind(response, has_arf=arf is not None)
    if background is None and (background_row is not None or background_poisson is not None):
        raise ValueError("Background metadata requires a background file")
    if background is not None:
        if use_header and background.samefile(source) and source_row == background_row:
            raise ValueError("The source spectrum cannot be its own background. Check BACKFILE or background=")
        spectra.append(_ogip_type1(background, background_row))
    association = str(header.get("BACKFILE", "")).strip().lower()
    if background is None and association not in {"", "none"}:
        raise ValueError("Supply the associated background file explicitly")
    for hdus, poisson in zip(spectra, (source_poisson, background_poisson)):
        hdu = hdus["SPECTRUM"]
        correction = str(hdu.header.get("CORRFILE", "NONE")).strip().lower()
        if correction not in {"", "none"}:
            raise ValueError("Preparing a spectrum with a correction file is unsupported")
        hdu.header["CORRFILE"] = "NONE"
        hdu.header.setdefault("CORRSCAL", 0.0)
        if poisson is not None:
            hdu.header["POISSERR"] = bool(poisson)
        if "POISSERR" not in hdu.header:
            raise ValueError("POISSERR is missing; explicitly specify the source/background count convention")
        column = "COUNTS" if "COUNTS" in hdu.columns.names else "RATE"
        counts = np.asarray(hdu.data[column], dtype=float)
        if not np.all(np.isfinite(counts)):
            raise ValueError("Nonfinite spectrum data")
        if hdu.header["POISSERR"]:
            raw = counts if column == "COUNTS" else counts * hdu.header["EXPOSURE"]
            if np.any(raw < 0) or not np.allclose(raw, np.rint(raw), rtol=0, atol=1e-5):
                raise ValueError("Poisson spectrum must contain nonnegative integer counts")
        else:
            if "STAT_ERR" not in hdu.columns.names:
                raise ValueError("Non-Poisson spectrum requires STAT_ERR")
            error = np.asarray(hdu.data["STAT_ERR"])
            if np.any(~np.isfinite(error)) or np.any(error < 0):
                raise ValueError("Invalid STAT_ERR")
    if len(spectra) == 2 and not np.array_equal(spectra[0]["SPECTRUM"].data["CHANNEL"], spectra[1]["SPECTRUM"].data["CHANNEL"]):
        raise ValueError("Source/background channels do not match")
    already_bad, notes = (), []
    if len(exclude_channels):
        already_bad, notes = _exclude_channels(spectra, exclude_channels)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".ogip-", dir=output.parent) as temporary:
        staging = Path(temporary)
        for name, original in (("response.rsp", response), ("effective_area.arf", arf)):
            if original is not None:
                shutil.copy2(original, staging / name)
        for index, hdus in enumerate(spectra):
            header = hdus["SPECTRUM"].header
            header["BACKFILE"] = "background.pha" if index == 0 and background is not None else "NONE"
            header["RESPFILE"] = "response.rsp"
            header["ANCRFILE"] = "effective_area.arf" if arf is not None else "NONE"
            hdus.writeto(staging / ("source.pha" if index == 0 else "background.pha"), checksum=True)
            hdus.close()
        read_response = read_rsp if response_kind == "rsp" else read_rmf
        rmf = read_response(staging / "response.rsp")
        pha = read_pha(staging / "source.pha")
        compatibility = check_response_compatibility(
            pha, rmf,
            arf=read_arf(staging / "effective_area.arf") if arf is not None else None,
        )
        if not compatibility.ok:
            raise ValueError(f"Incompatible response: {compatibility.errors()}")
        if (rmf.channel is None or pha.det_chans != rmf.det_chans
                or len(rmf.channel) != rmf.det_chans or np.any(np.diff(rmf.channel) != 1)
                or np.any(np.diff(pha.channels) <= 0) or not np.all(np.isin(pha.channels, rmf.channel))):
            raise ValueError("Response EBOUNDS and spectrum channel definitions do not match")
        if (np.any(~np.isfinite(rmf.e_min)) or np.any(~np.isfinite(rmf.e_max))
                or np.any(rmf.e_min < 0) or np.any(rmf.e_max < rmf.e_min)):
            raise ValueError("Invalid response EBOUNDS energy limits")
        ignored = pha.channels[pha.quality > 0] if pha.quality is not None else ()
        if len(exclude_channels):
            ignored = np.setdiff1d(ignored, list(exclude_channels))
        inputs = (pha, read_pha(staging / "background.pha")) if background is not None else (pha,)
        for spectrum in inputs:
            if spectrum.det_chans != rmf.det_chans:
                raise ValueError("Response EBOUNDS and spectrum DETCHANS do not match")
            if spectrum.ebounds is None:
                continue
            channels, lower, upper = spectrum.ebounds
            indices = channels - rmf.channel[0]
            # GECAM pads excluded overflow channels with zero-width PHA bins.
            compare = ~((lower == upper) & np.isin(channels, ignored))
            # Some already-bad overflow channels have finite placeholder
            # bounds in the PHA. Never waive a mismatch on a usable channel.
            compare &= ~np.isin(channels, already_bad)
            if (np.any(indices < 0) or np.any(indices >= len(rmf.channel)) or np.any(np.diff(channels) <= 0)
                    or not np.all(np.isin(spectrum.channels, channels))
                    or not np.allclose(lower[compare], rmf.e_min[indices[compare]], rtol=1e-6, atol=1e-8)
                    or not np.allclose(upper[compare], rmf.e_max[indices[compare]], rtol=1e-6, atol=1e-8)):
                raise ValueError(f"Response EBOUNDS do not match {spectrum.path.name}")
        staging.rename(output)
    return PreparedSpectrum(
        instrument=instrument, obsid=obsid, module=None, detector=detector, source_id=source_id,
        source_pha=source, grouped_pha=output / "source.pha",
        background_pha=output / "background.pha" if background is not None else None,
        arf=output / "effective_area.arf" if arf is not None else None,
        rmf=output / "response.rsp", group_min=0, energy_range_keV=tuple(map(float, band)),
        diagnostics=["Existing grouping preserved; no regrouping",
                     f"Selected source row: {source_row}; background row: {background_row}", *links, *notes],
        spectrum_key=spectrum_key, channel_rule=channel_rule,
        rsp=output / "response.rsp" if response_kind == "rsp" else None,
    )
