"""Distinguish GBM archive data from fitted Type I spectral products."""

from dataclasses import replace

from astropy.io import fits
import pytest

from jinwu.fermi.layout import GBMScanner
from jinwu.instruments import instrument, register_scanner, scan
from jinwu.instruments.base import _SCANNERS


def _write(path, hdu, *, detector="n9", identity=True, start=1000.0, stop=1010.0):
    primary = fits.PrimaryHDU()
    if identity:
        primary.header.update(TELESCOP="GLAST", INSTRUME="GBM", DETNAM=detector)
    primary.header.update(TSTART=start, TSTOP=stop)
    fits.HDUList([primary, hdu]).writeto(path)
    return path


def _spectrum(path, *, identity=True, columns=None, **header):
    if columns is None:
        columns = [
            fits.Column(name="CHANNEL", format="I", array=[1, 2]),
            fits.Column(name="COUNTS", format="J", array=[5, 9]),
        ]
    hdu = fits.BinTableHDU.from_columns(columns, name="SPECTRUM")
    hdu.header.update(header)
    return _write(path, hdu, identity=identity)


def _response(path, *, windows=1, detector="n9"):
    ebounds = fits.BinTableHDU.from_columns([
        fits.Column(name="CHANNEL", format="I", array=[1, 2]),
        fits.Column(name="E_MIN", format="E", array=[20.0, 40.0]),
        fits.Column(name="E_MAX", format="E", array=[40.0, 80.0]),
    ], name="EBOUNDS")
    prim = fits.PrimaryHDU()
    prim.header.update(TELESCOP="FERMI", INSTRUME="GBM", DETNAM=detector, TSTART=999.0, TSTOP=1011.0)
    matrices = [fits.BinTableHDU.from_columns([
        fits.Column(name="MATRIX", format="2E", array=[[0.5, 0.9]]),
    ], name="SPECRESP MATRIX") for _ in range(windows)]
    fits.HDUList([prim, ebounds, *matrices]).writeto(path)
    return path


@pytest.fixture(autouse=True)
def _scanner(monkeypatch):
    monkeypatch.setitem(_SCANNERS, "gbm", GBMScanner)
    assert register_scanner(GBMScanner) is GBMScanner


def test_shared_position_history_preserves_archive_roles_and_detector_filter(tmp_path):
    poshist = _write(tmp_path / "glg_poshist_all_260109_v00.fit", fits.ImageHDU(name="GLAST POS HIST"),
                     detector="ALL")
    link_parent = tmp_path / "mirror"
    link_parent.mkdir()
    (link_parent / poshist.name).symlink_to(poshist)
    (link_parent / "glg_tte_n9_260109_23z_v00.fit").symlink_to(
        _write(tmp_path / "glg_tte_n9_260109_23z_v00.fit", fits.ImageHDU(name="EVENTS"))
    )
    _spectrum(tmp_path / "glg_cspec_n9_260109_v00.pha")
    _write(tmp_path / "glg_tte_nb_260109_23z_v00.fit", fits.ImageHDU(name="EVENTS"), detector="nb")
    catalog = scan(tmp_path, config=instrument("GBMContinuous", detector="n9"))
    manifest, = catalog.manifests
    assert {(file.role, file.detector) for file in manifest.files} == {
        ("tte", "n9"), ("cspec", "n9"), ("poshist", None),
    }
    assert len(manifest.files) == 3
    assert len(manifest.by_role("poshist")) == 1


def test_prepared_spectrum_uses_reference_and_matrix_count_over_extension(tmp_path):
    source = _spectrum(tmp_path / "gbm_n9_source.pha", identity=False,
                       BACKFILE="gbm_n9_background.bak", RESPFILE="preferred.rsp")
    background = _spectrum(tmp_path / "gbm_n9_background.bak", HDUCLAS2="BKG")
    preferred = _response(tmp_path / "preferred.rsp", windows=2)
    _response(tmp_path / "gbm_n9_response.rsp")
    _spectrum(tmp_path / "glg_cspec_n9_260109_v00.pha", HDUCLAS4="TYPEII")

    catalog = scan(tmp_path, config=instrument("GBMSpectra"))
    bundle, = catalog.bundles
    assert bundle.ready and bundle.source_pha.path == source
    assert bundle.background_pha.path == background
    assert bundle.rsp is None and bundle.rsp2.path == preferred
    assert len(catalog.manifests[0].by_role("source_pha")) == 1


def test_prepared_source_needs_corroboration_and_does_not_guess_response(tmp_path):
    _spectrum(tmp_path / "gbm_n9_source.pha", identity=False)
    manifest = GBMScanner.for_config(instrument("GBMSpectra")).scan(tmp_path)
    assert not manifest.bundles
    assert any("compatible GBM companion" in item for item in manifest.diagnostics)
    _spectrum(tmp_path / "gbm_n9_background.bak", HDUCLAS2="BKG")
    _response(tmp_path / "gbm_n9_response.rsp", windows=1)
    _response(tmp_path / "gbm_n9_response.rsp2", windows=2)
    bundle, = scan(tmp_path, mode="gbm-spectra").bundles
    assert not bundle.ready
    assert any("ambiguous RESPFILE" in item for item in bundle.diagnostics)


def test_prepared_windows_do_not_share_backgrounds_or_use_conflicting_detector(tmp_path):
    good = tmp_path / "first"
    missing = tmp_path / "second"
    good.mkdir()
    missing.mkdir()
    for root in (good, missing):
        _spectrum(root / "gbm_n9_source.pha")
        _response(root / "gbm_n9_response.rsp", detector="n9" if root == good else "nb")
    _spectrum(good / "gbm_n9_background.bak", HDUCLAS2="BKG")
    manifest, = scan(tmp_path, config=instrument("GBMSpectra")).manifests
    first, second = manifest.bundles
    assert first.ready and first.source_pha.path.parent == good
    assert not second.ready and second.background_pha is None and second.rsp is None
    assert any("detector=" in item for item in manifest.diagnostics)


def test_custom_finished_spectrum_rule_checks_type_ii_even_with_pha_suffix(tmp_path):
    _spectrum(tmp_path / "n9.pha", HDUCLAS4="TYPE:II")
    cfg = instrument("GBMSpectra")
    cfg.scan_rules = replace(cfg.scan_rules, products=(("source_pha", r"(?P<detector>n9)\.pha"),))
    manifest, = scan(tmp_path, config=cfg).manifests
    assert not manifest.bundles
    assert any("Type I PHA" in item for item in manifest.diagnostics)
