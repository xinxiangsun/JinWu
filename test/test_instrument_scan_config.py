"""Registration-driven instrument scans with real FITS header structure."""

from dataclasses import asdict, replace
from pathlib import Path

from astropy.io import fits
import pytest

from jinwu.instruments import (
    Catalog, DataFile, Manifest, ScanRules, SpectrumBundle, register_instrument, scan,
)
from jinwu.instruments import base, config
from jinwu.instruments.config import InstrumentConfig


@pytest.fixture
def instrument_config(monkeypatch):
    configs = config._INSTRUMENT_REGISTRY.copy()
    modes = config._SCAN_MODE_CONFIGS.copy()
    for module in (base, config):
        monkeypatch.setattr(module, "_INSTRUMENT_REGISTRY", configs)
        monkeypatch.setattr(module, "_SCAN_MODE_CONFIGS", modes)

    @register_instrument
    class FixtureInstrument(InstrumentConfig):
        default_scan_rules = ScanRules(
            "fixture-layout",
            (("TELESCOP", "TEST"), ("INSTRUME", "CAM"), ("DATAMODE", "POINTING")),
            products=(
                ("source_pha", r"(?P<detector>D[12])_source\.pha"),
                ("background_pha", r"(?P<detector>D[12])_background\.pha"),
                ("rsp", r"(?P<detector>D[12])\.rsp"),
            ),
        )

        def __init__(self, detector=None):
            super().__init__("CAM", "TEST", (1.0, 10.0), detector=detector, response_type="rsp")

    return FixtureInstrument


def _fits_product(
    path: Path, hdu: str = "SPECTRUM", *, telescope="TEST", instrument="CAM",
    detector="D1", datamode="POINTING", **cards,
):
    extension = fits.BinTableHDU(name=hdu)
    extension.header.update(TELESCOP=telescope, INSTRUME=instrument, OBS_ID="01234",
                            DETNAM=detector, DATAMODE=datamode, **cards)
    fits.HDUList([fits.PrimaryHDU(), extension]).writeto(path)


def _sample(root: Path, detector: str):
    root.mkdir(parents=True, exist_ok=True)
    _fits_product(root / f"{detector}_source.pha", detector=detector,
                  RESPFILE=f"{detector}.rsp", BACKFILE=f"{detector}_background.pha")
    _fits_product(root / f"{detector}_background.pha", detector=detector)
    _fits_product(root / f"{detector}.rsp", "MATRIX", detector=detector)


def test_register_config_once_for_all_scan_entry_points(tmp_path, instrument_config):
    _sample(tmp_path, "D1")
    _sample(tmp_path, "D2")
    for catalog in (
        scan(tmp_path), scan(tmp_path, mode="fixture-layout"),
        scan(tmp_path, instrument="FixtureInstrument"), scan(tmp_path, config=instrument_config()),
    ):
        manifest, = catalog.manifests
        assert manifest.scan_mode == "fixture-layout"
        assert manifest.obsid == "01234"
        assert [bundle.detector for bundle in manifest.bundles] == ["D1", "D2"]
        assert all(bundle.ready and bundle.rsp and not bundle.rmf for bundle in catalog.bundles)
        assert all(bundle.spectrum_config.fit_energy_range_keV == (1.0, 10.0) for bundle in catalog.bundles)

    pinned = scan(tmp_path, mode="fixture-layout", config=instrument_config(detector="D2"))
    bundle, = pinned.bundles
    assert bundle.source_pha.path.name == "D2_source.pha"
    assert bundle.rsp.path.name == "D2.rsp"
    assert len(scan(tmp_path, mode="fixture-layout").bundles) == 2
    with pytest.raises(ValueError, match="Conflicting scan mode"):
        scan(tmp_path, mode="wxt", config=instrument_config())


def test_scanned_spectral_settings_are_local_to_each_bundle(tmp_path, instrument_config):
    from jinwu.spectral.spectrum_prep import prepare_spectra

    _sample(tmp_path, "D1")
    cfg = instrument_config()
    cfg.spectrum = replace(cfg.spectrum, group_channel_range="fit", channel_rule="overlap")
    first = scan(tmp_path, config=cfg)
    cfg.spectrum = replace(cfg.spectrum, channel_rule="contained")
    assert first.bundles[0].spectrum_config.channel_rule == "overlap"

    source = DataFile(tmp_path / "other.pha", "source_pha", "test", "EP", "WXT")
    bundle = SpectrumBundle(source, None, None, None, None, "02")
    first.manifests.append(Manifest(tmp_path, "EP", "WXT", "test", bundles=[bundle]))
    out = tmp_path / "prepared"
    with pytest.raises(ValueError, match="mixed instruments"):
        prepare_spectra(first, config=cfg, outdir=out)
    with pytest.raises(ValueError, match="Unknown prepared energy range keys"):
        prepare_spectra(first, outdir=out, energy_ranges={"typo": (0.5, 4)})
    assert not out.exists()

    # Partial inputs exercise policy resolution without running ftgrouppha.
    first.bundles[0].status = "partial"
    prepared = prepare_spectra(first, outdir=out, energy_ranges={"02:WXT": (0.6, 3.9)})
    assert [s.energy_range_keV for s in prepared.spectra] == [(1.0, 10.0), (0.6, 3.9)]


def test_auto_scan_requires_science_identity_and_groups_child_layouts(tmp_path, instrument_config):
    calibration = tmp_path / "calibration"
    calibration.mkdir()
    _fits_product(calibration / "D1.rsp", "MATRIX")
    with pytest.raises(ValueError, match="No supported data"):
        scan(calibration)
    _sample(tmp_path / "observations" / "obs1", "D1")
    _sample(tmp_path / "observations" / "obs2", "D2")
    catalog = scan(tmp_path)
    assert [item.root.name for item in catalog.manifests] == ["obs1", "obs2"]


def test_conflicting_fits_header_and_ambiguous_auto_scan(tmp_path, instrument_config):
    _sample(tmp_path, "D1")
    _fits_product(tmp_path / "wxt.evt", "EVENTS", telescope="EP", instrument="WXT")
    with pytest.raises(ValueError, match="conflicting FITS scan modes.*fixture-layout, wxt"):
        scan(tmp_path)
    with pytest.raises(ValueError, match="wxt.evt.*conflicts.*INSTRUME='WXT'"):
        scan(tmp_path, mode="fixture-layout")


def test_missing_fits_identity_can_use_explicit_rules(tmp_path, instrument_config):
    _fits_product(tmp_path / "D1_source.pha", datamode="")
    _fits_product(tmp_path / "D1.rsp", "MATRIX", detector="D1")
    with pytest.raises(ValueError, match="No supported data"):
        scan(tmp_path)
    explicit = scan(tmp_path, mode="fixture-layout")
    assert explicit.manifests[0].scan_identification == "explicit_mode"
    assert explicit.bundles[0].ready



def test_auto_mode_uses_registered_relative_path_patterns(tmp_path, instrument_config):
    @register_instrument
    class NestedInstrument(instrument_config):
        default_scan_rules = replace(
            instrument_config.default_scan_rules, mode="nested-fixture",
            products=tuple((role, f"products/{pattern}")
                           for role, pattern in instrument_config.default_scan_rules.products),
        )

    _sample(tmp_path / "products", "D1")
    catalog = scan(tmp_path)
    manifest, = catalog.manifests
    assert manifest.root == tmp_path
    assert manifest.scan_identification == "fits_header"
    assert manifest.bundles[0].ready


def test_catalog_source_label_is_a_local_product_label(tmp_path):
    shared = DataFile(tmp_path / "response.rmf", "rmf", "test", "EP", "WXT")
    source = DataFile(tmp_path / "s1.pha", "source_pha", "test", "EP", "WXT", source_id="s1")
    other = replace(source, path=tmp_path / "s2.pha", source_id="s2")
    primary = SpectrumBundle(source, None, None, shared, None, "01234", source_id="s1")
    secondary = replace(primary, source_pha=other, source_id="s2")
    manifest = Manifest(tmp_path, "EP", "WXT", "test", files=[shared, source, other],
                        bundles=[primary, secondary])
    catalog = Catalog(tmp_path, [manifest])

    assert source.source_label == primary.source_label == "s1"
    for product in (source, primary):
        fields = asdict(product)
        assert fields["source_id"] == "s1"
        assert "source_label" not in fields
        assert "source_label=" in repr(product)
    assert ">source_label<" in manifest._repr_html_()

    selected = catalog.select_source(source_label="s1")
    assert selected == catalog.select_source("s1") == catalog.select_source(source_id="s1")
    assert selected.manifests[0].files == [shared, source]
    assert selected.bundles == [primary] and catalog.bundles == [primary, secondary]
    assert manifest.by_source(source_label="s1") == manifest.by_source(source_id="s1") == [source]

    with pytest.raises(ValueError, match="different labels"):
        catalog.select_source(source_label="s1", source_id="s2")
    with pytest.raises(TypeError, match="source_label"):
        catalog.select_source()
    with pytest.raises(ValueError, match="no spectrum source"):
        catalog.select_source(source_label="S1")


def test_gbm_spectra_preset_separates_analysis_mode_from_fits_identity(tmp_path):
    from jinwu.instruments import instrument
    from jinwu.spectral.spectrum_prep import prepare_spectra

    cfg = instrument("GBMSpectra")
    assert cfg.pipeline == "fermi.gbm.spectra"
    assert cfg.scanner == "gbm"
    assert instrument("GBM").spectrum_for_detector("b1").fit_energy_range_keV == (200.0, 40000.0)
    assert cfg.spectrum_for_detector("b1").fit_energy_range_keV == cfg.gbm_analysis.bgo_band_keV
    assert cfg.spectrum_for_detector("na").fit_energy_range_keV == cfg.gbm_analysis.nai_band_keV
    assert base._named_scan("gbm-spectra")[0] == cfg.scan_rules.mode == "gbm-spectra"
    assert "gbm-spectra" not in config._SCAN_MODE_CONFIGS

    pha = DataFile(tmp_path / "source.pha", "source_pha", "test", "Fermi", "GBM")
    bak = DataFile(tmp_path / "background.bak", "background_pha", "test", "Fermi", "GBM")
    rsp2 = DataFile(tmp_path / "response.rsp2", "rsp2", "test", "Fermi", "GBM")
    bundle = SpectrumBundle(pha, bak, None, None, None, None, rsp2=rsp2)
    manifest = Manifest(tmp_path, "Fermi", "GBM", "gbm-spectra", bundles=[bundle])
    result = prepare_spectra(manifest, config=cfg, outdir=tmp_path / "prepared")
    assert result.spectra[0].status == "partial"
    assert any("select a single response" in item for item in result.diagnostics)
    assert not (tmp_path / "prepared").exists()
    with pytest.raises(ValueError, match="does not match GBM"):
        prepare_spectra(manifest, config=instrument("WXT"), outdir=tmp_path / "prepared")
