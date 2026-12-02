from dataclasses import replace

import pytest

from jinwu.core.config import FXT
from jinwu.ep.fxt import FXTInput, FXTPipeline


@pytest.mark.parametrize(
    ("configured_band", "explicit_band", "expected_band"),
    [
        ((0.3, 10.0), None, (0.3, 10.0)),
        ((0.3, 10.0), (0.7, 8.0), (0.7, 8.0)),
        (None, None, (0.4, 9.0)),
    ],
)
def test_fxt_fit_band_precedence(tmp_path, configured_band, explicit_band, expected_band):
    config = FXT(energy_range_keV=(0.4, 9.0))
    config.spectrum = replace(config.spectrum, fit_energy_range_keV=configured_band)
    data = FXTInput(target_id="test", root=tmp_path, ra_deg=10, dec_deg=20)

    pipeline = FXTPipeline(data, config=config, fit_energy_range=explicit_band)

    assert pipeline.fit_band == expected_band
    assert config.spectrum.fit_energy_range_keV == configured_band


def test_fxt_default_fit_band_is_owned_by_the_preset(tmp_path):
    data = FXTInput(target_id="test", root=tmp_path, ra_deg=10, dec_deg=20)
    pipeline = FXTPipeline(data)

    assert pipeline.config.energy_range_keV == (0.3, 10.0)
    assert pipeline.fit_band == pipeline.config.spectrum.fit_energy_range_keV == (0.5, 10.0)


def test_fxt_discovery_prepares_only_the_requested_observation(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from jinwu.core.instruments import Catalog, DataFile, Manifest, SpectrumBundle
    from jinwu.ep.fxt import pipeline as module

    obsids = ("01709322835", "01709322836")
    bundles = []
    for obsid in obsids:
        source = DataFile(tmp_path / f"{obsid}.pha", "source_pha", "test", "EP", "FXT",
                          obsid=obsid, module="FXTA", source_id="1")
        bundles.append(SpectrumBundle(source, None, None, None, "FXTA", obsid))
    catalog = Catalog(tmp_path, [Manifest(tmp_path, "EP", "FXT", "test", bundles=bundles)])
    monkeypatch.setattr(module, "scan", lambda *args, **kwargs: catalog)

    def prepare(inputs, **options):
        assert [bundle.obsid for bundle in inputs.bundles] == [obsids[0]]
        return SimpleNamespace(spectra=[SimpleNamespace(source_pha=bundles[0].source_pha.path, source_id=None)])

    monkeypatch.setattr(module, "prepare_spectra", prepare)
    data = FXTInput(target_id="test", root=tmp_path, ra_deg=10, dec_deg=20, obsids=obsids[:1])
    spectra, _ = FXTPipeline(data)._discover(tmp_path / "output", False)
    assert spectra[0].source_id == "1"
