from dataclasses import replace

import pytest

from jinwu.instruments.config import FXT
from jinwu.ep.fxt import FXTInput, FXTPipeline


@pytest.mark.parametrize(
    ("configured_band", "explicit_band", "expected_band"),
    [
        ((0.3, 10.0), None, (0.3, 10.0)),
        ((0.5, 10.0), None, (0.5, 10.0)),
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
    assert pipeline.fit_band == pipeline.config.spectrum.fit_energy_range_keV == (0.3, 10.0)


def test_fxt_discovery_prepares_only_the_requested_observation(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from jinwu.instruments import Catalog, DataFile, Manifest, SpectrumBundle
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


def test_automatic_fxt_segments_preserve_common_gti_gaps(tmp_path, monkeypatch):
    from astropy.io import fits
    from jinwu.ep.fxt import pipeline as module

    paths = []
    for index, (start, stop) in enumerate((([0, 20], [10, 30]), ([2, 21], [8, 25]))):
        gti = fits.BinTableHDU.from_columns([
            fits.Column(name="START", format="D", array=start),
            fits.Column(name="STOP", format="D", array=stop),
        ], name="GTI")
        path = tmp_path / f"region-{index}.fits"
        fits.HDUList([fits.PrimaryHDU(), fits.BinTableHDU(name="EVENTS"), gti]).writeto(path)
        paths.append(path)
    monkeypatch.setattr(module, "_time_offset", lambda header: 0.0)
    data = FXTInput(target_id="example", root=tmp_path, ra_deg=1, dec_deg=2,
                    response_compatible=True, segment_seconds=4.0)
    pipeline = FXTPipeline(data)
    monkeypatch.setattr(pipeline, "_region_events", lambda *args: (
        ("src", paths[0], None), ("bkg", paths[1], None),
    ))
    segments, common, _ = pipeline._automatic_intervals([None], [], 0.0)
    assert common == [(2, 8), (21, 25)]
    assert segments == [(2, 6), (6, 8), (21, 25)]
