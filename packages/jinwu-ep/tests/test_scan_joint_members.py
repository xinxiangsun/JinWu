from dataclasses import replace

import pytest

from jinwu.core import spectrum_prep
from jinwu.core.instruments import Catalog, DataFile, Manifest, SpectrumBundle


@pytest.mark.parametrize("selected_ready", [True, False])
def test_preparation_follows_the_scanned_fxt_pair(tmp_path, monkeypatch, selected_ready):
    def bundle(name, module, instrument="FXT"):
        source = DataFile(tmp_path / name, "source_pha", "local", "EP", instrument)
        return SpectrumBundle(source, None, None, None, module, "obs1")

    b = bundle("b", "FXTB")
    first = bundle("first-a", "FXTA")
    selected = bundle("selected-a", "FXTA")
    partial = replace(first, status="partial")
    foreign = bundle("wxt-a", "FXTA", "WXT")
    catalog = Catalog(tmp_path, [
        Manifest(tmp_path, "EP", "FXT", "explicit", bundles=[b, first, selected, partial]),
        Manifest(tmp_path, "EP", "WXT", "explicit", bundles=[foreign]),
    ])
    joint, = catalog.joint_bundles
    assert joint.bundles == (selected, b)

    def prepare(item, **kwargs):
        status = "failed" if item is selected and not selected_ready else item.status
        return spectrum_prep.PreparedSpectrum(
            kwargs["instrument_name"], item.obsid, item.module, None, None,
            item.source_pha.path, None, None, None, None, 1, (0.3, 10.0), status=status,
        )

    monkeypatch.setattr(spectrum_prep, "_prepared_from_bundle", prepare)
    prepared = spectrum_prep.prepare_spectra(catalog, outdir=tmp_path)
    assert len(prepared.spectra) == 5
    if selected_ready:
        group, = prepared.joint_spectra
        assert group.spectra == (prepared.spectra[2], prepared.spectra[0])
    else:
        assert prepared.joint_spectra == []
