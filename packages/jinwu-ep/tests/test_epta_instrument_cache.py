from dataclasses import replace
from pathlib import Path

from jinwu.ep.epta.cache import run_fxt_epochs
from jinwu.ep.fxt import FXTInput, FXTPipeline, FXTResult
from jinwu.ep import fit_cache
from jinwu.spectral.spectrum_prep import PreparedSpectrum
from jinwu.utils.provenance import write_json


def _spectrum(tmp_path, obsid, module):
    source = tmp_path / f"{obsid}-{module}.pha"
    source.write_text(f"{obsid}-{module}")
    return PreparedSpectrum("FXT", obsid, module, None, None, source, source, None, None, None,
                            1, (0.3, 10.0))


def test_epoch_cache_reuses_other_observations_and_invalidates_added_module(tmp_path, monkeypatch):
    root = tmp_path / "input"
    root.mkdir()
    first = "00000000001"
    second = "00000000002"
    spectra = [_spectrum(root, first, "FXTA"), _spectrum(root, second, "FXTA"), _spectrum(root, first, "FXTB")]
    calls = []

    def standard(self, **kwargs):
        directory = self.input.resolved_output_root()
        spec = list(self.input.spectra)
        obsid, = self.input.obsids
        calls.append(("standard", obsid, [item.module for item in spec]))
        report = directory / "fxt_products.json"
        epoch = {"obsid": obsid, "segment": "epoch", "status": "completed", "spectra": spec}
        result = FXTResult(directory, "completed", epoch_results=[epoch], products={"report": str(report)})
        write_json(report, {"result": result})
        return result

    def fit(self, *, standard, **kwargs):
        directory = self.input.resolved_output_root()
        obsid, = self.input.obsids
        epoch = dict(standard.epoch_results[0])
        calls.append(("fit", obsid, self.input.redshift))
        epoch.pop("spectra")
        report = directory / "fxt_result.json"
        result = FXTResult(directory, "completed", epoch_results=[epoch], products={"report": str(report)})
        write_json(report, {"result": result})
        return result

    monkeypatch.setattr(FXTPipeline, "standard_products", standard)
    monkeypatch.setattr(FXTPipeline, "run", fit)
    source = FXTInput(target_id="transient", root=root, output_root=tmp_path / "v1",
                      ra_deg=1, dec_deg=2, spectra=(spectra[0],))

    def update(name, selected, redshift=0.0):
        data = replace(source, output_root=tmp_path / name, spectra=tuple(selected), redshift=redshift)
        result = run_fxt_epochs(FXTPipeline(data, galactic_nh_1e22=0.2), tmp_path / ".cache")
        assert result.status == "completed"

    update("v1", spectra[:1])
    old_fit = (tmp_path/".cache"/"fxt"/first/"analysis"/"fxt_result.json").read_bytes()
    assert calls == [("standard", first, ["FXTA"]), ("fit", first, 0.0)]
    calls.clear()
    update("v2", spectra[:2])
    assert calls == [("standard", second, ["FXTA"]), ("fit", second, 0.0)]
    calls.clear()
    update("v3", spectra)
    assert calls == [("standard", first, ["FXTA", "FXTB"]), ("fit", first, 0.0)]
    calls.clear()
    update("v4", spectra, redshift=1.5)
    assert calls == [("fit", first, 1.5), ("fit", second, 1.5)]
    assert (tmp_path/".cache"/"fxt"/first/"analysis"/"fxt_result.json").read_bytes() == old_fit


def test_candidate_cache_normalizes_only_inactive_redshift(tmp_path, monkeypatch):
    prepared = _spectrum(tmp_path, "00000000001", "FXTA")
    calls = []

    def fit(_, *, outdir, model_name, redshift, **kwargs):
        calls.append((model_name, redshift))
        report = Path(outdir) / "fit.json"
        write_json(report, {"statistics": {"value": 1}})
        return {"fit_products": {"result_json": str(report)}}

    monkeypatch.setattr(fit_cache, "fit_prepared", fit)
    fitter = fit_cache.candidate_fitter(tmp_path / "cache")
    for z in (0.0, 1.0):
        name = "tbabs*cflux*powerlaw"
        first = fitter(prepared, outdir=tmp_path / str(z), model_name=name, redshift=z, intrinsic_nh_mode="free")
        assert first["fit_products"]["result_json"] == str(tmp_path / str(z) / "fit.json")
        fitter(prepared, outdir=tmp_path / str(z), model_name="tbabs*ztbabs*cflux*powerlaw",
               redshift=z, intrinsic_nh_mode="free")
    assert calls == [("tbabs*cflux*powerlaw", 0.0), ("tbabs*ztbabs*cflux*powerlaw", 0.0),
                     ("tbabs*ztbabs*cflux*powerlaw", 1.0)]
