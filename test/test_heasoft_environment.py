"""Initialization regressions without requiring a HEASoft installation."""

import os
from pathlib import Path
import sys
import zipfile

import pytest

from jinwu.integrations.heasoft import HeasoftEnvManager
from jinwu.integrations.commands import ensure_headas_env


@pytest.mark.skipif(os.name != "posix", reason="HEASoft POSIX PFILES paths")
def test_xselect_shortens_long_parameter_path_without_moving_parameters(tmp_path, monkeypatch):
    import subprocess
    from astropy.io import fits
    from jinwu.integrations.libxselect import extract_products_with_xselect

    local = tmp_path / ("stage" * 30)
    local.mkdir()
    event = tmp_path / "test.evt"
    fits.PrimaryHDU().writeto(event)
    env = {"PFILES": f"{local};/system1:/system2"}

    def run(args, *, cwd, env, input, **kwargs):
        user, system = env["PFILES"].split(";")
        assert system == "/system1:/system2"
        assert len(user) < len(str(local)) and Path(user).samefile(local)
        (Path(user) / "xselect.par").write_text("updated")
        filename = next(line.split()[-1] for line in input.splitlines() if line.startswith("save image"))
        fits.PrimaryHDU([[1, 2], [3, 4]]).writeto(cwd / filename)
        return subprocess.CompletedProcess(args, 0, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", run)
    extract_products_with_xselect(event, tmp_path, products="image", xselect_executable=sys.executable, env=env)
    assert env["PFILES"] == f"{local};/system1:/system2"
    assert (local / "xselect.par").read_text() == "updated"


def test_init_respects_headas_script_symlink_and_restores_process(tmp_path, monkeypatch):
    headas = tmp_path / "hea's install"
    build_dir = headas / "BUILD_DIR"
    build_dir.mkdir(parents=True)
    (headas / "lib" / "python").mkdir(parents=True)
    (build_dir / "headas-init.sh").write_text(
        'test -d "$HEADAS/lib/python" || return 7\n'
        'export PATH="$HEADAS/bin:$PATH"\n'
        'export PFILES="/user/par;$HEADAS/syspfiles"\n'
        'export JINWU_HEA_TEST="line one\nline two"\n'
        'echo "initializing"\n'
    )
    (headas / "headas-init.sh").symlink_to("BUILD_DIR/headas-init.sh")
    monkeypatch.setenv("HEADAS", str(headas))
    monkeypatch.delenv("PFILES", raising=False)
    before = dict(os.environ), sys.path[:]
    manager = HeasoftEnvManager()
    assert not manager.is_heasoft_initialized()

    try:
        manager.init_heasoft()
        assert manager.is_heasoft_initialized()
        assert os.environ["HEADAS"] == str(headas)
        assert os.environ["JINWU_HEA_TEST"] == "line one\nline two"
        assert sys.path[0] == str(headas / "lib" / "python")

        (build_dir / "headas-init.sh").write_text("return 7\n")
        initialized_env = dict(os.environ)
        assert HeasoftEnvManager.init_heasoft_in_notebook().is_heasoft_initialized()
        assert dict(os.environ) == initialized_env
        with pytest.raises(RuntimeError, match="初始化失败"):
            HeasoftEnvManager(headas).init_heasoft()
    finally:
        manager.reset_environment()
    assert (dict(os.environ), sys.path) == before


def test_init_reports_false_success_without_mutating_process(tmp_path, monkeypatch):
    init = tmp_path / "custom-init.sh"
    init.write_text('echo "setup failed" >&2\nreturn 0\n')
    monkeypatch.delenv("HEADAS", raising=False)
    monkeypatch.delenv("PFILES", raising=False)
    before = dict(os.environ), sys.path[:]
    with pytest.raises(RuntimeError, match="setup failed"):
        HeasoftEnvManager(init).init_heasoft()
    assert (dict(os.environ), sys.path) == before


def test_ensure_headas_env_can_rebind_runtime_paths_without_changing_default(tmp_path):
    headas = tmp_path / "conda" / "heasoft"
    (headas / "bin").mkdir(parents=True)
    (headas / "syspfiles").mkdir()
    inherited = {
        "PATH": "/usr/bin",
        "LHEASOFT": "/old/heasoft",
        "FTOOLS": "/old/heasoft",
        "PERL5LIB": "/old/heasoft/lib/perl",
        "PERLLIB": "/old/heasoft/lib/perl",
        "JINWU_TEST_UNRELATED": "preserved",
    }
    options = {
        "headas": headas,
        "env": inherited,
        "home": tmp_path / "home",
        "pfiles": tmp_path / "pfiles",
    }

    preserved = ensure_headas_env(**options)
    assert preserved["LHEASOFT"] == "/old/heasoft"
    assert preserved["PERL5LIB"] == "/old/heasoft/lib/perl"

    environment = ensure_headas_env(**options, override_runtime_paths=True)
    assert environment["LHEASOFT"] == str(headas.resolve())
    assert environment["FTOOLS"] == str(headas.resolve())
    assert environment["PERL5LIB"] == str((headas / "lib" / "perl").resolve())
    assert environment["PERLLIB"] == str((headas / "lib" / "perl").resolve())
    assert environment["JINWU_TEST_UNRELATED"] == "preserved"
    assert inherited["LHEASOFT"] == "/old/heasoft"


def test_xselect_mdb_stays_available_during_extraction(tmp_path, monkeypatch):
    from jinwu.ftools import xselect_mdb

    assert xselect_mdb.load_bundled_mdb()[('EP', 'FXT')]['ecol'] == 'PI'
    archive = tmp_path / "resources.zip"
    payload = b"EP:FXT:ecol PI\n"
    with zipfile.ZipFile(archive, "w") as bundle:
        bundle.writestr("xselect.mdb", payload)
    with zipfile.ZipFile(archive) as bundle:
        resource = zipfile.Path(bundle, "xselect.mdb")
        monkeypatch.setattr(xselect_mdb, "_bundled_mdb_resource", lambda: resource)
        with xselect_mdb.xselect_mdb_environment({"XSELECT_MDB": ""}) as env:
            path = Path(env["XSELECT_MDB"])
            assert path.read_bytes() == payload
        assert not path.exists()

    override = {"XSELECT_MDB": "/explicit/xselect.mdb"}
    with xselect_mdb.xselect_mdb_environment(override) as env:
        assert env == override
        assert env is not override


def test_bundled_mdb_reload_considers_content(tmp_path, monkeypatch):
    from jinwu.ftools import xselect_mdb

    path = tmp_path / "xselect.mdb"
    monkeypatch.setattr(xselect_mdb, "_bundled_mdb_resource", lambda: path)
    path.write_text("EP:FXT:ecol PI\n", encoding="utf-8")
    assert xselect_mdb.load_bundled_mdb()[('EP', 'FXT')]['ecol'] == 'PI'
    stamp = path.stat()
    path.write_text("EP:FXT:ecol PH\n", encoding="utf-8")
    os.utime(path, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))
    assert xselect_mdb.load_bundled_mdb()[('EP', 'FXT')]['ecol'] == 'PH'
