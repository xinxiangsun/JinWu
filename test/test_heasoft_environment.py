"""Initialization regressions without requiring a HEASoft installation."""

import os
from pathlib import Path
import sys
import zipfile

import pytest

from jinwu.core.heasoft import HeasoftEnvManager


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
