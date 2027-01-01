"""Regression checks for the local and tagged-release validation entry points."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import tomllib

from packaging.requirements import Requirement
from packaging.specifiers import SpecifierSet
import pytest
import yaml


ROOT = Path(__file__).resolve().parents[1]
PACKAGES = (
    "jinwu",
    "jinwu-ep",
    "jinwu-swift",
    "jinwu-fermi",
    "jinwu-gw",
    "jinwu-gecam",
    "jinwu-coordination",
    "jinwurs",
)
RECIPES = (
    "recipe/meta.yaml",
    "packages/jinwurs/conda-recipe/meta.yaml",
)


def _make_dry_run(target: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["make", "-n", target],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    )


def test_make_check_includes_swift_contract_tests():
    result = _make_dry_run("check")
    assert "packages/jinwu-swift/tests" in result.stdout


def test_make_release_stages_jinwurs_conda_recipe():
    lines = _make_dry_run("release").stdout.splitlines()
    start = next(index for index, line in enumerate(lines) if line.startswith("git add "))
    command: list[str] = []
    for line in lines[start:]:
        command.append(line)
        if not line.endswith("\\"):
            break
    assert "packages/jinwurs/conda-recipe/meta.yaml" in " ".join(command)


def _workflow_step_script(name: str, workflow: str = "publish.yml") -> str:
    lines = (ROOT / ".github/workflows" / workflow).read_text(encoding="utf-8").splitlines()
    marker = f"      - name: {name}"
    start = lines.index(marker) + 2
    script: list[str] = []
    for line in lines[start:]:
        if line.startswith("          "):
            script.append(line[10:])
        elif not line.strip():
            script.append("")
        else:
            break
    return "\n".join(script)


@pytest.mark.parametrize("workflow", ["ci.yml", "publish.yml"])
def test_public_checkout_gate_allows_only_the_documented_notebook(tmp_path, workflow):
    example = Path("docs/examples/epta_duty.ipynb")
    notebook = json.loads((ROOT / example).read_text(encoding="utf-8"))
    assert all(not cell["outputs"] and cell["execution_count"] is None
               for cell in notebook["cells"] if cell["cell_type"] == "code")
    (tmp_path / example.parent).mkdir(parents=True)
    (tmp_path / example).touch()
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    subprocess.run(["git", "add", "--", str(example)], cwd=tmp_path, check=True)
    gate = ["bash", "-c", _workflow_step_script("Check public checkout excludes private research files", workflow)]
    subprocess.run(gate, cwd=tmp_path, check=True)

    private = example.with_name("private.ipynb")
    (tmp_path / private).touch()
    subprocess.run(["git", "add", "--", str(private)], cwd=tmp_path, check=True)
    assert subprocess.run(gate, cwd=tmp_path, capture_output=True).returncode == 1


def test_publish_wheel_gate_includes_swift_contract_tests():
    script = _workflow_step_script("Run offline gate tests against installed wheels")
    assert "packages/jinwu-swift/tests" in script


def test_only_core_owns_the_root_and_plugins_stay_optional():
    packages = ROOT / "packages"
    owners = [p.name for p in packages.glob("jinwu*") if (p / "src/jinwu/__init__.py").is_file()]
    assert owners == ["jinwu"]
    core = tomllib.loads((packages / "jinwu/pyproject.toml").read_text())["project"]
    required = {Requirement(dep).name for dep in core["dependencies"]}
    assert required.isdisjoint(PACKAGES)


def test_readthedocs_installs_local_dependencies_before_their_consumers():
    config = yaml.safe_load((ROOT / ".readthedocs.yaml").read_text())
    installed = set()
    for step in config["python"]["install"]:
        if "path" not in step:
            continue
        project = tomllib.loads((ROOT / step["path"] / "pyproject.toml").read_text())["project"]
        local = {Requirement(dep).name for dep in project["dependencies"]} & set(PACKAGES)
        assert local <= installed, (project["name"], local - installed)
        installed.add(project["name"])
    assert installed == set(PACKAGES) - {"jinwurs"}


def test_gw_requires_ligo_skymap_and_shared_sky_dependencies():
    core = tomllib.loads((ROOT / "packages/jinwu/pyproject.toml").read_text())["project"]
    project = tomllib.loads((ROOT / "packages/jinwu-gw/pyproject.toml").read_text())["project"]
    deps = {r.name: r for r in map(Requirement, project["dependencies"])}
    # Rattler indexes the conda-forge distribution using the dotted spelling.
    assert "2.5.4" in deps["ligo.skymap"].specifier
    assert "2.5.3" not in deps["ligo.skymap"].specifier
    assert deps["numpy"].specifier == SpecifierSet(">=2")
    assert deps["jinwu"].extras == {"sky"}
    extras = project["optional-dependencies"]
    assert Requirement(extras["svom"][0]).extras == {"svom"}
    assert Requirement(extras["ep"][0]).extras == {"archive"}
    sky = core["optional-dependencies"]["sky"]
    assert {"astropy-healpix", "mocpy", "networkx", "healpy"} <= {Requirement(s).name for s in sky}
    for key in ("jinwu", "jinwu-fermi"):
        assert "0.5.7" not in deps[key].specifier
    assert "0.5.7" not in Requirement(core["optional-dependencies"]["gw"][0]).specifier


def test_conda_extra_keeps_the_all_plugins_without_native_rust():
    project = tomllib.loads((ROOT / "packages/jinwu/pyproject.toml").read_text())["project"]
    extras = project["optional-dependencies"]
    assert Requirement(extras["all"][0]).extras == {"conda", "rust"}
    assert Requirement(extras["conda"][0]).extras == {
        "docs", "ep", "fermi", "gw", "gecam", "coordination", "skymap", "crossmatch", "cluster", "bxa",
        "optical",
    }
    assert [Requirement(dep) for dep in extras["optical"]] == [Requirement("dust_extinction>=1.3")]


def test_fermi_allows_the_gdt_pair_for_scipy_1_16_1():
    project = tomllib.loads((ROOT / "packages/jinwu-fermi/pyproject.toml").read_text())["project"]
    deps = {r.name: r.specifier for r in map(Requirement, project["dependencies"])}
    assert "2.1.0" in deps["astro-gdt"]
    assert "2.1.1" in deps["astro-gdt-fermi"]
    assert "2.2.2" not in deps["astro-gdt"] and "2.2.3" in deps["astro-gdt"]
    assert "2.2.2" in deps["astro-gdt-fermi"]
    # Earlier releases lack ContinuousFinder and TriggerFinder.
    assert "2.1.0" not in deps["astro-gdt-fermi"]


def test_ep_release_rejects_core_without_daily_fit_api():
    core = tomllib.loads((ROOT / "packages/jinwu/pyproject.toml").read_text())["project"]
    ep = tomllib.loads((ROOT / "packages/jinwu-ep/pyproject.toml").read_text())["project"]
    ep_requirements = [Requirement(dependency) for dependency in ep["dependencies"]]
    client = next(r.specifier for r in ep_requirements if r.name == "eptatools")
    assert "0.4.0" in client and "0.5.0" in client
    core_requirement = next(requirement for requirement in ep_requirements if requirement.name == "jinwu")
    ep_requirement = Requirement(core["optional-dependencies"]["ep"][0])

    assert core["version"] == ep["version"]
    assert core["version"] in core_requirement.specifier
    assert ep["version"] in ep_requirement.specifier
    assert "0.3.6" not in core_requirement.specifier
    assert "0.3.6" not in ep_requirement.specifier
    assert "0.3.8" not in core_requirement.specifier  # FXT passes read_matrix to read_rmf.
    # The DR11 catalog module and its EPTA caller were introduced together.
    assert "0.5.5" not in core_requirement.specifier
    assert "0.5.5" not in ep_requirement.specifier
    # Astropy 5 returns lists for WCS grids, which EP 0.5.6 cannot index.
    assert "0.5.6" not in ep_requirement.specifier


@pytest.mark.parametrize("extra", ["ep", "fermi", "gbm", "gw", "coordination"])
def test_plotting_plugins_require_the_reporting_and_panel_layout_api(extra):
    core = tomllib.loads((ROOT / "packages/jinwu/pyproject.toml").read_text())["project"]
    plugin_req = Requirement(core["optional-dependencies"][extra][0])
    path = ROOT / "packages" / plugin_req.name / "pyproject.toml"
    plugin = tomllib.loads(path.read_text())["project"]
    core_req = next(r for r in map(Requirement, plugin["dependencies"]) if r.name == "jinwu")
    for version, requirement in ((core["version"], core_req), (plugin["version"], plugin_req)):
        assert version in requirement.specifier
        assert "0.5.4" not in requirement.specifier


def _release_fixture(root: Path, version: str) -> None:
    for package in PACKAGES:
        path = root / "packages" / package / "pyproject.toml"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(f'[project]\nversion = "{version}"\n', encoding="utf-8")
    cargo = root / "packages/jinwurs/Cargo.toml"
    cargo.write_text(f'[package]\nversion = "{version}"\n', encoding="utf-8")
    for recipe in RECIPES:
        path = root / recipe
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            '{% set version = "' + version + '" %}\n'
            "package:\n"
            f'  version: "{version}"\n',
            encoding="utf-8",
        )


def _run_release_check(root: Path, version: str) -> subprocess.CompletedProcess[str]:
    environment = dict(os.environ)
    environment["GITHUB_REF"] = f"refs/tags/v{version}"
    return subprocess.run(
        ["bash", "-c", _workflow_step_script("Require a release tag matching every package version")],
        cwd=root,
        env=environment,
        capture_output=True,
        text=True,
    )


def test_publish_release_check_accepts_matching_conda_recipes(tmp_path):
    version = "9.8.7"
    _release_fixture(tmp_path, version)
    result = _run_release_check(tmp_path, version)
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize("recipe", RECIPES)
def test_publish_release_check_rejects_stale_conda_recipe(tmp_path, recipe):
    version = "9.8.7"
    _release_fixture(tmp_path, version)
    path = tmp_path / recipe
    path.write_text(path.read_text(encoding="utf-8").replace(
        f'version: "{version}"', 'version: "9.8.6"', 1
    ), encoding="utf-8")

    result = _run_release_check(tmp_path, version)

    assert result.returncode != 0
    assert recipe in result.stdout + result.stderr
