import importlib.util
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
SCRIPT = ROOT / "scripts" / "check_package_versions.py"
WORKFLOWS = ROOT / ".github" / "workflows"
# Built from fragments so that this file does not contain the legacy names it checks for.
LEGACY_RUNNER = "nose" + "tests"
LEGACY_WORKFLOW = "test" + ".yaml"

pytest.importorskip("tomllib")    # Python 3.11+
pytest.importorskip("packaging")
pytestmark = pytest.mark.skipif(
    not SCRIPT.is_file(), reason="needs the repository checkout (scripts/)")

from packaging.version import Version  # noqa: E402


def _load_script():
    """Import scripts/check_package_versions.py as a module"""
    spec = importlib.util.spec_from_file_location("check_package_versions", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_local_version_matches_package():
    """The version read from the source equals the imported one"""
    import CompStats
    module = _load_script()
    assert module.local_version() == CompStats.__version__


def test_next_versions():
    """Next patch and next minor"""
    module = _load_script()
    assert module.next_versions(Version("0.1.15")) == (Version("0.1.16"),
                                                       Version("0.2.0"))


def test_check_package_never_published(monkeypatch):
    """A package PyPI does not know always passes"""
    module = _load_script()
    monkeypatch.setattr(module, "pypi_latest_version", lambda package=None: None)
    assert module.check_package()[3] is True


def test_check_package_single_step(monkeypatch):
    """Next minor and next patch are accepted"""
    module = _load_script()
    monkeypatch.setattr(module, "local_version", lambda package_dir=None: "1.4.0")
    monkeypatch.setattr(module, "pypi_latest_version",
                        lambda package=None: "1.3.7")
    assert module.check_package()[3] is True
    monkeypatch.setattr(module, "local_version",
                        lambda package_dir=None: "1.3.10")
    monkeypatch.setattr(module, "pypi_latest_version",
                        lambda package=None: "1.3.9")
    assert module.check_package()[3] is True


def test_check_package_not_ahead(monkeypatch):
    """Equal or greater PyPI version fails"""
    module = _load_script()
    monkeypatch.setattr(module, "local_version", lambda package_dir=None: "1.4.0")
    for pypi in ("1.4.0", "1.5.0"):
        monkeypatch.setattr(module, "pypi_latest_version",
                            lambda package=None, pypi=pypi: pypi)
        assert module.check_package()[3] is False


def test_check_package_jump(monkeypatch):
    """Jumping more than one release fails and reports the expectation"""
    module = _load_script()
    monkeypatch.setattr(module, "local_version", lambda package_dir=None: "1.5.0")
    monkeypatch.setattr(module, "pypi_latest_version",
                        lambda package=None: "1.3.7")
    _, _, _, ok, detail = module.check_package()
    assert ok is False
    assert "1.3.8" in detail and "1.4.0" in detail


def test_workflows():
    """Legacy workflows are gone and the new ones have the key steps"""
    assert (WORKFLOWS / "test.yml").is_file()
    assert (WORKFLOWS / "publish-pypi.yml").is_file()
    assert not (WORKFLOWS / LEGACY_WORKFLOW).exists()
    assert not (WORKFLOWS / "pip.yaml").exists()
    test = (WORKFLOWS / "test.yml").read_text(encoding="utf-8")
    assert "pytest src/CompStats" in test
    assert "scripts/check_package_versions.py" in test
    assert LEGACY_RUNNER not in test
    publish = (WORKFLOWS / "publish-pypi.yml").read_text(encoding="utf-8")
    assert "secrets.TWINE" in publish
    assert "twine check" in publish
    # Publishing is manual only: neither a tag nor a release triggers it.
    assert "workflow_dispatch" in publish
    for trigger in ("push:", "tags:", "release:"):
        assert trigger not in publish


def test_pyproject_build_system_and_test_extra():
    """pyproject declares the build backend and a pytest test extra"""
    import tomllib
    with open(ROOT / "pyproject.toml", "rb") as fpt:
        data = tomllib.load(fpt)
    assert data["build-system"]["build-backend"] == "setuptools.build_meta"
    extra = data["project"]["optional-dependencies"]["test"]
    assert any(item.startswith("pytest") for item in extra)


def _matrix_python_versions():
    """Python versions of the matrix of the job test in test.yml"""
    test = (WORKFLOWS / "test.yml").read_text(encoding="utf-8")
    match = re.search(r"python-version:\s*\[([^\]]*)\]", test)
    assert match is not None
    return re.findall(r"[\"'](\d+\.\d+)[\"']", match.group(1))


def test_ci_matrix():
    """The test job runs on three systems and the supported Python versions"""
    test = (WORKFLOWS / "test.yml").read_text(encoding="utf-8")
    assert "${{ matrix.os }}" in test
    for runner in ("ubuntu-latest", "macos-latest", "windows-latest"):
        assert runner in test
    assert _matrix_python_versions() == ["3.11", "3.12", "3.13", "3.14", "3.15"]
    assert '"3.10"' not in test


def test_supported_python_versions():
    """requires-python and the classifiers agree with the CI matrix"""
    import tomllib
    with open(ROOT / "pyproject.toml", "rb") as fpt:
        data = tomllib.load(fpt)
    assert data["project"]["requires-python"] == ">=3.11"
    versions = _matrix_python_versions()
    prefix = "Programming Language :: Python :: "
    classifiers = {item[len(prefix):] for item in data["project"]["classifiers"]
                   if re.fullmatch(re.escape(prefix) + r"3\.\d+", item)}
    assert classifiers == set(versions)
    lowest = min(versions, key=lambda item: int(item.split(".")[1]))
    assert data["project"]["requires-python"] == ">=" + lowest


def test_src_layout():
    """The package lives under src/ and nothing is left at the root"""
    import tomllib
    assert (ROOT / "src" / "CompStats" / "__init__.py").is_file()
    assert not (ROOT / "CompStats" / "__init__.py").exists()
    with open(ROOT / "pyproject.toml", "rb") as fpt:
        data = tomllib.load(fpt)
    assert data["tool"]["setuptools"]["package-dir"] == {"": "src"}


def test_manifest_includes_data():
    """The sdist ships the data file used by the tests"""
    manifest = (ROOT / "MANIFEST.in").read_text(encoding="utf-8")
    assert "include src/CompStats/tests/data.csv" in manifest
    assert (ROOT / "src" / "CompStats" / "tests" / "data.csv").is_file()


def test_changelog_has_current_version():
    """The first section of CHANGELOG.md is the current version"""
    import CompStats
    changelog = ROOT / "CHANGELOG.md"
    if not changelog.is_file():
        pytest.skip("needs the repository checkout (CHANGELOG.md)")
    lines = changelog.read_text(encoding="utf-8").splitlines()
    headings = [line for line in lines if line.startswith("## ")]
    assert headings
    assert headings[0] == f"## {CompStats.__version__}"
