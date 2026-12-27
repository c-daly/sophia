"""Guard the deployment dependency and wheel metadata boundaries."""

from importlib.metadata import distribution, requires, version
import json
from pathlib import Path
import tomllib

from packaging.markers import Marker
from packaging.requirements import Requirement
from packaging.utils import canonicalize_name
import pytest

pytestmark = pytest.mark.unit
ROOT = Path(__file__).resolve().parents[2]


def _runtime_requirements() -> dict[str, Requirement]:
    requirements = map(Requirement, requires("sophia") or [])
    return {
        canonicalize_name(req.name): req for req in requirements if req.marker is None
    }


@pytest.mark.parametrize("component", ["cliste-core", "cliste-codecs"])
def test_cliste_is_locked_and_portable(component: str) -> None:
    lock = tomllib.loads((ROOT / "poetry.lock").read_text())
    (package,) = [pkg for pkg in lock["package"] if pkg["name"] == component]
    assert "main" in package["groups"] and not package["optional"]

    requirement = _runtime_requirements()[component]
    source = package["source"]
    assert source["type"] == "url"
    assert requirement.url == source["url"]
    assert source["url"].startswith(
        "https://github.com/c-daly/cliste-poibli/releases/download/"
    )

    installed = distribution(component)
    direct_url = installed.read_text("direct_url.json")
    assert direct_url is not None
    installed_source = json.loads(direct_url)
    assert installed_source["url"] == source["url"]
    digest = installed_source["archive_info"]["hashes"]["sha256"]
    assert f"sha256:{digest}" in {entry["hash"] for entry in package["files"]}
    assert installed.version == package["version"]


def test_worker_and_api_requirements_do_not_depend_on_dev_tools() -> None:
    dependencies = _runtime_requirements()
    assert "httpx" in dependencies
    assert "82.0.0" not in dependencies["setuptools"].specifier
    assert version("setuptools") in dependencies["setuptools"].specifier


def test_runtime_dependencies_keep_vision_optional() -> None:
    lock = tomllib.loads((ROOT / "poetry.lock").read_text())
    packages = lock["package"]
    dependencies = _runtime_requirements()
    for entry in packages:
        name = entry["name"]
        assert not name.startswith("nvidia-") and name != "triton"
        if name in ("torch", "numpy"):
            assert "main" in entry["groups"] and not entry["optional"]
            assert entry["version"] in dependencies[name].specifier
        if name == "torchvision":
            assert entry["groups"] == ["ml"]
    assert "torchvision" not in dependencies

    ml_lock = tomllib.loads((ROOT / "deployment/ml/poetry.lock").read_text())
    ml_packages = {entry["name"]: entry for entry in ml_lock["package"]}
    assert "nvidia-cuda-runtime-cu12" in ml_packages["torch"]["dependencies"]
    assert "torchvision" in ml_packages
    assert ml_packages["sophia"]["source"]["url"] == "../.."
    for name in ("cliste-core", "cliste-codecs", "logos-foundry"):
        (entry,) = [package for package in packages if package["name"] == name]
        assert ml_packages[name]["version"] == entry["version"]
        assert ml_packages[name]["source"] == entry["source"]


@pytest.mark.parametrize(
    ("platform_system", "wheel_platform"),
    [
        ("Linux", "manylinux_2_28_x86_64"),
        ("Windows", "win_amd64"),
        ("Darwin", "macosx_11_0_arm64"),
    ],
)
def test_cpu_lock_selects_compatible_tensor_wheels(
    platform_system: str, wheel_platform: str
) -> None:
    lock = tomllib.loads((ROOT / "poetry.lock").read_text())
    for name in ("torch", "torchvision"):
        (package,) = [
            entry
            for entry in lock["package"]
            if entry["name"] == name
            and Marker(entry["markers"]).evaluate({"platform_system": platform_system})
        ]
        assert any(
            "cp312" in entry["file"] and entry["file"].endswith(f"{wheel_platform}.whl")
            for entry in package["files"]
        )
        if platform_system == "Darwin":
            assert package["source"]["type"] == "url"
            assert package["source"]["url"].endswith(f"{wheel_platform}.whl")
        else:
            assert package["source"]["reference"] == "pytorch-cpu"


def test_foundry_source_matches_package_metadata() -> None:
    project = tomllib.loads((ROOT / "pyproject.toml").read_text())
    foundry = project["tool"]["poetry"]["dependencies"]["logos-foundry"]
    lock = tomllib.loads((ROOT / "poetry.lock").read_text())
    (package,) = [pkg for pkg in lock["package"] if pkg["name"] == "logos-foundry"]
    installed = distribution("logos-foundry")
    direct_url = json.loads(installed.read_text("direct_url.json") or "{}")
    assert installed.version == package["version"]
    expected = f"logos-foundry @ git+{foundry['git']}@{foundry['tag']}"
    assert expected in project["project"]["dependencies"]
    assert package["source"]["type"] == "git"
    assert (
        direct_url["vcs_info"]["commit_id"] == package["source"]["resolved_reference"]
    )
