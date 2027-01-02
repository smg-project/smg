"""Each Python distribution carries SMG's license when built outside the checkout."""

import tomllib
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize(
    "directory", ["bindings/python", "clients/python", "crates/grpc_client/python", "grpc_servicer"]
)
def test_python_package_license_matches_the_repository(directory):
    package = REPO / directory
    project = tomllib.loads((package / "pyproject.toml").read_text())["project"]
    assert project["license"] == "LicenseRef-MITNC-1.0"
    assert "LICENSE" in project["license-files"]
    assert (package / "LICENSE").read_bytes() == (REPO / "LICENSE").read_bytes()

    # Hatchling preserves a symlink in the source archive. Its target would
    # be outside the archive when the installer unpacked it.
    if directory == "clients/python":
        assert not (package / "LICENSE").is_symlink()
    else:
        assert "LICENSE-APACHE" in project["license-files"]
        assert (package / "LICENSE-APACHE").read_bytes() == (
            REPO / "LICENSES/Apache-2.0.txt"
        ).read_bytes()
