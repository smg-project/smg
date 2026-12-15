"""Regression tests for TokenSpeed prebuilt CUDA reuse and install fast paths."""

from __future__ import annotations

import os
import re
import stat
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
INSTALL_SCRIPT = ROOT / "scripts" / "ci_install_tokenspeed.sh"
DOCKERFILE = ROOT / "docker" / "ci-tokenspeed.Dockerfile"


def _write_executable(path: Path, content: str) -> None:
    """Create an executable script file at ``path``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)


def _write_dist_info(
    site_packages: Path, name: str, version: str, requires: list[str] | None = None
) -> None:
    """Create minimal ``.dist-info/METADATA`` so ``importlib.metadata`` resolves ``name``."""
    dist_name = name.replace("-", "_")
    dist_info = site_packages / f"{dist_name}-{version}.dist-info"
    dist_info.mkdir(parents=True, exist_ok=True)
    lines = [
        "Metadata-Version: 2.1",
        f"Name: {name}",
        f"Version: {version}",
    ]
    for req in requires or []:
        lines.append(f"Requires-Dist: {req}")
    (dist_info / "METADATA").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _build_sandbox(
    tmp_path: Path,
    *,
    installed_tokenspeed: str | None,
    installed_engine: str | None,
    installed_scheduler: str | None,
    scheduler_lower_bound: str = "0.1.49",
) -> tuple[Path, dict[str, str], Path]:
    """Assemble a hermetic sandbox repo and fake toolchain to run ``ci_install_tokenspeed.sh``."""
    repo = tmp_path / "repo"
    scripts_dir = repo / "scripts"
    versions_dir = repo / ".github" / "versions"
    scripts_dir.mkdir(parents=True)
    versions_dir.mkdir(parents=True)

    # Copy real install/retry/scheduler-pin scripts; stub flashinfer & header checks
    # so the test exercises ci_install_tokenspeed.sh without touching host apt/PyPI.
    for rel in (
        "scripts/ci_install_tokenspeed.sh",
        "scripts/ci_retry.sh",
        "scripts/ci_tokenspeed_scheduler_pin.py",
    ):
        dst = repo / rel
        dst.write_text((ROOT / rel).read_text(encoding="utf-8"), encoding="utf-8")
        dst.chmod(0o755)

    _write_executable(
        scripts_dir / "ci_ensure_python_headers.sh",
        "#!/bin/bash\necho 'Python headers and C/C++ compiler: present (sandbox)'\n",
    )
    (scripts_dir / "ci_install_flashinfer.py").write_text(
        "print('FlashInfer artifacts and providers already match; skipping install')\n",
        encoding="utf-8",
    )

    (versions_dir / "tokenspeed.ref").write_text("0123456789abcdef\n", encoding="utf-8")
    (versions_dir / "tokenspeed-nightly.txt").write_text("0.1.1.post20261102\n", encoding="utf-8")
    (versions_dir / "tokenspeed-engine.txt").write_text("0.1.0.post20261102\n", encoding="utf-8")

    # Fake site-packages with controlled package metadata and importable stubs.
    site_packages = tmp_path / "site-packages"
    site_packages.mkdir()
    if installed_tokenspeed is not None:
        _write_dist_info(
            site_packages,
            "tokenspeed",
            installed_tokenspeed,
            requires=[f"tokenspeed-scheduler>={scheduler_lower_bound}"],
        )
    if installed_engine is not None:
        _write_dist_info(site_packages, "tokenspeed-engine", installed_engine)
    if installed_scheduler is not None:
        _write_dist_info(site_packages, "tokenspeed-scheduler", installed_scheduler)

    ts_host = tmp_path / "bin-assets" / "ts-host"
    _write_executable(ts_host, "#!/bin/sh\nexit 0\n")
    (site_packages / "tokenspeed_engine.py").write_text(
        f"def host_binary():\n    return {str(ts_host)!r}\n",
        encoding="utf-8",
    )
    (site_packages / "tokenspeed" / "runtime" / "entrypoints").mkdir(parents=True)
    (site_packages / "tokenspeed" / "__init__.py").write_text("", encoding="utf-8")
    (site_packages / "tokenspeed" / "runtime" / "__init__.py").write_text("", encoding="utf-8")
    (site_packages / "tokenspeed" / "runtime" / "entrypoints" / "__init__.py").write_text(
        "", encoding="utf-8"
    )
    (site_packages / "tokenspeed" / "runtime" / "entrypoints" / "engine.py").write_text(
        "def launch_scheduler_headless():\n    return None\n",
        encoding="utf-8",
    )

    # Repo-local smg gRPC modules so the shadowing check resolves inside repo.
    for mod_path, body in (
        ("smg_grpc_proto/__init__.py", ""),
        ("smg_grpc_servicer/__init__.py", ""),
        ("smg_grpc_servicer/tokenspeed/__init__.py", "def serve_rust():\n    return None\n"),
        ("smg_grpc_servicer/tokenspeed/__main__.py", ""),
        (
            "smg_grpc_servicer/tokenspeed/servicer.py",
            "class TokenSpeedSchedulerServicer:\n    pass\n",
        ),
        (
            "smg_grpc_servicer/tokenspeed/encoder_servicer.py",
            "def _lazy_encode_request():\n    return object\n",
        ),
    ):
        target = repo / mod_path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(body, encoding="utf-8")

    # Fake CUDA 13.0 toolkit (mimics read-only symlink placed by ci_fetch_tokenspeed_prebuilt.sh).
    cuda_dir = tmp_path / "cuda-13.0"
    _write_executable(
        cuda_dir / "bin" / "nvcc",
        "#!/bin/sh\necho 'nvcc: NVIDIA (R) Cuda compiler driver'\necho 'Build cuda_13.0.r13.0/compiler.0'\n",
    )
    (cuda_dir / "include" / "crt").mkdir(parents=True)
    (cuda_dir / "include" / "crt" / "host_runtime.h").write_text("/* fake */\n", encoding="utf-8")

    # Fake PATH commands: fail hard if apt-get/curl are called; log pip calls.
    fake_bin = tmp_path / "fake-bin"
    pip_log = tmp_path / "pip.log"
    pip_log.write_text("", encoding="utf-8")

    _write_executable(
        fake_bin / "apt-get",
        "#!/bin/sh\necho 'UNEXPECTED apt-get call:' \"$@\" >&2\nexit 99\n",
    )
    _write_executable(
        fake_bin / "curl",
        "#!/bin/sh\necho 'UNEXPECTED curl call:' \"$@\" >&2\nexit 99\n",
    )
    _write_executable(
        fake_bin / "sudo",
        '#!/bin/sh\nexec "$@"\n',
    )
    _write_executable(
        fake_bin / "ldconfig",
        "#!/bin/sh\necho 'libibverbs.so.1 (libc6,x86-64) => /lib/x86_64-linux-gnu/libibverbs.so.1'\n",
    )
    _write_executable(
        fake_bin / "uv",
        "#!/bin/sh\nif [ \"$1\" = '--version' ]; then echo 'uv 0.13.6'; exit 0; fi\nexit 0\n",
    )
    # Python wrapper intercepts `-m pip install ...` to record calls and update fake dist-info,
    # while forwarding all other python invocations to the real interpreter with PYTHONPATH set.
    _write_executable(
        fake_bin / "python3",
        f"""#!{sys.executable}
import os
import pathlib
import sys

args = sys.argv[1:]
site_packages = pathlib.Path({str(site_packages)!r})
pip_log = pathlib.Path({str(pip_log)!r})

if len(args) >= 3 and args[0] == "-m" and args[1] == "pip" and args[2] == "install":
    with pip_log.open("a", encoding="utf-8") as fh:
        fh.write(" ".join(args) + "\\n")
    for token in args[3:]:
        if "==" in token and not token.startswith("-"):
            pkg, ver = token.split("==", 1)
            dist_prefix = pkg.replace("-", "_") + "-"
            for existing in site_packages.glob(f"{{dist_prefix}}*.dist-info"):
                for child in existing.iterdir():
                    child.unlink()
                existing.rmdir()
            dist_info = site_packages / f"{{pkg.replace('-', '_')}}-{{ver}}.dist-info"
            dist_info.mkdir(parents=True, exist_ok=True)
            lines = ["Metadata-Version: 2.1", f"Name: {{pkg}}", f"Version: {{ver}}"]
            if pkg == "tokenspeed":
                lines.append("Requires-Dist: tokenspeed-scheduler>={scheduler_lower_bound}")
            (dist_info / "METADATA").write_text("\\n".join(lines) + "\\n", encoding="utf-8")
    raise SystemExit(0)

os.execv({sys.executable!r}, [{sys.executable!r}, *args])
""",
    )

    github_env = tmp_path / "github.env"
    github_path = tmp_path / "github.path"
    github_env.write_text("", encoding="utf-8")
    github_path.write_text("", encoding="utf-8")

    env = os.environ.copy()
    env.update(
        {
            "PATH": f"{fake_bin}:{env.get('PATH', '')}",
            "PYTHONPATH": f"{repo}:{site_packages}",
            "CUDA_HOME": str(tmp_path / "missing-cuda"),
            "TOKENSPEED_CUDA13_DIR": str(cuda_dir),
            "TOKENSPEED_PREBUILT_STAMP": str(tmp_path / "tokenspeed.ref"),
            "GITHUB_ENV": str(github_env),
            "GITHUB_PATH": str(github_path),
            "PIP_CACHE_DIR": str(tmp_path / "pip-cache"),
        }
    )
    return repo, env, pip_log


def test_prebuilt_cache_hit_reuses_cuda_and_skips_pip_install(tmp_path: Path) -> None:
    """When CUDA 13.0 and pinned wheels are already present, skip both apt and pip installs."""
    repo, env, pip_log = _build_sandbox(
        tmp_path,
        installed_tokenspeed="0.1.1.post20261102",
        installed_engine="0.1.0.post20261102",
        installed_scheduler="0.1.49",
    )
    result = subprocess.run(
        ["bash", str(repo / "scripts" / "ci_install_tokenspeed.sh")],
        cwd=repo,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}"
    assert "Installing CUDA toolkit" not in result.stdout
    assert f"Using CUDA_HOME={env['TOKENSPEED_CUDA13_DIR']}" in result.stdout
    assert "system crt/host_runtime.h: present under CUDA_HOME" in result.stdout
    assert "already installed; skipping pip install" in result.stdout
    assert "tokenspeed-scheduler==0.1.49 already installed; skipping pip install" in result.stdout
    assert pip_log.read_text(encoding="utf-8").strip() == ""

    gh_env = Path(env["GITHUB_ENV"]).read_text(encoding="utf-8")
    gh_path = Path(env["GITHUB_PATH"]).read_text(encoding="utf-8")
    assert f"CUDA_HOME={env['TOKENSPEED_CUDA13_DIR']}\n" in gh_env
    assert (
        f"{env['TOKENSPEED_CUDA13_DIR']}/include:{env['TOKENSPEED_CUDA13_DIR']}/include/cccl"
        in gh_env
    )
    assert f"{env['TOKENSPEED_CUDA13_DIR']}/bin\n" in gh_path
    assert "TokenSpeed installation complete" in result.stdout


def test_pin_mismatch_still_invokes_pip_install(tmp_path: Path) -> None:
    """If the pinned TokenSpeed or scheduler version differs from the venv, pip install runs."""
    repo, env, pip_log = _build_sandbox(
        tmp_path,
        installed_tokenspeed="0.1.1.post20261001",
        installed_engine="0.1.0.post20261102",
        installed_scheduler="0.1.48",
    )
    result = subprocess.run(
        ["bash", str(repo / "scripts" / "ci_install_tokenspeed.sh")],
        cwd=repo,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}"
    pip_calls = [line for line in pip_log.read_text(encoding="utf-8").splitlines() if line]
    assert len(pip_calls) == 2, pip_calls
    assert "tokenspeed==0.1.1.post20261102" in pip_calls[0]
    assert "tokenspeed-engine==0.1.0.post20261102" in pip_calls[0]
    assert "tokenspeed-scheduler==0.1.49" in pip_calls[1]


def test_scheduler_only_mismatch_only_installs_scheduler(tmp_path: Path) -> None:
    """When runtime/engine match but scheduler differs, only the scheduler pin calls pip."""
    repo, env, pip_log = _build_sandbox(
        tmp_path,
        installed_tokenspeed="0.1.1.post20261102",
        installed_engine="0.1.0.post20261102",
        installed_scheduler="0.1.50",
    )
    result = subprocess.run(
        ["bash", str(repo / "scripts" / "ci_install_tokenspeed.sh")],
        cwd=repo,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}"
    pip_calls = [line for line in pip_log.read_text(encoding="utf-8").splitlines() if line]
    assert len(pip_calls) == 1, pip_calls
    assert "tokenspeed-scheduler==0.1.49" in pip_calls[0]


def test_tokenspeed_dockerfile_verifies_cuda13_toolkit_at_build_time() -> None:
    """Carrier Dockerfile must assert nvcc and crt/host_runtime.h exist after build."""
    dockerfile = DOCKERFILE.read_text(encoding="utf-8")
    assert "test -x /usr/local/cuda-13.0/bin/nvcc" in dockerfile
    assert "test -f /usr/local/cuda-13.0/include/crt/host_runtime.h" in dockerfile


def test_verification_section_uses_single_python_invocation() -> None:
    """Verification section must batch imports in one interpreter to avoid repeated torch loads."""
    script = INSTALL_SCRIPT.read_text(encoding="utf-8")
    _, verify_section = script.split('echo "=== TokenSpeed verification ==="', 1)
    invocations = re.findall(r"^\s*python3\b", verify_section, flags=re.MULTILINE)
    assert len(invocations) == 1, (
        f"expected 1 python3 invocation in verification, got {len(invocations)}"
    )
