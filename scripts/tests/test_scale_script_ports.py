"""scripts/scale_test.sh and scripts/sim_ab.sh take every port a run binds as a flag.

Each test runs a script with ``--no-build`` against stub binaries that record their
arguments: the stub mock worker waits, the stub gateway exits at once, so the run stops
with "the gateway exited" after both have started.
"""

from __future__ import annotations

import os
import socket
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


def free_ports(count):
    sockets = [socket.socket() for _ in range(count)]
    for sock in sockets:
        sock.bind(("127.0.0.1", 0))
    ports = [sock.getsockname()[1] for sock in sockets]
    for sock in sockets:
        sock.close()
    return ports


def run(tmp_path, script, *args):
    release = tmp_path / "target" / "release"
    release.mkdir(parents=True)
    calls = tmp_path / "calls"
    calls.mkdir()
    (release / "mock-worker").write_text(f'#!/bin/sh\necho "$*" > {calls}/mock\nexec sleep 30\n')
    (release / "smg").write_text(f'#!/bin/sh\necho "$*" > {calls}/smg\nexit 1\n')
    for binary in release.iterdir():
        binary.chmod(0o755)
    env = {**os.environ, "CARGO_TARGET_DIR": str(tmp_path / "target"), "TMPDIR": str(tmp_path)}
    result = subprocess.run(
        ["bash", str(ROOT / "scripts" / script), "--no-build", *args],
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    if "is in use" in result.stderr:
        pytest.skip(result.stderr.strip())
    assert "the gateway exited" in result.stderr, result.stderr
    return (calls / "mock").read_text().split(), (calls / "smg").read_text().split()


def flag(argv, name):
    return argv[argv.index(name) + 1]


def test_scale_test_passes_every_port_flag_on(tmp_path):
    gw, metrics, http, grpc = free_ports(4)
    mock, smg = run(
        tmp_path,
        "scale_test.sh",
        *("--http", "1", "--grpc", "1", "--gw-port", str(gw), "--metrics-port", str(metrics)),
        *("--http-base-port", str(http), "--grpc-base-port", str(grpc)),
    )
    assert flag(mock, "--http-base-port") == str(http)
    assert flag(mock, "--grpc-base-port") == str(grpc)
    assert flag(smg, "--port") == str(gw)
    assert flag(smg, "--prometheus-port") == str(metrics)


def test_scale_test_keeps_its_ports_by_default(tmp_path):
    mock, smg = run(tmp_path, "scale_test.sh", "--http", "1", "--grpc", "1")
    assert flag(mock, "--http-base-port") == "9000"
    assert flag(mock, "--grpc-base-port") == "19000"
    assert flag(smg, "--prometheus-port") == "29000"


@pytest.mark.parametrize("mode", ["http", "grpc"])
def test_sim_ab_passes_every_port_flag_on(tmp_path, mode):
    gw, metrics, http, grpc = free_ports(4)
    mock, smg = run(
        tmp_path,
        "sim_ab.sh",
        *("--mode", mode, "--workers", "1", "--policies", "random"),
        *("--gw-port", str(gw), "--metrics-port", str(metrics)),
        *("--http-base-port", str(http), "--grpc-base-port", str(grpc)),
    )
    assert flag(mock, f"--{mode}-base-port") == str({"http": http, "grpc": grpc}[mode])
    assert flag(smg, "--port") == str(gw)
    assert flag(smg, "--prometheus-port") == str(metrics)


def test_sim_ab_keeps_its_ports_by_default(tmp_path):
    mock, smg = run(tmp_path, "sim_ab.sh", "--workers", "1", "--policies", "random")
    assert flag(mock, "--grpc-base-port") == "19200"
    assert flag(smg, "--prometheus-port") == "29000"


@pytest.mark.parametrize(
    "script,args",
    [
        ("scale_test.sh", ("--http", "1", "--metrics-port", "0")),
        ("scale_test.sh", ("--http", "1", "--metrics-port", "65536")),
        ("scale_test.sh", ("--http", "1", "--http-base-port", "0")),
        ("scale_test.sh", ("--grpc", "2", "--grpc-base-port", "65535")),
        ("sim_ab.sh", ("--metrics-port", "0")),
        ("sim_ab.sh", ("--metrics-port", "65536")),
        ("sim_ab.sh", ("--mode", "http", "--http-base-port", "0")),
        ("sim_ab.sh", ("--workers", "2", "--grpc-base-port", "65535")),
    ],
)
def test_a_port_out_of_range_is_refused(script, args):
    result = subprocess.run(
        ["bash", str(ROOT / "scripts" / script), "--no-build", *args],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 2, result.stderr
    assert "within 1-65535" in result.stderr, result.stderr


@pytest.mark.parametrize(
    "script,args", [("scale_test.sh", ("--http", "1")), ("sim_ab.sh", ("--workers", "1"))]
)
def test_a_busy_metrics_port_is_refused_by_its_flag(tmp_path, script, args):
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        listener.listen()
        port = listener.getsockname()[1]
        args = (*args, "--gw-port", str(free_ports(1)[0]), "--metrics-port", str(port))
        release = tmp_path / "release"
        release.mkdir()
        for name in ("smg", "mock-worker"):
            (release / name).write_text("#!/bin/sh\nexit 1\n")
            (release / name).chmod(0o755)
        result = subprocess.run(
            ["bash", str(ROOT / "scripts" / script), "--no-build", *args],
            env={**os.environ, "CARGO_TARGET_DIR": str(tmp_path)},
            capture_output=True,
            text=True,
            timeout=60,
        )
    assert result.returncode == 1, result.stderr
    assert f"port {port} is in use" in result.stderr, result.stderr
    assert "pass another --metrics-port" in result.stderr, result.stderr
