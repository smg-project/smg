"""scripts/scale_test.sh and scripts/sim_ab.sh take every port a run binds as a flag.

Each test runs a script with ``--no-build`` against stub binaries that record their
arguments: the stub mock worker waits, the stub gateway exits at once, so the run stops
with "the gateway exited" after both have started.
"""

from __future__ import annotations

import errno
import os
import re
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


def port_is_free(port):
    """The scripts' rule: only a refused connection counts as free."""
    with socket.socket() as probe:
        probe.settimeout(1)
        return probe.connect_ex(("127.0.0.1", port)) == errno.ECONNREFUSED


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
    busy = re.search(r"port (\d+) is in use", result.stderr)
    if busy:
        if port_is_free(int(busy.group(1))):
            pytest.fail(f"a free port was reported busy: {result.stderr}")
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
    assert flag(smg, "--prometheus-host") == "127.0.0.1"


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
    assert flag(smg, "--prometheus-host") == "127.0.0.1"


def test_sim_ab_keeps_its_ports_by_default(tmp_path):
    mock, smg = run(tmp_path, "sim_ab.sh", "--workers", "1", "--policies", "random")
    assert flag(mock, "--grpc-base-port") == "19200"
    assert flag(smg, "--prometheus-port") == "29000"


TOO_LARGE = "18446744073709580616"  # 2**64 + 29000
HUGE_COUNT = "9223372036854775807"  # 2**63 - 1: fits, but first port + count wraps


@pytest.mark.parametrize(
    "script,args,refusal",
    [
        ("scale_test.sh", ("--http", "1", "--metrics-port", "0"), "within 1-65535"),
        ("scale_test.sh", ("--http", "1", "--metrics-port", "65536"), "within 1-65535"),
        ("scale_test.sh", ("--http", "1", "--http-base-port", "0"), "within 1-65535"),
        ("scale_test.sh", ("--grpc", "2", "--grpc-base-port", "65535"), "within 1-65535"),
        ("scale_test.sh", ("--http", "1", "--metrics-port", TOO_LARGE), "too large"),
        ("scale_test.sh", ("--http", HUGE_COUNT), "within 1-65535"),
        ("scale_test.sh", ("--http", "1", "--grpc", "1", "--grpc-base-port", "9000"), "share"),
        ("scale_test.sh", ("--http", "3", "--http-base-port", "29998"), "share"),
        ("scale_test.sh", ("--grpc", "1", "--gw-port", "19000"), "share"),
        ("scale_test.sh", ("--http", "1", "--gw-port", "29000"), "share"),
        ("sim_ab.sh", ("--metrics-port", "0"), "within 1-65535"),
        ("sim_ab.sh", ("--metrics-port", "65536"), "within 1-65535"),
        ("sim_ab.sh", ("--mode", "http", "--http-base-port", "0"), "within 1-65535"),
        ("sim_ab.sh", ("--workers", "2", "--grpc-base-port", "65535"), "within 1-65535"),
        ("sim_ab.sh", ("--gw-port", TOO_LARGE), "too large"),
        ("sim_ab.sh", ("--workers", HUGE_COUNT), "within 1-65535"),
        ("sim_ab.sh", ("--workers", "2", "--grpc-base-port", "30099"), "share"),
        ("sim_ab.sh", ("--metrics-port", "30100"), "share"),
        ("sim_ab.sh", ("--mode", "http", "--metrics-port", "9200"), "share"),
    ],
)
def test_ports_a_run_cannot_bind_are_refused(tmp_path, script, args, refusal):
    result = subprocess.run(
        ["bash", str(ROOT / "scripts" / script), "--no-build", *args],
        env={**os.environ, "CARGO_TARGET_DIR": str(tmp_path)},
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 2, result.stderr
    assert refusal in result.stderr, result.stderr


@pytest.mark.parametrize(
    "script,args",
    [
        ("scale_test.sh", ("--http", "1", "--grpc", "1", "--grpc-base-port", "9001")),
        ("scale_test.sh", ("--http", "1", "--http-base-port", "29001", "--gw-port", "29002")),
        ("sim_ab.sh", ("--workers", "2", "--grpc-base-port", "30101", "--metrics-port", "30099")),
    ],
)
def test_ranges_that_touch_without_sharing_a_port_are_accepted(tmp_path, script, args):
    result = subprocess.run(
        ["bash", str(ROOT / "scripts" / script), "--no-build", *args],
        env={**os.environ, "CARGO_TARGET_DIR": str(tmp_path)},
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 1, result.stderr
    assert "binaries" in result.stderr, result.stderr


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


def test_a_port_whose_listener_does_not_accept_is_not_free():
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        listener.listen(0)
        port = listener.getsockname()[1]
        clients = [socket.socket() for _ in range(8)]
        for client in clients:
            client.setblocking(False)
            client.connect_ex(("127.0.0.1", port))
        try:
            assert not port_is_free(port)
        finally:
            for client in clients:
                client.close()
    assert port_is_free(port)
