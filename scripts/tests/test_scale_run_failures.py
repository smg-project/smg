"""A scale or A/B run fails when its requests fail.

scripts/scale_load.py runs against a port nothing listens on, or a local server that
answers. The scale_test.sh and sim_ab.sh tests copy the script beside a stub load
generator, so the run ends with the counts the test gives it, or beside the real
sim_load.py; the gateway is a stub that answers every request with 200.
"""

from __future__ import annotations

import errno
import http.server
import itertools
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import threading
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]

STUB_GATEWAY = """#!/usr/bin/env python3
import http.server, sys
port = int(sys.argv[sys.argv.index("--port") + 1])
class Answer(http.server.BaseHTTPRequestHandler):
    def reply(self):
        self.rfile.read(int(self.headers.get("content-length") or 0))
        body = b'{"workers":[{"url":"stub"}],"choices":[]}'
        self.send_response(200)
        self.send_header("content-length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)
    do_GET = do_POST = reply
    def log_message(self, *args):
        pass
http.server.ThreadingHTTPServer(("127.0.0.1", port), Answer).serve_forever()
"""

STUB_SCALE_LOAD = """import sys
open(sys.argv[0] + ".args", "w").write(" ".join(sys.argv[1:]))
"""

STUB_SIM_LOAD = """import json, os, sys
argv = sys.argv[1:]
if os.environ["STUB_SENT"] == "none":
    sys.exit("no summary")
summary = {key: 0 for key in ("achieved_rps", "output_tps", "ttft_ms_p50", "ttft_ms_p90",
    "ttft_ms_p99", "itl_ms_p50", "e2e_ms_p50", "e2e_ms_p99")}
sent, ok = int(os.environ["STUB_SENT"]), int(os.environ["STUB_OK"])
summary.update(label=argv[argv.index("--label") + 1], sent=sent, ok=ok, err=sent - ok)
json.dump(summary, open(argv[argv.index("--json") + 1], "w"))
if summary["ok"] == 0:
    sys.exit("no request succeeded")
"""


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


def run_load(*args):
    return subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "scale_load.py"), "--rps", "5", "--duration", "1"]
        + list(args),
        capture_output=True,
        text=True,
        timeout=60,
    )


def test_scale_load_fails_a_run_with_no_success():
    result = run_load("--url", f"http://127.0.0.1:{free_ports(1)[0]}/v1/chat/completions")
    assert result.returncode == 1, result
    assert "no request succeeded" in result.stderr, result.stderr


def test_scale_load_passes_a_run_with_no_success_when_failures_are_expected():
    url = f"http://127.0.0.1:{free_ports(1)[0]}/v1/chat/completions"
    result = run_load("--url", url, "--failures-expected")
    assert result.returncode == 0, result
    assert "ok=0" in result.stdout, result.stdout


def test_scale_load_passes_a_run_with_a_success():
    class Answer(http.server.BaseHTTPRequestHandler):
        def do_POST(self):
            self.rfile.read(int(self.headers["content-length"]))
            self.send_response(200)
            self.send_header("content-length", "2")
            self.end_headers()
            self.wfile.write(b"{}")

        def log_message(self, *args):
            pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Answer)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        result = run_load("--url", f"http://127.0.0.1:{server.server_port}/v1/chat/completions")
    finally:
        server.shutdown()
    assert result.returncode == 0, result
    assert "err=0" in result.stdout, result.stdout


STREAM = b'data: {"choices":[{"delta":{"content":"hi"}}]}\n\ndata: [DONE]\n\n'
SUCCEEDS = b"HTTP/1.1 200 OK\r\ncontent-length: %d\r\n\r\n%s" % (len(STREAM), STREAM)
FAILS = b"HTTP/1.1 200 OK\r\ncontent-length: 2\r\n\r\n{}"
# urllib raises on this status line, so the request's task raises.
RAISES = b"NOT HTTP\r\n\r\n"


@pytest.mark.parametrize(
    "answers",
    [(SUCCEEDS,), (FAILS,), (RAISES,), (SUCCEEDS, FAILS, RAISES)],
    ids=["succeeds", "fails", "raises", "each in turn"],
)
def test_sim_load_counts_every_request_sent_without_success_as_an_error(tmp_path, answers):
    turn, served = itertools.cycle(answers), []

    class Answer(http.server.BaseHTTPRequestHandler):
        def do_POST(self):
            self.rfile.read(int(self.headers["content-length"]))
            answer = next(turn)
            served.append(answer)
            self.wfile.write(answer)
            self.close_connection = True

        def log_message(self, *args):
            pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Answer)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    summary_path = tmp_path / "summary.json"
    url = f"http://127.0.0.1:{server.server_port}/v1/chat/completions"
    command = [sys.executable, str(ROOT / "scripts" / "sim_load.py"), "--url", url]
    command += ["--rps", "5", "--duration", "1", "--json", str(summary_path)]
    try:
        result = subprocess.run(command, capture_output=True, text=True, timeout=60)
    finally:
        server.shutdown()
    summary = json.loads(summary_path.read_text())
    sent, ok = len(served), served.count(SUCCEEDS)
    assert set(served) == set(answers), result
    assert (summary["sent"], summary["ok"], summary["err"]) == (sent, ok, sent - ok), summary
    assert f"err={summary['err']} " in result.stdout, result.stdout


def run_with_stubs(tmp_path, script, load_name, load_stub, args, env=None):
    """Run a copy of `script` beside `load_stub` with a stub gateway and mock workers."""
    scripts = tmp_path / "scripts"
    scripts.mkdir()
    shutil.copy(ROOT / "scripts" / script, scripts / script)
    (scripts / load_name).write_text(load_stub)
    release = tmp_path / "target" / "release"
    release.mkdir(parents=True)
    (release / "smg").write_text(STUB_GATEWAY)
    (release / "mock-worker").write_text("#!/bin/sh\nexec sleep 60\n")
    for binary in release.iterdir():
        binary.chmod(0o755)
    gw, metrics, http_base, grpc_base = free_ports(4)
    ports = ("--gw-port", str(gw), "--metrics-port", str(metrics))
    ports += ("--http-base-port", str(http_base), "--grpc-base-port", str(grpc_base))
    result = subprocess.run(
        ["bash", str(scripts / script), "--no-build", *ports, *args],
        env={
            **os.environ,
            **(env or {}),
            "CARGO_TARGET_DIR": str(tmp_path / "target"),
            "TMPDIR": str(tmp_path),
        },
        capture_output=True,
        text=True,
        timeout=120,
    )
    busy = re.search(r"port (\d+) is in use", result.stderr)
    if busy:
        if port_is_free(int(busy.group(1))):
            pytest.fail(f"a free port was reported busy: {result.stderr}")
        pytest.skip(result.stderr.strip())
    return result


@pytest.mark.parametrize(
    "workers,expected",
    [
        (("--grpc", "1"), True),
        (("--http", "1"), False),
        (("--http", "1", "--grpc", "1"), False),
    ],
)
def test_scale_test_expects_failures_only_when_no_worker_can_answer(tmp_path, workers, expected):
    args = (*workers, "--rps", "1", "--duration", "1")
    result = run_with_stubs(tmp_path, "scale_test.sh", "scale_load.py", STUB_SCALE_LOAD, args)
    assert result.returncode == 0, result.stderr
    load_args = (tmp_path / "scripts" / "scale_load.py.args").read_text().split()
    assert ("--failures-expected" in load_args) == expected, load_args


def run_sim_ab(tmp_path, load_stub, share, env=None):
    args = ("--mode", "http", "--workers", "1", "--policies", "random", "--duration", "1")
    if share is not None:
        args += ("--max-error-share", share)
    return run_with_stubs(tmp_path, "sim_ab.sh", "sim_load.py", load_stub, args, env=env)


@pytest.mark.parametrize(
    "sent,ok,share,passes",
    [
        (100, 99, None, True),
        (100, 98, None, False),
        (0, 0, None, False),
        (100, 90, "0.1", True),
        (100, 89, "0.1", False),
        (5, 0, "1", True),
        # A float would round this share up to 1.
        (10, 0, "0.99999999999999999", False),
        ("none", 0, "1", False),
    ],
)
def test_sim_ab_fails_a_policy_whose_failed_share_of_sent_requests_is_too_large(
    tmp_path, sent, ok, share, passes
):
    env = {"STUB_SENT": str(sent), "STUB_OK": str(ok)}
    result = run_sim_ab(tmp_path, STUB_SIM_LOAD, share, env)
    if sent != "none":
        assert re.search(rf"^random +{ok} +{sent - ok} ", result.stdout, re.M), result.stdout
    if passes:
        assert result.returncode == 0, result.stderr
    else:
        assert result.returncode == 1, result.stderr
        assert "random: " in result.stderr, result.stderr


@pytest.mark.parametrize("share,passes", [("1", True), (None, False)])
def test_sim_ab_judges_the_real_generators_all_failed_run_by_the_share(tmp_path, share, passes):
    """The stub gateway answers without a stream, so every request fails."""
    load = (ROOT / "scripts" / "sim_load.py").read_text()
    result = run_sim_ab(tmp_path, load, share)
    assert result.returncode == (0 if passes else 1), result.stderr
    assert ("policies that failed: random" in result.stderr) != passes, result.stderr


@pytest.mark.parametrize("share", ["1.5", "-0.1", "abc", "", "0.1.2"])
def test_sim_ab_refuses_an_error_share_outside_zero_to_one(tmp_path, share):
    result = subprocess.run(
        ["bash", str(ROOT / "scripts" / "sim_ab.sh"), "--no-build", "--max-error-share", share],
        env={**os.environ, "CARGO_TARGET_DIR": str(tmp_path)},
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 2, result.stderr
    assert "--max-error-share takes a number between 0 and 1" in result.stderr, result.stderr
