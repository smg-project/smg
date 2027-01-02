"""Log-scraping helpers shared by the PD KV-transfer e2e tests."""

from __future__ import annotations

import os
import re
import time
import uuid
from pathlib import Path

import pytest

LOG_FLUSH_TIMEOUT_S = 15.0

# Classic placement logs "Selected PD pair"; Grand Central logs "Grand Central placed a PD pair".
PD_PAIR_MARKERS = ("Selected PD pair", "Grand Central placed a PD pair")
_ANSI = re.compile(r"\x1b\[[0-9;]*m")
_PAIR_RE = re.compile(r"prefill=(\S+)\s+decode=(\S+)")


def assert_worker_logs_captured(worker_logs: str, what: str) -> None:
    """Empty worker logs are a broken-capture signal in CI, a skip locally.

    CI always writes worker log files (SHOW_WORKER_LOGS=0 + E2E_LOG_DIR), so a
    silent skip there would disable the transfer assertion exactly when log
    routing is broken.
    """
    if worker_logs:
        return
    msg = f"No worker log files captured (SHOW_WORKER_LOGS=1?); cannot assert on {what}"
    if os.environ.get("CI") == "true":
        pytest.fail(msg)
    pytest.skip(msg)


def worker_log_dir(default: Path) -> Path:
    """Worker logs go to E2E_LOG_DIR when set (CI); otherwise the gateway dir."""
    return Path(os.environ.get("E2E_LOG_DIR") or default)


def read_logs(log_dir: Path, pattern: str) -> str:
    return "\n".join(
        path.read_text(encoding="utf-8", errors="replace")
        for path in sorted(log_dir.glob(pattern))
        if path.is_file()
    )


def parse_pd_pairs(logs: str) -> list[tuple[str, str]]:
    """Return ``(prefill, decode)`` URL pairs logged in ``logs``, in order.

    Under Grand Central, the decode URL is the initial placement's; later
    after-prefill decode moves (``A pair's decode moved behind its prefill``)
    carry no prefill or request id and are not folded into these pairs.
    """
    pairs: list[tuple[str, str]] = []
    for raw in logs.splitlines():
        if not any(marker in raw for marker in PD_PAIR_MARKERS):
            continue
        match = _PAIR_RE.search(_ANSI.sub("", raw))
        if match:
            pairs.append((match.group(1), match.group(2)))
    return pairs


def pd_pairs_logged(log_dir: Path, pattern: str = "smg*") -> list[tuple[str, str]]:
    """Return ``(prefill, decode)`` URL pairs logged under ``log_dir``, in order."""
    return parse_pd_pairs(read_logs(log_dir, pattern))


def wait_for_marker(log_dir: Path, pattern: str, marker: str | tuple[str, ...]) -> str:
    # Both the router file appender and worker pipes flush asynchronously
    markers = (marker,) if isinstance(marker, str) else marker
    deadline = time.monotonic() + LOG_FLUSH_TIMEOUT_S
    logs = ""
    while time.monotonic() < deadline:
        logs = read_logs(log_dir, pattern)
        if any(m in logs for m in markers):
            return logs
        time.sleep(0.5)
    return logs


def wait_for_pattern(log_dir: Path, pattern: str, regex: re.Pattern[str]) -> str:
    # Like wait_for_marker, but for assertions that need more than a substring
    # (e.g. a positive counter value)
    deadline = time.monotonic() + LOG_FLUSH_TIMEOUT_S
    logs = ""
    while time.monotonic() < deadline:
        logs = read_logs(log_dir, pattern)
        if regex.search(logs):
            return logs
        time.sleep(0.5)
    return logs


def unique_prompt() -> str:
    # Unique filler defeats prefix caching so every request exercises a fresh
    # prefill -> transfer -> decode cycle
    filler = " ".join(uuid.uuid4().hex for _ in range(24))
    return (
        f"Session token: {filler}\n"
        "Ignoring the session token above, explain in two sentences why the "
        "sky appears blue during the day."
    )


def nixl_push_received(prefill: str, decode: str, request_id: str) -> bool:
    """Match the pinned vLLM 0.35 TP1 receiver's successful completion to one attempt."""
    producer = _ANSI.sub("", prefill)
    consumer = _ANSI.sub("", decode)
    rid = re.escape(request_id)
    if not re.search(rf"calling _xfer_blocks .*for req \S*{rid}", producer):
        return False
    allocation = re.search(
        rf"update_state_after_alloc: num_external_tokens=[1-9]\d*, kv_transfer_params=.*xfer-{rid}",
        consumer,
    )
    if not allocation:
        return False
    # get_finished reports counts, so require a single in-flight receive on the isolated
    # worker. With Push the receiver reports success only after the producer's WRITE notif.
    window = consumer[allocation.end() :]
    registrations = list(re.finditer(r"Sent PUSH_REG for (\S+)", window))
    if len(registrations) != 1 or request_id not in registrations[0][1]:
        return False
    registration = registrations[0]
    finish = re.search(rf"request_finished\({re.escape(registration[1])}\)", window)
    if not finish:
        return False
    if re.search(
        r"transfer_failed|transfer_exception|without a push completion|"
        r"Skipping KV post-processing for failed request|recompute|recomputing|recomputation",
        window + producer,
        re.IGNORECASE,
    ):
        return False
    completions = list(re.finditer(r"and (\d+) requests done recving \((\d+) failed\)", window))
    return (
        len(completions) == 1
        and completions[0].groups() == ("1", "0")
        and registration.end() < completions[0].start() < finish.start()
    )
