"""Unit tests for the lifecycle helpers the Rust servicer launchers share."""

from __future__ import annotations

import asyncio
import contextlib
import logging
import multiprocessing
import os
import signal
import socket
import subprocess
import sys
import threading
import time
import types

import pytest
from smg_grpc_servicer import rust_lifecycle


def test_a_local_directory_is_the_tokenizer_directory(tmp_path):
    assert rust_lifecycle.resolve_tokenizer_dir(str(tmp_path)) == str(tmp_path)


def test_a_cached_snapshot_counts_only_once_it_holds_a_tokenizer(tmp_path, monkeypatch):
    """The engine downloads the same repo in parallel; a snapshot it has
    started (config present, tokenizer not yet) must not satisfy the local
    lookup, the Hub attempt that follows fetches the tokenizer files."""
    snapshot = tmp_path / "snapshot"
    snapshot.mkdir()
    (snapshot / "config.json").write_text("{}")
    calls: list[bool] = []

    def fake_snapshot_download(repo, revision=None, allow_patterns=None, local_files_only=False):
        calls.append(local_files_only)
        assert "*.json" in allow_patterns and "*.safetensors" not in str(allow_patterns)
        if not local_files_only:
            (snapshot / "tokenizer.json").write_text("{}")
        return str(snapshot)

    monkeypatch.setitem(
        sys.modules,
        "huggingface_hub",
        types.SimpleNamespace(snapshot_download=fake_snapshot_download),
    )
    assert rust_lifecycle.resolve_tokenizer_dir("org/model") == str(snapshot)
    assert calls == [True, False]

    # Once the tokenizer is cached the local lookup is enough.
    calls.clear()
    assert rust_lifecycle.resolve_tokenizer_dir("org/model") == str(snapshot)
    assert calls == [True]


def test_an_unresolvable_tokenizer_is_none(tmp_path, monkeypatch):
    def failing(*args, **kwargs):
        raise OSError("offline")

    monkeypatch.setitem(
        sys.modules, "huggingface_hub", types.SimpleNamespace(snapshot_download=failing)
    )
    assert rust_lifecycle.resolve_tokenizer_dir("org/missing") is None


@pytest.mark.parametrize("name", ["tokenizer.json", "tokenizer.model", "x.tiktoken", "vocab.json"])
def test_holds_tokenizer_recognises_each_loader_input(tmp_path, name):
    assert not rust_lifecycle.holds_tokenizer(str(tmp_path))
    (tmp_path / name).write_text("")
    assert rust_lifecycle.holds_tokenizer(str(tmp_path))


class _PopenAsSpawned:
    """A ``multiprocessing``-shaped view over a ``Popen`` for the lifecycle helpers."""

    def __init__(self, popen: subprocess.Popen):
        self._popen = popen

    @property
    def pid(self) -> int:
        return self._popen.pid

    @property
    def exitcode(self) -> int | None:
        return self._popen.poll()

    def join(self, timeout: float | None = None) -> None:
        try:
            self._popen.wait(timeout)
        except subprocess.TimeoutExpired:
            pass

    def terminate(self) -> None:
        self._popen.terminate()

    def kill(self) -> None:
        self._popen.kill()


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    try:
        with open(f"/proc/{pid}/stat") as stat:  # a zombie is as dead as we need
            return stat.read().rsplit(")", 1)[1].split()[0] != "Z"
    except (FileNotFoundError, ProcessLookupError):
        return False  # reaped: before the open (ENOENT), or between it and the read (ESRCH)


# Every wait below is a poll that ends at its event; the bound only catches a
# hang, so it is generous: a spawn or an exit that is slow on a loaded host
# must not fail a test whose behaviour is unaffected.
_PATIENCE_SECS = 60.0


def _worker_pid(pid_file, launcher: subprocess.Popen) -> int:
    """The pid the launcher wrote once it spawned its worker; a launcher that
    exits before that fails the test at once instead of at the bound."""
    deadline = time.monotonic() + _PATIENCE_SECS
    while True:
        # Polled before the read: an exit seen here wrote all it would, so a
        # launcher that writes its pid and exits between the two is not
        # reported as one that never spawned its worker.
        code = launcher.poll()
        if pid_file.exists() and pid_file.read_text().strip():
            return int(pid_file.read_text())
        assert code is None, f"the launcher exited with {code} before it spawned its worker"
        assert time.monotonic() < deadline, "the launcher never spawned its worker"
        time.sleep(0.05)


def _exit_when(go_file, code: int) -> str:
    """The tail of a launcher's command: it exits with ``code`` once the test
    creates ``go_file``, so the test says when a core goes, not a timer that a
    loaded host can outrun. The wait ends on its own at the workers' 300 s
    lifetime, so a test that fails before it creates the file (and every wait
    in this file gives up at the patience bound, well before) leaves no
    launcher polling for ever."""
    return f"until [ -e {go_file} ] || (( SECONDS >= 300 )); do sleep 0.02; done; exit {code}"


def _wait_dead(pid: int, what: str) -> None:
    deadline = time.monotonic() + _PATIENCE_SECS
    while _alive(pid):
        assert time.monotonic() < deadline, f"the {what} outlived the engine cleanup"
        time.sleep(0.05)


def test_kill_reaches_the_workers_the_engine_spawned(tmp_path):
    """A kill of the headless engine also kills the workers it spawned, while
    everything stays in the launcher's process group."""
    pid_file = tmp_path / "worker.pid"
    launcher = subprocess.Popen(["bash", "-c", f"sleep 300 & echo $! > {pid_file}; wait"])
    worker_pid = _worker_pid(pid_file, launcher)
    engine = rust_lifecycle.EngineProcess(_PopenAsSpawned(launcher))
    assert os.getpgid(launcher.pid) == os.getpgid(0)
    assert engine.poll() is None  # tracks the worker

    engine.kill()

    assert engine.wait(timeout=_PATIENCE_SECS) == -signal.SIGKILL
    _wait_dead(worker_pid, "worker")


def test_cleanup_after_the_engine_exited_kills_the_workers_it_left(tmp_path):
    """An engine that crashed leaves re-parented workers; terminate_engine
    kills the ones it had seen while the engine was alive."""
    pid_file, go = tmp_path / "worker.pid", tmp_path / "go"
    launcher = subprocess.Popen(
        ["bash", "-c", f"sleep 300 & echo $! > {pid_file}; {_exit_when(go, 3)}"]
    )
    worker_pid = _worker_pid(pid_file, launcher)
    engine = rust_lifecycle.EngineProcess(_PopenAsSpawned(launcher))
    assert engine.poll() is None  # tracks the worker while the launcher lives
    go.touch()
    assert engine.wait(timeout=_PATIENCE_SECS) == 3
    assert _alive(worker_pid)

    rust_lifecycle.terminate_engine(engine)

    _wait_dead(worker_pid, "orphaned worker")


def test_a_recycled_pid_is_not_killed(tmp_path):
    """Only a tracked process whose start time still matches is signalled."""
    launcher = subprocess.Popen(["sleep", "300"])
    engine = rust_lifecycle.EngineProcess(_PopenAsSpawned(launcher))
    engine.track()
    engine._descendants[launcher.pid] = "not-its-start-time"
    assert engine.kill_descendants() == 0
    assert _alive(launcher.pid)
    launcher.kill()
    launcher.wait()


class _ManagerOf:
    """vLLM's process manager as the group sees it, over spawned-shaped launchers."""

    def __init__(self, launchers: list[subprocess.Popen]):
        self.processes = [_PopenAsSpawned(launcher) for launcher in launchers]
        self.shutdowns: list[float | None] = []

    def shutdown(self, timeout: float | None = None) -> None:
        self.shutdowns.append(timeout)
        for process in self.processes:
            if process.exitcode is None:
                process.terminate()


def test_group_kill_reaches_the_workers_of_every_core(tmp_path):
    """Each engine core's workers are tracked and killed with it, as for the
    single spawned engine."""
    pid_files = [tmp_path / "a.pid", tmp_path / "b.pid"]
    launchers = [
        subprocess.Popen(["bash", "-c", f"sleep 300 & echo $! > {pid_file}; wait"])
        for pid_file in pid_files
    ]
    workers = [_worker_pid(pid_file, launcher) for pid_file, launcher in zip(pid_files, launchers)]
    engines = rust_lifecycle.EngineProcessGroup(_ManagerOf(launchers))
    assert engines.pids == [launcher.pid for launcher in launchers]
    assert engines.poll() is None  # tracks every core's workers

    engines.kill()

    assert engines.wait(timeout=_PATIENCE_SECS) == -signal.SIGKILL
    for worker in workers:
        _wait_dead(worker, "worker")


def test_one_cores_exit_ends_the_group_and_the_cleanup_reaps_every_worker(tmp_path):
    """A core that exits takes the engine down: the manager shuts the other
    cores down and `terminate_engine` kills the workers they left."""
    pid_files, go = [tmp_path / "a.pid", tmp_path / "b.pid"], tmp_path / "go"
    launchers = [
        subprocess.Popen(
            ["bash", "-c", f"sleep 300 & echo $! > {pid_files[0]}; {_exit_when(go, 3)}"]
        ),
        subprocess.Popen(["bash", "-c", f"sleep 300 & echo $! > {pid_files[1]}; wait"]),
    ]
    workers = [_worker_pid(pid_file, launcher) for pid_file, launcher in zip(pid_files, launchers)]
    manager = _ManagerOf(launchers)
    engines = rust_lifecycle.EngineProcessGroup(manager)
    assert engines.poll() is None
    go.touch()
    deadline = time.monotonic() + _PATIENCE_SECS
    while engines.poll() is None:
        assert time.monotonic() < deadline, "the first core never exited"
        time.sleep(0.05)
    assert engines.poll() == 3 and manager.shutdowns == [None]
    # The first exit code; the sibling was terminated.
    assert engines.wait(timeout=_PATIENCE_SECS) == 3

    rust_lifecycle.terminate_engine(engines)

    for worker in workers:
        _wait_dead(worker, "orphaned worker")


# ── tracked from the spawn: a worker orphaned before the next pass ─────────────


def test_the_workers_an_engine_has_at_its_spawn_are_tracked_before_any_poll(tmp_path, monkeypatch):
    """The handle's construction is the first pass: a core that exits before
    the supervisor's first poll, right after it spawned its workers, still has
    them cleaned up. With the interval's passes off, that pass is the only one
    that can have seen the worker."""
    monkeypatch.setattr(rust_lifecycle, "TRACK_INTERVAL_SECS", 3600.0)
    pid_file, go = tmp_path / "worker.pid", tmp_path / "go"
    launcher = subprocess.Popen(
        ["bash", "-c", f"sleep 300 & echo $! > {pid_file}; {_exit_when(go, 3)}"]
    )
    worker_pid = _worker_pid(pid_file, launcher)

    engine = rust_lifecycle.EngineProcess(_PopenAsSpawned(launcher))

    assert worker_pid in engine._descendants
    go.touch()
    assert engine.wait(timeout=_PATIENCE_SECS) == 3  # no poll before the exit
    assert _alive(worker_pid)
    rust_lifecycle.terminate_engine(engine)
    _wait_dead(worker_pid, "orphaned worker")


def _spawns_on(spawn, pid_file) -> str:
    """The head of a launcher's command: it spawns its worker once the test
    creates ``spawn``, so a worker can appear after a pass."""
    return f"until [ -e {spawn} ]; do sleep 0.02; done; sleep 300 & echo $! > {pid_file}"


class _ServerOf:
    """The Rust server as ``supervise`` sees it: running without an error,
    connected to its engine when the test says so."""

    def __init__(self):
        self.engine_ready = False
        self.last_error = None
        self.running = True
        self.events: list[str] = []

    def set_serving(self, serving: bool) -> None:
        self.events.append(f"serving:{serving}")

    def stop(self, timeout: float) -> None:
        self.events.append("stop")


def test_the_engines_connection_takes_a_pass_before_the_servicer_serves(tmp_path, monkeypatch):
    """A worker spawned during the engine's start, after its handle was built,
    is recorded when the server reports the engine connected (its start is
    over, its workers exist): a core that exits right after still has the
    worker cleaned up at the end of the supervision, with the interval's
    passes off."""
    monkeypatch.setattr(rust_lifecycle, "TRACK_INTERVAL_SECS", 3600.0)
    pid_file, go, spawn = tmp_path / "worker.pid", tmp_path / "go", tmp_path / "spawn"
    launcher = subprocess.Popen(
        ["bash", "-c", f"{_spawns_on(spawn, pid_file)}; {_exit_when(go, 3)}"]
    )
    engine = rust_lifecycle.EngineProcess(_PopenAsSpawned(launcher))
    server = _ServerOf()

    async def run() -> tuple[int, int]:
        supervision = asyncio.create_task(
            rust_lifecycle.supervise(
                server,
                engine,
                drain_secs=0.0,
                stop_timeout=0.1,
                stop_event=asyncio.Event(),
                poll_secs=0.01,
            )
        )
        await asyncio.sleep(0.05)  # the supervisor's first polls, with no worker to see
        spawn.touch()
        worker_pid = await asyncio.to_thread(_worker_pid, pid_file, launcher)
        assert worker_pid not in engine._descendants
        server.engine_ready = True
        deadline = time.monotonic() + _PATIENCE_SECS
        while worker_pid not in engine._descendants:
            assert time.monotonic() < deadline, "the connection took no pass"
            await asyncio.sleep(0.01)
        go.touch()
        return worker_pid, await supervision

    worker_pid, code = asyncio.run(run())

    assert code == 1  # the engine exited
    assert server.events == ["serving:False", "stop"]
    _wait_dead(worker_pid, "orphaned worker")


def test_a_cores_exit_takes_a_pass_before_the_other_cores_are_shut_down(tmp_path, monkeypatch):
    """The exit that ends the group shuts the other cores down over their
    descendants as of then, as an explicit terminate does: a worker a sibling
    spawned after the last pass is reached by the cleanup, with the interval's
    passes off."""
    monkeypatch.setattr(rust_lifecycle, "TRACK_INTERVAL_SECS", 3600.0)
    pid_files = [tmp_path / "a.pid", tmp_path / "b.pid"]
    go, spawn = tmp_path / "go", tmp_path / "spawn"
    launchers = [
        subprocess.Popen(
            ["bash", "-c", f"sleep 300 & echo $! > {pid_files[0]}; {_exit_when(go, 3)}"]
        ),
        subprocess.Popen(["bash", "-c", f"{_spawns_on(spawn, pid_files[1])}; wait"]),
    ]
    first_worker = _worker_pid(pid_files[0], launchers[0])
    manager = _ManagerOf(launchers)
    engines = rust_lifecycle.EngineProcessGroup(manager)
    assert engines.poll() is None
    spawn.touch()
    late_worker = _worker_pid(pid_files[1], launchers[1])
    assert first_worker in engines._engines[0]._descendants  # the pass at construction
    assert late_worker not in engines._engines[1]._descendants

    go.touch()
    deadline = time.monotonic() + _PATIENCE_SECS
    while engines.poll() is None:
        assert time.monotonic() < deadline, "the first core never exited"
        time.sleep(0.05)

    assert manager.shutdowns == [None]
    assert late_worker in engines._engines[1]._descendants  # the pass before the shutdown
    assert engines.wait(timeout=_PATIENCE_SECS) == 3
    rust_lifecycle.terminate_engine(engines)
    for worker in (first_worker, late_worker):
        _wait_dead(worker, "orphaned worker")


class _FakeRank:
    """A ``multiprocessing``-shaped scheduler process this process started."""

    def __init__(self, pid: int, *, stubborn: bool = False):
        self.pid = pid
        self.exitcode: int | None = None
        self.events: list[str] = []
        self._stubborn = stubborn  # ignores SIGTERM; only a kill ends it

    def is_alive(self) -> bool:
        return self.exitcode is None

    def terminate(self) -> None:
        self.events.append("terminate")
        if not self._stubborn:
            self.exitcode = -signal.SIGTERM

    def kill(self) -> None:
        self.events.append("kill")
        self.exitcode = -signal.SIGKILL

    def join(self, timeout=None) -> None:
        self.events.append("join")


def _signals(rank: _FakeRank) -> list[str]:
    return [event for event in rank.events if event != "join"]


def test_scheduler_processes_shutdown_terminates_then_kills_what_stays():
    """Every live process gets SIGTERM; one that outlives the grace period is
    killed; one that had already exited is left alone."""
    ranks = [_FakeRank(1), _FakeRank(2, stubborn=True), _FakeRank(3)]
    ranks[2].exitcode = 0
    manager = rust_lifecycle.SchedulerProcesses(ranks, grace_secs=0.01)
    assert manager.pids == [1, 2, 3]

    manager.shutdown()

    assert [_signals(rank) for rank in ranks] == [["terminate"], ["terminate", "kill"], []]
    assert all(rank.exitcode is not None for rank in ranks)


def test_scheduler_processes_wait_for_the_ready_reports_on_a_thread(caplog):
    """The ready wait runs off the caller's thread and logs its outcome: the
    count when every process reported, the error when the start failed."""
    threads: list[threading.Thread] = []

    def ready():
        threads.append(threading.current_thread())

    manager = rust_lifecycle.SchedulerProcesses([_FakeRank(1), _FakeRank(2)], ready=ready)
    with caplog.at_level("INFO", logger=rust_lifecycle.logger.name):
        thread = manager.watch_ready("test scheduler")
        assert thread is not None
        thread.join(5)
    assert threads == [thread] and thread is not threading.main_thread()
    assert "test scheduler: 2 scheduler process(es) ready" in caplog.text
    assert manager.ready_error is None

    def failing_ready():
        raise RuntimeError("rank 1 died")

    failing = rust_lifecycle.SchedulerProcesses([_FakeRank(1)], ready=failing_ready)
    with caplog.at_level("ERROR", logger=rust_lifecycle.logger.name):
        failing.watch_ready("test scheduler").join(5)
    assert str(failing.ready_error) == "rank 1 died"
    assert "test scheduler: the scheduler processes did not start: rank 1 died" in caplog.text
    # No ready wait: nothing to watch.
    assert rust_lifecycle.SchedulerProcesses([_FakeRank(1)]).watch_ready("x") is None


def test_wait_for_ready_reports_reads_one_report_per_pipe():
    pipes = [multiprocessing.Pipe(duplex=False) for _ in range(2)]
    ranks = [_FakeRank(1), _FakeRank(2)]
    for index, (_reader, writer) in enumerate(pipes):
        writer.send({"status": "ready", "rank": index})
    reports = rust_lifecycle.wait_for_ready_reports(
        [reader for reader, _writer in pipes], ranks, poll_secs=0.01
    )
    assert reports == [{"status": "ready", "rank": 0}, {"status": "ready", "rank": 1}]


def test_wait_for_ready_reports_notices_a_failed_start():
    """A process that died before reporting, a closed pipe, and a report that
    is not `ready` each end the wait with the reason."""
    reader, writer = multiprocessing.Pipe(duplex=False)
    dead = _FakeRank(7)
    dead.exitcode = -signal.SIGKILL
    with pytest.raises(RuntimeError, match="process 7 exited with -9 before it was ready"):
        rust_lifecycle.wait_for_ready_reports([reader], [dead], poll_secs=0.01)

    reader, writer = multiprocessing.Pipe(duplex=False)
    writer.close()
    with pytest.raises(RuntimeError, match="process 8 closed its pipe before it was ready"):
        rust_lifecycle.wait_for_ready_reports([reader], [_FakeRank(8)], poll_secs=0.01)

    reader, writer = multiprocessing.Pipe(duplex=False)
    writer.send({"status": "error"})
    with pytest.raises(RuntimeError, match="process 0 failed to start"):
        rust_lifecycle.wait_for_ready_reports([reader], [_FakeRank(9)], poll_secs=0.01)


def test_a_fault_ends_the_group_and_shuts_the_other_processes_down():
    """`fault` reports a failure a process signalled out of band: the next poll
    returns the code and terminates the processes still alive; the fault is
    the group's exit code even when a process exits with another one later."""
    ranks = [_FakeRank(1), _FakeRank(2)]
    group = rust_lifecycle.EngineProcessGroup(
        rust_lifecycle.SchedulerProcesses(ranks, grace_secs=0.01)
    )
    assert group.poll() is None

    group.fault(1)

    assert group.poll() == 1
    assert [_signals(rank) for rank in ranks] == [["terminate"], ["terminate"]]
    assert group.wait() == 1
    ranks[0].exitcode = 3
    assert group.poll() == 1
    group.fault(5)  # a second report changes nothing
    assert group.poll() == 1


def test_a_fault_signal_ends_the_group_instead_of_the_process(caplog):
    """The handler `on_fault_signal` installs turns the signal into a fault of
    the group (the signal's default disposition would end this process); it
    can only be installed on the main thread."""
    ranks = [_FakeRank(1), _FakeRank(2)]
    group = rust_lifecycle.EngineProcessGroup(
        rust_lifecycle.SchedulerProcesses(ranks, grace_secs=0.01)
    )
    previous = signal.getsignal(signal.SIGUSR2)
    try:
        assert rust_lifecycle.on_fault_signal(group, signal.SIGUSR2, what="test scheduler")
        with caplog.at_level("ERROR", logger=rust_lifecycle.logger.name):
            signal.raise_signal(signal.SIGUSR2)
        assert group.poll() == 1
        assert [_signals(rank) for rank in ranks] == [["terminate"], ["terminate"]]
        assert (
            "test scheduler: a scheduler process signalled a failure "
            f"(signal {int(signal.SIGUSR2)}); stopping" in caplog.text
        )

        other = rust_lifecycle.EngineProcessGroup(
            rust_lifecycle.SchedulerProcesses([_FakeRank(3)], grace_secs=0.01)
        )
        installed: list[bool] = []
        thread = threading.Thread(
            target=lambda: installed.append(
                rust_lifecycle.on_fault_signal(other, signal.SIGUSR2, what="off the main thread")
            )
        )
        thread.start()
        thread.join(5)
        assert installed == [False]
        signal.raise_signal(signal.SIGUSR2)  # still the first group's handler
        assert other.poll() is None
    finally:
        signal.signal(signal.SIGUSR2, previous if previous is not None else signal.SIG_DFL)


def test_a_failed_ready_wait_ends_the_group():
    """A start that fails after the processes are up (a report that is not
    `ready`, a rank that died) is a fault of the group, not only a log line:
    the next poll returns 1 and the live processes are terminated, so the
    supervisor exits instead of reporting the engine alive until its ceiling."""
    ranks = [_FakeRank(1), _FakeRank(2)]
    manager = rust_lifecycle.SchedulerProcesses(
        ranks, ready=lambda: (_ for _ in ()).throw(RuntimeError("rank 2 reported an error"))
    )
    group = rust_lifecycle.EngineProcessGroup(manager)

    manager.watch_ready("test scheduler", on_failure=group.fault).join(5)

    assert str(manager.ready_error) == "rank 2 reported an error"
    assert group.poll() == 1
    assert [_signals(rank) for rank in ranks] == [["terminate"], ["terminate"]]


def test_a_fault_latch_carries_a_signal_sent_before_the_group_exists(caplog):
    """The handlers go in before the first process starts, so they target a
    latch: a signal that arrives before the group is attached ends the group
    the moment it is; one after the attach goes straight through."""
    latch = rust_lifecycle.FaultLatch()
    previous = signal.getsignal(signal.SIGUSR2)
    try:
        assert rust_lifecycle.on_fault_signal(latch, signal.SIGUSR2, what="test scheduler")
        with caplog.at_level("ERROR", logger=rust_lifecycle.logger.name):
            signal.raise_signal(signal.SIGUSR2)
        ranks = [_FakeRank(1), _FakeRank(2)]
        group = rust_lifecycle.EngineProcessGroup(
            rust_lifecycle.SchedulerProcesses(ranks, grace_secs=0.01)
        )
        assert group.poll() is None
        assert latch.attach(group) is group
        assert group.poll() == 1
        assert [_signals(rank) for rank in ranks] == [["terminate"], ["terminate"]]

        later = rust_lifecycle.EngineProcessGroup(
            rust_lifecycle.SchedulerProcesses([_FakeRank(3)], grace_secs=0.01)
        )
        rust_lifecycle.FaultLatch().attach(later)
        assert later.poll() is None  # nothing was reported to that latch
        attached = rust_lifecycle.FaultLatch()
        attached.attach(later)
        attached.fault(4)
        assert later.poll() == 4
    finally:
        signal.signal(signal.SIGUSR2, previous if previous is not None else signal.SIG_DFL)


def test_ensure_spawn_start_method_forces_spawn_only_when_it_is_not_set(monkeypatch, caplog):
    """The engine's own setup sets the start method; the guard only acts, with
    a warning, when a version stops doing so (a fork from a process running
    the Rust server's threads can deadlock the child)."""
    calls: list[tuple] = []
    monkeypatch.setattr(
        rust_lifecycle.multiprocessing, "get_start_method", lambda allow_none=False: "spawn"
    )
    monkeypatch.setattr(
        rust_lifecycle.multiprocessing,
        "set_start_method",
        lambda method, force=False: calls.append((method, force)),
    )
    rust_lifecycle.ensure_spawn_start_method("test scheduler")
    assert calls == []

    monkeypatch.setattr(
        rust_lifecycle.multiprocessing, "get_start_method", lambda allow_none=False: None
    )
    with caplog.at_level("WARNING", logger=rust_lifecycle.logger.name):
        rust_lifecycle.ensure_spawn_start_method("test scheduler")
    assert calls == [("spawn", True)]
    assert "test scheduler: the multiprocessing start method was not spawn; setting it" in (
        caplog.text
    )


# ── the launcher knobs (smg-lab #292) ──────────────────────────────────────────


def test_env_float_names_the_variable_on_a_value_it_cannot_use():
    ConfigError = rust_lifecycle.ServicerConfigError
    assert rust_lifecycle.env_float("X_DRAIN", 5.0, environ={}) == 5.0
    assert rust_lifecycle.env_float("X_DRAIN", 5.0, environ={"X_DRAIN": " "}) == 5.0
    assert rust_lifecycle.env_float("X_DRAIN", 5.0, environ={"X_DRAIN": "2.5"}) == 2.5
    with pytest.raises(ConfigError, match="X_DRAIN='abc' is not a number"):
        rust_lifecycle.env_float("X_DRAIN", 5.0, environ={"X_DRAIN": "abc"})
    with pytest.raises(ConfigError, match="X_DRAIN='-5' must be at least 0"):
        rust_lifecycle.env_float("X_DRAIN", 5.0, environ={"X_DRAIN": "-5"}, minimum=0.0)
    with pytest.raises(ConfigError, match="X_START='-1' must be greater than 0"):
        rust_lifecycle.env_float("X_START", 1.0, environ={"X_START": "-1"}, positive=True)
    with pytest.raises(ConfigError, match="X_START='nan' is not a finite number"):
        rust_lifecycle.env_float("X_START", 1.0, environ={"X_START": "nan"})
    assert issubclass(ConfigError, ValueError)


def test_env_int_takes_a_whole_number_and_refuses_a_fraction():
    ConfigError = rust_lifecycle.ServicerConfigError
    assert rust_lifecycle.env_int("X_RATE", 2000, environ={}) == 2000
    assert rust_lifecycle.env_int("X_RATE", 2000, environ={"X_RATE": " "}) == 2000
    assert rust_lifecycle.env_int("X_RATE", 2000, environ={"X_RATE": "0"}, minimum=0) == 0
    assert rust_lifecycle.env_int("X_RATE", 2000, environ={"X_RATE": "1500"}) == 1500
    with pytest.raises(ConfigError, match="X_RATE='0.5' is not a whole number"):
        rust_lifecycle.env_int("X_RATE", 2000, environ={"X_RATE": "0.5"})
    with pytest.raises(ConfigError, match="X_RATE='abc' is not a whole number"):
        rust_lifecycle.env_int("X_RATE", 2000, environ={"X_RATE": "abc"})
    with pytest.raises(ConfigError, match="X_RATE='-1' must be at least 0"):
        rust_lifecycle.env_int("X_RATE", 2000, environ={"X_RATE": "-1"}, minimum=0)


def test_env_port_takes_a_port_or_none_and_refuses_the_rest():
    ConfigError = rust_lifecycle.ServicerConfigError
    assert rust_lifecycle.env_port("X_PORT", environ={}) is None
    assert rust_lifecycle.env_port("X_PORT", environ={"X_PORT": "0"}) is None
    assert rust_lifecycle.env_port("X_PORT", environ={"X_PORT": "24321"}) == 24321
    with pytest.raises(ConfigError, match="X_PORT='abc' is not a port number"):
        rust_lifecycle.env_port("X_PORT", environ={"X_PORT": "abc"})
    with pytest.raises(ConfigError, match="X_PORT='70000' must be between 1 and 65535"):
        rust_lifecycle.env_port("X_PORT", environ={"X_PORT": "70000"})


def test_prepare_socket_dir_creates_the_directory_and_refuses_a_file(tmp_path):
    ConfigError = rust_lifecycle.ServicerConfigError
    created = rust_lifecycle.prepare_socket_dir(str(tmp_path / "sockets"))
    assert os.path.isdir(created) and (os.stat(created).st_mode & 0o777) == 0o700
    assert rust_lifecycle.prepare_socket_dir(created) == created
    a_file = tmp_path / "a-file"
    a_file.write_text("not a directory")
    with pytest.raises(ConfigError, match="SMG_ZMQ_SOCKET_DIR=.*exists and is not a directory"):
        rust_lifecycle.prepare_socket_dir(str(a_file))
    with pytest.raises(ConfigError, match="SMG_ZMQ_SOCKET_DIR=.*cannot be created"):
        rust_lifecycle.prepare_socket_dir(str(a_file / "below"))


def test_read_launcher_knobs_reads_every_knob_once_with_its_default(tmp_path):
    names = dict(
        handshake_port_env="X_HS",
        drain_secs_env="X_DRAIN",
        startup_timeout_secs_env="X_START",
        startup_ceiling_secs_env="X_CEIL",
        silence_timeout_secs_env="X_SILENCE",
        prefill_tokens_per_sec_env="X_PREFILL",
    )
    socket_dir = {"SMG_ZMQ_SOCKET_DIR": str(tmp_path / "sockets")}
    knobs = rust_lifecycle.read_launcher_knobs(**names, environ=socket_dir)
    assert knobs == rust_lifecycle.LauncherKnobs(
        handshake_port=None,
        drain_secs=rust_lifecycle.DEFAULT_DRAIN_SECS,
        startup_timeout_secs=rust_lifecycle.DEFAULT_STARTUP_TIMEOUT_SECS,
        startup_ceiling_secs=rust_lifecycle.DEFAULT_STARTUP_CEILING_SECS,
        silence_timeout_secs=rust_lifecycle.DEFAULT_SILENCE_TIMEOUT_SECS,
        prefill_tokens_per_sec=rust_lifecycle.DEFAULT_PREFILL_TOKENS_PER_SEC,
        socket_dir=str(tmp_path / "sockets"),
    )
    assert os.path.isdir(tmp_path / "sockets")
    knobs = rust_lifecycle.read_launcher_knobs(
        **names,
        socket_dir=str(tmp_path / "given"),
        environ={
            "X_HS": "24321",
            "X_DRAIN": "0",
            "X_START": "42",
            "X_CEIL": "0",
            "X_SILENCE": "900",
            "X_PREFILL": "1000",
            **socket_dir,
        },
    )
    assert (knobs.handshake_port, knobs.drain_secs) == (24321, 0.0)
    assert (knobs.startup_timeout_secs, knobs.startup_ceiling_secs) == (42.0, 0.0)
    assert (knobs.silence_timeout_secs, knobs.prefill_tokens_per_sec) == (900.0, 1000)
    assert isinstance(knobs.prefill_tokens_per_sec, int)
    assert knobs.socket_dir == str(tmp_path / "given") and os.path.isdir(knobs.socket_dir)
    for name, value, text in [
        ("X_HS", "70000", "must be between 1 and 65535"),
        ("X_HS", "abc", "is not a port number"),
        ("X_DRAIN", "-5", "must be at least 0"),
        ("X_DRAIN", "abc", "is not a number"),
        ("X_START", "abc", "is not a number"),
        ("X_START", "-1", "must be greater than 0"),
        ("X_CEIL", "-1", "must be at least 0"),
        ("X_SILENCE", "0", "must be greater than 0"),
        ("X_SILENCE", "abc", "is not a number"),
        ("X_PREFILL", "-1", "must be at least 0"),
        ("X_PREFILL", "0.5", "is not a whole number"),
    ]:
        with pytest.raises(rust_lifecycle.ServicerConfigError, match=f"{name}='{value}' {text}"):
            rust_lifecycle.read_launcher_knobs(**names, environ={name: value, **socket_dir})


def test_read_servicer_tls_reads_the_listeners_tls_or_none():
    assert rust_lifecycle.read_servicer_tls({}) is None
    assert rust_lifecycle.read_servicer_tls({"SMG_SERVICER_TLS_CERT_PATH": "  "}) is None
    needed = {
        "SMG_SERVICER_TLS_CERT_PATH": "/tls/chain.pem",
        "SMG_SERVICER_TLS_KEY_PATH": "/tls/key.pem",
        "SMG_SERVICER_TLS_CA_CERT_PATHS": "/tls/roots.pem",
        "SMG_SERVICER_TLS_CALLERS": "spiffe://example/router=/pkg.Engine/Generate",
    }
    assert rust_lifecycle.read_servicer_tls(needed) == {
        "cert_path": "/tls/chain.pem",
        "key_path": "/tls/key.pem",
        "ca_cert_paths": ["/tls/roots.pem"],
        "deny_list_path": None,
        "allow_list_path": None,
        "callers": [("spiffe://example/router", ["/pkg.Engine/Generate"])],
    }
    # Several roots, several rules, a client that may call nothing, and the
    # two lists.
    read = rust_lifecycle.read_servicer_tls(
        {
            **needed,
            "SMG_SERVICER_TLS_CA_CERT_PATHS": "/tls/a.pem, /tls/b.pem",
            "SMG_SERVICER_TLS_CALLERS": (
                "spiffe://example/router=/pkg.Engine/Generate,/pkg.Engine/Abort; "
                "spiffe://example/probe/*=/pkg.Engine/HealthCheck;spiffe://example/idle;"
            ),
            "SMG_SERVICER_TLS_DENY_LIST_PATH": "/tls/deny.txt",
            "SMG_SERVICER_TLS_ALLOW_LIST_PATH": "/tls/allow.txt",
        }
    )
    assert read["ca_cert_paths"] == ["/tls/a.pem", "/tls/b.pem"]
    assert read["callers"] == [
        ("spiffe://example/router", ["/pkg.Engine/Generate", "/pkg.Engine/Abort"]),
        ("spiffe://example/probe/*", ["/pkg.Engine/HealthCheck"]),
        ("spiffe://example/idle", []),
    ]
    assert (read["deny_list_path"], read["allow_list_path"]) == ("/tls/deny.txt", "/tls/allow.txt")


def test_refuse_servicer_tls_refuses_a_server_that_reads_no_tls():
    """A server that does not read the TLS variables would come up in plain
    text. One variable set is enough to refuse it, in words that name the
    variable and say what to do."""
    refuse = rust_lifecycle.refuse_servicer_tls
    refuse("the Python servicer", environ={})
    refuse("the Python servicer", environ={"SMG_SERVICER_TLS_CERT_PATH": "  "})
    for name in rust_lifecycle.TLS_ENVS:
        with pytest.raises(
            rust_lifecycle.ServicerConfigError,
            match=f"{name} is set, and the Python servicer serves no TLS",
        ) as refused:
            refuse("the Python servicer", environ={name: "/tls/file"})
        assert "--servicer-impl rust" in str(refused.value)
    # A server with no Rust servicer to choose is not told to choose it.
    with pytest.raises(rust_lifecycle.ServicerConfigError) as refused:
        refuse("the MLX servicer", rust_serves=False, environ={"SMG_SERVICER_TLS_CALLERS": "a=/b"})
    assert "--servicer-impl" not in str(refused.value)
    assert "Unset the variable" in str(refused.value)


def test_read_servicer_tls_refuses_a_set_that_would_leave_the_listener_plain():
    """A servicer meant for TLS does not come up plain over a variable that
    was left out: each set that lacks a part is refused by name."""
    needed = {
        "SMG_SERVICER_TLS_CERT_PATH": "/tls/chain.pem",
        "SMG_SERVICER_TLS_KEY_PATH": "/tls/key.pem",
        "SMG_SERVICER_TLS_CA_CERT_PATHS": "/tls/roots.pem",
        "SMG_SERVICER_TLS_CALLERS": "spiffe://example/router=/pkg.Engine/Generate",
    }
    for left_out in needed:
        environ = {name: value for name, value in needed.items() if name != left_out}
        with pytest.raises(rust_lifecycle.ServicerConfigError, match=f"also needs {left_out}$"):
            rust_lifecycle.read_servicer_tls(environ)
    with pytest.raises(
        rust_lifecycle.ServicerConfigError,
        match="SMG_SERVICER_TLS_DENY_LIST_PATH is set, and the servicer's TLS also needs "
        "SMG_SERVICER_TLS_CERT_PATH, SMG_SERVICER_TLS_KEY_PATH, "
        "SMG_SERVICER_TLS_CA_CERT_PATHS, SMG_SERVICER_TLS_CALLERS",
    ):
        rust_lifecycle.read_servicer_tls({"SMG_SERVICER_TLS_DENY_LIST_PATH": "/tls/deny.txt"})
    for name, value, text in [
        ("SMG_SERVICER_TLS_CALLERS", "=/pkg.Engine/Generate", "names no client"),
        ("SMG_SERVICER_TLS_CALLERS", " ; ", "names nothing"),
        ("SMG_SERVICER_TLS_CA_CERT_PATHS", " , ", "names nothing"),
    ]:
        with pytest.raises(rust_lifecycle.ServicerConfigError, match=f"{name}.*{text}"):
            rust_lifecycle.read_servicer_tls({**needed, name: value})


def test_configuration_exit_is_one_error_line_and_exit_code_2(caplog):
    caplog.set_level(logging.ERROR)
    error = rust_lifecycle.ServicerConfigError("X_DRAIN='abc' is not a number")
    exit_ = rust_lifecycle.configuration_exit(error)
    assert isinstance(exit_, SystemExit)
    assert exit_.code == rust_lifecycle.CONFIG_ERROR_EXIT_CODE == 2
    assert "servicer configuration error: X_DRAIN='abc' is not a number" in caplog.text


def test_guarded_exit_ends_a_hung_shutdown_after_the_grace(monkeypatch):
    """The exit over a dead engine is a normal SystemExit first; a shutdown
    that hangs past the grace is ended by the guard with the same code."""
    ended = threading.Event()
    codes: list[int] = []

    def end_process(code: int, grace_secs: float) -> None:
        codes.append(code)
        assert grace_secs == 0.05
        ended.set()

    monkeypatch.setattr(rust_lifecycle, "_end_process", end_process)
    exit_ = rust_lifecycle.guarded_exit(1, grace_secs=0.05)
    assert isinstance(exit_, SystemExit) and exit_.code == 1
    assert ended.wait(5.0) and codes == [1]
    # The guard is a daemon timer: it never keeps a finished interpreter alive.
    guard = [t for t in threading.enumerate() if isinstance(t, threading.Timer)]
    assert all(t.daemon for t in guard)


def test_the_guard_says_it_fired_and_terminates_the_children(monkeypatch, caplog):
    """When the guard ends the process it says so, dumps every thread's stack
    (the cause of the hang, for the next reader) and terminates the children
    the interpreter's own exit would have joined, before ending the process."""
    terminated: list[int] = []
    child = types.SimpleNamespace(pid=4242, terminate=lambda: terminated.append(4242))
    monkeypatch.setattr(rust_lifecycle.multiprocessing, "active_children", lambda: [child])
    dumped: list[bool] = []
    monkeypatch.setattr(
        rust_lifecycle.faulthandler,
        "dump_traceback",
        lambda all_threads=False: dumped.append(all_threads),
    )
    ended: list[int] = []
    monkeypatch.setattr(rust_lifecycle.os, "_exit", ended.append)
    caplog.set_level(logging.ERROR)
    rust_lifecycle._end_process(1, 15.0)
    assert "did not finish within 15 s; ending the process with code 1" in caplog.text
    assert dumped == [True] and terminated == [4242] and ended == [1]


def test_the_guard_ends_the_process_even_when_its_report_fails(monkeypatch):
    """The exit is the last resort: a stack dump that raises (a closed stderr)
    or a child that cannot be terminated never keeps the process alive."""

    def failing_dump(all_threads=False):
        raise RuntimeError("sys.stderr is None")

    monkeypatch.setattr(rust_lifecycle.faulthandler, "dump_traceback", failing_dump)
    child = types.SimpleNamespace(
        pid=4242, terminate=lambda: (_ for _ in ()).throw(OSError("gone"))
    )
    monkeypatch.setattr(rust_lifecycle.multiprocessing, "active_children", lambda: [child])
    ended: list[int] = []
    monkeypatch.setattr(rust_lifecycle.os, "_exit", ended.append)
    rust_lifecycle._end_process(1, 15.0)
    assert ended == [1]


def test_launch_or_stop_stops_the_server_only_when_the_launch_raises():
    events: list[str] = []

    class Server:
        def set_serving(self, serving: bool) -> None:
            events.append(f"serving:{serving}")

        def stop(self, timeout: float) -> None:
            events.append(f"stop:{timeout}")

    server = Server()
    assert asyncio.run(rust_lifecycle.launch_or_stop(server, lambda: "engine")) == "engine"
    assert events == []

    def failing_launch():
        raise RuntimeError("engine would not start")

    with pytest.raises(RuntimeError, match="engine would not start"):
        asyncio.run(rust_lifecycle.launch_or_stop(server, failing_launch))
    assert events == ["serving:False", f"stop:{rust_lifecycle.SERVER_STOP_SECS}"]


def test_launch_or_stop_reports_the_launch_error_when_the_stop_itself_fails(caplog):
    """The stop after a failed launch is best effort, step by step: a server
    that cannot flip its health is still stopped, a server that cannot stop
    is logged, and the launch error is the one that propagates (the entry
    point's exit code depends on its type)."""
    events: list[str] = []

    class Server:
        def __init__(self, *, serving_fails: bool, stop_fails: bool):
            self.serving_fails = serving_fails
            self.stop_fails = stop_fails

        def set_serving(self, serving: bool) -> None:
            events.append(f"serving:{serving}")
            if self.serving_fails:
                raise RuntimeError("health flip failed")

        def stop(self, timeout: float) -> None:
            events.append(f"stop:{timeout}")
            if self.stop_fails:
                raise RuntimeError("stop failed")

    def failing_launch():
        raise ValueError("engine would not start")

    caplog.set_level(logging.ERROR)
    for server in (
        Server(serving_fails=True, stop_fails=False),
        Server(serving_fails=False, stop_fails=True),
        Server(serving_fails=True, stop_fails=True),
    ):
        events.clear()
        with pytest.raises(ValueError, match="engine would not start"):
            asyncio.run(rust_lifecycle.launch_or_stop(server, failing_launch))
        assert events == ["serving:False", f"stop:{rust_lifecycle.SERVER_STOP_SECS}"]
    assert "Failed to mark the servicer as not serving" in caplog.text
    assert "Failed to stop the Rust servicer cleanly" in caplog.text


def test_a_cancelled_launch_task_still_stops_the_server():
    """The stop after a failed launch finishes even when the launch's own task
    is cancelled meanwhile (the entry point's loop shutting down): the port
    is released before the cancellation propagates."""
    stop_entered = threading.Event()
    stop_may_finish = threading.Event()
    events: list[str] = []

    class Server:
        def set_serving(self, serving: bool) -> None:
            events.append(f"serving:{serving}")

        def stop(self, timeout: float) -> None:
            stop_entered.set()
            stop_may_finish.wait(5)
            events.append(f"stop:{timeout}")

    def failing_launch():
        raise RuntimeError("engine would not start")

    async def run():
        task = asyncio.create_task(rust_lifecycle.launch_or_stop(Server(), failing_launch))
        await asyncio.to_thread(stop_entered.wait, 5)
        task.cancel()
        stop_may_finish.set()
        with pytest.raises(asyncio.CancelledError):
            await task
        events.append("cancelled")

    asyncio.run(run())
    assert events == ["serving:False", f"stop:{rust_lifecycle.SERVER_STOP_SECS}", "cancelled"]


def _port_of(endpoint: str) -> int:
    assert endpoint.startswith("tcp://*:"), endpoint
    return int(endpoint.rpartition(":")[2])


@contextlib.contextmanager
def _listener(port: int):
    """A listener on ``port`` on every interface, bound the way a ZMQ
    publisher binds (``SO_REUSEADDR``): what an engine another job left
    behind holds. Yields the port, or ``None`` when another process holds it
    already, which serves the same purpose."""
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    try:
        try:
            sock.bind(("", port))
            sock.listen(1)
        except OSError:
            yield None
        else:
            yield port
    finally:
        sock.close()


def test_the_kv_events_default_turns_the_publisher_on_unless_told_otherwise(caplog):
    """The rule the three launchers share: a target without a configuration
    gets the engine's default built for a free port's endpoint, the engine's
    variable keeps the publisher off, an explicit configuration is kept as
    given, frozen server args are left alone."""
    apply = rust_lifecycle.apply_kv_events_default
    env = "SMG_TEST_SERVICER_KV_EVENTS"
    built: list[str] = []

    def build(endpoint: str) -> dict[str, str]:
        built.append(endpoint)
        return {"publisher": "zmq", "endpoint": endpoint}

    # Nothing given (no attribute, None, an empty string): the default, built
    # for an endpoint at a free port of this host.
    for target in (
        types.SimpleNamespace(),
        types.SimpleNamespace(kv_events_config=None),
        types.SimpleNamespace(kv_events_config=""),
    ):
        applied = apply(target, build, env_name=env, environ={})
        assert applied == {"publisher": "zmq", "endpoint": built[-1]}
        assert target.kv_events_config is applied
        assert rust_lifecycle._bindable(_port_of(built[-1]))
    assert len(built) == 3
    # The opt-out: the engine's variable, case and whitespace aside; nothing is
    # built for a publisher left off. Any other value is not the opt-out.
    for value in ("0", "false", "No", " off "):
        target = types.SimpleNamespace(kv_events_config=None)
        assert apply(target, build, env_name=env, environ={env: value}) is None
        assert target.kv_events_config is None
    assert len(built) == 3
    assert apply(types.SimpleNamespace(), build, env_name=env, environ={env: "1"}) == {
        "publisher": "zmq",
        "endpoint": built[-1],
    }
    assert len(built) == 4
    # An explicit configuration is kept as given: off, empty, and one that
    # names the engines' fixed default endpoint, which is then the operator's.
    for given in (
        '{"publisher": "null"}',
        {},
        types.SimpleNamespace(publisher="zmq", endpoint="tcp://*:5557"),
    ):
        target = types.SimpleNamespace(kv_events_config=given)
        assert apply(target, build, env_name=env, environ={}) is None
        assert target.kv_events_config is given
    assert len(built) == 4
    # The engine's own word: a reason its publisher cannot serve this model
    # keeps it off, said once with what turns it on, and no port is drawn; no
    # reason, and the default applies. The question is not asked when a
    # configuration was given or the variable says off.
    asked: list[str | None] = []

    def unless(reason: str | None):
        def ask() -> str | None:
            asked.append(reason)
            return reason

        return ask

    target = types.SimpleNamespace(kv_events_config=None)
    with caplog.at_level("INFO", logger=rust_lifecycle.logger.name):
        assert apply(target, build, env_name=env, environ={}, unless=unless("no span")) is None
    assert target.kv_events_config is None and len(built) == 4
    assert (
        "KV event publishing left off: no span; pass --kv-events-config to turn the publisher "
        "on anyway"
    ) in caplog.text
    target = types.SimpleNamespace(kv_events_config=None)
    assert apply(target, build, env_name=env, environ={}, unless=unless(None)) == {
        "publisher": "zmq",
        "endpoint": built[-1],
    }
    assert target.kv_events_config is not None and len(built) == 5
    assert asked == ["no span", None]
    given = types.SimpleNamespace(kv_events_config='{"publisher": "zmq"}')
    assert apply(given, build, env_name=env, environ={}, unless=unless("no span")) is None
    off = types.SimpleNamespace(kv_events_config=None)
    assert apply(off, build, env_name=env, environ={env: "0"}, unless=unless("no span")) is None
    assert asked == ["no span", None] and len(built) == 5
    # Server args that cannot be written are left alone, with a warning.

    class Frozen:
        __slots__ = ()
        kv_events_config = None

    with caplog.at_level("WARNING", logger=rust_lifecycle.logger.name):
        assert apply(Frozen(), build, env_name=env, environ={}) is None
    warning = "kv_events_config cannot be set on Frozen; KV event publishing stays as configured"
    assert warning in caplog.text


def test_the_default_publisher_port_is_a_free_one_not_the_engines_fixed_default():
    """Every engine's own configuration defaults its publisher to tcp://*:5557,
    and an engine started while another process held that port (an engine an
    earlier job left behind, a second engine on the host) died at its bind
    with "Address already in use": the lifecycle's endpoint is a port drawn
    from below the OS's ephemeral range and probed free, so a held default is
    never chosen, and the ports after it, which a data-parallel engine's other
    ranks publish on, are free too."""
    # The bound the draw stays below: the host's, or Linux's default when the
    # host's leaves no room above the floor (a host tuned for many outbound
    # connections, whose range starts at or below the floor).
    low = rust_lifecycle._ephemeral_low()
    if low - 4 < rust_lifecycle.KV_EVENTS_PORT_FLOOR:
        low = rust_lifecycle.DEFAULT_EPHEMERAL_LOW
    with _listener(5557):
        assert not rust_lifecycle._bindable(5557)
        port = _port_of(rust_lifecycle.free_kv_events_endpoint())
        assert port != 5557
        assert rust_lifecycle._bindable(port)
        assert rust_lifecycle.KV_EVENTS_PORT_FLOOR <= port < low
    base = _port_of(rust_lifecycle.free_kv_events_endpoint(ranks=4))
    assert all(rust_lifecycle._bindable(base + rank) for rank in range(4))
    assert rust_lifecycle.KV_EVENTS_PORT_FLOOR <= base and base + 3 < low


def test_free_port_draws_again_on_an_excluded_port_and_gives_up_after_its_attempts(monkeypatch):
    draws = iter([50071, 50072, 41234])

    class Drawn:
        def __init__(self, *args):
            self.port = 0

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def bind(self, address):
            self.port = next(draws)

        def getsockname(self):
            return ("127.0.0.1", self.port)

    # The module's own name only: asyncio and other tests keep the real socket class.
    fake = types.SimpleNamespace(
        socket=Drawn, AF_INET=socket.AF_INET, SOCK_STREAM=socket.SOCK_STREAM
    )
    monkeypatch.setattr(rust_lifecycle, "socket", fake)
    assert rust_lifecycle.free_port(exclude=(50071, 50072, None)) == 41234

    monkeypatch.setattr(rust_lifecycle, "FREE_PORT_ATTEMPTS", 3)
    draws = iter([50071] * 3)
    with pytest.raises(OSError, match="50071"):
        rust_lifecycle.free_port(exclude=(50071,))


def test_the_ports_are_drawn_from_below_the_ephemeral_range(tmp_path, monkeypatch, caplog):
    """An outbound connection the engine opens while its model loads draws its
    source port from the OS's ephemeral range, and could take a port picked
    there before the engine binds it: the draw stays below the range's low
    bound as the OS states it, whatever it is (Linux's default when it cannot
    be read or is garbled), above the well-known ports and the engines' fixed
    default. A host whose range starts at or below the floor keeps the draw,
    from the floor up to Linux's default low bound, and says once that it
    comes from inside the range, naming the knob."""
    stated = tmp_path / "ip_local_port_range"
    stated.write_text("20000\t60999\n")
    assert rust_lifecycle._ephemeral_low(str(stated)) == 20000
    stated.write_text("1024\t65535\n")
    assert rust_lifecycle._ephemeral_low(str(stated)) == 1024
    assert rust_lifecycle._ephemeral_low(str(tmp_path / "missing")) == 32768
    stated.write_text("garbage\n")
    assert rust_lifecycle._ephemeral_low(str(stated)) == 32768
    monkeypatch.setattr(rust_lifecycle, "_ephemeral_low", lambda: 20000)
    for _ in range(20):
        port = _port_of(rust_lifecycle.free_kv_events_endpoint(ranks=2))
        assert rust_lifecycle.KV_EVENTS_PORT_FLOOR <= port and port + 1 < 20000
    # The range starts at the floor or below: the draw goes on, inside the
    # range, between the floor and Linux's default low bound; one warning.
    rust_lifecycle._warn_inside_ephemeral_range.cache_clear()
    monkeypatch.setattr(rust_lifecycle, "_ephemeral_low", lambda: 1024)
    with caplog.at_level("WARNING", logger=rust_lifecycle.logger.name):
        for _ in range(5):
            port = _port_of(rust_lifecycle.free_kv_events_endpoint(ranks=2))
            assert rust_lifecycle.KV_EVENTS_PORT_FLOOR <= port and port + 1 < 32768
    warnings = [r for r in caplog.records if "inside this host's ephemeral port range" in r.message]
    assert len(warnings) == 1 and "--kv-events-config" in warnings[0].message
    assert "starts at 1024" in warnings[0].message
    rust_lifecycle._warn_inside_ephemeral_range.cache_clear()


def test_the_kv_events_draw_keeps_its_block_clear_of_the_excluded_ports(monkeypatch):
    """A port this process is about to bind (the gRPC or the metrics port) is
    free while the publishers' block is drawn, so the bind check alone would
    pass it: a block that holds one, at any rank, is drawn again."""
    monkeypatch.setattr(rust_lifecycle, "_ephemeral_low", lambda: 32768)
    monkeypatch.setattr(rust_lifecycle, "_bindable", lambda port: True)
    draws = iter([29999, 30000, 20000])
    monkeypatch.setattr(rust_lifecycle._port_draw, "randrange", lambda low, high: next(draws))
    endpoint = rust_lifecycle.free_kv_events_endpoint(ranks=2, exclude=(30000, None))
    assert endpoint == "tcp://*:20000"

    monkeypatch.setattr(rust_lifecycle, "KV_EVENTS_PORT_ATTEMPTS", 3)
    draws = iter([30000] * 3)
    with pytest.raises(rust_lifecycle.ServicerConfigError, match="after 3 draws"):
        rust_lifecycle.free_kv_events_endpoint(exclude=(30000,))


def test_the_kv_events_default_stays_off_under_the_servicers_tls(caplog):
    """The default publisher binds every interface and sends the token ids of
    cached prompts in plain text. Under the servicer's TLS it is left off,
    said once with the way to turn one on; an explicit configuration is kept
    as given, and the engine's own reason is said first."""
    apply = rust_lifecycle.apply_kv_events_default
    env = "SMG_TEST_SERVICER_KV_EVENTS"
    under_tls = {"SMG_SERVICER_TLS_CA_CERT_PATHS": "/tls/roots.pem"}
    built: list[str] = []

    def build(endpoint: str) -> dict[str, str]:
        built.append(endpoint)
        return {"publisher": "zmq", "endpoint": endpoint}

    target = types.SimpleNamespace(kv_events_config=None)
    with caplog.at_level("WARNING", logger=rust_lifecycle.logger.name):
        assert apply(target, build, env_name=env, environ=under_tls) is None
    assert target.kv_events_config is None and built == []
    assert caplog.text.count("KV event publishing left off") == 1
    assert "the servicer's listener is under TLS (SMG_SERVICER_TLS_CA_CERT_PATHS)" in caplog.text
    assert "--kv-events-config with an endpoint on this host (ipc://<path>)" in caplog.text
    # An explicit configuration is the operator's: kept, and nothing is said.
    caplog.clear()
    given = {"publisher": "zmq", "endpoint": "ipc:///run/kv-events.sock"}
    target = types.SimpleNamespace(kv_events_config=given)
    with caplog.at_level("WARNING", logger=rust_lifecycle.logger.name):
        assert apply(target, build, env_name=env, environ=under_tls) is None
    assert target.kv_events_config is given and caplog.text == ""
    # The opt-out and the engine's own reason come first, as without TLS.
    with caplog.at_level("INFO", logger=rust_lifecycle.logger.name):
        assert (
            apply(types.SimpleNamespace(), build, env_name=env, environ={**under_tls, env: "off"})
            is None
        )
        assert caplog.text == ""
        assert (
            apply(
                types.SimpleNamespace(),
                build,
                env_name=env,
                environ=under_tls,
                unless=lambda: "no span",
            )
            is None
        )
    assert "KV event publishing left off: no span" in caplog.text
    assert "under TLS" not in caplog.text and built == []


def test_the_kv_events_warning_under_tls_names_what_is_left_for_several_ranks(caplog):
    """An ``ipc://`` path reaches the first rank alone of several, and the Rust
    server refuses it for them under TLS. So the warning names what the
    launcher says is left for its engine and its ranks, or says that nothing
    is: an operator who followed a path would meet that refusal next."""
    apply = rust_lifecycle.apply_kv_events_default
    env = "SMG_TEST_SERVICER_KV_EVENTS"
    under_tls = {"SMG_SERVICER_TLS_CA_CERT_PATHS": "/tls/roots.pem"}

    def build(endpoint: str) -> dict[str, str]:
        raise AssertionError(f"a default publisher was built at {endpoint}")

    for left, said in (
        (
            "tcp://[::1]:<port>: each rank takes the next port",
            "pass --kv-events-config with an endpoint on this host "
            "(tcp://[::1]:<port>: each rank takes the next port) to turn the publisher on",
        ),
        (
            None,
            "no endpoint on this host serves the engine's 2 data-parallel ranks under TLS, "
            "so the publisher stays off",
        ),
    ):
        caplog.clear()
        target = types.SimpleNamespace(kv_events_config=None)
        with caplog.at_level("WARNING", logger=rust_lifecycle.logger.name):
            applied = apply(
                target, build, env_name=env, environ=under_tls, ranks=2, endpoint_under_tls=left
            )
        assert applied is None and target.kv_events_config is None
        assert caplog.text.count("KV event publishing left off") == 1
        assert said in caplog.text, caplog.text
        assert "ipc://<path>" not in caplog.text


def test_the_kv_events_default_draws_clear_of_the_targets_grpc_port(monkeypatch):
    """The rule keeps the publishers off the gRPC port the launcher binds
    (``target.port``: SGLang's default is 30000, inside the draw's range) and
    off the ports the caller names."""
    asked: list = []

    def endpoint(ranks=1, exclude=()):
        asked.append(set(exclude))
        return "tcp://*:20000"

    monkeypatch.setattr(rust_lifecycle, "free_kv_events_endpoint", endpoint)
    target = types.SimpleNamespace(kv_events_config=None, port=30000)
    rust_lifecycle.apply_kv_events_default(
        target, lambda e: e, env_name="X", environ={}, exclude=(29100,)
    )
    assert {30000, 29100} <= asked[-1]
    assert target.kv_events_config == "tcp://*:20000"


def test_the_kv_events_pair_draw_falls_back_and_refuses(monkeypatch, caplog):
    """The pair allocator's fallback threshold accounts for both ``ranks``-wide
    blocks (``2 * ranks``), and exhaustion surfaces ``--kv-events-config``."""
    rust_lifecycle._warn_inside_ephemeral_range.cache_clear()
    # Room below the range for one 2-port block, not two: the pair falls back.
    monkeypatch.setattr(rust_lifecycle, "_ephemeral_low", lambda: 10003)
    with caplog.at_level("WARNING", logger=rust_lifecycle.logger.name):
        endpoint, replay = rust_lifecycle._free_kv_events_endpoint_pair(ranks=2)
    for port in (_port_of(endpoint), _port_of(replay)):
        assert rust_lifecycle.KV_EVENTS_PORT_FLOOR <= port and port + 1 < 32768
    assert sum("inside this host's ephemeral port range" in r.message for r in caplog.records) == 1
    rust_lifecycle._warn_inside_ephemeral_range.cache_clear()
    monkeypatch.setattr(rust_lifecycle, "_bindable", lambda port: False)
    with pytest.raises(rust_lifecycle.ServicerConfigError, match="--kv-events-config"):
        rust_lifecycle._free_kv_events_endpoint_pair(ranks=2)


def test_apply_kv_events_default_with_replay_draws_non_overlapping_blocks(monkeypatch):
    """When ``replay=True``, the production pair allocator rejects publisher
    and replay candidates that overlap ``target.port``, ``exclude``, or each
    other across all ranks, and hands both endpoints to the builder."""
    monkeypatch.setattr(rust_lifecycle, "_ephemeral_low", lambda: 32768)
    monkeypatch.setattr(rust_lifecycle, "_bindable", lambda port: True)
    # Publisher draws:
    # - 29998 (block 29998..30002 overlaps target.port=30000) -> rejected
    # - 29099 (block 29099..29103 overlaps exclude=29100) -> rejected
    # - 20000 (block 20000..20004 free) -> accepted
    # Replay draws:
    # - 20002 (block 20002..20006 overlaps publisher 20000..20004) -> rejected
    # - 29097 (block 29097..29101 overlaps exclude=29100) -> rejected
    # - 29997 (block 29997..30001 overlaps target.port=30000) -> rejected
    # - 20100 (block 20100..20104 free) -> accepted
    draws = iter([29998, 29099, 20000, 20002, 29097, 29997, 20100])
    monkeypatch.setattr(rust_lifecycle._port_draw, "randrange", lambda low, high: next(draws))
    target = types.SimpleNamespace(kv_events_config=None, port=30000)
    applied = rust_lifecycle.apply_kv_events_default(
        target,
        lambda ep, rep: {"endpoint": ep, "replay_endpoint": rep},
        env_name="X",
        environ={},
        ranks=4,
        exclude=(29100,),
        replay=True,
    )
    assert applied == {"endpoint": "tcp://*:20000", "replay_endpoint": "tcp://*:20100"}
    assert target.kv_events_config == applied


def test_apply_kv_events_default_with_replay_retries_both_blocks_in_narrow_range(monkeypatch):
    """In a 4-port window for 2 ranks (10000..10004), drawing 10001-10002 first
    leaves no room for the replay block; redrawing both blocks finds 10000-10001
    and 10002-10003."""
    monkeypatch.setattr(rust_lifecycle, "_ephemeral_low", lambda: 10004)
    monkeypatch.setattr(rust_lifecycle, "_bindable", lambda port: True)
    monkeypatch.setattr(rust_lifecycle, "KV_EVENTS_PORT_ATTEMPTS", 4)
    # First outer draw picks 10001 (leaves no 2-port room); all 4 inner draws
    # fail, then second outer draw picks 10000 and inner draw picks 10002.
    draws = iter([10001, 10000, 10001, 10002, 10000, 10000, 10002])
    monkeypatch.setattr(rust_lifecycle._port_draw, "randrange", lambda low, high: next(draws))
    target = types.SimpleNamespace(kv_events_config=None, port=30000)
    applied = rust_lifecycle.apply_kv_events_default(
        target,
        lambda ep, rep: {"endpoint": ep, "replay_endpoint": rep},
        env_name="X",
        environ={},
        ranks=2,
        replay=True,
    )
    assert applied == {"endpoint": "tcp://*:10000", "replay_endpoint": "tcp://*:10002"}


def test_engine_endpoints_excludes_kv_events_replay_ports(monkeypatch):
    """The handshake port draw keeps clear of both the publisher and replay
    rank blocks."""
    excluded: list[set[int]] = []

    def fake_free_port(exclude=()):
        excluded.append({p for p in exclude if p is not None})
        return 41234

    monkeypatch.setattr(rust_lifecycle, "free_port", fake_free_port)

    class _DummyLauncher(rust_lifecycle.RustLauncher):
        engine = "dummy"
        ipc_prefix = "dummy"

    knobs = rust_lifecycle.LauncherKnobs(
        handshake_port=None,
        drain_secs=1.0,
        startup_timeout_secs=30.0,
        startup_ceiling_secs=60.0,
        silence_timeout_secs=30.0,
        prefill_tokens_per_sec=0,
        socket_dir="/tmp",
    )
    facts = {
        "data_parallel_size": 2,
        "kv_events_endpoint": "tcp://*:20000",
        "kv_events_replay_endpoint": "tcp://*:20100",
    }
    _DummyLauncher().engine_endpoints(None, knobs, facts, listener_ports=(30000,))
    assert {30000, 20000, 20001, 20100, 20101} <= excluded[0]


@pytest.mark.parametrize(
    ("endpoint", "ranks", "ports"),
    [
        ("tcp://*:20000", 1, (20000,)),
        ("tcp://127.0.0.1:20000", 3, (20000, 20001, 20002)),
        ("tcp://*:20000", 0, (20000,)),
        ("tcp://*:0", 2, ()),
        ("ipc:///tmp/kv", 2, ()),
        ("", 1, ()),
    ],
)
def test_the_kv_events_ports_are_one_per_rank_from_a_tcp_endpoint(endpoint, ranks, ports):
    assert rust_lifecycle.kv_events_ports(endpoint, ranks) == ports


def test_the_probe_sees_what_a_zmq_publisher_holds():
    """The probe binds the way libzmq binds (``SO_REUSEADDR``), so a port a
    ZMQ publisher listens on is taken to it, and a port nothing holds is free
    to it: it answers for the engines' publishers, not for some other kind of
    socket."""
    zmq = pytest.importorskip("zmq")
    context = zmq.Context()
    publisher = context.socket(zmq.PUB)
    try:
        held = publisher.bind_to_random_port("tcp://*")
        assert not rust_lifecycle._bindable(held)
    finally:
        publisher.close(linger=0)
        context.term()
    assert rust_lifecycle._bindable(held)


def test_a_block_with_a_held_port_is_passed_over_for_another(monkeypatch):
    """A data-parallel engine's ranks publish on consecutive ports: a block
    with a held port, its base or a neighbour, is given up for another, and a
    host that has no such block refuses with the knob that names an endpoint."""
    probed: list[int] = []
    real = rust_lifecycle._bindable

    def one_held(port: int) -> bool:
        probed.append(port)
        return False if port == probed[0] else real(port)

    monkeypatch.setattr(rust_lifecycle, "_bindable", one_held)
    base = _port_of(rust_lifecycle.free_kv_events_endpoint(ranks=2))
    assert len(probed) >= 3 and probed[0] not in (base, base + 1)
    assert real(base) and real(base + 1)

    monkeypatch.setattr(rust_lifecycle, "_bindable", lambda port: False)
    with pytest.raises(rust_lifecycle.ServicerConfigError, match="--kv-events-config"):
        rust_lifecycle.free_kv_events_endpoint(ranks=2)


def test_the_kv_events_default_announcement_is_one_line_for_both_implementations(caplog):
    """What the operator reads once the default applied, under either servicer
    implementation: the engine's name, what is on, and the two ways to decide
    otherwise; through the caller's own logger when it hands one over."""
    env = "SMG_TEST_SERVICER_KV_EVENTS"
    with caplog.at_level("INFO"):
        rust_lifecycle.announce_kv_events_default("Engine", env)
        rust_lifecycle.announce_kv_events_default("Engine", env, logging.getLogger("test.entry"))
    assert [record.name for record in caplog.records] == [rust_lifecycle.logger.name, "test.entry"]
    line = (
        "KV event publishing enabled: no --kv-events-config was given, so Engine's ZMQ "
        "publisher is on at a port found free on this host and SubscribeKvEvents relays "
        f"it; pass --kv-events-config to name the endpoint, or set {env}=0 to leave it off"
    )
    assert [record.getMessage() for record in caplog.records] == [line, line]


@pytest.mark.parametrize("counts", [[0], [2, 1, 0]])
def test_drain_finishes_when_requests_reach_zero(counts):
    """An idle or completed server exits well before the configured deadline."""

    class Server:
        running = True
        last_error = None

        @property
        def active_requests(self):
            """Advance the simulated request lifetimes at each poll."""
            return counts.pop(0)

    async def run():
        """Bound the test independently of the long drain deadline."""
        engine = types.SimpleNamespace(poll=lambda: None)
        return await asyncio.wait_for(rust_lifecycle.drain_server(Server(), engine, 1100, 0.001), 1)

    assert asyncio.run(run())
    assert not counts


@pytest.mark.parametrize("count", [None, 1])
def test_drain_deadline_bounds_active_requests_and_older_bindings(count):
    """Pending work and old bindings retain the bounded grace period."""
    server = types.SimpleNamespace(running=True, last_error=None)
    if count is not None:
        server.active_requests = count
    engine = types.SimpleNamespace(poll=lambda: None)

    async def run():
        """Measure that pending requests receive their full grace period."""
        start = asyncio.get_running_loop().time()
        assert await rust_lifecycle.drain_server(server, engine, 0.01, 0.002)
        # 1e-6: a wait timed on a large monotonic clock can come out a rounding step short.
        assert asyncio.get_running_loop().time() - start >= 0.01 - 1e-6

    asyncio.run(run())


@pytest.mark.parametrize("failure", ["engine", "server", "error", "clean_engine"])
def test_drain_detects_failure_without_waiting_for_deadline(failure):
    """Engine exits and server failures interrupt draining with their status."""
    server = types.SimpleNamespace(running=True, last_error=None, active_requests=1)
    engine = types.SimpleNamespace(poll=lambda: None)

    async def run():
        """Inject the failure after draining has started."""
        task = asyncio.create_task(rust_lifecycle.drain_server(server, engine, 1100, 0.001))
        await asyncio.sleep(0)
        if failure in ("engine", "clean_engine"):
            engine.poll = lambda: 0 if failure == "clean_engine" else 1
        elif failure == "server":
            server.running = False
        else:
            server.last_error = "failed"
        assert await asyncio.wait_for(task, 1) == (failure == "clean_engine")

    asyncio.run(run())


@pytest.mark.parametrize("cancel_drain", [False, True])
def test_supervise_stops_server_then_engine_even_if_drain_is_cancelled(monkeypatch, cancel_drain):
    """Normal completion and cancellation preserve teardown order."""
    events = []
    server = types.SimpleNamespace(
        running=True,
        last_error=None,
        active_requests=int(cancel_drain),
        set_serving=lambda serving: events.append(("serving", serving)),
        stop=lambda timeout: events.append("server stopped"),
    )
    engine = types.SimpleNamespace(poll=lambda: None)
    monkeypatch.setattr(
        rust_lifecycle, "terminate_engine", lambda _: events.append("engine stopped")
    )

    async def run():
        """Start shutdown and optionally cancel its drain wait."""
        stop = asyncio.Event()
        stop.set()
        task = asyncio.create_task(
            rust_lifecycle.supervise(server, engine, stop_event=stop, drain_secs=1100)
        )
        if cancel_drain:
            await asyncio.sleep(0)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        else:
            assert await asyncio.wait_for(task, 1) == 0

    asyncio.run(run())
    assert events == [("serving", False), "server stopped", "engine stopped"]


@pytest.mark.parametrize("drain_secs", [0, 1100])
@pytest.mark.parametrize("failure", ["engine", "server", "error", "clean_engine", "live_engine"])
def test_supervise_reports_a_failure_at_the_drain_boundary(monkeypatch, failure, drain_secs):
    """A signal preserves failures but allows a clean process-group shutdown."""
    events = []
    server = types.SimpleNamespace(
        running=failure != "server",
        last_error="failed" if failure == "error" else None,
        active_requests=int(drain_secs == 0),
        set_serving=lambda serving: events.append(("serving", serving)),
        stop=lambda timeout: events.append("server stopped"),
    )
    engine = types.SimpleNamespace(poll=lambda: {"engine": 1, "clean_engine": 0}.get(failure))
    monkeypatch.setattr(
        rust_lifecycle, "terminate_engine", lambda _: events.append("engine stopped")
    )

    async def run():
        """Enter supervision with the shutdown signal already pending."""
        stop = asyncio.Event()
        stop.set()
        return await asyncio.wait_for(
            rust_lifecycle.supervise(server, engine, stop_event=stop, drain_secs=drain_secs), 1
        )

    assert asyncio.run(run()) == int(failure in ("engine", "server", "error"))
    assert events == [("serving", False), "server stopped", "engine stopped"]
