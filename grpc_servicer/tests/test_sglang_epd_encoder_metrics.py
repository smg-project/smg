"""Prometheus ``GET /metrics`` endpoint on the managed SGLang encoder HTTP facade."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import subprocess
import sys
import threading
import types
from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from smg_grpc_servicer.sglang import epd_encoder, epd_launcher

_SERVER_MODULE = "sglang.srt.disaggregation.encoder.server"
_CONTENT_TYPE = "text/plain; version=0.0.4; charset=utf-8"


def _install_stub_aiohttp(monkeypatch):
    """Install a minimal ``aiohttp.web`` stand-in capturing registered POST and GET routes."""
    captured = {"post": {}, "get": {}}

    class StubRouter:
        def add_post(self, path, handler):
            captured["post"][path] = handler

        def add_get(self, path, handler):
            captured["get"][path] = handler

    class StubApp:
        def __init__(self, *, client_max_size):
            captured["client_max_size"] = client_max_size
            self.router = StubRouter()

    class StubRunner:
        def __init__(self, app, *, access_log=None):
            self.app = app

        async def setup(self):
            pass

        async def cleanup(self):
            pass

    class StubSite:
        def __init__(self, runner, host, port):
            captured["bind"] = (host, port)

        async def start(self):
            pass

    class StubResponse:
        def __init__(self, *, body=None, text=None, payload=None, status=200, headers=None):
            self.body = body
            self.text = text
            self.payload = payload
            self.status = status
            self.headers = dict(headers or {})

    stub_web = SimpleNamespace(
        Application=StubApp,
        AppRunner=StubRunner,
        TCPSite=StubSite,
        Response=lambda *, body=None, text=None, status=200, headers=None: StubResponse(
            body=body, text=text, status=status, headers=headers
        ),
        json_response=lambda payload, status=200: StubResponse(payload=payload, status=status),
    )
    monkeypatch.setitem(sys.modules, "aiohttp", SimpleNamespace(web=stub_web))
    return captured


def _install_fake_prometheus(monkeypatch, *, generate_fn=None, multiproc_fn=None):
    """Install a lightweight ``prometheus_client`` stub for torch/prometheus-free runs."""
    calls = {"multiproc": [], "generate": []}
    default_registry = object()

    class FakeCollectorRegistry:
        pass

    def default_multiproc(registry):
        calls["multiproc"].append(registry)
        if multiproc_fn is not None:
            multiproc_fn(registry)

    def default_generate(registry):
        calls["generate"].append(registry)
        if generate_fn is not None:
            return generate_fn(registry)
        tag = b"default" if registry is default_registry else b"multiproc"
        return b'# HELP sglang_encoder_test test\nsglang_encoder_test{mode="' + tag + b'"} 1.0\n'

    multiproc_mod = types.ModuleType("prometheus_client.multiprocess")
    multiproc_mod.MultiProcessCollector = default_multiproc
    prom_mod = types.ModuleType("prometheus_client")
    prom_mod.CONTENT_TYPE_LATEST = _CONTENT_TYPE
    prom_mod.REGISTRY = default_registry
    prom_mod.CollectorRegistry = FakeCollectorRegistry
    prom_mod.generate_latest = default_generate
    prom_mod.multiprocess = multiproc_mod
    monkeypatch.setitem(sys.modules, "prometheus_client", prom_mod)
    monkeypatch.setitem(sys.modules, "prometheus_client.multiprocess", multiproc_mod)
    return calls, default_registry


class _PostRequest:
    def __init__(self, route, payload):
        self.match_info = {"route": route}
        self._raw = json.dumps(payload).encode()

    async def read(self):
        return self._raw


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("server_mod", "extra_cfg"),
    [
        (None, {}),
        (SimpleNamespace(encoder_metrics_collector=None), {}),
        (SimpleNamespace(encoder_metrics_collector=object()), {"enable_metrics": False}),
    ],
)
async def test_metrics_disabled_omits_get_route_and_never_imports_prometheus(
    monkeypatch, server_mod, extra_cfg
):
    """Disabled metrics leave ``GET /metrics`` unregistered and keep receiver routes working."""
    captured = _install_stub_aiohttp(monkeypatch)
    monkeypatch.setitem(sys.modules, _SERVER_MODULE, server_mod)
    monkeypatch.setitem(sys.modules, "prometheus_client", None)
    monkeypatch.delenv("PROMETHEUS_MULTIPROC_DIR", raising=False)
    monkeypatch.delenv("prometheus_multiproc_dir", raising=False)

    owner = SimpleNamespace(facade=AsyncMock(return_value=None))
    await epd_encoder._start_http_facade(owner, {"http_listen": "127.0.0.1:0", **extra_cfg})

    assert "/metrics" not in captured["get"]
    resp = await captured["post"]["/{route}"](_PostRequest("send", {"req_id": "r1"}))
    assert resp.status == 200 and resp.payload == {"status": "ok"}
    owner.facade.assert_awaited_once_with("send", {"req_id": "r1"})


@pytest.mark.asyncio
async def test_metrics_missing_prometheus_client_returns_501_and_broken_import_returns_500(
    monkeypatch, caplog
):
    """Absent ``prometheus_client`` returns 501; broken exports inside it log and return 500."""
    captured = _install_stub_aiohttp(monkeypatch)
    monkeypatch.setitem(
        sys.modules, _SERVER_MODULE, SimpleNamespace(encoder_metrics_collector=object())
    )
    monkeypatch.setitem(sys.modules, "prometheus_client", None)

    owner = SimpleNamespace(facade=AsyncMock(return_value=None))
    await epd_encoder._start_http_facade(owner, {"http_listen": "127.0.0.1:0"})

    resp = await captured["get"]["/metrics"](SimpleNamespace())
    assert resp.status == 501
    assert "prometheus_client" in resp.text

    # Present package missing an expected export must log and return 500, not 501.
    broken_prom = types.ModuleType("prometheus_client")
    monkeypatch.setitem(sys.modules, "prometheus_client", broken_prom)
    with caplog.at_level(logging.WARNING):
        broken_resp = await captured["get"]["/metrics"](SimpleNamespace())
    assert broken_resp.status == 500
    assert any("Failed to render encoder metrics" in r.getMessage() for r in caplog.records)

    send_resp = await captured["post"]["/{route}"](_PostRequest("send", {"req_id": "r1"}))
    assert send_resp.status == 200


@pytest.mark.asyncio
@pytest.mark.parametrize("enable_metrics", [True, False])
async def test_launcher_propagates_enable_metrics_to_http_facade(
    monkeypatch, tmp_path, enable_metrics
):
    """``epd_launcher.complete`` and ``serve`` forward ``args.enable_metrics`` into facade config."""
    monkeypatch.setitem(sys.modules, _SERVER_MODULE, None)
    monkeypatch.setenv(epd_launcher.WARMUP_ENV, "off")
    monkeypatch.setattr(epd_launcher, "resolve_max_context_bytes", lambda: 1024**3)
    args = SimpleNamespace(
        nnodes=1,
        pp_size=1,
        dp_size=1,
        attn_dp_size=1,
        enable_unified_memory=False,
        revision="rev1",
        host="127.0.0.1",
        port=30000,
        dtype="bfloat16",
        tp_size=1,
        disaggregation_transfer_backend="mooncake",
        encoder_transfer_backend="mooncake",
        disaggregation_bootstrap_port=8998,
        model_path="org/model",
        served_model_name="served-model",
        enable_metrics=enable_metrics,
    )
    cfg = epd_launcher.complete(args, "encoder")
    assert cfg["enable_metrics"] is enable_metrics

    # Exercise epd_launcher.serve starting from a config without enable_metrics set.
    serve_cfg = {k: v for k, v in cfg.items() if k != "enable_metrics"}
    captured_serve_cfg = {}

    class _FakeServer:
        def __init__(self, cfg_json, *_a):
            self.cfg_json = cfg_json

        def reserve_cpu_bytes(self, _n):
            return None

        def last_error(self):
            return None

        def running(self):
            return True

        def drain(self):
            pass

        def active(self):
            return 0

        def stop(self, _timeout):
            pass

    async def _fake_serve_native(passed_cfg, _backend, _reserve):
        captured_serve_cfg.update(passed_cfg)

    fake_backend = SimpleNamespace(
        encoder=SimpleNamespace(
            preprocessor=SimpleNamespace(max_artifact_bytes=1024),
            model=SimpleNamespace(),
            model_config=SimpleNamespace(hf_config=SimpleNamespace(model_type="qwen2_vl")),
            _smg_item_cache_budget_bytes=0,
        ),
        scheduler=SimpleNamespace(max_batch_size=4),
        tp_processes=[],
        start=lambda: None,
        stop=AsyncMock(return_value=None),
    )
    smg_rs = types.ModuleType("smg.smg_rs")
    smg_rs.ManagedEncoderServer = _FakeServer
    smg_pkg = types.ModuleType("smg")
    smg_pkg.smg_rs = smg_rs
    monkeypatch.setitem(sys.modules, "smg", smg_pkg)
    monkeypatch.setitem(sys.modules, "smg.smg_rs", smg_rs)
    monkeypatch.setattr(epd_encoder, "launch_runtime", lambda _a, _m: fake_backend)
    monkeypatch.setattr(epd_encoder, "native_host_cache_bytes", lambda _e: 0)
    monkeypatch.setattr(epd_encoder, "serve_native", _fake_serve_native)
    monkeypatch.setattr(epd_launcher, "default_socket_dir", lambda: str(tmp_path))
    monkeypatch.setattr(epd_launcher, "prepare_socket_dir", lambda d: d)
    monkeypatch.setattr(
        "smg_grpc_servicer.sglang.model_artifacts.encoder_artifact_dirs",
        lambda _a: (str(tmp_path), str(tmp_path)),
    )

    await epd_launcher.serve(serve_cfg, args)
    assert captured_serve_cfg["enable_metrics"] is enable_metrics

    captured_routes = _install_stub_aiohttp(monkeypatch)
    owner = SimpleNamespace(facade=AsyncMock(return_value=None))
    await epd_encoder._start_http_facade(
        owner, {**captured_serve_cfg, "http_listen": "127.0.0.1:0"}
    )
    assert ("/metrics" in captured_routes["get"]) is enable_metrics


@pytest.mark.asyncio
async def test_metrics_switches_between_default_registry_and_multiproc_dir(monkeypatch, tmp_path):
    """Handler serves ``REGISTRY`` when unset and ``MultiProcessCollector`` when dir is set."""
    captured = _install_stub_aiohttp(monkeypatch)
    calls, default_registry = _install_fake_prometheus(monkeypatch)
    monkeypatch.setitem(sys.modules, _SERVER_MODULE, None)
    monkeypatch.delenv("PROMETHEUS_MULTIPROC_DIR", raising=False)
    monkeypatch.delenv("prometheus_multiproc_dir", raising=False)

    owner = SimpleNamespace(facade=AsyncMock(return_value=None))
    await epd_encoder._start_http_facade(
        owner, {"http_listen": "127.0.0.1:0", "enable_metrics": True}
    )

    resp_default = await captured["get"]["/metrics"](SimpleNamespace())
    assert resp_default.status == 200
    assert resp_default.headers["Content-Type"] == _CONTENT_TYPE
    assert b'mode="default"' in resp_default.body
    assert calls["multiproc"] == []
    assert calls["generate"] == [default_registry]

    monkeypatch.setenv("PROMETHEUS_MULTIPROC_DIR", str(tmp_path))
    resp_mp = await captured["get"]["/metrics"](SimpleNamespace())
    assert resp_mp.status == 200
    assert resp_mp.headers["Content-Type"] == _CONTENT_TYPE
    assert b'mode="multiproc"' in resp_mp.body
    assert len(calls["multiproc"]) == 1
    assert calls["generate"][-1] is calls["multiproc"][0]
    assert calls["generate"][-1] is not default_registry


@pytest.mark.asyncio
async def test_metrics_errors_map_to_503_and_500_without_breaking_receiver(monkeypatch, caplog):
    """Broken multiproc dir returns 503 and unexpected render errors return 500 with warnings."""
    captured = _install_stub_aiohttp(monkeypatch)
    monkeypatch.setitem(
        sys.modules, _SERVER_MODULE, SimpleNamespace(encoder_metrics_collector=object())
    )
    monkeypatch.setenv("PROMETHEUS_MULTIPROC_DIR", "/nonexistent/prom-dir")

    def fail_multiproc(_registry):
        raise ValueError("env PROMETHEUS_MULTIPROC_DIR is not set or not a directory")

    _install_fake_prometheus(monkeypatch, multiproc_fn=fail_multiproc)
    owner = SimpleNamespace(facade=AsyncMock(return_value=None))
    await epd_encoder._start_http_facade(owner, {"http_listen": "127.0.0.1:0"})

    with caplog.at_level(logging.WARNING):
        resp_503 = await captured["get"]["/metrics"](SimpleNamespace())
    assert resp_503.status == 503
    assert any("Failed to collect encoder metrics" in r.getMessage() for r in caplog.records)

    monkeypatch.delenv("PROMETHEUS_MULTIPROC_DIR", raising=False)
    _install_fake_prometheus(
        monkeypatch, generate_fn=lambda _reg: (_ for _ in ()).throw(RuntimeError("boom"))
    )
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        resp_500 = await captured["get"]["/metrics"](SimpleNamespace())
    assert resp_500.status == 500
    assert any("Failed to render encoder metrics" in r.getMessage() for r in caplog.records)

    # StopIteration inside the worker must return 500 and release permits instead of hanging.
    def _raise_stop_iteration(_reg):
        raise StopIteration("done")

    _install_fake_prometheus(monkeypatch, generate_fn=_raise_stop_iteration)
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        for _ in range(epd_encoder._MAX_CONCURRENT_METRICS_SCRAPES):
            resp_stop = await asyncio.wait_for(
                captured["get"]["/metrics"](SimpleNamespace()), timeout=2.0
            )
            assert resp_stop.status == 500
    assert any("Failed to render encoder metrics" in r.getMessage() for r in caplog.records)
    _install_fake_prometheus(monkeypatch, generate_fn=lambda _reg: b"recovered_stop 1.0\n")
    resp_ok = await asyncio.wait_for(captured["get"]["/metrics"](SimpleNamespace()), timeout=2.0)
    assert resp_ok.status == 200 and resp_ok.body == b"recovered_stop 1.0\n"

    send_resp = await captured["post"]["/{route}"](_PostRequest("send", {"req_id": "r-ok"}))
    assert send_resp.status == 200


@pytest.mark.asyncio
async def test_metrics_scrape_is_off_loop_bounded_and_holds_slot_on_client_cancel(
    monkeypatch, caplog
):
    """Scrapes run off-loop, shed at limit, log post-cancel failures once, and release permits."""
    captured = _install_stub_aiohttp(monkeypatch)
    monkeypatch.setitem(
        sys.modules, _SERVER_MODULE, SimpleNamespace(encoder_metrics_collector=object())
    )
    monkeypatch.delenv("PROMETHEUS_MULTIPROC_DIR", raising=False)
    monkeypatch.delenv("prometheus_multiproc_dir", raising=False)

    loop = asyncio.get_running_loop()
    loop_thread = threading.get_ident()
    entered_count = 0
    entered_lock = threading.Lock()
    first_entered = asyncio.Event()
    second_entered = asyncio.Event()
    release_first = threading.Event()
    release_second = threading.Event()

    def blocked_generate(_registry):
        nonlocal entered_count
        assert threading.get_ident() != loop_thread
        with entered_lock:
            entered_count += 1
            call_num = entered_count
        if call_num == 1:
            loop.call_soon_threadsafe(first_entered.set)
            assert release_first.wait(5), "cancelled scrape was not released"
            raise RuntimeError("post-cancel worker failure")
        if call_num == 2:
            loop.call_soon_threadsafe(second_entered.set)
            assert release_second.wait(5), "second scrape was not released"
        return b"encoder_ok 1.0\n"

    _install_fake_prometheus(monkeypatch, generate_fn=blocked_generate)
    owner = SimpleNamespace(facade=AsyncMock(return_value=None))
    await epd_encoder._start_http_facade(owner, {"http_listen": "127.0.0.1:0"})
    handle_metrics = captured["get"]["/metrics"]
    handle_route = captured["post"]["/{route}"]

    t1 = asyncio.create_task(handle_metrics(SimpleNamespace()))
    t2 = None
    try:
        await asyncio.wait_for(first_entered.wait(), timeout=2.0)
        t2 = asyncio.create_task(handle_metrics(SimpleNamespace()))
        await asyncio.wait_for(second_entered.wait(), timeout=2.0)

        # Receiver POST route remains responsive while scrapes occupy worker threads.
        send_resp = await asyncio.wait_for(
            handle_route(_PostRequest("send", {"req_id": "r-fast"})), timeout=2.0
        )
        assert send_resp.status == 200

        # Third concurrent scrape sheds cleanly with 429 + Retry-After.
        shed_resp = await asyncio.wait_for(handle_metrics(SimpleNamespace()), timeout=2.0)
        assert shed_resp.status == 429
        assert shed_resp.headers.get("Retry-After") == "1"

        # Cancelling a client scrape exits the handler immediately without releasing the slot
        # while the worker thread is still running.
        t1.cancel()
        with pytest.raises(asyncio.CancelledError):
            await t1
        still_shed = await asyncio.wait_for(handle_metrics(SimpleNamespace()), timeout=2.0)
        assert still_shed.status == 429

        # Release ONLY the cancelled worker (while t2 still holds permit #2): its failure must
        # be logged exactly once and its permit must be freed so a replacement scrape succeeds.
        with caplog.at_level(logging.WARNING):
            release_first.set()
            resp3 = None
            for _ in range(100):
                resp3 = await handle_metrics(SimpleNamespace())
                if resp3.status == 200:
                    break
                await asyncio.sleep(0.01)
        assert resp3 is not None and resp3.status == 200 and not t2.done()
        cancel_logs = [
            r
            for r in caplog.records
            if "post-cancel worker failure" in r.getMessage() and r.levelno == logging.WARNING
        ]
        assert len(cancel_logs) == 1
    except BaseException:
        release_first.set()
        release_second.set()
        pending = [t for t in (t1, t2) if t is not None]
        for task in pending:
            if not task.done():
                task.cancel()
        if pending:
            await asyncio.gather(*pending, return_exceptions=True)
        raise
    else:
        release_second.set()

    resp2 = await asyncio.wait_for(t2, timeout=2.0)
    assert resp2.status == 200 and resp2.body == b"encoder_ok 1.0\n"


@pytest.mark.asyncio
async def test_metrics_scrape_thread_start_failure_keeps_concurrency_cap(monkeypatch):
    """A failed executor thread start must not render orphaned work or exceed the two-scrape cap."""
    from concurrent.futures import ThreadPoolExecutor

    captured = _install_stub_aiohttp(monkeypatch)
    monkeypatch.setitem(
        sys.modules, _SERVER_MODULE, SimpleNamespace(encoder_metrics_collector=object())
    )
    monkeypatch.delenv("PROMETHEUS_MULTIPROC_DIR", raising=False)
    monkeypatch.delenv("prometheus_multiproc_dir", raising=False)

    loop = asyncio.get_running_loop()
    entered_events = [asyncio.Event(), asyncio.Event(), asyncio.Event()]
    release_events = [threading.Event(), threading.Event(), threading.Event()]
    active_lock = threading.Lock()
    active_renders = 0
    max_active_renders = 0
    total_renders = 0

    def controlled_generate(_registry):
        nonlocal active_renders, max_active_renders, total_renders
        with active_lock:
            idx = total_renders
            total_renders += 1
            active_renders += 1
            max_active_renders = max(max_active_renders, active_renders)
        try:
            if idx < len(entered_events):
                loop.call_soon_threadsafe(entered_events[idx].set)
                assert release_events[idx].wait(5), f"scrape {idx} was not released"
            return f"render_{idx} 1.0\n".encode()
        finally:
            with active_lock:
                active_renders -= 1

    _install_fake_prometheus(monkeypatch, generate_fn=controlled_generate)
    owner = SimpleNamespace(facade=AsyncMock(return_value=None))
    await epd_encoder._start_http_facade(owner, {"http_listen": "127.0.0.1:0"})
    handle_metrics = captured["get"]["/metrics"]

    # Reproduce CPython's ThreadPoolExecutor.submit ordering: work is enqueued before Thread.start().
    executor = ThreadPoolExecutor(max_workers=4)
    orig_run_in_executor = loop.run_in_executor
    fail_next_start = [False]
    orig_thread_start = threading.Thread.start

    def maybe_fail_thread_start(self):
        if fail_next_start[0]:
            fail_next_start[0] = False
            raise RuntimeError("can't start new thread")
        return orig_thread_start(self)

    monkeypatch.setattr(
        loop, "run_in_executor", lambda _ex, fn, *a: orig_run_in_executor(executor, fn, *a)
    )
    monkeypatch.setattr(threading.Thread, "start", maybe_fail_thread_start)

    tasks = []
    try:
        # 1. Occupy worker thread #1 and permit #1.
        t1 = asyncio.create_task(handle_metrics(SimpleNamespace()))
        tasks.append(t1)
        await asyncio.wait_for(entered_events[0].wait(), timeout=2.0)

        # 2. Fail Thread.start() on a second submission after CPython enqueues the job.
        fail_next_start[0] = True
        with pytest.raises(RuntimeError, match="can't start new thread"):
            await handle_metrics(SimpleNamespace())

        # 3. Start a replacement scrape on permit #2 while t1 still blocks thread #1.
        t2 = asyncio.create_task(handle_metrics(SimpleNamespace()))
        tasks.append(t2)
        await asyncio.wait_for(entered_events[1].wait(), timeout=2.0)
        shed = await asyncio.wait_for(handle_metrics(SimpleNamespace()), timeout=2.0)
        assert shed.status == 429 and shed.headers.get("Retry-After") == "1"

        # 4. Release t1 so thread #1 drains the orphaned queue item while t2 stays blocked,
        #    then submit t3 concurrently and verify peak active renders never exceed 2.
        release_events[0].set()
        resp1 = await asyncio.wait_for(t1, timeout=2.0)
        assert resp1.status == 200
        t3 = asyncio.create_task(handle_metrics(SimpleNamespace()))
        tasks.append(t3)
        await asyncio.wait_for(entered_events[2].wait(), timeout=2.0)
        shed2 = await asyncio.wait_for(handle_metrics(SimpleNamespace()), timeout=2.0)
        assert shed2.status == 429 and shed2.headers.get("Retry-After") == "1"

        release_events[1].set()
        release_events[2].set()
        resp2, resp3 = await asyncio.wait_for(asyncio.gather(t2, t3), timeout=2.0)
        assert resp2.status == 200 and resp3.status == 200
        assert max_active_renders == 2
        assert total_renders == 3, "rejected submission must not execute _render_encoder_metrics"
    finally:
        for ev in release_events:
            ev.set()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        executor.shutdown(wait=True)


@pytest.mark.asyncio
async def test_real_prometheus_multiprocess_default_registry_and_missing_dir(monkeypatch, tmp_path):
    """Real ``prometheus_client`` merges child multiprocess files and falls back to ``REGISTRY``."""
    prom = pytest.importorskip("prometheus_client")
    from prometheus_client.parser import text_string_to_metric_families

    captured = _install_stub_aiohttp(monkeypatch)
    monkeypatch.setitem(
        sys.modules, _SERVER_MODULE, SimpleNamespace(encoder_metrics_collector=object())
    )
    owner = SimpleNamespace(facade=AsyncMock(return_value=None))
    await epd_encoder._start_http_facade(owner, {"http_listen": "127.0.0.1:0"})
    handle_metrics = captured["get"]["/metrics"]

    # 1. Multiprocess mode merges two independent child processes.
    monkeypatch.delenv("prometheus_multiproc_dir", raising=False)
    monkeypatch.setenv("PROMETHEUS_MULTIPROC_DIR", str(tmp_path))
    for _ in range(2):
        subprocess.run(
            [
                sys.executable,
                "-c",
                "from prometheus_client import Counter, Gauge, Histogram\n"
                "Counter('encoder_requests', 'Requests', ['model']).labels('test').inc(3)\n"
                "Gauge('encoder_cache_bytes', 'Bytes', multiprocess_mode='livesum').set(16)\n"
                "Histogram('encoder_forward_seconds', 'Seconds').observe(0.25)\n",
            ],
            env=os.environ.copy(),
            check=True,
            capture_output=True,
            timeout=15,
        )
    resp_mp = await handle_metrics(SimpleNamespace())
    assert resp_mp.status == 200
    assert resp_mp.headers["Content-Type"] == prom.CONTENT_TYPE_LATEST
    families = list(text_string_to_metric_families(resp_mp.body.decode()))
    samples = {sample.name: sample for family in families for sample in family.samples}
    assert samples["encoder_requests_total"].value == 6.0
    assert samples["encoder_requests_total"].labels == {"model": "test"}
    assert samples["encoder_cache_bytes"].value == 32.0
    assert samples["encoder_forward_seconds_count"].value == 2.0
    assert samples["encoder_forward_seconds_sum"].value == 0.5

    # 2. Missing multiprocess directory returns 503 cleanly.
    monkeypatch.setenv("PROMETHEUS_MULTIPROC_DIR", str(tmp_path / "does-not-exist"))
    resp_missing = await handle_metrics(SimpleNamespace())
    assert resp_missing.status == 503

    # 3. Unset PROMETHEUS_MULTIPROC_DIR serves default REGISTRY cleanly.
    monkeypatch.delenv("PROMETHEUS_MULTIPROC_DIR", raising=False)
    monkeypatch.delenv("prometheus_multiproc_dir", raising=False)
    resp_default = await handle_metrics(SimpleNamespace())
    assert resp_default.status == 200
    assert resp_default.headers["Content-Type"] == prom.CONTENT_TYPE_LATEST


@asynccontextmanager
async def _real_http_facade(extra_cfg=None):
    aiohttp = pytest.importorskip("aiohttp")
    owner = SimpleNamespace(facade=AsyncMock(return_value=None))
    runner = await epd_encoder._start_http_facade(
        owner, {"http_listen": "127.0.0.1:0", **(extra_cfg or {})}
    )
    try:
        host, port = runner.addresses[0]
        async with aiohttp.ClientSession(base_url=f"http://{host}:{port}") as client:
            yield client, owner
    finally:
        await runner.cleanup()


@pytest.mark.asyncio
async def test_real_aiohttp_facade_serves_metrics_and_preserves_receiver_routes(monkeypatch):
    """Real aiohttp server serves ``CONTENT_TYPE_LATEST`` with charset and non-blocking ``/send``."""
    pytest.importorskip("aiohttp")
    monkeypatch.delenv("PROMETHEUS_MULTIPROC_DIR", raising=False)
    monkeypatch.delenv("prometheus_multiproc_dir", raising=False)

    # 1. Disabled metrics -> GET /metrics returns 405 while POST /send succeeds.
    monkeypatch.setitem(sys.modules, _SERVER_MODULE, None)
    monkeypatch.setitem(sys.modules, "prometheus_client", None)
    async with _real_http_facade() as (client, owner):
        async with client.get("/metrics") as response:
            assert response.status == 405
        async with client.post("/send", json={"req_id": "r-off"}) as response:
            assert response.status == 200
            assert await response.json() == {"status": "ok"}
        owner.facade.assert_awaited_once_with("send", {"req_id": "r-off"})

    # 2. Enabled with missing prometheus_client -> HTTP 501.
    monkeypatch.setitem(
        sys.modules, _SERVER_MODULE, SimpleNamespace(encoder_metrics_collector=object())
    )
    async with _real_http_facade() as (client, _):
        async with client.get("/metrics") as response:
            assert response.status == 501

    # 3. Enabled with slow scrape -> real HTTP Content-Type header + non-blocking POST /send + 404 on POST /metrics.
    loop = asyncio.get_running_loop()
    loop_thread = threading.get_ident()
    started, release = asyncio.Event(), threading.Event()

    def slow_generate(_registry):
        assert threading.get_ident() != loop_thread
        loop.call_soon_threadsafe(started.set)
        assert release.wait(5), "scrape was not released"
        return b"encoder_http_ok 1.0\n"

    _install_fake_prometheus(monkeypatch, generate_fn=slow_generate)
    async with _real_http_facade() as (client, owner):
        scrape = asyncio.create_task(client.get("/metrics"))
        try:
            await asyncio.wait_for(started.wait(), timeout=2.0)
            async with await asyncio.wait_for(
                client.post("/send", json={"req_id": "r-on"}), timeout=2.0
            ) as response:
                assert response.status == 200
                assert await response.json() == {"status": "ok"}
            async with client.post("/metrics", json={"req_id": "r-bad"}) as response:
                assert response.status == 404
            owner.facade.assert_awaited_once_with("send", {"req_id": "r-on"})
            assert not scrape.done()
        finally:
            release.set()
            response = await asyncio.wait_for(scrape, timeout=5.0)
            async with response:
                assert response.status == 200
                assert response.headers["Content-Type"] == _CONTENT_TYPE
                assert await response.text() == "encoder_http_ok 1.0\n"
