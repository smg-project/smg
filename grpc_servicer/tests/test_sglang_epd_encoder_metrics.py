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
from smg_grpc_servicer.sglang import epd_encoder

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
async def test_metrics_missing_prometheus_client_returns_501(monkeypatch):
    """Missing ``prometheus_client`` returns HTTP 501 without disrupting startup or ``/send``."""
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

    send_resp = await captured["post"]["/{route}"](_PostRequest("send", {"req_id": "r1"}))
    assert send_resp.status == 200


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

    send_resp = await captured["post"]["/{route}"](_PostRequest("send", {"req_id": "r-ok"}))
    assert send_resp.status == 200


@pytest.mark.asyncio
async def test_metrics_scrape_is_off_loop_bounded_and_holds_slot_on_client_cancel(monkeypatch):
    """Scrapes run off-loop, shed excess concurrency with 429, and hold slots until thread exit."""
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
    both_entered = asyncio.Event()
    release_scrapes = threading.Event()

    def blocked_generate(_registry):
        nonlocal entered_count
        assert threading.get_ident() != loop_thread
        with entered_lock:
            entered_count += 1
            if entered_count == epd_encoder._MAX_CONCURRENT_METRICS_SCRAPES:
                loop.call_soon_threadsafe(both_entered.set)
        assert release_scrapes.wait(5), "blocked scrape was not released"
        return b"encoder_ok 1.0\n"

    _install_fake_prometheus(monkeypatch, generate_fn=blocked_generate)
    owner = SimpleNamespace(facade=AsyncMock(return_value=None))
    await epd_encoder._start_http_facade(owner, {"http_listen": "127.0.0.1:0"})
    handle_metrics = captured["get"]["/metrics"]
    handle_route = captured["post"]["/{route}"]

    t1 = asyncio.create_task(handle_metrics(SimpleNamespace()))
    t2 = asyncio.create_task(handle_metrics(SimpleNamespace()))
    try:
        await asyncio.wait_for(both_entered.wait(), timeout=2.0)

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
    except BaseException:
        release_scrapes.set()
        for task in (t1, t2):
            if not task.done():
                task.cancel()
        await asyncio.gather(t1, t2, return_exceptions=True)
        raise
    else:
        release_scrapes.set()

    resp2 = await asyncio.wait_for(t2, timeout=2.0)
    assert resp2.status == 200 and resp2.body == b"encoder_ok 1.0\n"

    # Wait briefly for the cancelled scrape's shielded worker thread callback to release its slot.
    for _ in range(50):
        resp3 = await handle_metrics(SimpleNamespace())
        if resp3.status == 200:
            break
        await asyncio.sleep(0.01)
    assert resp3.status == 200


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
