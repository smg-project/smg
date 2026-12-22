"""Tests for gateway admin operations (cache flush, profiling).

Covers the worker-abstracted admin fan-out behind /flush_cache,
/start_profile, and /stop_profile: the gateway dispatches per worker on
connection mode (HTTP endpoint vs gRPC RPC), so both modes are exercised
with the same assertions, including that profiling actually exports trace
artifacts to the requested output directory.

Usage:
    pytest e2e_test/router/test_admin_ops.py -v
    E2E_RUNTIME=vllm E2E_ENGINE=vllm pytest e2e_test/router/test_admin_ops.py -v
"""

from __future__ import annotations

import logging
import time
import uuid
from pathlib import Path

import httpx
import pytest
from infra.constants import Runtime, get_runtime
from infra.kv_events import (
    VllmKvEventStream,
    grpc_target_from_worker_url,
    is_loopback_target,
)

logger = logging.getLogger(__name__)

FLUSH_TIMEOUT = 60.0
KV_EVENT_TIMEOUT = 10.0
PROFILE_START_TIMEOUT = 120.0
PROFILE_STOP_TIMEOUT = 300.0
TRACE_EXPORT_WAIT = 60.0


def _wait_for_trace_artifacts(output_dir: Path) -> list[Path]:
    """Poll for profiler artifacts — trace export may lag the RPC reply."""
    deadline = time.time() + TRACE_EXPORT_WAIT
    while time.time() < deadline:
        if output_dir.is_dir():
            files = [f for f in output_dir.rglob("*") if f.is_file() and f.stat().st_size > 0]
            if files:
                return files
        time.sleep(1.0)
    return []


def _tokenize_populate_prompt(gateway, model: str) -> tuple[str, tuple[int, ...]]:
    """Build a unique multi-block prompt and an interior token slice invariant to chat wrapping."""
    segment = f"\n{uuid.uuid4().hex} flush"
    populate_prompt = segment * 20
    resp = httpx.post(
        f"{gateway.base_url}/v1/tokenize",
        json={"model": model, "prompt": segment * 3},
        timeout=FLUSH_TIMEOUT,
    )
    assert resp.status_code == 200, resp.text
    tokens = resp.json()["tokens"]
    assert isinstance(tokens, list) and tokens and all(isinstance(t, int) for t in tokens), tokens
    if len(tokens) >= 12:
        start = len(tokens) // 3 + 1
        marker = tuple(tokens[start : start + min(8, len(tokens) - start - 1)])
    else:
        marker = tuple(tokens)
    assert marker, f"empty marker tokens from {tokens}"
    return populate_prompt, marker


class FlushCacheBehavior:
    """Shared cache-flush assertions for engines exposing FlushCache."""

    def _assert_flush_cache(self, gateway, backend: str) -> dict:
        resp = httpx.post(f"{gateway.base_url}/flush_cache", timeout=FLUSH_TIMEOUT)
        assert resp.status_code == 200, resp.text
        body = resp.json()
        logger.info("flush_cache response: %s", body)
        assert body["status"] == "success"
        assert body["workers_flushed"] == 1
        assert body["total_workers"] == 1
        if backend == "grpc":
            assert body["total_grpc_workers"] == 1
        else:
            assert body["total_http_workers"] == 1
        return body

    def test_flush_cache_full_cycle(self, setup_backend):
        backend, model, client, gateway = setup_backend

        # Populate the prefix cache so there is something to flush.
        client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": "Say hi"}],
            max_tokens=8,
        )

        self._assert_flush_cache(gateway, backend)

        # Generation still works against the flushed cache.
        completion = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": "Say hi again"}],
            max_tokens=8,
        )
        assert completion.choices, "generation after cache flush should succeed"


class AdminOpsBehavior(FlushCacheBehavior):
    """Shared flush and profiling assertions, parametrized per engine below."""

    def test_start_and_stop_profile_produces_traces(self, setup_backend, tmp_path):
        _backend, model, client, gateway = setup_backend

        output_dir = tmp_path / "traces"
        output_dir.mkdir()
        resp = httpx.post(
            f"{gateway.base_url}/start_profile",
            json={"output_dir": str(output_dir)},
            timeout=PROFILE_START_TIMEOUT,
        )
        assert resp.status_code == 200, resp.text
        body = resp.json()
        logger.info("start_profile response: %s", body)
        assert body["status"] == "success"
        assert body["workers_profiled"] == 1

        # Give the profiler some forward steps to record.
        client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": "Say hi"}],
            max_tokens=8,
        )

        resp = httpx.post(f"{gateway.base_url}/stop_profile", timeout=PROFILE_STOP_TIMEOUT)
        assert resp.status_code == 200, resp.text
        body = resp.json()
        logger.info("stop_profile response: %s", body)
        assert body["status"] == "success"
        assert body["workers_profiled"] == 1

        artifacts = _wait_for_trace_artifacts(output_dir)
        assert artifacts, (
            f"profiler reported success but produced no artifacts in {output_dir} "
            f"within {TRACE_EXPORT_WAIT}s"
        )
        logger.info(
            "profiler produced %d artifact(s): %s",
            len(artifacts),
            [f.name for f in artifacts[:5]],
        )

    def test_profile_url_filter_without_match_returns_404(self, setup_backend):
        _backend, _model, _client, gateway = setup_backend

        resp = httpx.post(
            f"{gateway.base_url}/start_profile",
            json={"url": "http://nonexistent:9999"},
            timeout=30.0,
        )
        assert resp.status_code == 404, resp.text

    def test_start_profile_rejects_malformed_json(self, setup_backend):
        _backend, _model, _client, gateway = setup_backend

        resp = httpx.post(
            f"{gateway.base_url}/start_profile",
            content=b"{not json",
            headers={"content-type": "application/json"},
            timeout=30.0,
        )
        assert resp.status_code == 400, resp.text


@pytest.mark.engine("sglang")
@pytest.mark.gpu(1)
@pytest.mark.e2e
@pytest.mark.parametrize("setup_backend", ["grpc", "http"], indirect=True)
class TestAdminOps(AdminOpsBehavior):
    """SGLang serves both connection modes behind the gateway."""


@pytest.mark.engine("tokenspeed")
@pytest.mark.gpu(1)
@pytest.mark.e2e
@pytest.mark.parametrize("setup_backend", ["grpc"], indirect=True)
class TestAdminOpsTokenSpeed(AdminOpsBehavior):
    """TokenSpeed runs gRPC-only behind the gateway."""


@pytest.mark.engine("vllm")
@pytest.mark.skip_for_runtime(
    *(r.value for r in Runtime if r != Runtime.VLLM),
    reason="vLLM KV-event flush check requires E2E_RUNTIME=vllm",
)
@pytest.mark.gpu(1)
@pytest.mark.e2e
@pytest.mark.parametrize("setup_backend", ["grpc"], indirect=True)
class TestFlushCacheVllm(FlushCacheBehavior):
    """vLLM exposes cache flush over gRPC and publishes AllBlocksCleared immediately."""

    def test_flush_cache_emits_all_blocks_cleared_before_next_generation(self, setup_backend):
        if get_runtime() != Runtime.VLLM:
            pytest.skip("vLLM KV-event flush check requires E2E_RUNTIME=vllm")
        backend, model, client, gateway = setup_backend

        workers = gateway.list_workers(strict=True)
        assert len(workers) == 1, f"expected 1 registered worker, got {workers}"
        target = grpc_target_from_worker_url(workers[0].url)
        if not is_loopback_target(target):
            pytest.skip(
                f"vLLM KV-event flush check requires a colocated loopback worker "
                f"with a shared clock, got {target!r}"
            )

        with VllmKvEventStream(target) as kv_stream:
            populate_prompt, marker_tokens = _tokenize_populate_prompt(gateway, model)

            client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": populate_prompt}],
                max_tokens=8,
            )
            # KV-specific boundary: wait for a store carrying our unique prompt tokens
            # so historical replay is drained without depending on optional load heartbeats.
            stored_batch = kv_stream.wait_for_blocks_stored(
                timeout=KV_EVENT_TIMEOUT,
                expected_tokens=marker_tokens,
            )
            logger.info("pre-flush KV store batch: seq=%d", stored_batch.sequence_number)

            kv_stream.drain_buffered(timeout=KV_EVENT_TIMEOUT)
            flush_started_at = time.time()
            self._assert_flush_cache(gateway, backend)

            # Standalone AllBlocksCleared must arrive before the next generation starts (#13121).
            cleared_batch = kv_stream.wait_for_all_blocks_cleared(
                timeout=KV_EVENT_TIMEOUT,
                min_timestamp=flush_started_at,
            )
            logger.info(
                "post-flush standalone AllBlocksCleared batch: seq=%d",
                cleared_batch.sequence_number,
            )
            if stored_batch.dp_rank == cleared_batch.dp_rank:
                assert cleared_batch.sequence_number > stored_batch.sequence_number

        # Generation still works against the flushed cache.
        completion = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": "Say hi again"}],
            max_tokens=8,
        )
        assert completion.choices, "generation after cache flush should succeed"


@pytest.mark.engine("mock")
@pytest.mark.gpu(1)
@pytest.mark.e2e
@pytest.mark.model("RedHatAI/Meta-Llama-3.1-8B-Instruct-FP8")
@pytest.mark.workers(extra_engine_args=["--engine", "realistic"])
@pytest.mark.parametrize("setup_backend", ["grpc", "http"], indirect=True)
class TestAdminOpsMock(AdminOpsBehavior):
    """The scripted mock worker answers the fan-out on both wires, on the CPU row:
    a flush clears its engine's cache and a profiling run ends with one trace
    file in the requested output directory."""
