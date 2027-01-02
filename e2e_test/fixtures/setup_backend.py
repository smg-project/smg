"""Backend setup fixtures for E2E tests.

One gateway per test class; workers come from the session-scoped pool in
``infra.worker_pool`` so they survive class teardown when the next class
needs the same backend. The pool keys reuse on
``(engine, model_id, mode, worker_type, count)`` and gates reuse on
worker liveness.

Reviewed functional classes can opt into ``gateway(reuse=True)`` to keep a
ZMQ gateway and its bound engines together across identical configurations.
Unmarked classes keep a fresh gateway and fresh ZMQ engines.

PD-disaggregation paths run through the pool too (so it can evict a
stale cached worker holding their GPUs) but the caller owns teardown of
the prefill/decode workers via ``stop_workers``. The function-scoped
``backend_router`` fixture intentionally bypasses the pool entirely.
"""

from __future__ import annotations

import json
import logging
import os
import time
from collections.abc import Sequence

import anthropic
import httpx
import openai
import pytest
from infra import (
    DEFAULT_MODEL,
    DEFAULT_ROUTER_TIMEOUT,
    DEFAULT_STARTUP_TIMEOUT,
    ENV_MODEL,
    ENV_SKIP_BACKEND_SETUP,
    RUNTIME_LABELS,
    THIRD_PARTY_MODELS,
    ConnectionMode,
    Gateway,
    Runtime,
    WorkerType,
    effective_startup_timeout,
    get_connection_mode_override,
    get_runtime,
    launch_cloud_gateway,
)
from infra.cloud_credentials import resolve_cloud_credentials
from infra.constants import (
    ENV_STARTUP_PROFILE,
    get_mock_wire,
    get_startup_profile,
    host_port,
    startup_profile_definition,
    vllm_kv_backend,
    zmq_backend,
)
from infra.model_specs import get_model_spec
from infra.process_utils import ProcessExitedError
from infra.worker import (
    Worker,
    stop_workers,
    validate_startup_profile_worker,
    worker_startup_timeout,
)
from infra.worker_pool import get_pool

from .hooks import FINALIZED_ZMQ_GATEWAY_KEY, SERVING_CLASS_FAILED_KEY
from .markers import get_marker_kwargs, get_marker_value, model_id_for_engine, resolve_class_marker
from .mock_answers import clear_class_workers, set_class_workers

logger = logging.getLogger(__name__)

_GW_DEFAULTS = {
    "policy": "round_robin",
    "timeout": DEFAULT_ROUTER_TIMEOUT,
    "extra_args": None,
    # Variables added to the gateway process's environment (a gateway-side
    # test hook a class arms); None adds nothing.
    "env": None,
    "log_level": None,
    "log_dir": None,
    "reuse": False,
}

_WORKER_DEFAULTS = {
    "count": 1,
    "prefill": None,
    "decode": None,
    # PD only: per-pool tensor parallelism (None = the model spec's tp).
    "prefill_tp": None,
    "decode_tp": None,
    # PD only: KV transfer backend per worker of each pool ("nixl" /
    # "mooncake" / "moriio"), a list one entry per worker; None = the lane's default.
    "prefill_kv": None,
    "decode_kv": None,
    "gpus": None,
    "extra_engine_args": None,
    # PD only: spawn every prefill/decode worker first and wait afterwards.
    "parallel_start": True,
}

# Track worker startup failures — fail fast after repeated failures
_worker_start_failures: dict[str, int] = {}  # engine -> count
_MAX_WORKER_START_FAILURES = 3  # fail fast after this many failures (matches --reruns 2)

# Engines that speak the direct-ZMQ backend wire in e2e: the three engines and
# the mock worker, whose ZMQ ranks speak the vLLM wire (the gateway is pinned
# to it, ``zmq_backend``). Pairing ZMQ with any other engine can't work, so we
# reject it up front instead of timing out on a worker that never becomes
# ready.
ZMQ_CAPABLE_ENGINES = frozenset(
    {Runtime.VLLM.value, Runtime.TOKENSPEED.value, Runtime.SGLANG.value, Runtime.MOCK.value}
)


def _validate_connection_mode(connection_mode: ConnectionMode, engine: str) -> None:
    """Reject connection-mode/engine pairings that cannot start.

    Raises ``ValueError`` when a lane selects ZMQ for an engine that does not
    support the direct-ZMQ backend.
    """
    if connection_mode == ConnectionMode.ZMQ and engine not in ZMQ_CAPABLE_ENGINES:
        raise ValueError(
            f"ConnectionMode.ZMQ is only supported for engines "
            f"{sorted(ZMQ_CAPABLE_ENGINES)}, not {engine!r}"
        )


def _start_workers_tracked(**kwargs) -> list:
    """Start workers via the session pool and track failures for fail-fast.

    The pool caches REGULAR workers across class boundaries — caller MUST
    NOT call ``stop_workers`` on those. Non-REGULAR workers (PD
    prefill/decode) skip the cache but still run through the pool so it
    can evict any stale cached worker holding their GPUs; the caller still
    owns teardown of those.
    """
    engine = kwargs.get("engine") or get_runtime()
    if os.environ.get(ENV_STARTUP_PROFILE, "").strip():
        validate_startup_profile_worker(**kwargs)
    try:
        return get_pool().acquire(**kwargs)
    except (TimeoutError, RuntimeError):
        _worker_start_failures[engine] = _worker_start_failures.get(engine, 0) + 1
        raise


def _start_gateway(gateway: Gateway, gateway_config: dict, **mode_kwargs) -> None:
    """Start gateway with mode-specific kwargs and shared config."""
    gateway.start(
        **mode_kwargs,
        policy=gateway_config["policy"],
        timeout=gateway_config["timeout"],
        extra_args=gateway_config["extra_args"],
        env=gateway_config.get("env"),
        log_level=gateway_config.get("log_level"),
        log_dir=gateway_config.get("log_dir"),
    )


def _gateway_readiness_timeout(
    connection_mode: ConnectionMode, model_id: str, base_timeout: float
) -> float:
    """Effective gateway readiness timeout for the given connection mode.

    gRPC/HTTP workers are health-checked (model fully loaded) by the pool
    before the gateway starts, so the gateway only has to connect — the short
    router timeout suffices on a warm host. On a cold one, the gateway's own
    health check of an SGLang worker generates a token, the worker's first,
    which may still be compiling kernels, so ``E2E_STARTUP_TIMEOUT`` floors this
    wait too. ZMQ engines instead spawn and return immediately;
    their model load happens *inside* the gateway's readiness gate, so that gate
    must cover model load too. Use the model's ``startup_timeout`` (what the
    worker gate would have applied), never shrinking an explicitly larger
    gateway timeout.
    """
    profile = get_startup_profile()
    if profile is not None:
        definition = startup_profile_definition()
        if connection_mode not in definition.modes:
            raise ValueError(f"{profile} does not permit gateway wire {connection_mode!r}")
        if base_timeout > definition.max_floor:
            raise ValueError(
                f"{profile} gateway timeout {base_timeout!r} exceeds frozen wait "
                f"{definition.max_floor}"
            )
    if connection_mode != ConnectionMode.ZMQ:
        return effective_startup_timeout(base_timeout)
    startup_timeout = effective_startup_timeout(
        get_model_spec(model_id).get("startup_timeout", DEFAULT_STARTUP_TIMEOUT)
    )
    return max(base_timeout, startup_timeout)


def _make_openai_client(gateway: Gateway) -> openai.OpenAI:
    return openai.OpenAI(base_url=f"{gateway.base_url}/v1", api_key="not-used")


def _maybe_flush_external_cache(gateway: Gateway, workers: list) -> None:
    """Flush KV cache via the gateway when attached to external workers configured to flush."""
    if any(getattr(w, "external", False) and getattr(w, "flush_cache", False) for w in workers):
        gateway.flush_cache()


# Statuses a fresh gateway returns while it is still wiring up (no worker
# routable yet, tokenizer not registered) rather than rejecting the request.
_NOT_SERVING_YET = frozenset({404, 408, 425, 429, 500, 502, 503, 504})
# Error codes that are a settled verdict on the fleet, not a gateway still
# wiring up: waiting longer cannot change them, and a test that builds such
# a fleet asserts the verdict itself.
_SETTLED_VERDICTS = frozenset({"no_compatible_pd_pair"})
# How long a settled verdict must hold before it counts as the fleet's.
_SETTLED_FOR_SECS = 5.0


def _error_code_of(exc: openai.APIStatusError) -> str | None:
    body = exc.body if isinstance(exc.body, dict) else {}
    error = body.get("error", body)
    return error.get("code") if isinstance(error, dict) else None


def _wait_for_serving(
    gateway: Gateway, model_id: str, model_path: str, timeout: float = 180.0
) -> None:
    """Block until the gateway answers a real chat request for ``model_path``.

    PD lanes have returned 404 for a class's first request seconds after the
    gateway reported ready, for reasons the readiness gate does not explain.
    Wait for a request to succeed rather than trusting the gate.
    """
    if "chat" not in get_model_spec(model_id).get("features", []):
        return
    client = _make_openai_client(gateway).with_options(max_retries=0)
    deadline = time.monotonic() + timeout
    last_error: Exception | None = None
    settled_code: str | None = None
    settled_since = 0.0
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            break
        try:
            client.chat.completions.create(
                model=model_path,
                messages=[{"role": "user", "content": "hi"}],
                max_tokens=1,
                timeout=min(60.0, remaining),
            )
            return
        except openai.APIStatusError as exc:
            code = _error_code_of(exc)
            if code in _SETTLED_VERDICTS:
                # A fleet still registering shows one worker per pool and can
                # refuse a pair it accepts moments later; only a verdict the
                # gateway has held for a few seconds is the fleet's.
                if code != settled_code:
                    settled_code, settled_since = code, time.monotonic()
                elif time.monotonic() - settled_since >= _SETTLED_FOR_SECS:
                    logger.info(
                        "Gateway at %s settled on %s for %s; not waiting for it to serve",
                        gateway.base_url,
                        code,
                        model_path,
                    )
                    return
            else:
                settled_code = None
                if exc.status_code not in _NOT_SERVING_YET:
                    raise
            last_error = exc
        except (openai.APIConnectionError, openai.APITimeoutError) as exc:
            settled_code = None  # an unreachable gateway is not a settled one
            last_error = exc
        time.sleep(min(2.0, max(0.0, deadline - time.monotonic())))
    raise TimeoutError(
        f"Gateway at {gateway.base_url} did not serve a chat request for "
        f"{model_path} within {timeout}s: {last_error}"
    )


# ---------------------------------------------------------------------------
# Main fixture
# ---------------------------------------------------------------------------


@pytest.fixture(scope="class")
def setup_backend(request: pytest.FixtureRequest):
    """Class-scoped fixture that launches workers + gateway for each test class.

    Backend type is determined by parametrize value via ``request.param``:
      - ``"http"``, ``"grpc"``: Local workers (SGLang, vLLM, or TRT-LLM)
      - ``"pd_http"``, ``"pd_grpc"``: PD disaggregation workers
      - ``"openai"``, ``"xai"``, ``"anthropic"``: Cloud backends (no workers)

    Configuration via markers:
      - ``@pytest.mark.model("model-id")``: Override default model
      - ``@pytest.mark.workers(count=1)``: Number of regular workers
      - ``@pytest.mark.workers(gpus=2, extra_engine_args=[...])``: Per-worker
        GPU count and extra engine CLI args (local workers only)
      - ``@pytest.mark.workers(prefill=1, decode=1)``: PD worker counts
      - ``("pd_grpc", (n_prefill, n_decode[, prefill_tp, decode_tp]))`` as
        the param: PD counts, optionally with asymmetric per-pool tp; a
        trailing dict may add ``prefill_kv`` / ``decode_kv`` lists naming
        each worker's KV transfer backend, so one fleet can mix transports,
        and ``prefill_env`` / ``decode_env`` dicts of engine environment
        for one role (a deployment-injected ``SMG_PAIRING_PROTOCOL``) or
        ``prefill_args`` / ``decode_args`` lists of engine CLI flags for one
        pool (a ``--language-model-only`` decode pool)
      - ``@pytest.mark.gateway(policy=..., timeout=..., extra_args=...)``: Gateway config

    Returns:
        Tuple of ``(backend_name, model_path, client, gateway)``
    """
    raw_param = request.param
    if isinstance(raw_param, tuple):
        backend_name, pool_counts = raw_param
    else:
        backend_name, pool_counts = raw_param, None

    if os.environ.get(ENV_SKIP_BACKEND_SETUP, "").lower() in ("1", "true", "yes"):
        pytest.skip(f"{ENV_SKIP_BACKEND_SETUP} is set")

    model_id = model_id_for_engine(resolve_class_marker(request.node, "model"), get_runtime())
    if model_id is None:
        model_id = os.environ.get(ENV_MODEL, DEFAULT_MODEL)

    gateway_config = get_marker_kwargs(request, "gateway", defaults=_GW_DEFAULTS)

    # Cloud backends (no local workers)
    if backend_name in THIRD_PARTY_MODELS:
        yield from _setup_cloud(backend_name, request, gateway_config)
        return

    # Local backends
    is_epd = backend_name.startswith("epd_")
    is_pd = backend_name.startswith("pd_")
    protocol = backend_name.replace("epd_", "").replace("pd_", "")
    connection_mode = ConnectionMode(protocol)
    # A lane can override the local wire (e.g. run grpc/http cases over ZMQ);
    # PD/EPD keep their own wire since they are excluded from those lanes.
    mode_override = get_connection_mode_override()
    if mode_override is not None and not is_pd and not is_epd:
        connection_mode = mode_override
    engine = get_runtime()
    _validate_connection_mode(connection_mode, engine)
    if get_startup_profile() is not None:
        _gateway_readiness_timeout(connection_mode, model_id, gateway_config["timeout"])
    model_path = get_model_spec(model_id)["model"]
    workers_config = get_marker_kwargs(request, "workers", defaults=_WORKER_DEFAULTS)
    if is_pd and pool_counts is not None:
        # ``("pd_grpc", (n_prefill, n_decode))`` lets one class sweep PD
        # topologies; setup_backend is class-scoped, so counts ride in the param.
        pool_options: dict = {}
        if pool_counts and isinstance(pool_counts[-1], dict):
            pool_options = dict(pool_counts[-1])
            pool_counts = tuple(pool_counts[:-1])
        if len(pool_counts) not in (2, 4):
            raise ValueError(
                "pd_* backend params take (n_prefill, n_decode) or "
                "(n_prefill, n_decode, prefill_tp, decode_tp), optionally followed by "
                "a dict of per-worker options"
            )
        if any(not isinstance(n, int) or isinstance(n, bool) or n < 1 for n in pool_counts):
            raise ValueError(
                f"pd_* pool counts and tp must be positive integers, got {pool_counts}"
            )
        workers_config = {**workers_config, "prefill": pool_counts[0], "decode": pool_counts[1]}
        if len(pool_counts) == 4:
            workers_config = {
                **workers_config,
                "prefill_tp": pool_counts[2],
                "decode_tp": pool_counts[3],
            }
        for key in ("prefill_kv", "decode_kv"):
            if key in pool_options:
                workers_config = {**workers_config, key: list(pool_options[key])}
        for key in ("prefill_env", "decode_env"):
            if key in pool_options:
                workers_config = {**workers_config, key: dict(pool_options[key])}
        for key in ("prefill_args", "decode_args"):
            if key in pool_options:
                workers_config = {**workers_config, key: list(pool_options[key])}
    log_dir = os.environ.get("E2E_LOG_DIR") or gateway_config.get("log_dir")

    fail_count = _worker_start_failures.get(engine, 0)
    if fail_count >= _MAX_WORKER_START_FAILURES:
        pytest.exit(
            f"Engine {engine} failed to start workers {fail_count} times — aborting test session",
            returncode=1,
        )

    if (
        not is_pd
        and not is_epd
        and connection_mode == ConnectionMode.ZMQ
        and gateway_config["reuse"]
    ):
        yield from _setup_pooled_zmq(
            request.node,
            model_id,
            model_path,
            engine,
            workers_config,
            gateway_config,
            backend_name,
            log_dir,
        )
        return

    gateway = Gateway()
    try:
        if is_epd:
            yield from _setup_epd(
                model_id,
                model_path,
                engine,
                connection_mode,
                pool_counts,
                workers_config,
                gateway_config,
                gateway,
                log_dir,
            )
        elif is_pd:
            yield from _setup_pd(
                model_id,
                model_path,
                engine,
                connection_mode,
                workers_config,
                gateway_config,
                gateway,
                log_dir,
            )
        else:
            yield from _setup_local(
                model_id,
                model_path,
                engine,
                connection_mode,
                workers_config,
                gateway_config,
                gateway,
                backend_name,
                log_dir,
            )
    except Exception:
        gateway.shutdown()
        raise


# ---------------------------------------------------------------------------
# Local (non-PD) backend
# ---------------------------------------------------------------------------


def _setup_pooled_zmq(
    class_node,
    model_id,
    model_path,
    engine,
    workers_config,
    gateway_config,
    backend_name,
    log_dir,
):
    """Reuse only explicitly compatible classes; failed classes evict the pair."""
    class_node.stash[SERVING_CLASS_FAILED_KEY] = False
    class_node.stash[FINALIZED_ZMQ_GATEWAY_KEY] = None
    pool = get_pool()
    try:
        gateway = pool.acquire_zmq(
            model_id=model_id,
            model_path=model_path,
            engine=engine,
            count=workers_config.get("count") or 1,
            gpus=workers_config.get("gpus"),
            extra_engine_args=workers_config.get("extra_engine_args"),
            gateway_config={
                **gateway_config,
                "timeout": _gateway_readiness_timeout(
                    ConnectionMode.ZMQ, model_id, gateway_config["timeout"]
                ),
            },
            log_dir=log_dir,
        )
    except (TimeoutError, RuntimeError):
        _worker_start_failures[engine] = _worker_start_failures.get(engine, 0) + 1
        raise
    # The pair's engines, for the answers a test states on the mock engine
    # (a pool double without the accessor names none).
    current_workers = getattr(pool, "current_workers", None)
    set_class_workers(current_workers() if current_workers else [])
    try:
        yield backend_name, model_path, _make_openai_client(gateway), gateway
    except BaseException:
        pool.discard_zmq(gateway)
        raise
    finally:
        clear_class_workers()
        # Keep the service for the remaining methods of a failed class, then
        # start the next class fresh rather than carrying potentially bad state.
        class_node.stash[FINALIZED_ZMQ_GATEWAY_KEY] = gateway
        if class_node.stash[SERVING_CLASS_FAILED_KEY]:
            pool.discard_zmq(gateway)


def _setup_local(
    model_id,
    model_path,
    engine,
    connection_mode,
    workers_config,
    gateway_config,
    gateway,
    backend_name,
    log_dir,
):
    """Launch regular workers + gateway, yield result tuple, tear down.

    Workers are acquired from the session-scoped pool so they survive class
    teardown when the next class needs the same backend. The gateway is
    per-class (its config can differ across classes) and is torn down here.
    """
    num_workers = workers_config.get("count") or 1
    logger.info("Starting %s backend: model=%s, workers=%d", backend_name, model_id, num_workers)

    workers = _start_workers_tracked(
        model_id=model_id,
        engine=engine,
        mode=connection_mode,
        count=num_workers,
        log_dir=log_dir,
        gpus=workers_config.get("gpus"),
        extra_engine_args=workers_config.get("extra_engine_args"),
    )
    # ZMQ engines dial this gateway's handshake sockets, so they cannot be
    # reused by a later class's gateway — the pool starts them fresh and the
    # caller owns their teardown (like the PD path). gRPC/HTTP workers stay
    # in the pool and outlive the gateway.
    is_zmq = connection_mode == ConnectionMode.ZMQ
    # ZMQ engines load the model inside the gateway's readiness gate (the worker
    # spawn returned immediately), so that gate must cover model load.
    gateway_config = {
        **gateway_config,
        "timeout": _gateway_readiness_timeout(connection_mode, model_id, gateway_config["timeout"]),
    }
    # The class's workers, cached or not, for the answers a test states on
    # the mock engine.
    set_class_workers(workers)
    try:
        try:
            _start_gateway(
                gateway,
                gateway_config,
                worker_urls=[w.base_url for w in workers],
                workers=workers,
                model_path=model_path,
                backend=zmq_backend(engine) if is_zmq else None,
            )
        except ProcessExitedError:
            raise
        except (TimeoutError, RuntimeError):
            # A ZMQ engine's start-up wait is this gate (its spawn returned
            # at once), so an engine that died in it, or that it waited out,
            # failed to start. Counted as the pool counts a worker that fails
            # its own gate, a death or the bound alike: the session stops
            # after _MAX_WORKER_START_FAILURES such failures instead of
            # running every later class of the engine into the same one.
            if is_zmq:
                _worker_start_failures[engine] = _worker_start_failures.get(engine, 0) + 1
            raise
        _maybe_flush_external_cache(gateway, workers)
        logger.info("%s backend ready at %s", backend_name, gateway.base_url)
        yield backend_name, model_path, _make_openai_client(gateway), gateway
    finally:
        clear_class_workers()
        has_external = any(getattr(w, "external", False) for w in workers)
        teardown_note = (
            "stopping ZMQ workers"
            if is_zmq
            else ("detaching external workers" if has_external else "workers stay in pool")
        )
        logger.info("Tearing down %s backend (%s)", backend_name, teardown_note)
        gateway.shutdown()
        if is_zmq:
            stop_workers(workers)


# ---------------------------------------------------------------------------
# PD disaggregation backend
# ---------------------------------------------------------------------------


def _per_worker_kv(raw, count: int, role: str) -> list[str] | None:
    """Normalise a per-worker KV backend list for one PD role (None = lane default)."""
    if raw is None:
        return None
    backends = [str(b).lower() for b in raw]
    if len(backends) != count:
        raise ValueError(f"{role}_kv names {len(backends)} backends for {count} {role} workers")
    return backends


def _merge_engine_args(shared: list[str] | None, pool_only: list[str] | None) -> list[str] | None:
    """Combine the class-wide engine flags with one PD pool's own flags."""
    if not pool_only:
        return shared
    return [*(shared or []), *pool_only]


def _start_pd_pool(
    *,
    model_id: str,
    engine: str,
    mode,
    count: int,
    worker_type,
    log_dir,
    gpu_offset: int,
    wait_ready: bool,
    tp,
    kv_backends: list[str] | None,
    extra_engine_args: list[str] | None = None,
    extra_env: dict[str, str] | None = None,
) -> list:
    """Start one PD pool; a per-worker KV backend list starts the workers one by one."""
    if kv_backends is None and not wait_ready:
        return _start_workers_tracked(
            model_id=model_id,
            engine=engine,
            mode=mode,
            count=count,
            worker_type=worker_type,
            log_dir=log_dir,
            gpu_offset=gpu_offset,
            wait_ready=wait_ready,
            tp=tp,
            extra_engine_args=extra_engine_args,
            extra_env=extra_env,
        )
    spec_tp = tp or get_model_spec(model_id).get("tp", 1)
    workers: list = []
    try:
        for i, backend in enumerate(kv_backends or [None] * count):
            workers.extend(
                _start_workers_tracked(
                    model_id=model_id,
                    engine=engine,
                    mode=mode,
                    count=1,
                    worker_type=worker_type,
                    log_dir=log_dir,
                    gpu_offset=gpu_offset + i * spec_tp,
                    wait_ready=wait_ready,
                    tp=tp,
                    kv_backend=backend,
                    extra_engine_args=extra_engine_args,
                    extra_env=extra_env,
                )
            )
    except Exception:
        stop_workers(workers)
        raise
    return workers


def _pd_kv_backends(
    engine: str, prefill_kv: list[str] | None, decode_kv: list[str] | None
) -> set[str]:
    """Resolve the lane default and reject incompatible pools before starting workers."""
    if engine != Runtime.VLLM.value:
        return set()
    backends = {*(prefill_kv or []), *(decode_kv or [])}
    if prefill_kv is None or decode_kv is None:
        backends.add(vllm_kv_backend())
    if "moriio" in backends and len(backends) > 1:
        raise ValueError(f"a MoRI-IO PD fleet cannot mix KV backends: {sorted(backends)}")
    if "nixl-push" in backends and len(backends) > 1:
        raise ValueError("a NIXL Push test needs Push on both sides")
    return backends


def _register_http_pd_workers(
    gateway: Gateway, prefill_workers: list, decode_workers: list
) -> None:
    """Register the connector and side channels missing from bare HTTP worker URLs."""
    for workers, worker_type in ((prefill_workers, "prefill"), (decode_workers, "decode")):
        for worker in workers:
            ok, detail = gateway.add_worker(
                worker.base_url,
                worker_type=worker_type,
                spec=(
                    worker.nixl_push_registration()
                    if worker.effective_kv_backend() == "nixl-push"
                    else worker.moriio_registration()
                ),
            )
            if not ok:
                raise RuntimeError(f"registering {worker_type} {worker.base_url} failed: {detail}")
    gateway.prefill_workers = list(prefill_workers)
    gateway.decode_workers = list(decode_workers)


def _setup_pd(
    model_id,
    model_path,
    engine,
    connection_mode,
    workers_config,
    gateway_config,
    gateway,
    log_dir,
):
    """Launch prefill + decode workers + PD gateway, yield, tear down."""
    spec = get_model_spec(model_id)
    num_prefill = workers_config.get("prefill") or 1
    num_decode = workers_config.get("decode") or 1
    prefill_tp = workers_config.get("prefill_tp")
    decode_tp = workers_config.get("decode_tp")
    prefill_kv = _per_worker_kv(workers_config.get("prefill_kv"), num_prefill, "prefill")
    decode_kv = _per_worker_kv(workers_config.get("decode_kv"), num_decode, "decode")
    extra_engine_args = workers_config.get("extra_engine_args")
    prefill_engine_args = _merge_engine_args(extra_engine_args, workers_config.get("prefill_args"))
    decode_engine_args = _merge_engine_args(extra_engine_args, workers_config.get("decode_args"))
    prefill_env = workers_config.get("prefill_env")
    decode_env = workers_config.get("decode_env")
    mooncake_pd2 = get_startup_profile() == "vllm-mooncake-pd2"
    if mooncake_pd2:
        for role, worker_type, tp, backends, role_args, role_env in (
            (
                "prefill",
                WorkerType.PREFILL,
                prefill_tp,
                prefill_kv,
                prefill_engine_args,
                prefill_env,
            ),
            ("decode", WorkerType.DECODE, decode_tp, decode_kv, decode_engine_args, decode_env),
        ):
            requested = workers_config.get(role)
            if requested is not None and (type(requested) is not int or requested != 1):
                raise ValueError("vllm-mooncake-pd2 requires one prefill and one decode worker")
            validate_startup_profile_worker(
                model_id=model_id,
                engine=engine,
                mode=connection_mode,
                worker_type=worker_type,
                tp=tp,
                kv_backend=backends[0] if backends else None,
                extra_engine_args=role_args,
                extra_env=role_env,
            )
        _gateway_readiness_timeout(connection_mode, model_id, gateway_config["timeout"])
    backends = _pd_kv_backends(engine, prefill_kv, decode_kv)
    if "moriio" in backends:
        # SMG speaks the MoRI-IO handoff only on its HTTP PD router (the gRPC
        # one answers 501), so a MoRI-IO lane runs every topology over HTTP.
        connection_mode = ConnectionMode.HTTP
    backend_name = f"pd_{connection_mode.value}"
    runtime_label = RUNTIME_LABELS.get(engine, engine)

    logger.info(
        "Starting %s PD backend: model=%s, %d prefill (tp=%s, kv=%s) + %d decode (tp=%s, kv=%s)",
        runtime_label,
        model_id,
        num_prefill,
        prefill_tp or spec.get("tp", 1),
        prefill_kv or "lane default",
        num_decode,
        decode_tp or spec.get("tp", 1),
        decode_kv or "lane default",
    )

    parallel_start = bool(workers_config.get("parallel_start"))
    # The class marker's engine flags (a decode window, a context length)
    # reach every pool, as they do for regular workers. The ``prefill_args`` /
    # ``decode_args`` pool options add flags to one pool only (a
    # ``--language-model-only`` decode pool, say).
    all_workers: list = []
    try:
        prefill_workers = _start_pd_pool(
            model_id=model_id,
            engine=engine,
            mode=connection_mode,
            count=num_prefill,
            worker_type=WorkerType.PREFILL,
            log_dir=log_dir,
            gpu_offset=0,
            wait_ready=not parallel_start,
            tp=prefill_tp,
            kv_backends=prefill_kv,
            extra_engine_args=prefill_engine_args,
            extra_env=prefill_env,
        )
        all_workers.extend(prefill_workers)

        # Decode workers start on GPUs after prefill workers
        decode_gpu_offset = num_prefill * (prefill_tp or spec.get("tp", 1))
        decode_workers = _start_pd_pool(
            model_id=model_id,
            engine=engine,
            mode=connection_mode,
            count=num_decode,
            worker_type=WorkerType.DECODE,
            log_dir=log_dir,
            gpu_offset=decode_gpu_offset,
            wait_ready=not parallel_start,
            tp=decode_tp,
            kv_backends=decode_kv,
            extra_engine_args=decode_engine_args,
            extra_env=decode_env,
        )
        all_workers.extend(decode_workers)
        if parallel_start:
            # Each worker loads on its own GPUs, so spawning them all first
            # makes a topology cost one model load instead of one per worker.
            # It also brings the pools up in no particular order, which is what
            # a user launching a fleet does.
            # One deadline for the fleet, and a failed load still counts toward
            # the session's fail-fast budget as it does on the sequential path.
            # Evicting the previous pool and staggering new launches must not
            # consume the replacement fleet's readiness budget.
            readiness_bound = worker_startup_timeout(model_id)
            deadline = time.monotonic() + readiness_bound
            try:
                for worker in all_workers:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        raise TimeoutError(
                            f"Workers for {model_id} did not become healthy within the startup bound"
                        )
                    worker.wait_ready(max(1, int(remaining)))
            except (TimeoutError, RuntimeError):
                _worker_start_failures[engine] = _worker_start_failures.get(engine, 0) + 1
                raise

        # The class's workers, for the answers a test states on the mock
        # engine (the fixture picks the decode side's).
        set_class_workers(all_workers)
        # The launch's readiness wait covers each worker's tokenizer autoload,
        # so the gateway's timeout takes the floor the regular path applies.
        gateway_config = {
            **gateway_config,
            "timeout": _gateway_readiness_timeout(
                connection_mode, model_id, gateway_config["timeout"]
            ),
        }
        if connection_mode == ConnectionMode.HTTP and backends & {"moriio", "nixl-push"}:
            _start_gateway(gateway, gateway_config, prefill_workers=[], decode_workers=[])
            _register_http_pd_workers(gateway, prefill_workers, decode_workers)
        else:
            _start_gateway(
                gateway,
                gateway_config,
                prefill_workers=prefill_workers,
                decode_workers=decode_workers,
            )
        _wait_for_serving(gateway, model_id, model_path)
        logger.info("%s PD backend ready at %s", runtime_label, gateway.base_url)
        yield backend_name, model_path, _make_openai_client(gateway), gateway
    finally:
        clear_class_workers()
        logger.info("Tearing down %s PD backend", runtime_label)
        gateway.shutdown()
        stop_workers(all_workers)


# ---------------------------------------------------------------------------
# EPD (encode-prefill-decode) disaggregation backend
# ---------------------------------------------------------------------------

_SGLANG_PREPARED_ROLES = {
    WorkerType.ENCODE: "encoder",
    WorkerType.PREFILL: "prefill",
    WorkerType.DECODE: "decode",
}


def _effective_mock_wire(extra_engine_args: Sequence[str] | None) -> str | None:
    """Resolve the effective mock gRPC scheduler wire (class override beats lane env).

    Matches ``mock-worker``'s two-token ``--grpc-wire VALUE`` CLI parser.
    """
    args = list(extra_engine_args or ())
    override: str | None = None
    index = 0
    while index < len(args):
        if args[index] == "--grpc-wire" and index + 1 < len(args):
            override = args[index + 1]
            index += 2
            continue
        index += 1
    return override if override else get_mock_wire()


def _has_cli_flag(args: Sequence[str] | None, flag: str) -> bool:
    prefix = f"{flag}="
    return any(arg == flag or arg.startswith(prefix) for arg in (args or ()))


def _sglang_prepared_info_patch(worker: Worker) -> dict[str, object]:
    """Server-info patch advertising SGLang managed prepared-input EPD capability."""
    role = _SGLANG_PREPARED_ROLES.get(worker.worker_type)
    if role is None:
        raise ValueError(f"unsupported SGLang EPD worker type: {worker.worker_type}")
    capability: dict[str, object] = {
        "version": 1,
        "role": role,
        "model_revision": "mock-prepared-weights",
        "processor_contract": "mock-prepared-processor",
        "layout_contract": "sglang_native_manifest_v1",
        "embedding_dtype": "bfloat16",
        "kv_backend": "mooncake",
        "embedding_backend": "mooncake",
        "topology_contract": "single-host-tp1",
        "tp_size": 1,
        "ready": True,
    }
    if worker.worker_type == WorkerType.ENCODE:
        receive_port = worker.bootstrap_port if worker.bootstrap_port is not None else worker.port
        capability["receive_endpoint"] = f"http://{host_port(worker.host, receive_port)}"
    if worker.bootstrap_port is not None:
        capability["bootstrap_host"] = worker.host
        capability["bootstrap_port"] = worker.bootstrap_port

    patch: dict[str, object] = {
        "sglang_prepared": json.dumps(capability),
        "supports_vision": True,
    }
    if worker.worker_type == WorkerType.ENCODE:
        patch["mm_processor"] = "smg"
        patch["mm_media_ref_schemes"] = "http,https,data"
    else:
        patch["sglang_prepared_key"] = "mock-prepared-contract"
    return patch


def _configure_mock_sglang_epd(workers: Sequence[Worker]) -> None:
    """Advertise SGLang managed EPD capabilities on mock workers before registration."""
    for worker in workers:
        if worker.admin_url is None:
            raise RuntimeError(f"mock EPD worker on port {worker.port} has no admin_url")
        response = httpx.post(
            f"{worker.admin_url}/admin/info/{worker.port}",
            json=_sglang_prepared_info_patch(worker),
            timeout=10.0,
        )
        response.raise_for_status()


def _setup_epd(
    model_id,
    model_path,
    engine,
    connection_mode,
    epd_counts,
    workers_config,
    gateway_config,
    gateway,
    log_dir,
):
    """Launch encode + prefill + decode workers + EPD gateway, yield, tear down.

    ``epd_counts`` is ``(n_encode, n_prefill, n_decode)``. Every worker is tp=1
    (one GPU); GPUs are assigned sequentially E -> P -> D.
    """
    if not epd_counts or len(epd_counts) != 3:
        raise ValueError("epd_grpc backend requires a (n_encode, n_prefill, n_decode) param")
    n_encode, n_prefill, n_decode = epd_counts
    spec = get_model_spec(model_id)
    tp = spec.get("tp", 1)
    backend_name = f"epd_{connection_mode.value}"
    runtime_label = RUNTIME_LABELS.get(engine, engine)

    logger.info(
        "Starting %s EPD backend: model=%s, %de + %dp + %dd",
        runtime_label,
        model_id,
        n_encode,
        n_prefill,
        n_decode,
    )

    # The class marker's engine flags (a scheduler wire, a context length)
    # reach every pool, as they do for the prefill-decode pools.
    extra_engine_args = workers_config.get("extra_engine_args")
    all_workers: list = []
    try:
        encode_workers = _start_workers_tracked(
            model_id=model_id,
            engine=engine,
            mode=connection_mode,
            count=n_encode,
            worker_type=WorkerType.ENCODE,
            log_dir=log_dir,
            gpu_offset=0,
            gpus=1,  # vision tower runs on one GPU regardless of LM tp
            extra_engine_args=extra_engine_args,
        )
        all_workers.extend(encode_workers)

        prefill_workers = _start_workers_tracked(
            model_id=model_id,
            engine=engine,
            mode=connection_mode,
            count=n_prefill,
            worker_type=WorkerType.PREFILL,
            log_dir=log_dir,
            gpu_offset=n_encode,
            extra_engine_args=extra_engine_args,
        )
        all_workers.extend(prefill_workers)

        decode_workers = _start_workers_tracked(
            model_id=model_id,
            engine=engine,
            mode=connection_mode,
            count=n_decode,
            worker_type=WorkerType.DECODE,
            log_dir=log_dir,
            gpu_offset=n_encode + n_prefill * tp,
            extra_engine_args=extra_engine_args,
        )
        all_workers.extend(decode_workers)

        # The class's workers, for the answers a test states on the mock
        # engine (the fixture picks the decode side's) and for a test that
        # reads one worker's own admin API.
        set_class_workers(all_workers)
        if (
            engine == Runtime.MOCK
            and connection_mode == ConnectionMode.GRPC
            and _effective_mock_wire(extra_engine_args) == "sglang"
        ):
            _configure_mock_sglang_epd(all_workers)
            extra_gw_args = list(gateway_config.get("extra_args") or [])
            if not (
                _has_cli_flag(extra_gw_args, "--backend")
                or _has_cli_flag(extra_gw_args, "--runtime")
            ):
                gateway_config = {
                    **gateway_config,
                    "extra_args": [*extra_gw_args, "--backend", "sglang"],
                }
        # The same floor as the prefill-decode launch above.
        gateway_config = {
            **gateway_config,
            "timeout": _gateway_readiness_timeout(
                connection_mode, model_id, gateway_config["timeout"]
            ),
        }
        _start_gateway(
            gateway,
            gateway_config,
            encode_workers=encode_workers,
            prefill_workers=prefill_workers,
            decode_workers=decode_workers,
        )
        _wait_for_serving(gateway, model_id, model_path)
        logger.info("%s EPD backend ready at %s", runtime_label, gateway.base_url)
        yield backend_name, model_path, _make_openai_client(gateway), gateway
    finally:
        clear_class_workers()
        logger.info("Tearing down %s EPD backend", runtime_label)
        gateway.shutdown()
        stop_workers(all_workers)


# ---------------------------------------------------------------------------
# Cloud backend
# ---------------------------------------------------------------------------


def _setup_cloud(backend_name, request, gateway_config):
    """Launch cloud gateway (no local workers), yield result tuple, tear down."""
    cfg = THIRD_PARTY_MODELS[backend_name]
    credentials = resolve_cloud_credentials(backend_name, require_key=False)
    if not credentials.api_key:
        pytest.fail(f"{credentials.api_key_env} not set for {backend_name} tests")

    storage_backend = get_marker_value(request, "storage", default="memory")

    logger.info("Launching cloud backend: %s (storage=%s)", backend_name, storage_backend)
    gateway = launch_cloud_gateway(
        backend_name,
        history_backend=storage_backend,
        extra_args=gateway_config.get("extra_args"),
    )

    api_key = credentials.api_key
    model_path = cfg["model"]

    client: openai.OpenAI | anthropic.Anthropic
    if cfg.get("client_type") == "anthropic":
        client = anthropic.Anthropic(base_url=gateway.base_url, api_key=api_key)
    else:
        client = openai.OpenAI(base_url=f"{gateway.base_url}/v1", api_key=api_key)

    try:
        yield backend_name, model_path, client, gateway
    finally:
        logger.info("Tearing down cloud backend: %s", backend_name)
        gateway.shutdown()


# ---------------------------------------------------------------------------
# Per-test gateway fixture (isolated router state)
# ---------------------------------------------------------------------------


@pytest.fixture
def backend_router(request: pytest.FixtureRequest):
    """Function-scoped fixture that launches a fresh gateway per test.

    A new gateway is started for each test function; the worker comes
    from the session-scoped pool (so the GPU isn't fought over with
    class-scope tests). Use when tests need isolated router state.

    Usage::

        @pytest.mark.parametrize("backend_router", ["grpc", "http"], indirect=True)
        def test_router_state(backend_router):
            gateway = backend_router
    """
    backend_name = request.param
    model_id = os.environ.get(ENV_MODEL, DEFAULT_MODEL)
    connection_mode = ConnectionMode(backend_name)
    mode_override = get_connection_mode_override()
    if mode_override is not None:
        connection_mode = mode_override
    engine = get_runtime()
    _validate_connection_mode(connection_mode, engine)
    model_path = get_model_spec(model_id)["model"]
    is_zmq = connection_mode == ConnectionMode.ZMQ

    # Route through the pool so we evict any cached class-scope worker
    # holding the GPUs we need. The pool retains ownership of gRPC/HTTP
    # workers; ZMQ engines are bound to this gateway, so we stop them here.
    workers = get_pool().acquire(
        model_id=model_id,
        engine=engine,
        mode=connection_mode,
        count=1,
    )
    gateway = Gateway()
    try:
        gateway.start(
            worker_urls=[w.base_url for w in workers],
            workers=workers,
            model_path=model_path,
            backend=zmq_backend(engine) if is_zmq else None,
            # ZMQ loads the model inside the gateway's readiness gate; cover it.
            timeout=_gateway_readiness_timeout(connection_mode, model_id, DEFAULT_ROUTER_TIMEOUT),
        )
        _maybe_flush_external_cache(gateway, workers)
        yield gateway
    finally:
        gateway.shutdown()
        if is_zmq:
            stop_workers(workers)
