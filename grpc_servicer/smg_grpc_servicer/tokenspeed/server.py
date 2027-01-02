"""Standalone TokenSpeed gRPC server."""

from __future__ import annotations

import asyncio
import logging
import os
import signal
import threading
import time
from concurrent import futures
from typing import Any

import grpc
from grpc_health.v1 import health_pb2_grpc
from grpc_reflection.v1alpha import reflection
from smg_grpc_proto import tokenspeed_scheduler_pb2_grpc
from smg_grpc_proto.generated import tokenspeed_scheduler_pb2
from tokenspeed.runtime.utils.server_args import ServerArgs

from smg_grpc_servicer.hostport import host_port, loopback_target
from smg_grpc_servicer.rust_lifecycle import (
    EXIT_GRACE_SECS,
    ServicerConfigError,
    announce_kv_events_default,
    configuration_exit,
    guarded_exit,
)
from smg_grpc_servicer.tokenspeed import engine_watchdog
from smg_grpc_servicer.tokenspeed.engine_watchdog import EngineProcessWatch
from smg_grpc_servicer.tokenspeed.health_servicer import TokenSpeedHealthServicer
from smg_grpc_servicer.tokenspeed.rust import (
    KV_EVENTS_ENV,
    default_kv_events_config,
    read_remainders_setting,
    reserved_launch_ports,
)
from smg_grpc_servicer.tokenspeed.scheduler_launcher import launch_engine
from smg_grpc_servicer.tokenspeed.servicer import TokenSpeedSchedulerServicer
from smg_grpc_servicer.tokenspeed.start_defaults import (
    _terminal_launch_disposal,
    apply_start_defaults,
)
from smg_grpc_servicer.tokenspeed.warmup import (
    DEFAULT_BUDGET_SECS,
    WARMUP_ENV,
    warmup_inputs,
    warmup_wire,
)
from smg_grpc_servicer.warmup import parse_setting, plan_for, run_warmup

logger = logging.getLogger(__name__)

# The scheduler servicer's own shutdown waits for the in-flight requests up
# to this long (`TokenSpeedSchedulerServicer.shutdown`'s drain bound) before
# it ends the engine processes; the exit guard's grace covers it, the
# server's stop (5 s) and the warmup thread's join (5 s) on top of the
# lifecycle's grace. An encode worker's servicer drains nothing; the same
# grace serves it as a ceiling (a shorter one would buy nothing).
SHUTDOWN_DRAIN_SECS = 30.0
ENGINE_EXIT_GRACE_SECS = EXIT_GRACE_SECS + SHUTDOWN_DRAIN_SECS + 10.0

# Match the other SMG servicers' 256 MiB default — a single oversized or
# malformed gRPC frame can otherwise trigger a multi-GiB transient
# allocation. VLM deployments that genuinely need bigger ``pixel_values``
# raise it via ``TOKENSPEED_GRPC_MAX_MESSAGE_BYTES``; the env value is
# clamped to gRPC's hard ceiling (``INT32_MAX`` = 2 GiB - 1).
_GRPC_DEFAULT_MAX_BYTES = 256 * 1024 * 1024
_GRPC_HARD_CEILING_BYTES = (1 << 31) - 1


def _grpc_max_message_bytes() -> int:
    """Return the configured gRPC message ceiling (send + receive use the same)."""
    raw = os.getenv("TOKENSPEED_GRPC_MAX_MESSAGE_BYTES")
    if not raw:
        return _GRPC_DEFAULT_MAX_BYTES
    try:
        value = int(raw)
    except ValueError:
        logger.warning(
            "TOKENSPEED_GRPC_MAX_MESSAGE_BYTES=%r is not an int; falling back to %d",
            raw,
            _GRPC_DEFAULT_MAX_BYTES,
        )
        return _GRPC_DEFAULT_MAX_BYTES
    if value <= 0:
        logger.warning(
            "TOKENSPEED_GRPC_MAX_MESSAGE_BYTES=%d must be positive; falling back to %d",
            value,
            _GRPC_DEFAULT_MAX_BYTES,
        )
        return _GRPC_DEFAULT_MAX_BYTES
    if value > _GRPC_HARD_CEILING_BYTES:
        logger.warning(
            "TOKENSPEED_GRPC_MAX_MESSAGE_BYTES=%d exceeds gRPC ceiling %d; clamping",
            value,
            _GRPC_HARD_CEILING_BYTES,
        )
        return _GRPC_HARD_CEILING_BYTES
    return value


def _grpc_server_options(max_message_bytes: int) -> list[tuple[str, int]]:
    """Build gRPC server options for long-idle TokenSpeed generation streams."""
    return [
        ("grpc.max_send_message_length", max_message_bytes),
        ("grpc.max_receive_message_length", max_message_bytes),
        # Long EPD requests can spend minutes without sending DATA frames while
        # the Rust client still sends HTTP/2 keepalive pings.
        ("grpc.http2.min_ping_interval_without_data_ms", 10000),
        ("grpc.http2.max_pings_without_data", 0),
        ("grpc.http2.max_ping_strikes", 0),
        ("grpc.keepalive_permit_without_calls", True),
    ]


class TokenSpeedEncodeDiscoveryServicer(TokenSpeedSchedulerServicer):
    """Scheduler discovery surface for encode-only workers.

    Discovery (health, model and server info) answers as on the full
    servicer; ``Generate`` and the scheduler's control RPCs are refused by
    name, since the encode loop takes neither.
    """

    async def Generate(self, request, context):
        await context.abort(
            grpc.StatusCode.FAILED_PRECONDITION,
            "Generate is unavailable on TokenSpeed encode workers",
        )
        yield tokenspeed_scheduler_pb2.GenerateResponse()

    # The encode loop has no control-message dispatch (see GetLoads in the
    # base servicer): a flush or profile call forwarded to the worker would be
    # taken as an encode request. Answer by name before anything reaches it.
    async def FlushCache(self, request, context):
        await context.abort(
            grpc.StatusCode.UNIMPLEMENTED,
            "FlushCache is unavailable on TokenSpeed encode workers",
        )

    async def StartProfile(self, request, context):
        await context.abort(
            grpc.StatusCode.UNIMPLEMENTED,
            "StartProfile is unavailable on TokenSpeed encode workers",
        )

    async def StopProfile(self, request, context):
        await context.abort(
            grpc.StatusCode.UNIMPLEMENTED,
            "StopProfile is unavailable on TokenSpeed encode workers",
        )


async def serve_grpc(server_args: ServerArgs) -> None:
    """Run the TokenSpeed gRPC server until a shutdown signal is received, or
    until the engine dies: then the servicer exits with code 1."""

    # The Python servicer gets the Rust path's KV-events default too: server
    # args without --kv-events-config have TokenSpeed's ZMQ publisher on, at
    # a port found free on this host, before the engine and the servicer are
    # built from them, so SubscribeKvEvents relays the events a cache-aware
    # router routes by (the rule, the opt-out and the log line of
    # `RustLauncher.serve`), unless the engine cannot serve the publisher for
    # this model (no full-history group, or State groups without
    # `tokenspeed_engine` / per-group events: `kv_events_unpublishable`, read off the model
    # config the engine builds, which costs one read of the checkpoint's
    # config here);
    # a host with no free block of ports is refused as on the Rust path: one
    # named ERROR line and exit code 2, not a traceback. An encode worker runs
    # the vision tower only, with no KV cache to publish from: its server args
    # are left as given. The chunk-remainders knob is read here too, as the
    # Rust launcher reads it with its knobs: a value it does not take is the
    # same named exit before the engine launches. The publishers' ports are
    # drawn clear of reserved launch ports, which the engine binds
    # after the draw; the gRPC port is kept clear by the draw itself.
    encode_worker = server_args.disaggregation_mode == "encode"
    try:
        remainders = read_remainders_setting()
        with _terminal_launch_disposal(server_args):
            apply_start_defaults(server_args)
        if (
            not encode_worker
            and default_kv_events_config(server_args, exclude=reserved_launch_ports(server_args))
            is not None
        ):
            announce_kv_events_default("TokenSpeed", KV_EVENTS_ENV, logger)
    except ServicerConfigError as error:
        raise configuration_exit(error, logger) from None

    loop = asyncio.get_running_loop()
    stop_event = asyncio.Event()
    launched = threading.Event()
    engine_exit: dict[str, SystemExit] = {}

    def on_engine_exit(pid: int, code: int | None) -> None:
        logger.error(
            "TokenSpeed engine process %s exited with code %s; the servicer cannot serve",
            pid,
            code,
        )
        if not launched.is_set():
            # The launch is still waiting on the engine's ready report (on the
            # main thread, inside TokenSpeed's launcher): nothing drains, the
            # other engine processes are terminated and the process ends now.
            watch.terminate_seen()
            engine_watchdog.exit_process(1)
            return
        # The guard is armed here, the moment the exit is known and ahead of
        # the shutdown (the servicer's own tear-down can block), with a grace
        # that covers its bounded steps: the servicer's drain, the server stop,
        # the warmup join.
        engine_exit["exit"] = guarded_exit(1, grace_secs=ENGINE_EXIT_GRACE_SECS)
        loop.call_soon_threadsafe(stop_event.set)

    # The engine's processes are watched from before the first one starts: one
    # that exits during the launch ends the servicer instead of leaving it on a
    # ready report that never comes; one that exits later stops the server and
    # the servicer exits with it.
    watch = EngineProcessWatch(on_engine_exit)
    watch.start()
    logger.info("Launching TokenSpeed scheduler + AsyncLLM...")
    try:
        async_llm, scheduler_info = launch_engine(server_args)
    except RuntimeError:
        # The engine's launcher raised (a rank that reported a failure, or
        # anything else on its way up): the traceback is kept, the engine
        # processes it had started are terminated, and the servicer exits 1.
        watch.stop()
        watch.terminate_seen()
        logger.error("The TokenSpeed engine did not start", exc_info=True)
        raise guarded_exit(1) from None
    launched.set()
    # The engine's processes are all up by now: later children (a process
    # pool, a manager) are not the engine.
    watch.freeze()

    max_message_bytes = _grpc_max_message_bytes()
    server = grpc.aio.server(
        futures.ThreadPoolExecutor(max_workers=10),
        options=_grpc_server_options(max_message_bytes),
    )

    health_servicer = TokenSpeedHealthServicer(
        async_llm=async_llm,
        scheduler_info=scheduler_info,
    )
    health_pb2_grpc.add_HealthServicer_to_server(health_servicer, server)
    discovery_servicer = None

    if server_args.disaggregation_mode == "encode":
        # EPD encode worker: serve the vision-only encode loop via the encoder
        # service. ALSO mount a discovery-only scheduler surface so the
        # gateway's generic worker discovery (HealthCheck + GetModelInfo +
        # GetServerInfo, all over the TokenSpeedScheduler stub) can reach this
        # worker and register it.
        from smg_grpc_proto.generated import (
            tokenspeed_encoder_pb2,
            tokenspeed_encoder_pb2_grpc,
        )

        from smg_grpc_servicer.tokenspeed.encoder_servicer import (
            TokenSpeedEncoderServicer,
        )

        servicer = TokenSpeedEncoderServicer(
            async_llm=async_llm,
            server_args=server_args,
            scheduler_info=scheduler_info,
            health_servicer=health_servicer,
        )
        tokenspeed_encoder_pb2_grpc.add_TokenSpeedEncoderServicer_to_server(servicer, server)

        discovery_servicer = TokenSpeedEncodeDiscoveryServicer(
            async_llm=async_llm,
            server_args=server_args,
            scheduler_info=scheduler_info,
            health_servicer=health_servicer,
        )
        tokenspeed_scheduler_pb2_grpc.add_TokenSpeedSchedulerServicer_to_server(
            discovery_servicer, server
        )

        primary_service = tokenspeed_encoder_pb2.DESCRIPTOR.services_by_name[
            "TokenSpeedEncoder"
        ].full_name
        # Encode is fire-and-forget: the encoder servicer has nothing to drain
        # and its shutdown takes no bound.
        servicer_shutdown_kwargs: dict[str, float] = {}
    else:
        servicer = TokenSpeedSchedulerServicer(
            async_llm=async_llm,
            server_args=server_args,
            scheduler_info=scheduler_info,
            health_servicer=health_servicer,
        )
        tokenspeed_scheduler_pb2_grpc.add_TokenSpeedSchedulerServicer_to_server(servicer, server)

        from smg_grpc_servicer.realtime import register_unsupported_realtime

        register_unsupported_realtime(server, "tokenspeed")
        primary_service = tokenspeed_scheduler_pb2.DESCRIPTOR.services_by_name[
            "TokenSpeedScheduler"
        ].full_name
        # The scheduler servicer drains its in-flight requests for up to this
        # long before it ends the engine processes; the exit guard's grace
        # covers it.
        servicer_shutdown_kwargs = {"drain_timeout_secs": SHUTDOWN_DRAIN_SECS}

    service_names = (
        primary_service,
        "grpc.health.v1.Health",
        reflection.SERVICE_NAME,
    )
    reflection.enable_server_reflection(service_names, server)

    listen_addr = host_port(server_args.host, server_args.port)
    server.add_insecure_port(listen_addr)
    logger.info("TokenSpeed gRPC server listening on %s", listen_addr)

    await server.start()

    # Warmup on a background thread so the async server can handle the probe.
    warmup_thread = threading.Thread(
        target=_wait_and_warmup,
        args=(server_args, health_servicer, remainders),
        daemon=True,
    )
    warmup_thread.start()

    def _signal_handler() -> None:
        logger.info("Received shutdown signal")
        stop_event.set()

    for sig in (signal.SIGTERM, signal.SIGINT):
        try:
            loop.add_signal_handler(sig, _signal_handler)
        except NotImplementedError:
            # Windows and some exotic envs don't support loop.add_signal_handler.
            pass

    try:
        await stop_event.wait()
    finally:
        watch.stop()
        logger.info("Shutting down TokenSpeed gRPC server")
        try:
            await servicer.shutdown(**servicer_shutdown_kwargs)
        except Exception:  # noqa: BLE001
            logger.exception("servicer.shutdown() raised")
        if discovery_servicer is not None:
            try:
                await discovery_servicer.shutdown()
            except Exception:  # noqa: BLE001
                logger.exception("discovery_servicer.shutdown() raised")
        await server.stop(5.0)
        if warmup_thread.is_alive():
            warmup_thread.join(timeout=5.0)

    if engine_exit:
        # The engine ended on its own: the servicer exits with it, non-zero,
        # so an orchestrator restarts the pod instead of keeping a worker that
        # can no longer serve.
        logger.error("The TokenSpeed engine exited on its own; the servicer exits with code 1")
        raise engine_exit["exit"]


def _wait_and_warmup(
    server_args: ServerArgs,
    health_servicer: TokenSpeedHealthServicer,
    remainders: str,
) -> None:
    """Probe the gRPC server until it can generate one token, then set SERVING.

    Hits the external port so the warmup exercises transport, proto codec,
    and scheduler IPC end-to-end. ``remainders`` is the chunk-remainders
    knob's setting, read before the engine launched
    (:func:`read_remainders_setting`).
    """
    if os.getenv("TOKENSPEED_SKIP_GRPC_WARMUP", "0").lower() in ("1", "true", "yes"):
        logger.info("TOKENSPEED_SKIP_GRPC_WARMUP=1 — skipping warmup")
        health_servicer.set_serving()
        return

    if server_args.disaggregation_mode == "encode":
        # Encode workers run the vision tower only — no LM. The warmup's
        # stub.Generate would route through the scheduler Generate path and drive
        # the LM, SIGUSR1-killing the encode TP group. Skip it for this role.
        logger.info("encode role — skipping Generate warmup (no LM)")
        health_servicer.set_serving()
        return

    # Wildcard bind hosts aren't routable as destinations; dial loopback instead.
    grpc_url = loopback_target(server_args.host, server_args.port)
    max_message_bytes = _grpc_max_message_bytes()
    channel = grpc.insecure_channel(
        grpc_url,
        options=[
            ("grpc.max_send_message_length", max_message_bytes),
            ("grpc.max_receive_message_length", max_message_bytes),
        ],
    )
    stub = tokenspeed_scheduler_pb2_grpc.TokenSpeedSchedulerStub(channel)

    # GetModelInfo is the quickest confirmation the server is bound + the
    # engine is alive.
    deadline = time.time() + 180
    connected = False
    model_info = None
    while time.time() < deadline:
        try:
            model_info = stub.GetModelInfo(
                tokenspeed_scheduler_pb2.GetModelInfoRequest(),
                timeout=5,
            )
            connected = True
            break
        except Exception as e:  # noqa: BLE001
            logger.debug("Warmup: GetModelInfo not ready yet: %s", e)
            time.sleep(1)

    if not connected:
        logger.error("TokenSpeed gRPC warmup failed: GetModelInfo never succeeded")
        channel.close()
        return

    # Generative only — warmup is a 1-token generate.
    warmup_ok = False
    try:
        warmup = tokenspeed_scheduler_pb2.GenerateRequest(
            request_id=f"WARMUP_{time.time()}",
            tokenized=tokenspeed_scheduler_pb2.TokenizedInput(
                input_ids=[0],
                original_text="warmup",
            ),
            sampling_params=tokenspeed_scheduler_pb2.SamplingParams(
                temperature=0.0,
                max_new_tokens=1,
            ),
            stream=False,
        )
        final = None
        for resp in stub.Generate(warmup, timeout=600):
            final = resp
        if final is None or not final.HasField("complete"):
            logger.warning(
                "Warmup Generate returned no Complete frame (last=%r)",
                final,
            )
        else:
            logger.info("Warmup generation succeeded")
            warmup_ok = True
    except Exception as e:  # noqa: BLE001
        logger.warning("TokenSpeed warmup failed: %s", e)
    try:
        # The one-token request reached the scheduler; the planned warm-up
        # (every running-batch size and prefill token count the engine's
        # configuration admits, :mod:`smg_grpc_servicer.warmup`) runs over
        # the same channel before the health flips, under its budget.
        if warmup_ok:
            planned_warmup(server_args, model_info, channel, remainders)
    finally:
        channel.close()

    if warmup_ok:
        health_servicer.set_serving()
        logger.info("TokenSpeed gRPC server is ready to serve")
    else:
        # Stays NOT_SERVING so K8s readiness keeps this worker out of rotation.
        logger.error("TokenSpeed gRPC warmup did not produce a complete frame")


def planned_warmup(server_args: Any, model_info: Any, channel: Any, remainders: str) -> Any:
    """The planned warm-up over ``channel`` (the servicer's own port):
    the plan from the server arguments, the advertised model facts and the
    chunk-remainders setting (``remainders``, read at start), the level and
    budget from :data:`WARMUP_ENV`. The pass is an optimisation: a
    failed request is a logged line, and a failure of the pass itself (a
    thread the host refuses, an argument an engine release lacks) is one
    ERROR line, never a reason to stay NOT_SERVING (the one-token request
    already proved the path, and a raise would leave the caller before it
    flips the health). Returns the report, or ``None`` when nothing ran or
    the pass failed."""
    try:
        return _planned_warmup(server_args, model_info, channel, remainders)
    except Exception:  # noqa: BLE001 -- the pass is an optimisation; the server serves without it
        logger.exception("The planned warm-up failed; the server serves without it")
        return None


def _planned_warmup(server_args: Any, model_info: Any, channel: Any, remainders: str) -> Any:
    try:
        setting = parse_setting(
            os.environ.get(WARMUP_ENV), name=WARMUP_ENV, default_budget_secs=DEFAULT_BUDGET_SECS
        )
    except ValueError as error:
        logger.warning("%s; the planned warm-up is skipped", error)
        return None
    facts = {
        "max_context_length": getattr(model_info, "max_context_length", 0),
        "vocab_size": getattr(model_info, "vocab_size", 0),
    }
    # The inputs only when the knob is on, as on the Rust path: plan_for logs
    # the off reason and reads none, so a start that plans nothing logs no
    # chunk-remainders WARNING either.
    inputs = warmup_inputs(server_args, facts, remainders=remainders) if setting.enabled else None
    plan = plan_for(setting, inputs, knob=WARMUP_ENV)
    if plan is None:
        return None
    return run_warmup(plan, warmup_wire("", channel=channel), budget_secs=setting.budget_secs)
