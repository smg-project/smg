"""
SGLang gRPC Server

Standalone gRPC server entrypoint with integrated scheduler.
Handles server lifecycle, TLS, warmup, and shutdown.
"""

import asyncio
import json
import logging
import os
import signal
import threading
import time
from collections.abc import Callable
from concurrent import futures
from traceback import format_exc as get_exception_traceback
from typing import Any

import grpc
from grpc_health.v1 import health_pb2_grpc
from grpc_reflection.v1alpha import reflection
from sglang.srt.configs.model_config import ModelConfig
from sglang.srt.managers.disagg_service import start_disagg_service
from sglang.srt.runtime_context import publish
from sglang.srt.server_args import PortArgs, ServerArgs
from sglang.srt.utils import kill_process_tree
from smg_grpc_proto import sglang_scheduler_pb2, sglang_scheduler_pb2_grpc

from smg_grpc_servicer.hostport import host_port, loopback_target
from smg_grpc_servicer.rust_lifecycle import (
    EXIT_GRACE_SECS,
    ServicerConfigError,
    announce_kv_events_default,
    announce_servicer_impl,
    check_metrics_port_needs_rust,
    configuration_exit,
    guarded_exit,
)
from smg_grpc_servicer.sglang.compat import (
    get_disaggregation_types,
    resolve_auto_parsers,
    resolve_server_args,
)
from smg_grpc_servicer.sglang.config_view import EngineConfigView
from smg_grpc_servicer.sglang.health_servicer import SGLangHealthServicer
from smg_grpc_servicer.sglang.model_artifacts import prepare_model_metadata
from smg_grpc_servicer.sglang.request_manager import GrpcRequestManager, init_request_tracing
from smg_grpc_servicer.sglang.rust import (
    KV_EVENTS_ENV,
    METRICS_PORT_ENV,
    SERVICER_IMPL_ENV,
    bootstrap_ports,
    default_kv_events_config,
    serve_rust,
    servicer_impl_source,
)
from smg_grpc_servicer.sglang.rust_encode import refuse_a_frontend_receiver
from smg_grpc_servicer.sglang.scheduler_launcher import (
    SchedulerStartError,
    launch_scheduler_process_only,
    terminate_scheduler_processes,
)
from smg_grpc_servicer.sglang.scheduler_metrics import sidecar_port
from smg_grpc_servicer.sglang.scheduler_watchdog import wait_for_scheduler_shutdown
from smg_grpc_servicer.sglang.servicer import SGLangSchedulerServicer
from smg_grpc_servicer.sglang.start_defaults import apply_start_defaults, start_defaults_enabled
from smg_grpc_servicer.sglang.warmup import WARMUP_ENV, warmup_inputs, warmup_wire
from smg_grpc_servicer.warmup import parse_setting, plan_for, run_warmup

DisaggregationMode, FAKE_BOOTSTRAP_HOST = get_disaggregation_types()

logger = logging.getLogger(__name__)


async def _launch_scheduler_with_request_manager(
    server_args: ServerArgs,
    bootstrap_server=None,
):
    """Bind scheduler IPC endpoints before scheduler processes connect."""
    port_args = PortArgs.init_new(server_args)
    request_manager = GrpcRequestManager(
        server_args=server_args,
        port_args=port_args,
        bootstrap_server=bootstrap_server,
    )

    try:
        scheduler_info, launched_port_args, scheduler_procs = launch_scheduler_process_only(
            server_args=server_args,
            port_args=port_args,
        )
    except BaseException:
        await request_manager.shutdown()
        raise

    return scheduler_info, launched_port_args, scheduler_procs, request_manager


async def _cleanup_failed_startup(
    server,
    health_servicer,
    request_manager: GrpcRequestManager,
    scheduler_procs,
    encode_dispatch=None,
):
    """Release resources retained by an incomplete gRPC startup."""
    if health_servicer is not None:
        try:
            health_servicer.set_not_serving()
        except Exception:
            logger.exception("Failed to mark gRPC health as not serving")

    if server is not None:
        try:
            await server.stop(0)
        except Exception:
            logger.exception("Failed to stop partially started gRPC server")

    terminate_scheduler_processes(scheduler_procs)

    try:
        await request_manager.shutdown()
    except Exception:
        logger.exception("Failed to shut down request manager after startup failure")

    if encode_dispatch is not None:
        encode_dispatch.shutdown()


def handshake_model_info(server_args: ServerArgs, scheduler_info: dict, facts: Any) -> dict:
    """The model info this servicer reports at the handshake (``GetModelInfo``),
    from the scheduler's ready message where it carries the figure and the loaded
    model config otherwise.

    The ready message carries the engine's running figures (``status``,
    ``max_total_num_tokens``, ``max_req_input_len``, ``startup_time``) and no
    vocabulary, so ``vocab_size`` is the loaded model config's, whatever the model
    serves: the gateway bounds a pretokenized prompt's ids by this label, and a
    constant of one model family would let an id past a smaller table through.
    """
    # Classification labels from the HuggingFace config (if available), as
    # serving_classify.py::_get_id2label_mapping reads them; the JSON string is
    # the proto's transport of a dict like {0: "negative", 1: "positive"}.
    id2label, num_labels = facts.id2label, facts.num_labels
    id2label_json = json.dumps(id2label) if id2label else ""
    return {
        "model_name": server_args.model_path,
        "max_context_length": scheduler_info.get(
            "max_total_num_tokens", server_args.context_length or 8192
        ),
        "vocab_size": scheduler_info.get("vocab_size") or facts.vocab_size,
        "supports_vision": scheduler_info.get("supports_vision", False),
        "model_type": facts.model_type or None,
        "architectures": facts.architectures or None,
        "max_req_input_len": scheduler_info.get("max_req_input_len", 8192),
        "eos_token_ids": scheduler_info.get("eos_token_ids", []),
        "pad_token_id": scheduler_info.get("pad_token_id", 0),
        "bos_token_id": scheduler_info.get("bos_token_id", 1),
        # Classification model support
        "id2label_json": id2label_json,
        "num_labels": num_labels or 0,
    }


def _http_sidecar_ports(
    server_args: Any, on_request_manager_ready: Callable | None
) -> tuple[int, ...]:
    """The port SGLang's HTTP sidecar (/metrics, admin and profiling) binds
    once ``on_request_manager_ready`` fires (:func:`sidecar_port`). Empty
    without the callback: then nothing starts the sidecar."""
    if on_request_manager_ready is None:
        return ()
    return (sidecar_port(server_args),)


async def serve_grpc(
    server_args: ServerArgs,
    model_info: dict | None = None,
    on_request_manager_ready: Callable | None = None,
):
    """Start the standalone gRPC server with integrated scheduler.

    Args:
        server_args: Server configuration.
        model_info: Optional model metadata override.
        on_request_manager_ready: Optional async callback invoked with
            ``(request_manager, server_args, scheduler_info)`` once the
            ``GrpcRequestManager`` has been created but before the gRPC
            server starts accepting requests. sglang's HTTP sidecar uses
            this to wire its admin endpoints to the scheduler, so the
            callback signature is a public contract.
    """

    # The switch picks the request path (--servicer-impl, this package's flag
    # on SGLang's parser, else the environment, else the launcher's default);
    # the entrypoint and every ServerArgs flag stay the same, and the Router
    # cannot tell them apart.
    try:
        start_defaults_enabled()
        impl, origin = servicer_impl_source(server_args)
        announce_servicer_impl(impl, origin, SERVICER_IMPL_ENV, logger)
        if impl == "rust":
            if on_request_manager_ready is not None:
                # The state of every launch on the Rust servicer, so a note; a
                # warning when the launch asked for the sidecar's own /metrics
                # (--enable-metrics), whose frontend series it does not get.
                asked_for_metrics = bool(getattr(server_args, "enable_metrics", False))
                (logger.warning if asked_for_metrics else logger.info)(
                    "The Rust servicer has no request manager to wire SGLang's HTTP sidecar "
                    "to (its admin and profiling endpoints stay off); under --enable-metrics "
                    "the launcher serves the scheduler's metrics on the sidecar's port; the "
                    "frontend's request metrics are the servicer's own, on --metrics-port / %s; "
                    "the Python servicer (--servicer-impl python / %s=python) keeps the sidecar",
                    METRICS_PORT_ENV,
                    SERVICER_IMPL_ENV,
                )
            raise SystemExit(await serve_rust(server_args))
        # A metrics port under the Python servicer is a port nobody serves.
        check_metrics_port_needs_rust(impl, server_args, METRICS_PORT_ENV)
        # The Python servicer gets the Rust path's KV-events default too:
        # server args without --kv-events-config have SGLang's ZMQ publisher
        # on, at a port found free on this host, before the schedulers and the
        # servicer are built from them, so SubscribeKvEvents relays the events
        # a cache-aware router routes by (the rule, the opt-out and the log
        # line of `RustLauncher.serve`); a host with no free block of ports
        # is refused here as on the Rust path. The publishers' ports are drawn
        # clear of the listeners bound after the draw too: a prefill side's
        # bootstrap server (below), and SGLang's HTTP sidecar, which the
        # embedding process binds from `on_request_manager_ready` after the
        # schedulers started, whether or not metrics are on. The gRPC port is
        # kept clear by the draw itself.
        beside = (
            *bootstrap_ports(server_args),
            *_http_sidecar_ports(server_args, on_request_manager_ready),
        )
        # Declare before publish() below; SGLang refuses post-publish declarations.
        if default_kv_events_config(server_args, exclude=beside, skip_multinode=True) is not None:
            announce_kv_events_default("SGLang", KV_EVENTS_ENV, logger)
        prepare_model_metadata(server_args)
        if getattr(server_args, "language_only", False):
            refuse_a_frontend_receiver(server_args, "Python")
        resolve_server_args(server_args)
        apply_start_defaults(server_args)
    except ServicerConfigError as error:
        # A knob the servicer cannot use: one named ERROR line and exit code
        # 2, before any scheduler or engine work, not a traceback.
        raise configuration_exit(error, logger) from None

    # Install the process-wide runtime context before any sglang machinery
    # runs here. Since 0.5.18 the config is published per process and read
    # through `get_parallel()` rather than threaded from ServerArgs, so
    # anything that reads a parallel dimension (the load-snapshot reader is
    # the first) raises "config not published" until this happens. This
    # process fills sglang's TokenizerManager role, so it publishes the
    # tokenizer role exactly as the upstream engine entry point does; the
    # scheduler subprocesses publish their own role when they start.
    # Re-publish is last-publish-wins upstream, so this is safe if the caller
    # already published, provided it resolved any ``auto`` parser first:
    # SGLang refuses a declaration on a published record.
    resolve_auto_parsers(server_args)
    publish(server_args, role="tokenizer")

    # Tracing, as SGLang's own HTTP frontend initializes it in the process that
    # fills the tokenizer manager's role: the request manager starts each
    # request's trace from the Router's context in the call's metadata.
    if init_request_tracing():
        logger.info("Request tracing enabled: the engine's spans join the Router's trace")

    # Start bootstrap server BEFORE launching scheduler processes (only in PREFILL mode)
    # This ensures the bootstrap server is ready when prefill schedulers try to register
    bootstrap_server = None
    if server_args.disaggregation_mode == "prefill":
        bootstrap_server = start_disagg_service()
        if bootstrap_server:
            logger.info(
                "Bootstrap server started for disaggregation mode on %s:%s",
                server_args.host,
                server_args.disaggregation_bootstrap_port,
            )

    # Launch only the scheduler process(es) (no tokenizer/detokenizer needed for gRPC)
    logger.info("Launching scheduler process(es)...")
    try:
        (
            scheduler_info,
            port_args,
            scheduler_procs,
            request_manager,
        ) = await _launch_scheduler_with_request_manager(
            server_args=server_args,
            bootstrap_server=bootstrap_server,
        )
    except SchedulerStartError as error:
        # A scheduler process that died during its start, or reported a
        # failed start: there is no engine to serve, so the servicer exits
        # (code 1) instead of waiting on it, and says why without a traceback.
        logger.error("The scheduler process(es) did not start: %s", error)
        raise guarded_exit(1) from None

    server = None
    health_servicer = None
    servicer = None
    try:
        # Load model config to get HF config info (same as TokenizerManager does)
        model_config = ModelConfig.from_server_args(server_args)

        # Update model info from scheduler info and model config
        if model_info is None:
            model_info = handshake_model_info(
                server_args, scheduler_info, EngineConfigView(server_args, model_config).model
            )

        if on_request_manager_ready is not None:
            await on_request_manager_ready(request_manager, server_args, scheduler_info)

        # Create gRPC server
        server = grpc.aio.server(
            futures.ThreadPoolExecutor(max_workers=10),
            options=[
                ("grpc.max_send_message_length", 1024 * 1024 * 256),
                ("grpc.max_receive_message_length", 1024 * 1024 * 256),
                # Allow client HTTP/2 keepalive pings every 10s+.
                # Without this, the gRPC C-core default (300s minimum) causes
                # GOAWAY when clients send pings more frequently during long
                # requests (e.g. prefill) where no DATA frames flow.
                ("grpc.http2.min_ping_interval_without_data_ms", 10000),
                ("grpc.keepalive_permit_without_calls", True),
            ],
        )

        # Create standard health service (for Kubernetes probes)
        health_servicer = SGLangHealthServicer(
            request_manager=request_manager,
            scheduler_info=scheduler_info,
        )
        health_pb2_grpc.add_HealthServicer_to_server(health_servicer, server)

        # Add SGLang service
        servicer = SGLangSchedulerServicer(
            request_manager=request_manager,
            server_args=server_args,
            model_config=model_config,
            model_info=model_info,
            scheduler_info=scheduler_info,
            health_servicer=health_servicer,
        )
        sglang_scheduler_pb2_grpc.add_SglangSchedulerServicer_to_server(servicer, server)

        from smg_grpc_servicer.realtime import register_unsupported_realtime

        register_unsupported_realtime(server, "sglang")

        # Enable reflection
        SERVICE_NAMES = (
            sglang_scheduler_pb2.DESCRIPTOR.services_by_name["SglangScheduler"].full_name,
            "grpc.health.v1.Health",
            reflection.SERVICE_NAME,
        )
        reflection.enable_server_reflection(SERVICE_NAMES, server)

        # Start server
        listen_addr = host_port(server_args.host, server_args.port)
        if server_args.ssl_certfile and server_args.ssl_keyfile:
            if server_args.ssl_keyfile_password:
                raise ValueError(
                    "gRPC mode does not support encrypted SSL key files "
                    "(--ssl-keyfile-password). Please provide an unencrypted key "
                    "file when using --grpc-mode."
                )

            def _read_ssl_file(filepath: str, description: str) -> bytes:
                try:
                    with open(filepath, "rb") as f:
                        return f.read()
                except OSError as e:
                    raise ValueError(f"Failed to read {description} '{filepath}': {e}") from e

            private_key = _read_ssl_file(server_args.ssl_keyfile, "SSL key file")
            certificate_chain = _read_ssl_file(server_args.ssl_certfile, "SSL certificate file")
            root_certificates = None
            if server_args.ssl_ca_certs:
                root_certificates = _read_ssl_file(
                    server_args.ssl_ca_certs, "SSL CA certificates file"
                )

            if server_args.enable_ssl_refresh:
                # Use dynamic credentials so gRPC re-reads certs on each
                # new connection via the fetcher callback.
                _cert_mtime = os.path.getmtime(server_args.ssl_certfile)
                _key_mtime = os.path.getmtime(server_args.ssl_keyfile)
                _ca_mtime = (
                    os.path.getmtime(server_args.ssl_ca_certs) if server_args.ssl_ca_certs else None
                )

                def _cert_config_fetcher():
                    nonlocal _cert_mtime, _key_mtime, _ca_mtime
                    try:
                        new_cert_mt = os.path.getmtime(server_args.ssl_certfile)
                        new_key_mt = os.path.getmtime(server_args.ssl_keyfile)
                        new_ca_mt = (
                            os.path.getmtime(server_args.ssl_ca_certs)
                            if server_args.ssl_ca_certs
                            else None
                        )

                        if (
                            new_cert_mt == _cert_mtime
                            and new_key_mt == _key_mtime
                            and new_ca_mt == _ca_mtime
                        ):
                            return None  # No change

                        new_key = _read_ssl_file(server_args.ssl_keyfile, "SSL key file")
                        new_cert = _read_ssl_file(server_args.ssl_certfile, "SSL certificate file")
                        new_root = None
                        if server_args.ssl_ca_certs:
                            new_root = _read_ssl_file(
                                server_args.ssl_ca_certs,
                                "SSL CA certificates file",
                            )

                        logger.info("gRPC SSL certificate change detected, reloading.")
                        config = grpc.ssl_server_certificate_configuration(
                            [(new_key, new_cert)],
                            root_certificates=new_root,
                        )

                        # Update mtimes only after successful reload
                        _cert_mtime = new_cert_mt
                        _key_mtime = new_key_mt
                        _ca_mtime = new_ca_mt

                        return config
                    except Exception:
                        logger.exception(
                            "Failed to reload gRPC SSL certificates — "
                            "continuing with previous certificates."
                        )
                        return None

                try:
                    initial_config = grpc.ssl_server_certificate_configuration(
                        [(private_key, certificate_chain)],
                        root_certificates=root_certificates,
                    )
                    credentials = grpc.dynamic_ssl_server_credentials(
                        initial_config,
                        _cert_config_fetcher,
                    )
                except Exception as e:
                    raise ValueError(
                        f"Failed to create gRPC dynamic SSL credentials. "
                        f"Verify that --ssl-keyfile and --ssl-certfile contain "
                        f"valid, matching PEM data. Underlying error: {e}"
                    ) from e
                logger.info("gRPC SSL certificate auto-refresh enabled.")
            else:
                try:
                    credentials = grpc.ssl_server_credentials(
                        [(private_key, certificate_chain)],  # pairs: (key, cert)
                        root_certificates=root_certificates,
                    )
                except Exception as e:
                    raise ValueError(
                        f"Failed to create gRPC SSL credentials. Verify that "
                        f"--ssl-keyfile and --ssl-certfile contain valid, matching "
                        f"PEM data. Underlying error: {e}"
                    ) from e
            bound_port = server.add_secure_port(listen_addr, credentials)
            if bound_port == 0:
                raise RuntimeError(
                    f"Failed to bind gRPC TLS server to {listen_addr}. "
                    f"Check that the port is available and SSL credentials are valid."
                )
            logger.info(f"gRPC server (TLS) listening on {listen_addr}")
        else:
            server.add_insecure_port(listen_addr)
            logger.info(f"gRPC server listening on {listen_addr}")

        await server.start()
    except BaseException:
        logger.exception("gRPC startup failed, releasing scheduler resources")
        await _cleanup_failed_startup(
            server,
            health_servicer,
            request_manager,
            scheduler_procs,
            encode_dispatch=servicer.encode_dispatch if servicer is not None else None,
        )
        raise

    warmup_thread = None
    scheduler_exit: SystemExit | None = None
    try:
        # Start warmup in a separate thread
        warmup_thread = threading.Thread(
            target=_wait_and_warmup_grpc,
            args=(server_args, health_servicer),
        )
        warmup_thread.start()

        # Handle shutdown signals
        loop = asyncio.get_running_loop()
        stop_event = asyncio.Event()

        def signal_handler():
            logger.info("Received shutdown signal")
            stop_event.set()

        for sig in (signal.SIGTERM, signal.SIGINT):
            loop.add_signal_handler(sig, signal_handler)

        if await wait_for_scheduler_shutdown(scheduler_procs, stop_event):
            # The engine ended on its own: the servicer exits with it, non-zero,
            # so an orchestrator restarts the pod instead of keeping a worker
            # that can no longer serve. The guard is armed here, ahead of the
            # shutdown below (the request manager's own tear-down can block),
            # with a grace that covers its bounded steps.
            scheduler_exit = guarded_exit(1, grace_secs=EXIT_GRACE_SECS + 10.0)
    finally:
        logger.info("Shutting down gRPC server")

        # Mark unhealthy first so probes and load balancers stop routing new
        # requests before we drain.
        health_servicer.set_not_serving()

        # Drain in-flight RPCs with the request manager's ZMQ sockets still
        # open, then tear it down. Closing ZMQ before server.stop() drops the
        # backing channel out from under streams that are still draining, so
        # they error instead of completing.
        await server.stop(5.0)
        await servicer.shutdown()

        # Wait for warmup thread to finish
        if warmup_thread is not None and warmup_thread.is_alive():
            logger.info("Waiting for warmup thread to finish...")
            warmup_thread.join(timeout=5.0)

        # Terminate scheduler processes before exiting to avoid atexit hang
        # The scheduler processes have SIGINT ignored, so they won't get KeyboardInterrupt
        terminate_scheduler_processes(scheduler_procs)

    if scheduler_exit is not None:
        logger.error("A scheduler process exited on its own; the servicer exits with code 1")
        raise scheduler_exit


def _execute_grpc_server_warmup(server_args: ServerArgs):
    """Execute warmup for gRPC server by checking health and sending test request."""
    try:
        # Connect to the gRPC server
        grpc_url = loopback_target(server_args.host, server_args.port)
        channel = grpc.insecure_channel(
            grpc_url,
            options=[
                ("grpc.max_send_message_length", 1024 * 1024 * 256),
                ("grpc.max_receive_message_length", 1024 * 1024 * 256),
            ],
        )
        stub = sglang_scheduler_pb2_grpc.SglangSchedulerStub(channel)

        # Wait until the server is launched (poll GetModelInfo)
        success = False
        last_error = None
        for _ in range(120):
            time.sleep(1)
            try:
                request = sglang_scheduler_pb2.GetModelInfoRequest()
                response = stub.GetModelInfo(request, timeout=5)
                success = True
                break
            except Exception as e:
                last_error = str(e)
                pass

        if not success:
            error_msg = (
                "gRPC server warmup failed: Could not connect to server"
                f" after 120 seconds. Last error: {last_error}"
            )
            logger.error(error_msg)
            channel.close()
            kill_process_tree(os.getpid())
            return False

        # Get model info to determine if it's generation or embedding
        is_generation = response.is_generation

        # Send a warmup request
        logger.info("Sending warmup request to gRPC server...")
        max_new_tokens = 8 if is_generation else 1

        if is_generation:
            warmup_request_kwargs = {
                "request_id": f"WARMUP_{time.time()}",
                "tokenized": sglang_scheduler_pb2.TokenizedInput(
                    input_ids=[
                        123,
                        456,
                        789,
                        234,
                        567,
                        890,
                        345,
                    ],  # Random-looking but safe token IDs
                    original_text="warmup request",
                ),
                "sampling_params": sglang_scheduler_pb2.SamplingParams(
                    temperature=0.0,
                    top_p=1.0,
                    top_k=1,
                    repetition_penalty=1.0,
                    n=1,
                    max_new_tokens=max_new_tokens,
                ),
                "stream": False,
            }

            # Set disaggregation params if needed
            if server_args.disaggregation_mode != DisaggregationMode.NULL.value:
                warmup_request_kwargs["disaggregated_params"] = (
                    sglang_scheduler_pb2.DisaggregatedParams(
                        bootstrap_host=FAKE_BOOTSTRAP_HOST,
                        bootstrap_room=0,
                    )
                )

            warmup_request = sglang_scheduler_pb2.GenerateRequest(**warmup_request_kwargs)

            # Send the warmup request
            try:
                responses = list(stub.Generate(warmup_request, timeout=600))
                # Check if we got a valid complete response (errors use gRPC status, not in-band)
                if responses and responses[-1].HasField("complete"):
                    logger.info("gRPC warmup request completed successfully")
                    success = True
                else:
                    logger.warning("gRPC warmup request returned no complete response")
                    success = False
            except Exception as e:
                error_msg = f"gRPC warmup request failed: {e}"
                logger.error(error_msg)
                channel.close()
                kill_process_tree(os.getpid())
                return False
            # The first request reached the scheduler; the planned warm-up
            # (every running-batch size and prefill token count the engine's
            # configuration admits, :mod:`smg_grpc_servicer.warmup`) runs over
            # the same channel before the health flips, under its budget.
            if success:
                planned_warmup(server_args, response, channel)
        else:
            # For embedding models
            warmup_request = sglang_scheduler_pb2.EmbedRequest(
                request_id=f"WARMUP_{time.time()}",
                tokenized=sglang_scheduler_pb2.TokenizedInput(
                    input_ids=[10, 11, 12],
                    original_text="test embedding",
                ),
            )

            try:
                response = stub.Embed(warmup_request, timeout=600)
                # EmbedResponse is flat; errors use gRPC status, not in-band
                if response.embedding_dim > 0:
                    logger.info("gRPC warmup request completed successfully")
                    success = True
                else:
                    logger.warning("gRPC warmup: embed response has zero embedding_dim")
                    success = False
            except Exception as e:
                error_msg = f"gRPC warmup request failed: {e}"
                logger.error(error_msg)
                channel.close()
                kill_process_tree(os.getpid())
                return False

        channel.close()
        return success

    except Exception as e:
        error_msg = f"gRPC warmup failed with exception: {e}\n{get_exception_traceback()}"
        logger.error(error_msg)
        try:
            channel.close()
        except Exception:
            pass
        kill_process_tree(os.getpid())
        return False


def planned_warmup(server_args: ServerArgs, model_info: Any, channel: Any) -> Any:
    """The planned warm-up over ``channel`` (the servicer's own port):
    the plan from the server arguments and the advertised model facts, the
    level and budget from :data:`WARMUP_ENV`. The pass is an optimisation: a
    failed request is a logged line, and a failure of the pass itself (a
    thread the host refuses, an argument an engine release lacks) is one
    ERROR line, never the end of the process (the first request's success
    already proved the path, and the caller's own guard would exit on a
    raise). Returns the report, or ``None`` when nothing ran or the pass
    failed."""
    try:
        return _planned_warmup(server_args, model_info, channel)
    except Exception:  # noqa: BLE001 -- the pass is an optimisation; the server serves without it
        logger.exception("The planned warm-up failed; the server serves without it")
        return None


def _planned_warmup(server_args: ServerArgs, model_info: Any, channel: Any) -> Any:
    try:
        setting = parse_setting(os.environ.get(WARMUP_ENV), name=WARMUP_ENV)
    except ValueError as error:
        logger.warning("%s; the planned warm-up is skipped", error)
        return None
    if server_args.disaggregation_mode != DisaggregationMode.NULL.value:
        # This servicer's own warm-up request above carried the stand-in
        # bootstrap already; the planned pass on a prefill or decode side is
        # the Rust launcher's (this servicer's start-up is kept as it is).
        logger.info("Planned warm-up: none on a disaggregation role on this servicer")
        return None
    facts = {
        "is_generation": bool(getattr(model_info, "is_generation", True)),
        "max_context_length": getattr(model_info, "max_context_length", 0),
        "vocab_size": getattr(model_info, "vocab_size", 0),
        "default_sampling_params_json": str(
            getattr(model_info, "default_sampling_params_json", "") or ""
        ),
    }
    # This servicer's generate path forwards no rank pin, so the plan is one
    # rank's (the engine's own load balancing places its requests).
    plan = plan_for(setting, warmup_inputs(server_args, facts, pins_ranks=False), knob=WARMUP_ENV)
    if plan is None:
        return None
    return run_warmup(plan, warmup_wire("", channel=channel), budget_secs=setting.budget_secs)


def _wait_and_warmup_grpc(
    server_args: ServerArgs,
    health_servicer: SGLangHealthServicer | None = None,
):
    """Wait for gRPC server to be ready and execute warmup."""
    if not server_args.skip_server_warmup:
        if not _execute_grpc_server_warmup(server_args):
            return
    else:
        logger.info("Skipping gRPC server warmup (skip_server_warmup=True)")

    # Mark health service as SERVING after warmup completes
    if health_servicer:
        health_servicer.set_serving()

    logger.info("The server is fired up and ready to roll!")
