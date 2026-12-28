"""SGLang EPD startup behind the native launcher."""

import asyncio
import json
import logging
import os
import signal
import sys
import tempfile
from pathlib import Path

from smg_grpc_servicer.hostport import host_port
from smg_grpc_servicer.rust_lifecycle import (
    DEFAULT_DRAIN_SECS,
    default_socket_dir,
    env_float,
    prepare_socket_dir,
    read_warmup_setting,
)

from .epd_plugin import EVENTS_ENV, ROLE_ENV
from .mm_defaults import encoder_dtype, fetch_options
from .rust import DRAIN_SECS_ENV
from .warmup import WARMUP_ENV

logger = logging.getLogger(__name__)

PROCESSOR_CONTRACT = "smg-image-grid-v1"
MAX_CONTEXT_BYTES = 48 * 1024**3
DEFAULT_MAX_ACTIVE = 256
DEFAULT_MAX_EXECUTION_CAPACITY = 8
_MEMORY_BUDGET_NUMERATOR = 1
_MEMORY_BUDGET_DENOMINATOR = 2
_CGROUP_V2_MEMORY_MAX = Path("/sys/fs/cgroup/memory.max")
_CGROUP_V1_MEMORY_LIMIT = Path("/sys/fs/cgroup/memory/memory.limit_in_bytes")
_PROC_MEMINFO = Path("/proc/meminfo")
_CGROUP_UNLIMITED_SENTINEL = 1 << 60
_DTYPE_ALIASES = {"half": "float16", "float": "float32"}
_SUPPORTED_VISUAL_DTYPES = frozenset({"float16", "bfloat16", "float32"})
_PREFERRED_VISUAL_DTYPES = ("bfloat16", "float16")
_VISUAL_MODULE_ATTRS = ("visual", "vision_model", "vision_tower", "vision")


def _parse_positive_int_arg(raw, flag_name):
    """Parse and validate a positive integer CLI argument value."""
    if isinstance(raw, bool) or isinstance(raw, float):
        raise ValueError(f"{flag_name} must be a positive integer")
    try:
        value = int(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{flag_name} must be a positive integer") from exc
    if value <= 0:
        raise ValueError(f"{flag_name} must be a positive integer")
    return value


def resolve_max_active(args=None):
    """Derive encoder admission cap from native --max-running-requests, defaulting to 256."""
    raw = getattr(args, "max_running_requests", None)
    if raw is None:
        return DEFAULT_MAX_ACTIVE
    return _parse_positive_int_arg(raw, "--max-running-requests")


def _host_memory_bytes():
    """Detect total host RAM via POSIX sysconf, falling back to /proc/meminfo."""
    try:
        page_size = os.sysconf("SC_PAGE_SIZE")
        phys_pages = os.sysconf("SC_PHYS_PAGES")
        if page_size > 0 and phys_pages > 0:
            return int(page_size) * int(phys_pages)
    except (AttributeError, OSError, ValueError):
        pass
    try:
        for line in _PROC_MEMINFO.read_text().splitlines():
            if line.startswith("MemTotal:"):
                parts = line.split()
                if len(parts) >= 2:
                    kb = int(parts[1])
                    if kb > 0:
                        return kb * 1024
                break
    except (OSError, ValueError):
        pass
    return None


def available_memory_bytes():
    """Respect container cgroup v2/v1 memory limits, falling back to host RAM."""
    host_ram = _host_memory_bytes()
    try:
        raw = _CGROUP_V2_MEMORY_MAX.read_text().strip()
    except OSError:
        raw = None
    if raw is not None:
        if raw != "max":
            try:
                value = int(raw)
                if value > 0:
                    return min(value, host_ram) if host_ram is not None else value
            except ValueError:
                pass
        return host_ram
    try:
        value = int(_CGROUP_V1_MEMORY_LIMIT.read_text().strip())
        if 0 < value < _CGROUP_UNLIMITED_SENTINEL:
            return min(value, host_ram) if host_ram is not None else value
    except (OSError, ValueError):
        pass
    return host_ram


def resolve_max_context_bytes():
    """Derive encoder context memory budget as 50% of container/host RAM, defaulting to 48 GiB."""
    mem_bytes = available_memory_bytes()
    if mem_bytes is None or mem_bytes <= 0:
        return MAX_CONTEXT_BYTES
    return max(1, (mem_bytes * _MEMORY_BUDGET_NUMERATOR) // _MEMORY_BUDGET_DENOMINATOR)


def max_execution_capacity(max_batch_size=None):
    """Bound concurrent Python/GPU execution slots so bursts queue cleanly in Rust."""
    if max_batch_size is not None and not isinstance(max_batch_size, bool):
        value = int(max_batch_size)
        if value > 0:
            return value
    return DEFAULT_MAX_EXECUTION_CAPACITY


def resolve_max_cpu(execution_capacity, max_batch_size=None):
    """Resolve CPU preprocessing concurrency from SMG_SGLANG_MM_MAX_INFLIGHT or derived default."""
    raw = os.environ.get("SMG_SGLANG_MM_MAX_INFLIGHT")
    if raw is not None:
        try:
            value = int(raw)
        except ValueError as error:
            raise ValueError("SMG_SGLANG_MM_MAX_INFLIGHT must be positive integer") from error
        if value <= 0:
            raise ValueError("SMG_SGLANG_MM_MAX_INFLIGHT must be positive integer")
        return value
    batch_cap = 2 * max_execution_capacity(max_batch_size)
    return max(1, min(available_cpus(), execution_capacity, batch_cap))


def _normalize_dtype(value):
    """Normalize torch dtype strings (e.g. ``torch.bfloat16``, ``half``) to canonical names."""
    dtype = str(value).removeprefix("torch.")
    return _DTYPE_ALIASES.get(dtype, dtype)


def _resolve_visual_dtype(model, fallback_dtype):
    """Resolve a supported floating wire dtype for the vision encoder across VLM layouts."""
    fallback = _normalize_dtype(fallback_dtype)
    for attr in _VISUAL_MODULE_ATTRS:
        module = getattr(model, attr, None)
        if module is None:
            continue
        dtype = getattr(module, "dtype", None)
        if dtype is not None:
            normalized = _normalize_dtype(dtype)
            if normalized in _SUPPORTED_VISUAL_DTYPES:
                return normalized
        params = getattr(module, "parameters", None)
        if callable(params):
            seen = {
                _normalize_dtype(param.dtype)
                for param in params()
                if getattr(param, "dtype", None) is not None
            }
            if fallback in _PREFERRED_VISUAL_DTYPES and fallback in seen:
                return fallback
            for preferred in _PREFERRED_VISUAL_DTYPES:
                if preferred in seen:
                    return preferred
            if seen == {"float32"}:
                return "float32"
    return fallback


def available_cpus():
    """Respect CPU affinity and cgroup v2 quota when deriving preprocessing capacity."""
    count = (
        len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 1
    )
    try:
        quota, period = Path("/sys/fs/cgroup/cpu.max").read_text().split()
        if quota != "max":
            count = min(count, max(1, int(quota) // int(period)))
    except (OSError, ValueError, ZeroDivisionError):
        pass
    return max(1, count)


def complete(args, role):
    """Derive native contracts and finite limits instead of requiring duplicated deployment JSON."""
    restricted = (
        ("nnodes", "pp_size", "dp_size", "attn_dp_size")
        if role == "encoder"
        else ("nnodes", "pp_size")
    )
    for field in restricted:
        if getattr(args, field, 1) != 1:
            raise ValueError(f"managed EPD {role} does not support native {field} != 1")
    if getattr(args, "enable_unified_memory", False):
        raise ValueError("managed EPD does not support unified-memory KV envelopes")
    revision = getattr(args, "revision", None)
    if not revision:
        raise ValueError("managed workers require a pinned native --revision")
    advertise_host = args.host
    if advertise_host in ("0.0.0.0", "::"):
        from sglang.srt.utils.network import get_local_ip_auto

        advertise_host = get_local_ip_auto()
    dtype = args.dtype
    if dtype == "auto":
        from sglang.srt.configs.model_config import ModelConfig

        dtype = ModelConfig.from_server_args(args).dtype
    config = dict(
        role=role,
        model_revision=revision,
        processor_contract=PROCESSOR_CONTRACT,
        embedding_dtype=_normalize_dtype(dtype),
        kv_backend=args.disaggregation_transfer_backend,
        embedding_backend=args.encoder_transfer_backend,
        topology_contract=f"single-host-tp{args.tp_size}",
        bootstrap_host=advertise_host,
        bootstrap_port=args.disaggregation_bootstrap_port,
        tp_size=args.tp_size,
    )
    if role == "encoder":
        from smg_grpc_servicer.mm_item_limits import sglang_item_limits

        if not (1 <= args.port <= 65525):
            raise ValueError("managed encoder --port must be in 1..=65525 (control uses port + 10)")
        max_active, max_receivers = resolve_max_active(args), 8
        read_warmup_setting(WARMUP_ENV)
        mm_item_limits = sglang_item_limits(args)
        engine_item_limits = {
            modality: int(count)
            for entry in mm_item_limits.split(",")
            if entry
            for modality, count in [entry.split("=", 1)]
        }
        config.update(
            max_active=max_active,
            max_context_bytes=resolve_max_context_bytes(),
            control_listen=host_port(args.host or "0.0.0.0", args.port + 10),
            receive_endpoint=f"http://{host_port(advertise_host, args.port)}",
            max_receivers=max_receivers,
            max_control_bytes=256 * 1024**2,
            max_images=1024,
            mm_item_limits=mm_item_limits,
            partial_cache_hit=True,
            max_http_connections=max_active * (max_receivers + 1) + 16,
            processor_options={
                "model_id": args.model_path,
                "engine_item_limits": engine_item_limits,
                **fetch_options(),
            },
            shutdown_timeout_seconds=env_float(DRAIN_SECS_ENV, DEFAULT_DRAIN_SECS, positive=True),
        )
        if getattr(args, "enable_metrics", None) is not None:
            config["enable_metrics"] = bool(args.enable_metrics)
    else:
        config.update(max_records=16384, max_duration_ms=122000)
    return config


def _control_reserve_bytes(config, budget_bytes=None):
    """Reserve shared queued-control memory inside the encoder context byte budget."""
    if budget_bytes is None:
        budget_bytes = config.get("max_context_bytes")
        if budget_bytes is None:
            budget_bytes = resolve_max_context_bytes()
    return min(
        config["max_active"] * config["max_control_bytes"],
        max(config["max_control_bytes"], budget_bytes // 8),
    )


def encoder_window(config, max_batch_size=None):
    """Keep the native slot count and leave a shared CPU budget after controls and cache."""
    work_bytes = (
        config["max_context_bytes"]
        - config["max_queued_control_bytes"]
        - config["item_cache_bytes"]
        - config.get("native_host_cache_bytes", 0)
    )
    if work_bytes <= 0:
        raise ValueError("managed E context limit cannot admit queued controls and native work")
    capacity = min(config["max_active"], max_execution_capacity(max_batch_size))
    return capacity, work_bytes


class ManagedBootstrap:
    """Lifecycle wrapper for SGLang's ``EncoderBootstrapServer`` on managed Prefill ranks."""

    def __init__(self, args):
        """Store server arguments for deferred bootstrap listener startup."""
        self.args, self.server = args, None

    def start(self):
        """Start the encoder bootstrap HTTP listener on the configured host/port."""
        from sglang.srt.disaggregation.encoder.receiver import EncoderBootstrapServer

        self.server = EncoderBootstrapServer(
            host=self.args.host, port=self.args.encoder_bootstrap_port, urls=[]
        )

    def shutdown(self):
        """Close the encoder bootstrap listener if it was started."""
        if self.server is not None:
            self.server.close()


def launcher(config):
    """Build a ``SglangLauncher`` subclass configured for managed P or D startup."""
    from smg_grpc_servicer.sglang.rust import SglangLauncher

    class ManagedLauncher(SglangLauncher):
        ipc_prefix = "sglang-managed-servicer"

        def server_extras(self, args, tokenizer_dir):
            """Validate P/D CLI flags and attach serialized ``managed_config`` JSON."""
            if args.disaggregation_mode != config["role"]:
                raise ValueError("managed role must equal native disaggregation mode")
            if not args.language_only:
                raise ValueError("managed P/D requires --language-only")
            from .prepared_input import supports_routing_labels

            return {
                "managed_config": json.dumps(
                    {**config, "disable_routing_labels": not supports_routing_labels()}
                )
            }

        def warmup_inputs(self, args, facts):
            """Plan text-only stand-in warmup; managed P/D has no frontend encoder dispatch."""
            from smg_grpc_servicer.sglang.warmup import warmup_inputs as sglang_warmup_inputs

            return sglang_warmup_inputs(args, facts, prefill_step=self._prefill_step)

        def launch(self, args, handshake_port, facts):
            """Attach the managed Prefill bootstrap listener, then delegate to ``SglangLauncher.launch``."""
            self.encode = ManagedBootstrap(args) if config["role"] == "prefill" else None
            return super().launch(args, handshake_port, facts)

    return ManagedLauncher()


def run_server(args):
    """Entry point dispatching managed E, P, or D worker startup behind SGLang's launcher."""
    from smg_grpc_servicer.sglang.rust import resolve_servicer_impl

    if resolve_servicer_impl(args) != "rust":
        raise ValueError("managed EPD requires the Rust servicer")
    if args.encoder_only:
        return encoder_main(args)
    config = complete(args, args.disaggregation_mode)
    if config["role"] not in ("prefill", "decode"):
        raise ValueError("managed P/D requires native --disaggregation-mode prefill or decode")
    os.environ[ROLE_ENV] = config["role"]
    socket_dir = prepare_socket_dir(default_socket_dir())
    with tempfile.TemporaryDirectory(prefix="smg-managed-", dir=socket_dir) as directory:
        endpoint = f"ipc://{directory}/metadata.sock" if config["role"] == "prefill" else None
        config["metadata_endpoint"] = endpoint
        if endpoint:
            os.environ[EVENTS_ENV] = endpoint
        else:
            os.environ.pop(EVENTS_ENV, None)
        from .epd_plugin import load_role_hooks

        load_role_hooks()
        raise SystemExit(asyncio.run(launcher(config).serve(args)))


def _dead_tp_follower(tp_processes):
    """Return ``(rank, detail)`` for the first TP follower that exited or failed liveness."""
    for rank, process in enumerate(tp_processes or (), start=1):
        try:
            alive = process.is_alive()
            exitcode = getattr(process, "exitcode", None)
        except Exception as exc:
            return rank, f"liveness check failed ({exc})"
        if not alive:
            return rank, exitcode
    return None


async def wait_encoder_shutdown(server, stopped, tp_processes=(), poll_interval=1.0):
    """Poll Rust ``ManagedEncoderServer`` and TP follower health until stopped or failed."""
    while not stopped.is_set():
        error = server.last_error()
        if error or not server.running():
            raise RuntimeError(f"Rust encoder control server stopped: {error or 'server exited'}")
        dead = _dead_tp_follower(tp_processes)
        if dead is not None:
            rank, detail = dead
            raise RuntimeError(
                f"Managed encoder TP follower rank {rank} exited unexpectedly (exitcode={detail})"
            )
        try:
            await asyncio.wait_for(stopped.wait(), poll_interval)
        except asyncio.TimeoutError:  # noqa: UP041 - Python 3.10
            pass


def _init_encoder_tracing(args=None) -> bool:
    """Initialize SGLang's tracer in the managed encoder process when --enable-trace is on."""
    requested = bool(getattr(args, "enable_trace", False))
    try:
        from sglang.srt.runtime_context import get_observability
    except ImportError as exc:
        if requested:
            logger.warning("Encoder request tracing unavailable in this SGLang: %s", exc)
        return False
    try:
        observability = get_observability()
    except (RuntimeError, ValueError) as exc:
        if requested:
            logger.warning("Encoder request tracing not started: %s", exc)
        return False
    if not getattr(observability, "enable_trace", False):
        return False
    try:
        from sglang.srt.observability.trace import (
            get_global_tracing_enabled,
            process_tracing_init,
            trace_set_thread_info,
        )
    except ImportError as exc:
        logger.warning("Encoder request tracing unavailable in this SGLang: %s", exc)
        return False
    if get_global_tracing_enabled():
        return True
    try:
        process_tracing_init(
            observability.otlp_traces_endpoint,
            observability.otlp_service_name,
            trace_modules=observability.trace_modules,
        )
    except RuntimeError as exc:
        logger.warning("Encoder request tracing not started: %s", exc)
        return False
    trace_set_thread_info("Encoder")
    return True


async def serve(config, args):
    """Rust owns the E gRPC control plane; Python runs TP/GPU work and the P->E HTTP facade."""
    from smg.smg_rs import ManagedEncoderServer

    from smg_grpc_servicer.sglang.model_artifacts import encoder_artifact_dirs

    from .epd_encoder import launch_runtime, native_host_cache_bytes, serve_native, warmup_encoder

    warmup_setting = read_warmup_setting(WARMUP_ENV)
    config["processor_options"].update(fetch_options(overrides=config["processor_options"]))
    model_dir, tokenizer_dir = encoder_artifact_dirs(args)
    backend = launch_runtime(args, config["max_active"])
    server = native_task = shutdown_deadline = None
    pending_warmup = set()
    stopped = asyncio.Event()
    previous = {}
    loop = asyncio.get_running_loop()
    try:
        if _init_encoder_tracing(args):
            logger.info("Encoder request tracing enabled: encoder spans join the Router's trace")
        if not hasattr(backend.encoder.preprocessor, "max_artifact_bytes"):
            raise RuntimeError("native rank zero did not install the managed Rust bridge")

        vision_dtype = encoder_dtype(
            os.environ.get("SMG_SGLANG_MM_DTYPE"),
            lambda: _resolve_visual_dtype(backend.encoder.model, config["embedding_dtype"]),
        )
        hf_config = backend.encoder.model_config.hf_config
        from .config_view import v41_vision

        vision_geom = v41_vision(hf_config)
        if getattr(hf_config, "model_type", None) == "deepseek_v41" and vision_geom is None:
            raise ValueError(
                "managed DeepSeek-V4.1 encoder requires positive vision_patch_size and "
                "vision_downsample_ratio on the served model config"
            )
        config.setdefault("max_context_bytes", resolve_max_context_bytes())
        config["item_cache_bytes"] = backend.encoder._smg_item_cache_budget_bytes
        config["native_host_cache_bytes"] = native_host_cache_bytes(backend.encoder)
        max_batch_size = getattr(backend.scheduler, "max_batch_size", None)
        config["max_queued_control_bytes"] = _control_reserve_bytes(config)
        config["execution_capacity"], config["max_cpu_work_bytes"] = encoder_window(
            config, max_batch_size=max_batch_size
        )
        config["max_artifact_bytes"] = config["max_cpu_work_bytes"]
        config["max_cpu"] = resolve_max_cpu(
            config["execution_capacity"], max_batch_size=max_batch_size
        )
        config["processor_options"].update(
            model_dir=model_dir, max_inflight=config["max_cpu"], encoder_dtype=vision_dtype
        )
        if vision_geom is not None:
            config["processor_options"].update(
                vision_patch_size=vision_geom[0],
                vision_downsample_ratio=vision_geom[1],
            )
        config.update(
            model_path=args.model_path,
            tokenizer_path=tokenizer_dir,
            served_model_name=args.served_model_name or args.model_path,
            model_type=hf_config.model_type,
            http_listen=host_port(args.host or "0.0.0.0", args.port),
        )
        if getattr(args, "enable_metrics", None) is not None:
            config["enable_metrics"] = bool(args.enable_metrics)
        socket_dir = prepare_socket_dir(default_socket_dir())
        with tempfile.TemporaryDirectory(prefix="smg-encoder-", dir=socket_dir) as directory:
            config["native_commands"] = f"ipc://{directory}/commands.sock"
            config["native_events"] = f"ipc://{directory}/events.sock"
            server = ManagedEncoderServer(
                json.dumps(config),
                config["processor_options"],
                tokenizer_dir,
                config["max_artifact_bytes"],
            )
            stop_task = None
            try:
                backend.start()
                previous = {
                    sig: signal.signal(
                        sig,
                        lambda _s, _f: loop.call_soon_threadsafe(
                            lambda: (server.drain(), stopped.set())
                        ),
                    )
                    for sig in (signal.SIGTERM, signal.SIGINT)
                }
                stop_task = asyncio.create_task(
                    wait_encoder_shutdown(
                        server, stopped, getattr(backend, "tp_processes", None) or ()
                    )
                )

                def _raise_done_errors(done, *tasks):
                    errors = [
                        exc
                        for task in tasks
                        if task in done
                        and not task.cancelled()
                        and (exc := task.exception()) is not None
                    ]
                    for exc in errors[1:]:
                        logger.error(
                            "Managed encoder concurrent task failed: %s", exc, exc_info=exc
                        )
                    if errors:
                        raise errors[0]
                    for task in tasks:
                        if task in done and task.cancelled():
                            logger.error(
                                "Managed encoder task ended cancelled unexpectedly: %r", task
                            )
                            task.result()

                if warmup_setting.enabled:
                    warmup_task = asyncio.create_task(
                        warmup_encoder(backend, server, warmup_setting, pending_warmup)
                    )
                    done, _ = await asyncio.wait(
                        (stop_task, warmup_task), return_when=asyncio.FIRST_COMPLETED
                    )
                    if stop_task in done and warmup_task not in done:
                        warmup_task.cancel()
                        await asyncio.gather(warmup_task, return_exceptions=True)
                    _raise_done_errors(done, stop_task, warmup_task)
                else:
                    logger.info("Planned warm-up off (%s=off)", WARMUP_ENV)
                if not stopped.is_set() and not stop_task.done():
                    native_task = asyncio.create_task(
                        serve_native(config, backend, server.reserve_cpu_bytes)
                    )
                    done, _ = await asyncio.wait(
                        (stop_task, native_task), return_when=asyncio.FIRST_COMPLETED
                    )
                    _raise_done_errors(done, stop_task, native_task)
            except Exception as exc:
                logger.exception("Managed encoder shutting down after an error: %s", exc)
                raise
            finally:
                if stop_task is not None:
                    stop_task.cancel()
                    await asyncio.gather(stop_task, return_exceptions=True)
                logged_fatal = None

                def _check_fatal():
                    nonlocal logged_fatal
                    fatal = server.last_error()
                    if fatal and fatal != logged_fatal:
                        logger.error("Managed encoder fatal server error: %s", fatal)
                        logged_fatal = fatal
                    return fatal

                _check_fatal()
                server.drain()
                shutdown_deadline = loop.time() + config["shutdown_timeout_seconds"]
                while server.active():
                    _check_fatal()
                    if loop.time() >= shutdown_deadline:
                        logger.error(
                            "Managed encoder drain timed out with %s active request(s); forcing exit",
                            server.active(),
                        )
                        try:
                            await stop_followers(backend)
                        finally:
                            os._exit(1)
                    await asyncio.sleep(0.05)
                if _check_fatal():
                    # Even at active == 0, bypass server.stop()/backend.stop() and native
                    # atexit handlers that can block after a fatal Rust encoder error.
                    try:
                        await stop_followers(backend)
                    finally:
                        os._exit(1)
                await asyncio.to_thread(
                    server.stop, max(0.5, min(5.0, shutdown_deadline - loop.time()))
                )
    finally:
        exc = sys.exc_info()[1]
        shutdown_error = exc if isinstance(exc, Exception) else None
        for sig, handler in previous.items():
            signal.signal(sig, handler)
        if shutdown_deadline is None:
            shutdown_deadline = loop.time() + config["shutdown_timeout_seconds"]

        def remaining():
            return max(5.0, shutdown_deadline - loop.time())

        try:
            if native_task is not None:
                native_task.cancel()
                await asyncio.wait_for(
                    asyncio.gather(native_task, return_exceptions=True), timeout=remaining()
                )
            staging_pool = getattr(backend.encoder, "_smg_mooncake_staging_pool", None)
            if staging_pool is not None:
                await staging_pool.aclose(timeout=max(0.0, shutdown_deadline - loop.time()))
            await asyncio.wait_for(backend.stop(), timeout=remaining())
            if pending_warmup:
                tasks = list(pending_warmup)
                for task in tasks:
                    task.cancel()
                _, still_pending = await asyncio.wait(tasks, timeout=remaining())
                if still_pending:
                    raise asyncio.TimeoutError  # noqa: UP041 - Python 3.10
        except asyncio.TimeoutError:  # noqa: UP041 - Python 3.10
            logger.error(
                "Managed encoder shutdown cleanup timed out; forcing exit",
                exc_info=shutdown_error,
            )
            try:
                await stop_followers(backend)
            finally:
                os._exit(1)
        finally:
            await stop_followers(backend)


async def stop_followers(backend):
    """Signal every TP follower before waiting, then kill and reap any survivors."""
    tp_processes = tuple(getattr(backend, "tp_processes", None) or ())
    if not tp_processes:
        return
    for force in (False, True):
        action = "kill" if force else "terminate"
        pending = []
        for rank, process in enumerate(tp_processes, start=1):
            try:
                alive = process.is_alive()
            except Exception as exc:
                logger.warning("TP follower rank %d liveness check failed: %s", rank, exc)
                alive = True
            if force and not alive:
                continue
            if alive:
                try:
                    if force:
                        process.kill()
                    else:
                        process.terminate()
                except Exception as exc:
                    logger.warning("TP follower rank %d %s failed: %s", rank, action, exc)
            pending.append((rank, asyncio.to_thread(process.join, 1)))
        if pending:
            results = await asyncio.gather(*(coro for _, coro in pending), return_exceptions=True)
            for (rank, _), result in zip(pending, results, strict=False):
                if isinstance(result, Exception):
                    logger.warning(
                        "TP follower rank %d join after %s failed: %s", rank, action, result
                    )
    for rank, process in enumerate(tp_processes, start=1):
        try:
            still_alive = process.is_alive()
        except Exception as exc:
            logger.warning("TP follower rank %d post-kill liveness check failed: %s", rank, exc)
            continue
        if still_alive:
            logger.warning("TP follower rank %d still alive after SIGKILL and join", rank)


def encoder_main(args):
    """Configure thread/timeout defaults, register encoder hooks, and run the managed E event loop."""
    from smg_grpc_servicer.sglang.mm_defaults import configure_threads

    configure_threads()
    config = complete(args, "encoder")
    os.environ[ROLE_ENV] = "encoder"
    if args.encoder_transfer_backend == "mooncake":
        # Bound ZMQ ACK blocking when Prefill has already aborted instead of stalling release 180s.
        os.environ.setdefault("SGLANG_ENCODER_SEND_TIMEOUT", "15")
    from .epd_plugin import load_role_hooks

    load_role_hooks()
    if not args.encoder_only or args.language_only:
        raise ValueError("managed E requires native --encoder-only")
    if args.encoder_transfer_backend not in ("mooncake", "zmq_to_scheduler"):
        raise ValueError("managed E supports only Mooncake or scheduler ZMQ transfers")
    # Standalone managed E bypasses rust_lifecycle.py, so initialize Rust tracing here.
    from smg.servicer import init_servicer_tracing

    init_servicer_tracing()
    asyncio.run(serve(config, args))
