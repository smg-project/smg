"""
Serve command: two-pass CLI argument parsing with lazy backend import.

Launches backend worker(s) + gateway router via a single `smg serve` command.
"""

from __future__ import annotations

import argparse
import atexit
import errno
import importlib
import logging
import os
import random
import re
import signal
import socket
import stat
import subprocess
import sys
import time
from abc import ABC, abstractmethod
from collections.abc import Callable

from smg.launch_router import launch_router
from smg.router_args import RouterArgs, _policy_name

logger = logging.getLogger("smg.serve")

# Directory for the per-worker ipc:// sockets when connection_mode == "zmq".
# SMG derives its data-plane socket paths and the tcp handshake port from the
# ipc:// worker URL, so the engine and the router only need to agree on this URL.
# Per-user directory for the ZMQ ipc:// sockets. Scoped to the current uid and
# created 0700 (single-owner) so a shared /tmp cannot leak another user's
# sockets into this router. Override with SMG_ZMQ_SOCKET_DIR.
_ZMQ_SOCKET_DIR = os.environ.get("SMG_ZMQ_SOCKET_DIR", f"/tmp/smg-zmq-{os.getuid()}")


def _launch_log_line(cmd: list[str]) -> str:
    """Describe a worker command for the log: the program and module only.

    The rest of the command carries the user's backend options verbatim, and
    no token pattern tells an option name from a value (a value may itself
    start with ``--``; argparse accepts abbreviations and ``--flag=value``), so
    none of it is logged.
    """
    program = cmd[:3] if len(cmd) > 2 and cmd[1] == "-m" else cmd[:1]
    return " ".join(program)


def _bracket_if_ipv6(host: str) -> str:
    """Return ``host`` ready for a ``host:port`` join or a URL authority: an IPv6
    literal in brackets; IPv4 addresses, hostnames and already-bracketed literals
    as they are. ``--worker-host ::1`` otherwise yields ``grpc://::1:<port>`` (which
    the router rejects) and ``::1:<port>`` (which grpc cannot dial)."""
    if ":" in host and not host.startswith("["):
        return f"[{host}]"
    return host


def _zmq_ipc_url(port: int) -> str:
    """Per-worker ipc:// URL. The port keeps it unique across DP-free workers."""
    return f"ipc://{_ZMQ_SOCKET_DIR}/engine-{port}"


def _installed_vllm_version() -> str:
    """The version the installed vLLM reports, empty when it cannot be imported."""
    try:
        from vllm.version import __version__
    except ImportError:
        return ""
    return __version__


def _release_of(version: str) -> tuple[int, int, int] | None:
    """The ``(major, minor, patch)`` a version string starts with; ``None`` for a
    development or unreadable one."""
    release = re.match(r"(\d+)\.(\d+)\.(\d+)", version)
    if release is None:
        return None
    major, minor, patch = release.groups()
    return int(major), int(minor), int(patch)


_DEVICE_NORMALIZE_FLAGS = ("--mm-device-do-normalize", "--no-mm-device-do-normalize")


def _device_normalize_flag(backend_args: list[str]) -> str | None:
    """The flag that has a direct ZMQ vLLM engine normalize pixels on device exactly when
    the gateway sends their raw bytes (``SMG_VLLM_ENCODER_INPUT_DTYPE=uint8``), not
    normalized floats. An engine without the flag takes floats only: ``None`` for them, and
    raw bytes are refused. The handshake does not report the engine's choice, so the
    launcher owns it."""
    wire_dtype = os.environ.get("SMG_VLLM_ENCODER_INPUT_DTYPE", "").strip().lower()
    sends_raw_bytes = wire_dtype in ("uint8", "u8")
    try:
        from vllm.engine.arg_utils import EngineArgs

        engine_has_flag = hasattr(EngineArgs, "mm_device_do_normalize")
    except ImportError:
        engine_has_flag = False
    if not engine_has_flag:
        if sends_raw_bytes:
            raise ValueError(
                f"SMG_VLLM_ENCODER_INPUT_DTYPE={wire_dtype!r} has the gateway send raw pixel bytes "
                "over ZMQ, but this vLLM has no --mm-device-do-normalize to normalize them; "
                "unset it to send normalized floats"
            )
        return None
    flag = _DEVICE_NORMALIZE_FLAGS[0] if sends_raw_bytes else _DEVICE_NORMALIZE_FLAGS[1]
    for arg in backend_args:
        if arg.split("=", 1)[0] in _DEVICE_NORMALIZE_FLAGS and arg != flag:
            logger.warning(
                "Dropping %s: the gateway sends %s pixels over ZMQ, so the engine runs with %s",
                arg,
                "raw" if sends_raw_bytes else "normalized",
                flag,
            )
    return flag


def _backend_arg_int(backend_args: list[str], flag: str, default: int) -> int:
    """Read an integer flag from raw backend args (``--flag N`` or ``--flag=N``).

    An unparsable value falls back to the default with a warning — the
    launcher owns this flag downstream, so silence would quietly discard the
    operator's intent.
    """
    for i, arg in enumerate(backend_args):
        value = None
        if arg == flag and i + 1 < len(backend_args):
            value = backend_args[i + 1]
        elif arg.startswith(f"{flag}="):
            value = arg.split("=", 1)[1]
        if value is not None:
            try:
                return int(value)
            except ValueError:
                logger.warning(
                    "Ignoring non-integer value %r for %s; using %d", value, flag, default
                )
                return default
    return default


# The band `derive_handshake_port` folds every worker's handshake port into.
# Other launcher-derived tcp ports must stay out of it: a port in this band can
# collide with SOME worker's handshake listener for the right ipc path.
_ZMQ_HANDSHAKE_PORT_BASE = 20000
_ZMQ_HANDSHAKE_PORT_SPAN = 10000


def _zmq_handshake_port(ipc_url: str) -> int:
    """The tcp handshake port SMG derives from an ipc:// URL.

    Mirrors `derive_handshake_port` in crates/engine_zmq_adapter/src/sockets.rs exactly
    (FNV-1a over the path after `ipc://`, mapped into 20000..=29999) so the engine
    can be launched with the matching `--data-parallel-rpc-port`.
    """
    path = ipc_url[len("ipc://") :] if ipc_url.startswith("ipc://") else ipc_url
    h = 0xCBF29CE484222325
    for b in path.encode():
        h ^= b
        h = (h * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    return _ZMQ_HANDSHAKE_PORT_BASE + (h % _ZMQ_HANDSHAKE_PORT_SPAN)


# ---------------------------------------------------------------------------
# WorkerLauncher ABC + backend implementations
# ---------------------------------------------------------------------------


class WorkerLauncher(ABC):
    """Abstract base class for backend worker launchers."""

    @abstractmethod
    def build_command(
        self, args: argparse.Namespace, backend_args: list[str], host: str, port: int
    ) -> list[str]:
        """Build the CLI command list to launch a worker."""
        ...

    def health_check(self, args: argparse.Namespace, host: str, port: int, timeout: float) -> bool:
        """Return True when the worker at host:port is healthy."""
        mode = getattr(args, "connection_mode", "grpc")
        if mode == "grpc":
            return _grpc_health_check(host, port, timeout)
        if mode == "zmq":
            # SMG binds the ZMQ sockets and the engine dials in; there is no
            # host:port to probe. The router's own health checker gates
            # readiness, so the launcher just proceeds to start the router.
            return True
        return _http_health_check(f"http://{_bracket_if_ipv6(host)}:{port}/health", timeout)

    def worker_url(self, args: argparse.Namespace, host: str, port: int) -> str:
        """Return the URL used by the router to reach this worker."""
        mode = getattr(args, "connection_mode", "grpc")
        if mode == "grpc":
            return f"grpc://{_bracket_if_ipv6(host)}:{port}"
        if mode == "zmq":
            return _zmq_ipc_url(port)
        return f"http://{_bracket_if_ipv6(host)}:{port}"

    def command_ports(self, args: argparse.Namespace, port: int) -> tuple[int, ...]:
        """Every TCP port the command of a worker on *port* names: *port*, or in
        ZMQ mode, where *port* names the ipc path, the handshake port derived
        from it."""
        if getattr(args, "connection_mode", "grpc") == "zmq":
            return (_zmq_handshake_port(_zmq_ipc_url(port)),)
        return (port,)

    def command_ipc_sockets(self, args: argparse.Namespace, port: int) -> tuple[str, ...]:
        """The ipc socket files the gateway binds for a worker on *port*: in ZMQ
        mode its data-plane input and output (``zmq_socket_addresses`` in
        crates/engine_zmq_adapter/src/sockets.rs), else none."""
        if getattr(args, "connection_mode", "grpc") != "zmq":
            return ()
        path = _zmq_ipc_url(port)[len("ipc://") :]
        return (f"{path}-in.sock", f"{path}-out.sock")

    def _get_tp_size(self, args: argparse.Namespace) -> int:
        """Return tensor-parallel size for GPU assignment. Default 1."""
        return 1

    def gpu_env(self, args: argparse.Namespace, dp_rank: int, env: dict | None = None) -> dict:
        """Build env dict with CUDA_VISIBLE_DEVICES for this worker's dp_rank.

        If CUDA_VISIBLE_DEVICES is already set in the environment, it is treated
        as the available GPU pool and indexed into by dp_rank/tp_size.  This
        allows users to control GPU assignment externally while still supporting
        multi-worker partitioning.
        """
        env = dict(env) if env is not None else os.environ.copy()
        tp_size = self._get_tp_size(args)
        if tp_size <= 0:
            raise ValueError(f"tp_size must be positive, got {tp_size}")
        base_idx = dp_rank * tp_size

        visible = env.get("CUDA_VISIBLE_DEVICES", "")
        available_gpus = [g.strip() for g in visible.split(",") if g.strip()]

        if available_gpus:
            if base_idx + tp_size > len(available_gpus):
                raise ValueError(
                    f"CUDA_VISIBLE_DEVICES has {len(available_gpus)} GPU(s) but "
                    f"dp_rank={dp_rank} with tp_size={tp_size} requires "
                    f"index {base_idx}..{base_idx + tp_size - 1}"
                )
            gpu_ids = available_gpus[base_idx : base_idx + tp_size]
        else:
            gpu_ids = [str(g) for g in range(base_idx, base_idx + tp_size)]

        env["CUDA_VISIBLE_DEVICES"] = ",".join(gpu_ids)
        env["PYTHONUNBUFFERED"] = "1"
        return env

    def _filter_backend_args(self, backend_args: list[str], filter_args: list[str]) -> list[str]:
        """Filter out args from backend_args that are already set by the launcher.

        Handles ``--key=value``, ``--key value``, and boolean flags. A filtered
        key in ``--key value`` form only consumes the following token when it
        actually looks like a value (not another ``-``-prefixed flag), so a
        filtered boolean flag does not swallow the argument after it.
        """
        filtered = []
        skip_next = False
        for i, arg in enumerate(backend_args):
            if skip_next:
                skip_next = False
                continue
            key = arg.split("=", 1)[0]
            if key in filter_args:
                if "=" not in arg:
                    nxt = backend_args[i + 1] if i + 1 < len(backend_args) else None
                    if nxt is not None and not nxt.startswith("-"):
                        skip_next = True  # value is the next token
                continue
            filtered.append(arg)
        return filtered

    def _backend_arg_defaults(
        self, backend_args: list[str], defaults: dict[str, list[str]]
    ) -> list[str]:
        """Expand each default the caller did not set themselves.

        Unlike ``_filter_backend_args``, which strips flags the launcher owns
        outright, these are engine defaults SMG needs for the wire to behave as
        the API promises but an operator may legitimately override.
        """
        supplied = {arg.split("=", 1)[0] for arg in backend_args}
        return [
            token for flag, tokens in defaults.items() if flag not in supplied for token in tokens
        ]

    def launch(
        self, args: argparse.Namespace, backend_args: list[str], host: str, port: int, env: dict
    ) -> subprocess.Popen:
        """Launch the worker subprocess."""
        cmd = self.build_command(args, backend_args, host, port)
        logger.info("Launching worker: %s", _launch_log_line(cmd))

        return subprocess.Popen(
            cmd,
            start_new_session=True,
            env=env,
            stdout=sys.stdout,
            stderr=sys.stderr,
        )


class SglangWorkerLauncher(WorkerLauncher):
    """Launcher for sglang inference workers."""

    def _get_tp_size(self, args: argparse.Namespace) -> int:
        return getattr(args, "tensor_parallel_size", 1)

    def build_command(
        self, args: argparse.Namespace, backend_args: list[str], host: str, port: int
    ) -> list[str]:
        cmd = [
            sys.executable,
            "-m",
            "sglang.launch_server",
            "--model-path",
            getattr(args, "model_path", ""),
            "--host",
            host,
            "--port",
            str(port),
        ]
        if getattr(args, "connection_mode", "grpc") == "zmq":
            return self._build_zmq_command(args, backend_args, port)
        if getattr(args, "connection_mode", "grpc") == "grpc":
            cmd.append("--grpc-mode")

        if getattr(args, "connection_mode", "grpc") == "http" and getattr(
            args, "enable_token_usage_details", False
        ):
            cmd.append("--enable-cache-report")

        cmd.extend(self._filter_backend_args(backend_args, ["--model-path", "--host", "--port"]))
        return cmd

    def command_ports(self, args: argparse.Namespace, port: int) -> tuple[int, ...]:
        if getattr(args, "connection_mode", "grpc") == "zmq":
            return (port, _zmq_handshake_port(_zmq_ipc_url(port)))
        return (port,)

    def _build_zmq_command(
        self, args: argparse.Namespace, backend_args: list[str], port: int
    ) -> list[str]:
        """Launch SGLang's scheduler headless behind SMG's ZMQ handshake.

        SMG binds the tcp handshake + ipc data-plane sockets it derives from
        the ipc:// worker URL; the scheduler dials in. The launcher is
        ``smg_grpc_servicer.sglang.headless`` (this package's SGLang plugin
        does the dialing inside the scheduler; SGLang itself is unchanged).
        ``--port`` seeds SGLang's derived control-plane ports, so co-located
        workers get distinct clusters.
        """
        # SGLang accepts both spellings of its DP flag.
        engine_dp = max(
            _backend_arg_int(backend_args, "--dp-size", 1),
            _backend_arg_int(backend_args, "--data-parallel-size", 1),
        )
        if engine_dp > 1:
            raise ValueError(
                "--dp-size > 1 is not supported over the SGLang ZMQ wire yet; "
                "use --connection-mode grpc for data parallelism"
            )
        rpc_port = _zmq_handshake_port(_zmq_ipc_url(port))
        cmd = [
            sys.executable,
            "-m",
            "smg_grpc_servicer.sglang.headless",
            "--zmq-handshake-address",
            f"tcp://127.0.0.1:{rpc_port}",
            "--zmq-engine-index",
            "0",
            "--model-path",
            getattr(args, "model_path", ""),
            "--port",
            str(port),
        ]
        cmd.extend(
            self._filter_backend_args(
                backend_args,
                [
                    "--model-path",
                    "--host",
                    "--port",
                    "--zmq-handshake-address",
                    "--zmq-engine-index",
                    "--grpc-mode",
                ],
            )
        )
        return cmd


class VllmWorkerLauncher(WorkerLauncher):
    """Launcher for vLLM inference workers."""

    def gpu_env(self, args: argparse.Namespace, dp_rank: int, env: dict | None = None) -> dict:
        env = super().gpu_env(args, dp_rank, env)
        # The servicer implementation is a flag inside the smg servicer package
        # (`SMG_VLLM_SERVICER_IMPL`), read by upstream vLLM's gRPC entrypoint
        # before it builds an AsyncLLM; the worker command line stays upstream's.
        # The package's default is the Rust servicer: an unset flag exports
        # nothing and an inherited value stays (it is the operator's export);
        # an explicit flag, python or rust, travels as it stands and overrides
        # an inherited value.
        impl = getattr(args, "servicer_impl", None)
        if getattr(args, "connection_mode", "grpc") != "grpc":
            # No servicer package on an HTTP worker's path.
            env.pop("SMG_VLLM_SERVICER_IMPL", None)
        elif impl in ("python", "rust"):
            env["SMG_VLLM_SERVICER_IMPL"] = impl
        if getattr(args, "connection_mode", "grpc") == "zmq":
            # The gateway's ZMQ link holds a vLLM engine of a release past 0.34.0 to 128 stop
            # ids (`StopIdCaps`); the module's version is the one the engine reports.
            cap = env.get("VLLM_MAX_STOP_TOKEN_IDS")
            try:
                followed = cap is None or int(cap) == 128
            except ValueError:
                followed = False
            if not followed:
                version = _installed_vllm_version()
                release = _release_of(version)
                if release is None or release > (0, 34, 0):
                    raise ValueError(
                        f"VLLM_MAX_STOP_TOKEN_IDS={cap!r} is not followed by the gateway's ZMQ "
                        f"connection, which holds vLLM {version or '(release unknown)'} to the "
                        "default of 128 stop token ids. Unset it, or use --connection-mode grpc, "
                        "whose servicer reads it."
                    )
        return env

    def _get_tp_size(self, args: argparse.Namespace) -> int:
        return getattr(args, "tensor_parallel_size", 1)

    def build_command(
        self, args: argparse.Namespace, backend_args: list[str], host: str, port: int
    ) -> list[str]:
        if getattr(args, "connection_mode", "grpc") == "zmq":
            return self._build_zmq_command(args, backend_args, port)

        vllm_entry_points = (
            "vllm.entrypoints.grpc_server"
            if args.connection_mode == "grpc"
            else "vllm.entrypoints.openai.api_server"
        )

        cmd = [
            sys.executable,
            "-m",
            vllm_entry_points,
            "--model",
            getattr(args, "model", ""),
            "--host",
            host,
            "--port",
            str(port),
        ]
        if getattr(args, "connection_mode", "grpc") == "http" and getattr(
            args, "enable_token_usage_details", False
        ):
            cmd.append("--enable-prompt-tokens-details")

        cmd.extend(
            self._filter_backend_args(backend_args, ["--model", "--host", "--port", "--uds"])
        )

        return cmd

    def _build_zmq_command(
        self, args: argparse.Namespace, backend_args: list[str], port: int
    ) -> list[str]:
        """Launch a headless vLLM EngineCore group that dials SMG's ZMQ handshake.

        SMG (the router) binds the tcp handshake + ipc data-plane sockets it
        derives from the ipc:// worker URL; the engines connect in. An
        engine-level ``--data-parallel-size N`` (after ``--``) launches an
        engine group: N engines on one socket set, which the router, given
        their count, registers as one worker per engine. The default stays
        one standalone engine per worker; running several workers is dense
        data parallelism.
        """
        engine_dp = _backend_arg_int(backend_args, "--data-parallel-size", 1)
        rpc_port = _zmq_handshake_port(_zmq_ipc_url(port))
        cmd = [
            sys.executable,
            "-m",
            "vllm.entrypoints.cli.main",
            "serve",
            getattr(args, "model", ""),
            "--headless",
            "--data-parallel-size",
            str(engine_dp),
            "--data-parallel-size-local",
            str(engine_dp),
            "--data-parallel-address",
            "127.0.0.1",
            "--data-parallel-rpc-port",
            str(rpc_port),
        ]
        launcher_flags = [
            "--model",
            "--headless",
            "--data-parallel-size",
            "--data-parallel-size-local",
            "--data-parallel-address",
            "--data-parallel-rpc-port",
        ]
        device_normalize_flag = _device_normalize_flag(backend_args)
        if device_normalize_flag is not None:
            launcher_flags += _DEVICE_NORMALIZE_FLAGS
        cmd.extend(self._filter_backend_args(backend_args, launcher_flags))
        if device_normalize_flag is not None:
            cmd.append(device_normalize_flag)
        return cmd


class TokenspeedWorkerLauncher(WorkerLauncher):
    """Launcher for TokenSpeed inference workers (ZMQ direct-backend only)."""

    def _get_tp_size(self, args: argparse.Namespace) -> int:
        return getattr(args, "tensor_parallel_size", 1) or 1

    def build_command(
        self, args: argparse.Namespace, backend_args: list[str], host: str, port: int
    ) -> list[str]:
        if getattr(args, "connection_mode", "grpc") != "zmq":
            raise ValueError(
                "TokenSpeed backend only supports --connection-mode zmq "
                "(the headless engine speaks the ZMQ direct-backend wire)"
            )
        return self._build_zmq_command(args, backend_args, port)

    def command_ports(self, args: argparse.Namespace, port: int) -> tuple[int, ...]:
        return (port, self._dist_port(port), _zmq_handshake_port(_zmq_ipc_url(port)))

    @staticmethod
    def _dist_port(port: int) -> int:
        """The torch.distributed store port, ``--dist-init-addr``, for a worker on *port*."""
        # Mirrors TokenSpeed's own dp==1 derivation (ZMQ_TCP_PORT_DELTA);
        # reflected below the u16 ceiling instead of wrapping into low ports.
        dist_port = port + 233 if port + 233 <= 65535 else port - 233
        # Hop over the SMG handshake band: a dist port inside it can land on
        # a worker's rpc listener (this worker's included — the band is a hash
        # of the ipc path). The +233 branch enters the band only from below,
        # so one span-wide hop exits it for good; the -233 branch starts far
        # above the band.
        if (
            _ZMQ_HANDSHAKE_PORT_BASE
            <= dist_port
            < _ZMQ_HANDSHAKE_PORT_BASE + _ZMQ_HANDSHAKE_PORT_SPAN
        ):
            dist_port += _ZMQ_HANDSHAKE_PORT_SPAN
        return dist_port

    def _build_zmq_command(
        self, args: argparse.Namespace, backend_args: list[str], port: int
    ) -> list[str]:
        """Launch a headless TokenSpeed scheduler group that dials SMG's ZMQ handshake.

        SMG (the router) binds the tcp handshake + ipc data-plane sockets it
        derives from the ipc:// worker URL; the engines connect in. An
        engine-level ``--data-parallel-size N`` (after ``--``) launches an
        engine group: N ranks on one socket set, each dialing with its own
        identity (``--zmq-engine-index`` is the group's base), which the
        router, given their count, registers as one worker per rank. The
        default stays one standalone engine per worker.

        Two ports are the launcher's to own, or co-located workers collide:

        - ``--port`` seeds TokenSpeed's whole derived control-plane port
          cluster (torch.distributed store at ``port + 233``, and neighbors).
          Left at the engine default, every worker on the host derives the
          same cluster, and back-to-back engine restarts race the previous
          process's teardown (EADDRINUSE on the distributed store).
        - ``--dist-init-addr`` pins that store explicitly. TokenSpeed derives
          it from ``--port`` at dp==1 but refuses to guess for dp>1; passing
          the same derivation it would use keeps one port layout for both.
        """
        rpc_port = _zmq_handshake_port(_zmq_ipc_url(port))
        dist_port = self._dist_port(port)
        cmd = [
            sys.executable,
            "-m",
            "tokenspeed.cli",
            "serve",
            "--headless",
            "--model",
            getattr(args, "model", ""),
            "--port",
            str(port),
            "--dist-init-addr",
            f"127.0.0.1:{dist_port}",
            "--data-parallel-address",
            "127.0.0.1",
            "--data-parallel-rpc-port",
            str(rpc_port),
            "--zmq-engine-index",
            "0",
        ]
        cmd.extend(
            self._backend_arg_defaults(
                backend_args,
                {
                    # ``tool_choice=required``/``{function}`` and
                    # ``response_format=json_schema`` reach the engine as
                    # constraints on the wire, but TokenSpeed drops them without
                    # complaint unless a grammar backend is configured, and its
                    # default is none. Without this an unenforced constraint is
                    # silently answered as freeform text.
                    "--grammar-backend": ["--grammar-backend", "xgrammar"],
                    # Output logprobs default off, so ``logprobs=true`` would
                    # come back null rather than with per-token data.
                    "--enable-output-logprobs": ["--enable-output-logprobs"],
                },
            )
        )
        cmd.extend(
            self._filter_backend_args(
                backend_args,
                [
                    "--model",
                    "--headless",
                    "--port",
                    "--dist-init-addr",
                    "--data-parallel-address",
                    "--data-parallel-rpc-port",
                    "--zmq-engine-index",
                ],
            )
        )
        return cmd


class TrtllmWorkerLauncher(WorkerLauncher):
    """Launcher for TensorRT-LLM inference workers (gRPC mode only).

    Uses ``python3 -m tensorrt_llm.commands.serve <model> --grpc ...``.
    See https://github.com/NVIDIA/TensorRT-LLM/pull/11037
    """

    def _get_tp_size(self, args: argparse.Namespace) -> int:
        """Get tensor parallel size from args or config file.

        Priority: args.tp_size > args.tensor_parallel_size > config file > default(1)

        Raises:
            FileNotFoundError: If --config path does not exist.
            yaml.YAMLError: If --config file contains invalid YAML.
        """
        # Try --tp-size argument first
        tp_size = getattr(args, "tp_size", None)
        if tp_size is not None:
            return tp_size

        # Try --tensor-parallel-size (vLLM-style naming)
        tp_size = getattr(args, "tensor_parallel_size", None)
        if tp_size is not None:
            return tp_size

        # Try reading from config YAML file — let I/O and parse errors propagate
        # so misconfigurations are caught early instead of silently using tp=1.
        config_path = getattr(args, "config", None)
        if config_path:
            import yaml

            with open(config_path) as f:
                config = yaml.safe_load(f)
            if config and "tensor_parallel_size" in config:
                return int(config["tensor_parallel_size"])
            if config and "tp_size" in config:
                return int(config["tp_size"])
            logger.warning(
                "Config %s does not contain tensor_parallel_size or tp_size, defaulting to 1",
                config_path,
            )

        return 1

    def build_command(
        self, args: argparse.Namespace, backend_args: list[str], host: str, port: int
    ) -> list[str]:
        if getattr(args, "connection_mode", "grpc") != "grpc":
            raise ValueError("TensorRT-LLM backend only supports grpc connection mode")

        cmd = [
            sys.executable,
            "-m",
            "tensorrt_llm.commands.serve",
            getattr(args, "model_path", ""),
            "--grpc",
            "--host",
            host,
            "--port",
            str(port),
        ]

        # Add optional config file
        # TRT-LLM Click options use underscores (e.g. --tensor_parallel_size)
        # while SGLang/vLLM use hyphens. Normalize so users can pass either form.
        normalized = [
            "--" + a[2:].replace("-", "_") if a.startswith("--") else a for a in backend_args
        ]
        cmd.extend(
            self._filter_backend_args(normalized, ["--model", "--model_path", "--host", "--port"])
        )

        return cmd


BACKEND_LAUNCHERS: dict[str, type[WorkerLauncher]] = {
    "sglang": SglangWorkerLauncher,
    "vllm": VllmWorkerLauncher,
    "trtllm": TrtllmWorkerLauncher,
    "tokenspeed": TokenspeedWorkerLauncher,
}


# ---------------------------------------------------------------------------
# Health check utilities
# ---------------------------------------------------------------------------


def _http_health_check(url: str, timeout: float) -> bool:
    """GET the URL and return True on HTTP 200."""
    try:
        import urllib.request

        req = urllib.request.Request(url, method="GET")
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status == 200
    except Exception as e:
        logger.debug("HTTP health check for %s failed: %s", url, e)
        return False


def _grpc_health_check(host: str, port: int, timeout: float) -> bool:
    """Standard gRPC health check with fallback to channel_ready for vLLM."""
    try:
        import grpc
        from grpc_health.v1 import health_pb2, health_pb2_grpc
    except ImportError:
        logger.debug("gRPC libraries not available for health check")
        return False

    try:
        channel = grpc.insecure_channel(f"{_bracket_if_ipv6(host)}:{port}")
        try:
            stub = health_pb2_grpc.HealthStub(channel)
            request = health_pb2.HealthCheckRequest(service="")
            response = stub.Check(request, timeout=timeout)
            return response.status == health_pb2.HealthCheckResponse.SERVING
        finally:
            channel.close()
    except grpc.RpcError as e:
        # vLLM doesn't implement gRPC health service — fall back to channel ready
        if hasattr(e, "code") and e.code() == grpc.StatusCode.UNIMPLEMENTED:
            try:
                channel = grpc.insecure_channel(f"{_bracket_if_ipv6(host)}:{port}")
                try:
                    grpc.channel_ready_future(channel).result(timeout=timeout)
                    return True
                finally:
                    channel.close()
            except Exception as fallback_err:
                logger.debug(
                    "gRPC channel_ready fallback for %s:%d failed: %s",
                    host,
                    port,
                    fallback_err,
                )
                return False
        logger.debug("gRPC health check for %s:%d failed: %s", host, port, e)
        return False
    except Exception as e:
        logger.debug("gRPC health check error for %s:%d: %s", host, port, e)
        return False


# ---------------------------------------------------------------------------
# Port discovery
# ---------------------------------------------------------------------------


def _gateway_listener_ports(args: argparse.Namespace) -> frozenset[int]:
    """The ports the gateway binds: its --port, its metrics port and, when
    set or enabled, its admin, probe and mesh ports."""
    ports = {
        args.port,
        getattr(args, "router_prometheus_port", None),
        getattr(args, "router_admin_port", None),
        getattr(args, "router_health_check_port", None),
    }
    if getattr(args, "router_enable_mesh", False):
        ports.add(args.router_mesh_port)
    return frozenset(port for port in ports if port is not None)


# A port in a worker option's address value: "host:N", "tcp://*:N", also
# inside a JSON value.
_ADDRESS_PORT = re.compile(r":(\d{1,5})(?![\w.:])")


def _worker_listener_ports(
    backend: str, connection_mode: str, backend_args: list[str]
) -> frozenset[int]:
    """The ports the worker's own listeners may bind: the value of a
    ``--*-port`` option, the port of an address in an option (a disaggregation
    bootstrap server, a KV event publisher), and for a gRPC worker its
    servicer's metrics port from the environment it inherits. A value read as
    a port though it is none only costs the allocator a candidate."""
    values = [
        value for flag, value in zip(backend_args, backend_args[1:]) if flag.endswith("-port")
    ]
    for arg in backend_args:
        flag, has_value, value = arg.partition("=")
        if has_value and flag.endswith("-port"):
            values.append(value)
        values.extend(_ADDRESS_PORT.findall(arg))
    if connection_mode == "grpc":
        # METRICS_PORT_ENV of each engine in grpc_servicer/smg_grpc_servicer.
        values.append(os.environ.get(f"SMG_{backend.upper()}_SERVICER_METRICS_PORT", "").strip())
    return frozenset(int(value) for value in values if value.isdigit() and 0 < int(value) <= 65535)


def _find_available_ports(
    base_port: int,
    count: int,
    reserved: frozenset[int] = frozenset(),
    command_ports: Callable[[int], tuple[int, ...]] = lambda port: (port,),
    ipc_sockets: Callable[[int], tuple[str, ...]] = lambda port: (),
) -> list[int]:
    """Find *count* available ports starting near *base_port*.

    A candidate is taken only when the TCP ports a worker's command names for
    it (*command_ports*) are distinct, free, outside *reserved* and outside
    those of the candidates taken before it, and no listener holds its ipc
    sockets (*ipc_sockets*).
    Uses socket bind test (no sglang dependency).  Ports are spaced with a
    small random offset to reduce collisions across concurrent launches.
    """
    ports: list[int] = []
    taken = set(reserved)
    candidate = base_port
    while len(ports) < count:
        if candidate > 65535:
            raise RuntimeError(f"Could not find {count} available ports starting from {base_port}")
        tcp_ports = command_ports(candidate)
        if (
            len(set(tcp_ports)) == len(tcp_ports)
            and taken.isdisjoint(tcp_ports)
            and all(map(_is_port_available, tcp_ports))
            and all(map(_is_ipc_socket_free, ipc_sockets(candidate)))
        ):
            ports.append(candidate)
            taken.update(tcp_ports)
            candidate += random.randint(1, 5)
        else:
            candidate += 1
    return ports


def _is_ipc_socket_free(path: str) -> bool:
    """Return True if no listener holds the ipc socket file *path*: it is
    absent, or a socket refusing a connection as a dead gateway's leftover
    does. Any other outcome leaves it to its holder, as the gateway's own
    sweep does."""
    try:
        if not stat.S_ISSOCK(os.lstat(path).st_mode):
            return False  # the gateway's sweep unlinks nothing here but a socket
    except OSError:
        return True
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
        s.settimeout(1.0)
        try:
            s.connect(path)
        except (FileNotFoundError, ConnectionRefusedError):
            return True
        except OSError:
            return False
    return False


def _is_port_available(port: int) -> bool:
    """Return True if *port* is free on localhost for both address families a
    worker may bind: a port busy on ``[::1]`` is not free. A family without a
    loopback address (IPv6 disabled) is skipped, not treated as busy."""
    for family, address in ((socket.AF_INET, "127.0.0.1"), (socket.AF_INET6, "::1")):
        try:
            s = socket.socket(family, socket.SOCK_STREAM)
        except OSError:
            continue
        with s:
            try:
                s.bind((address, port))
            except OSError as e:
                if e.errno == errno.EADDRNOTAVAIL:
                    continue
                return False
    return True


# ---------------------------------------------------------------------------
# Argument adders (backend-specific CLI arguments)
# ---------------------------------------------------------------------------


def _add_sglang_args(parser: argparse.ArgumentParser) -> None:
    """Add sglang-specific arguments."""
    try:
        from sglang.srt.server_args import ServerArgs

        ServerArgs.add_cli_args(parser)
    except ImportError:
        parser.error("sglang is not installed. Install it with: pip install sglang")


def _add_vllm_args(parser: argparse.ArgumentParser) -> None:
    """Add vLLM engine CLI arguments."""
    try:
        from vllm.engine import arg_utils as vllm_arg_utils

        engine_args_cls = getattr(vllm_arg_utils, "AsyncEngineArgs", None) or getattr(
            vllm_arg_utils, "EngineArgs", None
        )
        if engine_args_cls is None:
            raise ImportError("vllm.engine.arg_utils is missing EngineArgs")

        engine_args_cls.add_cli_args(parser)
    except ImportError:
        parser.error("vllm is not installed. Install it with: pip install vllm")


# Worker server options that move the server off the plain-http TCP address
# the launcher probes and routes to, each with what to use instead.
_TLS_AT_THE_GATEWAY = (
    "for TLS, terminate it at the gateway with --router-tls-cert-path/--router-tls-key-path"
)
# SGLang's --grpc-mode (and its newer --smg-grpc-mode) starts the gRPC
# servicer in place of the HTTP server; the gRPC launcher passes it itself.
_GRPC_WORKERS = "for gRPC workers, use --connection-mode grpc"
_HTTP_WORKER_UNREACHABLE_OPTIONS = (
    ("--ssl-keyfile", "ssl_keyfile", _TLS_AT_THE_GATEWAY),
    ("--ssl-certfile", "ssl_certfile", _TLS_AT_THE_GATEWAY),
    ("--uds", "uds", "drop --uds; the worker listens on TCP"),
    ("--grpc-mode", "grpc_mode", _GRPC_WORKERS),
    ("--smg-grpc-mode", "smg_grpc_mode", _GRPC_WORKERS),
)


def _add_vllm_frontend_args(parser: argparse.ArgumentParser) -> None:
    """Add vLLM OpenAI frontend arguments.

    ``FrontendArgs`` has moved between vLLM releases: ``entrypoints.common``
    (0.33+), ``entrypoints.launchers`` (0.31, 0.32), ``entrypoints.openai``
    (older). Use the first module that defines it.
    """
    candidates = (
        "vllm.entrypoints.common.cli_args",
        "vllm.entrypoints.launchers.cli_args",
        "vllm.entrypoints.openai.cli_args",
    )
    vllm_installed = False
    for module_name in candidates:
        try:
            module = importlib.import_module(module_name)
        except ModuleNotFoundError as error:
            # Only the candidate (or a package above it) being absent means
            # "not this release"; a dependency missing inside it is a real fault.
            missing = error.name or ""
            if missing != module_name and not module_name.startswith(f"{missing}."):
                raise
            vllm_installed = vllm_installed or missing != "vllm"
            continue
        vllm_installed = True
        frontend_args_cls = getattr(module, "FrontendArgs", None)
        if frontend_args_cls is not None:
            frontend_args_cls.add_cli_args(parser)
            return
    # An absent vLLM is reported by _add_vllm_args. An installed one that moved
    # the class again would otherwise refuse its frontend flags without a word.
    if vllm_installed:
        logger.warning(
            "vLLM's FrontendArgs is in none of %s; its frontend flags are not accepted",
            ", ".join(candidates),
        )


def _http_worker_keys(args: argparse.Namespace) -> list[str]:
    """The keys HTTP workers require: ``--api-key`` (empty entries dropped)
    else ``VLLM_API_KEY``, by the worker's own rule: vLLM takes the
    ``--api-key`` list when one is given, even one with no usable entry, and
    reads ``VLLM_API_KEY`` only when none is; other backends read no such
    variable."""
    worker_keys = getattr(args, "api_key", None)
    if isinstance(worker_keys, str):
        worker_keys = [worker_keys]
    if not worker_keys and args.backend == "vllm":
        worker_keys = [os.environ.get("VLLM_API_KEY")]
    return [key for key in worker_keys or [] if key]


def _check_http_worker_keys(
    parser: argparse.ArgumentParser,
    args: argparse.Namespace,
    gateway_key: str | None,
    gateway_key_file: str | None,
) -> str | None:
    """Refuse a gateway key the HTTP workers would reject, or none at all;
    return the key a key file held when it was read for the check.

    The gateway sends its own key to the workers. When the worker requires
    keys, one it does not accept passes the health check (unauthenticated) and
    then fails every request with 401. With no key, the gateway's own read of
    the worker's ``/v1/models`` at registration gets 401 too, and the model
    registers as unknown (``crates/worker/src/workflow/metadata.rs``).

    The gateway's key is the one ``RouterArgs.shared_api_key`` resolves; a key
    file is read here, and once more just before the gateway starts
    (``_gateway_key_for_keyed_workers``).
    """
    worker_keys = _http_worker_keys(args)
    if not worker_keys:
        return None
    file_key = None
    if gateway_key_file is not None:
        try:
            gateway_key = file_key = RouterArgs.read_api_key_file(
                gateway_key_file, use_router_prefix=True
            )
        except ValueError as error:
            parser.error(str(error))
    if gateway_key not in worker_keys:
        parser.error(
            "the workers require an API key (--api-key or VLLM_API_KEY): give the gateway"
            " one of them by --router-api-key, SMG_API_KEY or a key file; the gateway"
            " sends its key to the workers"
        )
    return file_key


def _gateway_key_for_keyed_workers(
    key_file: str, key_read_at_parse: str, worker_keys: list[str]
) -> tuple[str, str | None]:
    """The gateway's key and key file for keyed HTTP workers.

    The gateway sends the key it starts with to the workers, and keeps sending
    it after a reload, so that key must be one they accept. A regular file may
    have rotated while the workers loaded, so it is read and checked again and
    goes beside the key read: the binding refuses the start if its own read
    differs, and reloads from the file the key the gateway accepts from
    clients. A file that cannot be read twice, such as a pipe, gives the key
    read at parse time and is not reloaded.
    """
    if not stat.S_ISREG(os.stat(key_file).st_mode):
        logger.warning(
            "%s is not a regular file: the gateway starts with the key read from it"
            " and does not reload it",
            key_file,
        )
        return key_read_at_parse, None
    key = RouterArgs.read_api_key_file(key_file, use_router_prefix=True)
    if key not in worker_keys:
        raise ValueError(
            f"{key_file} no longer holds a key the workers accept (--api-key or VLLM_API_KEY);"
            " the gateway sends its key to the workers"
        )
    return key, key_file


def _add_trtllm_stub_args(parser: argparse.ArgumentParser) -> None:
    """Add TensorRT-LLM specific arguments.

    Note: TensorRT-LLM doesn't provide a centralized argument manager like
    vLLM's EngineArgs. We manually add the most commonly used arguments.
    TP size is read from the config file, not passed as CLI argument.
    """
    group = parser.add_argument_group("TensorRT-LLM Options")
    group.add_argument(
        "--model",
        "--model-path",
        dest="model_path",
        type=str,
        help="Model path (HuggingFace ID or local path)",
    )
    group.add_argument("--tp_size", type=int, help="Tensor parallel size (overrides config file)")


def _add_tokenspeed_stub_args(parser: argparse.ArgumentParser) -> None:
    """Add TokenSpeed-specific arguments.

    TokenSpeed args are passed through verbatim to the engine command; only the
    flags the launcher itself consumes are declared here (parse_serve_args uses
    parse_known_args for this backend, like trtllm).
    """
    group = parser.add_argument_group("TokenSpeed Options")
    group.add_argument(
        "--model",
        type=str,
        help="Model path (HuggingFace ID or local path)",
    )
    group.add_argument(
        "--tensor-parallel-size",
        type=int,
        default=1,
        help="Tensor parallel size (for per-worker GPU assignment)",
    )


BACKEND_ARG_ADDERS = {
    "sglang": _add_sglang_args,
    "vllm": _add_vllm_args,
    "trtllm": _add_trtllm_stub_args,
    "tokenspeed": _add_tokenspeed_stub_args,
}

BACKEND_CHOICES = list(BACKEND_ARG_ADDERS.keys())
DEFAULT_BACKEND = os.getenv("SMG_DEFAULT_BACKEND", "sglang")


# ---------------------------------------------------------------------------
# Serve argument parsing (two-pass)
# ---------------------------------------------------------------------------


# The gateway's listener defaults. --host/--port are serve's (the gateway's);
# the worker's address comes from --worker-host/--worker-base-port.
_GATEWAY_DEFAULT_HOST = "127.0.0.1"
_GATEWAY_DEFAULT_PORT = 8080


def add_serve_args(parser: argparse.ArgumentParser) -> None:
    """Add serve-specific arguments (not from any backend)."""
    group = parser.add_argument_group("Serve Options")
    group.add_argument(
        "--backend",
        default=DEFAULT_BACKEND,
        choices=BACKEND_CHOICES,
        help=f"Inference backend to use (default: {DEFAULT_BACKEND})",
    )
    group.add_argument(
        "--connection-mode",
        default="grpc",
        choices=["grpc", "http", "zmq"],
        help=(
            "Connection mode for workers (default: grpc). Note: trtllm only "
            "supports grpc, tokenspeed only supports zmq, and zmq is otherwise "
            "supported for the vllm and sglang backends"
        ),
    )
    group.add_argument(
        "--servicer-impl",
        default=None,
        choices=["python", "rust"],
        help=(
            "gRPC servicer implementation for vllm workers (default: rust, the servicer "
            "package's own default). rust serves the vLLM gRPC contract from Rust over a "
            "same-host ZMQ engine connection; python is upstream's in-process servicer, "
            "deprecated (the launcher logs so). An explicit value is "
            "set as SMG_VLLM_SERVICER_IMPL in the worker's environment; requires "
            "--backend vllm --connection-mode grpc"
        ),
    )
    # Router host/port. A backend may declare the same names for its own
    # server; parse_serve_args restores these defaults after it registers.
    group.add_argument(
        "--host",
        default=_GATEWAY_DEFAULT_HOST,
        help=f"Host for the router (default: {_GATEWAY_DEFAULT_HOST})",
    )
    group.add_argument(
        "--port",
        type=int,
        default=_GATEWAY_DEFAULT_PORT,
        help=f"Port for the router (default: {_GATEWAY_DEFAULT_PORT})",
    )
    # Data parallel size - may be overridden by backend
    group.add_argument(
        "--data-parallel-size",
        "--dp-size",
        type=int,
        default=1,
        dest="data_parallel_size",
        help="Data parallel size (number of worker replicas)",
    )
    group.add_argument(
        "--worker-host",
        default="127.0.0.1",
        help="Host for worker processes (default: 127.0.0.1)",
    )
    group.add_argument(
        "--worker-base-port",
        type=int,
        default=31000,
        help="Base port for workers (default: 31000)",
    )
    group.add_argument(
        "--worker-startup-timeout",
        type=int,
        default=300,
        help="Seconds to wait for workers to become healthy (default: 300)",
    )
    group.add_argument(
        "--enable-token-usage-details",
        action="store_true",
        help="Enable detailed token usage reporting (if supported by backend and router)",
    )


def _import_backend_args(backend: str, parser: argparse.ArgumentParser) -> None:
    """Conditionally import and add backend-native args to parser."""
    BACKEND_ARG_ADDERS[backend](parser)


def _require_rust_servicer_hook(explicit: bool = True) -> None:
    """Fail fast when the installed vLLM cannot select the Rust servicer: the
    servicer package's switch must bind on the installed launcher, or the
    workers would run the Python servicer while the launch reads as Rust. An
    explicit ``--servicer-impl rust`` needs the package importable here; on the
    default (nothing chosen) a host without the package is left to the worker,
    whose gRPC entrypoint needs the package for either servicer and says so.
    The refusal names the choice as it was made (the variable, or the default)
    and the deprecated Python servicer as the way out."""
    try:
        from smg_grpc_servicer.vllm.rust import require_upstream_hook
    except ImportError as error:
        if not explicit:
            return
        raise RuntimeError(
            "servicer-impl rust needs the smg-grpc-servicer package importable by this "
            "interpreter (it carries the Rust request path)"
        ) from error
    require_upstream_hook(explicit=explicit)


_POLICY_SPEC_SWITCHES = (
    "--print-policy-spec",
    "--check-policy-spec",
    "--router-print-policy-spec",
    "--router-check-policy-spec",
)

# The variables of the servicer's TLS all start with this
# (``smg_grpc_servicer.rust_lifecycle.TLS_ENVS``).
_SERVICER_TLS_ENV_PREFIX = "SMG_SERVICER_TLS_"


def parse_serve_args(
    argv: list[str] | None = None,
) -> tuple[str, argparse.Namespace, list[str]]:
    """Two-pass argument parsing for serve command.

    Pass 1: Parse with only serve + router args (parse_known_args). We get
    --backend and known flags; any remaining argv tokens are left as
    backend_args (no backend-specific parser loaded yet).
    Pass 2: Build full parser with serve + backend-specific + router args,
    then parse_args(argv) to get the full namespace. backend_args from pass 1
    are returned unchanged for the launcher to pass through to worker commands.

    Returns:
        Tuple of (backend_name, parsed_namespace, backend_args).
        backend_args: argv tokens not recognized in pass 1 (e.g. --config path).
    """
    if argv is None:
        argv = []

    # Pass 1: serve + router args only; unknown tokens become backend_args
    pre_parser = argparse.ArgumentParser(add_help=False)
    add_serve_args(pre_parser)
    RouterArgs.add_cli_args(pre_parser, use_router_prefix=True, exclude_host_port=True)
    serve_router_args, backend_args = pre_parser.parse_known_args(argv)
    backend = serve_router_args.backend
    # The policy spec switches start nothing, and this command starts workers
    # first, so it takes neither: no worker is handed one either.
    for switch in _POLICY_SPEC_SWITCHES:
        if switch in backend_args:
            pre_parser.error(f"{switch} is taken by smg launch alone, not by smg serve")
    # This command dials its own workers in plain text: their URLs are
    # grpc://, and so is its health probe. A worker inherits the environment,
    # so one started under the servicer's TLS variables would serve under TLS
    # and never read as healthy here, once its model had loaded.
    tls_set = sorted(
        name
        for name, value in os.environ.items()
        if name.startswith(_SERVICER_TLS_ENV_PREFIX) and value.strip()
    )
    if tls_set:
        pre_parser.error(
            f"{tls_set[0]} is set, and smg serve dials the workers it starts in plain text. "
            "Start the workers and the router apart to put TLS between them, or unset the "
            "variable"
        )

    # ZMQ direct-backend is a same-host engine connection; vLLM EngineCore,
    # TokenSpeed and SGLang speak a supported ZMQ wire protocol.
    if serve_router_args.connection_mode == "zmq" and backend not in (
        "vllm",
        "tokenspeed",
        "sglang",
    ):
        pre_parser.error(
            "connection-mode zmq is only supported for the vllm, tokenspeed and sglang "
            f"backends, not {backend}"
        )
    servicer_impl = getattr(serve_router_args, "servicer_impl", None)
    if servicer_impl is not None and (
        backend != "vllm" or serve_router_args.connection_mode != "grpc"
    ):
        pre_parser.error(
            "servicer-impl is only available for --backend vllm with "
            f"--connection-mode grpc, not {backend}/{serve_router_args.connection_mode}"
        )
    # The worker resolves its implementation as the servicer package does: the
    # flag, else an inherited SMG_VLLM_SERVICER_IMPL (gpu_env leaves it alone
    # when the flag is unset), else the package default (the Rust servicer);
    # the hook check follows that same choice.
    effective_impl = servicer_impl or (
        os.environ.get("SMG_VLLM_SERVICER_IMPL", "").strip().lower() or None
    )
    if (
        backend == "vllm"
        and serve_router_args.connection_mode == "grpc"
        and effective_impl != "python"
    ):
        # The Rust servicer (explicit, inherited, or the package default) is
        # selected by the switch upstream vLLM's gRPC entrypoint loads from the
        # servicer package; a vLLM without the hook would start Python workers
        # while the launch reads as Rust ones.
        try:
            _require_rust_servicer_hook(explicit=effective_impl == "rust")
        except RuntimeError as error:
            pre_parser.error(str(error))

    # Pass 2: full parser with backend-specific args; resolve so backend can override
    parser = argparse.ArgumentParser(
        description=f"Launch {backend} worker(s) + gateway router",
        conflict_handler="resolve",
    )
    # The vLLM frontend goes first: it declares --host/--port (and may declare
    # other names serve owns) for its own server, and an option serve declares
    # after it replaces the frontend's. Serve's --host/--port are the gateway's
    # listener; the worker's address comes from --worker-host/--worker-base-port.
    if backend == "vllm" and serve_router_args.connection_mode == "http":
        logger.debug("Adding vLLM OpenAI frontend CLI arguments for HTTP workers.")
        _add_vllm_frontend_args(parser)
    add_serve_args(parser)
    _import_backend_args(backend, parser)
    RouterArgs.add_cli_args(parser, use_router_prefix=True, exclude_host_port=True)
    # A backend (SGLang, the vLLM frontend) may redeclare --host/--port with its
    # own server's defaults, replacing serve's under "resolve". The values given
    # on the command line still parse; the defaults stay the gateway's.
    parser.set_defaults(host=_GATEWAY_DEFAULT_HOST, port=_GATEWAY_DEFAULT_PORT)

    # trtllm/tokenspeed only declare stub args (no full engine parser); unknown
    # tokens stay in backend_args and are passed through to the worker command.
    if backend in ("trtllm", "tokenspeed"):
        args, _ = parser.parse_known_args(argv)
    else:
        args = parser.parse_args(argv)

    # The gateway's key resolves here in every mode, so a refusal comes before
    # any worker launches.
    try:
        gateway_key, gateway_key_file = RouterArgs.shared_api_key(args, use_router_prefix=True)
    except ValueError as error:
        parser.error(str(error))

    # The launcher reaches HTTP workers over plain http on TCP
    # (--worker-host/--worker-base-port) for the health check and the worker
    # URL. A worker option that moves its server off that address would leave
    # it unreachable, or be dropped from the command without notice.
    if serve_router_args.connection_mode == "http":
        unreachable = [
            (flag, hint)
            for flag, dest, hint in _HTTP_WORKER_UNREACHABLE_OPTIONS
            if getattr(args, dest, None) not in (None, "", False)
        ]
        if unreachable:
            flags = ", ".join(flag for flag, _ in unreachable)
            hints = "; ".join(dict.fromkeys(hint for _, hint in unreachable))
            parser.error(
                f"{flags}: smg serve reaches HTTP workers over plain http on TCP at"
                f" --worker-host/--worker-base-port; {hints}"
            )
        args.router_api_key_from_file = _check_http_worker_keys(
            parser, args, gateway_key, gateway_key_file
        )

    return backend, args, backend_args


# ---------------------------------------------------------------------------
# ServeOrchestrator
# ---------------------------------------------------------------------------

_WORKER_SHUTDOWN_TIMEOUT = 30


class ServeOrchestrator:
    """Coordinate worker launch, health checking, router startup, and shutdown."""

    def __init__(self, backend: str, args: argparse.Namespace, backend_args: list[str]):
        self.backend = backend
        self.args = args
        self.backend_args = backend_args
        self.launcher: WorkerLauncher = BACKEND_LAUNCHERS[backend]()
        self.workers: list[tuple[subprocess.Popen, int]] = []
        self._shutting_down = False

    # -- public API ---------------------------------------------------------

    def run(self) -> None:
        """Full lifecycle: launch workers → health check → start router."""
        signal.signal(signal.SIGINT, self._signal_handler)
        signal.signal(signal.SIGTERM, self._signal_handler)
        atexit.register(self._cleanup_workers)
        try:
            self._launch_workers()
            self._wait_healthy()
            router_args = self._build_router_args()
            launch_router(router_args)
        finally:
            self._cleanup_workers()

    # -- internal -----------------------------------------------------------

    def _launch_workers(self) -> None:
        # The gateway and the worker bind their listeners after the workers
        # start: a probe finds them free.
        ports = _find_available_ports(
            self.args.worker_base_port,
            self.args.data_parallel_size,
            reserved=_gateway_listener_ports(self.args)
            | _worker_listener_ports(
                self.backend, getattr(self.args, "connection_mode", "grpc"), self.backend_args
            ),
            command_ports=lambda port: self.launcher.command_ports(self.args, port),
            ipc_sockets=lambda port: self.launcher.command_ipc_sockets(self.args, port),
        )
        host = self.args.worker_host
        for dp_rank, port in enumerate(ports):
            env = self.launcher.gpu_env(self.args, dp_rank)
            proc = self.launcher.launch(self.args, self.backend_args, host, port, env)
            self.workers.append((proc, port))
            logger.info(
                "Launched %s worker on %s:%d (pid %d, GPUs: %s)",
                self.backend,
                host,
                port,
                proc.pid,
                env["CUDA_VISIBLE_DEVICES"],
            )

    def _wait_healthy(self) -> None:
        host = self.args.worker_host
        for proc, port in self.workers:
            deadline = time.monotonic() + self.args.worker_startup_timeout
            while time.monotonic() < deadline:
                if proc.poll() is not None:
                    raise RuntimeError(f"Worker on port {port} exited with code {proc.returncode}")
                if self.launcher.health_check(self.args, host, port, timeout=5.0):
                    logger.info("Worker on %s:%d is healthy", host, port)
                    break
                time.sleep(2)
            else:
                raise TimeoutError(
                    f"Worker on port {port} not healthy within {self.args.worker_startup_timeout}s"
                )

    def _build_router_args(self) -> RouterArgs:
        worker_urls = [
            self.launcher.worker_url(self.args, self.args.worker_host, port)
            for _, port in self.workers
        ]
        router_args = RouterArgs.from_cli_args(self.args, use_router_prefix=True)
        # Serve's --host/--port are the gateway's listener and have no
        # --router-* form, so they hold even under --router-disable-arg-fallback.
        router_args.host = self.args.host
        router_args.port = self.args.port
        router_args.worker_urls = worker_urls
        if (file_key := getattr(self.args, "router_api_key_from_file", None)) is not None:
            assert router_args.api_key_file is not None  # file_key was read from it
            router_args.api_key, router_args.api_key_file = _gateway_key_for_keyed_workers(
                router_args.api_key_file, file_key, _http_worker_keys(self.args)
            )
        # The ZMQ handshake is shared across engine runtimes, so the router
        # cannot probe the wire protocol; forward the serve backend so the Rust
        # side stamps the startup workers' runtime. (RouterArgs.backend
        # otherwise keeps its own --router-backend value, which serve's
        # --backend does not reach.)
        if getattr(self.args, "connection_mode", "grpc") == "zmq":
            router_args.backend = self.backend
            # A grouped launch (engine-level --data-parallel-size N after `--`)
            # puts N engines on one socket set for both ZMQ runtimes, so the
            # router must await N engines per worker handshake.
            engine_dp = _backend_arg_int(self.backend_args, "--data-parallel-size", 1)
            if engine_dp > 1:
                router_args.engine_count = engine_dp
                router_args.zmq_engine_count = None
        # Router-level retries and circuit breaker are redundant when there is a
        # single worker — per-worker resilience already handles failures — so
        # disable them by default for dp<=1. Users who want them must run dp>1.
        if self.args.data_parallel_size <= 1:
            if not router_args.disable_retries:
                logger.info(
                    "dp=%d: disabling router-level retries (per-worker resilience handles failures)",
                    self.args.data_parallel_size,
                )
                router_args.disable_retries = True
            if not router_args.disable_circuit_breaker:
                logger.info(
                    "dp=%d: disabling router-level circuit breaker (per-worker resilience handles failures)",
                    self.args.data_parallel_size,
                )
                router_args.disable_circuit_breaker = True
            # A single backend has nothing to balance across. Without a
            # policy document, force passthrough so it keeps no KV index.
            if (
                getattr(router_args, "policy_spec", None) is None
                and _policy_name(router_args.policy) != "passthrough"
            ):
                logger.info(
                    "dp=%d: forcing router policy to passthrough (single backend; no KV index)",
                    self.args.data_parallel_size,
                )
                router_args.policy = "passthrough"
        return router_args

    def _signal_handler(self, signum: int, frame: object) -> None:
        if self._shutting_down:
            return
        self._shutting_down = True
        logger.info("Received signal %d, shutting down workers…", signum)
        self._cleanup_workers()
        sys.exit(128 + signum)

    def _cleanup_workers(self) -> None:
        """SIGTERM all worker process groups, wait, then SIGKILL stragglers."""
        if not self.workers:
            return

        # Send SIGTERM to each process group
        for proc, port in self.workers:
            try:
                os.killpg(proc.pid, signal.SIGTERM)
            except (ProcessLookupError, OSError):
                pass

        # Wait up to _WORKER_SHUTDOWN_TIMEOUT seconds for graceful exit
        deadline = time.monotonic() + _WORKER_SHUTDOWN_TIMEOUT
        for proc, port in self.workers:
            remaining = max(0, deadline - time.monotonic())
            try:
                proc.wait(timeout=remaining)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except (ProcessLookupError, OSError):
                    pass


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def serve_main(argv: list[str] | None = None) -> None:
    """Parse serve args, create orchestrator, and run."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )
    backend, args, backend_args = parse_serve_args(argv)
    orchestrator = ServeOrchestrator(backend, args, backend_args)
    orchestrator.run()
