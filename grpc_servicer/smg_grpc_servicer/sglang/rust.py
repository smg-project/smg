"""The Rust request path of the SGLang gRPC servicer, behind one switch.

``sglang.launch_server --grpc-mode`` hands the process to this package's
:func:`smg_grpc_servicer.sglang.server.serve_grpc`, which serves
``sglang.grpc.scheduler.SglangScheduler`` from Python over a request manager
in front of the scheduler. When the switch selects the Rust servicer
(``--servicer-impl``, a flag this package adds to SGLang's parser as an SGLang
plugin, see :mod:`smg_grpc_servicer.sglang.plugin`; ``SMG_SGLANG_SERVICER_IMPL``
is the fallback the flag overrides; the launcher's default decides when neither
is set) the same entrypoint hands the process to :func:`serve_rust` before any
of that exists:
the contract is served by the Rust :class:`smg.servicer.SglangGrpcServer` on a
Rust-owned thread, and the scheduler ranks are started from this same process
(SGLang's own spawner, the way this package's :mod:`headless` launcher starts
them), each with this package's SGLang plugin dialing the servicer's same-host
msgpack ZMQ handshake. Python keeps the lifecycle only. The Router cannot tell
the two implementations apart. This path is the default; the Python servicer
is selected with ``--servicer-impl python`` / ``SMG_SGLANG_SERVICER_IMPL=python``
and is deprecated (the launcher logs its deprecation when it is chosen).

Prefill/decode disaggregation is served as on the Python servicer: a request's
bootstrap fields (host, port, room) ride the scheduler's own request struct
over the wire, and the prefill side's bootstrap server starts in this process
before the ranks, where the Python servicer starts it; the planned warm-up
runs on a prefill or decode side as on a single engine, its requests carrying
the engine's stand-in bootstrap, so the side warms up without its peer and no
first request of a prompt-length class pays a kernel compile under the
Router's prefill-liveness bound. A side of more than one scheduler rank is
served too: a prefill side's request runs on the rank of its room's residue
(``bootstrap_room % dp_size``, where SGLang's prefill side requires it and
the decode side looks for the KV), the Router's pin yielding to it with a
warning, and a decode side's on its pinned rank. Multimodal inputs reach the scheduler as its
own processor output over the wire. The language side of
encode/prefill disaggregation (``--language-only``) is served as behind
SGLang's own frontend: this process runs SGLang's own encoder bootstrap server
and receiver (:mod:`.rust_encode`), the Rust server hands each request's image
references to them before the request reaches the scheduler, and the request
carries what the dispatch set. What the msgpack wire does not carry, the Rust
path reports rather than emulates: LoRA loading answers UNIMPLEMENTED (as on
the Python servicer), an encoder-only launch is refused (SGLang's entrypoint
runs that role on its own encoder server, never on a servicer), and so is a
language-only launch on the ``zmq_to_tokenizer`` transfer backend, where the
frontend itself receives and processes the embeddings (neither servicer runs
that); ``Embed``, ``FlushCache``, profiling, the KV-event relay, prompt
logprobs and hidden states are served (hidden states on this path only: the
Python servicer refuses them by name).
"""

from __future__ import annotations

import asyncio
import dataclasses
import ipaddress
import json
import logging
import multiprocessing
import os
import signal
import tempfile
import threading
from collections.abc import Iterable, Mapping
from typing import Any

from smg_grpc_servicer.config_view import positive_int
from smg_grpc_servicer.constrained_decoding import (
    grammar_backend_entry,
    grammar_start_labels,
    sglang_constrained_decoding_start,
    sglang_grammar_backend,
    structural_tag_vocabulary_entry,
)
from smg_grpc_servicer.hostport import (
    host_flags,
    host_port,
    hostname_resolves_only_loopback,
    overlaps_ipv4_loopback,
    parse_tcp_port,
    split_tcp_host_port,
)
from smg_grpc_servicer.mm_item_limits import MM_ITEM_LIMITS_KEY, sglang_item_limits
from smg_grpc_servicer.pd_pairing import pairing_protocol_from_env
from smg_grpc_servicer.redact import redact_secrets

# The lifecycle's defaults and the switch's choices, re-exported: this
# launcher's own documented values.
from smg_grpc_servicer.rust_lifecycle import (  # noqa: F401
    DEFAULT_DRAIN_SECS,
    DEFAULT_PREFILL_TOKENS_PER_SEC,
    DEFAULT_SILENCE_TIMEOUT_SECS,
    DEFAULT_STARTUP_CEILING_SECS,
    DEFAULT_STARTUP_TIMEOUT_SECS,
    IMPLS,
    KV_EVENTS_ENDPOINT_UNDER_TLS,
    EngineProcess,
    EngineProcessGroup,
    FaultLatch,
    RustLauncher,
    SchedulerProcesses,
    ServicerConfigError,
    apply_kv_events_default,
    ensure_spawn_start_method,
    env_float,
    env_port,
    on_fault_signal,
    servicer_switch,
    servicer_tls_given,
    shutdown_signal_handler,
    terminate_engine,
)
from smg_grpc_servicer.sglang import GRAMMAR_ATTRIBUTION_ENV, METRICS_HOST_ENV, METRICS_PORT_ENV
from smg_grpc_servicer.sglang.compat import (
    declare_server_args,
    kv_events_supports_bind,
    parse_kv_bind,
    redact_engine_secrets,
    resolve_server_args,
    resolved_server_args,
)
from smg_grpc_servicer.sglang.config_view import EngineConfigView
from smg_grpc_servicer.sglang.lora import PreloadedLoras
from smg_grpc_servicer.sglang.model_artifacts import (
    local_metadata_source,
    prepare_model_metadata,
    tokenizer_dir_for,
)
from smg_grpc_servicer.sglang.scheduler_metrics import (
    SchedulerMetricsEndpoint,
    serve_scheduler_metrics,
    sidecar_port,
)
from smg_grpc_servicer.sglang.warmup import (
    DEFAULT_PREFILL_STEP,
    PREFILL_STEP_ENV,
    WARMUP_ENV,
    media_warmup,
    parse_prefill_step,
    warmup_inputs,
    warmup_wire,
)

logger = logging.getLogger(__name__)

SERVICER_IMPL_ENV = "SMG_SGLANG_SERVICER_IMPL"
HANDSHAKE_PORT_ENV = "SMG_SGLANG_SERVICER_HANDSHAKE_PORT"
DRAIN_SECS_ENV = "SMG_SGLANG_SERVICER_DRAIN_SECS"
# How long the engine stays up after the drain's last stream (default 1 s).
DRAIN_LINGER_SECS_ENV = "SMG_SGLANG_SERVICER_DRAIN_LINGER_SECS"
STARTUP_TIMEOUT_SECS_ENV = "SMG_SGLANG_SERVICER_STARTUP_TIMEOUT_SECS"
STARTUP_CEILING_SECS_ENV = "SMG_SGLANG_SERVICER_STARTUP_CEILING_SECS"
SILENCE_TIMEOUT_SECS_ENV = "SMG_SGLANG_SERVICER_SILENCE_TIMEOUT_SECS"
PREFILL_TOKENS_PER_SEC_ENV = "SMG_SGLANG_SERVICER_PREFILL_TOKENS_PER_SEC"
# Set to 0/false/no/off to keep SGLang's KV event publisher off when the
# launcher was given no --kv-events-config (see `default_kv_events_config`).
KV_EVENTS_ENV = "SMG_SGLANG_SERVICER_KV_EVENTS"

# Deterministic TCP handshake port offset from `--dist-init-addr`'s port so
# leader (node_rank=0) and follower (node_rank>=1) nodes agree without extra
# CLI flags. SGLang reserves dist_init_port + 0..6 (or -7..-2 on overflow) in
# `PortArgs.init_new` and dist_init_port + 13 for `DataParallelController`'s
# worker-port broadcast, so +29 (or -29 on overflow) stays clear of all of them.
MULTINODE_HANDSHAKE_PORT_DELTA = 29
SGLANG_DP_ATTENTION_HANDSHAKE_PORT_DELTA = 13
SGLANG_DIST_DERIVED_PORT_COUNT = 6
_FOLLOWER_POLL_SECS = 0.5
_UNSET: Any = object()


@dataclasses.dataclass(frozen=True)
class MultinodePlan:
    """Resolved multi-node SGLang layout behind one leader Rust gRPC servicer.

    For multi-node attention DP (``uses_tcp_transport=True``), node 0 binds its
    ZMQ handshake and data plane on ``dist_init_host`` over TCP and follower
    nodes (``node_rank >= 1``) run only their local scheduler ranks dialing that
    TCP handshake. For multi-node pure TP/PP (``uses_tcp_transport=False``),
    node 0 keeps its same-host ``ipc://`` transport and follower nodes launch
    their local scheduler ranks without a gRPC servicer.
    """

    nnodes: int
    node_rank: int
    dist_init_host: str
    dist_init_port: int
    handshake_port: int
    uses_tcp_transport: bool

    @property
    def handshake_address(self) -> str | None:
        """TCP handshake URL shared by all nodes, or ``None`` for pure TP/PP."""
        if not self.uses_tcp_transport:
            return None
        return f"tcp://{host_port(self.dist_init_host, self.handshake_port)}"


def _parse_dist_init_addr(raw: Any) -> tuple[str, int]:
    """Validate and parse SGLang's ``--dist-init-addr`` as ``(bare_host, port)``."""
    address = str(raw or "").strip()
    if not address:
        raise ServicerConfigError(
            "multi-node SGLang (--nnodes > 1) requires --dist-init-addr <host>:<port>"
        )
    if "@" in address or "://" in address or "/" in address or any(ch.isspace() for ch in address):
        raise ServicerConfigError(
            "--dist-init-addr must be <host>:<port> without scheme, credentials, or path"
        )
    host, raw_port = split_tcp_host_port(f"tcp://{address}")
    port = parse_tcp_port(raw_port)
    if address.startswith("["):
        try:
            ipaddress.IPv6Address(host)
        except ValueError as error:
            raise ServicerConfigError(
                f"--dist-init-addr bracketed host must be a valid IPv6 literal, got {address!r}"
            ) from error
    elif ":" in host:
        raise ServicerConfigError(
            f"--dist-init-addr IPv6 literal must be bracketed as [addr]:port, got {address!r}"
        )
    if not host or port is None:
        raise ServicerConfigError(
            f"--dist-init-addr must be <host>:<port> with port 1..65535, got {address!r}"
        )
    if not address.startswith("[") and host != "*":
        try:
            ipaddress.IPv4Address(host)
        except ValueError:
            try:
                if host == ".":
                    raise UnicodeError("empty label")
                host.encode("idna")
            except UnicodeError as error:
                raise ServicerConfigError(
                    f"--dist-init-addr has invalid hostname {host!r} in {address!r}"
                ) from error
    return host, port


def _sglang_dist_reserved_ports(
    dist_init_port: int, nccl_port: int | None, *, include_dp_broadcast: bool = True
) -> set[int]:
    """Ports SGLang itself reserves around ``dist_init_port`` on multi-node launches."""
    port_base = (
        dist_init_port - SGLANG_DIST_DERIVED_PORT_COUNT - 1
        if dist_init_port + SGLANG_DIST_DERIVED_PORT_COUNT > 65535
        else dist_init_port + 1
    )
    reserved = {dist_init_port, *range(port_base, port_base + SGLANG_DIST_DERIVED_PORT_COUNT)}
    if include_dp_broadcast and dist_init_port + SGLANG_DP_ATTENTION_HANDSHAKE_PORT_DELTA <= 65535:
        reserved.add(dist_init_port + SGLANG_DP_ATTENTION_HANDSHAKE_PORT_DELTA)
    if nccl_port is not None:
        reserved.add(nccl_port)
    return reserved


def _derive_multinode_handshake_port(dist_init_port: int) -> int:
    """Derive the shared multi-node TCP handshake port from ``dist_init_port``."""
    candidate = dist_init_port + MULTINODE_HANDSHAKE_PORT_DELTA
    return candidate if candidate <= 65535 else dist_init_port - MULTINODE_HANDSHAKE_PORT_DELTA


def _kv_publisher_ranks_by_node(
    *, nnodes: int, tp_size: int, pp_size: int, attn_dp_size: int
) -> list[list[int]]:
    """DP ranks that bind KV-event publishers on each node (``pp_rank == 0``)."""
    nnodes_per_pp = max(1, nnodes // pp_size)
    tp_per_node = max(1, tp_size // nnodes_per_pp)
    attn_dp = max(1, attn_dp_size)
    group_size = max(1, tp_size // attn_dp)
    by_node: list[list[int]] = [[] for _ in range(nnodes)]
    for node in range(min(nnodes, nnodes_per_pp)):
        for tp_rank in range(tp_per_node * node, tp_per_node * (node + 1)):
            if tp_rank % group_size == 0 and (dp_rank := tp_rank // group_size) < attn_dp:
                by_node[node].append(dp_rank)
    return by_node


def _check_multinode_kv_endpoint(
    field: str,
    endpoint: str,
    *,
    ranks: int,
    node_rank: int,
    ranks_by_node: list[list[int]],
    explicit_bind: Any,
    reserved_ports: set[int],
    leader_reserved_ports: set[int],
    excluded_ports: tuple[int | None, ...],
) -> int:
    """Validate one ``--kv-events-config`` TCP endpoint and return its numeric base port."""
    guidance = (
        'use an IPv4 wildcard fixed port such as "tcp://*:5557" (with SGLANG_HOST_IP if needed)'
    )
    if "@" in endpoint:
        raise ServicerConfigError(
            f"--kv-events-config {field} must not contain userinfo or credentials"
        )
    if endpoint != endpoint.strip():
        raise ServicerConfigError(
            f"--kv-events-config {field}={endpoint!r} must not have surrounding whitespace"
        )
    if not endpoint.startswith("tcp://"):
        raise ServicerConfigError(
            f"multi-node DP requires a tcp:// --kv-events-config {field}={endpoint!r}; {guidance}"
        )
    host, raw_port = split_tcp_host_port(endpoint)
    base_port = parse_tcp_port(raw_port, allow_zero=True)
    if not host or base_port is None:
        raise ServicerConfigError(
            f"--kv-events-config {field}={endpoint!r} must include a port 1..65535; {guidance}"
        )
    if base_port == 0:
        raise ServicerConfigError(
            f"multi-node SGLang DP cannot use ephemeral port 0 in --kv-events-config "
            f"{field}={endpoint!r} (SGLang offsets port by dp_rank); {guidance}"
        )
    if ":" in host:
        raise ServicerConfigError(
            f"multi-node SGLang DP cannot relay IPv6 --kv-events-config {field}={endpoint!r} "
            f"(SGLang's ZmqEventPublisher does not enable ZMQ_IPV6); {guidance}"
        )
    is_loopback, is_unspecified = host_flags(host)
    if is_loopback or hostname_resolves_only_loopback(host):
        raise ServicerConfigError(
            f"multi-node DP cannot relay loopback --kv-events-config {field}={endpoint!r}; "
            f"{guidance}"
        )
    parsed_bind = parse_kv_bind(explicit_bind)
    supports_bind = kv_events_supports_bind()
    if field == "endpoint" and parsed_bind is False and supports_bind:
        raise ServicerConfigError(
            f"multi-node DP cannot relay --kv-events-config {field}={endpoint!r} with bind=false; "
            f"{guidance}"
        )
    if field == "endpoint" and not is_unspecified:
        if parsed_bind is not True or not supports_bind:
            raise ServicerConfigError(
                f"multi-node DP cannot relay concrete --kv-events-config {field}={endpoint!r} "
                f"(SGLang connects instead of binding unless bind=true is supported); {guidance}"
            )
    span = max(int(ranks), 1)
    last_port = base_port + span - 1
    if last_port > 65535:
        raise ServicerConfigError(
            f"--kv-events-config {field}={endpoint!r} spans ports {base_port}..{last_port}, "
            f"exceeding 65535; {guidance}"
        )
    if overlap := sorted(reserved_ports.intersection(range(base_port, last_port + 1))):
        raise ServicerConfigError(
            f"--kv-events-config {field}={endpoint!r} conflicts with multi-node distributed/"
            f"handshake port(s) {overlap}"
        )
    leader_ranks = ranks_by_node[0] if ranks_by_node else list(range(span))
    leader_ports = {base_port + r for r in leader_ranks}
    if overlap := sorted(leader_reserved_ports.intersection(leader_ports)):
        raise ServicerConfigError(
            f"--kv-events-config {field}={endpoint!r} conflicts with leader handshake port(s) "
            f"{overlap}"
        )
    local_ranks = (
        ranks_by_node[node_rank] if 0 <= node_rank < len(ranks_by_node) else list(range(span))
    )
    local_ports = {base_port + r for r in local_ranks}
    if overlap := sorted({p for p in excluded_ports if p}.intersection(local_ports)):
        raise ServicerConfigError(
            f"--kv-events-config {field}={endpoint!r} conflicts with local listener port(s) "
            f"{overlap}"
        )
    return base_port


def _validate_multinode_kv_events(
    kv_events_config: Any,
    *,
    ranks: int,
    node_rank: int,
    ranks_by_node: list[list[int]],
    reserved_ports: set[int],
    leader_reserved_ports: set[int],
    excluded_ports: tuple[int | None, ...],
) -> None:
    """Validate an explicit ``--kv-events-config`` on a multi-node DP launch."""
    if not kv_events_config:
        return
    cfg = kv_events_config
    if isinstance(cfg, str):
        if not cfg.strip():
            return
        try:
            cfg = json.loads(cfg)
        except ValueError:
            return
    if not isinstance(cfg, Mapping) or cfg.get("publisher", "null") != "zmq":
        return
    raw_endpoint = cfg.get("endpoint")
    endpoint = str(raw_endpoint) if raw_endpoint is not None else "tcp://*:5557"
    if not endpoint:
        endpoint = "tcp://*:5557"
    pub_base = _check_multinode_kv_endpoint(
        "endpoint",
        endpoint,
        ranks=ranks,
        node_rank=node_rank,
        ranks_by_node=ranks_by_node,
        explicit_bind=cfg.get("bind"),
        reserved_ports=reserved_ports,
        leader_reserved_ports=leader_reserved_ports,
        excluded_ports=excluded_ports,
    )
    raw_replay = cfg.get("replay_endpoint")
    replay_endpoint = str(raw_replay) if raw_replay is not None else ""
    if not replay_endpoint:
        return
    replay_base = _check_multinode_kv_endpoint(
        "replay_endpoint",
        replay_endpoint,
        ranks=ranks,
        node_rank=node_rank,
        ranks_by_node=ranks_by_node,
        explicit_bind=True,
        reserved_ports=reserved_ports,
        leader_reserved_ports=leader_reserved_ports,
        excluded_ports=excluded_ports,
    )
    for node, node_ranks in enumerate(ranks_by_node):
        overlap = sorted(
            {pub_base + r for r in node_ranks}.intersection({replay_base + r for r in node_ranks})
        )
        if overlap:
            raise ServicerConfigError(
                f"--kv-events-config endpoint={endpoint!r} and "
                f"replay_endpoint={replay_endpoint!r} overlap on node {node} port(s) {overlap}"
            )


def _is_multinode_dp_args(server_args: Any) -> bool:
    """Whether ``server_args`` asks for DP scheduler ranks split across hosts."""
    resolved = resolved_server_args(server_args)
    nnodes = positive_int(getattr(resolved, "nnodes", None)) or 1
    return nnodes > 1 and EngineConfigView(resolved).server_args.scheduler_count > 1


def resolve_multinode_plan(
    server_args: Any,
    *,
    handshake_port: int | None = None,
    excluded_ports: tuple[int | None, ...] = (),
) -> MultinodePlan | None:
    """Validate multi-node SGLang flags and return a :class:`MultinodePlan` when
    ``--nnodes > 1``, or ``None`` for a same-host launch."""
    server_args = resolved_server_args(server_args)
    raw_nnodes = getattr(server_args, "nnodes", None)
    if raw_nnodes is None:
        nnodes = 1
    else:
        parsed = positive_int(raw_nnodes)
        if parsed is None:
            raise ServicerConfigError(f"--nnodes must be a positive integer, got {raw_nnodes!r}")
        nnodes = parsed

    raw_node_rank = getattr(server_args, "node_rank", None)
    if raw_node_rank is None:
        node_rank = 0
    elif isinstance(raw_node_rank, bool):
        raise ServicerConfigError(
            f"--node-rank must be an integer in 0..{nnodes - 1}, got {raw_node_rank!r}"
        )
    else:
        try:
            node_rank = int(raw_node_rank)
        except (TypeError, ValueError) as error:
            raise ServicerConfigError(
                f"--node-rank must be an integer in 0..{nnodes - 1}, got {raw_node_rank!r}"
            ) from error
    if not 0 <= node_rank < nnodes:
        raise ServicerConfigError(
            f"--node-rank must be between 0 and --nnodes - 1 ({nnodes - 1}), got {node_rank}"
        )
    if nnodes == 1:
        return None

    view = EngineConfigView(server_args).server_args
    tp_size = positive_int(getattr(server_args, "tp_size", None)) or 1
    pp_size = positive_int(getattr(server_args, "pp_size", None)) or 1
    nccl_port = positive_int(getattr(server_args, "nccl_port", None))
    if getattr(server_args, "use_ray", False):
        raise ServicerConfigError(
            "multi-node SGLang with the Rust servicer does not support --use-ray"
        )
    if (
        getattr(server_args, "ep_join_mode", None) == "scale"
        or getattr(server_args, "elastic_ep_backend", None) is not None
    ):
        raise ServicerConfigError(
            "multi-node SGLang with the Rust servicer does not support elastic EP "
            "(--ep-join-mode scale / --elastic-ep-backend)"
        )
    if (positive_int(getattr(server_args, "dwdp_size", None)) or 1) > 1:
        raise ServicerConfigError(
            "multi-node SGLang with the Rust servicer does not support DWDP (--dwdp-size) yet"
        )
    if view.scheduler_count > 1 and view.attention_dp_width == 1:
        raise ServicerConfigError(
            "multi-node SGLang does not support plain data-parallel replicas (--dp-size > 1 "
            "without attention DP); enable attention DP (--enable-dp-attention / --attn-dp-size)"
        )
    if (tp_size * pp_size) % nnodes != 0:
        raise ServicerConfigError(
            f"tp_size * pp_size ({tp_size} * {pp_size}) must be evenly divisible by --nnodes "
            f"({nnodes})"
        )

    dist_init_addr = getattr(server_args, "dist_init_addr", None)
    dist_init_host, dist_init_port = _parse_dist_init_addr(dist_init_addr)
    is_loopback, is_unspecified = host_flags(dist_init_host)
    if is_loopback or is_unspecified or hostname_resolves_only_loopback(dist_init_host):
        raise ServicerConfigError(
            f"multi-node SGLang (--nnodes {nnodes}) requires a routable non-loopback "
            f"--dist-init-addr host, got {dist_init_addr!r}"
        )

    uses_tcp_transport = view.scheduler_count > 1
    leader_excluded = {p for p in excluded_ports if p} if node_rank == 0 else set()
    sglang_reserved = _sglang_dist_reserved_ports(
        dist_init_port, nccl_port, include_dp_broadcast=uses_tcp_transport
    )
    if overlap := sorted(sglang_reserved.intersection(leader_excluded)):
        raise ServicerConfigError(
            f"leader listener port(s) {overlap} conflict with SGLang's distributed ports around "
            f"--dist-init-addr port {dist_init_port}"
        )
    if not uses_tcp_transport:
        if node_rank == 0:
            if handshake_port is not None and (
                handshake_port in sglang_reserved or handshake_port in leader_excluded
            ):
                raise ServicerConfigError(
                    f"leader handshake port {handshake_port} conflicts with distributed or "
                    f"leader listener ports; set {HANDSHAKE_PORT_ENV} to a distinct port"
                )
            raw_kv = view.kv_events_config
            kv_cfg: Any = raw_kv
            if isinstance(kv_cfg, str) and kv_cfg.strip():
                try:
                    kv_cfg = json.loads(kv_cfg)
                except ValueError:
                    kv_cfg = None
            if isinstance(kv_cfg, Mapping) and kv_cfg.get("publisher", "null") == "zmq":
                parsed_bind = parse_kv_bind(kv_cfg.get("bind"))
                supports_bind = kv_events_supports_bind()
                pub_ep, replay_ep, _ = kv_events_publisher(server_args)
                for is_pub, ep in ((True, pub_ep), (False, replay_ep)):
                    if not ep.startswith("tcp://"):
                        continue
                    kv_host, raw_p = split_tcp_host_port(ep)
                    kv_port = parse_tcp_port(raw_p)
                    if not kv_host or kv_port is None:
                        continue
                    _, kv_wildcard = host_flags(kv_host)
                    pub_binds = (
                        parsed_bind is True
                        if (supports_bind and parsed_bind is not None)
                        else kv_wildcard
                    )
                    if is_pub and not pub_binds:
                        continue
                    if kv_port in sglang_reserved or (
                        handshake_port is not None
                        and kv_port == handshake_port
                        and overlaps_ipv4_loopback(kv_host)
                    ):
                        raise ServicerConfigError(
                            f"--kv-events-config port {kv_port} conflicts with SGLang's "
                            "distributed or handshake port"
                        )
        return MultinodePlan(
            nnodes=nnodes,
            node_rank=node_rank,
            dist_init_host=dist_init_host,
            dist_init_port=dist_init_port,
            handshake_port=handshake_port or 0,
            uses_tcp_transport=False,
        )

    if dist_init_port + SGLANG_DP_ATTENTION_HANDSHAKE_PORT_DELTA > 65535:
        raise ServicerConfigError(
            f"--dist-init-addr port {dist_init_port} overflows SGLang's attention-DP broadcast "
            f"port (+{SGLANG_DP_ATTENTION_HANDSHAKE_PORT_DELTA}); choose a port <= "
            f"{65535 - SGLANG_DP_ATTENTION_HANDSHAKE_PORT_DELTA}"
        )
    resolved_port = (
        handshake_port
        if handshake_port is not None
        else _derive_multinode_handshake_port(dist_init_port)
    )
    if not 1 <= resolved_port <= 65535:
        raise ServicerConfigError(
            f"multi-node handshake port must be 1..65535, got {resolved_port}; "
            f"set {HANDSHAKE_PORT_ENV} explicitly"
        )
    if resolved_port in sglang_reserved or resolved_port in leader_excluded:
        raise ServicerConfigError(
            f"multi-node handshake port {resolved_port} conflicts with distributed or leader "
            f"listener ports; set {HANDSHAKE_PORT_ENV} to a distinct port on all nodes"
        )
    ranks_by_node = _kv_publisher_ranks_by_node(
        nnodes=nnodes, tp_size=tp_size, pp_size=pp_size, attn_dp_size=view.attention_dp_width
    )
    broadcast_port = dist_init_port + SGLANG_DP_ATTENTION_HANDSHAKE_PORT_DELTA
    _validate_multinode_kv_events(
        view.kv_events_config,
        ranks=view.scheduler_count,
        node_rank=node_rank,
        ranks_by_node=ranks_by_node,
        reserved_ports=_sglang_dist_reserved_ports(
            dist_init_port, nccl_port, include_dp_broadcast=False
        ),
        leader_reserved_ports={resolved_port, broadcast_port},
        excluded_ports=excluded_ports,
    )
    return MultinodePlan(
        nnodes=nnodes,
        node_rank=node_rank,
        dist_init_host=dist_init_host,
        dist_init_port=dist_init_port,
        handshake_port=resolved_port,
        uses_tcp_transport=True,
    )


def refuse_a_tcp_plan_under_tls(
    plan: MultinodePlan | None, environ: Mapping[str, str] | None = None
) -> None:
    """A multi-node attention-DP plan under the servicer's TLS variables is a
    :class:`ServicerConfigError`, on every node.

    The nodes of such a plan meet on the leader's handshake address over TCP,
    in plain text, and the requests' token ids cross hosts on it: the
    listener's TLS covers none of that. The leader's Rust servicer refuses the
    address when it is built. A follower node starts no servicer, so nothing
    else would tell it. A plan that keeps the leader on its host's ``ipc://``
    (pure TP/PP) is not this rule's: no request's bytes leave the servicer's
    host on the engine's wire."""
    if plan is None or not plan.uses_tcp_transport:
        return
    given = servicer_tls_given(environ)
    if given:
        raise ServicerConfigError(
            f"{given[0]} is set, and multi-node attention DP joins its nodes at "
            f"{plan.handshake_address} in plain text: the requests' token ids would cross "
            "hosts outside the servicer's TLS. Unset the variable to serve in plain text, or "
            "serve the model from one node"
        )


def read_prefill_step_setting(environ: Mapping[str, str] | None = None) -> str:
    """The prefill-step warm-up knob's setting from ``environ[PREFILL_STEP_ENV]``
    (:func:`~smg_grpc_servicer.sglang.warmup.parse_prefill_step`; the process
    environment by default). A value the knob does not take is a
    :class:`ServicerConfigError` naming the variable: the launcher reads it in
    ``prepare`` before any engine work, so a typo refuses the start whatever
    the warm-up level and the engine's role."""
    source = os.environ if environ is None else environ
    try:
        return parse_prefill_step(source.get(PREFILL_STEP_ENV))
    except ValueError as error:
        raise ServicerConfigError(str(error)) from None


def default_kv_events_json(endpoint: str) -> str:
    """What a launcher without --kv-events-config gets under the Rust servicer,
    as SGLang's server args carry it (JSON text): the ZMQ publisher at
    ``endpoint``, with SGLang's own defaults for the rest (the topic; no
    replay socket)."""
    return json.dumps({"publisher": "zmq", "endpoint": endpoint})


def resolve_servicer_impl(args: Any = None, environ: Mapping[str, str] | None = None) -> str:
    """Which implementation serves this process: the launcher's
    ``--servicer-impl`` when it carried one (``args.servicer_impl``, or the
    value this package's SGLang plugin parsed in this process), else
    ``$SMG_SGLANG_SERVICER_IMPL``, else rust
    (:data:`~smg_grpc_servicer.rust_lifecycle.DEFAULT_IMPL`)."""
    return servicer_impl_source(args, environ)[0]


def servicer_impl_source(
    args: Any = None, environ: Mapping[str, str] | None = None
) -> tuple[str, str]:
    """:func:`resolve_servicer_impl`'s answer with where it came from:
    ``flag``, ``env`` or ``default`` (the shared
    :func:`~smg_grpc_servicer.rust_lifecycle.servicer_switch`, which writes a
    flag decision back to the environment the scheduler processes inherit).
    SGLang's ``ServerArgs`` keeps only its own fields, so the flag travels as
    the value this package's plugin parsed in this process."""
    from smg_grpc_servicer.sglang import plugin

    return servicer_switch(SERVICER_IMPL_ENV, args, environ, parsed_flag=plugin.parsed_flag())


# ---------------------------------------------------------------------------
# What the Rust server advertises, from SGLang's own config
# ---------------------------------------------------------------------------


def _model_config(server_args: Any) -> Any:
    """SGLang's ``ModelConfig`` for the served model, as the Python servicer
    builds it."""
    from sglang.srt.configs.model_config import ModelConfig

    return ModelConfig.from_server_args(server_args)


def _json_safe(obj: Any) -> Any:
    if obj is None or isinstance(obj, str | int | float | bool):
        return obj
    if isinstance(obj, list | tuple | set):
        return [_json_safe(item) for item in obj]
    if isinstance(obj, dict):
        return {str(key): _json_safe(value) for key, value in obj.items()}
    return str(obj)


def _preferred_sampling_params(server_args: Any) -> dict[str, Any] | None:
    preferred = EngineConfigView(server_args).server_args.preferred_sampling_params
    if isinstance(preferred, str):
        try:
            preferred = json.loads(preferred)
        except json.JSONDecodeError:
            logger.warning("Failed to parse preferred_sampling_params JSON")
            return None
    return preferred if isinstance(preferred, dict) else None


def model_facts(server_args: Any, model_config: Any | None = None) -> dict[str, Any]:
    """``SglangGrpcServer`` keyword arguments for ``GetModelInfo``: the Python
    servicer's ``GetModelInfo`` fields, computed up front from the model
    config (the handshake supplies the scheduler's capacity figures later)."""
    model_config = model_config if model_config is not None else _model_config(server_args)
    view = EngineConfigView(server_args, model_config)
    args, model = view.server_args, view.model
    defaults = dict(model_config.get_default_sampling_params() or {})
    preferred = _preferred_sampling_params(server_args)
    if preferred:
        defaults.update(preferred)
    return {
        "model_path": args.model_path,
        "tokenizer_path": str(args.tokenizer_path or args.model_path),
        "served_model_name": str(args.served_model_name or args.model_path),
        "is_generation": model.is_generation,
        "model_type": model.model_type,
        "architectures": model.architectures,
        "max_context_length": model.context_len,
        "max_req_input_len": model.context_len,
        "vocab_size": model.vocab_size,
        "eos_token_ids": model.eos_token_ids,
        "pad_token_id": model.pad_token_id,
        "bos_token_id": model.bos_token_id,
        "weight_version": args.weight_version,
        "preferred_sampling_params": (
            json.dumps(preferred, separators=(",", ":"), sort_keys=True) if preferred else ""
        ),
        "default_sampling_params_json": (
            json.dumps(defaults, separators=(",", ":"), sort_keys=True) if defaults else ""
        ),
        "supports_vision": model.is_multimodal,
        "id2label_json": json.dumps(_json_safe(model.id2label)) if model.id2label else "",
        "num_labels": model.num_labels,
    }


def server_facts(server_args: Any, model_config: Any | None = None) -> dict[str, Any]:
    """``SglangGrpcServer`` keyword arguments for ``GetServerInfo`` and
    ``GetLoads``: the server args, less their credentials, as the Router's
    label source (with the operator's pairing protocol, as the Python servicer
    adds it), the admission window and the data-parallel width."""
    try:
        import msgspec

        is_struct = isinstance(server_args, msgspec.Struct)
    except ImportError:  # the launcher's unit tests run without SGLang's deps
        is_struct = False
    if is_struct:
        import msgspec

        args_dict = msgspec.structs.asdict(server_args)
    elif dataclasses.is_dataclass(server_args) and not isinstance(server_args, type):
        args_dict = dataclasses.asdict(server_args)
    else:
        args_dict = dict(getattr(server_args, "__dict__", {}))
    args_dict = redact_secrets(_json_safe(redact_engine_secrets(args_dict)))
    if model_config is not None:
        from smg_grpc_servicer.sglang.mm_defaults import encoder_dtype

        args_dict["multimodal_encoder_dtype"] = encoder_dtype(None, lambda: model_config.dtype)
    # LoRARef is an array-like msgspec struct; generic stringification loses
    # the IDs the scheduler loaded. Preserve its resolved fields explicitly.
    loras = PreloadedLoras(server_args)
    args_dict["enable_lora"] = loras.enabled
    args_dict["lora_paths"] = loras.adapters
    pairing_protocol = pairing_protocol_from_env()
    if pairing_protocol:
        args_dict["pairing_protocol"] = pairing_protocol
    # The engine's own per-request media limits, flat, as the Python servicer
    # adds them: the Router's media pipeline holds requests to them.
    item_limits = sglang_item_limits(server_args)
    if item_limits:
        args_dict[MM_ITEM_LIMITS_KEY] = item_limits
    # The engine's reasoning parser and where it starts a grammar on a thinking
    # prompt, as the Python servicer adds them.
    args_dict.update(
        grammar_start_labels(server_args, sglang_constrained_decoding_start(server_args))
    )
    # The grammar backend the scheduler runs, resolved (the raw argument is
    # None unless set): the Rust servicer refuses a constraint that backend
    # cannot enforce before the scheduler.
    grammar_backend = sglang_grammar_backend(server_args)
    grammar_backend_entry(args_dict, grammar_backend)
    # The vocabulary of structural-tag nodes that backend takes, when the
    # xgrammar installed beside the engine predates the current one: the
    # Router spells such a worker's structural tags in the older vocabulary.
    structural_tag_vocabulary_entry(args_dict, grammar_backend)
    try:
        from sglang.version import __version__ as sglang_version
    except ImportError:  # the launcher's unit tests run without SGLang
        sglang_version = ""
    raw_args = EngineConfigView(server_args).server_args
    resolved_args = EngineConfigView(resolved_server_args(server_args)).server_args
    if resolved_args.dp_size != raw_args.dp_size and resolved_args.dp_size is not None:
        args_dict["dp_size"] = resolved_args.dp_size
    if (
        resolved_args.attn_dp_size != raw_args.attn_dp_size
        and resolved_args.attn_dp_size is not None
    ):
        args_dict["attn_dp_size"] = resolved_args.attn_dp_size
    if resolved_args.enable_dp_attention != raw_args.enable_dp_attention:
        args_dict["enable_dp_attention"] = resolved_args.enable_dp_attention
    if (
        resolved_args.kv_events_config != raw_args.kv_events_config
        and resolved_args.kv_events_config is not None
    ):
        args_dict["kv_events_config"] = _json_safe(resolved_args.kv_events_config)
    kv_events_endpoint, kv_events_replay_endpoint, kv_events_topic = kv_events_publisher(
        server_args
    )
    # Under TLS the Rust servicer refuses a publisher endpoint SGLang would
    # only connect to. It reads here what this launch told SGLang to do with
    # the endpoint, whatever it names: bind it (true), or connect to it
    # (false). No key is written where SGLang goes by the endpoint itself.
    args_dict.pop(KV_EVENTS_PUBLISHER_BINDS_KEY, None)
    told = kv_events_publisher_binds(server_args)
    if told is not None:
        args_dict[KV_EVENTS_PUBLISHER_BINDS_KEY] = told
    return {
        # allow_nan=False: a non-finite float would otherwise become `NaN` text,
        # which the Rust side rejects as a whole object.
        "server_args_json": json.dumps(args_dict, sort_keys=True, allow_nan=False),
        "scheduler_info_json": "{}",
        "sglang_version": str(sglang_version),
        "max_running_requests": raw_args.max_running_requests or 0,
        # The schedulers that dial, on either engine release: the engine count
        # the lifecycle waits for, and the handshake's `data_parallel_size`.
        "data_parallel_size": resolved_args.scheduler_count,
        "kv_events_endpoint": kv_events_endpoint,
        "kv_events_replay_endpoint": kv_events_replay_endpoint,
        "kv_events_topic": kv_events_topic,
    }


def kv_events_publisher(server_args: Any) -> tuple[str, str, str]:
    """The ZMQ KV-event publisher SGLang was told to run (``--kv-events-config``)
    as ``(endpoint, replay_endpoint, topic)``, with SGLang's defaults filled in;
    empty strings when events are off or the publisher is not ZMQ, and an empty
    replay endpoint when SGLang runs no replay socket. The Rust servicer relays
    this publisher on ``SubscribeKvEvents`` and asks the replay socket for gaps
    and for the batches published before its subscription joined."""
    config = _zmq_kv_events_config(server_args)
    if config is None:
        return "", "", ""
    return (
        str(config.get("endpoint") or "tcp://*:5557"),
        str(config.get("replay_endpoint") or ""),
        str(config.get("topic") or ""),
    )


def _zmq_kv_events_config(server_args: Any) -> dict[str, Any] | None:
    """SGLang's ``--kv-events-config`` as a mapping, when it names the ZMQ
    publisher; None when events are off, the publisher is another, or the
    value does not parse."""
    raw = EngineConfigView(resolved_server_args(server_args)).server_args.kv_events_config
    if not raw:
        return None
    try:
        config = json.loads(raw) if isinstance(raw, str) else dict(raw)
    except (TypeError, ValueError):
        return None
    if not isinstance(config, dict) or config.get("publisher", "null") != "zmq":
        return None
    return config


# The ``server_args`` entry that says what SGLang's publisher was told to do
# with its endpoint, whatever it names (:func:`kv_events_publisher_binds`).
KV_EVENTS_PUBLISHER_BINDS_KEY = "kv_events_publisher_binds"


def kv_events_publisher_binds(server_args: Any) -> bool | None:
    """What SGLang's ZMQ publisher is told to do with its ``endpoint``,
    whatever the endpoint names: True to bind it (``"bind": true`` in
    ``--kv-events-config``), False to connect to it (``"bind": false``),
    None where it goes by the endpoint itself. It is told nothing by a
    launch that leaves the flag out, and by an installed SGLang that does
    not read it (:func:`kv_events_supports_bind`; 0.5.23 and later read it):
    an earlier release drops the flag.

    Left to itself the publisher connects to an endpoint of one host, such
    as ``tcp://127.0.0.1:5557``. Told not to bind, it connects to an
    ``ipc://`` path too. The servicer's relay connects as well, so no event
    flows. The Rust servicer refuses both under TLS."""
    config = _zmq_kv_events_config(server_args)
    if config is None or not kv_events_supports_bind():
        return None
    return parse_kv_bind(config.get("bind"))


def _set_kv_events_config(server_args: Any, config: str) -> bool:
    try:
        server_args.kv_events_config = config
        return True
    except AttributeError:
        if not getattr(server_args, "_resolution_finished", False):
            return False
    return declare_server_args(server_args, "smg_grpc_servicer.sglang", kv_events_config=config)


def default_kv_events_config(
    server_args: Any,
    environ: Mapping[str, str] | None = None,
    exclude: Iterable[int | None] = (),
    *,
    skip_multinode: bool = False,
) -> str | None:
    """Turn SGLang's KV event publisher on when the launcher was given no
    ``--kv-events-config``; returns the configuration applied, or None: the
    shared rule (``rust_lifecycle.apply_kv_events_default``) with
    :func:`default_kv_events_json` at a free port of this host, one per
    scheduler (each publishes at the port after its predecessor's), clear of
    the gRPC port and of ``exclude``, applied to the server args before the
    facts and the schedulers are built from them. When ``skip_multinode`` is
    set, multi-node DP launches leave automatic publishing off unless
    ``--kv-events-config`` is passed explicitly because remote nodes cannot
    see a port probed on the leader."""
    resolved = resolved_server_args(server_args)
    given = getattr(resolved, "kv_events_config", None)
    if given is not None and given != "":
        return None
    unless = (
        (lambda: "multi-node data-parallel scheduler ranks run on separate hosts")
        if (skip_multinode and _is_multinode_dp_args(server_args))
        else None
    )
    ranks = EngineConfigView(resolved).server_args.scheduler_count
    return apply_kv_events_default(
        server_args,
        default_kv_events_json,
        env_name=KV_EVENTS_ENV,
        environ=environ,
        ranks=ranks,
        unless=unless,
        exclude=exclude,
        assign=_set_kv_events_config,
        # SGLang binds a tcp:// address of one host where it is told to.
        endpoint_under_tls=(
            KV_EVENTS_ENDPOINT_UNDER_TLS
            if ranks < 2
            else 'tcp://127.0.0.1:<port> with "bind": true, on SGLang 0.5.23 and later: '
            "each rank takes the next port"
        ),
    )


# ---------------------------------------------------------------------------
# Scheduler ranks: SGLang's own spawner from this process, dialing this servicer
# ---------------------------------------------------------------------------


def _run_headless(server_args: Any, handshake_address: str | None) -> None:
    """Child target: the headless launcher on the already-prepared args."""
    from smg_grpc_servicer.sglang.headless import run

    raise SystemExit(run(server_args, handshake_address))


def launch_headless_scheduler(
    server_args: Any,
    *,
    handshake_port: int = 0,
    handshake_address: str | None = _UNSET,
) -> EngineProcess:
    """Start this package's headless launcher in a spawned child: a fresh
    interpreter that inherits no Rust thread and never consults the servicer
    switch. Only a caller off the main thread goes this way (see
    :func:`launch_scheduler_ranks`): the child is a second full Python/torch
    process per engine pod."""
    target_address = (
        f"tcp://127.0.0.1:{int(handshake_port)}"
        if handshake_address is _UNSET
        else handshake_address
    )
    context = multiprocessing.get_context("spawn")
    process = context.Process(
        target=_run_headless,
        args=(server_args, target_address),
        name="smg-headless-scheduler",
    )
    process.start()
    return EngineProcess(process)


def launch_scheduler_ranks(
    server_args: Any,
    *,
    handshake_port: int = 0,
    handshake_address: str | None = _UNSET,
    encode_bridge: Any | None = None,
) -> EngineProcessGroup | EngineProcess:
    """Start the scheduler ranks from this process, the way this package's
    headless launcher (:func:`headless.run`) starts them: the server args
    prepared as SGLang's entrypoint prepares them, then SGLang's own spawner
    (``Engine._launch_scheduler_processes``, which knows the running
    version's rank layout), with this package's plugin dialing the servicer's
    handshake from each rank (when ``handshake_address`` is not ``None``). This
    process has already imported SGLang for the servicer's own facts, so
    hosting the launch here costs no second interpreter, where the spawned
    launcher was a full Python/torch process per engine pod, idle once the
    ranks ran.

    The ranks are spawned (SGLang sets the start method), so they inherit no
    Rust thread. A rank that hits an exception signals its parent (SIGQUIT);
    SGLang's launch-phase handler for it kills the whole process tree, so the
    group's own handler takes its place and the servicer drains and exits
    through :func:`supervise`. Off the main thread, where no handler can be
    installed, the spawned launcher child is kept.
    """
    target_address = (
        f"tcp://127.0.0.1:{int(handshake_port)}"
        if handshake_address is _UNSET
        else handshake_address
    )
    if threading.current_thread() is not threading.main_thread():
        logger.info(
            "Scheduler launch left to the headless launcher in a spawned process "
            "(not on the main thread)"
        )
        # The encode dispatch serves the Rust server of THIS process, so it
        # starts here whichever process runs the ranks (it publishes the
        # runtime context it reads when the spawned launch left none).
        if encode_bridge is not None:
            encode_bridge.start()
        if handshake_address is _UNSET:
            return launch_headless_scheduler(server_args, handshake_port=handshake_port)
        return launch_headless_scheduler(
            server_args, handshake_port=handshake_port, handshake_address=target_address
        )
    from sglang.srt.entrypoints.engine import Engine, _set_envs_and_config
    from sglang.srt.managers.scheduler import run_scheduler_process
    from sglang.srt.plugins import load_plugins
    from sglang.srt.runtime_context import publish
    from sglang.srt.server_args import PortArgs
    from sglang.srt.utils import common, configure_logger

    from smg_grpc_servicer.sglang.zmq_plugin import ENGINE_INDEX_ENV, HANDSHAKE_ENV

    # The ranks inherit the environment; the plugin registers its hooks on it.
    if target_address is None:
        os.environ.pop(HANDSHAKE_ENV, None)
        os.environ.setdefault(GRAMMAR_ATTRIBUTION_ENV, "1")
    else:
        os.environ[HANDSHAKE_ENV] = target_address
        os.environ[ENGINE_INDEX_ENV] = "0"
    configure_logger(server_args)
    server_args.resolve_once()
    # The gRPC entrypoint may already own the metrics directory. Native setup
    # replaces that owner; keep its root alive while the scheduler uses it.
    metrics_dir_owner = getattr(common, "prometheus_multiproc_dir", None)
    _set_envs_and_config(server_args)
    ensure_spawn_start_method("SGLang scheduler")
    load_plugins()
    server_args.check_server_args()
    # This process fills the tokenizer manager's role for argument resolution
    # only; the ranks publish their own records when they start.
    publish(server_args, role="tokenizer")
    # A prefill side's bootstrap server, before the ranks that register with
    # it; the ranks' handle holds it for their lifetime.
    bootstrap_server = start_bootstrap_server(server_args)
    # A language side's encode dispatch (its encoder bootstrap server and
    # receiver), where SGLang's own frontend starts them: after the runtime
    # context they read, before the ranks; held the same way.
    if encode_bridge is not None:
        encode_bridge.start()
    held = [
        resource
        for resource in (metrics_dir_owner, bootstrap_server, encode_bridge)
        if resource is not None
    ]
    port_args = PortArgs.init_new(server_args)
    # The fault handler goes in before the spawner starts a rank: a rank that
    # fails during its start signals its parent at once.
    latch = FaultLatch()
    on_fault_signal(latch, signal.SIGQUIT, what="SGLang scheduler")
    init, processes = Engine._launch_scheduler_processes(
        server_args, port_args, run_scheduler_process
    )
    ranks = SchedulerProcesses(
        list(processes or []),
        ready=init.wait_for_ready,
        holding=held,
    )
    engine = latch.attach(EngineProcessGroup(ranks))
    ranks.watch_ready("SGLang scheduler", on_failure=engine.fault)
    logger.info(
        "Started %d scheduler rank process(es) from the servicer process: pids %s",
        len(ranks.processes),
        ", ".join(str(pid) for pid in ranks.pids),
    )
    return engine


# ---------------------------------------------------------------------------
# Lifecycle
# ---------------------------------------------------------------------------


# The engine's switch under which a decode side asks the bootstrap server for
# a request's prefill rank instead of deriving it from the room.
FORCE_QUERY_PREFILL_DP_RANK_ENV = "SGLANG_DISAGGREGATION_FORCE_QUERY_PREFILL_DP_RANK"


def refuse_epd_disaggregation(server_args: Any) -> None:
    """The EPD roles this process cannot serve are a configuration error
    before the server binds. ``encoder_only`` is not a servicer role on either
    path: SGLang's entrypoint hands an encoder-only launch to its own encoder
    server before this package is reached, so a launch that still arrives
    here is misrouted. ``language_only`` is served (the encode dispatch runs
    SGLang's own receiver in this process, :mod:`.rust_encode`) on the
    transfer backends whose scheduler ranks receive the embeddings
    themselves; under ``zmq_to_tokenizer`` the frontend is the receiver and
    processes the prompt itself, which neither servicer runs, so that launch
    must not start rather than report SERVING and refuse every image.
    Prefill/decode disaggregation is served (the wire carries the bootstrap
    fields; :func:`start_bootstrap_server`) on a side of any number of
    scheduler ranks: the Rust servicer places a prefill side's request on the
    rank of its room (``bootstrap_room % dp_size``, where the decode side looks
    for the KV) and a decode side's on its pinned rank. Plain data-parallel
    replicas (``--dp-size N`` without attention DP) are such a prefill side
    only when they follow the room (``auto`` is that on a prefill side): each
    request then names its replica to the engine's KV sender (to which every
    replica is attention-DP rank 0) and the decode side derives the replica
    from the room. Under any other load-balance method the decode side waits
    for a rank the sender never registers for a named request, so that launch
    is refused. So is one with the engine's force-query switch on: the value
    that breaks the shape is the decode side's, which this process cannot
    see, and its own, read as the engine reads it, stands in for it."""
    args = EngineConfigView(resolved_server_args(server_args)).server_args
    if args.encoder_only:
        raise ServicerConfigError(
            "The Rust servicer does not serve an encoder-only worker: the engine's "
            "entrypoint runs that role on its own encoder server, not on a servicer"
        )
    if args.language_only:
        from smg_grpc_servicer.sglang.rust_encode import (
            SCHEDULER_RECEIVE_BACKENDS,
            resolve_encoder_transfer_backend,
        )

        backend = resolve_encoder_transfer_backend(server_args)
        if backend not in SCHEDULER_RECEIVE_BACKENDS:
            raise ServicerConfigError(
                f"The Rust servicer does not serve a language-only worker on the "
                f"{backend!r} encoder transfer backend (the frontend receives and processes "
                "the embeddings itself there); use one of "
                f"{', '.join(SCHEDULER_RECEIVE_BACKENDS)}"
            )
    if (
        args.disaggregation_mode == "prefill"
        and args.scheduler_count > 1
        and args.attention_dp_width == 1
        and (
            args.load_balance_method not in ("auto", "follow_bootstrap_room")
            or os.environ.get(FORCE_QUERY_PREFILL_DP_RANK_ENV, "").strip().lower()
            in ("true", "1", "yes", "y")
        )
    ):
        raise ServicerConfigError(
            f"a prefill side of {args.scheduler_count} plain data-parallel replicas is served only "
            "when it follows the room (load_balance_method 'auto' or 'follow_bootstrap_room', here "
            f"{args.load_balance_method!r}) with {FORCE_QUERY_PREFILL_DP_RANK_ENV} off (read here "
            "in place of the decode side's, which is the one that matters): otherwise the decode "
            "side waits for a prefill rank the engine's KV sender never registers for a request "
            "that names its rank; run attention DP (--tp-size N --attn-dp-size N) or one rank "
            "per side"
        )


def bootstrap_ports(server_args: Any) -> tuple[int, ...]:
    """The bootstrap servers' ports a launch binds beside the schedulers,
    after the KV event publishers' ports are drawn: a prefill side's KV
    bootstrap server (``--disaggregation-bootstrap-port``) and a language-side
    worker's encoder bootstrap server (``--encoder-bootstrap-port``, SGLang's
    default 8997 when unset)."""
    ports: list[int] = []
    if EngineConfigView(server_args).server_args.disaggregation_mode == "prefill":
        port = getattr(server_args, "disaggregation_bootstrap_port", None)
        if isinstance(port, int):
            ports.append(port)
    if getattr(server_args, "language_only", False):
        ports.append(int(getattr(server_args, "encoder_bootstrap_port", 8997) or 8997))
    return tuple(ports)


def start_bootstrap_server(server_args: Any) -> Any | None:
    """The prefill side's KV bootstrap server, started where the Python
    servicer starts it (``serve_grpc``, before the schedulers): SGLang's
    ``start_disagg_service`` builds the transfer backend's server on the
    launcher's ``--host`` and ``--disaggregation-bootstrap-port`` in the
    process that fills the tokenizer manager's role, so the runtime context
    must be published first. The prefill ranks register their KV senders with
    it as they start and the decode ranks' receivers query it by room.
    ``None`` for every other role (a decode side or a multi-node follower node
    starts none); otherwise the server, to be held for the ranks' lifetime
    (it serves on a daemon thread)."""
    resolved = resolved_server_args(server_args)
    view = EngineConfigView(resolved).server_args
    raw_node_rank = getattr(resolved, "node_rank", 0)
    if view.disaggregation_mode != "prefill" or (
        isinstance(raw_node_rank, int) and not isinstance(raw_node_rank, bool) and raw_node_rank > 0
    ):
        return None
    from sglang.srt.managers.disagg_service import start_disagg_service

    bootstrap_server = start_disagg_service()
    if bootstrap_server is not None:
        logger.info(
            "Bootstrap server started for disaggregation mode on %s:%s",
            getattr(server_args, "host", None),
            getattr(server_args, "disaggregation_bootstrap_port", None),
        )
    return bootstrap_server


async def serve_follower(
    server_args: Any,
    plan: MultinodePlan,
    *,
    stop_event: asyncio.Event | None = None,
    drain_cut: asyncio.Event | None = None,
    drain_secs: float | None = None,
    poll_secs: float = _FOLLOWER_POLL_SECS,
) -> int:
    """Run a non-leader SGLang node (``--node-rank >= 1``) headless without
    binding a gRPC servicer.

    Supervises local scheduler processes until SIGTERM/SIGINT or an unsolicited
    rank exit (which returns exit code 1, matching the leader supervisor). On
    the first SIGTERM/SIGINT, keeps follower ranks alive for up to
    ``drain_secs`` so the leader can drain in-flight requests; any local rank
    exit during shutdown drain (including a nonzero peer-disconnect exit after
    the leader stops) or a second signal ends the drain cleanly with exit code 0.
    """
    drain_budget = (
        drain_secs
        if drain_secs is not None
        else env_float(DRAIN_SECS_ENV, DEFAULT_DRAIN_SECS, minimum=0.0)
    )
    if plan.uses_tcp_transport:
        logger.info(
            "SGLang follower node %d/%d: launching local scheduler rank(s) against leader "
            "handshake %s",
            plan.node_rank,
            plan.nnodes,
            plan.handshake_address,
        )
    else:
        logger.info(
            "SGLang follower node %d/%d: launching local scheduler rank(s) for multi-node TP/PP "
            "(no gRPC servicer on follower node)",
            plan.node_rank,
            plan.nnodes,
        )
    loop = asyncio.get_running_loop()
    if drain_cut is None:
        drain_cut = asyncio.Event()
    if stop_event is None:
        stop_event = asyncio.Event()
        if threading.current_thread() is threading.main_thread():
            on_signal = shutdown_signal_handler(stop_event, drain_cut)
            for sig in (signal.SIGTERM, signal.SIGINT):
                loop.add_signal_handler(sig, on_signal)
    metrics_dir: tempfile.TemporaryDirectory[str] | None = None
    engine: Any | None = None
    scheduler_metrics: SchedulerMetricsEndpoint | None = None
    exit_code = 0
    try:
        if (
            threading.current_thread() is not threading.main_thread()
            and getattr(server_args, "enable_metrics", False)
            and not os.environ.get("PROMETHEUS_MULTIPROC_DIR")
        ):
            metrics_dir = tempfile.TemporaryDirectory(prefix="smg-sglang-metrics-")
            os.environ["PROMETHEUS_MULTIPROC_DIR"] = metrics_dir.name
        engine = launch_scheduler_ranks(server_args, handshake_address=plan.handshake_address)
        scheduler_metrics = serve_scheduler_metrics(server_args)
        while not stop_event.is_set():
            rc = engine.poll()
            if rc is not None:
                logger.error("Follower scheduler exited unexpectedly with code %s", rc)
                exit_code = 1
                break
            try:
                await asyncio.wait_for(stop_event.wait(), poll_secs)
            except asyncio.TimeoutError:  # noqa: UP041 -- distinct from builtin before 3.11
                pass
        if stop_event.is_set() and not drain_cut.is_set() and drain_budget > 0.0:
            logger.info(
                "SGLang follower node %d/%d: keeping local scheduler ranks alive up to %.1fs "
                "for leader drain (send a second signal to stop immediately)",
                plan.node_rank,
                plan.nnodes,
                drain_budget,
            )
            deadline = loop.time() + drain_budget
            while (remaining := deadline - loop.time()) > 0.0 and not drain_cut.is_set():
                rc = engine.poll()
                if rc is not None:
                    logger.info(
                        "SGLang follower node %d/%d: local scheduler exited (code %s) during "
                        "shutdown drain; stopping",
                        plan.node_rank,
                        plan.nnodes,
                        rc,
                    )
                    break
                try:
                    await asyncio.wait_for(drain_cut.wait(), min(poll_secs, remaining))
                except asyncio.TimeoutError:  # noqa: UP041 -- distinct from builtin before 3.11
                    pass
            if drain_cut.is_set():
                logger.info(
                    "SGLang follower node %d/%d: second signal received; ending drain immediately",
                    plan.node_rank,
                    plan.nnodes,
                )
    finally:
        if scheduler_metrics is not None:
            scheduler_metrics.close()
        if engine is not None:
            terminate_engine(engine)
        if metrics_dir is not None:
            if os.environ.get("PROMETHEUS_MULTIPROC_DIR") == metrics_dir.name:
                os.environ.pop("PROMETHEUS_MULTIPROC_DIR", None)
            metrics_dir.cleanup()
    return exit_code


class SglangLauncher(RustLauncher):
    """The SGLang launcher's lifecycle: the facts come from SGLang's model
    config and server args, and the scheduler ranks start from this
    process."""

    engine = "SGLang"
    started = "scheduler"
    counted = "DP rank"
    server_class = "SglangGrpcServer"
    ipc_prefix = "sglang-servicer"
    handshake_port_env = HANDSHAKE_PORT_ENV
    drain_secs_env = DRAIN_SECS_ENV
    drain_linger_secs_env = DRAIN_LINGER_SECS_ENV
    startup_timeout_secs_env = STARTUP_TIMEOUT_SECS_ENV
    startup_ceiling_secs_env = STARTUP_CEILING_SECS_ENV
    silence_timeout_secs_env = SILENCE_TIMEOUT_SECS_ENV
    prefill_tokens_per_sec_env = PREFILL_TOKENS_PER_SEC_ENV
    kv_events_env = KV_EVENTS_ENV
    metrics_port_env = METRICS_PORT_ENV
    metrics_host_env = METRICS_HOST_ENV
    # The scheduler keeps its own tokenizer for stop strings.
    without_tokenizer = "GetTokenizer will be unavailable"
    warmup_env = WARMUP_ENV

    # The prefill-step warm-up knob's setting (:func:`read_prefill_step_setting`),
    # read in ``prepare`` with the launcher's other knobs.
    _prefill_step: str = DEFAULT_PREFILL_STEP

    def __init__(self) -> None:
        self.multinode_handshake_address: str | None = None

    def prepare(self, args: Any) -> None:
        # Read before any engine work, whether or not the warm-up runs and
        # whatever the role: a bad value is a named configuration error, not
        # a start that ignores it.
        self._prefill_step = read_prefill_step_setting()
        resolve_multinode_plan(args, handshake_port=env_port(self.handshake_port_env))
        prepare_model_metadata(args)

    def kv_events_default(self, args: Any, exclude: Iterable[int | None] = ()) -> str | None:
        extra: tuple[int, ...] = ()
        plan = resolve_multinode_plan(args, handshake_port=env_port(self.handshake_port_env))
        if plan is not None and not plan.uses_tcp_transport:
            nccl_port = positive_int(getattr(resolved_server_args(args), "nccl_port", None))
            extra = tuple(
                _sglang_dist_reserved_ports(
                    plan.dist_init_port, nccl_port, include_dp_broadcast=False
                )
            )
        return default_kv_events_config(args, exclude=(*exclude, *extra), skip_multinode=True)

    def engine_endpoints(
        self,
        args: Any,
        knobs: Any,
        facts: Mapping[str, Any],
        *,
        listener_ports: tuple[int | None, ...],
    ) -> tuple[str, str, int]:
        """Resolve multi-node TCP endpoints on the leader when attention DP spans
        hosts, or fall back to the same-host ``ipc://`` wire."""
        plan = resolve_multinode_plan(
            args,
            handshake_port=knobs.handshake_port,
            excluded_ports=listener_ports,
        )
        if plan is not None and plan.uses_tcp_transport:
            tcp_addr = plan.handshake_address
            assert tcp_addr is not None
            self.multinode_handshake_address = tcp_addr
            return tcp_addr, tcp_addr, plan.handshake_port
        self.multinode_handshake_address = None
        extra_excluded: tuple[int, ...] = ()
        if plan is not None:
            nccl_port = positive_int(getattr(resolved_server_args(args), "nccl_port", None))
            extra_excluded = tuple(
                _sglang_dist_reserved_ports(
                    plan.dist_init_port, nccl_port, include_dp_broadcast=False
                )
            )
        return super().engine_endpoints(
            args,
            knobs,
            facts,
            listener_ports=(*listener_ports, *extra_excluded),
        )

    def listener_ports(self, args: Any) -> tuple[int, ...]:
        # The bootstrap servers ``launch`` starts, and the scheduler metrics
        # endpoint it serves once the ranks started (under --enable-metrics)
        # at the sidecar's port.
        metrics = (sidecar_port(args),) if getattr(args, "enable_metrics", False) else ()
        return (*bootstrap_ports(args), *metrics)

    def facts(self, args: Any) -> dict[str, Any]:
        """Share the resolved model config between model facts and the wire dtype label."""
        # Resolve after kv_events_default mutated args (if unsealed) so both
        # advertised facts and warmup_inputs see SGLang's resolved values.
        resolve_server_args(args)
        model_config = _model_config(args)
        return {**model_facts(args, model_config), **server_facts(args, model_config)}

    def tokenizer_dir(self, args: Any) -> str | None:
        return tokenizer_dir_for(args)

    # The language side's encode dispatch (``--language-only``), built for the
    # server and started with the ranks; ``None`` on every other worker.
    encode: Any | None = None

    def server_extras(self, args: Any, tokenizer_dir: str | None) -> dict[str, Any]:
        """A language-side worker's encode dispatch: SGLang's own receiver and
        encoder bootstrap server behind a bridge the Rust server drives per
        request (:mod:`.rust_encode`); nothing for every other worker."""
        from smg_grpc_servicer.sglang.rust_encode import (
            EncodeDispatchBridge,
            dispatches_from_the_frontend,
        )

        processor = os.environ.get("SMG_SGLANG_MM_PROCESSOR", "").strip().lower()
        if processor not in ("", "smg"):
            raise ValueError("SMG_SGLANG_MM_PROCESSOR must be empty or smg")
        if processor:
            if dispatches_from_the_frontend(args):
                raise ValueError(
                    "native media processing cannot be combined with encode disaggregation"
                )
            if not tokenizer_dir:
                raise ValueError("native media processing requires a tokenizer directory")
            try:
                concurrency = int(os.environ.get("SMG_SGLANG_MM_MAX_INFLIGHT", "64"))
            except ValueError as error:
                raise ValueError("SMG_SGLANG_MM_MAX_INFLIGHT must be positive integer") from error
            if concurrency <= 0:
                raise ValueError("SMG_SGLANG_MM_MAX_INFLIGHT must be positive integer")
            from smg_grpc_servicer.sglang.mm_defaults import (
                configure_threads,
                encoder_dtype,
                fetch_options,
            )

            media_fetch = fetch_options()
            dtype = encoder_dtype(
                os.environ.get("SMG_SGLANG_MM_DTYPE"),
                lambda: _model_config(args).dtype,
            )
            configure_threads()
            return {
                "smg_media_processor": {
                    "model_dir": local_metadata_source(str(args.model_path)),
                    "model_id": str(args.model_path),
                    "encoder_dtype": dtype,
                    "source": "env",
                    "max_inflight": concurrency,
                    "engine_item_limits": {
                        modality: int(count)
                        for entry in sglang_item_limits(args).split(",")
                        if entry
                        for modality, count in [entry.split("=", 1)]
                    },
                    **media_fetch,
                }
            }
        if not dispatches_from_the_frontend(args):
            return {}
        self.encode = EncodeDispatchBridge(args)
        logger.info(
            "Encode dispatch for the language-only worker: SGLang's own receiver in this "
            "process, %d encoder URL(s) configured, bootstrap port %s, receiver mode %s "
            "(http encoders take image, video and audio references; grpc takes images only)",
            len(self.encode.encoder_urls),
            getattr(args, "encoder_bootstrap_port", None),
            self.encode.transport_mode,
        )
        return {"encode_dispatcher": self.encode}

    # SGLang's scheduler metrics endpoint (``--enable-metrics``), started with
    # the ranks and closed when the servicer stops; ``None`` without one.
    scheduler_metrics: SchedulerMetricsEndpoint | None = None

    def launch(self, args: Any, handshake_port: int, facts: Mapping[str, Any]) -> Any:
        launch_kwargs: dict[str, Any] = {"handshake_port": handshake_port}
        if self.multinode_handshake_address is not None:
            launch_kwargs["handshake_address"] = self.multinode_handshake_address
        if self.encode is not None:
            launch_kwargs["encode_bridge"] = self.encode
        engine = launch_scheduler_ranks(args, **launch_kwargs)
        # After the ranks: their launch sets the metrics directory.
        self.scheduler_metrics = serve_scheduler_metrics(args)
        return engine

    async def serve(self, args: Any) -> int:
        resolved = resolved_server_args(args)
        is_follower = getattr(resolved, "node_rank", 0) not in (None, 0)
        excluded: tuple[int | None, ...] = (
            ((sidecar_port(args),) if getattr(args, "enable_metrics", False) else ())
            if is_follower
            else (getattr(args, "port", None), *self.listener_ports(args))
        )
        plan = resolve_multinode_plan(
            args,
            handshake_port=env_port(self.handshake_port_env),
            excluded_ports=excluded,
        )
        # Before either path: a follower starts no servicer to refuse it.
        refuse_a_tcp_plan_under_tls(plan)
        if plan is not None and plan.node_rank > 0:
            return await serve_follower(args, plan)
        try:
            return await super().serve(args)
        finally:
            if self.scheduler_metrics is not None:
                self.scheduler_metrics.close()

    # The media request's material, built with the inputs for a
    # language-side worker whose frontend dispatches to the encoders; ``None``
    # on every other worker and where no prompt could be rendered.
    media: Any | None = None

    def warmup_inputs(self, args: Any, facts: Mapping[str, Any]) -> Any:
        """The plan's inputs; on a language-side worker whose frontend
        dispatches to the encoders, with the media request when the model's chat
        template renders an image placeholder (the text ladder never reaches
        the scheduler's media path, whose first use costs a fresh worker
        seconds once)."""
        from smg_grpc_servicer.sglang.rust_encode import dispatches_from_the_frontend

        inputs = warmup_inputs(args, facts, prefill_step=self._prefill_step)
        if inputs is None or not dispatches_from_the_frontend(args):
            return inputs
        self.media = media_warmup(
            self.tokenizer_dir(args),
            trust_remote_code=bool(getattr(args, "trust_remote_code", False)),
        )
        if self.media is None:
            return inputs
        logger.info(
            "Planned warm-up ends its shapes with one image through the encoders (the prompt the "
            "model's chat template renders around it, %d tokens)",
            len(self.media.input_ids),
        )
        return dataclasses.replace(inputs, media_leg=True)

    def warmup_wire(self, target: str) -> Any:
        return warmup_wire(target, media=self.media)


async def serve_rust(server_args: Any) -> int:
    """Serve this process's gRPC contract from Rust: start the Rust server,
    start the scheduler ranks against its handshake, and supervise both
    until a signal or a failure (:class:`SglangLauncher`). Returns the
    process exit code."""
    refuse_epd_disaggregation(server_args)
    return await SglangLauncher().serve(server_args)
