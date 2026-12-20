"""The Python gateway launcher mirrors the Rust CLI's flags, aliases and defaults.

``add_cli_args`` registers the options and ``from_cli_args`` builds ``RouterArgs``.
In a serving command, ``--router-`` options take precedence over backend flags.
``tests/test_cli_parity.py`` checks the option set against the Rust source.
"""

from __future__ import annotations

import argparse
import dataclasses
import functools
import ipaddress
import logging
import os
import re
import sys
from pathlib import Path

from smg.smg_rs import get_available_reasoning_parsers, get_available_tool_call_parsers

logger = logging.getLogger(__name__)


COMMON_POLICY_CHOICES = [
    "random",
    "round_robin",
    "passthrough",
    "cache_aware",
    "power_of_two",
    "least_load",
    "manual",
    "consistent_hashing",
    "prefix_hash",
]

PREFILL_POLICY_CHOICES = [*COMMON_POLICY_CHOICES, "bucket"]
ENCODE_POLICY_CHOICES = ["random", "round_robin", "consistent_hashing"]
# Worker discovery providers --discovery-provider accepts.
DISCOVERY_PROVIDER_CHOICES = ["kubernetes", "file", "slurm", "consul"]
# Keep this list in sync with DOCUMENT_REPLACES in model_gateway/src/cli/mod.rs.
DOCUMENT_REPLACES = (
    "policy",
    "cache_threshold",
    "balance_abs_threshold",
    "balance_rel_threshold",
    "balance_prefix_margin_tokens",
    "balance_uncached_credit",
    "bucket_adjust_interval_secs",
    "balance_token_usage_threshold",
    "overload_token_usage_threshold",
    "worker_overload_protection",
    "worker_overload_waiting_requests",
    "worker_overload_token_usage",
    "worker_overload_shed",
    "overlap_decay",
    "selection_temperature",
    "selection_policy",
    "selection_accounting_ttl_ms",
    "eviction_interval_secs",
    "max_tree_size",
    "block_size",
    "cache_boundaries",
    "cache_index",
    "cache_ttl_secs",
    "max_idle_secs",
    "assignment_mode",
    "prefix_token_count",
    "prefix_hash_load_factor",
    "prefix_hash_balance_abs_threshold",
    "least_load_kv_pressure_weight",
    "least_load_default_throughput",
    "least_load_mean_prefill_tokens",
    "power_of_two_load_metric",
    "routing_key_override",
    "pd_pairing_mode",
    "grouped_dp_sticky",
    "dp_minimum_tokens_scheduler",
    "worker_warmup_secs",
    "worker_warmup_share",
    "worker_warmup_blocks",
    "worker_warmup_thin_ratio",
    "worker_warmup_divert_every",
    "prefill_policy",
    "decode_policy",
    "encode_policy",
)


def _policy_name(policy: str | None) -> str:
    """Name the policy used without a document when the flag is unset."""
    return "cache_aware" if policy is None else policy


def _parse_int_csv(value: str) -> list[int]:
    """Parse a comma-separated integer list (mirrors the CLI value_delimiter)."""
    return [int(item) for item in value.split(",") if item]


def _parse_bool(value: str) -> bool:
    if value not in ("true", "false"):
        raise argparse.ArgumentTypeError("expected true or false")
    return value == "true"


def _non_negative_int(value: str) -> int:
    """argparse type for the unsigned Rust settings; rejects a minus sign here
    rather than in the binding's conversion after parsing."""
    number = int(value)
    if number < 0:
        raise argparse.ArgumentTypeError(f"expected a non-negative integer, got {value!r}")
    return number


def _positive_int(value: str) -> int:
    """argparse type for a count that must be at least 1: refused here, before
    anything starts, rather than by the router's validation once it runs."""
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError(f"expected a positive integer, got {value!r}")
    return number


def _controller_answer_wait_ms(value: str) -> int:
    message = f"expected an integer from 1 to 50 milliseconds, got {value!r}"
    try:
        wait = int(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError(message) from error
    if not 1 <= wait <= 50 or not re.fullmatch(r"\+?[0-9]+", value):
        raise argparse.ArgumentTypeError(message)
    return wait


def _power_of_two_load_metric(value: str) -> str:
    """argparse type for --power-of-two-load-metric: a metric name, or
    resident_tokens:<request_tokens> with a non-negative integer cost, refused
    here rather than by the binding's conversion after parsing."""
    metric = value.strip().lower()
    cost = metric.removeprefix("resident_tokens:")
    if metric in ("expected_wait", "requests", "least_requests") or (
        cost != metric and cost.isdigit()
    ):
        return value
    raise argparse.ArgumentTypeError(
        "expected expected_wait, requests, least_requests or "
        f"resident_tokens:<request_tokens>, got {value!r}"
    )


def _ip_address(value: str) -> str | None:
    """argparse type for a listener address the router validates as an IP address:
    a plain IPv4 or IPv6 literal, surrounding whitespace aside (blank is unset, as
    the router reads it); a hostname, a port or brackets are refused here with the
    reason, as the CLI refuses them before anything binds."""
    address = value.strip()
    if not address:
        return None
    try:
        ip = ipaddress.ip_address(address)
    except ValueError:
        raise argparse.ArgumentTypeError(
            f"expected an IP address such as 10.0.0.7 or fd00::1, got {value!r}"
        ) from None
    if getattr(ip, "scope_id", None):
        # A scoped IPv6 literal (fd00::1%eth0) parses here and not in the
        # router; the two refuse the same.
        raise argparse.ArgumentTypeError(
            f"expected an IP address such as 10.0.0.7 or fd00::1, got {value!r}"
        )
    return address


def _strict_ip_address(value: str) -> str:
    """argparse type for an address the CLI parses as an IP address and nothing
    else: blank and surrounding whitespace are refused here as clap refuses them,
    so an unset variable never falls back to the default without a word."""
    if not value or value != value.strip():
        raise argparse.ArgumentTypeError(
            f"expected an IP address such as 10.0.0.7 or fd00::1, got {value!r}"
        )
    address = _ip_address(value)
    assert address is not None
    return address


@dataclasses.dataclass(frozen=True)
class _SecretSources:
    """The names of the sources one secret can come from, for the refusals.

    A refusal names sources and paths; none carries a value.
    """

    what: str
    flag: str
    env: str
    file_flag: str
    file_env: str
    # The history backend a store URL belongs to; None for a key.
    backend: str | None = None
    # The shape of one entry of a list-valued secret, named in its refusals;
    # a single-valued secret has none.
    entry: str = ""


_API_KEY_SOURCES = _SecretSources(
    "the shared API key", "--api-key", "SMG_API_KEY", "--api-key-file", "SMG_API_KEY_FILE"
)
_TENANT_API_KEYS_SOURCES = _SecretSources(
    "the tenant API keys",
    "--tenant-api-key",
    "SMG_TENANT_API_KEYS",
    "--tenant-api-keys-file",
    "SMG_TENANT_API_KEYS_FILE",
    entry="tenant_id:key",
)
_CONTROL_PLANE_API_KEYS_SOURCES = _SecretSources(
    "the control-plane API keys",
    "--control-plane-api-keys",
    "CONTROL_PLANE_API_KEYS",
    "--control-plane-api-keys-file",
    "CONTROL_PLANE_API_KEYS_FILE",
    entry="id:name:role:key",
)
_POSTGRES_DB_URL_SOURCES = _SecretSources(
    "the PostgreSQL connection URL",
    "--postgres-db-url",
    "SMG_POSTGRES_DB_URL",
    "--postgres-db-url-file",
    "SMG_POSTGRES_DB_URL_FILE",
    backend="postgres",
)
_REDIS_URL_SOURCES = _SecretSources(
    "the Redis connection URL",
    "--redis-url",
    "SMG_REDIS_URL",
    "--redis-url-file",
    "SMG_REDIS_URL_FILE",
    backend="redis",
)


def _prefixed_flag(flag: str, prefix: str) -> str:
    """``flag`` as the parser that adds ``prefix`` spells it."""
    return f"--{prefix.replace('_', '-')}{flag.removeprefix('--')}"


def _given_twice(sources: _SecretSources, prefix: str = "") -> ValueError:
    """The refusal for a value and a file given for one secret: ranking them
    would honour a stale secret in silence."""
    flag, file_flag = (_prefixed_flag(name, prefix) for name in (sources.flag, sources.file_flag))
    return ValueError(
        f"{sources.what} is given twice, by {flag} (or {sources.env}) and by"
        f" {file_flag} (or {sources.file_env}); give one source"
    )


def _value_from_environment(
    args_dict: dict, name: str, *env_names: str, strip: bool = False
) -> None:
    """Sets ``name`` from the first of ``env_names`` that is set, if any; a
    variable set to the empty string counts as set (the value is refused
    where it is validated, as an empty flag value is). With ``strip`` the
    surrounding whitespace is dropped, as it is off a secret file's content:
    a Secret made from a file usually carries the editor's trailing newline,
    and no header could carry such a key."""
    for env_name in env_names:
        value = os.environ.get(env_name)
        if value is not None:
            args_dict[name] = value.strip() if strip else value
            return


def _file_option(
    cli_args_dict: dict, prefix: str, disable_arg_fallback: bool, sources: _SecretSources
) -> str | None:
    """The path of a secret's file: its prefixed flag, else the backend's
    unprefixed one (unless the fallback is disabled), else its variable."""
    name = sources.file_flag.lstrip("-").replace("-", "_")
    value = cli_args_dict.get(f"{prefix}{name}")
    if value is None and not disable_arg_fallback:
        value = cli_args_dict.get(name) or None
    if value is None:
        value = os.environ.get(sources.file_env)
    return value


_PRESENTABLE_KEY_RULE = "nonempty printable ASCII with no surrounding spaces"


def _presentable_key(key: str) -> bool:
    """Whether a client can send the key as ``Authorization: Bearer <key>``:
    a header value is printable ASCII and loses its surrounding spaces, and
    an empty one carries no key."""
    return bool(key) and key.isascii() and key.isprintable() and key == key.strip()


def _require_presentable_key(key: str, flag: str, env: str) -> str:
    if not _presentable_key(key):
        raise ValueError(
            f"the gateway's API key ({flag} or {env}) is not one a client can send as"
            f" 'Authorization: Bearer <key>': {_PRESENTABLE_KEY_RULE}"
        )
    return key


def _read_text(path: str, file_flag: str) -> str:
    try:
        return Path(path).read_text(encoding="utf-8")
    except OSError as e:
        # The path is named; the content never is.
        raise ValueError(f"{file_flag} {path!r}: the file cannot be read: {e}") from None


def _read_secret_file(path: str, file_flag: str) -> str:
    """The one value a secret file holds: its content with the surrounding
    whitespace (a trailing newline) dropped. An empty file, or one with more
    than one line, is refused: a tenant key file or a concatenated pair in
    the place of one value is a mistake, not a value."""
    value = _read_text(path, file_flag).strip()
    if not value:
        raise ValueError(f"{file_flag} {path!r}: the file is empty")
    if len(value.splitlines()) > 1:
        raise ValueError(
            f"{file_flag} {path!r}: the file holds more than one line; it must hold the value alone"
        )
    return value


def _entries_of(text: str, separator: str) -> list[str]:
    entries = (entry.strip() for entry in re.split(separator, text))
    return [entry for entry in entries if entry and not entry.startswith("#")]


def _entries_from_environment(sources: _SecretSources) -> list[str]:
    """The entries of a list-valued secret's environment variable, split at
    ',' and at line ends; a variable set but holding no entry is refused: it
    was meant to close the routes its keys guard."""
    text = os.environ.get(sources.env)
    if text is None:
        return []
    entries = _entries_of(text, r"[,\n]")
    if not entries:
        raise ValueError(
            f"{sources.env} is set but holds no entry; {sources.what} are {sources.entry}"
            " entries separated by ',' or a newline"
        )
    return entries


_ACCESS_LOG_FIELD_NAMES = (
    "client_addr",
    "forwarded_for",
    "user_agent",
    "tenant",
    "key_id",
    "request_bytes",
    "response_bytes",
    "worker",
)


class _ExtendAccessLogFields(argparse.Action):
    """``--access-log-fields client_addr worker`` and the Rust CLI's comma form
    ``--access-log-fields client_addr,worker`` both extend the list, so one
    spelling works in both CLIs; an unknown name is refused naming the known
    ones, as ``choices`` would."""

    def __call__(self, parser, namespace, values, option_string=None):
        names = list(getattr(namespace, self.dest, None) or [])
        for value in values:
            for name in value.split(","):
                name = name.strip()
                if not name:
                    continue
                if name not in _ACCESS_LOG_FIELD_NAMES:
                    raise argparse.ArgumentError(
                        self,
                        f"invalid choice: {name!r} (choose from "
                        f"{', '.join(_ACCESS_LOG_FIELD_NAMES)})",
                    )
                names.append(name)
        setattr(namespace, self.dest, names)


@dataclasses.dataclass
class RouterArgs:
    # Keep the three positional fields first and the keywords in alphabetical order.
    worker_urls: list[str] = dataclasses.field(default_factory=list)
    host: str = "0.0.0.0"
    port: int = 30000
    # The package installs on 3.9 too (its end of life behind it), where the fields stay
    # positional-or-keyword: the order below is a contract on no version.
    if sys.version_info >= (3, 10):  # noqa: UP036
        _: dataclasses.KW_ONLY
    # Optional fields of the access-log record; [] keeps the record's fields as they are
    access_log_fields: list[str] = dataclasses.field(default_factory=list)
    # The admin listener (bind host and port) for the control-plane routes; None = the
    # control plane stays on the data listener
    admin_host: str | None = None
    # Most client connections the admin listener holds open at once (0 = no bound; needs
    # admin_port; a probe on the admin port falls under it like any connection)
    admin_max_connections: int = 0
    admin_port: int | None = None
    api_key: str | None = None
    # The file the shared API key comes from, when a file is its source: the
    # binding reads it and the key reload watches it (a key beside it must be the one it holds)
    api_key_file: str | None = None
    # Routing-key assignment; defaults: random (manual policy), delegate (override)
    assignment_mode: str | None = None
    # None pins no wire: the gateway detects it, as it does for the CLI without --backend
    backend: str | None = None
    balance_abs_threshold: int = 64
    # The spill gate's price of a held prefix, in tokens per request (0: unpriced)
    balance_prefix_margin_tokens: int = 0
    balance_rel_threshold: float = 1.5
    balance_token_usage_threshold: float = 1.0
    # Credit a pick on a holder with the prompt it still has to prefill
    balance_uncached_credit: bool = False
    block_size: int = 16
    bootstrap_port_annotation: str = "sglang.ai/bootstrap-port"
    bucket_adjust_interval_secs: int = 5
    # CA certificates for mTLS to workers (with client_cert_path and client_key_path)
    ca_cert_paths: list[str] = dataclasses.field(default_factory=list)
    # Token positions at which serving engines retain reusable prefix state
    cache_boundaries: list[int] = dataclasses.field(default_factory=list)
    # cache_aware index under-layer: "tree" or "hash"
    cache_index: str = "tree"
    cache_threshold: float = 0.3
    # Seconds a cache-affinity placement stays routable
    cache_ttl_secs: int = 180
    # Circuit breaker configuration (disable_circuit_breaker switches it off)
    cb_failure_threshold: int = 10
    cb_success_threshold: int = 3
    cb_timeout_duration_secs: int = 60
    cb_window_duration_secs: int = 120
    chat_template: str | None = None
    # Check the policy_spec file as a start would, say the result, start nothing
    check_policy_spec: bool = False
    # mTLS for worker communication: the client certificate and key (with ca_cert_paths)
    client_cert_path: str | None = None
    client_key_path: str | None = None
    # Consul discovery (discovery_provider="consul"): Consul's HTTP API address
    # (None = CONSUL_HTTP_ADDR, else 127.0.0.1:8500), the datacenter
    # (None = the agent's own), and the service whose passing instances are the
    # workers. The ACL token and TLS settings come from Consul's environment
    # variables only.
    consul_address: str | None = None
    consul_datacenter: str | None = None
    consul_service: str | None = None
    # API keys for control plane auth (list of tuples: id, name, key, role)
    control_plane_api_keys: list[tuple] = dataclasses.field(default_factory=list)
    # The file the control-plane keys come from, when a file is their source: the
    # binding reads it (keys beside it are refused)
    control_plane_api_keys_file: str | None = None
    control_plane_audit_enabled: bool = False
    cors_allowed_origins: list[str] = dataclasses.field(default_factory=list)
    # Include the routed worker ID in responses.
    debug_headers: bool = False
    decode_dp_aware: bool = True
    decode_engine_count: int | None = None
    decode_expected_workers: int | None = None
    decode_min_ready_percent: int | None = None
    decode_min_ready_workers: int | None = None
    decode_policy: str | None = None  # Specific policy for decode nodes in PD mode
    decode_selector: dict[str, str] = dataclasses.field(default_factory=dict)
    decode_urls: list[str] = dataclasses.field(default_factory=list)
    # Legacy count scoped to ZMQ startup decode endpoints.
    decode_zmq_engine_count: int | None = dataclasses.field(default=None, repr=False)
    disable_circuit_breaker: bool = False
    disable_health_check: bool = False
    # Restore the conditional load-monitor poll gate (default: poll always)
    disable_load_monitoring: bool = False
    disable_pd_admission: bool = False
    disable_retries: bool = False
    # Disable automatic tokenizer loading at startup and worker registration
    disable_tokenizer_autoload: bool = False
    # The selected provider's periodic pass (None = 30s): Kubernetes, file and
    # Consul discovery apply a change as it happens and retry on it, Slurm
    # discovery polls on it; and the file provider's manifest path.
    discovery_check_interval_secs: int | None = None
    discovery_file: str | None = None
    # The worker discovery provider. service_discovery=True is the legacy
    # spelling of discovery_provider="kubernetes"; set one or the other.
    discovery_provider: str | None = None
    # Deprecated global DP-awareness switch, accepted and ignored (warned at start-up)
    dp_aware: bool = False
    # Pick a rank by token load on a grouped HTTP prefill or decode worker.
    dp_minimum_tokens_scheduler: bool = False
    # Seconds a Ready worker is kept in Draining before it leaves the registry,
    # on every removal (a discovery deletion, an unhealthy worker's removal, the
    # API); 0 removes it at once
    drain_settle_secs: int = 5
    enable_igw: bool = False  # Enable IGW (Inference Gateway) mode for multi-model support
    # The mesh server (the mesh_* fields configure it)
    enable_mesh: bool = False
    enable_responses_websocket: bool = False
    enable_rl: bool = False  # Mount the RL control plane under /v1/rl
    # Tracing (otlp_traces_endpoint names the collector)
    enable_trace: bool = False
    # WASM support
    enable_wasm: bool = False
    encode_dp_aware: bool = True
    encode_engine_count: int | None = None
    encode_policy: str | None = None  # Specific policy for encode nodes in EPD mode
    encode_selector: dict[str, str] = dataclasses.field(default_factory=dict)
    encode_urls: list[tuple] = dataclasses.field(
        default_factory=list
    )  # List of (url, bootstrap_port)
    engine_count: int | None = None
    # Poll worker loads for the engine gauges even without a load-aware
    # policy (--engine-metrics)
    engine_metrics: bool = False
    epd_disaggregation: bool = False  # Enable Encode-Prefill-Decode disaggregated mode
    eviction_interval_secs: int = 120
    grand_central: str = "off"
    # Follow the worker list at the controller's gateway listener (HOST:PORT).
    grand_central_address: str | None = None
    grand_central_answer_wait_ms: int = 5
    grand_central_ca_cert_path: str | None = None
    # Pin a routing key's requests to one engine of a grouped data-parallel
    # worker: off (the default) or hash
    grouped_dp_sticky: str = "off"
    # Seconds a request to a gRPC worker may take from its dispatch to its last
    # message; 0 (the default) arms no deadline
    grpc_request_timeout_secs: int = 0
    # HTTP edge: seconds to receive a complete request head
    header_read_timeout_secs: int = 30
    # Health checks (disable_health_check switches them off)
    health_check_endpoint: str = "/health"
    health_check_interval_secs: int = 60
    # Dedicated port for liveness/readiness/health probes (k8s, load balancers, monitors), served from an
    # isolated runtime so probes are not starved by the request runtime.
    # None = dedicated probe listener off (routes stay on the main port).
    health_check_port: int | None = None
    health_check_timeout_secs: int = 5
    health_failure_threshold: int = 3
    health_success_threshold: int = 2
    # History backend: memory, oracle, postgres or redis (the oracle_*, postgres_* and
    # redis_* fields configure the stores)
    history_backend: str = "memory"
    # Bounds of the memory history backend: the most stored conversation items and
    # responses kept (the oldest go first) and how long a record is kept (0 = until
    # a count bound drops it)
    history_memory_max_items: int = 100000
    history_memory_max_responses: int = 10000
    history_memory_retention_secs: int = 86400
    # HTTP edge: seconds a keep-alive connection may sit with no request in flight
    # (0 disables)
    idle_connection_timeout_secs: int = 90
    # Heap profiles of the router process (a jemalloc-profiling build)
    jemalloc_prof_dir: str | None = None
    # Control-plane job queue sizing (worker registration/removal jobs)
    job_queue_capacity: int = 1000
    job_queue_concurrency: int = 200
    # JWT/OIDC configuration for control plane auth
    jwt_audience: str | None = None
    jwt_issuer: str | None = None
    jwt_jwks_uri: str | None = None
    # The JWT claim that carries the role
    jwt_role_claim: str = "roles"
    jwt_role_mapping: dict[str, str] = dataclasses.field(default_factory=dict)
    kv_connector_annotation: str = "smg.ai/kv-connector"
    kv_engine_id_annotation: str = "smg.ai/kv-engine-id"
    least_load_default_throughput: float = 2000.0
    least_load_kv_pressure_weight: float = 0.15
    least_load_mean_prefill_tokens: int = 1024
    load_monitor_interval: int = 10
    # The interval in milliseconds, 100 at the least; set, it is the interval
    # and load_monitor_interval is not read for it
    load_monitor_interval_ms: int | None = None
    log_dir: str | None = None
    log_json: bool = False
    log_level: str | None = None
    # Per-request multimodal timing at INFO; False falls back to SMG_LOG_MM_TIMING
    log_mm_timing: bool = False
    # Most Responses API requests with background: true in flight at once;
    # one beyond answers 429. 0 = background mode off (such requests run in
    # the foreground)
    max_background_responses: int = 1024
    # Most bytes the router may buffer for a request it holds only to keep
    # it retryable; larger eligible requests stream and forfeit router retries.
    # Also bounds transcription audio held for one pre-response resend and for
    # the retries on another worker; 0 disables both kinds of buffering
    max_buffered_request_bytes: int = 1048576
    # Standing-concurrency cap (-1 to disable); permits span the full response
    max_concurrent_requests: int = -1
    # Most client connections the data listener holds open at once (0 = no bound)
    max_connections: int = 0
    max_idle_secs: int = 4 * 3600
    max_payload_size: int = 512 * 1024 * 1024  # 512MB default for large batches
    max_tree_size: int = 2**26
    # MCP server configuration
    mcp_config_path: str | None = None
    mesh_advertise_host: str | None = None
    mesh_host: str = "0.0.0.0"
    mesh_peer_urls: list[str] = dataclasses.field(default_factory=list)
    mesh_port: int = 39527
    mesh_server_name: str | None = None
    # Mesh mTLS: the CA, this node's certificate and key (PEM paths); all three or none.
    mesh_tls_ca_cert: str | None = None
    mesh_tls_cert: str | None = None
    mesh_tls_key: str | None = None
    # Allow media URLs on loopback, link-local or private addresses (an internal
    # media origin); False falls back to SMG_MM_ALLOW_PRIVATE_MEDIA_HOSTS
    mm_allow_private_media_hosts: bool = False
    # Hosts the router fetches client-supplied media URLs from when it processes
    # media itself (every redirect hop included); None allows any host the
    # address policy passes
    mm_allowed_media_domains: list[str] | None = None
    # Initial exponential backoff delay before the first media URL fetch retry,
    # in milliseconds; None uses SMG_MM_FETCH_INITIAL_BACKOFF_MS, then 50
    mm_fetch_initial_backoff_ms: int | None = None
    # Maximum exponential backoff delay between media URL fetch retries, in
    # milliseconds; None uses SMG_MM_FETCH_MAX_BACKOFF_MS, then 5000
    mm_fetch_max_backoff_ms: int | None = None
    # Maximum retries for transient media URL fetch failures (0 disables retries);
    # None uses SMG_MM_FETCH_MAX_RETRIES, then 0
    mm_fetch_max_retries: int | None = None
    # Image/audio download budget in milliseconds; None uses SMG_MM_FETCH_TIMEOUT_MS, then 10000
    mm_fetch_timeout_ms: int | None = None
    # Per-request image-count limit replacing model spec limits; None keeps spec limits
    mm_per_request_image_limit: int | None = None
    # Pixel cache budget (MiB) for router-side preprocessed media; None falls
    # back to SMG_MM_PIXEL_CACHE_MB, then 0 (off)
    mm_pixel_cache_mb: int | None = None
    # Legacy switch for the RDMA pixel lane; False falls back to SMG_MM_PIXEL_RDMA
    mm_pixel_rdma: bool = False
    # Where media for vLLM gRPC workers is fetched and preprocessed:
    # auto | router | worker; None falls back to SMG_MM_PROCESSING, then auto
    mm_processing: str | None = None
    # What the gateway's own media pipeline does when libjpeg-turbo cannot be
    # loaded: prefer (the pure-Rust fallback decoder, behind one warning) |
    # require (start-up fails); None falls back to SMG_MM_TURBOJPEG, then prefer
    mm_turbojpeg: str | None = None
    # Video download budget in milliseconds; None uses SMG_MM_VIDEO_FETCH_TIMEOUT_MS, then 30000
    mm_video_fetch_timeout_ms: int | None = None
    model_aliases: dict[str, str] = dataclasses.field(default_factory=dict)
    model_id_from: str | None = None
    model_path: str | None = None
    multimodal_max_inflight_bytes: int | None = None
    multimodal_shm_min_bytes: int | None = None
    multimodal_tensor_transport: str | None = None
    oracle_connect_descriptor: str | None = None
    oracle_external_auth: bool = False
    # The bound on one Oracle history-store call (pool wait, connect and the
    # operation included), the same key as the Postgres and Redis ones
    oracle_op_timeout_secs: int = 5
    oracle_password: str | None = None
    oracle_pool_max: int = 16
    oracle_pool_min: int = 1
    oracle_pool_timeout_secs: int = 30
    oracle_tns_alias: str | None = None
    oracle_username: str | None = None
    oracle_wallet_path: str | None = None
    otlp_traces_endpoint: str = "localhost:4317"
    overlap_decay: float = 0.0
    overload_token_usage_threshold: float = 1.0
    # Kubernetes Pod label containing the worker's prefill/decode pairing protocol
    pairing_protocol_label: str = "smg.ai/pairing-protocol"
    # Seconds a PD dispatch waits for a slot in the decode engine's running
    # window before shedding; 0 sheds immediately
    pd_admission_wait_secs: int = 30
    pd_disaggregation: bool = False  # Enable PD disaggregated mode
    # Routing policy
    # How strictly a prefill is paired with a decode on their KV transfer
    # protocol: off, lenient or strict
    pd_pairing_mode: str = "lenient"
    policy: str | None = None
    policy_spec: str | None = None
    postgres_db_url: str | None = None
    # The bound on one Postgres history-store call (pool wait, connect and the
    # operation included)
    postgres_op_timeout_secs: int = 5
    postgres_pool_max: int = 16
    power_of_two_load_metric: str = "expected_wait"
    prefill_dp_aware: bool = True
    prefill_engine_count: int | None = None
    prefill_expected_workers: int | None = None
    prefill_max_inflight_requests_per_worker: int = -1
    prefill_min_ready_percent: int | None = None
    prefill_min_ready_workers: int | None = None
    prefill_policy: str | None = None  # Specific policy for prefill nodes in PD mode
    prefill_queue_size: int | None = None
    prefill_queue_timeout_secs: int | None = None
    prefill_selector: dict[str, str] = dataclasses.field(default_factory=dict)
    prefill_urls: list[tuple] = dataclasses.field(
        default_factory=list
    )  # List of (url, bootstrap_port)
    prefix_hash_balance_abs_threshold: int = 10
    prefix_hash_load_factor: float = 1.25
    prefix_token_count: int = 256
    # Print the policy document that the routing settings mean, start nothing
    print_policy_spec: bool = False
    # Priority-aware admission scheduler
    priority_scheduler_config: str | None = None
    priority_scheduler_default_max_class: str = "default"
    priority_scheduler_enabled: bool = False
    priority_scheduler_tenant_metric_top_n: int = 32
    # Prometheus exporter
    prometheus_duration_buckets: list[float] | None = None
    prometheus_host: str | None = None
    prometheus_port: int | None = None
    # Queue size for pending requests when max concurrent limit reached
    queue_size: int = 100
    # Maximum time (in seconds) a request can wait in queue before timing out
    queue_timeout_secs: int = 60
    # Sustained admission rate (requests per second), bursting up to
    # max_concurrent_requests. Unset or 0 = no rate limit
    rate_limit_tokens_per_second: int | None = None
    # Listener IP for the RDMA metadata exchange; None falls back to SMG_RDMA_LISTEN_IP
    rdma_listen_ip: str | None = None
    # Full-TTL override (seconds) for leased RDMA slots; None falls back to SMG_RDMA_SLOT_TTL_S
    rdma_slot_ttl_s: int | None = None
    reasoning_parser: str | None = None
    # The bound on one Redis history-store call (pool wait, connect and the
    # operation included)
    redis_op_timeout_secs: int = 5
    redis_pool_max: int = 16
    redis_retention_days: int = 30
    redis_url: str | None = None
    # None = follow discovery: with a provider, remove only the workers it
    # discovered, which it re-registers; True removes any failed local worker,
    # False none (resolved by the Rust core).
    remove_unhealthy_workers: bool | None = None
    request_id_headers: list[str] | None = None
    # Request timeout in seconds: the read of the body overall, and each
    # request to an HTTP worker, or over a ZMQ worker's link, from its dispatch
    # to its last message (a gRPC worker's bound is grpc_request_timeout_secs)
    request_timeout_secs: int = 1800
    # Require TLS under the peer rules at both ends, and nothing beside it
    require_peer_tls: bool = False
    # Retries (disable_retries switches them off)
    retry_backoff_multiplier: float = 1.5
    retry_initial_backoff_ms: int = 50
    retry_jitter_factor: float = 0.2
    retry_max_backoff_ms: int = 30_000
    retry_max_retries: int = 5
    rl_control_timeout_secs: int = 600  # Timeout for one proxied engine control call
    rl_fanout_concurrency: int = 32  # Max concurrent engine calls in one fan-out
    router_selector: dict[str, str] = dataclasses.field(default_factory=dict)
    # Ordered header names checked for the routing key; first valid wins
    routing_key_headers: list[str] = dataclasses.field(
        default_factory=lambda: ["x-smg-routing-key"]
    )
    routing_key_override: bool = False
    # Threads of the async runtime, at least 1; None = the runtime's default
    runtime_worker_threads: int | None = None
    schema_config: str | None = None
    # Watch the key files and put a rotated file's keys in force without a restart
    secrets_auto_reload: bool = False
    # The optimistic accounting TTL (ms) of the cache-aware selection
    selection_accounting_ttl_ms: int = 0
    # The cache-aware selection policy
    selection_policy: str = "cache-aware-default"
    selection_temperature: float = 0.0
    selector: dict[str, str] = dataclasses.field(default_factory=dict)
    # Server TLS configuration
    server_cert_path: str | None = None
    server_key_path: str | None = None
    # Kubernetes service discovery (the legacy spelling of discovery_provider="kubernetes")
    service_discovery: bool = False
    service_discovery_namespace: str | None = None
    service_discovery_port: int = 80
    # Grace period in seconds to wait for in-flight requests during shutdown
    shutdown_grace_period_secs: int = 180
    shutdown_settle_secs: int | None = None
    # Slurm discovery (discovery_provider="slurm"): the account whose jobs are
    # discovered, the encode and prefill bootstrap port, the job names whose
    # nodes are each worker type, the partition, the port of every node's
    # server, and the user (None = the one the router runs as)
    slurm_account: str | None = None
    slurm_bootstrap_port: int | None = None
    slurm_decode_job_name: list[str] = dataclasses.field(default_factory=list)
    slurm_encode_job_name: list[str] = dataclasses.field(default_factory=list)
    slurm_job_name: list[str] = dataclasses.field(default_factory=list)
    slurm_partition: str | None = None
    slurm_port: int | None = None
    slurm_prefill_job_name: list[str] = dataclasses.field(default_factory=list)
    slurm_user: str | None = None
    # Seconds of upstream silence after which an open SSE stream carries a
    # keep-alive frame; 0 sends none
    sse_keepalive_secs: int = 15
    # Storage-hook request context read from HTTP headers, oriented
    # {header name: context key}, as `--storage-context-headers
    # header=context_key` lists them and as the Rust CLI parses the same
    # entries (the header name is the key, never the value)
    storage_context_headers: dict[str, str] = dataclasses.field(default_factory=dict)
    # Storage hooks (WASM)
    storage_hook_wasm_path: str | None = None
    stream_body_stall_timeout_secs: int = 300
    # Per-tenant data-plane keys as (tenant_id, key) pairs (--tenant-api-key)
    tenant_api_keys: list[tuple] = dataclasses.field(default_factory=list)
    # The file the tenant keys come from, when a file is their source: the
    # binding reads it (keys beside it are refused)
    tenant_api_keys_file: str | None = None
    # The tenant header trust_tenant_header reads
    tenant_header_name: str = "x-smg-tenant-id"
    # Per-tenant token/request rate limiting
    tenant_rate_limit_config: str | None = None
    tenant_rate_limit_enabled: bool = False
    # Opt-in per-tenant token usage Prometheus metrics for HTTP workers
    tenant_token_metrics_enabled: bool = False
    # Peer rules of the HTTPS listener: the file of the certificate serial
    # numbers an inbound client presents one of (None = no allow list)
    tls_client_allow_list_path: str | None = None
    # Inbound mTLS client certificate verification mode ("required" or "optional")
    tls_client_auth: str | None = None
    # CA certificate paths (PEM) for verifying inbound client TLS certificates (mTLS)
    tls_client_ca_paths: list[str] = dataclasses.field(default_factory=list)
    # Peer rules of the HTTPS listener: the file of the certificate serial
    # numbers no inbound client may present (None = no deny list)
    tls_client_deny_list_path: str | None = None
    # Peer rules of the HTTPS listener: the URI names an inbound client's
    # certificate may carry; one name or more puts the listener under the rules
    tls_client_peer_names: list[str] = dataclasses.field(default_factory=list)
    # Tokenizer cache configuration
    tokenizer_cache_enable_l0: bool = False
    tokenizer_cache_enable_l1: bool = False
    tokenizer_cache_l0_max_entries: int = 10000
    # Byte budget of the L0 tokenizer cache (--tokenizer-cache-l0-max-memory)
    tokenizer_cache_l0_max_memory: int = 256 * 1024 * 1024  # 256MB
    tokenizer_cache_l1_max_memory: int = 50 * 1024 * 1024  # 50MB
    tokenizer_path: str | None = None
    tool_call_parser: str | None = None
    trust_remote_code: bool = False
    # Tenant resolution: trust an upstream tenant header (tenant_header_name names it)
    trust_tenant_header: bool = False
    upstream_http2: bool = False
    upstream_pool_idle_timeout_secs: int = 3
    # WebRTC: the UDP bind address (an IP; None = the unspecified address of
    # the host's family)
    webrtc_bind_addr: str | None = None
    # WebRTC: the STUN server (host:port; "none" disables it)
    webrtc_stun_server: str | None = None
    # Peer rules of grpcs:// workers: the file of the certificate serial
    # numbers a worker presents one of (None = no allow list)
    worker_allow_list_path: str | None = None
    # Peer rules of grpcs:// workers: the file of the certificate serial
    # numbers no worker may present (None = no deny list)
    worker_deny_list_path: str | None = None
    # Worker overload protection is on by default; False switches both
    # thresholds off (--disable-worker-overload-protection)
    worker_overload_protection: bool = True
    # Refuse with a 503 when every worker a request could use is overloaded,
    # instead of routing it to the least-loaded one (or, for a cache-aware
    # prefill pool of a prefill/decode pair or a regular request that
    # consistent_hashing places by its routing key, by its policy)
    worker_overload_shed: bool = False
    # Absolute per-worker overload thresholds (token usage, waiting requests), as
    # the Rust CLI defaults them; None switches one signal off
    worker_overload_token_usage: float | None = 0.8
    worker_overload_waiting_requests: int | None = 8
    # Peer rules of grpcs:// workers: the URI names a worker's certificate may
    # carry; one name or more, with the client certificate, its key and the CA
    # certificates, turns on grpcs:// workers
    worker_peer_names: list[str] = dataclasses.field(default_factory=list)
    worker_ports_annotation: str = "smg.ai/worker-ports"
    # Liveness: seconds without any contact from a worker whose KV-event
    # stream pushes load records before it is vetoed as unreachable (0 = off)
    worker_stale_secs: int = 15
    # Liveness: seconds without contact after a transport failure before a
    # worker is vetoed
    worker_stall_secs: int = 2
    worker_startup_check_interval: int = 30
    worker_startup_delay: int = 0
    worker_startup_timeout_secs: int = 1800
    # Warm-up slice for cache-aware routing (see the --worker-warmup-* flags)
    worker_warmup_blocks: int = 1024
    worker_warmup_divert_every: int = 8
    worker_warmup_secs: int = 60
    worker_warmup_share: float = 0.25
    worker_warmup_thin_ratio: float = 0.5
    # Liveness: seconds without progress before a loaded worker is wedged
    worker_wedge_secs: int = 3
    # Legacy count scoped to ZMQ startup endpoints.
    zmq_engine_count: int | None = dataclasses.field(default=None, repr=False)
    # Seconds any one stage of a ZMQ engine's startup handshake may stay silent;
    # it alone covers the engine's init between its HELLO and its READY
    zmq_startup_timeout_secs: int = 3600

    @staticmethod
    def add_cli_args(
        parser: argparse.ArgumentParser,
        use_router_prefix: bool = False,
        exclude_host_port: bool = False,
    ):
        """
        Add router-specific arguments to an argument parser.

        Args:
            parser: The argument parser to add arguments to
            use_router_prefix: If True, prefix all arguments with 'router-' to avoid conflicts
            exclude_host_port: If True, don't add host and port arguments (used when inheriting from server)
        """
        prefix = "router-" if use_router_prefix else ""

        # Repeatable list flags must accumulate across occurrences
        # (action="extend"/"append"), matching the Rust CLI.

        # Create argument groups for organized --help output
        worker_group = parser.add_argument_group(
            "Worker Configuration", "Settings for worker connections and URLs"
        )
        routing_group = parser.add_argument_group(
            "Routing Policy", "Load balancing and routing configuration"
        )
        pd_group = parser.add_argument_group(
            "PD/EPD Disaggregation", "Encode-Prefill-Decode and Prefill-Decode settings"
        )
        k8s_group = parser.add_argument_group(
            "Service Discovery (Kubernetes)", "Kubernetes-based worker discovery"
        )
        file_discovery_group = parser.add_argument_group(
            "Service Discovery (File)", "Workers listed in a JSON manifest"
        )
        slurm_discovery_group = parser.add_argument_group(
            "Service Discovery (Slurm)", "Workers on the nodes of running Slurm jobs"
        )
        consul_discovery_group = parser.add_argument_group(
            "Service Discovery (Consul)",
            "Workers that are the passing instances of a Consul service",
        )
        logging_group = parser.add_argument_group("Logging", "Log output configuration")
        prometheus_group = parser.add_argument_group(
            "Prometheus Metrics", "Metrics export configuration"
        )
        profiling_group = parser.add_argument_group(
            "Profiling", "Heap profiles of the router process"
        )
        request_group = parser.add_argument_group(
            "Request Handling", "Request timeout and ID configuration"
        )
        rate_limit_group = parser.add_argument_group(
            "Rate Limiting", "Concurrent request and queue limits"
        )
        retry_group = parser.add_argument_group(
            "Retry Configuration", "Automatic retry behavior for failed requests"
        )
        cb_group = parser.add_argument_group(
            "Circuit Breaker", "Circuit breaker pattern configuration"
        )
        health_group = parser.add_argument_group(
            "Health Checks", "Worker health monitoring settings"
        )
        tokenizer_group = parser.add_argument_group(
            "Tokenizer", "Tokenizer and chat template configuration"
        )
        parser_group = parser.add_argument_group(
            "Parsers", "Reasoning and tool-call parser settings"
        )
        backend_group = parser.add_argument_group(
            "Backend", "Backend runtime and history storage selection"
        )
        oracle_group = parser.add_argument_group(
            "Oracle Database", "Oracle database backend configuration"
        )
        postgres_group = parser.add_argument_group(
            "PostgreSQL Database", "PostgreSQL database backend configuration"
        )
        redis_group = parser.add_argument_group(
            "Redis Database", "Redis database backend configuration"
        )
        tls_group = parser.add_argument_group(
            "TLS/mTLS Security", "TLS certificates for server and worker communication"
        )
        trace_group = parser.add_argument_group(
            "Tracing (OpenTelemetry)", "Distributed tracing configuration"
        )
        auth_group = parser.add_argument_group(
            "Control Plane Authentication", "API key and JWT/OIDC authentication"
        )
        rl_group = parser.add_argument_group(
            "RL Control Plane", "Worker discovery and engine-route passthrough for RL training"
        )
        dp_auth_group = parser.add_argument_group(
            "Data Plane Authentication", "Per-tenant API keys for the serving path"
        )
        scheduler_group = parser.add_argument_group(
            "Priority Scheduler", "Priority-aware admission scheduler"
        )
        tenant_rate_limit_group = parser.add_argument_group(
            "Tenant Rate Limit", "Per-tenant token and request rate limiting"
        )

        if use_router_prefix:
            parser.add_argument(
                "--router-disable-arg-fallback",
                action="store_true",
                default=False,
                help=(
                    "When set, only use explicitly provided --router-* arguments and do not"
                    " fall back to backend arguments with the same name."
                ),
            )

        # Worker configuration
        if not exclude_host_port:
            worker_group.add_argument(
                "--host",
                type=str,
                default=RouterArgs.host,
                help=(
                    "Host address to bind the router server. Supports IPv4, IPv6 (e.g., ::, ::1),"
                    " or 0.0.0.0 for all interfaces"
                ),
            )
            worker_group.add_argument(
                "--port",
                type=int,
                default=RouterArgs.port,
                help="Port number to bind the router server",
            )

        worker_group.add_argument(
            "--worker-urls",
            type=str,
            nargs="*",
            action="extend",
            default=[],
            help=(
                "List of worker URLs. Supports IPv4 and IPv6 addresses"
                " (use brackets for IPv6, e.g., http://[::1]:8000 http://192.168.1.1:8000)"
            ),
        )
        for role in ("prefill", "decode", "encode"):
            worker_group.add_argument(
                f"--{prefix}{role}-dp-aware",
                type=_parse_bool,
                metavar="{true,false}",
                default=True,
                help=f"Register one worker per routable {role} rank. Set false to route to the whole group.",
            )
        worker_group.add_argument(
            f"--{prefix}upstream-http2",
            action="store_true",
            help=(
                "Speak HTTP/2 to workers via prior knowledge (h2c on cleartext),"
                " multiplexing every request to a worker over one connection."
                " Negotiated per worker at registration: a worker that does not"
                " answer HTTP/2 stays on HTTP/1.1."
            ),
        )
        worker_group.add_argument(
            f"--{prefix}upstream-pool-idle-timeout-secs",
            type=int,
            default=RouterArgs.upstream_pool_idle_timeout_secs,
            help=(
                "Idle timeout in seconds for pooled upstream connections. Must"
                " stay below the backend HTTP server's keep-alive timeout (vLLM"
                " and SGLang default to 5). 0 keeps idle connections forever."
                " While a nonzero value is below the interval the load monitor"
                " polls a worker at (the router's, unless a worker of its group"
                " sets its own), an idle HTTP worker is connected anew for every"
                " load poll; where the server's keep-alive can be raised above"
                " that interval, a value between the two keeps the connection."
                " Defaults to 3."
            ),
        )
        worker_group.add_argument(
            f"--{prefix}health-check-port",
            type=int,
            default=RouterArgs.health_check_port,
            help=(
                "Dedicated port for liveness/readiness/health probes (Kubernetes, load"
                " balancers, uptime monitors)."
                " When set, those routes are also served on this port by an"
                " isolated runtime so probes are not starved by the request"
                " runtime. Unset = dedicated probe listener off (routes remain"
                " available on the main port)."
            ),
        )
        worker_group.add_argument(
            f"--{prefix}admin-port",
            type=int,
            default=RouterArgs.admin_port,
            help=(
                "Port of the admin listener. When set, the control-plane routes (the admin"
                " routes, the worker-registry routes /workers and the RL routes /v1/rl) are"
                " served there, with /health, /liveness and /readiness, and the data listener"
                " (--port) answers 404 for them. Control-plane authentication applies on it as"
                " it does on the data listener; the public /loads stays on the data listener."
                " Each listener needs its own port. Unset = the control plane stays on the data"
                " listener."
            ),
        )
        worker_group.add_argument(
            f"--{prefix}admin-host",
            type=str,
            default=RouterArgs.admin_host,
            help="Bind host of the admin listener (needs --admin-port). Defaults to --host.",
        )
        worker_group.add_argument(
            f"--{prefix}worker-startup-timeout-secs",
            type=int,
            default=RouterArgs.worker_startup_timeout_secs,
            help=(
                "Timeout in seconds for worker startup and registration (default: 1800 / 30 minutes)."
                " Large models can take significant time to load into GPU memory."
            ),
        )
        worker_group.add_argument(
            f"--{prefix}worker-startup-delay",
            type=int,
            default=RouterArgs.worker_startup_delay,
            help="Grace period in seconds before the first worker startup check (default: 0)",
        )
        worker_group.add_argument(
            f"--{prefix}worker-startup-check-interval",
            type=int,
            default=RouterArgs.worker_startup_check_interval,
            help="Interval in seconds between checks for worker startup",
        )

        # Routing policy configuration
        routing_group.add_argument(
            f"--{prefix}policy",
            type=str,
            default=None,
            choices=PREFILL_POLICY_CHOICES,
            help=(
                "Load balancing policy to use. In PD mode, this is used for both prefill and decode"
                " unless overridden. Defaults to cache_aware."
                " A policy document replaces the routing flags, and --policy is refused beside one."
            ),
        )
        routing_group.add_argument(
            f"--{prefix}grand-central",
            # The option's name before #8451, kept as a second spelling.
            f"--{prefix}policy-controller",
            choices=["on", "off"],
            default=RouterArgs.grand_central,
            help=(
                "Choose off for the classic routing policies or on for Grand Central."
                " With on, the routing options keep their meaning through a policy document."
                f" Under a provider backend alone (such as --{prefix}backend openai, without"
                f" --{prefix}enable-igw) the gateway places by no routing policy: on without a"
                " policy document moves nothing there, and the start says so once."
            ),
        )
        routing_group.add_argument(
            f"--{prefix}grand-central-address",
            metavar="HOST:PORT[,...]",
            default=RouterArgs.grand_central_address,
            help=(
                "List the Grand Central controller's gateway listeners in the order to try"
                " them. Separate addresses with commas. The controller supplies the workers."
                " The gateway follows its worker list, and registers, discovers and health-checks"
                " no worker of its own and polls no load. The controller decides a request's"
                " worker on the routes that ask it (crates/grand_central/docs/service.md lists"
                " them). The gateway's own engine places every other request over that list."
                " On those routes it also decides a request when it has no session with the"
                " controller, no answer in time or no target it can send to. A request that"
                " an admission of the policy spec holds waits on a ticket where no answer"
                " comes, and the gateway asks again."
                f" Needs --{prefix}grand-central on and Linux or macOS, and is"
                " refused beside worker URLs, a discovery provider or a mesh."
            ),
        )
        routing_group.add_argument(
            f"--{prefix}grand-central-answer-wait-ms",
            type=_controller_answer_wait_ms,
            metavar="1 to 50",
            default=RouterArgs.grand_central_answer_wait_ms,
            help="Milliseconds to wait for each controller reply. A ticket can extend the wait.",
        )
        routing_group.add_argument(
            f"--{prefix}grand-central-ca-cert-path",
            metavar="PATH",
            default=RouterArgs.grand_central_ca_cert_path,
            help=(
                "Dial that controller under TLS: the PEM file of the root that proves the"
                " controller's certificate. The gateway trusts that root alone for the dial,"
                " holds the certificate to the address's host, and presents no certificate of"
                " its own. With no file the dial is plain. A file that cannot be read, that"
                " holds a block that does not decode, or that holds no certificate, refuses"
                f" the start. Needs --{prefix}grand-central-address."
            ),
        )
        routing_group.add_argument(
            f"--{prefix}policy-spec",
            metavar="FILE",
            default=RouterArgs.policy_spec,
            help=(
                "Run a policy document with Grand Central."
                " The document replaces the routing options. A policy name, a policy's"
                " own setting, the overload settings, the warm-up and"
                f" pairing settings, --{prefix}routing-key-override,"
                f" --{prefix}grouped-dp-sticky and --{prefix}dp-minimum-tokens-scheduler"
                " are each refused beside it by name where not at the default. The"
                " document states its own load limits. The gateway's own Prefill admission"
                f" (--{prefix}prefill-max-inflight-requests-per-worker and its two queue"
                " options) is refused beside it too: the document writes that wait as a"
                " queue, and that cap as a load limit, which is no strict cap on requests"
                " in flight."
            ),
        )
        if not use_router_prefix:
            # The two switches answer and exit, under the Rust CLI's names. The
            # serving command starts engine workers first, so it takes neither.
            routing_group.add_argument(
                "--print-policy-spec",
                action="store_true",
                default=RouterArgs.print_policy_spec,
                help=(
                    "Print the policy document that the routing options mean, then exit."
                    " Nothing is started and no secret is read. Refused beside"
                    " --policy-spec and --check-policy-spec."
                ),
            )
            routing_group.add_argument(
                "--check-policy-spec",
                action="store_true",
                default=RouterArgs.check_policy_spec,
                help=(
                    "Check --policy-spec as startup would. On success, list each profile's"
                    " stages and built-in picker settings. Exit without starting the gateway."
                ),
            )
        routing_group.add_argument(
            f"--{prefix}encode-policy",
            type=str,
            default=None,
            choices=ENCODE_POLICY_CHOICES,
            help=(
                "Specific policy for encode nodes in EPD mode."
                " If not specified, uses consistent_hashing"
            ),
        )
        routing_group.add_argument(
            f"--{prefix}prefill-policy",
            type=str,
            default=None,
            choices=PREFILL_POLICY_CHOICES,
            help=(
                "Specific policy for prefill nodes in PD mode."
                " If not specified, uses the main policy"
            ),
        )
        routing_group.add_argument(
            f"--{prefix}decode-policy",
            type=str,
            default=None,
            choices=COMMON_POLICY_CHOICES,
            help=(
                "Specific policy for decode nodes in PD mode."
                " If not specified, uses the main policy"
            ),
        )
        routing_group.add_argument(
            f"--{prefix}cache-threshold",
            f"--{prefix}cache-match-threshold",
            type=float,
            default=RouterArgs.cache_threshold,
            help=(
                "Minimum matched-prefix share (0.0-1.0) before cache-aware routing"
                " pins a request to a worker already holding that prefix"
            ),
        )
        routing_group.add_argument(
            f"--{prefix}prefix-token-count",
            type=int,
            default=RouterArgs.prefix_token_count,
            help=(
                "Number of prefix tokens hashed by the prefix_hash policy "
                "(untokenized requests hash four times as many characters)"
            ),
        )
        routing_group.add_argument(
            f"--{prefix}prefix-hash-load-factor",
            type=float,
            default=RouterArgs.prefix_hash_load_factor,
            help=(
                "Load factor above which prefix_hash walks the ring (multiple of"
                " average load; finite, at least 1.0)"
            ),
        )
        routing_group.add_argument(
            f"--{prefix}prefix-hash-balance-abs-threshold",
            type=int,
            default=RouterArgs.prefix_hash_balance_abs_threshold,
            help=(
                "Absolute load difference over average a worker must also "
                "exceed before prefix_hash treats it as overloaded"
            ),
        )
        routing_group.add_argument(
            f"--{prefix}least-load-kv-pressure-weight",
            type=float,
            default=RouterArgs.least_load_kv_pressure_weight,
            help="KV-pressure weight (seconds) for the least_load policy",
        )
        routing_group.add_argument(
            f"--{prefix}least-load-default-throughput",
            type=float,
            default=RouterArgs.least_load_default_throughput,
            help=(
                "Throughput (tokens/s) used for least_load decode workers, and"
                " fallback for prefill and regular workers when no candidate in"
                " the pool reports a usable live rate."
                " Shared across roles; separate prefill/decode values require"
                " constructing RouterConfig programmatically in Rust."
            ),
        )
        routing_group.add_argument(
            f"--{prefix}least-load-mean-prefill-tokens",
            type=int,
            default=RouterArgs.least_load_mean_prefill_tokens,
            help=(
                "Mean prefill tokens for least_load's in-flight estimate when a"
                " request's token count is unknown at routing"
            ),
        )
        routing_group.add_argument(
            f"--{prefix}power-of-two-load-metric",
            type=_power_of_two_load_metric,
            default=RouterArgs.power_of_two_load_metric,
            help=(
                "What power_of_two compares: expected_wait, requests, least_requests or"
                " resident_tokens:<request_tokens> (resident context tokens plus that many"
                " per request)"
            ),
        )
        routing_group.add_argument(
            f"--{prefix}pd-pairing-mode",
            type=str,
            choices=["off", "lenient", "strict"],
            default=RouterArgs.pd_pairing_mode,
            help=(
                "How strictly PD placement pairs a prefill with a decode on their KV"
                " transfer protocol. lenient refuses only a known difference in runtime,"
                " transport or KV layout (unknown components and engine versions pair"
                " with anything); strict also refuses unknown components and version"
                " differences; off compares nothing of it, except prepared-input"
                " (sglang_prepared_key) compatibility so managed and unmanaged workers"
                " never mix. On the gRPC wire two known runtimes never pair, in any"
                " mode: its requests are in the runtime's own message type"
            ),
        )
        routing_group.add_argument(
            f"--{prefix}balance-abs-threshold",
            f"--{prefix}spill-abs-threshold",
            type=int,
            default=RouterArgs.balance_abs_threshold,
            help=(
                "Spill gate, absolute part: a matched worker is skipped for the least-loaded one"
                " when its load exceeds the healthy-fleet mean by this many requests AND by the"
                " relative threshold. The margin is this value capped at the larger of the"
                " in-flight count's natural swing at the pool's current mean (two standard"
                " deviations, never under four unless this value is lower) and the held prefix's"
                " price (--balance-prefix-margin-tokens, unpriced by default), so a small pool can"
                " spill at all. With the bucket policy"
                " the pair keeps its own rule: balancing when (max_load - min_load) exceeds this"
                " value and max_load exceeds min_load times the relative threshold."
            ),
        )
        routing_group.add_argument(
            f"--{prefix}balance-rel-threshold",
            f"--{prefix}spill-rel-threshold",
            type=float,
            default=RouterArgs.balance_rel_threshold,
            help=(
                "Spill gate, relative part: a matched worker is skipped when its load exceeds"
                " this multiple of the healthy-fleet mean AND the absolute threshold is also met."
                " Finite, at least 1.0."
            ),
        )
        routing_group.add_argument(
            f"--{prefix}balance-prefix-margin-tokens",
            type=int,
            default=RouterArgs.balance_prefix_margin_tokens,
            help=(
                "Spill gate, price of a held prefix in tokens per request (0, the default,"
                " leaves held prefixes unpriced): a matched worker's absolute margin is at least"
                " the tokens of the request's prefix it holds over this value, rounded up, up to"
                " the absolute threshold. A spill gives the prefix up and the other worker"
                " prefills it again, so a priced deep prefix (a long conversation's follow-up)"
                " keeps its holder through a skew that moves a shallow one. Suits prefill pools"
                " serving long multi-turn sessions, e.g. 1024 (the mean prefill a queued request"
                " is priced at). Trade-offs: a deep holder sheds only past the absolute"
                " threshold; a long prefix many sessions share replicates later; the price counts"
                " the holder's whole match even when the spill target holds part of it; without"
                " KV events the held length is the approximate tree's routing history, not"
                " confirmed engine residency. Decode picks are never priced."
            ),
        )
        routing_group.add_argument(
            f"--{prefix}balance-uncached-credit",
            action="store_true",
            help=(
                "Credit a cache-aware pick on a worker holding the request's prefix with the"
                " prompt it still has to prefill (its token count less the held tokens, never"
                " under the mean prefill nor over the whole prompt) instead of the whole prompt,"
                " in the expected-wait estimate later picks read, so a hit on a long cached"
                " conversation does not steer the next miss away from that worker as if it were"
                " the whole context's work. Misses, spills and decode picks keep the whole"
                " prompt. Off by default."
            ),
        )
        routing_group.add_argument(
            f"--{prefix}balance-token-usage-threshold",
            type=float,
            default=RouterArgs.balance_token_usage_threshold,
            help=(
                "Cache-aware KV-usage SPREAD threshold (0.0-1.0): the hottest minus"
                " coldest backend KV utilization above which cache affinity is"
                " abandoned for expected-wait routing. Catches long-context KV"
                " imbalance that in-flight request counts miss, and is invariant to"
                " gateway replica count. Backend must report token_usage. Finite and"
                " > 0.0; >= 1.0 disables it. Defaults to 1.0 (disabled)."
            ),
        )
        routing_group.add_argument(
            f"--{prefix}overload-token-usage-threshold",
            type=float,
            default=RouterArgs.overload_token_usage_threshold,
            help=(
                "Cache-aware KV-utilization CEILING (0.0-1.0): when the hottest backend"
                " exceeds it, shed load off that engine regardless of spread. A safety"
                " valve for critically-saturated engines, best set high (e.g. 0.9)."
                " Backend must report token_usage. Finite and > 0.0; >= 1.0 disables"
                " it. Defaults to 1.0 (disabled)."
            ),
        )
        routing_group.add_argument(
            f"--{prefix}worker-overload-waiting-requests",
            type=int,
            default=RouterArgs.worker_overload_waiting_requests,
            help=(
                "Queued-request count AT OR ABOVE which a worker is considered"
                " overloaded and left out of routing while another worker is"
                " under the thresholds; when every worker is over them the"
                " request goes to the least-loaded one (see"
                " --worker-overload-shed). Unless --worker-overload-shed is"
                " set, a cache-aware prefill pool of a prefill/decode pair is"
                " not steered by the thresholds: its spill gate balances it;"
                " nor is a regular request that consistent_hashing places by"
                " its routing key, which stays on its ring owner."
                " The signal is the queued (waiting)"
                " request count, summed across DP ranks. Must be >= 1: the"
                " comparison is inclusive, so 0 would veto every worker"
                " unconditionally. Defaults to 8."
            ),
        )
        routing_group.add_argument(
            f"--{prefix}worker-overload-token-usage",
            type=float,
            default=RouterArgs.worker_overload_token_usage,
            help=(
                "KV-cache token usage AT OR ABOVE which a worker is considered"
                " overloaded and left out of routing while another worker is"
                " under the thresholds (see --worker-overload-waiting-requests)."
                " Defaults to 0.8. This signal is mean KV-cache token usage"
                " across DP ranks, the same one"
                " --balance-token-usage-threshold reads, applied as an absolute"
                " per-worker CEILING rather than a fleet-relative spread. Backend"
                " must report token_usage. Must be in (0.0, 1.0]: the comparison is"
                " inclusive, so 0.0 would veto every worker unconditionally."
                " Distinct from --overload-token-usage-threshold, which only"
                " de-ranks the hottest backend within cache-aware affinity; this"
                " flag removes the worker from routing entirely."
            ),
        )
        routing_group.add_argument(
            f"--{prefix}worker-overload-protection",
            action="store_true",
            default=None,
            help=(
                "Worker overload protection is on by default (8 waiting requests,"
                " 0.8 KV usage); this flag keeps it on and is accepted so older"
                " command lines still parse. --disable-worker-overload-protection"
                " switches both thresholds off."
            ),
        )
        routing_group.add_argument(
            f"--{prefix}disable-worker-overload-protection",
            action="store_true",
            default=None,
            help=(
                "Switch worker overload protection off: no worker is left out of"
                " routing for its waiting queue or KV usage (per-worker overload"
                " blocks on a WorkerSpec still apply)."
            ),
        )
        routing_group.add_argument(
            f"--{prefix}worker-overload-shed",
            action="store_true",
            help=(
                "Refuse a request with a 503 (worker_overload_protection_shed,"
                " Retry-After the load poll interval) when every worker it could"
                " use is overloaded, instead of routing it to the least-loaded one"
                " (or, for a cache-aware prefill pool or a regular request that"
                " consistent_hashing places by its routing key, by its policy);"
                " also sheds"
                " a worker that crossed a threshold between selection"
                " and dispatch. Off by default."
            ),
        )
        routing_group.add_argument(
            f"--{prefix}worker-stall-secs",
            type=int,
            default=RouterArgs.worker_stall_secs,
            help=(
                "Seconds without any contact from a worker (a load poll, a health"
                " probe, a KV event, a response) after which a transport failure"
                " excludes it from routing; the first successful contact re-admits"
                " it. Defaults to 2."
            ),
        )
        routing_group.add_argument(
            f"--{prefix}worker-wedge-secs",
            type=int,
            default=RouterArgs.worker_wedge_secs,
            help=(
                "Seconds without a token or a completion from a worker with requests"
                " in flight whose waiting queue grows, or whose in-flight pile grows"
                " or is four deep, after which new requests stop being routed to it"
                " until it makes progress; the bound stretches to the time its"
                " in-flight prompts may still need in prefill, up to 120 seconds."
                " Defaults to 3."
            ),
        )
        routing_group.add_argument(
            f"--{prefix}worker-stale-secs",
            type=int,
            default=RouterArgs.worker_stale_secs,
            help=(
                "Seconds without any contact (a load record, a poll answer, a probe,"
                " a token) from a worker whose KV-event stream pushes load records,"
                " after which it is excluded from routing as unreachable until it is"
                " heard from again; workers that never pushed a record are not"
                " judged by it. Keep it above the load-monitor interval. 0 disables."
                " Defaults to 15."
            ),
        )
        routing_group.add_argument(
            f"--{prefix}worker-warmup-secs",
            type=int,
            default=RouterArgs.worker_warmup_secs,
            help=(
                "Warm-up slice for cache-aware routing: for this many seconds after"
                " a worker becomes routable, until its index has grown by"
                " --worker-warmup-blocks blocks, one cache miss in"
                " 1/--worker-warmup-share is routed to it so it builds a cache"
                " instead of idling. 0 disables. Defaults to 60."
            ),
        )
        routing_group.add_argument(
            f"--{prefix}worker-warmup-share",
            type=float,
            default=RouterArgs.worker_warmup_share,
            help=(
                "Share of cache misses offered to warming workers (a finite value from"
                " 0.0 to 1.0). Defaults to 0.25."
            ),
        )
        routing_group.add_argument(
            f"--{prefix}worker-warmup-blocks",
            type=int,
            default=RouterArgs.worker_warmup_blocks,
            help=(
                "A worker whose index has grown by this many blocks since it became"
                " thin is warm. Defaults to 1024."
            ),
        )
        routing_group.add_argument(
            f"--{prefix}worker-warmup-thin-ratio",
            type=float,
            default=RouterArgs.worker_warmup_thin_ratio,
            help=(
                "A worker whose index holds less than this share of the fleet's"
                " median (or nothing) is thin and receives the warm-up slice until"
                " it has grown by --worker-warmup-blocks, whatever emptied it. A"
                " finite value from 0.0 to 1.0; 0 keeps the age rule alone. Defaults to 0.5."
            ),
        )
        routing_group.add_argument(
            f"--{prefix}worker-warmup-divert-every",
            type=int,
            default=RouterArgs.worker_warmup_divert_every,
            help=(
                "One cache hit in this many is diverted to a thin worker although"
                " another worker holds its prefix (shallow overlaps first, one in"
                " flight per thin worker), so an index emptied by a resync refills"
                " on a workload where every request has a holder. 0 disables."
                " Defaults to 8."
            ),
        )
        routing_group.add_argument(
            f"--{prefix}selection-policy",
            type=str,
            default=RouterArgs.selection_policy,
            help=(
                "The cache-aware worker selection policy. 'cache-aware-default', the"
                " pre-policy decision, is the one policy."
            ),
        )
        routing_group.add_argument(
            f"--{prefix}selection-accounting-ttl-ms",
            type=int,
            default=RouterArgs.selection_accounting_ttl_ms,
            help=(
                "Lifetime in milliseconds of optimistic dispatch bookings for"
                " cache_aware: predicted prefill and prefix placement are charged to"
                " the chosen worker until the engine reports them or the booking"
                " expires. 0 disables; set a little above the engine's KV-event lag."
            ),
        )
        routing_group.add_argument(
            f"--{prefix}overlap-decay",
            type=float,
            default=RouterArgs.overlap_decay,
            help=(
                "Cache-aware anti-hotspot decay: divide each candidate's overlap"
                " score by 1 + overlap_decay * x, where x is the worker's"
                " waiting-prefill backlog (blocks above the candidate minimum) per"
                " request block. Requires backend load reporting. Defaults to 0.0"
                " (disabled)."
            ),
        )
        routing_group.add_argument(
            f"--{prefix}selection-temperature",
            type=float,
            default=RouterArgs.selection_temperature,
            help=(
                "Cache-aware softmax temperature over min-max normalized scores for"
                " event-driven selection. 0.0 is exact argmax; larger values spread"
                " picks across candidates. Defaults to 0.0."
            ),
        )
        routing_group.add_argument(
            f"--{prefix}bucket-adjust-interval-secs",
            type=int,
            default=RouterArgs.bucket_adjust_interval_secs,
            help="Interval in seconds between bucket boundary adjustment operations",
        )
        routing_group.add_argument(
            f"--{prefix}eviction-interval-secs",
            f"--{prefix}eviction-interval",
            type=int,
            default=RouterArgs.eviction_interval_secs,
            help="Interval in seconds between cache eviction operations",
        )
        routing_group.add_argument(
            f"--{prefix}max-tree-size",
            type=int,
            default=RouterArgs.max_tree_size,
            help="Maximum total size of each model's approximation tree for "
            "cache-aware routing, summed over all workers: for requests "
            "routed by text the chars of the nodes each worker stands on plus "
            "1024 for each such node, for requests routed by token ids (gRPC, "
            "and HTTP requests that carry them) the tokens each worker holds, "
            "so a prefix that several workers hold counts once for each of "
            "them; each eviction cycle trims every tree back toward this "
            "bound, and writes take a tree past it until the next cycle",
        )
        routing_group.add_argument(
            f"--{prefix}block-size",
            type=int,
            default=RouterArgs.block_size,
            help="KV cache block size for event-driven cache-aware routing (default: 16)",
        )
        routing_group.add_argument(
            f"--{prefix}cache-boundaries",
            type=_parse_int_csv,
            default=[],
            help=(
                "Comma-separated token positions at which serving engines retain"
                " reusable prefix state; cache-affinity policies hash request"
                " heads at the deepest applicable boundary."
            ),
        )
        routing_group.add_argument(
            f"--{prefix}cache-index",
            type=str,
            choices=["tree", "hash"],
            default=RouterArgs.cache_index,
            help=(
                "Index under-layer for cache_aware: 'tree' (radix prefix trees)"
                " or 'hash' (TTL'd exact-match placement map keyed on request"
                " heads at --cache-boundaries; token-bearing requests only —"
                " untokenized requests stay load-balanced). Defaults to 'tree'."
            ),
        )
        routing_group.add_argument(
            f"--{prefix}cache-ttl-secs",
            type=int,
            default=RouterArgs.cache_ttl_secs,
            help=(
                "Seconds a cache-affinity placement stays routable; should"
                " approximate serving-engine cache retention. Defaults to 180."
            ),
        )
        routing_group.add_argument(
            f"--{prefix}max-idle-secs",
            f"--{prefix}sticky-key-idle-secs",
            type=int,
            default=RouterArgs.max_idle_secs,
            help=(
                "How long an unused sticky routing key stays pinned: keys idle"
                " beyond this many seconds are evicted from the sticky map"
            ),
        )
        routing_group.add_argument(
            f"--{prefix}assignment-mode",
            type=str,
            default=RouterArgs.assignment_mode,
            choices=["random", "min_load", "min_group", "delegate"],
            help=(
                "Mode for assigning new routing keys: random, min_load (fewest"
                " requests), min_group (fewest routing keys), delegate (route via"
                " the underlying policy, then pin). Defaults to random for the"
                " manual policy and delegate for the routing-key override"
            ),
        )
        routing_group.add_argument(
            f"--{prefix}max-payload-size",
            type=int,
            default=RouterArgs.max_payload_size,
            help="Maximum payload size in bytes",
        )
        routing_group.add_argument(
            f"--{prefix}max-buffered-request-bytes",
            type=int,
            default=RouterArgs.max_buffered_request_bytes,
            help=(
                "Most bytes the router may hold for a request it buffers only"
                " to keep it retryable. Requests the router must parse buffer"
                " regardless (bounded by max-payload-size); other eligible"
                " requests buffer up to this many bytes when router retries"
                " are enabled and otherwise stream to the worker verbatim,"
                " forfeiting router-level retries; a streamed request reaches"
                " the worker as the client sent it: JSON validation defers to"
                " the worker, and the provider profile's request normalization"
                " is skipped. This also bounds the transcription audio held"
                " for one resend after a pre-response connection failure and"
                " for the retries that take a failed transcription to another"
                " worker; 0 disables both kinds of buffering"
            ),
        )
        routing_group.add_argument(
            f"--{prefix}disable-pd-admission",
            action="store_true",
            help="Let the decode engine admit PD requests without a gateway limit on its running window.",
        )
        routing_group.add_argument(
            f"--{prefix}pd-admission-wait-secs",
            type=int,
            default=RouterArgs.pd_admission_wait_secs,
            help=(
                "Seconds a prefill/decode dispatch waits for a free slot in"
                " the decode engine's running window before shedding with 503"
                " worker_overload_protection_shed. Keep it well under the"
                " engine's bootstrap deadline. 0 sheds immediately; engines"
                " that report no running window are never gated"
            ),
        )
        routing_group.add_argument(
            f"--{prefix}stream-body-stall-timeout-secs",
            type=int,
            default=RouterArgs.stream_body_stall_timeout_secs,
            help=(
                "Abort a streamed request body once the upstream sender has"
                " waited on the client for this many seconds (408). The clock"
                " pauses while the worker applies backpressure, so a slow"
                " worker read never trips it. Applies only to streamed"
                " request bodies. 0 disables"
            ),
        )
        routing_group.add_argument(
            f"--{prefix}sse-keepalive-secs",
            type=_non_negative_int,
            default=RouterArgs.sse_keepalive_secs,
            help=(
                "Seconds of upstream silence after which an open SSE stream"
                " carries a keep-alive frame (an SSE comment on the"
                " OpenAI-shaped endpoints, the ping event on /v1/messages), so"
                " an idle-timeout proxy does not cut a stream that is waiting"
                " on a long prefill. Nothing is sent while frames flow."
                " 0 sends none"
            ),
        )
        routing_group.add_argument(
            f"--{prefix}dp-aware",
            action="store_true",
            help="Deprecated global DP-awareness switch, accepted and ignored (warned at start-up)",
        )
        routing_group.add_argument(
            f"--{prefix}routing-key-override",
            f"--{prefix}sticky-sessions",
            action="store_true",
            help=(
                "Sticky sessions: route every request of a conversation to the"
                " same worker, on any policy (valid routing-key headers take"
                " priority, falling back to the request-id lineage)"
            ),
        )
        routing_group.add_argument(
            f"--{prefix}routing-key-headers",
            type=str,
            nargs="*",
            action="extend",
            help=(
                "Ordered header names checked for the routing key; the first"
                " header present with a valid value wins"
            ),
        )
        routing_group.add_argument(
            f"--{prefix}grouped-dp-sticky",
            type=str,
            choices=["off", "hash"],
            default=RouterArgs.grouped_dp_sticky,
            help=(
                "Pin requests with a routing key to an engine of a grouped ZMQ worker so a"
                " conversation can reuse its prefix cache. Hash uses the first valid"
                " --routing-key-headers header, or the body rid under --routing-key-override."
                " Off leaves the choice to the connection."
            ),
        )
        routing_group.add_argument(
            f"--{prefix}dp-minimum-tokens-scheduler",
            action="store_true",
            help=(
                "Choose a data-parallel rank from its reported token load when the HTTP"
                " prefill-decode router selects a grouped worker. Selecting a rank worker"
                " already pins the request to that rank."
            ),
        )
        routing_group.add_argument(
            f"--{prefix}enable-igw",
            action="store_true",
            help="Enable IGW (Inference-Gateway) mode for multi-model support",
        )
        rl_group.add_argument(
            f"--{prefix}enable-rl",
            action="store_true",
            help="Mount the RL control plane under /v1/rl (discovery, passthrough, fan-out)",
        )
        rl_group.add_argument(
            f"--{prefix}rl-control-timeout-secs",
            type=int,
            default=RouterArgs.rl_control_timeout_secs,
            help="Total timeout for one proxied engine control call (default: 600)",
        )
        rl_group.add_argument(
            f"--{prefix}rl-fanout-concurrency",
            type=int,
            default=RouterArgs.rl_fanout_concurrency,
            help="Maximum concurrent engine calls in one fan-out (default: 32)",
        )

        # PD/EPD-specific arguments
        pd_group.add_argument(
            f"--{prefix}pd-disaggregation",
            action="store_true",
            help="Enable PD (Prefill-Decode) disaggregated mode",
        )
        pd_group.add_argument(
            f"--{prefix}epd-disaggregation",
            action="store_true",
            help="Enable EPD (Encode-Prefill-Decode) disaggregated mode",
        )
        pd_group.add_argument(
            f"--{prefix}encode",
            nargs="+",
            action="append",
            help="Encode server URL and optional bootstrap port. Can be specified multiple times. "
            "Format: --encode URL [BOOTSTRAP_PORT]. "
            "BOOTSTRAP_PORT can be a port number, 'none', or omitted (defaults to none).",
        )
        pd_group.add_argument(
            f"--{prefix}prefill",
            nargs="+",
            action="append",
            help="Prefill server URL and optional bootstrap port. Can be specified multiple times. "
            "Format: --prefill URL [BOOTSTRAP_PORT]. "
            "BOOTSTRAP_PORT can be a port number, 'none', or omitted (defaults to none).",
        )
        pd_group.add_argument(
            f"--{prefix}decode",
            nargs=1,
            action="append",
            metavar=("URL",),
            help="Decode server URL. Can be specified multiple times.",
        )
        pd_group.add_argument(
            f"--{prefix}prefill-max-inflight-requests-per-worker",
            type=int,
            default=RouterArgs.prefill_max_inflight_requests_per_worker,
            help=(
                "Maximum in-flight Prefill requests per worker in PD or EPD mode."
                " A non-positive value disables the limit (default: -1)."
                f" Refused beside --{prefix}policy-spec, as the two Prefill queue options are:"
                " a policy spec writes the cap as a load limit of its `prefill` role, and"
                " holds the wait in a queue of that admission's scheduler."
                " That load limit is not a strict cap on requests in flight: where the cap"
                f" must be strict, keep this option and state no --{prefix}policy-spec."
            ),
        )
        pd_group.add_argument(
            f"--{prefix}prefill-queue-size",
            type=int,
            default=RouterArgs.prefill_queue_size,
            help=(
                "Maximum number of requests waiting for Prefill admission."
                " Defaults to 100 when Prefill admission is enabled; 0 disables waiting."
                f" Refused beside --{prefix}policy-spec."
            ),
        )
        pd_group.add_argument(
            f"--{prefix}prefill-queue-timeout-secs",
            type=int,
            default=RouterArgs.prefill_queue_timeout_secs,
            help=(
                "Maximum time in seconds a request may wait for Prefill admission."
                " Defaults to 60 when Prefill admission is enabled."
                f" Refused beside --{prefix}policy-spec."
            ),
        )
        parser.add_argument(
            f"--{prefix}job-queue-capacity",
            type=int,
            default=RouterArgs.job_queue_capacity,
            help=(
                "Max pending control-plane jobs (worker add/remove, tokenizer, MCP, WASM)."
                " Size to fleet scale so a service-discovery reconcile pass can enqueue"
                " every worker without blocking (default: 1000)"
            ),
        )
        parser.add_argument(
            f"--{prefix}job-queue-concurrency",
            type=int,
            default=RouterArgs.job_queue_concurrency,
            help="Max control-plane jobs dispatched concurrently (default: 200)",
        )

        # Load monitoring
        parser.add_argument(
            f"--{prefix}load-monitor-interval",
            type=int,
            default=RouterArgs.load_monitor_interval,
            help="Interval in seconds between load monitor checks for PowerOfTwo routing (default: 10)",
        )
        parser.add_argument(
            f"--{prefix}load-monitor-interval-ms",
            type=int,
            default=RouterArgs.load_monitor_interval_ms,
            help=(
                "Interval in milliseconds between load monitor checks, 100 at the least."
                " When set it is the interval, and --load-monitor-interval is not read for it"
                " (default: unset)"
            ),
        )
        parser.add_argument(
            f"--{prefix}disable-load-monitoring",
            action="store_true",
            help=(
                "Only poll worker loads when a load-aware routing policy,"
                " --engine-metrics, or worker overload protection needs the"
                " data. By default every worker group is polled from"
                " registration onward; this restores the old conditional gate"
                " (a load-aware policy is always fed regardless)."
            ),
        )
        parser.add_argument(
            f"--{prefix}engine-metrics",
            action="store_true",
            help=(
                "Force load polling for the engine Prometheus gauges even without a"
                " load-aware routing policy. Routing-owned polls are always re-exported."
                " A worker whose KV-event stream pushes its load feeds the gauges from"
                " those records and is not polled while they flow (polling is the fallback)."
            ),
        )

        # Multimodal tensor transport
        parser.add_argument(
            f"--{prefix}multimodal-tensor-transport",
            type=str,
            choices=["inline", "shm", "auto", "rdma"],
            default=RouterArgs.multimodal_tensor_transport,
            help="Multimodal tensor transport: inline (default), shm, auto, or rdma "
            f"(NIXL lane; needs mm-rdma build and --{prefix}rdma-listen-ip)",
        )
        parser.add_argument(
            f"--{prefix}multimodal-shm-min-bytes",
            type=int,
            default=RouterArgs.multimodal_shm_min_bytes,
            help="Minimum multimodal tensor size (bytes) before the SHM transport is used",
        )
        parser.add_argument(
            f"--{prefix}multimodal-max-inflight-bytes",
            type=int,
            default=RouterArgs.multimodal_max_inflight_bytes,
            help=(
                "Most bytes of preprocessed media held in flight for engines at"
                " once; a request that fits waits briefly for room, then gets"
                " 429, and one larger than the whole budget gets 413 straight"
                " away. A waiting request still holds its media, so size memory"
                " for about twice this value. Counted in whole KiB: a value under 1024 (one"
                " 1 KiB unit, zero included) is refused, not read as unset"
            ),
        )
        parser.add_argument(
            f"--{prefix}mm-per-request-image-limit",
            type=int,
            default=RouterArgs.mm_per_request_image_limit,
            help=(
                "Per-request image-count limit applied to every model, replacing the"
                " model spec's built-in limit (e.g. to match the engine's"
                " --limit-mm-per-prompt). Must be >= 1; unset keeps spec limits."
            ),
        )
        parser.add_argument(
            f"--{prefix}mm-processing",
            type=str.lower,
            choices=["auto", "router", "worker"],
            default=RouterArgs.mm_processing,
            help=(
                "Where media for vLLM gRPC workers is fetched and preprocessed: auto"
                " (worker when the model spec and the worker both allow it, else"
                " router), router (always the gateway), worker (the engine, except"
                " that a request whose items carry per-item hints"
                " (max_long_side_pixel, fps, detail) is preprocessed by the gateway,"
                " which applies them, unless every media-processing worker of the"
                " model applies the required hints itself (mm_item_hints /"
                " mm_item_detail) and the request carries no audio and is not pinned"
                " to SGLang (a LoRA adapter, scoring); models without worker"
                " expansion are rejected unless"
                " every media-processing worker runs the gateway's own pipeline,"
                " mm_processor=smg)."
                " Falls back to SMG_MM_PROCESSING, then auto"
            ),
        )
        parser.add_argument(
            f"--{prefix}mm-pixel-cache-mb",
            type=_non_negative_int,
            default=RouterArgs.mm_pixel_cache_mb,
            help=(
                "Pixel cache budget in MiB for router-side preprocessed media; 0 keeps"
                " the cache off. Falls back to SMG_MM_PIXEL_CACHE_MB"
            ),
        )
        parser.add_argument(
            f"--{prefix}mm-pixel-rdma",
            action="store_true",
            default=RouterArgs.mm_pixel_rdma,
            help=(
                "Serve cached pixels over RDMA instead of inline bytes (the legacy"
                f" switch; --{prefix}multimodal-tensor-transport rdma is the first-class one)."
                " Falls back to SMG_MM_PIXEL_RDMA"
            ),
        )
        parser.add_argument(
            f"--{prefix}mm-allowed-media-domains",
            type=lambda value: [host.strip() for host in value.split(",") if host.strip()],
            default=RouterArgs.mm_allowed_media_domains,
            help=(
                "Hosts the router fetches client-supplied media URLs from when it"
                " processes media itself, comma-separated; a redirect to any other"
                " host is refused. Unset allows any host the address policy passes"
            ),
        )
        parser.add_argument(
            f"--{prefix}mm-allow-private-media-hosts",
            action="store_true",
            default=RouterArgs.mm_allow_private_media_hosts,
            help=(
                "Allow client-supplied media URLs that name or resolve to a loopback,"
                " link-local or private address (an internal media origin); by default"
                " such URLs are refused. Falls back to SMG_MM_ALLOW_PRIVATE_MEDIA_HOSTS"
            ),
        )
        parser.add_argument(
            f"--{prefix}mm-fetch-timeout-ms",
            type=_positive_int,
            default=RouterArgs.mm_fetch_timeout_ms,
            help=(
                "Image/audio download timeout in milliseconds; positive. "
                "Falls back to SMG_MM_FETCH_TIMEOUT_MS, then 10000."
            ),
        )
        parser.add_argument(
            f"--{prefix}mm-video-fetch-timeout-ms",
            type=_positive_int,
            default=RouterArgs.mm_video_fetch_timeout_ms,
            help=(
                "Video download timeout in milliseconds; positive. "
                "Falls back to SMG_MM_VIDEO_FETCH_TIMEOUT_MS, then 30000."
            ),
        )
        parser.add_argument(
            f"--{prefix}mm-fetch-max-retries",
            type=_non_negative_int,
            default=RouterArgs.mm_fetch_max_retries,
            help=(
                "Maximum retries for transient media URL fetch failures (0 disables retries). "
                "Falls back to SMG_MM_FETCH_MAX_RETRIES, then 0."
            ),
        )
        parser.add_argument(
            f"--{prefix}mm-fetch-initial-backoff-ms",
            type=_positive_int,
            default=RouterArgs.mm_fetch_initial_backoff_ms,
            help=(
                "Initial exponential backoff delay before the first media URL fetch retry, "
                "in milliseconds; positive. Falls back to SMG_MM_FETCH_INITIAL_BACKOFF_MS, "
                "then 50."
            ),
        )
        parser.add_argument(
            f"--{prefix}mm-fetch-max-backoff-ms",
            type=_positive_int,
            default=RouterArgs.mm_fetch_max_backoff_ms,
            help=(
                "Maximum exponential backoff delay between media URL fetch retries, in "
                "milliseconds; positive and >= initial backoff. Falls back to "
                "SMG_MM_FETCH_MAX_BACKOFF_MS, then 5000."
            ),
        )
        parser.add_argument(
            f"--{prefix}mm-turbojpeg",
            type=str.lower,
            choices=["prefer", "require"],
            default=RouterArgs.mm_turbojpeg,
            help=(
                "What the gateway's own media pipeline does when libjpeg-turbo"
                " (libturbojpeg.so.0) cannot be loaded: prefer (default) decodes JPEGs"
                " with the pure-Rust decoder, whose pixels differ from the reference"
                " decoder's by a few levels, warns once and sets the gauge"
                " smg_mm_turbojpeg_available to 0; require stops start-up instead."
                " Falls back to SMG_MM_TURBOJPEG"
            ),
        )
        parser.add_argument(
            f"--{prefix}rdma-listen-ip",
            type=_ip_address,
            default=RouterArgs.rdma_listen_ip,
            help=(
                "Listener IP for the RDMA pixel lane's metadata exchange, a plain IPv4 or"
                " IPv6 address (no hostname, port or brackets); without one the lane stays"
                " on the inline path. Falls back to SMG_RDMA_LISTEN_IP"
            ),
        )
        parser.add_argument(
            f"--{prefix}rdma-slot-ttl-s",
            type=_non_negative_int,
            default=RouterArgs.rdma_slot_ttl_s,
            help=(
                "Seconds a leased RDMA pixel slot lives without a free notification"
                " (at least 1); must exceed the worker's hold or it is ignored. Falls back to"
                " SMG_RDMA_SLOT_TTL_S"
            ),
        )
        parser.add_argument(
            f"--{prefix}log-mm-timing",
            action="store_true",
            default=RouterArgs.log_mm_timing,
            help="Emit per-request multimodal timing at INFO. Falls back to SMG_LOG_MM_TIMING",
        )

        # Logging configuration
        logging_group.add_argument(
            f"--{prefix}log-dir",
            type=str,
            default=None,
            help=(
                "Directory for the log files, created at start-up when missing (under a"
                " writable directory); an existing path must be a writable directory. If not"
                " specified, logs are only output to console."
            ),
        )
        logging_group.add_argument(
            f"--{prefix}log-level",
            type=str,
            default="info",
            choices=["debug", "info", "warn", "error"],
            help="Set the logging level. If not specified, defaults to INFO.",
        )
        logging_group.add_argument(
            f"--{prefix}log-json",
            action="store_true",
            default=RouterArgs.log_json,
            help="Output logs in JSON format",
        )
        logging_group.add_argument(
            f"--{prefix}access-log-fields",
            type=str,
            nargs="*",
            action=_ExtendAccessLogFields,
            default=[],
            metavar="{" + ",".join(_ACCESS_LOG_FIELD_NAMES) + "}",
            help=(
                "Optional fields of the access-log record, each written once it is listed,"
                " space- or comma-separated (e.g. client_addr worker response_bytes, or"
                " client_addr,worker as the Rust CLI takes it). Without this flag the record"
                " keeps the fields it has always had."
            ),
        )
        logging_group.add_argument(
            f"--{prefix}debug-headers",
            action="store_true",
            default=RouterArgs.debug_headers,
            help=(
                "Include the routed worker address in x-smg-routed-worker-id. "
                "Use --access-log-fields worker to record it in the access log."
            ),
        )

        # Service discovery configuration
        discovery_selection = k8s_group.add_mutually_exclusive_group()
        discovery_selection.add_argument(
            f"--{prefix}service-discovery",
            action="store_true",
            help=(
                "Enable Kubernetes service discovery (the legacy spelling of"
                " --discovery-provider kubernetes)"
            ),
        )
        discovery_selection.add_argument(
            f"--{prefix}discovery-provider",
            type=str,
            choices=DISCOVERY_PROVIDER_CHOICES,
            default=None,
            help="Worker discovery provider. Give this or --service-discovery, not both",
        )
        file_discovery_group.add_argument(
            f"--{prefix}discovery-file",
            type=str,
            default=None,
            help=(
                "JSON manifest listing the workers, for --discovery-provider file."
                " It may be created after startup"
            ),
        )
        file_discovery_group.add_argument(
            f"--{prefix}discovery-check-interval-secs",
            type=int,
            default=None,
            help=(
                "Seconds between periodic discovery passes. Kubernetes, file and"
                " Consul discovery apply a change as it happens and use the pass to"
                " retry and to catch what went unreported; Slurm discovery polls at"
                " this interval (default: 30)"
            ),
        )
        for role, workers in [
            ("", "regular"),
            ("encode-", "encode"),
            ("prefill-", "prefill"),
            ("decode-", "decode"),
        ]:
            slurm_discovery_group.add_argument(
                f"--{prefix}slurm-{role}job-name",
                type=str,
                action="append",
                default=None,
                help=(
                    f"Slurm job name whose nodes are {workers} workers, for"
                    " --discovery-provider slurm. Can be specified multiple times"
                ),
            )
        slurm_discovery_group.add_argument(
            f"--{prefix}slurm-port",
            type=int,
            default=None,
            help=(
                "Port of the inference server on every node of a discovered job"
                " (required with --discovery-provider slurm)"
            ),
        )
        slurm_discovery_group.add_argument(
            f"--{prefix}slurm-bootstrap-port",
            type=int,
            default=None,
            help="Bootstrap port of the Slurm-discovered encode and prefill workers",
        )
        slurm_discovery_group.add_argument(
            f"--{prefix}slurm-user",
            type=str,
            default=None,
            help=(
                "Discover this Slurm user's jobs, by name or uid"
                " (default: the user the router runs as)"
            ),
        )
        slurm_discovery_group.add_argument(
            f"--{prefix}slurm-account",
            type=str,
            default=None,
            help="Discover only jobs charged to this Slurm account",
        )
        slurm_discovery_group.add_argument(
            f"--{prefix}slurm-partition",
            type=str,
            default=None,
            help="Discover only jobs in this Slurm partition",
        )
        consul_discovery_group.add_argument(
            f"--{prefix}consul-service",
            type=str,
            default=None,
            help=(
                "Consul service whose instances with passing health checks are the"
                " workers (required with --discovery-provider consul). Each"
                " instance's smg_* service metadata configures its worker"
            ),
        )
        consul_discovery_group.add_argument(
            f"--{prefix}consul-address",
            type=str,
            default=None,
            help=(
                "Consul's HTTP API address (default: CONSUL_HTTP_ADDR, else"
                " 127.0.0.1:8500; HTTPS for one with no scheme when CONSUL_HTTP_SSL is"
                " true). The ACL token and TLS settings come from"
                " Consul's environment variables: CONSUL_HTTP_TOKEN or"
                " CONSUL_HTTP_TOKEN_FILE, CONSUL_CACERT, CONSUL_CLIENT_CERT and"
                " CONSUL_CLIENT_KEY"
            ),
        )
        consul_discovery_group.add_argument(
            f"--{prefix}consul-datacenter",
            type=str,
            default=None,
            help="Consul datacenter to read (default: the Consul agent's own)",
        )
        k8s_group.add_argument(
            f"--{prefix}selector",
            type=str,
            nargs="+",
            action="extend",
            default=None,
            help="Label selector for Kubernetes service discovery (format: key1=value1 key2=value2)",
        )
        k8s_group.add_argument(
            f"--{prefix}service-discovery-port",
            type=int,
            default=RouterArgs.service_discovery_port,
            help="Port to use for discovered worker pods",
        )
        k8s_group.add_argument(
            f"--{prefix}service-discovery-namespace",
            type=str,
            help=(
                "Kubernetes namespace to watch for pods. If not provided, watches all namespaces"
                " (requires cluster-wide permissions)"
            ),
        )
        k8s_group.add_argument(
            f"--{prefix}kv-connector-annotation",
            type=str,
            default=RouterArgs.kv_connector_annotation,
            help="vLLM KV connector Pod annotation (default: smg.ai/kv-connector)",
        )
        k8s_group.add_argument(
            f"--{prefix}kv-engine-id-annotation",
            type=str,
            default=RouterArgs.kv_engine_id_annotation,
            help="Per-worker KV engine ID Pod annotation (default: smg.ai/kv-engine-id)",
        )
        k8s_group.add_argument(
            f"--{prefix}pairing-protocol-label",
            type=str,
            default=RouterArgs.pairing_protocol_label,
            help=(
                "Pod label containing the worker's prefill/decode pairing protocol: a prefill"
                " and a decode pair only when their protocols are equal"
                " (default: smg.ai/pairing-protocol)"
            ),
        )
        k8s_group.add_argument(
            f"--{prefix}encode-selector",
            type=str,
            nargs="+",
            action="extend",
            default=None,
            help=(
                "Label selector for encode server pods in EPD mode"
                " (format: key1=value1 key2=value2)"
            ),
        )
        k8s_group.add_argument(
            f"--{prefix}prefill-selector",
            type=str,
            nargs="+",
            action="extend",
            default=None,
            help=(
                "Label selector for prefill server pods in PD mode"
                " (format: key1=value1 key2=value2)"
            ),
        )
        k8s_group.add_argument(
            f"--{prefix}decode-selector",
            type=str,
            nargs="+",
            action="extend",
            default=None,
            help=(
                "Label selector for decode server pods in PD mode (format: key1=value1 key2=value2)"
            ),
        )
        k8s_group.add_argument(
            f"--{prefix}router-selector",
            type=str,
            nargs="+",
            action="extend",
            default=None,
            help=(
                "Label selector for router pod discovery in HA mesh mode and, with Kubernetes"
                " discovery, for the count of gateways that divides an admission of `share: auto`"
                " (format: key1=value1 key2=value2)"
            ),
        )
        k8s_group.add_argument(
            f"--{prefix}model-id-from",
            type=str,
            default=None,
            help=(
                "Override each worker's model ID from pod metadata."
                " Accepted values: 'namespace', 'label:<key>', 'annotation:<key>'."
                " The backend-discovered model name becomes an alias."
            ),
        )
        k8s_group.add_argument(
            f"--{prefix}model-alias",
            type=str,
            action="append",
            default=[],
            help=(
                "Accept an extra client-facing model name for a served model."
                " Format: <alias>=<canonical>. Repeat for multiple aliases."
                " Matching is case-sensitive. A vendor-named alias (kimi-*,"
                " minimax-*, ...) also gives the served model that vendor's"
                " contract profile under both names. An alias that is the name"
                " of a checkpoint Symphony lists gives the served model that"
                " checkpoint's table where the served name has no format and no parser name is"
                " set for the model; of several such aliases the first in"
                " sorted order gives its table."
            ),
        )
        # Prometheus configuration
        prometheus_group.add_argument(
            f"--{prefix}prometheus-port",
            type=int,
            default=29000,
            help="Port to expose Prometheus metrics (at least 1; default: 29000)",
        )
        prometheus_group.add_argument(
            f"--{prefix}prometheus-host",
            type=str,
            default=None,
            help=(
                "Host address to bind the Prometheus metrics server. Supports IPv4, IPv6"
                " (e.g., ::, ::1), or 0.0.0.0 for all interfaces. Default: the unspecified"
                " address of --host's family (:: for an IPv6 host, 0.0.0.0 otherwise)"
            ),
        )
        prometheus_group.add_argument(
            f"--{prefix}prometheus-duration-buckets",
            type=float,
            nargs="+",
            action="extend",
            help="Buckets for Prometheus duration metrics",
        )
        prometheus_group.add_argument(
            f"--{prefix}tenant-token-metrics-enabled",
            action="store_true",
            default=False,
            help=(
                "Report worker-reported token usage by authenticated tenant on regular"
                " HTTP workers (smg_tenant_tokens_total and"
                " smg_tenant_token_usage_outcomes_total). Only configured"
                " tenant_api_keys tenants are labelled."
            ),
        )
        profiling_group.add_argument(
            f"--{prefix}jemalloc-prof-dir",
            type=str,
            default=None,
            help=(
                "Directory where POST /heap_profile (an admin route) writes a jemalloc heap"
                " profile of the router. Needs a build with the jemalloc-profiling feature,"
                " started with _RJEM_MALLOC_CONF=prof:true,prof_active:true; unset, the route"
                " answers 404"
            ),
        )

        # Request handling configuration
        request_group.add_argument(
            f"--{prefix}request-id-headers",
            type=str,
            nargs="*",
            action="extend",
            help=(
                "Custom HTTP headers to check for request IDs (e.g., x-request-id x-trace-id)."
                " If not specified, uses common defaults. The first header present is honoured"
                " when its value is 1 to 128 visible-ASCII characters; otherwise a fresh id is"
                " generated."
            ),
        )
        request_group.add_argument(
            f"--{prefix}storage-context-headers",
            type=str,
            nargs="*",
            action="extend",
            default=[],
            help=(
                "Map HTTP headers into storage hook request context using HEADER=CONTEXT_KEY "
                "entries, for example x-tenant-id=tenant_id"
            ),
        )
        request_group.add_argument(
            f"--{prefix}request-timeout-secs",
            type=int,
            default=RouterArgs.request_timeout_secs,
            help=(
                "Request timeout in seconds: the read of the body overall, and "
                "each attempt at an HTTP worker from its dispatch to its last "
                "message (504 call_upstream_timeout past it, the request's "
                "answer; a worker's own pool timeout_secs takes this value's "
                "place, on an HTTP worker and on a ZMQ worker's link, whose "
                "streams carry the same bound). A request to a gRPC worker is "
                "bounded by --grpc-request-timeout-secs instead"
            ),
        )
        request_group.add_argument(
            f"--{prefix}grpc-request-timeout-secs",
            type=int,
            default=RouterArgs.grpc_request_timeout_secs,
            help=(
                "Seconds a request to a gRPC worker may take from its dispatch "
                "to its last message (504 call_upstream_timeout past it, the "
                "request's answer; the call to the worker is dropped, which "
                "cancels the request on the worker). 0 arms no deadline (the "
                "default): the bound is opt-in"
            ),
        )
        request_group.add_argument(
            f"--{prefix}shutdown-settle-secs",
            type=int,
            default=RouterArgs.shutdown_settle_secs,
            help="Keep accepting connections after readiness fails; defaults to 5 seconds "
            "and is capped at half the shutdown grace period",
        )
        request_group.add_argument(
            f"--{prefix}shutdown-grace-period-secs",
            type=int,
            default=RouterArgs.shutdown_grace_period_secs,
            help="Grace period in seconds to wait for in-flight requests during shutdown",
        )
        request_group.add_argument(
            f"--{prefix}header-read-timeout-secs",
            type=int,
            default=RouterArgs.header_read_timeout_secs,
            help=(
                "Close a connection that has not sent a complete request head"
                " within this many seconds of being accepted (and a keep-alive"
                " connection whose next request head stalls for this long after"
                " its first byte). 0 disables"
            ),
        )
        request_group.add_argument(
            f"--{prefix}idle-connection-timeout-secs",
            type=int,
            default=RouterArgs.idle_connection_timeout_secs,
            help=(
                "Close a keep-alive connection that has had no request in flight"
                " for this many seconds; an open streaming response counts as in"
                " flight. The bound starts with the connection's first request (a"
                " connection that never sends one is bounded by"
                " --header-read-timeout-secs alone). Keep it above the idle"
                " timeout of any proxy or load balancer in front of the gateway,"
                " so that side closes an idle connection first; otherwise a"
                " request can be sent on a connection the gateway is closing and"
                " fail with a reset. A connection the proxy opened ahead of time"
                " and never used is bounded by --header-read-timeout-secs"
                " instead: keep the proxy's idle timeout under that too, or do"
                " not pre-open. 0 keeps idle connections open until the client"
                " closes them"
            ),
        )
        request_group.add_argument(
            f"--{prefix}enable-responses-websocket",
            action="store_true",
            default=RouterArgs.enable_responses_websocket,
            help="Enable authenticated GET upgrades on /v1/responses for store:false sessions",
        )
        request_group.add_argument(
            f"--{prefix}max-connections",
            type=_non_negative_int,
            default=RouterArgs.max_connections,
            help=(
                "Most client connections the data listener (--port) holds open at once,"
                " counted from accept to close (idle keep-alive connections, connections"
                " inside a TLS handshake and upgraded connections included). A connection"
                " beyond the bound is closed at once, before any TLS handshake and without"
                " a response: the client sees its connection end and should retry with"
                " backoff; each is counted in smg_http_connections_rejected_total."
                " Readiness is unaffected. Probes on the data port are subject to the"
                " bound like any connection: point them at --health-check-port, which no"
                " bound covers. --admin-port is outside this bound and inside its own,"
                " --admin-max-connections. 0 = no bound"
            ),
        )
        request_group.add_argument(
            f"--{prefix}admin-max-connections",
            type=_non_negative_int,
            default=RouterArgs.admin_max_connections,
            help=(
                "Most client connections the admin listener (--admin-port) holds open at"
                " once, the bound --max-connections puts on the data listener: a connection"
                " beyond it is closed at accept, unanswered, and counted in"
                " smg_http_connections_rejected_total. 0 = no bound. The bound is the admin"
                " listener's own, so the control plane stays reachable while the data plane"
                " is saturated, and a client that reaches the admin listener cannot hold it"
                " open without limit. Needs --admin-port. Probes on the admin port fall under"
                " the bound like any connection: point them at --health-check-port, which no"
                " bound covers"
            ),
        )
        request_group.add_argument(
            f"--{prefix}trust-tenant-header",
            action="store_true",
            default=False,
            help=(
                "Trust an upstream-provided tenant header for canonical tenant resolution."
                " Stored responses and conversations are scoped to the tenant that created"
                " them: another tenant's id answers 404; records stored without a tenant"
                " identity stay readable by every caller."
            ),
        )
        request_group.add_argument(
            f"--{prefix}tenant-header-name",
            type=str,
            default=RouterArgs.tenant_header_name,
            help="Header name to use when --trust-tenant-header is enabled.",
        )
        request_group.add_argument(
            f"--{prefix}cors-allowed-origins",
            type=str,
            nargs="*",
            action="extend",
            default=[],
            help=(
                "Origins a browser may call the gateway from (e.g., http://localhost:3000"
                " https://example.com), or '*' alone for any origin. Without this flag the"
                " gateway makes no cross-origin allowance."
            ),
        )

        # Rate limiting configuration
        rate_limit_group.add_argument(
            f"--{prefix}max-concurrent-requests",
            type=int,
            default=RouterArgs.max_concurrent_requests,
            help=(
                "Maximum standing concurrent requests; each admission permit"
                " is held for the full response, including streaming bodies."
                " -1 (default) derives the bound from the host (1024 per"
                " available core, at least 4096); 0 disables it."
            ),
        )
        rate_limit_group.add_argument(
            f"--{prefix}queue-size",
            type=int,
            default=RouterArgs.queue_size,
            help=(
                "Queue size for pending requests when max concurrent limit reached"
                " (0 = no queue, return 429 immediately)"
            ),
        )
        rate_limit_group.add_argument(
            f"--{prefix}queue-timeout-secs",
            type=int,
            default=RouterArgs.queue_timeout_secs,
            help="Maximum time (in seconds) a request can wait in queue before timing out",
        )
        rate_limit_group.add_argument(
            f"--{prefix}rate-limit-tokens-per-second",
            type=int,
            default=RouterArgs.rate_limit_tokens_per_second,
            help=(
                "Sustained admission rate in requests per second, bursting up"
                " to --max-concurrent-requests, which keeps bounding standing"
                " concurrency. Unset or 0 = no rate limit."
            ),
        )
        rate_limit_group.add_argument(
            f"--{prefix}max-background-responses",
            type=int,
            default=RouterArgs.max_background_responses,
            help=(
                "Most Responses API requests with background: true in flight"
                " at once; one beyond answers 429. 0 switches background mode"
                " off: such requests then run in the foreground."
            ),
        )

        # Priority scheduler configuration
        scheduler_group.add_argument(
            f"--{prefix}priority-scheduler-enabled",
            action="store_true",
            default=False,
            help=(
                "Enable the priority-aware admission scheduler. When unset (default),"
                " the legacy concurrency-limit middleware stays wired. Refused together"
                " with --grand-central on, where no --policy-spec and no"
                " --grand-central-address is given and the flags make a pair wait: a"
                " prefill cap (a pair mode, or --enable-igw), or the decode admission"
                " (a pair over gRPC or ZMQ, or --enable-igw; not with"
                " --disable-pd-admission, nor with --pd-admission-wait-secs 0)."
            ),
        )
        scheduler_group.add_argument(
            f"--{prefix}priority-scheduler-default-max-class",
            type=str,
            default=RouterArgs.priority_scheduler_default_max_class,
            help=(
                "Max priority class for tenants not listed in the scheduler YAML"
                " (system | interactive | default | bulk)."
            ),
        )
        scheduler_group.add_argument(
            f"--{prefix}priority-scheduler-config",
            type=str,
            default=None,
            help=(
                "Optional path to the priority-scheduler YAML config. With "
                "--priority-scheduler-enabled, a file that cannot be read, parsed "
                "or validated is a start-up error; without a path the built-in "
                "class defaults apply."
            ),
        )
        scheduler_group.add_argument(
            f"--{prefix}priority-scheduler-tenant-metric-top-n",
            type=int,
            default=RouterArgs.priority_scheduler_tenant_metric_top_n,
            help=(
                "Cap on the distinct tenants the scheduler's clamp and unknown-priority "
                "counters keep as tenant series of their own (the first N seen; the remainder "
                'bucket under tenant="other").'
            ),
        )

        # Tenant rate limit configuration
        tenant_rate_limit_group.add_argument(
            f"--{prefix}tenant-rate-limit-enabled",
            action="store_true",
            default=False,
            help=(
                "Enable per-tenant LLM token/request rate limiting. When unset (default),"
                " no rate limiter is constructed."
            ),
        )
        tenant_rate_limit_group.add_argument(
            f"--{prefix}tenant-rate-limit-config",
            type=str,
            default=None,
            help=(
                "Path to the tenant-rate-limit YAML. Required when"
                " --tenant-rate-limit-enabled is set."
            ),
        )

        # Retry configuration
        retry_group.add_argument(
            f"--{prefix}retry-max-retries",
            type=int,
            default=RouterArgs.retry_max_retries,
            help=(
                "Default attempts per request in all, the first one "
                "included (1 disables retries). A worker's per-model "
                "retry override takes precedence."
            ),
        )
        retry_group.add_argument(
            f"--{prefix}retry-initial-backoff-ms",
            type=int,
            default=RouterArgs.retry_initial_backoff_ms,
            help="Initial backoff delay in milliseconds before first retry",
        )
        retry_group.add_argument(
            f"--{prefix}retry-max-backoff-ms",
            type=int,
            default=RouterArgs.retry_max_backoff_ms,
            help="Maximum backoff delay in milliseconds between retries",
        )
        retry_group.add_argument(
            f"--{prefix}retry-backoff-multiplier",
            type=float,
            default=RouterArgs.retry_backoff_multiplier,
            help="Multiplier for exponential backoff between retries (finite, at least 1.0)",
        )
        retry_group.add_argument(
            f"--{prefix}retry-jitter-factor",
            type=float,
            default=RouterArgs.retry_jitter_factor,
            help="Jitter factor (0.0-1.0) to add randomness to retry delays",
        )
        retry_group.add_argument(
            f"--{prefix}disable-retries",
            action="store_true",
            help="Disable retries (equivalent to setting retry_max_retries=1)",
        )

        # Circuit breaker configuration
        cb_group.add_argument(
            f"--{prefix}cb-failure-threshold",
            type=int,
            default=RouterArgs.cb_failure_threshold,
            help="Number of failures before circuit breaker opens",
        )
        cb_group.add_argument(
            f"--{prefix}cb-success-threshold",
            type=int,
            default=RouterArgs.cb_success_threshold,
            help="Number of successes in half-open state before closing circuit",
        )
        cb_group.add_argument(
            f"--{prefix}cb-timeout-duration-secs",
            type=int,
            default=RouterArgs.cb_timeout_duration_secs,
            help="Time in seconds before attempting to close an open circuit",
        )
        cb_group.add_argument(
            f"--{prefix}cb-window-duration-secs",
            type=int,
            default=RouterArgs.cb_window_duration_secs,
            help=(
                "While the circuit is closed, a failed request more than this many seconds"
                " after the last one starts the count anew (at least 1)"
            ),
        )
        cb_group.add_argument(
            f"--{prefix}disable-circuit-breaker",
            action="store_true",
            help=(
                "Disable circuit breaker (equivalent to setting cb_failure_threshold to a very large value)"
            ),
        )

        # Health check configuration
        health_group.add_argument(
            f"--{prefix}decode-expected-workers",
            type=_positive_int,
            default=None,
            help=(
                "Desired decode fleet size: the fixed percentage denominator."
                " The minimum of healthy decode workers may not exceed it."
            ),
        )
        health_group.add_argument(
            f"--{prefix}decode-min-ready-percent",
            type=int,
            choices=range(1, 101),
            metavar="PERCENT",
            default=None,
            help="Minimum healthy percentage of expected decode workers (1-100)",
        )
        health_group.add_argument(
            f"--{prefix}decode-min-ready-workers",
            type=_positive_int,
            default=None,
            help="Minimum healthy decode workers required (default 1)",
        )
        health_group.add_argument(
            f"--{prefix}prefill-expected-workers",
            type=_positive_int,
            default=None,
            help=(
                "Desired prefill fleet size: the fixed percentage denominator."
                " The minimum of healthy prefill workers may not exceed it."
            ),
        )
        health_group.add_argument(
            f"--{prefix}prefill-min-ready-percent",
            type=int,
            choices=range(1, 101),
            metavar="PERCENT",
            default=None,
            help="Minimum healthy percentage of expected prefill workers (1-100)",
        )
        health_group.add_argument(
            f"--{prefix}prefill-min-ready-workers",
            type=_positive_int,
            default=None,
            help="Minimum healthy prefill workers required (default 1)",
        )
        health_group.add_argument(
            f"--{prefix}health-failure-threshold",
            type=int,
            default=RouterArgs.health_failure_threshold,
            help=(
                "Number of consecutive health check failures before marking worker unhealthy"
                " (at least 1)"
            ),
        )
        health_group.add_argument(
            f"--{prefix}health-success-threshold",
            type=int,
            default=RouterArgs.health_success_threshold,
            help=(
                "Number of consecutive health check successes before a taken-out or"
                " failed worker returns to rotation (at least 1; a pending worker"
                " enters on its first passing check)"
            ),
        )
        health_group.add_argument(
            f"--{prefix}health-check-timeout-secs",
            type=int,
            default=RouterArgs.health_check_timeout_secs,
            help="Timeout in seconds for health check requests (at least 1)",
        )
        health_group.add_argument(
            f"--{prefix}health-check-interval-secs",
            type=int,
            default=RouterArgs.health_check_interval_secs,
            help=(
                "Interval in seconds between runtime health checks (at least 1;"
                f" --{prefix}disable-health-check turns probing off)"
            ),
        )
        health_group.add_argument(
            f"--{prefix}health-check-endpoint",
            type=str,
            default=RouterArgs.health_check_endpoint,
            help="Health check endpoint path",
        )
        health_group.add_argument(
            f"--{prefix}disable-health-check",
            action="store_true",
            default=RouterArgs.disable_health_check,
            help="Disable all worker health checks at startup",
        )
        health_group.add_argument(
            f"--{prefix}remove-unhealthy-workers",
            f"--{prefix}worker-auto-recovery",
            action=argparse.BooleanOptionalAction,
            default=RouterArgs.remove_unhealthy_workers,
            help=(
                "Let workers recover after prolonged failure: unhealthy workers"
                " are removed so service discovery re-registers and re-probes"
                " them once their engine returns. Unset, it follows discovery:"
                " with a discovery provider it removes only the workers that"
                " provider discovered, while static and API-added workers,"
                " which nothing would re-add, recover in place. Pass it to"
                " remove every failed local worker, or the --no- form to"
                " remove none"
            ),
        )
        health_group.add_argument(
            f"--{prefix}drain-settle-secs",
            type=_non_negative_int,
            default=RouterArgs.drain_settle_secs,
            help=(
                "Seconds to keep a Ready worker in Draining before removing it from the"
                " registry, on every removal (a discovery deletion, an unhealthy worker's"
                f" removal under --{prefix}remove-unhealthy-workers, the API); a worker's"
                " spec may override it per worker. 0 removes immediately without draining"
            ),
        )
        # Tokenizer configuration
        tokenizer_group.add_argument(
            f"--{prefix}model-path",
            f"--{prefix}model",
            type=str,
            default=None,
            help=(
                "Model path for loading tokenizer (HuggingFace model ID, fetched lazily, or a"
                " local path: one that exists must hold a tokenizer layout; one that does not"
                " is left to the worker's tokenizer where a gRPC worker can still register"
                " (gRPC worker URLs, IGW mode, worker discovery)"
                " and refused otherwise). Not read as a tokenizer source when tokenizer_path"
                " is set."
            ),
        )
        tokenizer_group.add_argument(
            f"--{prefix}tokenizer-path",
            type=str,
            default=None,
            help=(
                "Explicit tokenizer path (overrides model_path tokenizer if provided); a local"
                " path follows the same rule as model_path"
            ),
        )
        tokenizer_group.add_argument(
            f"--{prefix}chat-template",
            type=str,
            default=None,
            help="Chat template path (optional): an existing, non-empty template file",
        )
        tokenizer_group.add_argument(
            f"--{prefix}trust-remote-code",
            action="store_true",
            default=RouterArgs.trust_remote_code,
            help="Allow Python chat rendering from --tokenizer-path or, if unset, --model-path",
        )
        tokenizer_group.add_argument(
            f"--{prefix}disable-tokenizer-autoload",
            action="store_true",
            default=RouterArgs.disable_tokenizer_autoload,
            help="Disable automatic tokenizer loading at startup. "
            "Use this when tokenizers are not needed (e.g., pure load balancing).",
        )
        tokenizer_group.add_argument(
            f"--{prefix}tokenizer-cache-enable-l0",
            action="store_true",
            default=RouterArgs.tokenizer_cache_enable_l0,
            help="Enable L0 (whole-string exact match) tokenizer cache (default: False)",
        )
        tokenizer_group.add_argument(
            f"--{prefix}tokenizer-cache-l0-max-entries",
            type=int,
            default=RouterArgs.tokenizer_cache_l0_max_entries,
            help="Maximum number of entries in L0 tokenizer cache (default: 10000)",
        )
        tokenizer_group.add_argument(
            f"--{prefix}tokenizer-cache-enable-l1",
            action="store_true",
            default=RouterArgs.tokenizer_cache_enable_l1,
            help="Enable L1 (prefix matching) tokenizer cache (default: False)",
        )
        tokenizer_group.add_argument(
            f"--{prefix}tokenizer-cache-l0-max-memory",
            type=int,
            default=RouterArgs.tokenizer_cache_l0_max_memory,
            help="Maximum memory for L0 tokenizer cache in bytes: texts, ids and per-entry overhead (default: 256MB)",
        )
        tokenizer_group.add_argument(
            f"--{prefix}tokenizer-cache-l1-max-memory",
            type=int,
            default=RouterArgs.tokenizer_cache_l1_max_memory,
            help="Maximum memory for L1 tokenizer cache in bytes (default: 50MB)",
        )

        # Parser configuration
        reasoning_parser_choices = get_available_reasoning_parsers()
        parser_group.add_argument(
            f"--{prefix}reasoning-parser",
            type=str,
            default=None,
            choices=reasoning_parser_choices,
            help=(
                "Native Symphony format for reasoning (e.g. qwen3). A known checkpoint keeps "
                "its native format when only this flag names a format. If both flags name formats, "
                f"--{prefix}tool-call-parser selects the format for both channels. Worker format labels take "
                "precedence. Use hf for the tokenizer's response template (the other flag must be hf or unset)."
            ),
        )
        tool_call_parser_choices = get_available_tool_call_parsers()
        parser_group.add_argument(
            f"--{prefix}tool-call-parser",
            type=str,
            default=None,
            choices=tool_call_parser_choices,
            help=(
                "Native Symphony format for tool calls (e.g. json or qwen3). When both flags "
                "name formats, this format reads both tool calls and reasoning. Worker format labels "
                "take precedence. Use hf for the tokenizer's response template (the other flag must be hf or unset)."
            ),
        )
        parser_group.add_argument(
            f"--{prefix}mcp-config-path",
            type=str,
            default=None,
            help="Path to MCP (Model Context Protocol) server configuration file",
        )

        # Backend selection
        backend_group.add_argument(
            f"--{prefix}backend",
            f"--{prefix}runtime",
            type=str,
            default=RouterArgs.backend,
            choices=["sglang", "vllm", "trtllm", "tokenspeed", "openai", "anthropic", "gemini"],
            help=(
                "Backend runtime (default: none, the gateway detects it, as the Rust CLI does). "
                "Over ZMQ the backend names the workers' engine and pins the wire protocol, "
                "which the handshake cannot tell apart: pass sglang, vllm or tokenspeed for "
                "that engine; an unpinned ZMQ worker gets the vLLM EngineCore wire and a "
                "warning at start. openai, anthropic and gemini select that provider's route"
            ),
        )
        backend_group.add_argument(
            f"--{prefix}engine-count",
            type=_positive_int,
            help=(
                "Expected DP engines per endpoint, unless its worker spec sets dp_size. "
                "Where the engine advertises its topology, SMG discovers the routable ranks. "
                "The role's DP-aware setting controls whether routing can select each rank."
            ),
        )
        for role in ("prefill", "decode", "encode"):
            backend_group.add_argument(
                f"--{prefix}{role}-engine-count",
                type=_positive_int,
                help=f"DP engines per registered {role} endpoint. Overrides --{prefix}engine-count for {role}.",
            )
        for old in ("zmq-engine-count", "decode-zmq-engine-count"):
            backend_group.add_argument(
                f"--{prefix}{old}",
                type=_positive_int,
                help=argparse.SUPPRESS,
            )
        backend_group.add_argument(
            f"--{prefix}zmq-startup-timeout-secs",
            type=int,
            default=RouterArgs.zmq_startup_timeout_secs,
            help=(
                "Seconds any one stage of a ZMQ engine's startup handshake (its HELLO, "
                "its READY, its input registration) may stay silent before the router "
                "gives the handshake up and binds again. The router did not launch the "
                "engine and sees nothing from it beside the wire, so this alone must "
                "cover the engine's whole init between its HELLO and its READY; an "
                "engine says HELLO once and READY once, so a bound shorter than its "
                "init strands it (default: 3600)"
            ),
        )
        backend_group.add_argument(
            f"--{prefix}enable-wasm",
            action="store_true",
            default=None,
            help="Enable WebAssembly (WASM) module support",
        )
        backend_group.add_argument(
            f"--{prefix}storage-hook-wasm-path",
            type=str,
            default=None,
            help="Path to a WASM component implementing storage hooks",
        )
        backend_group.add_argument(
            f"--{prefix}history-backend",
            type=str,
            default=RouterArgs.history_backend,
            choices=["memory", "none", "oracle", "postgres", "redis"],
            help="History storage backend for conversations and responses (default: memory)",
        )
        backend_group.add_argument(
            f"--{prefix}history-memory-max-responses",
            type=int,
            default=RouterArgs.history_memory_max_responses,
            help=(
                "Most stored responses the memory history backend keeps; the oldest go"
                " first, on every write (a stored response takes about 12 KB). The"
                " Messages thread store keeps that many turns under every history"
                " backend, the oldest evicted first."
            ),
        )
        backend_group.add_argument(
            f"--{prefix}history-memory-max-items",
            type=int,
            default=RouterArgs.history_memory_max_items,
            help=(
                "Most conversation items the memory history backend keeps; the oldest go"
                " first and leave every conversation that listed them (memory backend"
                " only; an item takes about 1.5 KB)."
            ),
        )
        backend_group.add_argument(
            f"--{prefix}history-memory-retention-secs",
            type=int,
            default=RouterArgs.history_memory_retention_secs,
            help=(
                "How long the memory history backend keeps a record, in seconds, checked"
                " on every write; 0 keeps a record until a count bound drops it. A"
                " conversation is kept that long after its last use (created, read or"
                " updated); a background response still running is not dropped by a"
                " count bound. The Messages thread store keeps a turn that long after it"
                " was written, under every history backend."
            ),
        )

        # Oracle configuration
        oracle_group.add_argument(
            f"--{prefix}oracle-wallet-path",
            type=str,
            default=os.getenv("ATP_WALLET_PATH"),
            help="Path to Oracle ATP wallet directory (env: ATP_WALLET_PATH)",
        )
        oracle_group.add_argument(
            f"--{prefix}oracle-tns-alias",
            type=str,
            default=os.getenv("ATP_TNS_ALIAS"),
            help="Oracle TNS alias from tnsnames.ora (env: ATP_TNS_ALIAS).",
        )
        oracle_group.add_argument(
            f"--{prefix}oracle-connect-descriptor",
            f"--{prefix}oracle-dsn",
            type=str,
            default=os.getenv("ATP_DSN"),
            help="Oracle connection descriptor/DSN (full connection string) (env: ATP_DSN)",
        )
        oracle_group.add_argument(
            f"--{prefix}oracle-username",
            f"--{prefix}oracle-user",
            type=str,
            default=os.getenv("ATP_USER"),
            help="Oracle database username (env: ATP_USER)",
        )
        oracle_group.add_argument(
            f"--{prefix}oracle-password",
            type=str,
            default=None,
            help="Oracle database password (env: ATP_PASSWORD)",
        )
        oracle_group.add_argument(
            f"--{prefix}oracle-external-auth",
            action="store_true",
            default=os.getenv("ATP_EXTERNAL_AUTH", "").lower() in ("1", "true", "yes"),
            help="Enable Oracle external authentication (env: ATP_EXTERNAL_AUTH)",
        )
        oracle_group.add_argument(
            f"--{prefix}oracle-pool-min",
            type=int,
            default=int(os.getenv("ATP_POOL_MIN", RouterArgs.oracle_pool_min)),
            help="Minimum Oracle connection pool size (default: 1, env: ATP_POOL_MIN)",
        )
        oracle_group.add_argument(
            f"--{prefix}oracle-pool-max",
            type=int,
            default=int(os.getenv("ATP_POOL_MAX", RouterArgs.oracle_pool_max)),
            help="Maximum Oracle connection pool size (default: 16, env: ATP_POOL_MAX)",
        )
        oracle_group.add_argument(
            f"--{prefix}oracle-pool-timeout-secs",
            type=int,
            default=int(os.getenv("ATP_POOL_TIMEOUT_SECS", RouterArgs.oracle_pool_timeout_secs)),
            help="Oracle connection pool timeout in seconds (default: 30, env: ATP_POOL_TIMEOUT_SECS)",
        )
        oracle_group.add_argument(
            f"--{prefix}oracle-op-timeout-secs",
            type=int,
            default=int(os.getenv("ATP_OP_TIMEOUT_SECS", RouterArgs.oracle_op_timeout_secs)),
            help="Bound in seconds on each call to the Oracle store (pool wait, connect and the statement); "
            "a call past it is answered 503 storage_unavailable (default: 5, env: ATP_OP_TIMEOUT_SECS)",
        )

        # Postgres configuration
        postgres_group.add_argument(
            f"--{prefix}postgres-db-url",
            type=str,
            default=None,
            help=(
                "PostgreSQL database connection URL (env: SMG_POSTGRES_DB_URL, or the"
                " older POSTGRES_DB_URL; or a file holding it, --postgres-db-url-file)."
                " The flag beats the environment; a URL and a URL file together are refused."
            ),
        )
        postgres_group.add_argument(
            f"--{prefix}postgres-db-url-file",
            type=str,
            default=None,
            help=(
                "File holding the PostgreSQL connection URL alone, such as a mounted"
                " secret; the surrounding whitespace is dropped (env:"
                " SMG_POSTGRES_DB_URL_FILE). Read when the history backend is postgres."
            ),
        )
        postgres_group.add_argument(
            f"--{prefix}postgres-pool-max",
            f"--{prefix}postgres-pool-max-size",
            type=int,
            default=int(os.getenv("POSTGRES_POOL_MAX", RouterArgs.postgres_pool_max)),
            help="Maximum PostgreSQL connection pool size (default: 16, env: POSTGRES_POOL_MAX)",
        )
        postgres_group.add_argument(
            f"--{prefix}postgres-op-timeout-secs",
            type=int,
            default=int(os.getenv("POSTGRES_OP_TIMEOUT_SECS", RouterArgs.postgres_op_timeout_secs)),
            help="Bound in seconds on each call to the PostgreSQL store (pool wait, connect and the statement); "
            "a call past it is answered 503 storage_unavailable (default: 5, env: POSTGRES_OP_TIMEOUT_SECS)",
        )

        # Redis configuration
        redis_group.add_argument(
            f"--{prefix}redis-url",
            type=str,
            default=None,
            help=(
                "Redis connection URL (env: SMG_REDIS_URL, or the older REDIS_URL; or a"
                " file holding it, --redis-url-file). The flag beats the environment; a"
                " URL and a URL file together are refused."
            ),
        )
        redis_group.add_argument(
            f"--{prefix}redis-url-file",
            type=str,
            default=None,
            help=(
                "File holding the Redis connection URL alone, such as a mounted secret;"
                " the surrounding whitespace is dropped (env: SMG_REDIS_URL_FILE). Read"
                " when the history backend is redis."
            ),
        )
        redis_group.add_argument(
            f"--{prefix}redis-pool-max",
            f"--{prefix}redis-pool-max-size",
            type=int,
            default=int(os.getenv("REDIS_POOL_MAX", RouterArgs.redis_pool_max)),
            help="Maximum Redis connection pool size (default: 16, env: REDIS_POOL_MAX)",
        )
        redis_group.add_argument(
            f"--{prefix}redis-retention-days",
            type=int,
            default=int(os.getenv("REDIS_RETENTION_DAYS", RouterArgs.redis_retention_days)),
            help=(
                "Redis data retention in days (at least 1; -1 for persistent, default: 30,"
                " env: REDIS_RETENTION_DAYS)"
            ),
        )
        redis_group.add_argument(
            f"--{prefix}redis-op-timeout-secs",
            type=int,
            default=int(os.getenv("REDIS_OP_TIMEOUT_SECS", RouterArgs.redis_op_timeout_secs)),
            help="Bound in seconds on each call to the Redis store (pool wait, connect and the command; replaces the "
            "client library's 500 ms / 1 s defaults); a call past it is answered 503 storage_unavailable "
            "(default: 5, env: REDIS_OP_TIMEOUT_SECS)",
        )

        # Schema configuration
        backend_group.add_argument(
            f"--{prefix}schema-config",
            type=str,
            default=None,
            help="Path to a YAML schema config file for storage table/column remapping; "
            "auto_migrate: true in it applies pending schema migrations at start-up "
            "(the environment variable DB_AUTO_MIGRATE=true does the same without a file)",
        )

        # TLS/mTLS configuration
        tls_group.add_argument(
            f"--{prefix}client-cert-path",
            type=str,
            default=None,
            help="Path to client certificate for mTLS authentication with workers",
        )
        tls_group.add_argument(
            f"--{prefix}client-key-path",
            type=str,
            default=None,
            help="Path to client private key for mTLS authentication with workers",
        )
        tls_group.add_argument(
            f"--{prefix}ca-cert-paths",
            type=str,
            nargs="*",
            action="extend",
            default=[],
            help=(
                "Path(s) to CA certificate(s) for verifying worker TLS certificates."
                " Can specify multiple CAs."
            ),
        )
        tls_group.add_argument(
            f"--{prefix}tls-cert-path",
            type=str,
            default=None,
            help="Path to server TLS certificate (PEM format)",
        )
        tls_group.add_argument(
            f"--{prefix}tls-key-path",
            type=str,
            default=None,
            help="Path to server TLS private key (PEM format)",
        )
        tls_group.add_argument(
            f"--{prefix}tls-client-ca-paths",
            type=str,
            nargs="+",
            action="extend",
            default=[],
            help=(
                "Path(s) to CA certificate(s) (PEM format) for verifying inbound client TLS"
                " certificates (mTLS). Can specify multiple CAs. Requires --tls-cert-path and"
                " --tls-key-path."
            ),
        )
        tls_group.add_argument(
            f"--{prefix}tls-client-auth",
            type=str,
            choices=["required", "optional"],
            default=None,
            help=(
                "Inbound client certificate verification mode when --tls-client-ca-paths is set:"
                " required (default when CAs are given) or optional."
            ),
        )
        tls_group.add_argument(
            f"--{prefix}tls-client-peer-names",
            type=str,
            nargs="+",
            action="extend",
            default=[],
            help=(
                "URI name(s) an inbound client's certificate may carry: an exact name, a name"
                " that ends in * (any name with that start), or a pattern with {model}. With"
                " --tls-cert-path, --tls-key-path and --tls-client-ca-paths it puts the HTTPS"
                " listener under the peer rules: TLS 1.3 alone, a certificate from every client,"
                " and a client that passes no more loses its connection."
            ),
        )
        tls_group.add_argument(
            f"--{prefix}tls-client-deny-list-path",
            type=str,
            default=None,
            help=(
                "File of certificate serial numbers, one per line in lowercase hexadecimal, that"
                " no inbound client may present. Read again when it changes; a client on it loses"
                " its connection. With --tls-client-peer-names."
            ),
        )
        tls_group.add_argument(
            f"--{prefix}tls-client-allow-list-path",
            type=str,
            default=None,
            help=(
                "File of certificate serial numbers, one per line in lowercase hexadecimal: an"
                " inbound client presents one of them or is refused. An empty file admits no"
                " client. Read again when it changes. With --tls-client-peer-names."
            ),
        )
        tls_group.add_argument(
            f"--{prefix}worker-peer-names",
            type=str,
            nargs="+",
            action="extend",
            default=[],
            help=(
                "URI name(s) a grpcs:// worker's certificate may carry: an exact name, a name"
                " that ends in * (any name with that start), or a pattern with {model} (the"
                " worker's model at that place). With --client-cert-path, --client-key-path and"
                " --ca-cert-paths it turns on grpcs:// workers."
            ),
        )
        tls_group.add_argument(
            f"--{prefix}worker-deny-list-path",
            type=str,
            default=None,
            help=(
                "File of certificate serial numbers, one per line in lowercase hexadecimal, that"
                " no grpcs:// worker may present. Read again when it changes; a worker on it"
                " loses its connection."
            ),
        )
        tls_group.add_argument(
            f"--{prefix}worker-allow-list-path",
            type=str,
            default=None,
            help=(
                "File of certificate serial numbers, one per line in lowercase hexadecimal: a"
                " grpcs:// worker presents one of them or is refused. An empty file admits no"
                " worker. Read again when it changes."
            ),
        )
        tls_group.add_argument(
            f"--{prefix}require-peer-tls",
            action="store_true",
            help=(
                "Require TLS under the peer rules at both ends, and nothing beside it. The"
                " gateway starts only with the rules of its HTTPS listener (--tls-cert-path,"
                " --tls-key-path, --tls-client-ca-paths, --tls-client-peer-names) and of its"
                " workers (--client-cert-path, --client-key-path, --ca-cert-paths,"
                " --worker-peer-names). It takes grpcs:// workers and no other, and refuses to"
                " start with a feature that carries request text outside these connections."
            ),
        )

        # Tracing configuration
        trace_group.add_argument(
            f"--{prefix}enable-trace",
            action="store_true",
            help="Enable opentelemetry trace",
        )
        trace_group.add_argument(
            f"--{prefix}otlp-traces-endpoint",
            type=str,
            default="localhost:4317",
            help=(
                "Config opentelemetry collector endpoint if --enable-trace is set."
                " format: <ip>:<port>"
            ),
        )

        # Control plane authentication
        auth_group.add_argument(
            f"--{prefix}api-key",
            type=str,
            default=None,
            help=(
                "Shared API key the serving routes require and the admin routes fall"
                " back to; a worker registered without a key of its own is sent it too"
                " (env: SMG_API_KEY; or a file holding it, --api-key-file). The flag"
                " beats the environment; a key and a key file together are refused."
            ),
        )
        auth_group.add_argument(
            f"--{prefix}api-key-file",
            type=str,
            default=None,
            help=(
                "File holding the shared API key alone, such as a mounted secret; the"
                " surrounding whitespace is dropped (env: SMG_API_KEY_FILE)."
            ),
        )
        auth_group.add_argument(
            f"--{prefix}secrets-auto-reload",
            action="store_true",
            help=(
                "Watch the key files (--api-key-file, --tenant-api-keys-file,"
                " --control-plane-api-keys-file) and put a changed file's keys in force"
                " without a restart, as POST /secrets/reload does."
            ),
        )
        dp_auth_group.add_argument(
            f"--{prefix}tenant-api-key",
            type=str,
            action="append",
            default=[],
            metavar="TENANT_ID:KEY",
            help=(
                "Per-tenant API keys for serving-path auth (format: tenant_id:key,"
                " repeatable). Layers on top of --api-key, each resolving to its own"
                " tenant identity. Stored responses and conversations are scoped to the"
                " tenant that created them: another tenant's id answers 404; records"
                " stored without a tenant identity stay readable by every caller."
                " Also read from the environment (SMG_TENANT_API_KEYS, entries separated"
                " by ',' or a newline) or a file (--tenant-api-keys-file); the flag beats"
                " the environment, and entries together with a file are refused."
            ),
        )
        dp_auth_group.add_argument(
            f"--{prefix}tenant-api-keys-file",
            type=str,
            default=None,
            help=(
                "File holding the per-tenant API keys, one tenant_id:key per line (blank"
                " lines and lines starting with # are skipped), such as a mounted secret"
                " (env: SMG_TENANT_API_KEYS_FILE)."
            ),
        )
        auth_group.add_argument(
            f"--{prefix}control-plane-api-keys",
            type=str,
            nargs="*",
            action="extend",
            default=[],
            help=(
                "API keys for control plane authentication. Format: 'id:name:role:key'"
                " where role is 'admin' or 'user'."
                " Example: --control-plane-api-keys 'key1:Service Account:admin:secret123'"
                " 'key2:Read Only:user:secret456'."
                " Also read from the environment (CONTROL_PLANE_API_KEYS, entries separated"
                " by ',' or a newline) or a file (--control-plane-api-keys-file); the flag"
                " beats the environment, and entries together with a file are refused."
            ),
        )
        auth_group.add_argument(
            f"--{prefix}control-plane-api-keys-file",
            type=str,
            default=None,
            help=(
                "File holding the control-plane API keys, one id:name:role:key per line"
                " (blank lines and lines starting with # are skipped), such as a mounted"
                " secret (env: CONTROL_PLANE_API_KEYS_FILE)."
            ),
        )
        auth_group.add_argument(
            f"--{prefix}control-plane-audit-enabled",
            action="store_true",
            default=False,
            help="Enable audit logging for control plane operations",
        )
        auth_group.add_argument(
            f"--{prefix}jwt-issuer",
            type=str,
            default=None,
            help=(
                "OIDC issuer URL for JWT authentication"
                " (e.g., https://login.microsoftonline.com/{tenant}/v2.0)"
            ),
        )
        auth_group.add_argument(
            f"--{prefix}jwt-audience",
            type=str,
            default=None,
            help=(
                "Expected audience claim for JWT tokens (usually the client ID or API identifier)"
            ),
        )
        auth_group.add_argument(
            f"--{prefix}jwt-jwks-uri",
            type=str,
            default=None,
            help=(
                "Explicit JWKS URI. If not provided, discovered from issuer"
                " via .well-known/openid-configuration"
            ),
        )
        auth_group.add_argument(
            f"--{prefix}jwt-role-claim",
            type=str,
            default=RouterArgs.jwt_role_claim,
            help="JWT claim name containing the role",
        )
        auth_group.add_argument(
            f"--{prefix}jwt-role-mapping",
            type=str,
            nargs="*",
            action="extend",
            default=[],
            help=(
                "Mapping from IDP role/group names to gateway roles."
                " Format: 'idp_role=gateway_role'."
                " Example: --jwt-role-mapping 'Gateway.Admin=admin' 'Gateway.User=user'"
            ),
        )

        # Mesh server configuration
        mesh_group = parser.add_argument_group("Mesh Server")
        mesh_group.add_argument(
            f"--{prefix}enable-mesh",
            action="store_true",
            default=False,
            help="Enable mesh server for HA multi-router coordination",
        )
        mesh_group.add_argument(
            f"--{prefix}mesh-server-name",
            type=str,
            default=None,
            help="Mesh server name (default: auto-generated random name)",
        )
        mesh_group.add_argument(
            f"--{prefix}mesh-host",
            type=str,
            default="0.0.0.0",
            help="Mesh server bind address (default: 0.0.0.0)",
        )
        mesh_group.add_argument(
            f"--{prefix}mesh-advertise-host",
            type=str,
            default=None,
            help=(
                "Routable mesh address to advertise to peers."
                " Required when --mesh-host binds to 0.0.0.0."
            ),
        )
        mesh_group.add_argument(
            f"--{prefix}mesh-port",
            type=int,
            default=39527,
            help="Mesh server port (default: 39527)",
        )
        mesh_group.add_argument(
            f"--{prefix}mesh-peer-urls",
            type=str,
            nargs="*",
            action="extend",
            default=[],
            help=(
                "Mesh listeners of other members to join, as ip:port (a hostname is"
                " refused), separate values or one comma-separated list"
            ),
        )
        mesh_group.add_argument(
            f"--{prefix}mesh-tls-ca-cert",
            type=str,
            default=None,
            help=(
                "CA certificate (PEM) the mesh peers' certificates chain to. With"
                " --mesh-tls-cert and --mesh-tls-key the mesh listener serves TLS and requires"
                " peer certificates, and every dial presents this node's."
            ),
        )
        mesh_group.add_argument(
            f"--{prefix}mesh-tls-cert",
            type=str,
            default=None,
            help="This mesh node's certificate (PEM), with the node's IP as a SAN",
        )
        mesh_group.add_argument(
            f"--{prefix}mesh-tls-key",
            type=str,
            default=None,
            help="This mesh node's private key (PKCS#8 PEM)",
        )

        # WebRTC
        webrtc_group = parser.add_argument_group("WebRTC", "WebRTC transport settings")
        webrtc_group.add_argument(
            f"--{prefix}webrtc-bind-addr",
            type=_strict_ip_address,
            default=RouterArgs.webrtc_bind_addr,
            help=(
                "Bind address for WebRTC UDP sockets (client-facing ICE candidate IP)."
                " Default: the unspecified address of the host's family (:: for an IPv6"
                " host, 0.0.0.0 otherwise), the candidate IP auto-detected via the routing"
                " table. Set to 127.0.0.1 (or ::1) for local development on the same machine"
            ),
        )
        webrtc_group.add_argument(
            f"--{prefix}webrtc-stun-server",
            type=str,
            default=RouterArgs.webrtc_stun_server,
            help=(
                "STUN server for ICE candidate gathering (host:port). Set to your own STUN"
                " server for deployments that restrict outbound traffic to external STUN"
                " servers. Defaults to stun.l.google.com:19302; 'none' disables it"
            ),
        )

        # Runtime
        runtime_group = parser.add_argument_group("Runtime", "The async runtime")
        runtime_group.add_argument(
            f"--{prefix}runtime-worker-threads",
            type=_positive_int,
            default=RouterArgs.runtime_worker_threads,
            help=(
                "Explicit async runtime worker-thread count, at least 1. Leave unset to"
                " use the runtime's default (the available parallelism, which honors the"
                " cgroup CPU quota and is therefore container-aware). The rayon pool starts"
                " with that count, at most the CPUs, unless RAYON_NUM_THREADS sets one"
            ),
        )

    @classmethod
    def shared_api_key(
        cls, args: argparse.Namespace, use_router_prefix: bool = False
    ) -> tuple[str | None, str | None]:
        """The gateway's shared key and its key file's path, at most one set.

        The gateway's own sources come first: its flag, else ``SMG_API_KEY``,
        else its key file; a value beside a file is refused. With none, the
        backend's ``--api-key`` (the worker's) lends its first key a client
        can present, unless the fallback is disabled. A key that resolves as
        a value is one a client can present, whatever its source, or it is
        refused, as is a worker ``--api-key`` with no such key. The file is
        not read here: the binding reads it, at start and on each rotation.
        """
        prefix = "router_" if use_router_prefix else ""
        cli_args_dict = vars(args)
        disable_arg_fallback = bool(cli_args_dict.get(f"{prefix}disable_arg_fallback", False))
        key = cli_args_dict.get(f"{prefix}api_key")
        if key is None and (env_key := os.environ.get(_API_KEY_SOURCES.env)) is not None:
            key = env_key.strip()
        key_file = _file_option(cli_args_dict, prefix, disable_arg_fallback, _API_KEY_SOURCES)
        if key_file is not None:
            if key is not None:
                raise _given_twice(_API_KEY_SOURCES, prefix)
            return None, key_file
        if key is not None:
            flag = _prefixed_flag(_API_KEY_SOURCES.flag, prefix)
            return _require_presentable_key(key, flag, _API_KEY_SOURCES.env), None
        if disable_arg_fallback:
            return None, None
        worker_keys = cli_args_dict.get("api_key")
        if isinstance(worker_keys, str):
            worker_keys = [worker_keys]
        worker_keys = [worker_key for worker_key in worker_keys or [] if worker_key]
        key = next(filter(_presentable_key, worker_keys), None)
        if worker_keys and key is None:
            raise ValueError(
                "--api-key gives no key a client can send as 'Authorization: Bearer <key>'"
                f" ({_PRESENTABLE_KEY_RULE}); give the workers one (HTTP workers are sent the"
                " gateway's key), or give the gateway its own with --router-api-key or SMG_API_KEY"
            )
        return key, None

    @staticmethod
    def read_api_key_file(path: str, use_router_prefix: bool = False) -> str:
        """The gateway's key from its key file, read as the binding reads it and
        refused as a key given as a value is, for a launcher that checks the
        key the gateway starts with."""
        prefix = "router_" if use_router_prefix else ""
        flag = _prefixed_flag(_API_KEY_SOURCES.file_flag, prefix)
        key = _read_secret_file(path, flag)
        return _require_presentable_key(key, flag, _API_KEY_SOURCES.file_env)

    @classmethod
    def from_cli_args(cls, args: argparse.Namespace, use_router_prefix: bool = False) -> RouterArgs:
        """
        Create RouterArgs instance from parsed command line arguments.

        Args:
            args: Parsed command line arguments
            use_router_prefix: If True, look for arguments with 'router-' prefix
        """
        prefix = "router_" if use_router_prefix else ""
        cli_args_dict = vars(args)
        args_dict = {}
        disable_arg_fallback = bool(cli_args_dict.get(f"{prefix}disable_arg_fallback", False))

        for attr in dataclasses.fields(cls):
            if attr.name == "api_key":
                continue  # resolved below, by shared_api_key
            # Auto strip prefix from args.
            # Prefer the prefixed version (e.g. --router-model-path) when
            # explicitly set, but fall back to the unprefixed version
            # (e.g. --model-path from the backend) when the prefixed key
            # exists but is None (argparse default).
            prefixed_key = f"{prefix}{attr.name}"
            if prefixed_key in cli_args_dict and cli_args_dict[prefixed_key] is not None:
                args_dict[attr.name] = cli_args_dict[prefixed_key]
            elif (
                not disable_arg_fallback
                and attr.name in cli_args_dict
                and cli_args_dict[attr.name] not in (None, "")
            ):
                value = cli_args_dict[attr.name]
                # A backend may use its own parser names. Only shared formats can
                # supply an implicit gateway selector in the combined launcher.
                if (
                    use_router_prefix
                    and attr.name in {"tool_call_parser", "reasoning_parser"}
                    and value not in get_available_tool_call_parsers()
                ):
                    continue
                # The gateway reads its chat template from a file; a backend may
                # also take a builtin name or inline Jinja. HTTP workers render
                # prompts themselves, so such a value stays with the worker.
                # Where the gateway renders (gRPC, ZMQ) it is kept, and config
                # validation reports a value that is not a file.
                if (
                    use_router_prefix
                    and attr.name == "chat_template"
                    and cli_args_dict.get("connection_mode") == "http"
                    and not os.path.isfile(value)
                ):
                    continue
                args_dict[attr.name] = value

        # The fields whose option is named differently, or whose value has a
        # shape, are read below: --tls-cert-path/--tls-key-path onto
        # server_cert_path/server_key_path, and the parsed lists and maps.

        # --disable-worker-overload-protection is the CLI spelling of
        # worker_overload_protection=False; the prefixed form wins, the
        # unprefixed one applies unless the fallback is disabled.
        disable_protection = cli_args_dict.get(f"{prefix}disable_worker_overload_protection")
        if disable_protection is None and not disable_arg_fallback:
            disable_protection = cli_args_dict.get("disable_worker_overload_protection")
        if disable_protection:
            args_dict["worker_overload_protection"] = False

        # Map tls args to server cert/key path
        if f"{prefix}tls_cert_path" in cli_args_dict:
            args_dict["server_cert_path"] = cli_args_dict[f"{prefix}tls_cert_path"]
        if f"{prefix}tls_key_path" in cli_args_dict:
            args_dict["server_key_path"] = cli_args_dict[f"{prefix}tls_key_path"]

        # parse special arguments and remove "--encode", "--prefill", and "--decode" from cli_args_dict
        args_dict["encode_urls"] = cls._parse_encode_urls(
            cli_args_dict.get(f"{prefix}encode", None)
        )
        args_dict["prefill_urls"] = cls._parse_prefill_urls(
            cli_args_dict.get(f"{prefix}prefill", None)
        )
        args_dict["decode_urls"] = cls._parse_decode_urls(
            cli_args_dict.get(f"{prefix}decode", None)
        )
        for selector_field in (
            "selector",
            "encode_selector",
            "prefill_selector",
            "decode_selector",
            "router_selector",
        ):
            args_dict[selector_field] = cls._parse_selector(
                cli_args_dict.get(f"{prefix}{selector_field}", None), selector_field
            )
        args_dict["storage_context_headers"] = cls._parse_storage_context_headers(
            cli_args_dict.get(f"{prefix}storage_context_headers", None)
        )
        args_dict["model_aliases"] = cls._parse_model_aliases(
            cli_args_dict.get(f"{prefix}model_alias", [])
        )

        # Mooncake-specific annotation
        args_dict["bootstrap_port_annotation"] = "sglang.ai/bootstrap-port"
        args_dict["worker_ports_annotation"] = "smg.ai/worker-ports"

        # Parse JWT role mapping
        args_dict["jwt_role_mapping"] = cls._parse_jwt_role_mapping(
            cli_args_dict.get(f"{prefix}jwt_role_mapping", [])
        )

        if args_dict.get("print_policy_spec"):
            # The print reads the routing part of the line and no secret, as
            # the Rust CLI's print does: no flag of one, no environment and no
            # file. What the loop above copied of a secret is taken out again.
            for sources in (
                _API_KEY_SOURCES,
                _TENANT_API_KEYS_SOURCES,
                _CONTROL_PLANE_API_KEYS_SOURCES,
                _POSTGRES_DB_URL_SOURCES,
                _REDIS_URL_SOURCES,
            ):
                for flag in (sources.flag, sources.file_flag):
                    args_dict.pop(flag.lstrip("-").replace("-", "_"), None)
            # The history store is no part of routing, and its URL was taken out.
            args_dict.pop("history_backend", None)
            return cls(**args_dict)

        # The secrets the environment or a file may give in a flag's place:
        # the shared key, the per-tenant keys and the store URLs. They are
        # resolved here, not as parser defaults, since the launcher's --help
        # prints every default. The flag beats the environment; a value from
        # either together with a file is refused rather than ranked, as the
        # Rust CLI refuses it. A store URL file is read for the selected
        # history backend alone, as its flag is.
        file_option = functools.partial(_file_option, cli_args_dict, prefix, disable_arg_fallback)

        if args_dict.get("oracle_password") is None:
            # Not a parser default either: --help would print it.
            _value_from_environment(args_dict, "oracle_password", "ATP_PASSWORD")

        args_dict["api_key"], args_dict["api_key_file"] = cls.shared_api_key(
            args, use_router_prefix
        )

        backend = args_dict.get("history_backend", cls.history_backend)
        for name, sources, older_env in (
            ("postgres_db_url", _POSTGRES_DB_URL_SOURCES, "POSTGRES_DB_URL"),
            ("redis_url", _REDIS_URL_SOURCES, "REDIS_URL"),
        ):
            if args_dict.get(name) is None:
                _value_from_environment(args_dict, name, sources.env, older_env, strip=True)
            url_file = file_option(sources)
            if url_file is None or backend != sources.backend:
                continue
            if args_dict.get(name) is not None:
                raise _given_twice(sources, prefix)
            args_dict[name] = _read_secret_file(url_file, _prefixed_flag(sources.file_flag, prefix))

        # Parse per-tenant data-plane API keys: the flag's entries, else the
        # environment's (split at ',' and at line ends); a file's path goes
        # alone, for the binding to read.
        tenant_entries = list(cli_args_dict.get(f"{prefix}tenant_api_key") or [])
        if not tenant_entries:
            tenant_entries = _entries_from_environment(_TENANT_API_KEYS_SOURCES)
        tenant_file = file_option(_TENANT_API_KEYS_SOURCES)
        if tenant_file is not None:
            if tenant_entries:
                raise _given_twice(_TENANT_API_KEYS_SOURCES, prefix)
            args_dict["tenant_api_keys_file"] = tenant_file
        args_dict["tenant_api_keys"] = cls._parse_tenant_api_keys(tenant_entries)

        # The control-plane keys under the same rule: the flag's entries, else
        # the environment's; a file's path goes alone.
        control_plane_entries = list(cli_args_dict.get(f"{prefix}control_plane_api_keys") or [])
        if not control_plane_entries:
            control_plane_entries = _entries_from_environment(_CONTROL_PLANE_API_KEYS_SOURCES)
        control_plane_file = file_option(_CONTROL_PLANE_API_KEYS_SOURCES)
        if control_plane_file is not None:
            if control_plane_entries:
                raise _given_twice(_CONTROL_PLANE_API_KEYS_SOURCES, prefix)
            args_dict["control_plane_api_keys_file"] = control_plane_file
        args_dict["control_plane_api_keys"] = cls._parse_control_plane_api_keys(
            control_plane_entries
        )

        return cls(**args_dict)

    def selected_discovery_provider(self) -> str | None:
        """The worker discovery provider selected by either spelling.

        ``service_discovery=True`` is ``discovery_provider="kubernetes"``.
        Setting both is an error rather than a precedence rule, as on the CLI.
        """
        if self.discovery_provider is not None:
            if self.service_discovery:
                raise ValueError("Set service_discovery=True or discovery_provider, not both")
            if self.discovery_provider not in DISCOVERY_PROVIDER_CHOICES:
                raise ValueError(
                    f"Unknown discovery provider {self.discovery_provider!r};"
                    f" expected one of {DISCOVERY_PROVIDER_CHOICES}"
                )
            return self.discovery_provider
        return "kubernetes" if self.service_discovery else None

    def options_a_document_replaces(self) -> list[str]:
        """Name the routing options set beside a policy document.

        argparse does not say whether an option was typed, so an option at
        its default stands.
        """
        if self.policy_spec is None:
            return []
        plain = RouterArgs()
        return [name for name in DOCUMENT_REPLACES if getattr(self, name) != getattr(plain, name)]

    def _validate_router_args(self):
        # Validate configuration based on mode
        if self.epd_disaggregation:
            if self.encode_policy:
                logger.info(f"Using --encode-policy '{self.encode_policy}' for encode nodes.")

        if self.pd_disaggregation:
            if self.policy is None and self.policy_spec is not None:
                return
            policy = _policy_name(self.policy)
            # Warn about policy usage in PD mode
            if self.prefill_policy and self.decode_policy and policy:
                logger.warning(
                    "Both --prefill-policy and --decode-policy are specified. "
                    "The main --policy flag will be ignored for PD mode."
                )
            elif self.prefill_policy and not self.decode_policy and policy:
                logger.info(
                    f"Using --prefill-policy '{self.prefill_policy}' for prefill nodes "
                    f"and --policy '{policy}' for decode nodes."
                )
            elif self.decode_policy and not self.prefill_policy and policy:
                logger.info(
                    f"Using --policy '{policy}' for prefill nodes "
                    f"and --decode-policy '{self.decode_policy}' for decode nodes."
                )

    @staticmethod
    def _parse_selector(selector_list, field="selector"):
        """The label selectors' ``key=value`` entries as ``{key: value}``. An
        entry without ``=`` or without a key is refused with the Rust CLI's
        message (it used to be skipped, and the selector that remained matched
        more pods than the line said); one argv item may carry several
        space-separated pairs, the launcher's own allowance."""
        if not selector_list:
            return {}

        selector = {}
        # An item may hold several space-separated pairs (OME passes
        # `key1=value1 key2=value2` as a single argv entry).
        for item in selector_list:
            if not item.split():  # a blank item, e.g. an unset shell variable
                raise ValueError(
                    f"Invalid value for field '{field}': {item} - expected 'key=value'"
                )
            for token in item.split():
                key, sep, value = token.partition("=")
                if not sep or not key:
                    raise ValueError(
                        f"Invalid value for field '{field}': {token} - expected 'key=value'"
                    )
                selector[key] = value
        return selector

    @staticmethod
    def _parse_storage_context_headers(entries):
        """``--storage-context-headers`` entries as ``{header name: context
        key}``, the Rust CLI's orientation. An entry without ``=`` is refused
        with the Rust CLI's message (it used to be skipped, and the router
        started with no mapping); as with the selectors, one argv item may
        carry several space-separated entries, which the Rust CLI reads whole."""
        if not entries:
            return {}

        headers = {}
        for item in entries:
            for token in item.split():
                if "=" not in token:
                    raise ValueError(
                        f"Invalid value for field 'storage_context_headers': {token}"
                        " - expected 'header-name=context-key'"
                    )
                header, context_key = token.split("=", 1)
                headers[header] = context_key
        return headers

    @staticmethod
    def _parse_model_aliases(alias_list):
        if not alias_list:
            return {}

        aliases = {}
        for item in alias_list:
            if "=" not in item:
                raise ValueError(
                    f"Invalid model alias '{item}'. Expected format: <alias>=<canonical>"
                )
            alias, canonical = item.split("=", 1)
            if not alias or not canonical:
                raise ValueError(
                    f"Invalid model alias '{item}'. Alias and canonical model ID must be non-empty"
                )
            if alias == canonical:
                raise ValueError(
                    f"Invalid model alias '{item}'. Alias must differ from the canonical model ID"
                )
            previous = aliases.get(alias)
            if previous is not None and previous != canonical:
                raise ValueError(
                    f"Invalid model alias '{alias}'. It maps to both '{previous}' and '{canonical}'"
                )
            aliases[alias] = canonical
        return aliases

    @staticmethod
    def _parse_prefill_urls(prefill_list):
        """Parse prefill URLs from --prefill arguments.

        Format: --prefill URL [BOOTSTRAP_PORT]
        Example:
            --prefill http://prefill1:8080 9000  # With bootstrap port
            --prefill http://prefill2:8080 none  # Explicitly no bootstrap port
            --prefill http://prefill3:8080       # Defaults to no bootstrap port
        """
        if not prefill_list:
            return []

        prefill_urls = []
        for prefill_args in prefill_list:
            url = prefill_args[0]

            # Handle optional bootstrap port
            if len(prefill_args) >= 2:
                bootstrap_port_str = prefill_args[1]
                # Handle 'none' as None
                if bootstrap_port_str.lower() == "none":
                    bootstrap_port = None
                else:
                    try:
                        bootstrap_port = int(bootstrap_port_str)
                    except ValueError:
                        raise ValueError(
                            f"Invalid bootstrap port: {bootstrap_port_str}. Must be a number or 'none'"
                        )
            else:
                # No bootstrap port specified, default to None
                bootstrap_port = None

            prefill_urls.append((url, bootstrap_port))

        return prefill_urls

    @staticmethod
    def _parse_encode_urls(encode_list):
        """Parse encode URLs from --encode arguments.

        Format: --encode URL [BOOTSTRAP_PORT]
        Example:
            --encode http://encode1:8080 9000  # With bootstrap port
            --encode http://encode2:8080 none  # Explicitly no bootstrap port
            --encode http://encode3:8080       # Defaults to no bootstrap port
        """
        return RouterArgs._parse_prefill_urls(encode_list)

    @staticmethod
    def _parse_decode_urls(decode_list):
        """Parse decode URLs from --decode arguments.

        Format: --decode URL
        Example: --decode http://decode1:8081 --decode http://decode2:8081
        """
        if not decode_list:
            return []

        # decode_list is a list of single-element lists due to nargs=1
        return [url[0] for url in decode_list]

    @staticmethod
    def _parse_control_plane_api_keys(api_keys_list):
        """Parse control plane API keys from --control-plane-api-keys arguments.

        Format: id:name:role:key
        Example: --control-plane-api-keys 'key1:Service Account:admin:secret123'
        """
        if not api_keys_list:
            return []

        parsed_keys = []
        for key_str in api_keys_list:
            parts = key_str.split(":", 3)  # Split into at most 4 parts
            if len(parts) != 4:
                # The entry is not shown: it carries the credential.
                raise ValueError("Invalid control-plane API key entry: expected 'id:name:role:key'")
            key_id, name, role, key = parts
            role_lower = role.lower()
            if role_lower not in ("admin", "user"):
                # Nor the role field: with the fields out of order it is the credential.
                raise ValueError("Invalid control-plane API key role: must be 'admin' or 'user'")
            parsed_keys.append((key_id, name, key, role_lower))
        return parsed_keys

    @staticmethod
    def _parse_tenant_api_keys(api_keys_list):
        """Parse per-tenant data-plane keys from --tenant-api-key arguments.

        Format: tenant_id:key, split at the first ':' with both parts trimmed,
        as the Rust CLI parses it. The key is never echoed in an error.
        """
        if not api_keys_list:
            return []

        parsed_keys = []
        for key_str in api_keys_list:
            tenant_id, sep, key = key_str.partition(":")
            if not sep:
                raise ValueError(
                    "Invalid --tenant-api-key value: expected 'tenant_id:key'"
                    " (missing ':' separator)"
                )
            parsed_keys.append((tenant_id.strip(), key.strip()))
        return parsed_keys

    @staticmethod
    def _parse_jwt_role_mapping(role_mapping_list):
        """Parse JWT role mapping from --jwt-role-mapping arguments.

        Format: idp_role=gateway_role
        Example: --jwt-role-mapping 'Gateway.Admin=admin' 'Gateway.User=user'
        """
        if not role_mapping_list:
            return {}

        mapping = {}
        for mapping_str in role_mapping_list:
            if "=" not in mapping_str:
                raise ValueError(
                    f"Invalid role mapping format: '{mapping_str}'. Expected 'idp_role=gateway_role'"
                )
            idp_role, gateway_role = mapping_str.split("=", 1)
            gateway_role_lower = gateway_role.lower()
            if gateway_role_lower not in ("admin", "user"):
                raise ValueError(
                    f"Invalid gateway role: '{gateway_role}'. Must be 'admin' or 'user'"
                )
            mapping[idp_role] = gateway_role_lower
        return mapping
