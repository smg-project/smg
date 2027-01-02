use std::{collections::HashMap, time::Duration};

use clap::ValueEnum;
pub use llm_multimodal::jpeg_turbo::TurboJpegPolicy;
use openai_protocol::worker::HealthCheckConfig as ProtocolHealthCheckConfig;
pub use openai_protocol::worker::{MmProcessingMode, TransportMode};
use serde::{de, Deserialize, Deserializer, Serialize};
pub use smg_data_connector::{
    HistoryBackend, MemoryConfig, OracleConfig, PostgresConfig, RedisConfig, SchemaConfig,
};
use smg_grand_central::document::{IndexKind, PolicySpec};
use smg_service_discovery::Roles;
pub use smg_service_discovery::{
    deserialize_discovery, ConsulDiscoveryConfig, DiscoveryConfig, FileDiscoveryConfig,
    KubernetesDiscoveryConfig, SlurmDiscoveryConfig, DEFAULT_DISCOVERY_CHECK_INTERVAL_SECS,
};
pub use smg_worker::settings::{
    PdPairingMode, RetryConfig, UnhealthyRemovalScope, DEFAULT_CB_FAILURE_THRESHOLD,
    DEFAULT_CB_SUCCESS_THRESHOLD, DEFAULT_CB_TIMEOUT_DURATION_SECS,
    DEFAULT_CB_WINDOW_DURATION_SECS, DEFAULT_DRAIN_SETTLE_SECS, DEFAULT_HEALTH_CHECK_INTERVAL_SECS,
    DEFAULT_HEALTH_CHECK_TIMEOUT_SECS, DEFAULT_HEALTH_FAILURE_THRESHOLD,
    DEFAULT_HEALTH_SUCCESS_THRESHOLD, DEFAULT_ZMQ_STARTUP_TIMEOUT_SECS,
};
use smg_worker::{
    health::overload::{DEFAULT_TOKEN_USAGE_CEILING, DEFAULT_WAITING_REQUESTS},
    identity::{
        basic::{ConnectionMode, RuntimeType},
        endpoint::Endpoint,
    },
};

use super::{bounds, validation::ConfigValidator, ConfigError, ConfigResult};
use crate::{
    routers::common::pd_admission::DEFAULT_PD_ADMISSION_WAIT_SECS,
    tenant::DEFAULT_TENANT_HEADER_NAME,
};

/// The parser name that reads a model with the table its tokenizer's `response_template`
/// compiles into (see `routers::grpc::regular::symphony`): the same
/// name for `--tool-call-parser` and `--reasoning-parser`, as vLLM names it.
pub const TEMPLATE_PARSER: &str = "hf";

/// Main router configuration
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RouterConfig {
    pub mode: RoutingMode,
    #[serde(default)]
    pub connection_mode: ConnectionMode,
    /// Explicit runtime for the startup workers (`--worker-urls`), set from
    /// `--backend` when the connection mode is ZMQ. The ZMQ handshake is shared
    /// across engine runtimes, so the wire protocol cannot be probed and must
    /// be declared up front. Explicit SGLang EPD also retains the backend here
    /// to select its control protocol; other HTTP/gRPC workers auto-detect.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub startup_worker_runtime_type: Option<RuntimeType>,
    /// DP engines per registered endpoint unless its worker spec sets `dp_size`.
    /// A reported HTTP or gRPC width takes precedence.
    /// For ZMQ this is the number of engines to await on the shared sockets.
    /// With no count, the handshake awaits the declared group size (one when
    /// omitted). A DP-aware role exposes the group's individually routable ranks.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub engine_count: Option<usize>,
    /// DP engines per registered prefill endpoint, overriding the shared count.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prefill_engine_count: Option<usize>,
    /// DP engines per registered decode endpoint, overriding the shared count.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub decode_engine_count: Option<usize>,
    /// DP engines per registered encode endpoint, overriding the shared count.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub encode_engine_count: Option<usize>,
    // Legacy counts apply only to ZMQ endpoints in a mixed fleet.
    #[doc(hidden)]
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub zmq_engine_count: Option<usize>,
    #[doc(hidden)]
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub decode_zmq_engine_count: Option<usize>,
    pub policy: PolicyConfig,
    /// Token positions at which serving engines retain reusable prefix state;
    /// cache-affinity policies hash request heads at the deepest applicable
    /// boundary. Ascending; empty disables boundary-based keying.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub cache_boundaries: Vec<usize>,
    /// Per-request sticky-session routing (header keys, rid-lineage fallback).
    #[serde(default, alias = "sticky_sessions")]
    pub routing_key_override: RoutingKeyOverrideConfig,
    /// Whether, and how, a request's sticky key pins it to one engine of a
    /// grouped data-parallel worker; see [`GroupedDpSticky`].
    #[serde(default)]
    pub grouped_dp_sticky: GroupedDpSticky,
    /// How strictly PD placement pairs a prefill with a decode on their KV
    /// transfer protocol; see [`PdPairingMode`].
    #[serde(default)]
    pub pd_pairing_mode: PdPairingMode,
    pub host: String,
    pub port: u16,
    /// Dedicated port for the isolated Kubernetes liveness/readiness/health
    /// probe listener. `None` means the dedicated listener is off; the probe
    /// routes always remain available on the main `port` regardless.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub health_check_port: Option<u16>,
    /// Optional capacity thresholds for PD/EPD readiness.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pd_readiness: Option<PdReadinessConfig>,
    /// Port of the admin listener. When set, the control-plane routes (the
    /// admin, worker-registry and RL routes) are served on it, with the probe
    /// routes, and the data listener answers 404 for them. `None` keeps the
    /// control plane on the data listener.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub admin_port: Option<u16>,
    /// Bind host of the admin listener; `None` binds it on `host`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub admin_host: Option<String>,
    /// Most client connections the admin listener (`admin_port`) holds open
    /// at once, bounded as `max_connections` bounds the data listener and
    /// counted in the same `smg_http_connections_rejected_total`. `0` is no
    /// bound. The bound is the admin listener's own, so the control plane
    /// stays reachable while the data plane is saturated, and a client that
    /// reaches the admin listener cannot hold it open without limit. Needs
    /// `admin_port` (the validator refuses the bound without it). Probes on
    /// the admin port fall under the bound like any connection;
    /// `health_check_port` is the listener no bound covers.
    #[serde(default)]
    pub admin_max_connections: usize,
    /// Explicit async runtime worker-thread count. `None` uses tokio's default
    /// (`available_parallelism()`), which already honors the cgroup CPU quota on
    /// Rust 1.95+ and is therefore container-aware. `Some` pins a count from 1
    /// to [`RUNTIME_WORKER_THREADS_CEILING`](crate::config::RUNTIME_WORKER_THREADS_CEILING),
    /// the same on every host: the runtime builder panics on 0, and a count
    /// above the ceiling is a typo or a misread unit, each thread a stack and
    /// a wake-up for nothing, so `ConfigValidator` refuses both, naming the
    /// ceiling. A count above
    /// [`RUNTIME_WORKER_THREADS_PER_CPU`](crate::config::RUNTIME_WORKER_THREADS_PER_CPU)
    /// x the CPUs available to the process is served with a warning at
    /// start-up (a worker thread beyond the CPUs only waits for one).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub runtime_worker_threads: Option<usize>,
    pub max_payload_size: usize,
    /// Most bytes the router may hold for a request it buffers only to keep
    /// it retryable; a larger eligible request streams to the worker verbatim
    /// and forfeits router-level retries. Requests the router must parse buffer
    /// regardless, bounded by `max_payload_size`. This also bounds the
    /// transcription audio held for one resend after a pre-response connection
    /// failure and for the retries that take a failed transcription to another
    /// worker; `0` disables both kinds of buffering.
    #[serde(default = "default_max_buffered_request_bytes")]
    pub max_buffered_request_bytes: u64,
    /// Abort a streamed request body once the upstream sender has waited on
    /// the client for this many seconds (408). The clock pauses while the
    /// worker applies backpressure, so a slow worker read never trips it.
    /// `0` disables the watchdog.
    #[serde(default = "default_stream_body_stall_timeout_secs")]
    pub stream_body_stall_timeout_secs: u64,
    /// Close a connection that has not delivered a complete request head
    /// within this many seconds of being accepted, and a keep-alive
    /// connection whose next request head stalls for this long after its
    /// first byte. `0` disables the bound.
    #[serde(default = "default_header_read_timeout_secs")]
    pub header_read_timeout_secs: u64,
    /// Close a keep-alive connection that has had no request in flight for
    /// this many seconds; an open streaming response counts as in flight.
    /// The bound starts with the connection's first request: a connection
    /// that never sends one is bounded by `header_read_timeout_secs` alone.
    /// Keep it above the idle timeout of any proxy or load balancer in front
    /// of the gateway, so that side closes an idle connection first; otherwise
    /// a request can be sent on a connection the gateway is closing and fail
    /// with a reset. A connection the proxy opened ahead of time and never
    /// used is bounded by `header_read_timeout_secs` instead: keep the proxy's
    /// idle timeout under that too, or do not pre-open. `0` keeps idle
    /// connections until the client closes them.
    #[serde(default = "default_idle_connection_timeout_secs")]
    pub idle_connection_timeout_secs: u64,
    /// HTTP/2 receive credit shared by all streams on a data connection. Omit for Hyper's default.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub http2_connection_window_bytes: Option<u32>,
    /// Most client connections the data listener holds open at once, counted
    /// from accept to close (idle keep-alive connections, connections inside
    /// a TLS handshake and upgraded connections included). A connection
    /// beyond the bound is closed at once, before any TLS handshake and
    /// without a response, and counted in
    /// `smg_http_connections_rejected_total`. Probes on the data port fall
    /// under the bound like any connection; `health_check_port` is the
    /// listener no bound covers. The admin listener (`admin_port`) is outside
    /// this bound, so the control plane stays reachable while the data plane
    /// is saturated, and inside its own, `admin_max_connections`. `0` is no
    /// bound.
    #[serde(default)]
    pub max_connections: usize,
    /// Enable authenticated, ephemeral Responses WebSocket sessions.
    #[serde(default)]
    pub enable_responses_websocket: bool,
    /// Seconds a request may take: the read of its body overall (`408` past
    /// it), and each attempt at an HTTP worker from its dispatch to its last
    /// message (`504` `call_upstream_timeout` past it; on a stream, the error
    /// event that ends it). That `504` is the request's answer, not replayed;
    /// a worker's own pool `timeout_secs` takes this value's place, on an
    /// HTTP worker and on a ZMQ worker's link, whose streams carry the same
    /// bound. A request to a gRPC worker is bounded by
    /// `grpc_request_timeout_secs` instead. Must be > 0.
    pub request_timeout_secs: u64,
    /// Seconds a request to a gRPC worker may take, from its dispatch to its
    /// last message: past it the attempt ends with `504`
    /// `call_upstream_timeout` (on a stream, the error event that ends it),
    /// the call to the worker is dropped, which cancels the request on the
    /// worker, and that `504` is the request's answer, not replayed. `0` arms
    /// no deadline, and is the default: the bound is opt-in.
    #[serde(default)]
    pub grpc_request_timeout_secs: u64,
    /// Seconds of upstream silence after which an open SSE stream carries a
    /// keep-alive frame (an SSE comment; the `ping` event on the Messages
    /// API), so an idle-timeout proxy does not cut a stream that is waiting
    /// on a long prefill. Nothing is sent while frames flow. `0` sends none.
    #[serde(default = "default_sse_keepalive_secs")]
    pub sse_keepalive_secs: u64,
    /// Idle timeout for pooled upstream connections. Must stay below the
    /// backend HTTP server's keep-alive timeout (the engines default to
    /// 5s), or the pool hands out connections the server has already closed
    /// and non-idempotent sends fail. `0` keeps idle connections forever.
    /// While a nonzero value is below the interval the load monitor polls a
    /// worker at ([`Self::load_monitor_interval`], unless a worker of its
    /// group sets `WorkerSpec.load_monitor_interval_secs`), an idle HTTP
    /// worker is connected anew for every load poll; where the server's
    /// keep-alive can be raised above that interval, a value between the two
    /// keeps the connection.
    #[serde(default = "default_upstream_pool_idle_timeout_secs")]
    pub upstream_pool_idle_timeout_secs: u64,
    pub worker_startup_timeout_secs: u64,
    /// Grace period before the first worker-startup check fires. The engine is
    /// left alone for this long, then polled every
    /// `worker_startup_check_interval_secs`.
    #[serde(default)]
    pub worker_startup_delay_secs: u64,
    pub worker_startup_check_interval_secs: u64,
    /// Seconds any one stage of a ZMQ engine's startup handshake (its HELLO,
    /// its READY, its registration on the input socket) may stay silent
    /// before the gateway gives the handshake up and binds again. The gateway
    /// did not launch the engine and sees no sign of life from it beside the
    /// wire, so this bound alone must cover the engine's init between its
    /// HELLO and its READY: a large model's weights, KV-cache profiling and
    /// graph capture take minutes to the better part of an hour. An engine
    /// says HELLO once and READY once, so a bound shorter than its init
    /// strands it; `worker_startup_timeout_secs` bounds registration, not this.
    #[serde(default = "default_zmq_startup_timeout_secs")]
    pub zmq_startup_timeout_secs: u64,
    /// Control-plane job queue: max pending jobs. Size to fleet scale so a
    /// discovery reconcile pass can enqueue every worker without blocking.
    #[serde(default = "default_job_queue_capacity")]
    pub job_queue_capacity: usize,
    /// Control-plane job queue: max jobs dispatched concurrently.
    #[serde(default = "default_job_queue_concurrency")]
    pub job_queue_concurrency: usize,
    #[serde(default = "default_load_monitor_interval_secs")]
    pub load_monitor_interval_secs: u64,
    /// The load monitor's interval in milliseconds, 100 at the least. When
    /// set it is the interval, and `load_monitor_interval_secs` is not read
    /// for it. The overload shed's Retry-After stays whole seconds: this
    /// value raised to the next one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub load_monitor_interval_ms: Option<u64>,
    /// Seconds without any contact from a worker (a load poll, a health probe,
    /// a KV event, a response) after which a transport failure excludes it
    /// from routing; the first successful contact re-admits it.
    #[serde(default = "default_worker_stall_secs")]
    pub worker_stall_secs: u64,
    /// Seconds without a token or a completion from a worker that still
    /// answers polls, with requests in flight and a growing queue, after which
    /// new requests stop being routed to it until it makes progress. The same
    /// bound, with twice the prefill time the side's prompt needs behind the
    /// worker's backlog, caps how long a disaggregated prefill side may
    /// produce nothing, with its worker answering no other side, before its
    /// request fails over to another prefill worker (a worker whose current
    /// run of prompts has not answered yet is given the time its backlog
    /// takes instead, two minutes at most, the side keeping its decode
    /// admission room); on the parallel dispatch shape it must cover the
    /// decode-side wait a side's first response may see.
    #[serde(default = "default_worker_wedge_secs")]
    pub worker_wedge_secs: u64,
    /// Seconds without any contact from a worker whose KV-event stream pushes
    /// load records, after which it is excluded from routing as unreachable
    /// until it is heard from again; workers that never pushed a record are
    /// not judged by it. 0 disables the rule.
    #[serde(default = "default_worker_stale_secs")]
    pub worker_stale_secs: u64,
    /// Warm-up slice for cache-aware routing: for this many seconds after a
    /// worker becomes routable, until its index has grown by
    /// `worker_warmup_blocks` blocks, one cache miss in `1 / share` goes to it.
    #[serde(default = "default_worker_warmup_secs")]
    pub worker_warmup_secs: u64,
    /// The share of cache misses offered to warming workers: a finite value
    /// from 0.0 to 1.0.
    #[serde(default = "default_worker_warmup_share")]
    pub worker_warmup_share: f32,
    #[serde(default = "default_worker_warmup_blocks")]
    pub worker_warmup_blocks: usize,
    /// A worker whose index holds less than this share of the fleet's level
    /// (the median over healthy workers), or nothing, is thin and receives
    /// the warm-up slice until it has grown by `worker_warmup_blocks`,
    /// whatever emptied it (a resync after a publisher restart, an
    /// out-of-range or data-loss resubscription, an engine that came back
    /// empty). A finite value from 0.0 to 1.0; 0 keeps the age rule alone.
    #[serde(default = "default_worker_warmup_thin_ratio")]
    pub worker_warmup_thin_ratio: f32,
    /// One cache hit in this many is diverted to a thin worker although
    /// another worker holds its prefix, so an index emptied by a resync
    /// refills on a workload where every request has a holder; shallow
    /// overlaps first, never while the thin worker has a request in flight
    /// (unless its last diversion is older than two seconds), until its
    /// index crosses `worker_warmup_thin_ratio` of the fleet's level. 0
    /// disables.
    #[serde(default = "default_worker_warmup_divert_every")]
    pub worker_warmup_divert_every: u64,
    /// How long a disaggregated (PD) dispatch waits for a slot in the decode
    /// engine's running window before shedding. Must stay well under the
    /// engine's bootstrap deadline (120s on one engine): a request that waits
    /// out this budget and then dispatches still has the whole deadline ahead
    /// of it. `0` sheds immediately instead of waiting. Ignored for engines
    /// that report no running window.
    #[serde(default = "default_pd_admission_wait_secs")]
    pub pd_admission_wait_secs: u64,
    /// Leave PD admission to the decode engine even when it reports a running window.
    #[serde(default)]
    pub disable_pd_admission: bool,
    /// Restore the conditional load-monitor poll gate: only poll worker groups
    /// when a load-aware routing policy, `engine_metrics`, or overload
    /// protection needs the data. Default `false` — the monitor polls every
    /// group unconditionally from registration onward. A load-aware policy is
    /// always fed regardless of this flag.
    #[serde(default)]
    pub disable_load_monitoring: bool,
    /// Absolute worker overload protection, on by default. A worker whose load
    /// report is at or above either threshold below is left out of routing
    /// while another worker is under them; when every worker is over them the
    /// request goes to the least-loaded one (see `worker_overload_shed` for
    /// refusing instead). Unless `worker_overload_shed` is set, a
    /// cache-aware prefill pool of gRPC and HTTP prefill/decode pair
    /// placement is not steered by them: its spill gate balances it; nor is
    /// a regular request that consistent_hashing places by its routing key,
    /// which stays on its ring owner.
    /// Evaluated once per ingested load report, never per request. `false`
    /// switches both gateway thresholds off; per-worker `overload` blocks on
    /// a WorkerSpec still apply.
    #[serde(default = "default_worker_overload_protection")]
    pub worker_overload_protection: bool,
    /// Queued (waiting) requests, summed across DP ranks, at or above which a
    /// worker counts as overloaded. Default 8; `null` switches this signal off.
    #[serde(default = "default_worker_overload_waiting_requests")]
    pub worker_overload_waiting_requests: Option<usize>,
    /// KV-cache token usage (0.0-1.0, averaged across DP ranks) at or above
    /// which a worker counts as overloaded — the same signal
    /// `balance_token_usage_threshold` reads, applied as an absolute per-worker
    /// ceiling instead of a fleet-relative spread. Default 0.8; `null`
    /// switches this signal off.
    #[serde(default = "default_worker_overload_token_usage")]
    pub worker_overload_token_usage: Option<f64>,
    /// Whether `(waiting_requests, token_usage)` were explicitly stated.
    #[serde(default, skip_serializing_if = "is_unstated")]
    pub worker_overload_stated: (bool, bool),
    /// Refuse a request with a 503 (`worker_overload_protection_shed`,
    /// Retry-After the poll interval) when every worker it could use is
    /// overloaded, instead of steering it to the least-loaded one (or, for a
    /// cache-aware prefill pool or a regular request that consistent_hashing
    /// places by its routing key, placing it by its policy). Off by
    /// default: a fleet that is uniformly over the thresholds is still a
    /// fleet, and the dispatch-time re-check that sheds a worker flagged
    /// between selection and dispatch is part of the same opt-in.
    #[serde(default)]
    pub worker_overload_shed: bool,
    /// Force `GetLoads` polling for `smg_engine_*` gauges even when no
    /// load-aware routing policy is active. Successful routing-owned polls are
    /// always re-exported without an additional Engine RPC. A worker whose
    /// KV-event stream pushes its load feeds the gauges from those records
    /// and is not polled while they flow; the poll is its fallback.
    #[serde(default)]
    pub engine_metrics: bool,
    /// Global multimodal tensor transport mode (`inline` | `shm` | `auto` | `rdma`).
    /// Per-worker `WorkerSpec.multimodal_tensor_transport` overrides this, but
    /// only this setting (or the legacy `mm_pixel_rdma`) turns the RDMA lane
    /// on; when unset, falls back to `SMG_MM_TENSOR_TRANSPORT`, then `inline`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub multimodal_tensor_transport: Option<TransportMode>,
    /// Global minimum multimodal tensor size (bytes) before SHM transport is used.
    /// Per-worker `WorkerSpec.multimodal_shm_min_bytes` overrides this; falls back
    /// to `SMG_MM_SHM_MIN_BYTES`, then 64 KiB.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub multimodal_shm_min_bytes: Option<usize>,
    /// Most bytes of preprocessed media the gateway holds in flight for engines
    /// at once. A request that fits waits briefly for room, then gets 429; one
    /// larger than the whole budget gets 413 straight away. A request waiting
    /// for room still holds its media, and the queue is capped at one budget
    /// as well, so size memory for about twice this value. Unset leaves it
    /// unbounded; counted in whole KiB, so a value under 1024 (one 1 KiB unit,
    /// zero included) is refused rather than read as unset.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub multimodal_max_inflight_bytes: Option<usize>,
    /// Per-request image-count limit applied to every model, replacing each
    /// spec's built-in limit; beats `SMG_IMAGE_MAX_COUNT`. Unset keeps spec limits.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mm_per_request_image_limit: Option<usize>,
    /// Where media for one engine's gRPC workers is fetched and preprocessed (`auto` |
    /// `router` | `worker`); when unset, falls back to `SMG_MM_PROCESSING`,
    /// then `auto`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mm_processing: Option<MmProcessingMode>,
    /// Host-DRAM budget (MiB) for router-side preprocessed media; when unset,
    /// falls back to `SMG_MM_PIXEL_CACHE_MB`, then 0 (no cache).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mm_pixel_cache_mb: Option<usize>,
    /// Serve cached pixels over RDMA (the legacy switch; `multimodal_tensor_transport
    /// = rdma` is the first-class one); when unset, falls back to `SMG_MM_PIXEL_RDMA`.
    #[serde(default)]
    pub mm_pixel_rdma: bool,
    /// Hosts the router's own media pipeline may fetch client-supplied media
    /// URLs from, by name, every redirect hop included; unset (or empty)
    /// allows any host the address policy passes.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mm_allowed_media_domains: Option<Vec<String>>,
    /// Allow client-supplied media URLs that name or resolve to a loopback,
    /// link-local or private address (a deployment whose media origin is
    /// internal); off, such URLs are refused before anything is connected.
    /// When unset, falls back to `SMG_MM_ALLOW_PRIVATE_MEDIA_HOSTS`.
    #[serde(default)]
    pub mm_allow_private_media_hosts: bool,
    /// What the router's own media pipeline does when libjpeg-turbo cannot be
    /// loaded (`prefer` | `require`): `prefer` decodes JPEGs with the
    /// pure-Rust decoder, whose pixels differ from the reference decoder's by
    /// a few levels, behind one warning at start-up; `require` stops start-up
    /// instead. When unset, falls back to `SMG_MM_TURBOJPEG`, then `prefer`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mm_turbojpeg: Option<TurboJpegPolicy>,
    /// Video download timeout in milliseconds; positive. Falls back to
    /// `SMG_MM_VIDEO_FETCH_TIMEOUT_MS`, then 30000.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mm_video_fetch_timeout_ms: Option<u64>,
    /// Image/audio download timeout in milliseconds; positive. Falls back to
    /// `SMG_MM_FETCH_TIMEOUT_MS`, then 10000.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mm_fetch_timeout_ms: Option<u64>,
    /// Maximum retries for transient media URL fetch failures (`0` disables
    /// retries). Falls back to `SMG_MM_FETCH_MAX_RETRIES`, then 0.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mm_fetch_max_retries: Option<u32>,
    /// Initial exponential backoff delay before the first media URL fetch
    /// retry, in milliseconds; positive. Falls back to
    /// `SMG_MM_FETCH_INITIAL_BACKOFF_MS`, then 50.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mm_fetch_initial_backoff_ms: Option<u64>,
    /// Maximum exponential backoff delay between media URL fetch retries, in
    /// milliseconds; positive and >= initial backoff. Falls back to
    /// `SMG_MM_FETCH_MAX_BACKOFF_MS`, then 5000.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mm_fetch_max_backoff_ms: Option<u64>,
    /// Listener IP for the RDMA metadata exchange, a plain IPv4 or IPv6 address
    /// (the workers connect to it as written, so `ConfigValidator` refuses
    /// anything else); when unset, falls back to `SMG_RDMA_LISTEN_IP`, and
    /// without either the lane stays on the inline path.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rdma_listen_ip: Option<String>,
    /// Full-TTL override (seconds) for leased RDMA pixel slots; when unset, falls
    /// back to `SMG_RDMA_SLOT_TTL_S`, then the TTL derived from the worker's hold.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rdma_slot_ttl_s: Option<u64>,
    /// Emit per-request multimodal timing at INFO; when unset, falls back to
    /// `SMG_LOG_MM_TIMING`.
    #[serde(default)]
    pub log_mm_timing: bool,
    /// Deprecated global switch, accepted and ignored. Start-up warns when it is set.
    #[serde(default)]
    pub dp_aware: bool,
    /// Register one worker per routable data-parallel rank for the prefill pool.
    #[serde(default = "default_role_dp_aware")]
    pub prefill_dp_aware: bool,
    /// Register one worker per routable data-parallel rank for the decode pool.
    #[serde(default = "default_role_dp_aware")]
    pub decode_dp_aware: bool,
    /// Register one worker per routable data-parallel rank for the encode pool.
    #[serde(default = "default_role_dp_aware")]
    pub encode_dp_aware: bool,
    #[serde(default)]
    pub dp_minimum_tokens_scheduler: bool,
    pub api_key: Option<String>,
    /// Per-tenant API keys for serving-path auth, layered on top of
    /// `api_key` rather than replacing it. Stored responses and conversations
    /// are scoped to the tenant that created them (see
    /// [`TenantResolutionConfig`]).
    #[serde(default)]
    pub tenant_api_keys: Vec<TenantApiKeyEntry>,
    #[serde(default, deserialize_with = "deserialize_discovery")]
    pub discovery: Option<DiscoveryConfig>,
    pub metrics: Option<MetricsConfig>,
    pub trace_config: Option<TraceConfig>,
    /// Directory for the gateway's log files, created at logging start-up
    /// when missing; an existing path must be a directory the gateway can
    /// write, a missing one must sit under such a directory (checked at
    /// configuration validation, which creates nothing). `None` logs to the
    /// console only.
    pub log_dir: Option<String>,
    pub log_level: Option<String>,
    /// The optional fields of the access-log record, each written once it is
    /// listed here; empty (the default) keeps the record's fields as they
    /// have always been, so nothing that reads the log changes.
    #[serde(default)]
    pub access_log_fields: Vec<AccessLogField>,
    /// Include the worker address in the x-smg-routed-worker-id response header.
    /// The access log can record the worker independently with `access_log_fields`.
    #[serde(default)]
    pub debug_headers: bool,
    /// Directory for the heap profiles `POST /heap_profile` writes, on a
    /// build with the `jemalloc-profiling` feature; unset, the route
    /// answers 404.
    #[serde(default)]
    pub jemalloc_prof_dir: Option<String>,
    pub request_id_headers: Option<Vec<String>>,
    #[serde(default)]
    pub storage_context_headers: HashMap<String, String>,
    #[serde(default)]
    pub tenant_resolution: TenantResolutionConfig,
    /// Standing-concurrency cap; permits last through streaming responses.
    /// Negative values (default -1) bound single-model fleets to 90% of healthy
    /// servers' `max_running_requests` per gateway (unstated peers take the
    /// reporting mean; fallback 1024/core, min 4096, when none reports,
    /// multi-model, or labeled pools; disabled process-wide while any bound scheduler holds); 0 = off.
    pub max_concurrent_requests: i32,
    /// Pending-request queue depth when the concurrency bound is full (`0` = no queue).
    /// `None` defaults to `10` when `uses_auto_admission_bound()` holds and `100` otherwise.
    #[serde(default)]
    pub queue_size: Option<usize>,
    /// Longest a request may wait inside the gateway: in the admission queue,
    /// and, in the gRPC router, from its admission (its acceptance without an
    /// admission layer) to worker selection: a request still ahead of
    /// selection after this long is refused with a 503, once per request.
    pub queue_timeout_secs: u64,
    /// Maximum in-flight Prefill requests per worker in PD or EPD mode.
    /// A non-positive value disables the limit.
    /// Refused beside a supplied `policy_spec`, with the two queue settings below.
    #[serde(default = "default_disabled_limit")]
    pub prefill_max_inflight_requests_per_worker: i32,
    /// Maximum number of PD requests waiting for Prefill admission.
    /// `None` applies the built-in default when admission is enabled.
    #[serde(default)]
    pub prefill_queue_size: Option<usize>,
    /// Maximum time a PD request may wait for Prefill admission.
    /// `None` applies the built-in default when admission is enabled.
    #[serde(default)]
    pub prefill_queue_timeout_secs: Option<u64>,
    /// Sustained admission rate (requests per second), bursting up to
    /// `max_concurrent_requests`, which keeps bounding standing concurrency except under a negative
    /// value (default -1) beside a scheduler. Unset or 0 = no rate limit.
    pub rate_limit_tokens_per_second: Option<i32>,
    /// Most Responses API requests with `background: true` in flight at
    /// once; one beyond answers 429. 0 switches background mode off: such
    /// requests then run in the foreground, as every other request does.
    #[serde(default = "default_max_background_responses")]
    pub max_background_responses: usize,
    /// Enable the priority-aware admission scheduler. When false (default),
    /// the legacy concurrency-limit middleware stays wired — zero behavior
    /// change for existing deployments. Refused where Grand Central places
    /// this gateway's requests by the document of its own flags (no spec is
    /// supplied and no controller is followed) and those flags make a pair
    /// wait (`ConfigValidator::validate_scheduler_beside_a_waiting_pair`).
    #[serde(default)]
    pub priority_scheduler_enabled: bool,
    /// Max priority class applied to tenants not listed in the scheduler
    /// YAML (`system` | `interactive` | `default` | `bulk`).
    #[serde(default = "default_priority_scheduler_max_class")]
    pub priority_scheduler_default_max_class: String,
    /// Optional path to the priority-scheduler YAML (per-class + per-tenant
    /// overrides). Absent → built-in defaults, empty tenant policy map. With
    /// the scheduler enabled, a file that cannot be read, parsed or validated
    /// is a configuration error (`ConfigValidator`), not a fallback to the
    /// legacy admission.
    #[serde(default)]
    pub priority_scheduler_config: Option<String>,
    /// Cap on the distinct tenants the scheduler's clamp and unknown-priority
    /// counters keep as `tenant` series of their own (the first N seen; the
    /// remainder bucket under `tenant="other"`).
    #[serde(default = "default_priority_scheduler_tenant_metric_top_n")]
    pub priority_scheduler_tenant_metric_top_n: u32,
    /// Enable per-tenant LLM token/request rate limiting. When false
    /// (default), no rate limiter is constructed — zero behavior change
    /// for existing deployments.
    #[serde(default)]
    pub tenant_rate_limit_enabled: bool,
    /// Path to the tenant-rate-limit YAML (default + per-tenant policies,
    /// optionally further restricted per-model). Required when
    /// `tenant_rate_limit_enabled` is true.
    #[serde(default)]
    pub tenant_rate_limit_config: Option<String>,
    /// Report worker-reported token usage by authenticated tenant on the HTTP
    /// worker path (Prometheus metrics, default: false).
    #[serde(default)]
    pub tenant_token_metrics_enabled: bool,
    pub cors_allowed_origins: Vec<String>,
    pub retry: RetryConfig,
    pub circuit_breaker: CircuitBreakerConfig,
    /// When true, overrides retry.max_retries to 1
    #[serde(default)]
    pub disable_retries: bool,
    /// When true, overrides circuit_breaker.failure_threshold to u32::MAX
    #[serde(default)]
    pub disable_circuit_breaker: bool,
    pub health_check: HealthCheckConfig,
    #[serde(default)]
    pub enable_igw: bool,
    /// RL control plane (`/v1/rl/*`); inert unless `rl.enabled`.
    #[serde(default)]
    pub rl: smg_rl::RlConfig,
    /// Can be a HuggingFace model ID or local path. A local path (absolute,
    /// explicitly relative, or present on disk) that exists must hold a
    /// tokenizer layout at configuration validation; one that does not exist
    /// is left to the worker fallback where a gRPC worker can still register
    /// (gRPC worker URLs, IGW mode, worker discovery) and refused otherwise;
    /// a model ID is fetched lazily. Not read as a tokenizer
    /// source when `tokenizer_path` is set; not checked with
    /// `disable_tokenizer_autoload`.
    pub model_path: Option<String>,
    /// Overrides model_path tokenizer if provided; the same rule applies.
    pub tokenizer_path: Option<String>,
    /// Path of the chat template file: must exist, be readable and not be
    /// empty at configuration validation.
    pub chat_template: Option<String>,
    /// Allow Python chat rendering from tokenizer_path or, if unset, model_path.
    #[serde(default)]
    pub trust_remote_code: bool,
    /// Alias → canonical model ID map. At worker creation, every alias whose
    /// canonical ID equals the worker's model ID is added to that model's
    /// `ModelCard.aliases`. This is the configuration entry for deployments
    /// whose workers are registered automatically (startup URLs or Kubernetes
    /// service discovery), where no caller supplies a `ModelCard` by hand.
    /// Lookup stays case-sensitive; entries name exact client-sent strings.
    #[serde(default, skip_serializing_if = "HashMap::is_empty")]
    pub model_aliases: HashMap<String, String>,
    /// Disable automatic tokenizer loading at startup and worker registration
    #[serde(default)]
    pub disable_tokenizer_autoload: bool,
    #[serde(default = "default_history_backend")]
    pub history_backend: HistoryBackend,
    /// Required when history_backend = "oracle"
    #[serde(skip_serializing_if = "Option::is_none")]
    pub oracle: Option<OracleConfig>,
    /// Required when history_backend = "postgres"
    #[serde(skip_serializing_if = "Option::is_none")]
    pub postgres: Option<PostgresConfig>,
    /// Required when history_backend = "redis"
    #[serde(skip_serializing_if = "Option::is_none")]
    pub redis: Option<RedisConfig>,
    /// Bounds of the memory history backend (`history_backend = "memory"`):
    /// the most stored responses and conversation items it keeps and how long
    /// it keeps a record; unset = the defaults (10,000 responses, 100,000
    /// items, one day). The Messages route's thread store, in memory under
    /// every backend but `none`, keeps at most `max_responses` turns for the same
    /// retention.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub memory: Option<MemoryConfig>,
    /// For reasoning models (e.g., deepseek-r1, qwen3)
    pub reasoning_parser: Option<String>,
    /// For tool-call interactions
    pub tool_call_parser: Option<String>,
    #[serde(default)]
    pub tokenizer_cache: TokenizerCacheConfig,
    /// Server TLS certificate (PEM)
    #[serde(skip)]
    pub server_cert: Option<Vec<u8>>,
    /// Path the server TLS certificate was read from, used by
    /// `--secrets-auto-reload` to watch and reload the certificate in place
    #[serde(skip)]
    pub server_cert_path: Option<Box<str>>,
    /// Server TLS private key (PEM)
    #[serde(skip)]
    pub server_key: Option<Vec<u8>>,
    /// Path the server TLS private key was read from: the start-up check of
    /// who else can read that file names it (the key itself is `server_key`),
    /// and `--secrets-auto-reload` watches it for rotation
    #[serde(skip)]
    pub server_key_path: Option<String>,
    /// Inbound client certificate authentication (mTLS) configuration for the
    /// server HTTPS listener, boxed to keep `RouterConfig` compact inside
    /// startup futures.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub server_client_tls: Option<Box<ServerClientTlsConfig>>,
    /// Combined certificate + key in PEM format, loaded from client_cert_path and client_key_path during config creation
    #[serde(skip)]
    pub client_identity: Option<Vec<u8>>,
    /// Source paths for outbound worker TLS files (`--client-cert-path`,
    /// `--client-key-path`, `--ca-cert-paths`) used for file-permission checks
    /// and hot reload under `--secrets-auto-reload`. Boxed to keep
    /// `RouterConfig` compact when worker TLS files are unset.
    #[serde(skip)]
    pub worker_tls_source_paths: Option<Box<WorkerTlsSourcePaths>>,
    /// PEM format, loaded from ca_cert_paths during config creation
    #[serde(default)]
    pub ca_certificates: Vec<Vec<u8>>,
    /// Speak HTTP/2 to workers via prior knowledge (h2c on cleartext) on all
    /// engine-directed connections — request dispatch and health/probe traffic
    /// alike — multiplexing every request to a worker over one connection
    /// instead of one TCP connection per in-flight request. Negotiated per
    /// worker at registration: a worker that does not answer HTTP/2 stays on
    /// HTTP/1.1. `http_pool.http2` on a worker spec pins the version instead.
    #[serde(default)]
    pub upstream_http2: bool,
    /// Loaded from mcp_config_path during config creation
    #[serde(skip)]
    pub mcp_config: Option<smg_mcp::McpConfig>,
    /// Enable WASM support
    #[serde(default)]
    pub enable_wasm: bool,
    /// Path to a WASM component implementing storage hooks.
    /// When set, wraps all storage backends with hook-based interceptors.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub storage_hook_wasm_path: Option<String>,
    /// Use Grand Central instead of the classic policies.
    #[serde(default = "default_grand_central")]
    pub grand_central: bool,
    /// Policy file in place of the routing settings. Requires Grand Central.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub policy_spec_path: Option<String>,
    /// Policy from `policy_spec_path` or the host. Requires Grand Central.
    #[serde(skip)]
    pub policy_spec: Option<PolicySpec>,
    /// The controller's gateway listeners as a comma-separated list of
    /// `host:port` addresses in the order to try them. The gateway
    /// follows the controller's worker list in place of workers of its own.
    /// Requires Grand Central.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub grand_central_address: Option<String>,
    /// Milliseconds per controller answer, from 1 to 50. Defaults to 5.
    #[serde(default = "bounds::default_answer_wait_ms")]
    #[serde(deserialize_with = "bounds::read_answer_wait_ms")]
    pub grand_central_answer_wait_ms: i64,
    /// PEM file with the sole TLS root. Requires `grand_central_address`. Omit for plain text.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub grand_central_ca_cert_path: Option<String>,
    /// Client certificate (PEM) for controller mTLS. Requires key and CA paths.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub grand_central_client_cert_path: Option<String>,
    /// Client private key (PEM) for controller mTLS. Requires cert and CA paths.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub grand_central_client_key_path: Option<String>,
    /// Native Kubernetes Gateway API & GAIE InferencePool gateway mode
    /// configuration (opt-in behind the `gateway-api` Cargo feature).
    #[cfg(feature = "gateway-api")]
    #[serde(default)]
    pub gateway_api: crate::gateway_api::GatewayApiConfig,
}

/// A file-backed CA bundle tracked for hot reload together with the BLAKE3
/// digest of the PEM bytes loaded from it at config construction time.
///
/// Requiring the load-time digest on every file-backed CA source preserves
/// provenance across path renames, symlink aliases, `ca_certificates`
/// reordering, post-build registrations, and startup-time file rotations
/// without parallel-vector drift or filesystem re-reads during reloader setup.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WorkerTlsCaSource {
    /// Filesystem path watched and re-read on `--secrets-auto-reload`.
    pub path: String,
    /// BLAKE3 digest of the PEM bytes loaded from `path` into
    /// `RouterConfig::ca_certificates`.
    pub loaded_digest: [u8; 32],
}

impl WorkerTlsCaSource {
    /// Record a file-backed CA source together with the PEM bytes loaded from
    /// it.
    pub fn new(path: impl Into<String>, loaded_pem: &[u8]) -> Self {
        Self {
            path: path.into(),
            loaded_digest: *blake3::hash(loaded_pem).as_bytes(),
        }
    }
}

/// Source paths for outbound worker TLS files (`--client-cert-path`,
/// `--client-key-path`, `--ca-cert-paths`) loaded by
/// [`crate::config::RouterConfigBuilder`].
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct WorkerTlsSourcePaths {
    /// Path the mTLS client certificate was read from.
    pub client_cert_path: Option<String>,
    /// Path the mTLS client private key was read from.
    pub client_key_path: Option<String>,
    /// File-backed CA certificate sources (`path` + required load-time digest).
    pub ca_certs: Vec<WorkerTlsCaSource>,
}

/// Capacity threshold for one PD role.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct ReadinessRoleConfig {
    /// Desired fleet size used as the stable percentage denominator. It
    /// enables no percentage gate unless `min_healthy_percent` is also set.
    /// `min_healthy_workers` may not exceed it.
    pub expected_workers: Option<usize>,
    /// Absolute safety floor, independent of the percentage threshold.
    pub min_healthy_workers: usize,
    /// Minimum healthy percentage of `expected_workers`.
    pub min_healthy_percent: Option<u8>,
}

impl Default for ReadinessRoleConfig {
    /// Preserve the one-healthy-worker requirement without a percentage gate.
    fn default() -> Self {
        Self {
            expected_workers: None,
            min_healthy_workers: 1,
            min_healthy_percent: None,
        }
    }
}

impl ReadinessRoleConfig {
    /// Effective number of healthy workers required for this role.
    pub fn required_workers(self) -> usize {
        let percentage_required =
            self.expected_workers
                .zip(self.min_healthy_percent)
                .map_or(0, |(expected, percent)| {
                    let percent = usize::from(percent);
                    (expected / 100) * percent + ((expected % 100) * percent).div_ceil(100)
                });
        self.min_healthy_workers.max(percentage_required)
    }
}

/// Independent readiness thresholds for the two PD pipeline roles.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct PdReadinessConfig {
    pub prefill: ReadinessRoleConfig,
    pub decode: ReadinessRoleConfig,
}

/// How a request's tenant is resolved on the serving path. The tenant scopes
/// the stored state: a response or conversation created under a tenant (a
/// trusted tenant header, a tenant API key) is read, continued, written into
/// and deleted by that tenant only; another tenant's id answers 404. A record
/// stored without a tenant identity (no tenant resolution configured, a caller
/// known by its address only, records from before tenants were stored) stays
/// readable by every caller.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(default)]
pub struct TenantResolutionConfig {
    pub trust_tenant_header: bool,
    pub tenant_header_name: String,
}

/// A single tenant-scoped API key for serving-path authentication.
#[derive(Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct TenantApiKeyEntry {
    /// Resolves to tenant key `auth:<tenant_id>`, e.g. `team-red`.
    pub tenant_id: String,
    pub key: String,
}

impl std::fmt::Debug for TenantApiKeyEntry {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TenantApiKeyEntry")
            .field("tenant_id", &self.tenant_id)
            .field("key", &"<redacted>")
            .finish()
    }
}

impl Default for TenantResolutionConfig {
    fn default() -> Self {
        Self {
            trust_tenant_header: false,
            tenant_header_name: DEFAULT_TENANT_HEADER_NAME.to_string(),
        }
    }
}

/// An optional field of the access-log record (`access_log_fields`). The
/// record always carries the request's method, path, version, request id,
/// status and latency; each field here is written once it is selected, under
/// the name the variant spells in `snake_case`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AccessLogField {
    /// The address the request came in from, `ip:port`: the TCP peer, which
    /// is a proxy's address when one sits in front of the gateway.
    ClientAddr,
    /// The `X-Forwarded-For` header as the request carried it, unverified,
    /// every field line of it joined with `, ` (a proxy may add a line of
    /// its own rather than append to the client's): the gateway keeps no
    /// list of trusted proxies, so it never folds this into `client_addr`;
    /// the reader decides which hop to believe.
    ForwardedFor,
    /// The `User-Agent` header, its first 256 bytes.
    UserAgent,
    /// The caller's tenant as the serving path resolved it: `auth:<tenant>`,
    /// `header:<tenant>`, `ip:<address>` or `anonymous`.
    Tenant,
    /// The key the request authenticated with, by its fingerprint (the first
    /// 16 hex digits of the key's SHA-256), never the key itself.
    KeyId,
    /// The bytes of the request body the handler read.
    RequestBytes,
    /// The bytes of the response body: `response_bytes` is its length, the
    /// declared one on the finish line or the count at a streamed body's
    /// end; a body that ended early (a client that left, a stream that
    /// failed) has the bytes out so far on that line as
    /// `response_bytes_sent`, a key of its own, so the length is never
    /// recorded twice. A streamed body's end line is written after the
    /// output was read, so it also carries what the request learned while
    /// it streamed: the `symphony.*` fields of an output the Symphony reader
    /// did not read clean, which the finish line of a stream goes out too
    /// early to carry.
    ResponseBytes,
    /// The worker the request was routed to.
    Worker,
}

impl AccessLogField {
    /// Every field, in the order the configuration documents them.
    pub const ALL: [Self; 8] = [
        Self::ClientAddr,
        Self::ForwardedFor,
        Self::UserAgent,
        Self::Tenant,
        Self::KeyId,
        Self::RequestBytes,
        Self::ResponseBytes,
        Self::Worker,
    ];

    /// The field's name: its key in the record and its spelling in the
    /// configuration.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::ClientAddr => "client_addr",
            Self::ForwardedFor => "forwarded_for",
            Self::UserAgent => "user_agent",
            Self::Tenant => "tenant",
            Self::KeyId => "key_id",
            Self::RequestBytes => "request_bytes",
            Self::ResponseBytes => "response_bytes",
            Self::Worker => "worker",
        }
    }

    /// The field `name` spells (as [`Self::as_str`] spells it).
    #[must_use]
    pub fn parse(name: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|field| field.as_str() == name)
    }
}

impl std::fmt::Display for AccessLogField {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

impl std::str::FromStr for AccessLogField {
    type Err = String;

    fn from_str(name: &str) -> Result<Self, Self::Err> {
        Self::parse(name.trim()).ok_or_else(|| {
            let known: Vec<&str> = Self::ALL.iter().map(|field| field.as_str()).collect();
            format!(
                "unknown access log field '{name}' (expected one of {})",
                known.join(", ")
            )
        })
    }
}

/// Tokenizer cache configuration
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct TokenizerCacheConfig {
    /// Whole-string exact match cache
    #[serde(default = "default_enable_l0")]
    pub enable_l0: bool,
    #[serde(default = "default_l0_max_entries")]
    pub l0_max_entries: usize,
    /// Byte budget of the L0 cache (texts, ids and per-entry overhead)
    #[serde(default = "default_l0_max_memory")]
    pub l0_max_memory: usize,
    /// Prefix matching at fixed boundaries
    #[serde(default = "default_enable_l1")]
    pub enable_l1: bool,
    #[serde(default = "default_l1_max_memory")]
    pub l1_max_memory: usize,
}

fn default_load_monitor_interval_secs() -> u64 {
    10
}

fn default_role_dp_aware() -> bool {
    true
}

fn default_grand_central() -> bool {
    true
}

fn default_worker_overload_protection() -> bool {
    true
}

// A serde default returns the field's type, `Option` included.
#[expect(
    clippy::unnecessary_wraps,
    reason = "serde default for an optional field"
)]
fn default_worker_overload_waiting_requests() -> Option<usize> {
    Some(DEFAULT_WAITING_REQUESTS)
}

#[expect(
    clippy::unnecessary_wraps,
    reason = "serde default for an optional field"
)]
fn default_worker_overload_token_usage() -> Option<f64> {
    Some(DEFAULT_TOKEN_USAGE_CEILING)
}

#[expect(clippy::trivially_copy_pass_by_ref, reason = "serde")]
fn is_unstated(stated: &(bool, bool)) -> bool {
    *stated == (false, false)
}

fn default_worker_stall_secs() -> u64 {
    2
}

fn default_zmq_startup_timeout_secs() -> u64 {
    DEFAULT_ZMQ_STARTUP_TIMEOUT_SECS
}

fn default_worker_wedge_secs() -> u64 {
    3
}

fn default_worker_stale_secs() -> u64 {
    15
}

fn default_worker_warmup_secs() -> u64 {
    60
}

fn default_worker_warmup_share() -> f32 {
    0.25
}

fn default_worker_warmup_blocks() -> usize {
    1024
}

fn default_worker_warmup_thin_ratio() -> f32 {
    0.5
}

fn default_worker_warmup_divert_every() -> u64 {
    8
}

fn default_pd_admission_wait_secs() -> u64 {
    DEFAULT_PD_ADMISSION_WAIT_SECS
}

const fn default_disabled_limit() -> i32 {
    -1
}

const fn default_max_background_responses() -> usize {
    1024
}

pub(crate) const DEFAULT_GRAND_CENTRAL_ANSWER_WAIT_MS: i64 = 5;
pub const DEFAULT_QUEUE_SIZE: usize = 100;
pub const DEFAULT_AUTO_BOUND_QUEUE_SIZE: usize = 10;
pub const DEFAULT_PREFILL_QUEUE_SIZE: usize = 100;
pub const DEFAULT_PREFILL_QUEUE_TIMEOUT_SECS: u64 = 60;

fn default_job_queue_capacity() -> usize {
    1000
}

fn default_job_queue_concurrency() -> usize {
    200
}

fn default_enable_l0() -> bool {
    false
}

fn default_l0_max_entries() -> usize {
    10_000
}

fn default_l0_max_memory() -> usize {
    256 * 1024 * 1024 // 256MB
}

fn default_enable_l1() -> bool {
    false
}

fn default_l1_max_memory() -> usize {
    50 * 1024 * 1024 // 50MB
}

impl TokenizerCacheConfig {
    /// Returns Some(self) if any caching is enabled, None otherwise.
    /// Use this when passing cache config to tokenizer registration workflow.
    pub fn to_option(&self) -> Option<Self> {
        if self.enable_l0 || self.enable_l1 {
            Some(self.clone())
        } else {
            None
        }
    }
}

impl Default for TokenizerCacheConfig {
    fn default() -> Self {
        Self {
            enable_l0: default_enable_l0(),
            l0_max_entries: default_l0_max_entries(),
            l0_max_memory: default_l0_max_memory(),
            enable_l1: default_enable_l1(),
            l1_max_memory: default_l1_max_memory(),
        }
    }
}

fn default_priority_scheduler_max_class() -> String {
    "default".to_string()
}

fn default_priority_scheduler_tenant_metric_top_n() -> u32 {
    32
}

fn default_history_backend() -> HistoryBackend {
    HistoryBackend::Memory
}

/// Routing mode configuration
#[derive(Clone, Serialize, Deserialize)]
#[serde(tag = "type")]
pub enum RoutingMode {
    #[serde(rename = "regular")]
    Regular { worker_urls: Vec<String> },
    #[serde(rename = "prefill_decode")]
    PrefillDecode {
        /// With optional bootstrap ports
        prefill_urls: Vec<(String, Option<u16>)>,
        decode_urls: Vec<String>,
        #[serde(skip_serializing_if = "Option::is_none")]
        prefill_policy: Option<PolicyConfig>,
        #[serde(skip_serializing_if = "Option::is_none")]
        decode_policy: Option<PolicyConfig>,
    },
    #[serde(rename = "encode_prefill_decode")]
    EncodePrefillDecode {
        /// Encode worker urls (run the vision tower); optional Mooncake
        /// bootstrap ports.
        encode_urls: Vec<(String, Option<u16>)>,
        /// Prefill worker urls with optional bootstrap ports.
        prefill_urls: Vec<(String, Option<u16>)>,
        decode_urls: Vec<String>,
        #[serde(skip_serializing_if = "Option::is_none")]
        encode_policy: Option<PolicyConfig>,
        #[serde(skip_serializing_if = "Option::is_none")]
        prefill_policy: Option<PolicyConfig>,
        #[serde(skip_serializing_if = "Option::is_none")]
        decode_policy: Option<PolicyConfig>,
    },
    #[serde(rename = "openai")]
    OpenAI { worker_urls: Vec<String> },
    #[serde(rename = "anthropic")]
    Anthropic { worker_urls: Vec<String> },
    #[serde(rename = "gemini")]
    Gemini { worker_urls: Vec<String> },
}

impl RoutingMode {
    /// The worker roles a discovery provider fills under this mode. `None`
    /// for a mode with no worker pools to fill.
    pub fn discovery_roles(&self) -> Option<Roles> {
        match self {
            RoutingMode::Regular { .. } => Some(Roles::Regular),
            RoutingMode::PrefillDecode { .. } => Some(Roles::PrefillDecode),
            RoutingMode::EncodePrefillDecode { .. } => Some(Roles::EncodePrefillDecode),
            RoutingMode::OpenAI { .. }
            | RoutingMode::Anthropic { .. }
            | RoutingMode::Gemini { .. } => None,
        }
    }

    /// This mode with every worker URL masked like [`Endpoint::redacted`]:
    /// what the start-up lines and the configuration view show.
    pub fn redacted(&self) -> Self {
        fn masked(urls: &[String]) -> Vec<String> {
            urls.iter().map(|url| Endpoint::redacted_str(url)).collect()
        }
        fn masked_with_ports(urls: &[(String, Option<u16>)]) -> Vec<(String, Option<u16>)> {
            urls.iter()
                .map(|(url, port)| (Endpoint::redacted_str(url), *port))
                .collect()
        }
        match self {
            RoutingMode::Regular { worker_urls } => RoutingMode::Regular {
                worker_urls: masked(worker_urls),
            },
            RoutingMode::PrefillDecode {
                prefill_urls,
                decode_urls,
                prefill_policy,
                decode_policy,
            } => RoutingMode::PrefillDecode {
                prefill_urls: masked_with_ports(prefill_urls),
                decode_urls: masked(decode_urls),
                prefill_policy: prefill_policy.clone(),
                decode_policy: decode_policy.clone(),
            },
            RoutingMode::EncodePrefillDecode {
                encode_urls,
                prefill_urls,
                decode_urls,
                encode_policy,
                prefill_policy,
                decode_policy,
            } => RoutingMode::EncodePrefillDecode {
                encode_urls: masked_with_ports(encode_urls),
                prefill_urls: masked_with_ports(prefill_urls),
                decode_urls: masked(decode_urls),
                encode_policy: encode_policy.clone(),
                prefill_policy: prefill_policy.clone(),
                decode_policy: decode_policy.clone(),
            },
            RoutingMode::OpenAI { worker_urls } => RoutingMode::OpenAI {
                worker_urls: masked(worker_urls),
            },
            RoutingMode::Anthropic { worker_urls } => RoutingMode::Anthropic {
                worker_urls: masked(worker_urls),
            },
            RoutingMode::Gemini { worker_urls } => RoutingMode::Gemini {
                worker_urls: masked(worker_urls),
            },
        }
    }
}

/// The derive's shape over [`RoutingMode::redacted`]: the mode is in the
/// gateway's start-up lines, and the derive would have written the configured
/// URLs with their credentials.
impl std::fmt::Debug for RoutingMode {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self.redacted() {
            RoutingMode::Regular { worker_urls } => f
                .debug_struct("Regular")
                .field("worker_urls", &worker_urls)
                .finish(),
            RoutingMode::PrefillDecode {
                prefill_urls,
                decode_urls,
                prefill_policy,
                decode_policy,
            } => f
                .debug_struct("PrefillDecode")
                .field("prefill_urls", &prefill_urls)
                .field("decode_urls", &decode_urls)
                .field("prefill_policy", &prefill_policy)
                .field("decode_policy", &decode_policy)
                .finish(),
            RoutingMode::EncodePrefillDecode {
                encode_urls,
                prefill_urls,
                decode_urls,
                encode_policy,
                prefill_policy,
                decode_policy,
            } => f
                .debug_struct("EncodePrefillDecode")
                .field("encode_urls", &encode_urls)
                .field("prefill_urls", &prefill_urls)
                .field("decode_urls", &decode_urls)
                .field("encode_policy", &encode_policy)
                .field("prefill_policy", &prefill_policy)
                .field("decode_policy", &decode_policy)
                .finish(),
            RoutingMode::OpenAI { worker_urls } => f
                .debug_struct("OpenAI")
                .field("worker_urls", &worker_urls)
                .finish(),
            RoutingMode::Anthropic { worker_urls } => f
                .debug_struct("Anthropic")
                .field("worker_urls", &worker_urls)
                .finish(),
            RoutingMode::Gemini { worker_urls } => f
                .debug_struct("Gemini")
                .field("worker_urls", &worker_urls)
                .finish(),
        }
    }
}

impl RoutingMode {
    pub fn is_pd_mode(&self) -> bool {
        matches!(self, RoutingMode::PrefillDecode { .. })
    }

    pub fn worker_count(&self) -> usize {
        match self {
            RoutingMode::Regular { worker_urls } => worker_urls.len(),
            RoutingMode::PrefillDecode {
                prefill_urls,
                decode_urls,
                ..
            } => prefill_urls.len() + decode_urls.len(),
            RoutingMode::EncodePrefillDecode {
                encode_urls,
                prefill_urls,
                decode_urls,
                ..
            } => encode_urls.len() + prefill_urls.len() + decode_urls.len(),
            RoutingMode::OpenAI { worker_urls } => worker_urls.len(),
            RoutingMode::Anthropic { worker_urls } => worker_urls.len(),
            RoutingMode::Gemini { worker_urls } => worker_urls.len(),
        }
    }

    pub fn urls(&self) -> impl Iterator<Item = &str> {
        let (first, second, third) = match self {
            RoutingMode::Regular { worker_urls }
            | RoutingMode::OpenAI { worker_urls }
            | RoutingMode::Anthropic { worker_urls }
            | RoutingMode::Gemini { worker_urls } => (&[][..], &[][..], worker_urls.as_slice()),
            RoutingMode::PrefillDecode {
                prefill_urls,
                decode_urls,
                ..
            } => (&[][..], prefill_urls.as_slice(), decode_urls.as_slice()),
            RoutingMode::EncodePrefillDecode {
                encode_urls,
                prefill_urls,
                decode_urls,
                ..
            } => (
                encode_urls.as_slice(),
                prefill_urls.as_slice(),
                decode_urls.as_slice(),
            ),
        };
        first
            .iter()
            .chain(second)
            .map(|(url, _)| url.as_str())
            .chain(third.iter().map(String::as_str))
    }

    /// The first URL declaring gRPC or ZMQ, in `urls` order, picks the transport; HTTP otherwise.
    pub fn connection_mode(&self) -> ConnectionMode {
        self.urls()
            .find_map(|url| match ConnectionMode::from_url(url) {
                mode @ (Some(ConnectionMode::Zmq) | Some(ConnectionMode::Grpc)) => mode,
                _ => None,
            })
            .unwrap_or(ConnectionMode::Http)
    }

    /// Get the effective prefill policy for PD mode
    /// Falls back to the main policy if no specific prefill policy is set
    pub fn get_prefill_policy<'a>(&'a self, main_policy: &'a PolicyConfig) -> &'a PolicyConfig {
        match self {
            RoutingMode::PrefillDecode { prefill_policy, .. }
            | RoutingMode::EncodePrefillDecode { prefill_policy, .. } => {
                prefill_policy.as_ref().unwrap_or(main_policy)
            }
            _ => main_policy,
        }
    }

    /// Get the effective decode policy for PD mode
    /// Falls back to the main policy if no specific decode policy is set
    pub fn get_decode_policy<'a>(&'a self, main_policy: &'a PolicyConfig) -> &'a PolicyConfig {
        match self {
            RoutingMode::PrefillDecode { decode_policy, .. }
            | RoutingMode::EncodePrefillDecode { decode_policy, .. } => {
                decode_policy.as_ref().unwrap_or(main_policy)
            }
            _ => main_policy,
        }
    }

    /// Get the effective encode policy for EPD mode. The default is
    /// consistent_hashing because encode routing is item-cache affinity, not the
    /// request-level main policy.
    pub fn get_encode_policy<'a>(
        &'a self,
        default_encode_policy: &'a PolicyConfig,
    ) -> &'a PolicyConfig {
        match self {
            RoutingMode::EncodePrefillDecode { encode_policy, .. } => {
                encode_policy.as_ref().unwrap_or(default_encode_policy)
            }
            _ => default_encode_policy,
        }
    }
}

/// Assignment mode for manual policy when encountering a new routing key
#[derive(Debug, Clone, Copy, Serialize, Deserialize, Default, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum ManualAssignmentMode {
    /// Random selection (default)
    #[default]
    Random,
    /// Select worker with minimum running requests
    MinLoad,
    /// Select worker with minimum active routing keys
    MinGroup,
    /// Delegate the first assignment for a key to the underlying routing
    /// policy, then pin. With `--policy manual` (no underlying policy to
    /// delegate to) this falls back to min-load.
    Delegate,
}

/// Per-request sticky-routing override: when a sticky key is present, any
/// eligible policy routes via manual sticky-map semantics. Reuses the manual
/// policy knobs for the sticky map; eviction defaults match the manual policy so
/// config-file users with only `enabled: true` still get TTL eviction (no leak).
///
/// Key priority is fixed: the first configured routing-key header carrying a
/// valid value wins. A key derived from the typed body's `rid` is the fallback
/// (per-turn `_t<n>` and per-retry `_r<n>` suffixes stripped). An enabled
/// override keeps automatic body forwarding buffered so the body `rid`
/// remains available when no valid header key is present.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RoutingKeyOverrideConfig {
    /// When false, policies are used unchanged.
    #[serde(default)]
    pub enabled: bool,
    #[serde(default = "default_manual_eviction_interval_secs")]
    pub eviction_interval_secs: u64,
    #[serde(
        default = "default_manual_max_idle_secs",
        alias = "sticky_key_idle_secs"
    )]
    pub max_idle_secs: u64,
    /// Defaults to `delegate`: first-seen keys route via the underlying
    /// policy, then pin.
    #[serde(default = "default_override_assignment_mode")]
    pub assignment_mode: ManualAssignmentMode,
    /// Ordered header names consulted for the routing key; the first header
    /// present with a valid value (non-empty UTF-8 within the byte cap) wins.
    /// When the override is enabled, header keys get the same per-turn /
    /// per-retry suffix stripping as rid-derived keys.
    #[serde(default = "default_routing_key_headers")]
    pub headers: Vec<String>,
}

fn default_override_assignment_mode() -> ManualAssignmentMode {
    ManualAssignmentMode::Delegate
}

fn default_routing_key_headers() -> Vec<String> {
    vec!["x-smg-routing-key".to_string()]
}

impl Default for RoutingKeyOverrideConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            eviction_interval_secs: default_manual_eviction_interval_secs(),
            max_idle_secs: default_manual_max_idle_secs(),
            assignment_mode: default_override_assignment_mode(),
            headers: default_routing_key_headers(),
        }
    }
}

/// How a request with a sticky key is placed on the engines (data-parallel
/// ranks) of a grouped worker. An endpoint exposed as rank workers is already
/// pinned by the routing policy's choice.
/// Routing policies see the group as one worker, and its
/// connection otherwise sends each request to its least-loaded engine,
/// which scatters one conversation's turns over the engines' separate
/// prefix caches. The key is the one sticky routing reads: the first valid
/// routing-key header, or the body `rid` under the routing-key override.
/// Only a single generate request is pinned: one without a key, a batch's
/// prompts and an embedding keep the connection's pick under every mode, and
/// so does a request whose rank is not among the ranks, counted from 0, that
/// its connection places a pin on (on vLLM, the engine indices from 0 up to
/// the first the group lacks). On a disaggregated pair the pin is the
/// bootstrap room of a single TokenSpeed request: a grouped prefill worker
/// places the request on the rank its room's residue names, modulo the
/// engines its connection connected, so the room is moved into the residue
/// class of the key's rank, and the decode side takes the same room. A
/// batched or EPD request, or one on another runtime, keeps its random room.
///
/// The flag and the configuration file take one spelling, and so does a
/// caller that parses the setting from a string: the flag's values are this
/// enum's clap [`ValueEnum`] names, serde writes the same ones, and
/// [`FromStr`](std::str::FromStr) reads them as clap does.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, Default, PartialEq, Eq, ValueEnum)]
#[serde(rename_all = "lowercase")]
pub enum GroupedDpSticky {
    /// No pinning: every request goes to the connection's least-loaded
    /// engine.
    #[default]
    Off,
    /// Every request of a key to its hash engine, `xxh3(key) % ranks` (the
    /// worker's engines; on a disaggregated pair, the engines the prefill
    /// connection connected): the same engine across requests, gateway
    /// restarts and replicas, however unevenly the keys fall.
    Hash,
}

impl GroupedDpSticky {
    /// The spelling of the flag and the configuration file.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Hash => "hash",
        }
    }
}

impl std::str::FromStr for GroupedDpSticky {
    type Err = String;

    /// The flag's spelling, matched exactly as clap matches it, so a caller
    /// outside clap refuses what the CLI refuses.
    fn from_str(value: &str) -> Result<Self, Self::Err> {
        <Self as ValueEnum>::from_str(value, false).map_err(|_| {
            let known: Vec<&str> = Self::value_variants()
                .iter()
                .map(|sticky| sticky.as_str())
                .collect();
            format!("expected one of {}", known.join(", "))
        })
    }
}

/// Under-layer index the cache_aware policy keeps per model.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, Default, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum CacheIndexKind {
    /// Radix prefix tree (default).
    #[default]
    Tree,
    /// TTL'd exact-match placement map keyed on quantized request heads
    /// (`cache_boundaries`); the radix tree is neither consulted nor populated.
    Hash,
}

impl CacheIndexKind {
    /// The `cache_ttl_secs` of a policy that states none.
    pub fn default_ttl_secs(self) -> u64 {
        let kind = match self {
            Self::Tree => IndexKind::Tree,
            Self::Hash => IndexKind::Hash,
        };
        u64::from(kind.default_ttl_seconds())
    }
}

/// What `power_of_two` compares its candidates by.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, Default, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum PowerOfTwoLoadMetric {
    /// Least-load expected wait of two random workers.
    #[default]
    ExpectedWait,
    /// Router in-flight requests of two random workers, then expected wait.
    Requests,
    /// Router in-flight requests of every healthy worker, then expected wait.
    LeastRequests,
    /// Resident context tokens of every healthy worker, each request also
    /// priced at `request_tokens`: the decode step's attention and per-request
    /// work in one token unit.
    ResidentTokens { request_tokens: u64 },
}

impl PowerOfTwoLoadMetric {
    /// Parse the CLI spelling (`expected_wait` / `requests` / `least_requests`
    /// / `resident_tokens:<request_tokens>`).
    pub fn parse(value: &str) -> Option<Self> {
        let value = value.trim().to_ascii_lowercase();
        if let Some(cost) = value.strip_prefix("resident_tokens:") {
            return cost
                .parse()
                .ok()
                .map(|request_tokens| Self::ResidentTokens { request_tokens });
        }
        match value.as_str() {
            "expected_wait" => Some(Self::ExpectedWait),
            "requests" => Some(Self::Requests),
            "least_requests" => Some(Self::LeastRequests),
            _ => None,
        }
    }
}

/// Policy configuration for routing.
///
/// `Deserialize` and `Serialize` are the derived ones behind one check: the
/// per-policy `load_check_interval_secs` of earlier releases is refused by
/// name (see [`RETIRED_POLICY_INTERVAL_KEY`]), not read and ignored.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type", remote = "Self")]
pub enum PolicyConfig {
    #[serde(rename = "random")]
    Random,

    #[serde(rename = "round_robin")]
    RoundRobin,

    /// Forward every request to the single backend with no load balancing,
    /// load monitoring, or KV-event subscription. Intended for single-worker
    /// gateways. See `policies/passthrough.rs`.
    #[serde(rename = "passthrough")]
    Passthrough,

    #[serde(rename = "cache_aware")]
    CacheAware {
        /// Minimum matched-prefix share before a request pins to a holder.
        #[serde(alias = "cache_match_threshold")]
        cache_threshold: f32,
        /// Spill gate, absolute part: the selected worker spills to
        /// least-loaded when its load exceeds the healthy-fleet mean by this
        /// many requests AND by `balance_rel_threshold`; capped at the larger
        /// of the in-flight count's natural swing at the pool's current mean
        /// (two standard deviations, never under four requests unless this
        /// value is lower) and the held prefix's price
        /// (`balance_prefix_margin_tokens`), so a small pool can spill at all.
        #[serde(alias = "spill_abs_threshold")]
        balance_abs_threshold: usize,
        /// Spill gate, relative part (multiple of the healthy-fleet mean;
        /// finite, at least 1.0); fires only together with
        /// `balance_abs_threshold`.
        #[serde(alias = "spill_rel_threshold")]
        balance_rel_threshold: f32,
        /// Spill gate, price of a held prefix (tokens per request; `0`, the
        /// default, leaves held prefixes unpriced): a holder's absolute
        /// margin is at least the tokens of the request's prefix it holds
        /// over this price, rounded up, up to `balance_abs_threshold`, so a
        /// deep prefix is not given up, and prefilled again elsewhere, to
        /// balance a small skew. Suits prefill pools serving long multi-turn
        /// sessions (e.g. 1024, the mean prefill LeastLoad prices a queued
        /// request at); decode picks are never priced.
        #[serde(default)]
        balance_prefix_margin_tokens: u32,
        /// Credit a pick on a worker holding the request's prefix with the
        /// prompt it still has to prefill (its token count less the held
        /// tokens, never under the mean prefill nor over the whole prompt)
        /// instead of the whole prompt, in the expected-wait estimate later
        /// picks read. Misses, spills and decode picks keep the whole
        /// prompt. Off by default.
        #[serde(default)]
        balance_uncached_credit: bool,
        eviction_interval_secs: u64,
        max_tree_size: usize,
        #[serde(default = "default_block_size")]
        block_size: usize,
        /// KV-usage spread (hottest minus coldest backend, 0.0–1.0) above which
        /// cache affinity is abandoned for expected-wait routing. `>= 1.0` disables.
        #[serde(default = "default_balance_token_usage_threshold")]
        balance_token_usage_threshold: f32,
        /// Backend KV-utilization ceiling (0.0–1.0): a single engine above it
        /// triggers shedding regardless of spread. `>= 1.0` disables (default).
        #[serde(default = "default_balance_token_usage_threshold")]
        overload_token_usage_threshold: f32,
        /// Anti-hotspot decay for event-driven overlap credit: each
        /// candidate's overlap score is divided by `1 + overlap_decay * x`,
        /// with `x` the worker's waiting-prefill backlog (blocks in excess of
        /// the candidate minimum) per request block. `0.0` disables (default).
        #[serde(default = "default_overlap_decay")]
        overlap_decay: f32,
        /// Softmax temperature for event-driven selection over min-max
        /// normalized scores. `0.0` (default) is exact argmax with the
        /// existing tie-breaks; larger values spread picks across candidates.
        #[serde(default = "default_selection_temperature")]
        selection_temperature: f32,
        /// Index under-layer: `tree` (default) or `hash` (TTL'd exact-match
        /// placement map over `cache_boundaries` heads).
        #[serde(default)]
        cache_index: CacheIndexKind,
        /// Seconds an unused placement, or a prompt prefix in the trees, stays
        /// routable; `None` takes [`CacheIndexKind::default_ttl_secs`].
        #[serde(default, skip_serializing_if = "Option::is_none")]
        cache_ttl_secs: Option<u64>,
        /// Boundary token positions for the hash index (copied from the
        /// shared `cache_boundaries` config).
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        cache_boundaries: Vec<usize>,
        /// Worker selection policy run over the gathered per-worker inputs
        /// (`cache-aware-default`). Unset is the cache-aware default.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        selection_policy: Option<String>,
        /// Lifetime in milliseconds of optimistic dispatch bookings
        /// (predicted prefill and prefix placement charged to the chosen
        /// worker before the engine reports it). `0` disables.
        #[serde(default)]
        selection_accounting_ttl_ms: u64,
    },

    /// Power-of-two choices policy: samples two workers and routes to the one
    /// with the lower expected wait, scored like `least_load`
    /// (`(queued_tokens + inflight_tokens) / throughput + kv_pressure_weight * k/(1-k)`).
    /// The worker loads it reads are polled at the gateway's one cadence,
    /// `load_monitor_interval_secs`, or `load_monitor_interval_ms` where set.
    #[serde(rename = "power_of_two")]
    PowerOfTwo {
        #[serde(default)]
        load_metric: PowerOfTwoLoadMetric,
    },

    /// Least-(token-)work policy: routes to the worker minimizing the expected
    /// wait `(queued_tokens + inflight_tokens) / throughput + kv_pressure_weight * k/(1-k)`
    /// — token-work drain time plus a convex KV-cache pressure barrier, computed
    /// from the load monitor with in-flight correction. See `policies/least_load.rs`.
    #[serde(rename = "least_load")]
    LeastLoad {
        /// KV-pressure weight `λ_t` (seconds): the time-cost of KV contention,
        /// commensurate with the expected-queue-wait term.
        #[serde(default = "default_least_load_kv_pressure_weight")]
        kv_pressure_weight: f64,
        /// Mean prefill length (tokens) used to estimate in-flight token-work
        /// when a request's token count is unknown at routing time.
        #[serde(default = "default_least_load_mean_prefill")]
        mean_prefill_tokens: u32,
        /// Throughput (tokens/s) used for decode workers, and fallback for
        /// prefill and regular workers when no candidate in the pool reports a
        /// usable live rate (measured input capacity for prefill; live
        /// `gen_throughput` for regular workers). Set to per-replica input
        /// tokens/s for prefill, output tokens/s otherwise; co-tunes with
        /// `kv_pressure_weight`. The CLI shares one value across roles; use
        /// programmatically constructed `prefill_policy` / `decode_policy` for
        /// separate values.
        #[serde(default = "default_least_load_throughput")]
        default_throughput: f64,
    },

    #[serde(rename = "bucket")]
    Bucket {
        /// Absolute load difference threshold for load balancing
        #[serde(alias = "spill_abs_threshold")]
        balance_abs_threshold: usize,
        /// Relative load ratio threshold for load balancing
        #[serde(alias = "spill_rel_threshold")]
        balance_rel_threshold: f32,
        /// Interval between bucket boundary adjustment cycles (seconds)
        bucket_adjust_interval_secs: usize,
    },

    /// Manual routing policy with sticky sessions using DashMap.
    /// - X-SMG-Routing-Key: Routes to a cached worker or assigns a new one
    /// - Provides true sticky sessions with zero key redistribution on worker add
    /// - Falls back to random selection if no routing key is provided
    /// - Supports LRU eviction when cache size exceeds max_entries
    #[serde(rename = "manual")]
    Manual {
        /// Interval between TTL eviction cycles (seconds, default: 60)
        #[serde(default = "default_manual_eviction_interval_secs")]
        eviction_interval_secs: u64,
        /// Maximum idle time before a key is evicted (seconds, default:
        /// 14400 = 4 hours)
        #[serde(
            default = "default_manual_max_idle_secs",
            alias = "sticky_key_idle_secs"
        )]
        max_idle_secs: u64,
        /// Assignment mode for new routing keys (default: random)
        #[serde(default)]
        assignment_mode: ManualAssignmentMode,
    },

    /// Consistent hashing policy using hash ring for session affinity:
    /// - X-SMG-Target-Worker: Direct routing to a specific worker by its index
    ///   (0-based) among the workers available when the request arrives; an
    ///   index past them is answered as no available worker, except in a pool
    ///   with every worker vetoed, which the all-vetoed fallback serves without
    ///   reading the header
    /// - X-SMG-Routing-Key: Consistent hash routing for session affinity
    /// - Provides O(log n) lookup with minimal redistribution (~1/N keys) on topology change
    #[serde(rename = "consistent_hashing")]
    ConsistentHashing,

    /// Prefix hash policy for KV cache-aware load balancing.
    /// A lightweight alternative to cache_aware radix tree.
    /// Routes requests based on prefix token hash for cache locality.
    /// - Uses consistent hash ring with bounded load balancing
    /// - Diverts to the least loaded worker when the hashed one is overloaded
    /// - O(log n) lookup instead of O(prefix_len) radix tree traversal
    #[serde(rename = "prefix_hash")]
    PrefixHash {
        /// Number of prefix tokens to hash, or four times as many characters
        /// of the prompt when the request is untokenized (default: 256)
        #[serde(default = "default_prefix_token_count")]
        prefix_token_count: usize,
        /// Relative load threshold - a worker is overloaded when its load
        /// exceeds both avg * factor and the absolute margin (finite, at
        /// least 1.0; default: 1.25)
        #[serde(default = "default_load_factor")]
        load_factor: f64,
        /// Absolute load difference over average a worker must also exceed
        /// before it counts as overloaded (default: 10)
        #[serde(default = "default_prefix_hash_balance_abs_threshold")]
        balance_abs_threshold: usize,
        /// Resolved copy of `RouterConfig::cache_boundaries`: ascending token
        /// positions; requests hash at the deepest boundary they reach.
        /// Empty = hash at `prefix_token_count` only.
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        cache_boundaries: Vec<usize>,
    },
}

fn default_block_size() -> usize {
    16
}

fn default_balance_token_usage_threshold() -> f32 {
    1.0
}

fn default_overlap_decay() -> f32 {
    0.0
}

fn default_selection_temperature() -> f32 {
    0.0
}

fn default_prefix_token_count() -> usize {
    256
}

fn default_load_factor() -> f64 {
    1.25
}

fn default_upstream_pool_idle_timeout_secs() -> u64 {
    3
}

fn default_stream_body_stall_timeout_secs() -> u64 {
    300
}

fn default_header_read_timeout_secs() -> u64 {
    30
}

fn default_idle_connection_timeout_secs() -> u64 {
    90
}

fn default_sse_keepalive_secs() -> u64 {
    15
}

fn default_max_buffered_request_bytes() -> u64 {
    1_048_576
}

fn default_prefix_hash_balance_abs_threshold() -> usize {
    10
}

fn default_manual_eviction_interval_secs() -> u64 {
    60
}

fn default_manual_max_idle_secs() -> u64 {
    4 * 3600
}

fn default_least_load_kv_pressure_weight() -> f64 {
    0.15
}

fn default_least_load_mean_prefill() -> u32 {
    1024
}

fn default_least_load_throughput() -> f64 {
    2000.0
}

/// The per-policy poll interval of earlier releases. The load monitor has one
/// cadence, `load_monitor_interval_secs` or `load_monitor_interval_ms` where
/// set; a policy configuration that still sets this key is refused with the
/// seconds knob named, never silently ignored.
pub const RETIRED_POLICY_INTERVAL_KEY: &str = "load_check_interval_secs";

/// least_load's per-worker waiting-queue cap of earlier releases. The router's
/// overload veto skips a worker whose waiting queue has reached
/// `worker_overload_waiting_requests` for every policy and, under
/// `worker_overload_shed`, refuses an all-vetoed pool; a policy configuration
/// that still sets this key is refused with those knobs named.
pub const RETIRED_LEAST_LOAD_CAP_KEY: &str = "max_waiting_requests";

/// The checked reader. `remote = "Self"` leaves the derived reader on the
/// type as an inherent `PolicyConfig::deserialize`, which a path call would
/// pick over this trait method and so skip the check: read a policy through
/// the trait (`serde_json::from_*`, `serde_yaml::from_*`, a field of a
/// deriving struct, `<PolicyConfig as Deserialize>::deserialize`), never by
/// that path.
impl<'de> Deserialize<'de> for PolicyConfig {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let value = serde_json::Value::deserialize(deserializer)?;
        if value.get(RETIRED_POLICY_INTERVAL_KEY).is_some() {
            return Err(de::Error::custom(format!(
                "`{RETIRED_POLICY_INTERVAL_KEY}` is no longer a policy setting: the load monitor \
                 polls every worker at `load_monitor_interval_secs`; remove the key"
            )));
        }
        if value.get(RETIRED_LEAST_LOAD_CAP_KEY).is_some() {
            return Err(de::Error::custom(format!(
                "`{RETIRED_LEAST_LOAD_CAP_KEY}` is no longer a least_load setting: the overload \
                 veto skips a worker at `worker_overload_waiting_requests` waiting requests for \
                 every policy, and `worker_overload_shed` refuses an all-vetoed pool; remove the key"
            )));
        }
        PolicyConfig::deserialize(value).map_err(de::Error::custom)
    }
}

impl Serialize for PolicyConfig {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        PolicyConfig::serialize(self, serializer)
    }
}

impl PolicyConfig {
    /// A cache-aware policy with these thresholds and every other knob at
    /// the value a configuration file gets when it leaves the knob out.
    pub fn cache_aware(
        cache_threshold: f32,
        balance_abs_threshold: usize,
        balance_rel_threshold: f32,
        eviction_interval_secs: u64,
        max_tree_size: usize,
    ) -> Self {
        PolicyConfig::CacheAware {
            cache_threshold,
            balance_abs_threshold,
            balance_rel_threshold,
            eviction_interval_secs,
            max_tree_size,
            block_size: default_block_size(),
            balance_token_usage_threshold: default_balance_token_usage_threshold(),
            overload_token_usage_threshold: default_balance_token_usage_threshold(),
            overlap_decay: default_overlap_decay(),
            selection_temperature: default_selection_temperature(),
            cache_index: CacheIndexKind::default(),
            cache_ttl_secs: None,
            cache_boundaries: Vec::new(),
            selection_policy: None,
            selection_accounting_ttl_ms: 0,
            balance_prefix_margin_tokens: 0,
            balance_uncached_credit: false,
        }
    }

    pub fn name(&self) -> &'static str {
        match self {
            PolicyConfig::Random => "random",
            PolicyConfig::RoundRobin => "round_robin",
            PolicyConfig::Passthrough => "passthrough",
            PolicyConfig::CacheAware { .. } => "cache_aware",
            PolicyConfig::PowerOfTwo { .. } => "power_of_two",
            PolicyConfig::LeastLoad { .. } => "least_load",
            PolicyConfig::Bucket { .. } => "bucket",
            PolicyConfig::Manual { .. } => "manual",
            PolicyConfig::ConsistentHashing => "consistent_hashing",
            PolicyConfig::PrefixHash { .. } => "prefix_hash",
        }
    }
}

/// Health check configuration for worker monitoring. The four counts and
/// periods are at least 1 (checked at configuration validation): none of
/// them has a meaning at 0, and a zero interval would make the checker a
/// busy loop. `disable_health_check` turns probing off.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HealthCheckConfig {
    /// Consecutive failed probes before a worker leaves rotation; at least 1.
    pub failure_threshold: u32,
    /// Consecutive passed probes before a worker returns; at least 1.
    pub success_threshold: u32,
    /// Seconds a single probe may take; at least 1.
    pub timeout_secs: u64,
    /// Seconds between the probes of a worker; at least 1.
    pub check_interval_secs: u64,
    pub endpoint: String,
    pub disable_health_check: bool,
    /// Recover failed workers by removal: a removed worker re-enters through
    /// service discovery once its engine returns. Unset, removal follows
    /// discovery and takes only the workers a provider discovered; `true`
    /// removes any local worker that fails, `false` none, and a Failed worker
    /// then stays registered and probed, and rejoins in place when it answers
    /// again. See [`resolve_worker_auto_recovery`].
    #[serde(default, alias = "worker_auto_recovery")]
    pub remove_unhealthy_workers: Option<bool>,
    /// Seconds to keep a Ready worker in `Draining` after `RemoveWorker`
    /// is submitted before the registry entry is removed. Lets in-flight
    /// requests complete naturally. Set to `0` to skip draining and
    /// remove immediately. Default: 5.
    #[serde(default = "default_drain_settle_secs")]
    pub drain_settle_secs: u64,
}

fn default_drain_settle_secs() -> u64 {
    DEFAULT_DRAIN_SETTLE_SECS
}

/// Resolve `--worker-auto-recovery` into the removal scope. An explicit
/// setting wins: `true` removes any local worker that fails, `false` none.
/// Unset, it follows service discovery, and takes only what discovery can
/// give back.
///
/// The recovery mechanism is removal: a terminally failed worker is dropped
/// from the registry so its provider re-registers and re-probes it once its
/// engine returns. A static or API-added worker has no provider to re-add
/// it, so removing one would shrink the fleet for good: under discovery's
/// default it stays, and recovers in place.
pub fn resolve_worker_auto_recovery(
    explicit: Option<bool>,
    service_discovery: bool,
) -> UnhealthyRemovalScope {
    match (explicit, service_discovery) {
        (Some(true), _) => UnhealthyRemovalScope::AllLocal,
        (None, true) => UnhealthyRemovalScope::DiscoveryOwned,
        (Some(false), _) | (None, false) => UnhealthyRemovalScope::Disabled,
    }
}

impl Default for HealthCheckConfig {
    fn default() -> Self {
        Self {
            failure_threshold: DEFAULT_HEALTH_FAILURE_THRESHOLD,
            success_threshold: DEFAULT_HEALTH_SUCCESS_THRESHOLD,
            timeout_secs: DEFAULT_HEALTH_CHECK_TIMEOUT_SECS,
            check_interval_secs: DEFAULT_HEALTH_CHECK_INTERVAL_SECS,
            endpoint: "/health".to_string(),
            disable_health_check: false,
            remove_unhealthy_workers: None,
            drain_settle_secs: default_drain_settle_secs(),
        }
    }
}

impl HealthCheckConfig {
    /// Convert to protocol-level health check config (without endpoint).
    pub fn to_protocol_config(&self) -> ProtocolHealthCheckConfig {
        ProtocolHealthCheckConfig {
            timeout_secs: self.timeout_secs,
            check_interval_secs: self.check_interval_secs,
            success_threshold: self.success_threshold,
            failure_threshold: self.failure_threshold,
            disable_health_check: self.disable_health_check,
            drain_settle_secs: self.drain_settle_secs,
        }
    }
}

/// Circuit breaker configuration for worker reliability
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CircuitBreakerConfig {
    pub failure_threshold: u32,
    pub success_threshold: u32,
    pub timeout_duration_secs: u64,
    pub window_duration_secs: u64,
}

impl Default for CircuitBreakerConfig {
    fn default() -> Self {
        Self {
            failure_threshold: DEFAULT_CB_FAILURE_THRESHOLD,
            success_threshold: DEFAULT_CB_SUCCESS_THRESHOLD,
            timeout_duration_secs: DEFAULT_CB_TIMEOUT_DURATION_SECS,
            window_duration_secs: DEFAULT_CB_WINDOW_DURATION_SECS,
        }
    }
}

/// Metrics configuration
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MetricsConfig {
    pub port: u16,
    pub host: String,
}

impl Default for MetricsConfig {
    fn default() -> Self {
        Self {
            port: 29000,
            host: "0.0.0.0".to_string(),
        }
    }
}

impl MetricsConfig {
    /// The metrics host when none is configured: the unspecified address of
    /// the serving listener's family. A gateway bound to an IPv6 address
    /// (`[::]`, `::`, `[fd00::1]`) then exposes its metrics over IPv6 too,
    /// instead of on an IPv4-only `0.0.0.0` that nothing on an IPv6-only
    /// network can reach; `::` is dual-stack on Linux, so IPv4 scrapers keep
    /// working. IPv4 hosts (and anything that is not an IP literal) keep the
    /// IPv4 wildcard they always had.
    pub fn default_host_for(server_host: &str) -> String {
        let bare = server_host
            .strip_prefix('[')
            .and_then(|rest| rest.strip_suffix(']'))
            .unwrap_or(server_host);
        match bare.parse::<std::net::IpAddr>() {
            Ok(std::net::IpAddr::V6(_)) => "::".to_string(),
            _ => "0.0.0.0".to_string(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TraceConfig {
    pub enable_trace: bool,
    pub otlp_traces_endpoint: String,
}

impl Default for TraceConfig {
    fn default() -> Self {
        Self {
            enable_trace: false,
            otlp_traces_endpoint: "localhost:4317".to_string(),
        }
    }
}

impl Default for RouterConfig {
    fn default() -> Self {
        Self {
            mode: RoutingMode::Regular {
                worker_urls: vec![],
            },
            policy: PolicyConfig::Random,
            cache_boundaries: Vec::new(),
            routing_key_override: RoutingKeyOverrideConfig::default(),
            grouped_dp_sticky: GroupedDpSticky::default(),
            pd_pairing_mode: PdPairingMode::default(),
            host: "0.0.0.0".to_string(),
            port: 3001,
            pd_readiness: None,
            health_check_port: None,
            admin_port: None,
            admin_host: None,
            runtime_worker_threads: None,
            max_payload_size: 536_870_912, // 512MB
            max_buffered_request_bytes: default_max_buffered_request_bytes(),
            stream_body_stall_timeout_secs: default_stream_body_stall_timeout_secs(),
            header_read_timeout_secs: default_header_read_timeout_secs(),
            idle_connection_timeout_secs: default_idle_connection_timeout_secs(),
            http2_connection_window_bytes: None,
            max_connections: 0,
            enable_responses_websocket: false,
            admin_max_connections: 0,
            request_timeout_secs: 1800, // 30 minutes
            grpc_request_timeout_secs: 0,
            sse_keepalive_secs: default_sse_keepalive_secs(),
            upstream_pool_idle_timeout_secs: default_upstream_pool_idle_timeout_secs(),
            worker_startup_timeout_secs: 1800, // 30 minutes for large model loading
            worker_startup_delay_secs: 0,
            worker_startup_check_interval_secs: 30,
            zmq_startup_timeout_secs: default_zmq_startup_timeout_secs(),
            job_queue_capacity: default_job_queue_capacity(),
            job_queue_concurrency: default_job_queue_concurrency(),
            load_monitor_interval_secs: 10,
            load_monitor_interval_ms: None,
            worker_stall_secs: default_worker_stall_secs(),
            worker_wedge_secs: default_worker_wedge_secs(),
            worker_stale_secs: default_worker_stale_secs(),
            worker_warmup_secs: default_worker_warmup_secs(),
            worker_warmup_share: default_worker_warmup_share(),
            worker_warmup_blocks: default_worker_warmup_blocks(),
            worker_warmup_thin_ratio: default_worker_warmup_thin_ratio(),
            worker_warmup_divert_every: default_worker_warmup_divert_every(),
            pd_admission_wait_secs: default_pd_admission_wait_secs(),
            disable_pd_admission: false,
            disable_load_monitoring: false,
            worker_overload_protection: default_worker_overload_protection(),
            worker_overload_waiting_requests: default_worker_overload_waiting_requests(),
            worker_overload_token_usage: default_worker_overload_token_usage(),
            worker_overload_stated: (false, false),
            worker_overload_shed: false,
            engine_metrics: false,
            multimodal_tensor_transport: None,
            multimodal_shm_min_bytes: None,
            multimodal_max_inflight_bytes: None,
            mm_per_request_image_limit: None,
            mm_processing: None,
            mm_pixel_cache_mb: None,
            mm_pixel_rdma: false,
            mm_allowed_media_domains: None,
            mm_allow_private_media_hosts: false,
            mm_turbojpeg: None,
            mm_video_fetch_timeout_ms: None,
            mm_fetch_timeout_ms: None,
            mm_fetch_max_retries: None,
            mm_fetch_initial_backoff_ms: None,
            mm_fetch_max_backoff_ms: None,
            rdma_listen_ip: None,
            rdma_slot_ttl_s: None,
            log_mm_timing: false,
            dp_aware: false,
            prefill_dp_aware: default_role_dp_aware(),
            decode_dp_aware: default_role_dp_aware(),
            encode_dp_aware: default_role_dp_aware(),
            dp_minimum_tokens_scheduler: false,
            api_key: None,
            tenant_api_keys: Vec::new(),
            discovery: None,
            metrics: None,
            trace_config: None,
            log_dir: None,
            log_level: None,
            access_log_fields: Vec::new(),
            debug_headers: false,
            jemalloc_prof_dir: None,
            request_id_headers: None,
            storage_context_headers: HashMap::new(),
            tenant_resolution: TenantResolutionConfig::default(),
            max_concurrent_requests: -1,
            queue_size: None,
            queue_timeout_secs: 60,
            prefill_max_inflight_requests_per_worker: default_disabled_limit(),
            prefill_queue_size: None,
            prefill_queue_timeout_secs: None,
            rate_limit_tokens_per_second: None,
            max_background_responses: default_max_background_responses(),
            priority_scheduler_enabled: false,
            priority_scheduler_default_max_class: default_priority_scheduler_max_class(),
            priority_scheduler_config: None,
            priority_scheduler_tenant_metric_top_n: default_priority_scheduler_tenant_metric_top_n(
            ),
            tenant_rate_limit_enabled: false,
            tenant_rate_limit_config: None,
            tenant_token_metrics_enabled: false,
            cors_allowed_origins: vec![],
            retry: RetryConfig::default(),
            circuit_breaker: CircuitBreakerConfig::default(),
            disable_retries: false,
            disable_circuit_breaker: false,
            health_check: HealthCheckConfig::default(),
            enable_igw: false,
            rl: smg_rl::RlConfig::default(),
            connection_mode: ConnectionMode::Http,
            startup_worker_runtime_type: None,
            zmq_engine_count: None,
            decode_zmq_engine_count: None,
            engine_count: None,
            prefill_engine_count: None,
            decode_engine_count: None,
            encode_engine_count: None,
            model_path: None,
            tokenizer_path: None,
            chat_template: None,
            trust_remote_code: false,
            disable_tokenizer_autoload: false,
            model_aliases: HashMap::new(),
            history_backend: default_history_backend(),
            oracle: None,
            postgres: None,
            redis: None,
            memory: None,
            reasoning_parser: None,
            tool_call_parser: None,
            tokenizer_cache: TokenizerCacheConfig::default(),
            client_identity: None,
            ca_certificates: vec![],
            upstream_http2: false,
            mcp_config: None,
            enable_wasm: false,
            storage_hook_wasm_path: None,
            grand_central: default_grand_central(),
            policy_spec_path: None,
            policy_spec: None,
            grand_central_address: None,
            grand_central_answer_wait_ms: bounds::default_answer_wait_ms(),
            grand_central_ca_cert_path: None,
            grand_central_client_cert_path: None,
            grand_central_client_key_path: None,
            #[cfg(feature = "gateway-api")]
            gateway_api: crate::gateway_api::GatewayApiConfig::default(),
            server_cert: None,
            server_cert_path: None,
            server_key: None,
            server_key_path: None,
            server_client_tls: None,
            worker_tls_source_paths: None,
        }
    }
}

/// Inbound client certificate authentication (mTLS) configuration for the
/// server HTTPS listener.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ServerClientTlsConfig {
    /// Paths to CA certificate bundles (PEM) for verifying inbound client TLS
    /// certificates, watched under `--secrets-auto-reload`.
    #[serde(skip)]
    pub ca_paths: Vec<String>,
    /// Inbound client CA certificates (PEM), loaded from `--tls-client-ca-paths`.
    #[serde(default)]
    pub ca_certs: Vec<Vec<u8>>,
    /// Inbound client certificate verification mode when `ca_certs` is
    /// non-empty (`required` by default when client CAs are configured).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub auth_mode: Option<TlsClientAuthMode>,
}

/// Client certificate verification mode for inbound HTTPS listeners (mTLS).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum TlsClientAuthMode {
    /// Require every client to present a certificate chain verified against
    /// the configured client CA bundle (`--tls-client-ca-paths`).
    Required,
    /// Verify a client certificate if presented, and allow connections
    /// without a client certificate. A certificate that fails verification
    /// is still rejected.
    Optional,
}

impl TlsClientAuthMode {
    /// Canonical lowercase CLI/config spelling.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Required => "required",
            Self::Optional => "optional",
        }
    }
}

impl std::fmt::Display for TlsClientAuthMode {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

impl std::str::FromStr for TlsClientAuthMode {
    type Err = ConfigError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s {
            "required" => Ok(Self::Required),
            "optional" => Ok(Self::Optional),
            other => Err(ConfigError::invalid_value(
                "tls_client_auth",
                other,
                "expected 'required' or 'optional'",
            )),
        }
    }
}

impl RouterConfig {
    /// Path the outbound mTLS client private key was read from, if configured.
    pub fn client_key_path(&self) -> Option<&str> {
        self.worker_tls_source_paths
            .as_deref()
            .and_then(|s| s.client_key_path.as_deref())
    }

    /// The gateway's own key, handed to a worker it starts with or discovers. A `grpc://` address
    /// is handed none; at a bare address the registration withholds it if gRPC answers.
    pub fn worker_key_for(&self, url: &str) -> Option<String> {
        let grpc = ConnectionMode::from_url(url) == Some(ConnectionMode::Grpc);
        self.api_key.clone().filter(|_| !grpc)
    }

    /// SGLang's explicit EPD routing mode selects the managed protocol, without a second switch.
    pub fn is_sglang_epd(&self) -> bool {
        matches!(self.mode, RoutingMode::EncodePrefillDecode { .. })
            && self.startup_worker_runtime_type == Some(RuntimeType::Sglang)
    }

    /// Create a new configuration with mode and policy
    pub fn new(mode: RoutingMode, policy: PolicyConfig) -> Self {
        Self {
            mode,
            policy,
            ..Default::default()
        }
    }

    /// Validate the configuration
    pub fn validate(&self) -> ConfigResult<()> {
        ConfigValidator::validate(self)
    }

    /// Effective inbound client certificate verification mode: `None` when no
    /// client CAs are configured, otherwise the explicit mode or
    /// [`TlsClientAuthMode::Required`] by default.
    pub fn effective_server_client_auth(&self) -> Option<TlsClientAuthMode> {
        let client_tls = self.server_client_tls.as_deref()?;
        if client_tls.ca_certs.is_empty() {
            None
        } else {
            Some(client_tls.auth_mode.unwrap_or(TlsClientAuthMode::Required))
        }
    }

    /// Configured inbound client CA PEM bundles (empty when mTLS is off).
    pub fn server_client_ca_certs(&self) -> &[Vec<u8>] {
        self.server_client_tls
            .as_deref()
            .map_or(&[], |tls| tls.ca_certs.as_slice())
    }

    /// Configured inbound client CA file paths (empty when mTLS is off or
    /// configured in-memory).
    pub fn server_client_ca_paths(&self) -> &[String] {
        self.server_client_tls
            .as_deref()
            .map_or(&[], |tls| tls.ca_paths.as_slice())
    }

    /// The load monitor's interval: `load_monitor_interval_ms` where it is
    /// set, `load_monitor_interval_secs` where it is not.
    pub fn load_monitor_interval(&self) -> Duration {
        match self.load_monitor_interval_ms {
            Some(millis) => Duration::from_millis(millis),
            None => Duration::from_secs(self.load_monitor_interval_secs),
        }
    }

    /// Connection attempts per health-check success stamped on a worker
    /// named at startup or an external API endpoint.
    pub(crate) const CONFIGURED_WORKER_ATTEMPTS_PER_SUCCESS: u32 = 10;

    /// Connection attempts per health-check success stamped on a worker a
    /// discovery provider registers: twice a configured worker's, since a
    /// discovered engine is often published while it is still loading.
    pub(crate) const DISCOVERED_WORKER_ATTEMPTS_PER_SUCCESS: u32 = 20;

    /// The value the gateway stamps on `WorkerSpec::max_connection_attempts`
    /// for a worker it registers itself (named at startup, an external API
    /// endpoint, published by a discovery provider): `attempts_per_success`
    /// for each health-check success the worker must then show, one success
    /// counted at least, with the path's own multiplier
    /// ([`Self::CONFIGURED_WORKER_ATTEMPTS_PER_SUCCESS`],
    /// [`Self::DISCOVERED_WORKER_ATTEMPTS_PER_SUCCESS`]). A worker added
    /// through the worker API keeps the spec's default instead. The value
    /// rides on the spec and shows in the connection-detection step's debug
    /// line; the step's retries follow the registration workflow's retry
    /// policy, whose attempt count comes from the worker startup timeout and
    /// check interval, so no behaviour reads this value today.
    pub(crate) fn connection_attempt_budget(&self, attempts_per_success: u32) -> u32 {
        self.health_check.success_threshold.max(1) * attempts_per_success
    }

    /// Which Failed workers the health checker removes: the setting as
    /// given, resolved against whether a discovery provider is selected. The
    /// CLI, the Python binding and a configuration file all keep the setting
    /// unresolved, so it is resolved here alone.
    pub fn unhealthy_removal_scope(&self) -> UnhealthyRemovalScope {
        resolve_worker_auto_recovery(
            self.health_check.remove_unhealthy_workers,
            self.discovery.is_some(),
        )
    }

    /// Get the routing mode type as a string
    pub fn mode_type(&self) -> &'static str {
        match self.mode {
            RoutingMode::Regular { .. } => "regular",
            RoutingMode::PrefillDecode { .. } => "prefill_decode",
            RoutingMode::EncodePrefillDecode { .. } => "encode_prefill_decode",
            RoutingMode::OpenAI { .. } => "openai",
            RoutingMode::Anthropic { .. } => "anthropic",
            RoutingMode::Gemini { .. } => "gemini",
        }
    }

    /// Check if service discovery is enabled
    pub fn has_service_discovery(&self) -> bool {
        self.discovery.is_some()
    }

    pub fn uses_auto_admission_bound(&self) -> bool {
        self.max_concurrent_requests < 0 && !self.priority_scheduler_enabled
    }

    pub fn effective_queue_size(&self) -> usize {
        self.queue_size.unwrap_or_else(|| {
            if self.uses_auto_admission_bound() {
                DEFAULT_AUTO_BOUND_QUEUE_SIZE
            } else {
                DEFAULT_QUEUE_SIZE
            }
        })
    }

    pub fn effective_prefill_queue_size(&self) -> usize {
        self.prefill_queue_size
            .unwrap_or(DEFAULT_PREFILL_QUEUE_SIZE)
    }

    pub fn effective_prefill_queue_timeout_secs(&self) -> u64 {
        self.prefill_queue_timeout_secs
            .unwrap_or(DEFAULT_PREFILL_QUEUE_TIMEOUT_SECS)
    }

    /// Compute the effective retry config considering disable flag
    pub fn effective_retry_config(&self) -> RetryConfig {
        let mut cfg = self.retry.clone();
        if self.disable_retries {
            cfg.max_retries = 1;
        }
        cfg
    }

    /// Compute the effective circuit breaker config considering disable flag
    pub fn effective_circuit_breaker_config(&self) -> CircuitBreakerConfig {
        let mut cfg = self.circuit_breaker.clone();
        if self.disable_circuit_breaker {
            cfg.failure_threshold = u32::MAX;
        }
        cfg
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_switch_is_written_on_and_off() {
        let config = RouterConfig::default();
        assert!(config.grand_central);
        let form = serde_json::to_value(&config).expect("a config serializes");
        assert_eq!(form["grand_central"], true);
        let restored: RouterConfig = serde_json::from_value(form).expect("a config reads back");
        assert!(restored.grand_central);

        let config = RouterConfig {
            grand_central: false,
            ..config
        };
        let mut form = serde_json::to_value(&config).expect("a config serializes");
        assert_eq!(form["grand_central"], false);
        let restored: RouterConfig =
            serde_json::from_value(form.clone()).expect("a config reads back");
        assert!(!restored.grand_central);

        // A form written before the switch existed names none and reads as the default.
        let object = form.as_object_mut().expect("a config is an object");
        assert!(object.remove("grand_central").is_some());
        let restored: RouterConfig = serde_json::from_value(form).expect("a config reads back");
        assert!(restored.grand_central);
    }

    #[test]
    fn a_document_path_round_trips_and_its_document_does_not() {
        let config = RouterConfig::default();
        let form = serde_json::to_value(&config).expect("a config serializes");
        assert!(form.get("policy_spec_path").is_none());
        let restored: RouterConfig = serde_json::from_value(form).expect("a config without a path");
        assert!(restored.policy_spec_path.is_none());

        let config = RouterConfig {
            grand_central: true,
            policy_spec_path: Some("routing.yaml".to_owned()),
            policy_spec: Some(config.policy_document().expect("the default document")),
            ..config
        };
        let mut form = serde_json::to_value(&config).expect("a config with a document serializes");
        assert_eq!(form["policy_spec_path"], "routing.yaml");
        assert!(form.get("policy_spec").is_none());
        form["policy_spec"] =
            serde_json::to_value(config.policy_spec).expect("a document serializes");
        let restored: RouterConfig = serde_json::from_value(form).expect("a config with a path");
        assert_eq!(restored.policy_spec_path.as_deref(), Some("routing.yaml"));
        assert!(restored.policy_spec.is_none());
    }

    /// The mode is in the gateway's start-up lines: a worker URL's secret is
    /// never written there, the rest of the derive's form is kept.
    #[test]
    fn routing_mode_debug_masks_the_secret_of_a_worker_url() {
        let regular = RoutingMode::Regular {
            worker_urls: vec!["http://user:secret@127.0.0.1:1".to_string()],
        };
        assert_eq!(
            format!("{regular:?}"),
            r#"Regular { worker_urls: ["http://***@127.0.0.1:1"] }"#
        );
        let pd = RoutingMode::PrefillDecode {
            prefill_urls: vec![("http://user:secret@127.0.0.1:8000".to_string(), Some(8998))],
            decode_urls: vec!["http://127.0.0.1:8001".to_string()],
            prefill_policy: None,
            decode_policy: None,
        };
        let shown = format!("{pd:?}");
        assert!(
            shown.contains(r#"("http://***@127.0.0.1:8000", Some(8998))"#),
            "{shown}"
        );
        assert!(
            shown.contains(r#"decode_urls: ["http://127.0.0.1:8001"]"#),
            "{shown}"
        );
        assert!(!shown.contains("secret"), "{shown}");
    }

    /// A mode with worker pools names the roles a discovery provider fills.
    /// A mode with none names no roles, and a provider refuses it.
    #[test]
    fn a_routing_mode_names_the_roles_discovery_fills() {
        use crate::config::test_support::{
            epd_routing_mode, pd_routing_mode, regular_routing_mode,
        };

        assert_eq!(
            regular_routing_mode().discovery_roles(),
            Some(Roles::Regular)
        );
        assert_eq!(
            pd_routing_mode().discovery_roles(),
            Some(Roles::PrefillDecode)
        );
        assert_eq!(
            epd_routing_mode().discovery_roles(),
            Some(Roles::EncodePrefillDecode)
        );
        for mode in [
            RoutingMode::OpenAI {
                worker_urls: vec![],
            },
            RoutingMode::Anthropic {
                worker_urls: vec![],
            },
            RoutingMode::Gemini {
                worker_urls: vec![],
            },
        ] {
            assert_eq!(mode.discovery_roles(), None, "{mode:?}");
        }
    }

    #[test]
    fn test_router_config_default() {
        let config = RouterConfig::default();

        assert!(
            matches!(config.mode, RoutingMode::Regular { worker_urls } if worker_urls.is_empty())
        );
        assert!(matches!(config.policy, PolicyConfig::Random));
        assert_eq!(config.host, "0.0.0.0");
        assert_eq!(config.port, 3001);
        assert_eq!(config.max_payload_size, 536_870_912);
        assert_eq!(config.max_buffered_request_bytes, 1_048_576);
        assert_eq!(config.request_timeout_secs, 1800);
        assert_eq!(config.grpc_request_timeout_secs, 0);
        assert_eq!(config.upstream_pool_idle_timeout_secs, 3);
        assert_eq!(config.worker_startup_timeout_secs, 1800);
        assert_eq!(config.zmq_startup_timeout_secs, 3600);
        assert_eq!(config.worker_startup_check_interval_secs, 30);
        assert_eq!(config.load_monitor_interval_secs, 10);
        assert!(config.discovery.is_none());
        assert!(config.metrics.is_none());
        assert!(config.trace_config.is_none());
        assert!(config.log_dir.is_none());
        assert!(config.log_level.is_none());
        assert!(!config.tenant_resolution.trust_tenant_header);
        assert_eq!(
            config.tenant_resolution.tenant_header_name,
            DEFAULT_TENANT_HEADER_NAME
        );
    }

    #[test]
    fn test_router_config_new() {
        let mode = RoutingMode::Regular {
            worker_urls: vec!["http://worker1".to_string(), "http://worker2".to_string()],
        };
        let policy = PolicyConfig::RoundRobin;

        let config = RouterConfig::new(mode, policy);

        match config.mode {
            RoutingMode::Regular { worker_urls } => {
                assert_eq!(worker_urls.len(), 2);
                assert_eq!(worker_urls[0], "http://worker1");
                assert_eq!(worker_urls[1], "http://worker2");
            }
            _ => panic!("Expected Regular mode"),
        }

        assert!(matches!(config.policy, PolicyConfig::RoundRobin));
        assert_eq!(config.host, "0.0.0.0");
        assert_eq!(config.port, 3001);
    }

    #[test]
    fn test_router_config_serialization() {
        let config = RouterConfig::builder()
            .regular_mode(vec!["http://worker1".to_string()])
            .random_policy()
            .host("0.0.0.0")
            .port(8080)
            .log_dir("/var/log")
            .log_level("debug")
            .build_unchecked();

        let json = serde_json::to_string(&config).unwrap();
        let deserialized: RouterConfig = serde_json::from_str(&json).unwrap();

        assert_eq!(config.host, deserialized.host);
        assert_eq!(config.port, deserialized.port);
        assert_eq!(config.max_payload_size, deserialized.max_payload_size);
        assert_eq!(config.log_dir, deserialized.log_dir);
        assert_eq!(config.log_level, deserialized.log_level);
        assert!(deserialized.discovery.is_none());
        assert!(deserialized.metrics.is_none());
        assert!(deserialized.trace_config.is_none());
    }

    /// A switched-off overload signal (`null`) must come back off from a
    /// serialize/deserialize round-trip. The field's default is `Some`, so
    /// skipping `None` on serialize would hand the default back on
    /// deserialize and turn the signal on again.
    #[test]
    fn disabled_overload_signals_survive_a_serde_round_trip() {
        let config = RouterConfig {
            worker_overload_waiting_requests: None,
            worker_overload_token_usage: None,
            ..Default::default()
        };
        let json = serde_json::to_string(&config).unwrap();
        let value: serde_json::Value = serde_json::from_str(&json).unwrap();
        assert!(
            value["worker_overload_waiting_requests"].is_null(),
            "a disabled signal is written as null, not left out"
        );
        assert!(value["worker_overload_token_usage"].is_null());

        let back: RouterConfig = serde_json::from_str(&json).unwrap();
        assert_eq!(back.worker_overload_waiting_requests, None);
        assert_eq!(back.worker_overload_token_usage, None);

        let mut without = value;
        without
            .as_object_mut()
            .unwrap()
            .remove("worker_overload_waiting_requests");
        without
            .as_object_mut()
            .unwrap()
            .remove("worker_overload_token_usage");
        let defaulted: RouterConfig = serde_json::from_value(without).unwrap();
        assert_eq!(defaulted.worker_overload_waiting_requests, Some(8));
        assert_eq!(defaulted.worker_overload_token_usage, Some(0.8));
    }

    #[test]
    fn role_dp_awareness_defaults_to_true_in_existing_configs() {
        let mut old = serde_json::to_value(RouterConfig::default()).unwrap();
        let fields = old.as_object_mut().unwrap();
        for role in ["prefill_dp_aware", "decode_dp_aware", "encode_dp_aware"] {
            assert_eq!(fields.remove(role), Some(serde_json::Value::Bool(true)));
        }
        let restored: RouterConfig = serde_json::from_value(old).unwrap();
        assert!(restored.prefill_dp_aware && restored.decode_dp_aware && restored.encode_dp_aware);
    }

    #[test]
    fn test_health_check_port_serde_roundtrip_and_backward_compat() {
        let config = RouterConfig::default();
        assert_eq!(config.health_check_port, None);
        let json = serde_json::to_string(&config).unwrap();
        assert!(
            !json.contains("health_check_port"),
            "None health_check_port must be omitted from serialized config"
        );

        // Existing config files predating the field deserialize cleanly via
        // `#[serde(default)]` (→ None).
        let without: RouterConfig = serde_json::from_str(&json).unwrap();
        assert_eq!(without.health_check_port, None);

        let config = RouterConfig::builder()
            .regular_mode(vec![])
            .health_check_port(Some(8081))
            .build_unchecked();
        let json = serde_json::to_string(&config).unwrap();
        assert!(json.contains("health_check_port"));
        let with: RouterConfig = serde_json::from_str(&json).unwrap();
        assert_eq!(with.health_check_port, Some(8081));
    }

    /// The load monitor's interval in milliseconds is unset by default and
    /// stays out of a serialized configuration, and a configuration written
    /// before the key reads as unset. Where it is set it is the interval
    /// over the seconds, which stand beside it. Where it is not, the
    /// seconds are the interval.
    #[test]
    fn the_load_monitor_interval_in_milliseconds_wins_over_the_seconds() {
        let config = RouterConfig::default();
        assert_eq!(config.load_monitor_interval_ms, None);
        assert_eq!(config.load_monitor_interval(), Duration::from_secs(10));
        let json = serde_json::to_string(&config).unwrap();
        assert!(!json.contains("load_monitor_interval_ms"));
        let without: RouterConfig = serde_json::from_str(&json).unwrap();
        assert_eq!(without.load_monitor_interval_ms, None);

        let config = RouterConfig::builder()
            .regular_mode(vec![])
            .load_monitor_interval_secs(5)
            .load_monitor_interval_ms(Some(250))
            .build_unchecked();
        assert_eq!(config.load_monitor_interval(), Duration::from_millis(250));
        let json = serde_json::to_string(&config).unwrap();
        let with: RouterConfig = serde_json::from_str(&json).unwrap();
        assert_eq!(with.load_monitor_interval_secs, 5);
        assert_eq!(with.load_monitor_interval_ms, Some(250));

        let seconds_alone = RouterConfig {
            load_monitor_interval_secs: 5,
            ..RouterConfig::default()
        };
        assert_eq!(
            seconds_alone.load_monitor_interval(),
            Duration::from_secs(5)
        );
    }

    #[test]
    fn test_admin_listener_serde_roundtrip_and_backward_compat() {
        let config = RouterConfig::default();
        assert_eq!(
            (config.admin_port, config.admin_host.as_deref()),
            (None, None)
        );
        let json = serde_json::to_string(&config).unwrap();
        assert!(!json.contains("admin_port") && !json.contains("admin_host"));

        let without: RouterConfig = serde_json::from_str(&json).unwrap();
        assert_eq!((without.admin_port, without.admin_host), (None, None));

        let config = RouterConfig::builder()
            .regular_mode(vec![])
            .admin_port(Some(9001))
            .admin_host(Some("127.0.0.1".to_string()))
            .build_unchecked();
        let json = serde_json::to_string(&config).unwrap();
        let with: RouterConfig = serde_json::from_str(&json).unwrap();
        assert_eq!(with.admin_port, Some(9001));
        assert_eq!(with.admin_host.as_deref(), Some("127.0.0.1"));
    }

    #[test]
    /// Old configs preserve defaults and explicit media settings round-trip.
    fn test_multimodal_settings_serde_roundtrip_and_backward_compat() {
        let config = RouterConfig::default();
        let json = serde_json::to_string(&config).unwrap();
        for key in [
            "mm_processing",
            "mm_pixel_cache_mb",
            "mm_allowed_media_domains",
            "mm_turbojpeg",
            "mm_fetch_timeout_ms",
            "mm_video_fetch_timeout_ms",
            "mm_fetch_max_retries",
            "mm_fetch_initial_backoff_ms",
            "mm_fetch_max_backoff_ms",
            "rdma_listen_ip",
            "rdma_slot_ttl_s",
        ] {
            assert!(!json.contains(key), "unset {key} must be omitted");
        }

        let mut without: serde_json::Value = serde_json::from_str(&json).unwrap();
        let object = without.as_object_mut().unwrap();
        object.remove("mm_pixel_rdma").unwrap();
        object.remove("mm_allow_private_media_hosts").unwrap();
        object.remove("log_mm_timing").unwrap();
        let without: RouterConfig = serde_json::from_value(without).unwrap();
        assert_eq!(without.mm_processing, None);
        assert_eq!(without.mm_pixel_cache_mb, None);
        assert!(!without.mm_pixel_rdma);
        assert_eq!(without.mm_allowed_media_domains, None);
        assert!(!without.mm_allow_private_media_hosts);
        assert_eq!(without.mm_turbojpeg, None);
        assert_eq!(without.mm_fetch_timeout_ms, None);
        assert_eq!(without.mm_video_fetch_timeout_ms, None);
        assert_eq!(without.mm_fetch_max_retries, None);
        assert_eq!(without.mm_fetch_initial_backoff_ms, None);
        assert_eq!(without.mm_fetch_max_backoff_ms, None);
        assert_eq!(without.rdma_listen_ip, None);
        assert_eq!(without.rdma_slot_ttl_s, None);
        assert!(!without.log_mm_timing);

        let config = RouterConfig::builder()
            .regular_mode(vec![])
            .mm_processing(Some(MmProcessingMode::Worker))
            .mm_pixel_cache_mb(Some(512))
            .mm_pixel_rdma(true)
            .mm_allowed_media_domains(Some(vec!["media.example".to_string()]))
            .mm_allow_private_media_hosts(true)
            .mm_turbojpeg(Some(TurboJpegPolicy::Require))
            .mm_fetch_timeout_ms(Some(60000))
            .mm_video_fetch_timeout_ms(Some(120000))
            .mm_fetch_max_retries(Some(3))
            .mm_fetch_initial_backoff_ms(Some(100))
            .mm_fetch_max_backoff_ms(Some(2000))
            .rdma_listen_ip(Some("10.0.0.7"))
            .rdma_slot_ttl_s(Some(600))
            .log_mm_timing(true)
            .build_unchecked();
        let json = serde_json::to_string(&config).unwrap();
        assert!(json.contains(r#""mm_processing":"worker""#));
        assert!(json.contains(r#""mm_turbojpeg":"require""#));
        let with: RouterConfig = serde_json::from_str(&json).unwrap();
        assert_eq!(with.mm_processing, Some(MmProcessingMode::Worker));
        assert_eq!(with.mm_pixel_cache_mb, Some(512));
        assert!(with.mm_pixel_rdma);
        assert_eq!(
            with.mm_allowed_media_domains.as_deref(),
            Some(&["media.example".to_string()][..])
        );
        assert!(with.mm_allow_private_media_hosts);
        assert_eq!(with.mm_turbojpeg, Some(TurboJpegPolicy::Require));
        assert_eq!(with.mm_fetch_timeout_ms, Some(60000));
        assert_eq!(with.mm_video_fetch_timeout_ms, Some(120000));
        assert_eq!(with.mm_fetch_max_retries, Some(3));
        assert_eq!(with.mm_fetch_initial_backoff_ms, Some(100));
        assert_eq!(with.mm_fetch_max_backoff_ms, Some(2000));
        assert_eq!(with.rdma_listen_ip.as_deref(), Some("10.0.0.7"));
        assert_eq!(with.rdma_slot_ttl_s, Some(600));
        assert!(with.log_mm_timing);
    }

    #[test]
    fn test_max_buffered_request_bytes_serde_default_and_roundtrip() {
        let mut json: serde_json::Value = serde_json::to_value(RouterConfig::default()).unwrap();
        json.as_object_mut()
            .unwrap()
            .remove("max_buffered_request_bytes")
            .unwrap();
        let without: RouterConfig = serde_json::from_value(json).unwrap();
        assert_eq!(without.max_buffered_request_bytes, 1_048_576);

        let config = RouterConfig::builder()
            .regular_mode(vec![])
            .max_buffered_request_bytes(8 * 1024 * 1024)
            .build_unchecked();
        let json = serde_json::to_string(&config).unwrap();
        let with: RouterConfig = serde_json::from_str(&json).unwrap();
        assert_eq!(with.max_buffered_request_bytes, 8 * 1024 * 1024);
    }

    #[test]
    fn test_job_queue_sizing_serde_default_and_roundtrip() {
        let mut json: serde_json::Value = serde_json::to_value(RouterConfig::default()).unwrap();
        let obj = json.as_object_mut().unwrap();
        obj.remove("job_queue_capacity").unwrap();
        obj.remove("job_queue_concurrency").unwrap();
        let without: RouterConfig = serde_json::from_value(json).unwrap();
        assert_eq!(without.job_queue_capacity, 1000);
        assert_eq!(without.job_queue_concurrency, 200);

        let config = RouterConfig::builder()
            .regular_mode(vec![])
            .job_queue_capacity(20_000)
            .job_queue_concurrency(500)
            .build_unchecked();
        let json = serde_json::to_string(&config).unwrap();
        let with: RouterConfig = serde_json::from_str(&json).unwrap();
        assert_eq!(with.job_queue_capacity, 20_000);
        assert_eq!(with.job_queue_concurrency, 500);
    }

    #[test]
    fn test_job_queue_sizing_rejects_zero() {
        // Config-file values bypass the CLI parsers, so validation guards against a zero-capacity
        // channel panic and mirrors the CLI upper bounds.
        for (capacity, concurrency) in [(0, 200), (1000, 0), (1_000_001, 200), (1000, 100_001)] {
            let config = RouterConfig::builder()
                .regular_mode(vec![])
                .job_queue_capacity(capacity)
                .job_queue_concurrency(concurrency)
                .build_unchecked();
            assert!(config.validate().is_err());
        }
    }

    #[test]
    fn test_connection_timeouts_serde_default_and_roundtrip() {
        let mut json: serde_json::Value = serde_json::to_value(RouterConfig::default()).unwrap();
        let object = json.as_object_mut().unwrap();
        object.remove("header_read_timeout_secs").unwrap();
        object.remove("idle_connection_timeout_secs").unwrap();
        let without: RouterConfig = serde_json::from_value(json).unwrap();
        assert_eq!(without.header_read_timeout_secs, 30);
        assert_eq!(without.idle_connection_timeout_secs, 90);

        let config = RouterConfig::builder()
            .regular_mode(vec![])
            .header_read_timeout_secs(0)
            .idle_connection_timeout_secs(0)
            .build_unchecked();
        let json = serde_json::to_string(&config).unwrap();
        let with: RouterConfig = serde_json::from_str(&json).unwrap();
        assert_eq!(with.header_read_timeout_secs, 0);
        assert_eq!(with.idle_connection_timeout_secs, 0);
    }

    /// Older configurations inherit the default. Both protocol limits are inclusive.
    #[test]
    fn http2_connection_window_defaults_and_bounds() {
        let json = serde_json::to_value(RouterConfig::default()).unwrap();
        assert!(json.get("http2_connection_window_bytes").is_none());
        let config: RouterConfig = serde_json::from_value(json).unwrap();
        assert_eq!(config.http2_connection_window_bytes, None);
        for bytes in [65_535, 2_147_483_647] {
            RouterConfig::builder()
                .regular_mode(vec![])
                .http2_connection_window_bytes(Some(bytes))
                .build()
                .unwrap();
        }
        for bytes in [65_534, 2_147_483_648] {
            let err = RouterConfig::builder()
                .regular_mode(vec![])
                .http2_connection_window_bytes(Some(bytes))
                .build()
                .unwrap_err();
            assert!(err.to_string().contains("http2_connection_window_bytes"));
        }
    }

    #[test]
    fn test_max_connections_serde_default_and_roundtrip() {
        let mut json: serde_json::Value = serde_json::to_value(RouterConfig::default()).unwrap();
        json.as_object_mut()
            .unwrap()
            .remove("max_connections")
            .unwrap();
        let without: RouterConfig = serde_json::from_value(json).unwrap();
        assert_eq!(without.max_connections, 0);

        let config = RouterConfig::builder()
            .regular_mode(vec![])
            .max_connections(4096)
            .build_unchecked();
        let json = serde_json::to_string(&config).unwrap();
        let with: RouterConfig = serde_json::from_str(&json).unwrap();
        assert_eq!(with.max_connections, 4096);
    }

    #[test]
    fn test_admin_max_connections_serde_default_and_roundtrip() {
        let mut json: serde_json::Value = serde_json::to_value(RouterConfig::default()).unwrap();
        json.as_object_mut()
            .unwrap()
            .remove("admin_max_connections")
            .unwrap();
        let without: RouterConfig = serde_json::from_value(json).unwrap();
        assert_eq!(without.admin_max_connections, 0);

        let config = RouterConfig::builder()
            .regular_mode(vec![])
            .admin_max_connections(64)
            .build_unchecked();
        let json = serde_json::to_string(&config).unwrap();
        let with: RouterConfig = serde_json::from_str(&json).unwrap();
        assert_eq!(with.admin_max_connections, 64);
    }

    #[test]
    fn test_sse_keepalive_serde_default_and_roundtrip() {
        let mut json: serde_json::Value = serde_json::to_value(RouterConfig::default()).unwrap();
        json.as_object_mut()
            .unwrap()
            .remove("sse_keepalive_secs")
            .unwrap();
        let without: RouterConfig = serde_json::from_value(json).unwrap();
        assert_eq!(without.sse_keepalive_secs, 15);

        let config = RouterConfig::builder()
            .regular_mode(vec![])
            .sse_keepalive_secs(0)
            .build_unchecked();
        let json = serde_json::to_string(&config).unwrap();
        let with: RouterConfig = serde_json::from_str(&json).unwrap();
        assert_eq!(with.sse_keepalive_secs, 0);
    }

    #[test]
    fn test_stream_body_stall_timeout_serde_default_and_roundtrip() {
        let mut json: serde_json::Value = serde_json::to_value(RouterConfig::default()).unwrap();
        json.as_object_mut()
            .unwrap()
            .remove("stream_body_stall_timeout_secs")
            .unwrap();
        let without: RouterConfig = serde_json::from_value(json).unwrap();
        assert_eq!(without.stream_body_stall_timeout_secs, 300);

        let config = RouterConfig::builder()
            .regular_mode(vec![])
            .stream_body_stall_timeout_secs(0)
            .build_unchecked();
        let json = serde_json::to_string(&config).unwrap();
        let with: RouterConfig = serde_json::from_str(&json).unwrap();
        assert_eq!(with.stream_body_stall_timeout_secs, 0);
    }

    #[test]
    fn test_pd_admission_wait_serde_default_and_roundtrip() {
        let mut json: serde_json::Value = serde_json::to_value(RouterConfig::default()).unwrap();
        json.as_object_mut()
            .unwrap()
            .remove("pd_admission_wait_secs")
            .unwrap();
        let without: RouterConfig = serde_json::from_value(json).unwrap();
        assert_eq!(without.pd_admission_wait_secs, 30);

        let config = RouterConfig::builder()
            .regular_mode(vec![])
            .pd_admission_wait_secs(0)
            .build_unchecked();
        let json = serde_json::to_string(&config).unwrap();
        let with: RouterConfig = serde_json::from_str(&json).unwrap();
        assert_eq!(with.pd_admission_wait_secs, 0);
    }

    /// Unset, removal follows discovery and takes only the workers a
    /// provider can give back; an explicit setting wins either way.
    #[test]
    fn unhealthy_removal_follows_discovery_unless_set() {
        use UnhealthyRemovalScope::{AllLocal, Disabled, DiscoveryOwned};
        let scope = |explicit, discovery: bool| {
            let config = RouterConfig {
                health_check: HealthCheckConfig {
                    remove_unhealthy_workers: explicit,
                    ..Default::default()
                },
                discovery: discovery.then(|| {
                    DiscoveryConfig::File(FileDiscoveryConfig {
                        path: "/run/smg/workers.json".into(),
                        check_interval_secs: DEFAULT_DISCOVERY_CHECK_INTERVAL_SECS,
                    })
                }),
                ..Default::default()
            };
            config.unhealthy_removal_scope()
        };
        assert_eq!(scope(None, true), DiscoveryOwned);
        assert_eq!(scope(None, false), Disabled);
        assert_eq!(scope(Some(true), true), AllLocal);
        assert_eq!(scope(Some(true), false), AllLocal);
        assert_eq!(scope(Some(false), true), Disabled);
        assert_eq!(scope(Some(false), false), Disabled);

        let mut json = serde_json::to_value(RouterConfig::default()).unwrap();
        json["health_check"]
            .as_object_mut()
            .unwrap()
            .remove("remove_unhealthy_workers");
        let read: RouterConfig = serde_json::from_value(json).unwrap();
        assert_eq!(read.health_check.remove_unhealthy_workers, None);
    }

    #[test]
    fn effective_queue_size_tracks_auto_bound_and_honors_explicit() {
        let default_cfg = RouterConfig::default();
        assert!(default_cfg.uses_auto_admission_bound());
        assert_eq!(default_cfg.queue_size, None);
        assert_eq!(default_cfg.effective_queue_size(), 10);

        let explicit_100 = RouterConfig {
            queue_size: Some(100),
            ..RouterConfig::default()
        };
        assert_eq!(explicit_100.effective_queue_size(), 100);

        let explicit_0 = RouterConfig {
            queue_size: Some(0),
            ..RouterConfig::default()
        };
        assert_eq!(explicit_0.effective_queue_size(), 0);

        let fixed_cap = RouterConfig {
            max_concurrent_requests: 500,
            ..RouterConfig::default()
        };
        assert!(!fixed_cap.uses_auto_admission_bound());
        assert_eq!(fixed_cap.effective_queue_size(), 100);

        let under_controller = RouterConfig {
            grand_central_address: Some("127.0.0.1:9000".to_owned()),
            ..RouterConfig::default()
        };
        assert!(under_controller.uses_auto_admission_bound());
        assert_eq!(under_controller.effective_queue_size(), 10);

        let under_controller_neg = RouterConfig {
            grand_central_address: Some("127.0.0.1:9000".to_owned()),
            max_concurrent_requests: -2,
            ..RouterConfig::default()
        };
        assert!(under_controller_neg.uses_auto_admission_bound());
        assert_eq!(under_controller_neg.effective_queue_size(), 10);

        let priority = RouterConfig {
            priority_scheduler_enabled: true,
            ..RouterConfig::default()
        };
        assert!(!priority.uses_auto_admission_bound());
        assert_eq!(priority.effective_queue_size(), 100);

        let built_default = RouterConfig::builder()
            .regular_mode(vec![])
            .random_policy()
            .build_unchecked();
        assert_eq!(built_default.queue_size, None);
        assert_eq!(built_default.effective_queue_size(), 10);

        let built_explicit = RouterConfig::builder()
            .regular_mode(vec![])
            .random_policy()
            .queue_size(100)
            .build_unchecked();
        assert_eq!(built_explicit.queue_size, Some(100));
        assert_eq!(built_explicit.effective_queue_size(), 100);

        let built_unset = RouterConfig::builder()
            .regular_mode(vec![])
            .random_policy()
            .queue_size(100)
            .maybe_queue_size(None)
            .build_unchecked();
        assert_eq!(built_unset.queue_size, None);
        assert_eq!(built_unset.effective_queue_size(), 10);

        let mut json = serde_json::to_value(RouterConfig::default()).unwrap();
        let obj = json.as_object_mut().unwrap();
        assert_eq!(obj.get("queue_size"), Some(&serde_json::Value::Null));
        obj.remove("queue_size");
        let omitted: RouterConfig = serde_json::from_value(json.clone()).unwrap();
        assert_eq!(omitted.queue_size, None);
        assert_eq!(omitted.effective_queue_size(), 10);

        json.as_object_mut()
            .unwrap()
            .insert("queue_size".to_owned(), serde_json::json!(100));
        let explicit_json: RouterConfig = serde_json::from_value(json.clone()).unwrap();
        assert_eq!(explicit_json.queue_size, Some(100));
        assert_eq!(explicit_json.effective_queue_size(), 100);

        json.as_object_mut()
            .unwrap()
            .insert("queue_size".to_owned(), serde_json::json!(0));
        let zero_json: RouterConfig = serde_json::from_value(json).unwrap();
        assert_eq!(zero_json.queue_size, Some(0));
        assert_eq!(zero_json.effective_queue_size(), 0);
    }

    #[test]
    fn alias_field_spellings_deserialize_and_serialize_canonically() {
        let mut json = serde_json::to_value(RouterConfig::default()).unwrap();
        let obj = json.as_object_mut().unwrap();
        let v = obj.remove("routing_key_override").unwrap();
        obj.insert("sticky_sessions".to_string(), v);
        let hc = obj
            .get_mut("health_check")
            .unwrap()
            .as_object_mut()
            .unwrap();
        hc.remove("remove_unhealthy_workers").unwrap();
        hc.insert(
            "worker_auto_recovery".to_string(),
            serde_json::Value::Bool(true),
        );
        let cfg: RouterConfig = serde_json::from_value(json).unwrap();
        assert_eq!(cfg.health_check.remove_unhealthy_workers, Some(true));
        let out = serde_json::to_string(&cfg).unwrap();
        assert!(out.contains("routing_key_override"));
        assert!(out.contains("remove_unhealthy_workers"));
        assert!(!out.contains("sticky_sessions"));
        assert!(!out.contains("worker_auto_recovery"));
    }

    #[test]
    fn policy_alias_field_spellings_deserialize_identically() {
        let canonical: PolicyConfig = serde_json::from_value(serde_json::json!({
            "type": "cache_aware",
            "cache_threshold": 0.6,
            "balance_abs_threshold": 8,
            "balance_rel_threshold": 1.2,
            "eviction_interval_secs": 60,
            "max_tree_size": 1024,
        }))
        .unwrap();
        let aliased: PolicyConfig = serde_json::from_value(serde_json::json!({
            "type": "cache_aware",
            "cache_match_threshold": 0.6,
            "spill_abs_threshold": 8,
            "spill_rel_threshold": 1.2,
            "eviction_interval_secs": 60,
            "max_tree_size": 1024,
        }))
        .unwrap();
        assert_eq!(format!("{canonical:?}"), format!("{aliased:?}"));
        let out = serde_json::to_string(&aliased).unwrap();
        assert!(!out.contains("cache_match_threshold"));
        assert!(!out.contains("spill_abs_threshold"));

        let manual: PolicyConfig = serde_json::from_value(serde_json::json!({
            "type": "manual",
            "sticky_key_idle_secs": 123,
        }))
        .unwrap();
        match manual {
            PolicyConfig::Manual { max_idle_secs, .. } => assert_eq!(max_idle_secs, 123),
            other => panic!("expected manual policy, got {other:?}"),
        }

        let override_cfg: RoutingKeyOverrideConfig = serde_json::from_value(serde_json::json!({
            "enabled": true,
            "sticky_key_idle_secs": 321,
        }))
        .unwrap();
        assert_eq!(override_cfg.max_idle_secs, 321);
    }

    #[test]
    fn test_routing_key_override_serde_default_and_roundtrip() {
        let json: serde_json::Value = serde_json::json!({ "enabled": true });
        let cfg: RoutingKeyOverrideConfig = serde_json::from_value(json).unwrap();
        assert!(cfg.enabled);
        assert_eq!(cfg.assignment_mode, ManualAssignmentMode::Delegate);
        assert_eq!(cfg.headers, vec!["x-smg-routing-key".to_string()]);

        let cfg = RoutingKeyOverrideConfig {
            enabled: true,
            assignment_mode: ManualAssignmentMode::MinLoad,
            headers: vec!["x-routing-key".into(), "x-smg-routing-key".into()],
            ..Default::default()
        };
        let json = serde_json::to_string(&cfg).unwrap();
        let roundtripped: RoutingKeyOverrideConfig = serde_json::from_str(&json).unwrap();
        assert_eq!(roundtripped.assignment_mode, ManualAssignmentMode::MinLoad);
        assert_eq!(
            roundtripped.headers,
            vec!["x-routing-key".to_string(), "x-smg-routing-key".to_string()]
        );
    }

    #[test]
    fn delegate_assignment_mode_survives_serde_roundtrip() {
        let json = serde_json::to_string(&ManualAssignmentMode::Delegate).unwrap();
        assert_eq!(json, "\"delegate\"");
        let back: ManualAssignmentMode = serde_json::from_str(&json).unwrap();
        assert_eq!(back, ManualAssignmentMode::Delegate);

        let cfg = RoutingKeyOverrideConfig {
            enabled: true,
            assignment_mode: ManualAssignmentMode::Delegate,
            ..Default::default()
        };
        let json = serde_json::to_string(&cfg).unwrap();
        let roundtripped: RoutingKeyOverrideConfig = serde_json::from_str(&json).unwrap();
        assert_eq!(roundtripped.assignment_mode, ManualAssignmentMode::Delegate);
    }

    #[test]
    fn assignment_mode_defaults_split_by_context() {
        assert_eq!(
            ManualAssignmentMode::default(),
            ManualAssignmentMode::Random
        );
        assert_eq!(
            RoutingKeyOverrideConfig::default().assignment_mode,
            ManualAssignmentMode::Delegate
        );
    }

    #[test]
    fn grouped_dp_sticky_is_off_unless_configured_and_spelled_as_the_flag() {
        let mut json = serde_json::to_value(RouterConfig::default()).unwrap();
        assert_eq!(json["grouped_dp_sticky"], "off");
        json.as_object_mut().unwrap().remove("grouped_dp_sticky");
        let read: RouterConfig = serde_json::from_value(json).unwrap();
        assert_eq!(read.grouped_dp_sticky, GroupedDpSticky::Off);

        let flag_values: Vec<String> = GroupedDpSticky::value_variants()
            .iter()
            .filter_map(GroupedDpSticky::to_possible_value)
            .map(|value| value.get_name().to_owned())
            .collect();
        assert_eq!(flag_values, ["off", "hash"]);
        for &sticky in GroupedDpSticky::value_variants() {
            let json = serde_json::to_value(sticky).unwrap();
            assert_eq!(json, sticky.as_str());
            assert_eq!(
                serde_json::from_value::<GroupedDpSticky>(json).unwrap(),
                sticky
            );
            assert_eq!(sticky.as_str().parse::<GroupedDpSticky>(), Ok(sticky));
        }
        for refused in ["least_load", "HASH", " hash", ""] {
            assert!(refused.parse::<GroupedDpSticky>().is_err(), "{refused:?}");
        }
        assert!(serde_json::from_value::<GroupedDpSticky>(serde_json::json!("sticky")).is_err());
    }

    #[test]
    fn test_routing_mode_is_pd_mode() {
        let regular = RoutingMode::Regular {
            worker_urls: vec!["http://worker1".to_string()],
        };
        assert!(!regular.is_pd_mode());

        let pd = RoutingMode::PrefillDecode {
            prefill_urls: vec![("http://prefill1".to_string(), Some(8001))],
            decode_urls: vec!["http://decode1".to_string()],
            prefill_policy: None,
            decode_policy: None,
        };
        assert!(pd.is_pd_mode());
    }

    #[test]
    fn test_routing_mode_worker_count() {
        let regular = RoutingMode::Regular {
            worker_urls: vec![
                "http://worker1".to_string(),
                "http://worker2".to_string(),
                "http://worker3".to_string(),
            ],
        };
        assert_eq!(regular.worker_count(), 3);

        let pd = RoutingMode::PrefillDecode {
            prefill_urls: vec![
                ("http://prefill1".to_string(), Some(8001)),
                ("http://prefill2".to_string(), None),
            ],
            decode_urls: vec![
                "http://decode1".to_string(),
                "http://decode2".to_string(),
                "http://decode3".to_string(),
            ],
            prefill_policy: None,
            decode_policy: None,
        };
        assert_eq!(pd.worker_count(), 5);

        let empty_regular = RoutingMode::Regular {
            worker_urls: vec![],
        };
        assert_eq!(empty_regular.worker_count(), 0);
    }

    #[test]
    fn test_routing_mode_connection_mode() {
        let http_regular = RoutingMode::Regular {
            worker_urls: vec!["http://worker1:8000".to_string()],
        };
        assert_eq!(http_regular.connection_mode(), ConnectionMode::Http);

        let grpc_then_zmq = RoutingMode::EncodePrefillDecode {
            encode_urls: vec![("grpc://encode:50051".to_string(), None)],
            prefill_urls: vec![("ipc:///tmp/prefill.ipc".to_string(), None)],
            decode_urls: vec!["http://decode:8001".to_string()],
            encode_policy: None,
            prefill_policy: None,
            decode_policy: None,
        };
        assert_eq!(grpc_then_zmq.connection_mode(), ConnectionMode::Grpc);

        let zmq_pd = RoutingMode::PrefillDecode {
            prefill_urls: vec![("http://prefill:8000".to_string(), None)],
            decode_urls: vec!["tcp://127.0.0.1:5555".to_string()],
            prefill_policy: None,
            decode_policy: None,
        };
        assert_eq!(zmq_pd.connection_mode(), ConnectionMode::Zmq);

        let provider_http = RoutingMode::OpenAI {
            worker_urls: vec!["https://provider.example".to_string()],
        };
        assert_eq!(provider_http.connection_mode(), ConnectionMode::Http);
    }

    #[test]
    fn test_routing_mode_serialization() {
        let regular = RoutingMode::Regular {
            worker_urls: vec!["http://worker1".to_string()],
        };
        let json = serde_json::to_string(&regular).unwrap();
        assert!(json.contains("\"type\":\"regular\""));
        assert!(json.contains("\"worker_urls\""));

        let pd = RoutingMode::PrefillDecode {
            prefill_urls: vec![("http://prefill1".to_string(), Some(8001))],
            decode_urls: vec!["http://decode1".to_string()],
            prefill_policy: None,
            decode_policy: None,
        };
        let json = serde_json::to_string(&pd).unwrap();
        assert!(json.contains("\"type\":\"prefill_decode\""));
        assert!(json.contains("\"prefill_urls\""));
        assert!(json.contains("\"decode_urls\""));
    }

    #[test]
    fn test_policy_config_name() {
        assert_eq!(PolicyConfig::Random.name(), "random");
        assert_eq!(PolicyConfig::RoundRobin.name(), "round_robin");
        assert_eq!(PolicyConfig::Passthrough.name(), "passthrough");

        let cache_aware = PolicyConfig::cache_aware(0.8, 10, 1.5, 300, 1000);
        assert_eq!(cache_aware.name(), "cache_aware");

        let power_of_two = PolicyConfig::PowerOfTwo {
            load_metric: Default::default(),
        };
        assert_eq!(power_of_two.name(), "power_of_two");
    }

    #[test]
    fn test_policy_config_serialization() {
        let random = PolicyConfig::Random;
        let json = serde_json::to_string(&random).unwrap();
        assert_eq!(json, r#"{"type":"random"}"#);

        let cache_aware = PolicyConfig::cache_aware(0.8, 10, 1.5, 300, 1000);
        let json = serde_json::to_string(&cache_aware).unwrap();
        assert!(json.contains("\"type\":\"cache_aware\""));
        assert!(json.contains("\"cache_threshold\":0.8"));
        assert!(json.contains("\"balance_abs_threshold\":10"));

        let power_of_two = PolicyConfig::PowerOfTwo {
            load_metric: Default::default(),
        };
        let json = serde_json::to_string(&power_of_two).unwrap();
        assert!(json.contains("\"type\":\"power_of_two\""));
        assert!(!json.contains("load_check_interval_secs"));
    }

    #[test]
    fn test_cache_aware_parameters() {
        let cache_aware = PolicyConfig::cache_aware(0.75, 20, 2.0, 600, 5000);

        match cache_aware {
            PolicyConfig::CacheAware {
                cache_threshold,
                balance_abs_threshold,
                balance_rel_threshold,
                eviction_interval_secs,
                max_tree_size,
                ..
            } => {
                assert!((cache_threshold - 0.75).abs() < 0.0001);
                assert_eq!(balance_abs_threshold, 20);
                assert!((balance_rel_threshold - 2.0).abs() < 0.0001);
                assert_eq!(eviction_interval_secs, 600);
                assert_eq!(max_tree_size, 5000);
            }
            _ => panic!("Expected CacheAware"),
        }
    }

    /// The constructor's policy is the one a configuration file yields when
    /// it names the five thresholds and nothing else.
    #[test]
    fn cache_aware_constructor_matches_the_file_defaults() {
        let json = r#"{
            "type": "cache_aware",
            "cache_threshold": 0.5,
            "balance_abs_threshold": 32,
            "balance_rel_threshold": 1.1,
            "eviction_interval_secs": 60,
            "max_tree_size": 1000
        }"#;
        let from_file: PolicyConfig = serde_json::from_str(json).unwrap();
        assert_eq!(
            serde_json::to_value(PolicyConfig::cache_aware(0.5, 32, 1.1, 60, 1000)).unwrap(),
            serde_json::to_value(from_file).unwrap()
        );
    }

    #[test]
    fn test_cache_aware_pressure_knobs_default_off_when_absent() {
        let json = r#"{
            "type": "cache_aware",
            "cache_threshold": 0.5,
            "balance_abs_threshold": 32,
            "balance_rel_threshold": 1.1,
            "eviction_interval_secs": 60,
            "max_tree_size": 1000
        }"#;
        let policy: PolicyConfig = serde_json::from_str(json).unwrap();
        match policy {
            PolicyConfig::CacheAware {
                overlap_decay,
                selection_temperature,
                ..
            } => {
                assert_eq!(overlap_decay, 0.0);
                assert_eq!(selection_temperature, 0.0);
            }
            _ => panic!("Expected CacheAware"),
        }
    }

    #[test]
    fn test_cache_aware_prefix_margin_defaults_to_unpriced_and_round_trips() {
        let json = r#"{
            "type": "cache_aware",
            "cache_threshold": 0.5,
            "balance_abs_threshold": 32,
            "balance_rel_threshold": 1.1,
            "eviction_interval_secs": 60,
            "max_tree_size": 1000
        }"#;
        match serde_json::from_str(json).unwrap() {
            PolicyConfig::CacheAware {
                balance_prefix_margin_tokens,
                ..
            } => assert_eq!(balance_prefix_margin_tokens, 0),
            _ => panic!("Expected CacheAware"),
        }

        let json = r#"{
            "type": "cache_aware",
            "cache_threshold": 0.5,
            "balance_abs_threshold": 32,
            "balance_rel_threshold": 1.1,
            "balance_prefix_margin_tokens": 1024,
            "eviction_interval_secs": 60,
            "max_tree_size": 1000
        }"#;
        let policy: PolicyConfig = serde_json::from_str(json).unwrap();
        let serialized = serde_json::to_string(&policy).unwrap();
        match serde_json::from_str(&serialized).unwrap() {
            PolicyConfig::CacheAware {
                balance_prefix_margin_tokens,
                ..
            } => assert_eq!(balance_prefix_margin_tokens, 1024),
            _ => panic!("Expected CacheAware"),
        }
    }

    #[test]
    fn test_cache_aware_uncached_credit_defaults_off_when_absent_and_round_trips() {
        let json = r#"{
            "type": "cache_aware",
            "cache_threshold": 0.5,
            "balance_abs_threshold": 32,
            "balance_rel_threshold": 1.1,
            "eviction_interval_secs": 60,
            "max_tree_size": 1000
        }"#;
        match serde_json::from_str(json).unwrap() {
            PolicyConfig::CacheAware {
                balance_uncached_credit,
                ..
            } => assert!(!balance_uncached_credit),
            _ => panic!("Expected CacheAware"),
        }

        let json = r#"{
            "type": "cache_aware",
            "cache_threshold": 0.5,
            "balance_abs_threshold": 32,
            "balance_rel_threshold": 1.1,
            "balance_uncached_credit": true,
            "eviction_interval_secs": 60,
            "max_tree_size": 1000
        }"#;
        let policy: PolicyConfig = serde_json::from_str(json).unwrap();
        let serialized = serde_json::to_string(&policy).unwrap();
        match serde_json::from_str(&serialized).unwrap() {
            PolicyConfig::CacheAware {
                balance_uncached_credit,
                ..
            } => assert!(balance_uncached_credit),
            _ => panic!("Expected CacheAware"),
        }
    }

    #[test]
    fn test_cache_aware_index_fields_default_when_absent() {
        let json = r#"{
            "type": "cache_aware",
            "cache_threshold": 0.5,
            "balance_abs_threshold": 32,
            "balance_rel_threshold": 1.1,
            "eviction_interval_secs": 60,
            "max_tree_size": 1000
        }"#;
        let policy: PolicyConfig = serde_json::from_str(json).unwrap();
        match policy {
            PolicyConfig::CacheAware {
                cache_index,
                cache_ttl_secs,
                cache_boundaries,
                ..
            } => {
                assert_eq!(cache_index, CacheIndexKind::Tree);
                assert_eq!(cache_ttl_secs, None);
                assert_eq!(CacheIndexKind::Tree.default_ttl_secs(), 86_400);
                assert_eq!(CacheIndexKind::Hash.default_ttl_secs(), 180);
                assert!(cache_boundaries.is_empty());
            }
            _ => panic!("Expected CacheAware"),
        }
    }

    #[test]
    fn test_cache_aware_index_fields_round_trip() {
        let json = r#"{
            "type": "cache_aware",
            "cache_threshold": 0.5,
            "balance_abs_threshold": 32,
            "balance_rel_threshold": 1.1,
            "eviction_interval_secs": 60,
            "max_tree_size": 1000,
            "cache_index": "hash",
            "cache_ttl_secs": 90,
            "cache_boundaries": [2048, 8192]
        }"#;
        let policy: PolicyConfig = serde_json::from_str(json).unwrap();
        let serialized = serde_json::to_string(&policy).unwrap();
        assert!(serialized.contains("\"cache_index\":\"hash\""));
        assert!(serialized.contains("\"cache_ttl_secs\":90"));
        assert!(serialized.contains("\"cache_boundaries\":[2048,8192]"));
        match serde_json::from_str::<PolicyConfig>(&serialized).unwrap() {
            PolicyConfig::CacheAware {
                cache_index,
                cache_ttl_secs,
                cache_boundaries,
                ..
            } => {
                assert_eq!(cache_index, CacheIndexKind::Hash);
                assert_eq!(cache_ttl_secs, Some(90));
                assert_eq!(cache_boundaries, vec![2048, 8192]);
            }
            _ => panic!("Expected CacheAware"),
        }
    }

    #[test]
    fn test_router_config_cache_boundaries_default_and_skip() {
        let config = RouterConfig::default();
        assert!(config.cache_boundaries.is_empty());
        let json = serde_json::to_string(&config).unwrap();
        assert!(!json.contains("cache_boundaries"));

        let with_boundaries = RouterConfig {
            cache_boundaries: vec![16, 64],
            ..Default::default()
        };
        let json = serde_json::to_string(&with_boundaries).unwrap();
        assert!(json.contains("\"cache_boundaries\":[16,64]"));
        let parsed: RouterConfig = serde_json::from_str(&json).unwrap();
        assert_eq!(parsed.cache_boundaries, vec![16, 64]);
    }

    #[test]
    fn test_power_of_two_parameters() {
        assert_eq!(
            PowerOfTwoLoadMetric::parse("resident_tokens:62500"),
            Some(PowerOfTwoLoadMetric::ResidentTokens {
                request_tokens: 62_500
            })
        );
        assert_eq!(PowerOfTwoLoadMetric::parse("resident_tokens"), None);
        assert_eq!(PowerOfTwoLoadMetric::parse("resident_tokens:-1"), None);
        let power_of_two = PolicyConfig::PowerOfTwo {
            load_metric: PowerOfTwoLoadMetric::LeastRequests,
        };

        match power_of_two {
            PolicyConfig::PowerOfTwo { load_metric } => {
                assert!(matches!(load_metric, PowerOfTwoLoadMetric::LeastRequests));
            }
            _ => panic!("Expected PowerOfTwo"),
        }
    }

    #[test]
    fn test_bucket_parameters() {
        let bucket = PolicyConfig::Bucket {
            balance_abs_threshold: 20,
            balance_rel_threshold: 2.0,
            bucket_adjust_interval_secs: 5,
        };

        match bucket {
            PolicyConfig::Bucket {
                balance_abs_threshold,
                balance_rel_threshold,
                bucket_adjust_interval_secs,
            } => {
                assert_eq!(balance_abs_threshold, 20);
                assert!((balance_rel_threshold - 2.0).abs() < 0.0001);
                assert_eq!(bucket_adjust_interval_secs, 5);
            }
            _ => panic!("Expected Bucket"),
        }
    }

    #[test]
    fn test_discovery_config_default() {
        let config = KubernetesDiscoveryConfig::default();

        assert!(config.namespace.is_none());
        assert_eq!(config.port, 8000);
        assert_eq!(config.check_interval_secs, 120);
        assert!(config.selector.is_empty());
        assert!(config.encode_selector.is_empty());
        assert!(config.prefill_selector.is_empty());
        assert!(config.decode_selector.is_empty());
        assert_eq!(config.bootstrap_port_annotation, "sglang.ai/bootstrap-port");
        assert_eq!(config.kv_connector_annotation, "smg.ai/kv-connector");
        assert_eq!(config.kv_engine_id_annotation, "smg.ai/kv-engine-id");
        assert_eq!(config.pairing_protocol_label, "smg.ai/pairing-protocol");
    }

    #[test]
    fn test_discovery_config_with_selectors() {
        let mut selector = HashMap::new();
        selector.insert("app".to_string(), "sglang".to_string());
        selector.insert("role".to_string(), "worker".to_string());

        let config = KubernetesDiscoveryConfig {
            namespace: Some("default".to_string()),
            port: 9000,
            check_interval_secs: 30,
            selector: selector.clone(),
            encode_selector: selector.clone(),
            prefill_selector: selector.clone(),
            decode_selector: selector.clone(),
            bootstrap_port_annotation: "custom.io/port".to_string(),
            worker_ports_annotation: "smg.ai/worker-ports".to_string(),
            kv_connector_annotation: "custom.io/kv-connector".to_string(),
            kv_engine_id_annotation: "custom.io/kv-engine-id".to_string(),
            pairing_protocol_label: "custom.io/pairing-protocol".to_string(),
            router_selector: HashMap::new(),
            router_mesh_port_annotation: "sglang.ai/mesh-port".to_string(),
            model_id_source: None,
        };

        assert_eq!(config.namespace, Some("default".to_string()));
        assert_eq!(config.port, 9000);
        assert_eq!(config.selector.len(), 2);
        assert_eq!(config.selector.get("app"), Some(&"sglang".to_string()));
    }

    #[test]
    fn test_discovery_config_namespace() {
        let config = KubernetesDiscoveryConfig {
            namespace: None,
            ..Default::default()
        };
        assert!(config.namespace.is_none());

        let config = KubernetesDiscoveryConfig {
            namespace: Some("production".to_string()),
            ..Default::default()
        };
        assert_eq!(config.namespace, Some("production".to_string()));
    }

    /// `discovery` as `RouterConfig` reads it, from a JSON object.
    fn read_discovery(discovery: serde_json::Value) -> Option<DiscoveryConfig> {
        let mut config = serde_json::to_value(RouterConfig::default()).unwrap();
        config["discovery"] = discovery;
        serde_json::from_value::<RouterConfig>(config)
            .unwrap()
            .discovery
    }

    /// The fields the discovery object has always required.
    fn kubernetes_fields() -> serde_json::Value {
        serde_json::json!({
            "namespace": "prod",
            "port": 8000,
            "check_interval_secs": 60,
            "selector": { "app": "sglang" },
            "prefill_selector": {},
            "decode_selector": {},
            "bootstrap_port_annotation": "sglang.ai/bootstrap-port",
        })
    }

    fn with(mut base: serde_json::Value, key: &str, value: serde_json::Value) -> serde_json::Value {
        base[key] = value;
        base
    }

    #[test]
    fn legacy_flat_discovery_reads_as_kubernetes() {
        let legacy = with(kubernetes_fields(), "enabled", true.into());
        let Some(DiscoveryConfig::Kubernetes(kubernetes)) = read_discovery(legacy) else {
            panic!("expected Kubernetes discovery");
        };
        assert_eq!(kubernetes.namespace.as_deref(), Some("prod"));
        assert_eq!(
            kubernetes.selector.get("app").map(String::as_str),
            Some("sglang")
        );
    }

    /// A missing tag means Kubernetes even without the legacy `enabled`:
    /// presence alone turns discovery on.
    #[test]
    fn untagged_discovery_without_enabled_reads_as_kubernetes() {
        assert!(matches!(
            read_discovery(kubernetes_fields()),
            Some(DiscoveryConfig::Kubernetes(_))
        ));
    }

    #[test]
    fn tagged_kubernetes_discovery_reads_as_kubernetes() {
        let tagged = with(kubernetes_fields(), "provider", "kubernetes".into());
        assert!(matches!(
            read_discovery(tagged),
            Some(DiscoveryConfig::Kubernetes(_))
        ));
    }

    /// `enabled: false` is dropped at deserialization, so writing the config
    /// back out cannot turn discovery on.
    #[test]
    fn disabled_legacy_discovery_reads_as_none_and_stays_none() {
        let disabled = with(kubernetes_fields(), "enabled", false.into());
        assert!(read_discovery(disabled.clone()).is_none());

        let mut config = serde_json::to_value(RouterConfig::default()).unwrap();
        config["discovery"] = disabled;
        let config: RouterConfig = serde_json::from_value(config).unwrap();
        let reread: RouterConfig =
            serde_json::from_str(&serde_json::to_string(&config).unwrap()).unwrap();
        assert!(reread.discovery.is_none());
    }

    /// Canonical output carries the tag and no `enabled`, and reads back to
    /// the same config.
    #[test]
    fn discovery_serializes_tagged_without_enabled() {
        let discovery = DiscoveryConfig::Kubernetes(KubernetesDiscoveryConfig {
            namespace: Some("prod".to_string()),
            ..Default::default()
        });
        let written = serde_json::to_value(&discovery).unwrap();
        assert_eq!(written["provider"], "kubernetes");
        assert!(written.get("enabled").is_none());
        assert_eq!(read_discovery(written), Some(discovery));
    }

    #[test]
    fn legacy_flat_discovery_reads_from_yaml() {
        let yaml = "
discovery:
  enabled: true
  port: 8000
  check_interval_secs: 60
  selector: { app: sglang }
  prefill_selector: {}
  decode_selector: {}
  bootstrap_port_annotation: sglang.ai/bootstrap-port
";
        let mut config = serde_json::to_value(RouterConfig::default()).unwrap();
        let overlay: serde_json::Value = serde_yaml::from_str(yaml).unwrap();
        for (key, value) in overlay.as_object().unwrap() {
            config[key] = value.clone();
        }
        let config: RouterConfig = serde_json::from_value(config).unwrap();
        assert!(matches!(
            config.discovery,
            Some(DiscoveryConfig::Kubernetes(_))
        ));
    }

    /// The file provider is the tag plus its path; the interval defaults.
    #[test]
    fn tagged_file_discovery_reads_with_the_default_interval() {
        let discovery = read_discovery(serde_json::json!({
            "provider": "file",
            "path": "/run/smg/workers.json",
        }));
        assert_eq!(
            discovery,
            Some(DiscoveryConfig::File(FileDiscoveryConfig {
                path: "/run/smg/workers.json".into(),
                check_interval_secs: DEFAULT_DISCOVERY_CHECK_INTERVAL_SECS,
            }))
        );
        let written = serde_json::to_value(discovery.unwrap()).unwrap();
        assert_eq!(written["provider"], "file");
    }

    /// The Slurm provider needs only its tag, a mapping and a port; the rest
    /// default.
    #[test]
    fn tagged_slurm_discovery_reads_with_defaults() {
        let discovery = read_discovery(serde_json::json!({
            "provider": "slurm",
            "job_names": ["smg-worker"],
            "port": 8000,
        }));
        assert_eq!(
            discovery,
            Some(DiscoveryConfig::Slurm(SlurmDiscoveryConfig {
                job_names: vec!["smg-worker".to_string()],
                encode_job_names: vec![],
                prefill_job_names: vec![],
                decode_job_names: vec![],
                port: 8000,
                bootstrap_port: None,
                user: None,
                account: None,
                partition: None,
                check_interval_secs: DEFAULT_DISCOVERY_CHECK_INTERVAL_SECS,
            }))
        );
        let written = serde_json::to_value(discovery.unwrap()).unwrap();
        assert_eq!(written["provider"], "slurm");
    }

    /// The Consul provider needs only its tag and a service; the address and
    /// datacenter default at runtime, the interval here.
    #[test]
    fn tagged_consul_discovery_reads_with_defaults() {
        let discovery = read_discovery(serde_json::json!({
            "provider": "consul",
            "service": "smg-worker",
        }));
        assert_eq!(
            discovery,
            Some(DiscoveryConfig::Consul(ConsulDiscoveryConfig {
                service: "smg-worker".to_string(),
                address: None,
                datacenter: None,
                check_interval_secs: DEFAULT_DISCOVERY_CHECK_INTERVAL_SECS,
            }))
        );
        let written = serde_json::to_value(discovery.unwrap()).unwrap();
        assert_eq!(written["provider"], "consul");
    }

    #[test]
    fn unknown_discovery_provider_is_rejected() {
        let mut config = serde_json::to_value(RouterConfig::default()).unwrap();
        config["discovery"] = with(kubernetes_fields(), "provider", "zookeeper".into());
        let err = serde_json::from_value::<RouterConfig>(config).unwrap_err();
        assert!(err.to_string().contains("zookeeper"), "{err}");
    }

    #[test]
    fn non_boolean_discovery_enabled_is_rejected() {
        let mut config = serde_json::to_value(RouterConfig::default()).unwrap();
        config["discovery"] = with(kubernetes_fields(), "enabled", "yes".into());
        let err = serde_json::from_value::<RouterConfig>(config).unwrap_err();
        assert!(err.to_string().contains("discovery.enabled"), "{err}");
    }

    #[test]
    fn test_metrics_config_default() {
        let config = MetricsConfig::default();

        assert_eq!(config.port, 29000);
        assert_eq!(config.host, "0.0.0.0");
    }

    #[test]
    fn metrics_host_defaults_to_the_serving_listeners_family() {
        for (server_host, expected) in [
            ("[::]", "::"),
            ("::", "::"),
            ("[::1]", "::"),
            ("fd00::1", "::"),
            ("[fd00::1]", "::"),
            ("0.0.0.0", "0.0.0.0"),
            ("127.0.0.1", "0.0.0.0"),
            ("10.0.0.7", "0.0.0.0"),
            ("localhost", "0.0.0.0"),
            ("", "0.0.0.0"),
        ] {
            assert_eq!(
                MetricsConfig::default_host_for(server_host),
                expected,
                "server host {server_host:?}"
            );
        }
    }

    #[test]
    fn test_metrics_config_custom() {
        let config = MetricsConfig {
            port: 9090,
            host: "0.0.0.0".to_string(),
        };

        assert_eq!(config.port, 9090);
        assert_eq!(config.host, "0.0.0.0");
    }

    #[test]
    fn test_trace_config_default() {
        let config = TraceConfig::default();

        assert!(!config.enable_trace);
        assert_eq!(config.otlp_traces_endpoint, "localhost:4317");
    }

    #[test]
    fn test_trace_config_custom() {
        let config = TraceConfig {
            enable_trace: true,
            otlp_traces_endpoint: "otel-collector:4317".to_string(),
        };

        assert!(config.enable_trace);
        assert_eq!(config.otlp_traces_endpoint, "otel-collector:4317");
    }

    #[test]
    fn test_mode_type() {
        let config = RouterConfig::builder()
            .regular_mode(vec![])
            .build_unchecked();
        assert_eq!(config.mode_type(), "regular");

        let config = RouterConfig::builder()
            .prefill_decode_mode(vec![], vec![])
            .build_unchecked();
        assert_eq!(config.mode_type(), "prefill_decode");
    }

    #[test]
    fn test_has_service_discovery() {
        let config = RouterConfig::default();
        assert!(!config.has_service_discovery());

        let config = RouterConfig::builder().enable_discovery().build_unchecked();
        assert!(config.has_service_discovery());
    }

    #[test]
    fn test_large_worker_lists() {
        let large_urls: Vec<String> = (0..1000).map(|i| format!("http://worker{i}")).collect();

        let config = RouterConfig::builder()
            .regular_mode(large_urls.clone())
            .build_unchecked();

        assert_eq!(config.mode.worker_count(), 1000);

        let json = serde_json::to_string(&config).unwrap();
        let deserialized: RouterConfig = serde_json::from_str(&json).unwrap();

        match deserialized.mode {
            RoutingMode::Regular { worker_urls } => {
                assert_eq!(worker_urls.len(), 1000);
            }
            _ => panic!("Expected Regular mode"),
        }
    }

    #[test]
    fn test_unicode_in_config() {
        let config = RouterConfig::builder()
            .regular_mode(vec![
                "http://работник1".to_string(),
                "http://工作者2".to_string(),
            ])
            .log_dir("/日志/目录")
            .build_unchecked();

        let json = serde_json::to_string(&config).unwrap();
        let deserialized: RouterConfig = serde_json::from_str(&json).unwrap();

        match deserialized.mode {
            RoutingMode::Regular { worker_urls } => {
                assert_eq!(worker_urls[0], "http://работник1");
                assert_eq!(worker_urls[1], "http://工作者2");
            }
            _ => panic!("Expected Regular mode"),
        }

        assert_eq!(deserialized.log_dir, Some("/日志/目录".to_string()));
    }

    #[test]
    fn test_empty_string_fields() {
        let config = RouterConfig::builder()
            .host("")
            .log_dir("")
            .log_level("")
            .build_unchecked();

        assert_eq!(config.host, "");
        assert_eq!(config.log_dir, Some(String::new()));
        assert_eq!(config.log_level, Some(String::new()));
    }

    #[test]
    fn test_full_pd_mode_config() {
        let config = RouterConfig::builder()
            .prefill_decode_mode(
                vec![
                    ("http://prefill1:8000".to_string(), Some(8001)),
                    ("http://prefill2:8000".to_string(), None),
                ],
                vec![
                    "http://decode1:8000".to_string(),
                    "http://decode2:8000".to_string(),
                ],
            )
            .power_of_two_policy()
            .host("0.0.0.0")
            .port(3000)
            .max_payload_size(1048576)
            .request_timeout_secs(120)
            .worker_startup_timeout_secs(60)
            .worker_startup_check_interval_secs(5)
            .maybe_discovery(Some(
                KubernetesDiscoveryConfig {
                    namespace: Some("sglang".to_string()),
                    ..Default::default()
                }
                .into(),
            ))
            .enable_metrics("0.0.0.0", 9090)
            .enable_trace("localhost:4317")
            .log_dir("/var/log/sglang")
            .log_level("info")
            .max_concurrent_requests(64)
            .build_unchecked();

        assert!(config.mode.is_pd_mode());
        assert_eq!(config.mode.worker_count(), 4);
        assert_eq!(config.policy.name(), "power_of_two");
        assert!(config.has_service_discovery());
        assert!(config.metrics.is_some());
        assert!(config
            .trace_config
            .as_ref()
            .is_some_and(|trace_config| trace_config.enable_trace));
    }

    #[test]
    fn test_full_regular_mode_config() {
        let mut selector = HashMap::new();
        selector.insert("app".to_string(), "sglang".to_string());

        let config = RouterConfig::builder()
            .regular_mode(vec![
                "http://worker1:8000".to_string(),
                "http://worker2:8000".to_string(),
                "http://worker3:8000".to_string(),
            ])
            .cache_aware_policy(0.9, 5, 1.2, 600, 10000)
            .host("0.0.0.0")
            .port(3001)
            .max_payload_size(536870912)
            .request_timeout_secs(300)
            .worker_startup_timeout_secs(180)
            .worker_startup_check_interval_secs(15)
            .maybe_discovery(Some(
                KubernetesDiscoveryConfig {
                    namespace: None,
                    port: 8080,
                    check_interval_secs: 45,
                    selector,
                    ..Default::default()
                }
                .into(),
            ))
            .metrics_config(MetricsConfig::default())
            .enable_trace("localhost:4317")
            .log_level("debug")
            .max_concurrent_requests(64)
            .build_unchecked();

        assert!(!config.mode.is_pd_mode());
        assert_eq!(config.mode.worker_count(), 3);
        assert_eq!(config.policy.name(), "cache_aware");
        assert!(config.has_service_discovery());
        assert!(config.metrics.is_some());
        assert!(config
            .trace_config
            .as_ref()
            .is_some_and(|trace_config| trace_config.enable_trace));
    }

    #[test]
    fn test_config_with_all_options() {
        let mut selectors = HashMap::new();
        selectors.insert("env".to_string(), "prod".to_string());
        selectors.insert("version".to_string(), "v1".to_string());

        let config = RouterConfig::builder()
            .regular_mode(vec!["http://worker1".to_string()])
            .round_robin_policy()
            .host("::1") // IPv6
            .port(8888)
            .max_payload_size(1024 * 1024 * 512) // 512MB
            .request_timeout_secs(900)
            .worker_startup_timeout_secs(600)
            .worker_startup_check_interval_secs(20)
            .maybe_discovery(Some(
                KubernetesDiscoveryConfig {
                    namespace: Some("production".to_string()),
                    port: 8443,
                    check_interval_secs: 120,
                    selector: selectors.clone(),
                    encode_selector: selectors.clone(),
                    prefill_selector: selectors.clone(),
                    decode_selector: selectors,
                    bootstrap_port_annotation: "mycompany.io/bootstrap".to_string(),
                    worker_ports_annotation: "smg.ai/worker-ports".to_string(),
                    kv_connector_annotation: "smg.ai/kv-connector".to_string(),
                    kv_engine_id_annotation: "smg.ai/kv-engine-id".to_string(),
                    pairing_protocol_label: "smg.ai/pairing-protocol".to_string(),
                    router_selector: HashMap::new(),
                    router_mesh_port_annotation: "sglang.ai/mesh-port".to_string(),
                    model_id_source: None,
                }
                .into(),
            ))
            .enable_metrics("::", 9999) // IPv6 any
            .enable_trace("localhost:4317")
            .log_dir("/opt/logs/sglang")
            .log_level("trace")
            .max_concurrent_requests(64)
            .build_unchecked();

        assert!(config.has_service_discovery());
        assert!(config.metrics.is_some());
        assert!(config
            .trace_config
            .as_ref()
            .is_some_and(|trace_config| trace_config.enable_trace));
        assert_eq!(config.mode_type(), "regular");

        let json = serde_json::to_string_pretty(&config).unwrap();
        let deserialized: RouterConfig = serde_json::from_str(&json).unwrap();

        assert_eq!(deserialized.host, "::1");
        assert_eq!(deserialized.port, 8888);
        let Some(DiscoveryConfig::Kubernetes(discovery)) = deserialized.discovery else {
            panic!("expected Kubernetes discovery");
        };
        assert_eq!(discovery.namespace, Some("production".to_string()));
    }

    #[test]
    fn test_pd_policy_fallback_both_specified() {
        let pd = RoutingMode::PrefillDecode {
            prefill_urls: vec![("http://prefill1".to_string(), None)],
            decode_urls: vec!["http://decode1".to_string()],
            prefill_policy: Some(PolicyConfig::cache_aware(0.5, 32, 1.1, 60, 1000)),
            decode_policy: Some(PolicyConfig::PowerOfTwo {
                load_metric: Default::default(),
            }),
        };

        let main_policy = PolicyConfig::Random;

        match pd.get_prefill_policy(&main_policy) {
            PolicyConfig::CacheAware { .. } => {}
            _ => panic!("Expected CacheAware for prefill"),
        }

        match pd.get_decode_policy(&main_policy) {
            PolicyConfig::PowerOfTwo { .. } => {}
            _ => panic!("Expected PowerOfTwo for decode"),
        }
    }

    #[test]
    fn test_pd_policy_fallback_only_prefill() {
        let pd = RoutingMode::PrefillDecode {
            prefill_urls: vec![("http://prefill1".to_string(), None)],
            decode_urls: vec!["http://decode1".to_string()],
            prefill_policy: Some(PolicyConfig::cache_aware(0.5, 32, 1.1, 60, 1000)),
            decode_policy: None,
        };

        let main_policy = PolicyConfig::RoundRobin;

        match pd.get_prefill_policy(&main_policy) {
            PolicyConfig::CacheAware { .. } => {}
            _ => panic!("Expected CacheAware for prefill"),
        }

        match pd.get_decode_policy(&main_policy) {
            PolicyConfig::RoundRobin => {}
            _ => panic!("Expected RoundRobin for decode"),
        }
    }

    #[test]
    fn test_pd_policy_fallback_only_decode() {
        let pd = RoutingMode::PrefillDecode {
            prefill_urls: vec![("http://prefill1".to_string(), None)],
            decode_urls: vec!["http://decode1".to_string()],
            prefill_policy: None,
            decode_policy: Some(PolicyConfig::PowerOfTwo {
                load_metric: Default::default(),
            }),
        };

        let main_policy = PolicyConfig::Random;

        match pd.get_prefill_policy(&main_policy) {
            PolicyConfig::Random => {}
            _ => panic!("Expected Random for prefill"),
        }

        match pd.get_decode_policy(&main_policy) {
            PolicyConfig::PowerOfTwo { .. } => {}
            _ => panic!("Expected PowerOfTwo for decode"),
        }
    }

    #[test]
    fn test_pd_policy_fallback_none_specified() {
        let pd = RoutingMode::PrefillDecode {
            prefill_urls: vec![("http://prefill1".to_string(), None)],
            decode_urls: vec!["http://decode1".to_string()],
            prefill_policy: None,
            decode_policy: None,
        };

        let main_policy = PolicyConfig::cache_aware(0.7, 20, 1.5, 300, 2000);

        match pd.get_prefill_policy(&main_policy) {
            PolicyConfig::CacheAware {
                cache_threshold, ..
            } => {
                assert!((cache_threshold - 0.7).abs() < 0.0001);
            }
            _ => panic!("Expected CacheAware for prefill"),
        }

        match pd.get_decode_policy(&main_policy) {
            PolicyConfig::CacheAware {
                cache_threshold, ..
            } => {
                assert!((cache_threshold - 0.7).abs() < 0.0001);
            }
            _ => panic!("Expected CacheAware for decode"),
        }
    }

    #[test]
    fn test_regular_mode_policy_fallback() {
        let regular = RoutingMode::Regular {
            worker_urls: vec!["http://worker1".to_string()],
        };

        let main_policy = PolicyConfig::RoundRobin;

        match regular.get_prefill_policy(&main_policy) {
            PolicyConfig::RoundRobin => {}
            _ => panic!("Expected RoundRobin for regular mode"),
        }

        match regular.get_decode_policy(&main_policy) {
            PolicyConfig::RoundRobin => {}
            _ => panic!("Expected RoundRobin for regular mode"),
        }
    }

    /// A configuration that still sets the per-policy poll interval is
    /// refused by name, with the one cadence knob named; the same
    /// configuration without the key reads as before.
    #[test]
    fn a_retired_per_policy_interval_is_refused_with_the_global_knob_named() {
        for (yaml, policy) in [
            (
                "type: least_load\nload_check_interval_secs: 3\n",
                "least_load",
            ),
            (
                "type: power_of_two\nload_check_interval_secs: 3\n",
                "power_of_two",
            ),
        ] {
            let err = serde_yaml::from_str::<PolicyConfig>(yaml)
                .expect_err("the retired key is refused")
                .to_string();
            assert!(err.contains("load_check_interval_secs"), "{policy}: {err}");
            assert!(
                err.contains("load_monitor_interval_secs"),
                "{policy}: {err}"
            );
        }
        let least_load: PolicyConfig = serde_yaml::from_str("type: least_load\n").unwrap();
        assert_eq!(least_load.name(), "least_load");
        let json: PolicyConfig =
            serde_json::from_value(serde_json::json!({"type": "power_of_two"})).unwrap();
        assert_eq!(json.name(), "power_of_two");
    }

    #[test]
    fn a_retired_least_load_waiting_cap_is_refused_with_the_overload_veto_named() {
        let err =
            serde_yaml::from_str::<PolicyConfig>("type: least_load\nmax_waiting_requests: 48\n")
                .expect_err("the retired key is refused")
                .to_string();
        assert!(err.contains("max_waiting_requests"), "{err}");
        assert!(err.contains("worker_overload_waiting_requests"), "{err}");
        assert!(err.contains("worker_overload_shed"), "{err}");
        let json = serde_json::from_value::<PolicyConfig>(
            serde_json::json!({"type": "least_load", "max_waiting_requests": 0}),
        )
        .expect_err("even zero is refused: the key no longer exists")
        .to_string();
        assert!(json.contains("max_waiting_requests"), "{json}");
        let least_load: PolicyConfig =
            serde_yaml::from_str("type: least_load\nmean_prefill_tokens: 2048\n").unwrap();
        assert!(matches!(
            least_load,
            PolicyConfig::LeastLoad {
                mean_prefill_tokens: 2048,
                ..
            }
        ));
    }
}
