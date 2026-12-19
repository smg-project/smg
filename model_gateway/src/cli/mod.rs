//! Gateway launch options and the Grand Central spec client.

pub(crate) mod configure;
pub(crate) mod secrets;
mod spec;
pub(crate) mod url_port;
pub(crate) mod value;

use std::{io, path::PathBuf, process::ExitCode};

use clap::{ArgAction, Parser, Subcommand, ValueEnum};
use openai_protocol::worker::{MmProcessingMode, TransportMode};
use smg_grand_central::document::{FilterSpec, PickSpec, PolicySpec, ScoreSpec};
use tracing_subscriber::fmt::{format::Writer, writer::BoxMakeWriter};

use self::{
    configure::PolicySpecPrint,
    secrets::process_env,
    url_port::CommandLine,
    value::{
        parse_access_log_field, parse_job_queue_capacity, parse_job_queue_concurrency,
        parse_mm_processing, parse_mm_turbojpeg, parse_model_alias, parse_model_id_from,
        parse_positive_usize, parse_power_of_two_load_metric, parse_routing_key_header,
        parse_transport_mode, parse_unit_fraction,
    },
};
use crate::{
    config::{
        bounds::CONTROLLER_ANSWER_WAIT_MS, validation::ConfigValidator, AccessLogField,
        ConfigError, GroupedDpSticky, PowerOfTwoLoadMetric, TurboJpegPolicy,
        DEFAULT_CB_FAILURE_THRESHOLD, DEFAULT_CB_SUCCESS_THRESHOLD,
        DEFAULT_CB_TIMEOUT_DURATION_SECS, DEFAULT_CB_WINDOW_DURATION_SECS,
        DEFAULT_GRAND_CENTRAL_ANSWER_WAIT_MS, DEFAULT_ZMQ_STARTUP_TIMEOUT_SECS,
    },
    observability::log_format::TextFields,
    secrets::SecretFiles,
    server::{self, posture::SecretSources, Extensions, ServerConfig, DEFAULT_SHUTDOWN_GRACE_SECS},
    version,
};

#[derive(Copy, Clone, Debug, Eq, PartialEq, ValueEnum)]
enum Backend {
    #[value(name = "sglang")]
    Sglang,
    #[value(name = "vllm")]
    Vllm,
    #[value(name = "trtllm")]
    Trtllm,
    #[value(name = "tokenspeed")]
    Tokenspeed,
    #[value(name = "openai")]
    Openai,
    #[value(name = "anthropic")]
    Anthropic,
    #[value(name = "gemini")]
    Gemini,
}

impl std::fmt::Display for Backend {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write_flag_value(self, f)
    }
}

/// A worker discovery provider, as `--discovery-provider` names it.
#[derive(Copy, Clone, Debug, Eq, PartialEq, ValueEnum)]
enum DiscoveryProvider {
    #[value(name = "kubernetes")]
    Kubernetes,
    #[value(name = "file")]
    File,
    #[value(name = "slurm")]
    Slurm,
    #[value(name = "consul")]
    Consul,
}

impl std::fmt::Display for DiscoveryProvider {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write_flag_value(self, f)
    }
}

/// A value's spelling on the command line is its one spelling: `Display` writes
/// the name clap parses, so a message that names a flag's value prints what the
/// flag takes. A variant clap skips has no command-line name and prints as its
/// `Debug` form, so a formatter that has not failed never reports an error.
fn write_flag_value<V: ValueEnum + std::fmt::Debug>(
    value: &V,
    f: &mut std::fmt::Formatter<'_>,
) -> std::fmt::Result {
    match value.to_possible_value() {
        Some(name) => f.write_str(name.get_name()),
        None => write!(f, "{value:?}"),
    }
}

#[derive(Parser, Debug)]
#[command(name = "shepherd-model-gateway", alias = "smg", alias = "amg")]
#[command(about = "Shepherd Model Gateway - High-performance inference gateway")]
#[command(args_conflicts_with_subcommands = true)]
#[command(long_about = r#"
Shepherd Model Gateway - Rust-based inference gateway

Usage:
  smg spec [OPTIONS] <COMMAND>     Manage a Grand Central controller's policy
  smg launch [OPTIONS]             Launch gateway (short command)
  amg launch [OPTIONS]             Launch gateway (alternative)
  shepherd-model-gateway launch [OPTIONS] Launch gateway (full name)

Examples:
  # Regular mode
  smg launch --worker-urls http://worker1:8000 http://worker2:8000

  # PD disaggregated mode
  smg launch --pd-disaggregation \
    --prefill http://127.0.0.1:30001 9001 \
    --prefill http://127.0.0.2:30002 9002 \
    --decode http://127.0.0.3:30003 \
    --decode http://127.0.0.4:30004 \
    --policy cache_aware

  # With different policies
  smg launch --pd-disaggregation \
    --prefill http://127.0.0.1:30001 9001 \
    --prefill http://127.0.0.2:30002 \
    --decode http://127.0.0.3:30003 \
    --decode http://127.0.0.4:30004 \
    --prefill-policy cache_aware --decode-policy power_of_two

"#)]
struct Cli {
    #[command(subcommand)]
    command: Option<Commands>,

    #[command(flatten)]
    router_args: CliArgs,
}

#[derive(Subcommand, Debug)]
enum Commands {
    /// Launch the router (same as running without subcommand)
    #[command(visible_alias = "start")]
    Launch(Box<CliArgs>),
    Spec(spec::Spec),
}

// Mirror visible aliases in Python's RouterArgs. Clap lists Mesh Server flags under Options.
// Keep clap's generated construction functions on sibling stack frames. In
// debug builds, deriving all flags together exceeds a 2 MiB thread stack.
// Add flags to their responsibility's group so construction stays bounded;
// flatten and declaration order preserve the existing CLI and help layout.
#[derive(Parser, Debug)]
#[group(skip)]
struct CliArgs {
    #[command(flatten)]
    routing: RoutingArgs,
    #[command(flatten)]
    workers: WorkerArgs,
    #[command(flatten)]
    discovery: DiscoveryArgs,
    #[command(flatten)]
    serving: ServingArgs,
    #[command(flatten)]
    model: ModelArgs,
    #[command(flatten)]
    integrations: IntegrationArgs,
    #[cfg(feature = "gateway-api")]
    #[command(flatten)]
    gateway_api: crate::gateway_api::GatewayApiArgs,
}

/// The routing flags a policy document replaces. `--policy-spec` conflicts
/// with each of them, and the parser knows where a value came from: a flag
/// typed beside a document is refused by both names, at its default value
/// too. A flag the gateway still reads under a document is not listed, but
/// for `grouped_dp_sticky`: the dispatch pins by the gateway's own key, and
/// a supplied document names its own key sources.
const DOCUMENT_REPLACES: [&str; 45] = [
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
    "disable_worker_overload_protection",
    "worker_overload_waiting_requests",
    "worker_overload_token_usage",
    "worker_overload_shed",
    "overlap_decay",
    "selection_temperature",
    "selection_policy",
    "selection_accounting_ttl_ms",
    "eviction_interval",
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
];

#[derive(clap::Args, Debug)]
#[group(skip)]
struct RoutingArgs {
    // ==================== Worker Configuration ====================
    /// Host address to bind the router server: an IP literal, IPv6 with or
    /// without brackets (`0.0.0.0`, `::`, `[::]`, `[fd00::1]`)
    #[arg(long, default_value = "0.0.0.0", help_heading = "Worker Configuration")]
    host: String,

    /// Port number to bind the router server
    #[arg(long, default_value_t = 30000, help_heading = "Worker Configuration")]
    port: u16,

    /// Dedicated port for liveness/readiness/health probes (Kubernetes,
    /// load balancers, uptime monitors, etc.).
    ///
    /// When set, `/liveness`, `/readiness`, and `/health` are additionally
    /// served on this port by a middleware-free router running on its own
    /// single-worker runtime and OS thread, isolated from the request
    /// runtime so a saturated gateway cannot starve probes (and trigger the
    /// failed-probe restarts or depooling that follow) under load. The same
    /// probe routes always remain available on the main `--port` too.
    /// Unset = dedicated probe listener off.
    #[arg(long, help_heading = "Worker Configuration")]
    health_check_port: Option<u16>,

    /// Desired number of prefill workers used as the stable readiness
    /// percentage denominator. This does not enable a percentage gate by
    /// itself; set `--prefill-min-ready-percent` to do that.
    #[arg(long = "prefill-expected-workers", help_heading = "Health Checks")]
    readiness_prefill_expected_workers: Option<usize>,

    /// Absolute minimum number of healthy prefill workers required.
    #[arg(long = "prefill-min-ready-workers", help_heading = "Health Checks")]
    readiness_prefill_min_healthy_workers: Option<usize>,

    /// Minimum healthy percentage of the expected prefill workers (1-100).
    #[arg(
        long = "prefill-min-ready-percent",
        value_parser = clap::value_parser!(u8).range(1..=100),
        help_heading = "Health Checks"
    )]
    readiness_prefill_min_healthy_percent: Option<u8>,

    /// Absolute minimum number of healthy decode workers required (default 1).
    #[arg(long = "decode-min-ready-workers", help_heading = "Health Checks")]
    readiness_decode_min_healthy_workers: Option<usize>,
    /// Desired decode fleet size used as the fixed readiness percentage denominator.
    #[arg(long = "decode-expected-workers", help_heading = "Health Checks")]
    readiness_decode_expected_workers: Option<usize>,

    /// Minimum healthy percentage of expected decode workers (1-100).
    #[arg(
        long = "decode-min-ready-percent",
        value_parser = clap::value_parser!(u8).range(1..=100),
        help_heading = "Health Checks"
    )]
    readiness_decode_min_healthy_percent: Option<u8>,

    /// Port of the admin listener. When set, the control-plane routes (the
    /// admin routes /flush_cache, /start_profile, /stop_profile,
    /// /heap_profile, /get_loads, /parse/*, /wasm and /v1/tokenizers, the
    /// worker-registry routes /workers and the RL routes /v1/rl) are served
    /// there, with /health, /liveness and /readiness, and the data listener
    /// (--port) answers 404 for them: the control plane can sit on a private
    /// address, behind its own network policy, off the data port's ingress.
    /// Control-plane authentication applies on it as it does on the data
    /// listener. The public /loads stays on the data listener (a gateway
    /// registered as a worker is polled there) and names the backends as
    /// before. Each listener needs its own port. Unset = the control plane
    /// stays on the data listener
    #[arg(long, help_heading = "Worker Configuration")]
    admin_port: Option<u16>,

    /// Bind host of the admin listener (needs --admin-port). Defaults to
    /// --host
    #[arg(long, help_heading = "Worker Configuration")]
    admin_host: Option<String>,

    /// List of worker URLs (supports IPv4 and IPv6)
    #[arg(long, num_args = 0.., help_heading = "Worker Configuration")]
    worker_urls: Vec<String>,

    /// Register one worker per routable prefill rank. Set false to route to the whole group.
    #[arg(long, action = ArgAction::Set, default_value_t = true, help_heading = "Worker Configuration")]
    prefill_dp_aware: bool,

    /// Register one worker per routable decode rank. Set false to route to the whole group.
    #[arg(long, action = ArgAction::Set, default_value_t = true, help_heading = "Worker Configuration")]
    decode_dp_aware: bool,

    /// Register one worker per routable encode rank. Set false to route to the whole group.
    #[arg(long, action = ArgAction::Set, default_value_t = true, help_heading = "Worker Configuration")]
    encode_dp_aware: bool,

    /// Max pending control-plane jobs (worker add/remove, tokenizer, MCP,
    /// WASM). Size to fleet scale so a service-discovery reconcile pass can
    /// enqueue every worker without blocking.
    #[arg(long, default_value_t = 1000, value_parser = parse_job_queue_capacity, help_heading = "Worker Configuration")]
    job_queue_capacity: usize,

    /// Max control-plane jobs dispatched concurrently
    #[arg(long, default_value_t = 200, value_parser = parse_job_queue_concurrency, help_heading = "Worker Configuration")]
    job_queue_concurrency: usize,

    /// DP engines per registered endpoint unless its worker spec sets dp_size.
    /// HTTP and gRPC use the count when the engine reports no width and supports
    /// per-rank routing. ZMQ awaits this many engines, or the group's declared
    /// count when omitted. Each role's DP awareness controls whether its ranks
    /// register as individual workers.
    #[arg(long, value_parser = parse_positive_usize, help_heading = "Worker Configuration")]
    engine_count: Option<usize>,

    /// DP engines per registered prefill endpoint. Overrides --engine-count for prefill.
    #[arg(long, value_parser = parse_positive_usize, help_heading = "Worker Configuration")]
    prefill_engine_count: Option<usize>,

    /// DP engines per registered decode endpoint. Overrides --engine-count for decode.
    #[arg(long, value_parser = parse_positive_usize, help_heading = "Worker Configuration")]
    decode_engine_count: Option<usize>,

    /// DP engines per registered encode endpoint. Overrides --engine-count for encode.
    #[arg(long, value_parser = parse_positive_usize, help_heading = "Worker Configuration")]
    encode_engine_count: Option<usize>,

    // Hidden startup options retain the transport scope of existing launch commands.
    #[arg(long, hide = true, conflicts_with = "engine_count", value_parser = parse_positive_usize, help_heading = "Worker Configuration")]
    zmq_engine_count: Option<usize>,
    #[arg(long, hide = true, conflicts_with = "decode_engine_count", value_parser = parse_positive_usize, help_heading = "Worker Configuration")]
    decode_zmq_engine_count: Option<usize>,

    /// Seconds any one stage of a ZMQ engine's startup handshake (its HELLO,
    /// its READY, its input registration) may stay silent before the router
    /// gives the handshake up and binds again. The router did not launch the
    /// engine and sees nothing from it beside the wire, so this alone must
    /// cover the engine's whole init between its HELLO and its READY (weights,
    /// KV-cache profiling, graph capture). An engine says HELLO once and READY
    /// once: a bound shorter than its init strands it, so err on the generous
    /// side. --worker-startup-timeout-secs bounds registration, not this.
    #[arg(long, default_value_t = DEFAULT_ZMQ_STARTUP_TIMEOUT_SECS, help_heading = "Worker Configuration")]
    zmq_startup_timeout_secs: u64,

    /// Speak HTTP/2 to workers via prior knowledge (h2c on cleartext) on all
    /// engine-directed connections — request dispatch and health/probe traffic
    /// alike — multiplexing every request to a worker over one connection.
    /// Negotiated per worker at registration: a worker that does not answer
    /// HTTP/2 stays on HTTP/1.1, so mixed fleets roll out in any order.
    /// `http_pool.http2` on a worker spec pins the version instead.
    #[arg(long, default_value_t = false, help_heading = "Worker Configuration")]
    upstream_http2: bool,

    /// Timeout in seconds for worker startup and registration
    #[arg(long, default_value_t = 1800, help_heading = "Worker Configuration")]
    worker_startup_timeout_secs: u64,

    /// Grace period in seconds before the first worker startup check
    #[arg(long, default_value_t = 0, help_heading = "Worker Configuration")]
    worker_startup_delay: u64,

    /// Interval in seconds between worker startup checks
    #[arg(long, default_value_t = 30, help_heading = "Worker Configuration")]
    worker_startup_check_interval: u64,

    // ==================== Routing Policy ====================
    /// Load balancing policy to use. Defaults to cache_aware. A policy
    /// document replaces the routing flags, and --policy is refused beside one.
    #[arg(long, value_parser = ["random", "round_robin", "passthrough", "cache_aware", "power_of_two", "least_load", "prefix_hash", "consistent_hashing", "manual", "bucket"], help_heading = "Routing Policy")]
    policy: Option<String>,

    /// Minimum matched-prefix share (0.0-1.0) before cache-aware routing
    /// pins a request to a worker already holding that prefix; below it the
    /// request is load-balanced instead
    #[arg(
        long,
        visible_alias = "cache-match-threshold",
        default_value_t = 0.3,
        help_heading = "Routing Policy"
    )]
    cache_threshold: f32,

    /// Spill gate, absolute part: a matched worker is skipped for the
    /// least-loaded one when its load exceeds the healthy-fleet mean by this
    /// many requests AND by --balance-rel-threshold. The margin is this value
    /// capped at the larger of the in-flight count's natural swing at the
    /// pool's current mean (two standard deviations, never under four
    /// requests unless this value is lower) and the held prefix's price
    /// (--balance-prefix-margin-tokens, unpriced by default), so a small pool
    /// can spill at all. With the bucket policy the
    /// pair keeps its own rule: balancing when (max_load - min_load) exceeds
    /// this value and max_load exceeds min_load times --balance-rel-threshold
    #[arg(
        long,
        visible_alias = "spill-abs-threshold",
        default_value_t = 64,
        help_heading = "Routing Policy"
    )]
    balance_abs_threshold: usize,

    /// Spill gate, relative part (multiple of the healthy-fleet mean; finite,
    /// at least 1.0); fires only together with --balance-abs-threshold
    #[arg(
        long,
        visible_alias = "spill-rel-threshold",
        default_value_t = 1.5,
        help_heading = "Routing Policy"
    )]
    balance_rel_threshold: f32,

    /// Spill gate, price of a held prefix in tokens per request (0, the
    /// default, leaves held prefixes unpriced): a matched worker's absolute
    /// margin is at least the tokens of the request's prefix it holds over
    /// this value, rounded up, up to --balance-abs-threshold. A spill gives
    /// the prefix up and the other worker prefills it again, so a priced deep
    /// prefix (a long conversation's follow-up) keeps its holder through a
    /// skew that moves a shallow one. Suits prefill pools serving long
    /// multi-turn sessions, e.g. 1024 (the mean prefill a queued request is
    /// priced at). Trade-offs: a deep holder sheds only past
    /// --balance-abs-threshold; a long prefix many sessions share replicates
    /// later; the price counts the holder's whole match even when the spill
    /// target holds part of it; without KV events the held length is the
    /// approximate tree's routing history, not confirmed engine residency.
    /// Decode picks are never priced
    #[arg(long, default_value_t = 0, help_heading = "Routing Policy")]
    balance_prefix_margin_tokens: u32,

    /// Credit a cache_aware pick on a worker holding the request's prefix
    /// with the prompt it still has to prefill (its token count less the
    /// held tokens, never under the mean prefill nor over the whole prompt)
    /// instead of the whole prompt, in the expected-wait estimate later picks
    /// read, so a hit on a long cached conversation does not steer the next
    /// miss away from that worker as if it were the whole context's work.
    /// Misses, spills and decode picks keep the whole prompt. Off by default
    #[arg(long, default_value_t = false, help_heading = "Routing Policy")]
    balance_uncached_credit: bool,

    /// Seconds between the bucket policy's boundary adjustments (at least 1)
    #[arg(long, default_value_t = 5, help_heading = "Routing Policy")]
    bucket_adjust_interval_secs: usize,

    /// Abandon cache affinity for expected-wait routing when the KV-usage spread
    /// (hottest minus coldest backend, 0.0-1.0) exceeds this — catches
    /// long-context KV imbalance that request counts miss. Backend must
    /// report token_usage. Finite and > 0.0; >= 1.0 disables it.
    #[arg(long, default_value_t = 1.0, help_heading = "Routing Policy")]
    balance_token_usage_threshold: f32,

    /// Safety valve for critically-saturated engines: when the hottest
    /// backend's KV utilization (0.0-1.0) exceeds this, shed load off it
    /// regardless of spread. Best set high (e.g. 0.9). Finite and > 0.0;
    /// >= 1.0 disables it.
    #[arg(long, default_value_t = 1.0, help_heading = "Routing Policy")]
    overload_token_usage_threshold: f32,

    /// Worker overload protection is on by default. Steer away from workers at or above
    /// --worker-overload-waiting-requests or --worker-overload-token-usage.
    /// Under --grand-central each threshold becomes a load limit for every role.
    /// Local registration drops worker overrides. A worker regains capacity as
    /// soon as its load falls below both limits. If all workers are overloaded, the profile
    /// picks one unless --worker-overload-shed asks for a 503.
    /// Classic routing checks each report against the gateway thresholds with
    /// per-signal WorkerSpec overrides. Without shedding it falls back to the
    /// least-loaded worker. The cache-aware prefill spill gate still balances
    /// HTTP and gRPC pairs, and consistent_hashing keeps a keyed request on its owner
    #[arg(long, default_value_t = true, help_heading = "Routing Policy")]
    worker_overload_protection: bool,

    /// Disable the gateway thresholds. Classic routing still applies worker
    /// overrides. Under --grand-central the generated spec sets overload.enabled
    /// to false and omits the load limits
    #[arg(long, default_value_t = false, help_heading = "Routing Policy")]
    disable_worker_overload_protection: bool,

    /// Queued (waiting) requests, summed across DP ranks, at or above which a
    /// worker counts as overloaded. Must be >= 1: the comparison is inclusive,
    /// so 0 would veto every worker unconditionally
    #[arg(long, default_value_t = 8, value_parser = parse_positive_usize, help_heading = "Routing Policy")]
    worker_overload_waiting_requests: usize,

    /// Mean KV-cache token usage across DP ranks at or above which a worker
    /// counts as overloaded: the same signal --balance-token-usage-threshold
    /// reads, applied as an absolute per-worker ceiling rather than a
    /// fleet-relative spread. Backend must report token_usage. Must be in
    /// (0.0, 1.0]: the comparison is inclusive, so 0.0 would veto every worker
    /// unconditionally. Distinct from --overload-token-usage-threshold, which
    /// only de-ranks the hottest backend within cache-aware affinity
    #[arg(long, default_value_t = 0.8, value_parser = parse_unit_fraction, help_heading = "Routing Policy")]
    worker_overload_token_usage: f64,

    /// Return 503 (worker_overload_protection_shed) when all usable workers
    /// are overloaded. Retry-After uses the configured load monitor interval.
    /// Classic routing also checks the chosen worker at dispatch. Grand Central
    /// checks the limits only at placement. Off by default
    #[arg(long, default_value_t = false, help_heading = "Routing Policy")]
    worker_overload_shed: bool,

    /// Anti-hotspot decay: de-rank cache-affine candidates by their
    /// waiting-prefill backlog (overlap score divided by 1 + overlap_decay
    /// * backlog blocks per request block). Requires backend load
    /// reporting. 0.0 disables.
    #[arg(long, default_value_t = 0.0, help_heading = "Routing Policy")]
    overlap_decay: f32,

    /// Spread event-driven cache-aware picks across near-equal candidates:
    /// softmax temperature over min-max normalized scores. 0.0 is exact
    /// argmax.
    #[arg(long, default_value_t = 0.0, help_heading = "Routing Policy")]
    selection_temperature: f32,

    /// Worker selection policy for cache_aware, run over each worker's
    /// prefix overlap and decayed affinity score and the fleet's mean
    /// in-flight count; cache-aware-default, the affinity-group decision,
    /// is the one policy
    #[arg(
        long,
        default_value = "cache-aware-default",
        help_heading = "Routing Policy"
    )]
    selection_policy: String,

    /// Lifetime in milliseconds of optimistic dispatch bookings for
    /// cache_aware: predicted prefill and prefix placement are charged to the
    /// chosen worker until the engine reports them or the booking expires.
    /// 0 disables; set a little above the engine's KV-event lag
    #[arg(long, default_value_t = 0, help_heading = "Routing Policy")]
    selection_accounting_ttl_ms: u64,

    /// Interval in seconds between cache-tree eviction cycles
    #[arg(long, default_value_t = 120, help_heading = "Routing Policy")]
    eviction_interval: u64,

    /// Maximum total size of each model's approximation tree for cache-aware
    /// routing, summed over all workers: for requests routed by text the
    /// chars of the nodes each worker stands on plus 1024 for each such
    /// node, for requests routed by token ids (gRPC, and HTTP requests that
    /// carry them) the tokens each worker holds, so a prefix that several
    /// workers hold counts once for each of them; each eviction cycle trims
    /// every tree back toward this bound, and writes take a tree past it
    /// until the next cycle
    #[arg(long, default_value_t = 67108864, help_heading = "Routing Policy")]
    max_tree_size: usize,

    /// Match granularity for cache-aware token routing: the token-tree page
    /// size, and the KV block size assumed for event-driven selection
    #[arg(long, default_value_t = 16, help_heading = "Routing Policy")]
    block_size: usize,

    /// Token positions at which serving engines retain reusable prefix
    /// state; cache-affinity policies hash request heads at the deepest
    /// applicable boundary.
    #[arg(long, value_delimiter = ',', help_heading = "Routing Policy")]
    cache_boundaries: Vec<usize>,

    /// Index under-layer for cache_aware: "tree" (radix prefix trees) or
    /// "hash" (TTL'd exact-match placement map keyed on request heads at
    /// --cache-boundaries; token-bearing requests only — untokenized
    /// requests stay load-balanced)
    #[arg(long, default_value = "tree", value_parser = ["tree", "hash"], help_heading = "Routing Policy")]
    cache_index: String,

    /// Seconds a cache-affinity placement stays routable; should
    /// approximate serving-engine cache retention
    #[arg(long, default_value_t = 180, value_parser = clap::value_parser!(u64).range(1..), help_heading = "Routing Policy")]
    cache_ttl_secs: u64,

    /// How long an unused sticky routing key stays pinned: keys idle beyond
    /// this many seconds are evicted from the manual-policy / sticky-session
    /// map
    #[arg(
        long,
        visible_alias = "sticky-key-idle-secs",
        default_value_t = 14400,
        help_heading = "Routing Policy"
    )]
    max_idle_secs: u64,

    /// How a first-seen routing key picks its worker: random, min_load
    /// (fewest requests), min_group (fewest keys), or delegate (route via
    /// the underlying policy, then pin). Defaults to random for the manual
    /// policy and delegate for the sticky-session map
    #[arg(long, value_parser = ["random", "min_load", "min_group", "delegate"], help_heading = "Routing Policy")]
    assignment_mode: Option<String>,

    /// Number of prefix tokens to use for prefix_hash policy, or four times
    /// as many characters of the prompt when the request is untokenized
    #[arg(long, default_value_t = 256, help_heading = "Routing Policy")]
    prefix_token_count: usize,

    /// Load factor threshold for prefix_hash policy (finite, at least 1.0)
    #[arg(long, default_value_t = 1.25, help_heading = "Routing Policy")]
    prefix_hash_load_factor: f64,

    /// Absolute load difference over average a worker must also exceed before
    /// the prefix_hash policy treats it as overloaded
    #[arg(long, default_value_t = 10, help_heading = "Routing Policy")]
    prefix_hash_balance_abs_threshold: usize,

    /// KV-pressure weight (seconds) for the least_load policy
    #[arg(long, default_value_t = 0.15, help_heading = "Routing Policy")]
    least_load_kv_pressure_weight: f64,

    /// Throughput (tokens/s) used for least_load decode workers, and fallback
    /// for prefill and regular workers when no candidate in the pool reports a
    /// usable live rate. Shared across roles; separate prefill/decode values
    /// require constructing RouterConfig programmatically in Rust.
    #[arg(long, default_value_t = 2000.0, help_heading = "Routing Policy")]
    least_load_default_throughput: f64,

    /// Mean prefill tokens for least_load's in-flight estimate when a request's
    /// token count is unknown at routing
    #[arg(long, default_value_t = 1024, help_heading = "Routing Policy")]
    least_load_mean_prefill_tokens: u32,

    /// What power_of_two compares: expected_wait (default), requests, least_requests or
    /// resident_tokens:<request_tokens> (resident context tokens plus that many per request)
    #[arg(long, default_value = "expected_wait", value_parser = parse_power_of_two_load_metric, help_heading = "Routing Policy")]
    power_of_two_load_metric: PowerOfTwoLoadMetric,

    /// Deprecated global DP-awareness switch, accepted and ignored (warned at start-up)
    #[arg(long, default_value_t = false, help_heading = "Routing Policy")]
    dp_aware: bool,

    /// Sticky sessions: route every request of a conversation to the same
    /// worker, on any policy. Valid routing-key headers take priority over
    /// a key derived from the request body's rid, with per-turn/per-retry
    /// suffixes stripped (conv_t2_r1 -> conv). Enabling this keeps automatic
    /// body forwarding buffered so the body rid remains available as fallback.
    /// Reuses the manual eviction/idle/assignment knobs for the sticky map
    #[arg(
        long,
        visible_alias = "sticky-sessions",
        default_value_t = false,
        help_heading = "Routing Policy"
    )]
    routing_key_override: bool,

    /// How strictly PD placement pairs a prefill with a decode on their KV
    /// transfer protocol. `lenient` refuses only a known difference in
    /// runtime, transport or KV layout (unknown components and engine
    /// versions pair with anything); `strict` also refuses unknown
    /// components and version differences; `off` compares nothing of it,
    /// except prepared-input (`sglang_prepared_key`) compatibility so managed
    /// and unmanaged workers never mix. On the gRPC wire two known runtimes
    /// never pair, in any mode: its requests are in the runtime's own message
    /// type.
    #[arg(
        long,
        value_parser = ["off", "lenient", "strict"],
        default_value = "lenient",
        help_heading = "Routing Policy"
    )]
    pd_pairing_mode: String,

    /// Ordered header names checked for the routing key; the first header
    /// present with a valid value wins. Header keys get the same
    /// per-turn/per-retry suffix stripping as rid-derived keys when the
    /// override is enabled
    #[arg(long, num_args = 0.., default_value = "x-smg-routing-key", value_parser = parse_routing_key_header, help_heading = "Routing Policy")]
    routing_key_headers: Vec<String>,

    /// Pin requests with a routing key to an engine of a grouped ZMQ worker,
    /// so a conversation can reuse its prefix cache. Rank workers are already
    /// pinned by the policy's choice. The key is the first valid
    /// --routing-key-headers header, or the body rid under --routing-key-override.
    #[arg(
        long,
        value_enum,
        default_value = "off",
        help_heading = "Routing Policy"
    )]
    grouped_dp_sticky: GroupedDpSticky,

    /// Enable IGW (Inference Gateway) mode for multi-model support
    #[arg(long, default_value_t = false, help_heading = "Routing Policy")]
    enable_igw: bool,

    /// Choose a data-parallel rank from its reported token load when the HTTP
    /// prefill-decode router selects a grouped worker. Selecting a rank worker
    /// already pins the request to that rank.
    #[arg(long, default_value_t = false, help_heading = "Routing Policy")]
    dp_minimum_tokens_scheduler: bool,

    /// Warm-up slice for cache-aware routing: for this many seconds after a
    /// worker becomes routable, until its index has grown by
    /// --worker-warmup-blocks blocks, one cache miss in 1/--worker-warmup-share
    /// is routed to it so it builds a cache instead of idling. 0 disables.
    #[arg(long, default_value_t = 60, help_heading = "Routing Policy")]
    worker_warmup_secs: u64,

    /// Share of cache misses offered to warming workers (a finite value from
    /// 0.0 to 1.0).
    #[arg(long, default_value_t = 0.25, help_heading = "Routing Policy")]
    worker_warmup_share: f32,

    /// A worker whose index has grown by this many blocks since it became
    /// thin is warm.
    #[arg(long, default_value_t = 1024, help_heading = "Routing Policy")]
    worker_warmup_blocks: usize,

    /// A worker whose index holds less than this share of the fleet's median
    /// (or nothing) is thin and receives the warm-up slice until it has grown
    /// by --worker-warmup-blocks, whatever emptied it (a resync after a
    /// publisher restart, an out-of-range or data-loss resubscription, an
    /// engine that came back empty). A finite value from 0.0 to 1.0; 0 keeps
    /// the age rule alone.
    #[arg(long, default_value_t = 0.5, help_heading = "Routing Policy")]
    worker_warmup_thin_ratio: f32,

    /// One cache hit in this many is diverted to a thin worker although
    /// another worker holds its prefix (shallow overlaps first, one in flight
    /// per thin worker), so an index emptied by a resync refills on a
    /// workload where every request has a holder. 0 disables.
    #[arg(long, default_value_t = 8, help_heading = "Routing Policy")]
    worker_warmup_divert_every: u64,

    /// Choose off for the classic routing policies or on for Grand
    /// Central. With on, the routing flags keep their meaning through a
    /// policy document. Under a provider backend alone (such as --backend
    /// openai, without --enable-igw) the gateway places by no routing
    /// policy: on without a policy document moves nothing there, and the
    /// start says so once
    #[arg(
        long,
        visible_alias = "policy-controller",
        value_parser = ["on", "off"],
        default_value = "off",
        help_heading = "Routing Policy"
    )]
    grand_central: String,

    /// List the Grand Central controller's gateway listeners in the order
    /// to try them. Separate addresses with commas. The controller supplies
    /// the workers. The gateway follows its worker list, and registers,
    /// discovers and health-checks no worker of its own and polls no load.
    /// The controller decides a request's worker on the routes that ask it
    /// (crates/grand_central/docs/service.md lists them). The gateway's own
    /// engine places every other request over that list. On those routes it
    /// also decides a request when it has no session with the controller, no
    /// answer in time or no target it can send to. A request that an
    /// admission of the policy spec holds waits on a ticket where no answer
    /// comes, and the gateway asks again. Needs --grand-central on and
    /// Linux or macOS, and is refused beside worker URLs, a discovery
    /// provider or a mesh
    #[arg(long, value_name = "HOST:PORT[,...]", help_heading = "Routing Policy")]
    grand_central_address: Option<String>,

    /// Milliseconds to wait for each controller reply. A controller ticket can extend the wait.
    #[arg(
        long,
        value_name = "1 to 50",
        default_value_t = DEFAULT_GRAND_CENTRAL_ANSWER_WAIT_MS,
        allow_negative_numbers = true,
        value_parser = clap::value_parser!(i64).range(CONTROLLER_ANSWER_WAIT_MS),
        help_heading = "Routing Policy"
    )]
    grand_central_answer_wait_ms: i64,

    /// Dial that controller under TLS: the PEM file of the root that proves
    /// the controller's certificate. The gateway trusts that root alone for
    /// the dial, holds the certificate to the address's host, and presents
    /// no certificate of its own. With no file the dial is plain. A file
    /// that cannot be read, that holds a block that does not decode, or
    /// that holds no certificate, refuses the start.
    /// Needs --grand-central-address
    #[arg(long, value_name = "PATH", help_heading = "Routing Policy")]
    grand_central_ca_cert_path: Option<String>,

    /// Run this policy document in place of the one the routing flags mean.
    /// The document replaces those flags. A policy name, a policy's own
    /// setting, the overload flags, the warm-up and pairing settings,
    /// --routing-key-override, --grouped-dp-sticky and
    /// --dp-minimum-tokens-scheduler are each refused beside it by name. The
    /// document states its own load limits. The gateway's own prefill admission
    /// (--prefill-max-inflight-requests-per-worker, --prefill-queue-size and
    /// --prefill-queue-timeout-secs) is refused beside it too: the document
    /// writes that wait as a queue, and that cap as a load limit, which is no
    /// strict cap on requests in flight.
    /// A file named `.json` is read as JSON, any other name as YAML
    #[arg(
        long,
        value_name = "FILE",
        help_heading = "Routing Policy",
        conflicts_with = "print_policy_spec",
        conflicts_with_all = DOCUMENT_REPLACES
    )]
    policy_spec: Option<String>,

    /// Print the policy document these routing flags mean, as YAML, and
    /// exit. The routing part of the line is read and checked as a start
    /// checks it: the routing flags, the discovery flags and the tenant
    /// header's name. A Consul address and the Consul environment are
    /// resolved at a start alone. A flag of a wrong shape is refused first,
    /// as at a start. Nothing is started, and no secret and no key is read.
    /// One file is read, where the line names it: the file of
    /// --priority-scheduler-config. The document caps each tenant's priority
    /// as that file and --priority-scheduler-default-max-class say, for the
    /// tenants that --trust-tenant-header lets a request have. A start
    /// checks the rest of the command line. A setting the document cannot
    /// say yet, a scheduler setting that cannot be read, and a part of the
    /// document this build's controller does not run yet, is named in one
    /// sentence on stderr, and the exit is then a failure
    #[arg(long, default_value_t = false, help_heading = "Routing Policy")]
    print_policy_spec: bool,

    /// Check --policy-spec as startup would, including the priority scheduler,
    /// tenant header and overload settings. A pass lists each profile's stages
    /// and built-in picker settings on stdout and exits 0. A refusal prints the
    /// startup error to stderr and exits 1. WARNING rows on stderr leave the
    /// exit code unchanged. Starts no listener, worker or controller connection.
    /// Requires --policy-spec and conflicts with --print-policy-spec
    #[arg(
        long,
        default_value_t = false,
        help_heading = "Routing Policy",
        requires = "policy_spec",
        conflicts_with = "print_policy_spec"
    )]
    check_policy_spec: bool,
}

#[derive(clap::Args, Debug)]
#[group(skip)]
struct WorkerArgs {
    // ==================== RL Control Plane ====================
    /// Mount the RL control plane under /v1/rl (worker discovery,
    /// engine-route passthrough, fan-out). Off by default; when off, no RL
    /// code path is reachable.
    #[arg(long, default_value_t = false, help_heading = "RL Control Plane")]
    enable_rl: bool,

    /// Total timeout for one proxied engine control call (weight refits can
    /// take minutes)
    #[arg(long, default_value_t = 600, help_heading = "RL Control Plane")]
    rl_control_timeout_secs: u64,

    /// Maximum concurrent engine calls in one fan-out
    #[arg(long, default_value_t = 32, help_heading = "RL Control Plane")]
    rl_fanout_concurrency: usize,

    // ==================== PD Disaggregation ====================
    /// Enable PD (Prefill-Decode) disaggregated mode
    #[arg(long, default_value_t = false, help_heading = "PD Disaggregation")]
    pd_disaggregation: bool,

    /// Enable EPD (Encode-Prefill-Decode) disaggregated mode (gRPC vLLM or TokenSpeed).
    /// Encode workers run the vision tower and ship embeddings to prefill over Mooncake;
    /// prefill/decode reuse the PD path. Encode urls are given via `--encode <url> [bootstrap_port]`.
    #[arg(long, default_value_t = false, help_heading = "PD Disaggregation")]
    epd_disaggregation: bool,

    /// Decode server URLs (can be specified multiple times)
    #[arg(long, action = ArgAction::Append, help_heading = "PD Disaggregation")]
    decode: Vec<String>,

    /// Specific policy for prefill nodes in PD mode
    #[arg(long, value_parser = ["random", "round_robin", "cache_aware", "power_of_two", "least_load", "prefix_hash", "consistent_hashing", "manual", "bucket"], help_heading = "PD Disaggregation")]
    prefill_policy: Option<String>,

    /// Specific policy for decode nodes in PD mode
    #[arg(long, value_parser = ["random", "round_robin", "cache_aware", "power_of_two", "least_load", "prefix_hash", "consistent_hashing", "manual", "bucket"], help_heading = "PD Disaggregation")]
    decode_policy: Option<String>,

    /// Maximum in-flight Prefill requests per worker in PD or EPD mode (non-positive to disable).
    /// Refused beside --policy-spec, as --prefill-queue-size and --prefill-queue-timeout-secs
    /// are: a policy spec writes the cap as a load limit of its `prefill` role, and holds the
    /// wait in a queue of that admission's scheduler. That load limit is not a strict cap on
    /// requests in flight: where the cap must be strict, keep this flag and state no --policy-spec
    #[arg(long, default_value_t = -1, allow_negative_numbers = true, help_heading = "PD Disaggregation")]
    prefill_max_inflight_requests_per_worker: i32,

    /// Maximum number of requests waiting for Prefill admission (default: 100 when enabled).
    /// Refused beside --policy-spec
    #[arg(long, help_heading = "PD Disaggregation")]
    prefill_queue_size: Option<usize>,

    /// Maximum time in seconds a request may wait for Prefill admission (default: 60 when enabled);
    /// in the gRPC router the wait is also held to --queue-timeout-secs, counted from admission.
    /// Refused beside --policy-spec
    #[arg(long, help_heading = "PD Disaggregation")]
    prefill_queue_timeout_secs: Option<u64>,

    /// Specific policy for encode nodes in EPD mode. Defaults to consistent_hashing.
    #[arg(long, value_parser = ["random", "round_robin", "consistent_hashing"], help_heading = "PD Disaggregation")]
    encode_policy: Option<String>,

    // ==================== Load Monitoring ====================
    /// Interval in seconds between load monitor checks for PowerOfTwo routing
    #[arg(long, default_value_t = 10, help_heading = "Load Monitoring")]
    load_monitor_interval: u64,

    /// Interval in milliseconds between load monitor checks, 100 at the
    /// least. When set it is the interval, and --load-monitor-interval is
    /// not read for it.
    #[arg(long, value_parser = clap::value_parser!(u64).range(100..), help_heading = "Load Monitoring")]
    load_monitor_interval_ms: Option<u64>,

    /// Seconds without any contact from a worker (a load poll, a health probe,
    /// a KV event, a response) after which a transport failure excludes it
    /// from routing; the first successful contact re-admits it.
    #[arg(long, default_value_t = 2, help_heading = "Load Monitoring")]
    worker_stall_secs: u64,

    /// Seconds without a token or a completion from a worker with requests
    /// in flight whose waiting queue grows, or whose in-flight pile grows or
    /// is four deep, after which new requests stop being routed to it until
    /// it makes progress. The bound stretches to the time its in-flight
    /// prompts may still need in prefill, up to 120 seconds. The pile is the
    /// streaming gRPC generations in flight; HTTP workers, PD sides and
    /// non-streaming generations give no signal and never form one. The
    /// same bound, read per request with twice the prefill time its prompt
    /// needs behind the worker's backlog, is how long a prefill side of a
    /// disaggregated dispatch may produce nothing, with its worker answering
    /// no other side either, before its request fails over to another
    /// prefill worker (or fails, when there is none); a side queued on a
    /// worker that keeps answering waits on, and so does one whose worker
    /// has not answered its current run of prompts yet (a burst after an
    /// idle spell, or since the gateway started), until that run has gone
    /// unanswered for the time the worker's backlog takes at its prefill
    /// rate (two minutes at most), keeping its decode admission room
    /// meanwhile. On the parallel dispatch shape a prefill side's first
    /// response also waits for the decode side (its bootstrap, and KV
    /// pre-allocation under decode pressure), so the threshold must cover
    /// that wait for a prefill worker with nothing else to answer
    /// meanwhile. 0 disables both.
    #[arg(long, default_value_t = 3, help_heading = "Load Monitoring")]
    worker_wedge_secs: u64,

    /// Seconds without any contact (a load record, a poll answer, a probe, a
    /// token) from a worker whose KV-event stream pushes load records, after
    /// which it is excluded from routing as unreachable until it is heard
    /// from again. A reachable servicer pushes a record at least every few
    /// seconds, so a longer silence is a dead or one-way link the transport
    /// has not reported yet. Workers that never pushed a record (HTTP
    /// workers, older servicers) are not judged by it. Keep it above the
    /// load-monitor interval. 0 disables the rule.
    #[arg(long, default_value_t = 15, help_heading = "Load Monitoring")]
    worker_stale_secs: u64,

    /// Only poll worker loads when a load-aware routing policy,
    /// --engine-metrics, or worker overload protection needs the data. By
    /// default every worker group is polled from registration onward; this
    /// restores the old conditional gate (a load-aware policy is always fed
    /// regardless).
    #[arg(long, default_value_t = false, help_heading = "Load Monitoring")]
    disable_load_monitoring: bool,

    /// Force GetLoads polling for smg_engine_* Prometheus gauges even without
    /// a load-aware routing policy. Routing-owned polls are always re-exported.
    /// A worker whose KV-event stream pushes its load feeds the gauges from
    /// those records and is not polled while they flow (GetLoads is the
    /// fallback).
    #[arg(long, default_value_t = false, help_heading = "Load Monitoring")]
    engine_metrics: bool,

    /// Seconds a prefill/decode dispatch waits for a free slot in the decode
    /// engine's running window (--max-num-seqs / --max-running-requests)
    /// before shedding with 503 worker_overload_protection_shed. Keep it well
    /// under the engine's bootstrap deadline (120s on TokenSpeed) so a
    /// request that waits still dispatches with the deadline ahead of it. 0
    /// sheds immediately. Engines that report no running window are never
    /// gated
    #[arg(long, default_value_t = 30, help_heading = "Load Monitoring")]
    pd_admission_wait_secs: u64,

    /// Let the decode engine admit PD requests without a gateway limit on its running window.
    #[arg(long, help_heading = "Load Monitoring")]
    disable_pd_admission: bool,

    // ==================== Multimodal ====================
    /// Multimodal tensor transport mode: `inline` (default), `shm` (same-host
    /// /dev/shm), `auto` (shm only when the worker shares /dev/shm), or `rdma`
    /// (the NIXL lane; needs the `mm-rdma` build and `--rdma-listen-ip`, and
    /// falls back to inline where the lane is unavailable). A per-worker
    /// `WorkerSpec.multimodal_tensor_transport` overrides this, but only the
    /// router-level settings turn the lane on (`rdma` here, or the legacy
    /// `--mm-pixel-rdma`): `rdma` per worker alone does not, and while the
    /// lane is on, the gateway tries it first for each encoder input of a
    /// TokenSpeed gRPC worker that did not go to shared memory, under a
    /// per-worker `inline` too.
    #[arg(long, value_parser = parse_transport_mode, help_heading = "Multimodal")]
    multimodal_tensor_transport: Option<TransportMode>,

    /// Minimum multimodal tensor size (bytes) before the SHM transport is used.
    /// Overridable per worker via `WorkerSpec.multimodal_shm_min_bytes`.
    #[arg(long, help_heading = "Multimodal")]
    multimodal_shm_min_bytes: Option<usize>,

    /// Most bytes of preprocessed media the gateway holds in flight for engines
    /// at once; a request that fits waits briefly, then gets 429, and one
    /// larger than the whole budget gets 413 straight away. A waiting request
    /// still holds its media, so size memory for about twice this value.
    /// Unset: unbounded. Counted in whole KiB: a value under 1024 (one 1 KiB
    /// unit, zero included) is refused rather than read as unset.
    #[arg(long, help_heading = "Multimodal")]
    multimodal_max_inflight_bytes: Option<usize>,

    /// Per-request image-count limit applied to every model, replacing each
    /// spec's built-in limit. It tightens, never loosens, the limit a model's
    /// workers advertise for their engine (`mm_item_limits`, e.g. vLLM's
    /// `--limit-mm-per-prompt`), which the router holds requests to by itself.
    #[arg(long, value_parser = clap::value_parser!(u64).range(1..), help_heading = "Multimodal")]
    mm_per_request_image_limit: Option<u64>,

    /// Where media for vLLM gRPC workers is fetched and preprocessed:
    /// `auto` (worker when the model spec and the worker both allow it,
    /// else router), `router` (always the gateway), `worker` (the engine,
    /// except that a request whose items carry per-item hints
    /// (max_long_side_pixel, fps, detail) is preprocessed by the gateway,
    /// which applies them, unless every media-processing worker of the model
    /// applies the required hints itself (mm_item_hints / mm_item_detail)
    /// and the request carries no audio and is not pinned to SGLang (a LoRA
    /// adapter, scoring); models without worker expansion are rejected).
    /// Falls back to `SMG_MM_PROCESSING`, then `auto`.
    #[arg(long, value_parser = parse_mm_processing, help_heading = "Multimodal")]
    mm_processing: Option<MmProcessingMode>,

    /// Pixel cache budget in MiB for router-side preprocessed media; 0 keeps
    /// the cache off. Falls back to `SMG_MM_PIXEL_CACHE_MB`.
    #[arg(long, help_heading = "Multimodal")]
    mm_pixel_cache_mb: Option<usize>,

    /// Serve cached pixels over RDMA instead of inline bytes (the legacy
    /// switch; `--multimodal-tensor-transport rdma` is the first-class one).
    /// Falls back to `SMG_MM_PIXEL_RDMA`.
    #[arg(long, action = ArgAction::SetTrue, help_heading = "Multimodal")]
    mm_pixel_rdma: bool,

    /// Hosts the gateway fetches client-supplied media URLs from when it
    /// processes media itself, by name, comma-separated; a redirect to any
    /// other host is refused. Unset allows any host the address policy
    /// passes (public addresses, or private ones with
    /// `--mm-allow-private-media-hosts`).
    #[arg(long, value_delimiter = ',', help_heading = "Multimodal")]
    mm_allowed_media_domains: Option<Vec<String>>,

    /// Allow client-supplied media URLs that name or resolve to a loopback,
    /// link-local or private address, for a deployment whose media origin is
    /// internal; by default such URLs are refused before anything is
    /// connected. Falls back to `SMG_MM_ALLOW_PRIVATE_MEDIA_HOSTS`.
    #[arg(long, action = ArgAction::SetTrue, help_heading = "Multimodal")]
    mm_allow_private_media_hosts: bool,

    /// What the gateway's own media pipeline does when libjpeg-turbo
    /// (`libturbojpeg.so.0`) cannot be loaded: `prefer` (default) decodes
    /// JPEGs with the pure-Rust decoder, whose pixels differ from the
    /// reference decoder's by a few levels, says so once at start-up and
    /// sets the gauge `smg_mm_turbojpeg_available` to 0; `require` stops
    /// start-up with an error instead, for a deployment whose pixels must
    /// match the engine's. Falls back to `SMG_MM_TURBOJPEG`.
    #[arg(long, value_parser = parse_mm_turbojpeg, help_heading = "Multimodal")]
    mm_turbojpeg: Option<TurboJpegPolicy>,

    /// Video download timeout in milliseconds; positive.
    /// Falls back to `SMG_MM_VIDEO_FETCH_TIMEOUT_MS`, then 30000.
    #[arg(long, value_parser = clap::value_parser!(u64).range(1..), help_heading = "Multimodal")]
    mm_video_fetch_timeout_ms: Option<u64>,

    /// Image/audio download timeout in milliseconds; positive (per attempt when
    /// retries are enabled).
    /// Falls back to `SMG_MM_FETCH_TIMEOUT_MS`, then 10000.
    #[arg(long, value_parser = clap::value_parser!(u64).range(1..), help_heading = "Multimodal")]
    mm_fetch_timeout_ms: Option<u64>,

    /// Maximum retries for transient media URL fetch failures (0 disables retries).
    /// Falls back to `SMG_MM_FETCH_MAX_RETRIES`, then 0.
    #[arg(long, help_heading = "Multimodal")]
    mm_fetch_max_retries: Option<u32>,

    /// Initial exponential backoff delay before the first media URL fetch retry,
    /// in milliseconds; positive.
    /// Falls back to `SMG_MM_FETCH_INITIAL_BACKOFF_MS`, then 50.
    #[arg(long, value_parser = clap::value_parser!(u64).range(1..), help_heading = "Multimodal")]
    mm_fetch_initial_backoff_ms: Option<u64>,

    /// Maximum exponential backoff delay between media URL fetch retries, in
    /// milliseconds; positive and >= initial backoff.
    /// Falls back to `SMG_MM_FETCH_MAX_BACKOFF_MS`, then 5000.
    #[arg(long, value_parser = clap::value_parser!(u64).range(1..), help_heading = "Multimodal")]
    mm_fetch_max_backoff_ms: Option<u64>,

    /// Listener IP for the RDMA pixel lane's metadata exchange, a plain IPv4
    /// or IPv6 address (no hostname, port or brackets: the workers connect to
    /// it as written); without one the lane stays on the inline path. Falls
    /// back to `SMG_RDMA_LISTEN_IP`.
    #[arg(long, help_heading = "Multimodal")]
    rdma_listen_ip: Option<String>,

    /// Seconds a leased RDMA pixel slot lives without a free notification (at
    /// least 1); must exceed the worker's hold or it is ignored for the derived
    /// TTL.
    /// Falls back to `SMG_RDMA_SLOT_TTL_S`.
    #[arg(long, help_heading = "Multimodal")]
    rdma_slot_ttl_s: Option<u64>,

    /// Emit per-request multimodal timing at INFO. Falls back to
    /// `SMG_LOG_MM_TIMING`.
    #[arg(long, action = ArgAction::SetTrue, help_heading = "Multimodal")]
    log_mm_timing: bool,
}

#[derive(clap::Args, Debug)]
#[group(skip)]
struct DiscoveryArgs {
    // ==================== Service Discovery (Kubernetes) ====================
    /// Enable Kubernetes service discovery (the legacy spelling of
    /// `--discovery-provider kubernetes`)
    #[arg(
        long,
        default_value_t = false,
        help_heading = "Service Discovery (Kubernetes)"
    )]
    service_discovery: bool,

    /// Label selector for Kubernetes service discovery (format: key=value)
    #[arg(long, num_args = 0.., help_heading = "Service Discovery (Kubernetes)")]
    selector: Vec<String>,

    /// Port to use for discovered worker pods without a `smg.ai/worker-ports`
    /// annotation (pods running multiple servers list their ports there)
    #[arg(
        long,
        default_value_t = 80,
        help_heading = "Service Discovery (Kubernetes)"
    )]
    service_discovery_port: u16,

    /// Kubernetes namespace to watch for pods
    #[arg(long, help_heading = "Service Discovery (Kubernetes)")]
    service_discovery_namespace: Option<String>,

    /// Pod annotation containing the vLLM KV connector name
    #[arg(
        long,
        default_value = "smg.ai/kv-connector",
        help_heading = "Service Discovery (Kubernetes)"
    )]
    kv_connector_annotation: String,

    /// Pod annotation containing per-worker KV engine IDs
    #[arg(
        long,
        default_value = "smg.ai/kv-engine-id",
        help_heading = "Service Discovery (Kubernetes)"
    )]
    kv_engine_id_annotation: String,

    /// Pod label containing the worker's prefill/decode pairing protocol.
    /// A prefill and a decode pair only when their protocols are equal, so
    /// an operator that rolls both roles can label the Pods of one rollout
    /// alike and keep a prefill of one rollout from a decode of another.
    /// A Pod without the label states none.
    #[arg(
        long,
        default_value = "smg.ai/pairing-protocol",
        help_heading = "Service Discovery (Kubernetes)"
    )]
    pairing_protocol_label: String,

    /// Label selector for encode server pods in EPD mode
    #[arg(long, num_args = 0.., help_heading = "Service Discovery (Kubernetes)")]
    encode_selector: Vec<String>,

    /// Label selector for prefill server pods in PD mode
    #[arg(long, num_args = 0.., help_heading = "Service Discovery (Kubernetes)")]
    prefill_selector: Vec<String>,

    /// Label selector for decode server pods in PD mode
    #[arg(long, num_args = 0.., help_heading = "Service Discovery (Kubernetes)")]
    decode_selector: Vec<String>,

    /// Label selector for router pod discovery in HA mesh mode and, with Kubernetes discovery,
    /// for the count of gateways that divides an admission of `share: auto` (format: key=value)
    #[arg(long, num_args = 0.., help_heading = "Service Discovery (Kubernetes)")]
    router_selector: Vec<String>,

    /// Override each worker's model_id from pod metadata.
    /// Accepted values: `namespace`, `label:<key>`, or `annotation:<key>`
    #[arg(long, help_heading = "Service Discovery (Kubernetes)", value_parser = parse_model_id_from)]
    model_id_from: Option<String>,

    /// Accept an extra client-facing model name for a served model
    /// (format: alias=canonical, repeatable). Applied to every locally
    /// registered worker whose model ID equals the canonical side,
    /// including workers registered by Kubernetes service discovery.
    /// Matching is case-sensitive. A vendor-named alias (kimi-*, minimax-*,
    /// ...) also gives the served model that vendor's contract profile under
    /// both names. An alias that is the name of a checkpoint Symphony lists
    /// gives the served model that checkpoint's table, where the served name
    /// does not already select a format and no parser name is set for the model; of several such aliases the first
    /// in sorted order gives its table.
    #[arg(long = "model-alias", action = ArgAction::Append, value_parser = parse_model_alias, help_heading = "Service Discovery (Kubernetes)")]
    model_alias: Vec<String>,

    // ==================== Service Discovery ====================
    /// Worker discovery provider. Give this or `--service-discovery`, not both
    #[arg(
        long,
        value_enum,
        conflicts_with = "service_discovery",
        help_heading = "Service Discovery"
    )]
    discovery_provider: Option<DiscoveryProvider>,

    // ==================== Service Discovery (File) ====================
    /// JSON manifest listing the workers, for `--discovery-provider file`. It
    /// may be created after startup
    #[arg(long, help_heading = "Service Discovery (File)")]
    discovery_file: Option<PathBuf>,

    /// Seconds between periodic discovery passes. Kubernetes, file and Consul
    /// discovery apply a change as it happens and use the pass to retry and
    /// to catch what went unreported; Slurm discovery polls at this interval
    /// (default: 30)
    #[arg(long, help_heading = "Service Discovery")]
    discovery_check_interval_secs: Option<u64>,

    // ==================== Service Discovery (Slurm) ====================
    /// Slurm job name whose nodes are regular workers, for
    /// `--discovery-provider slurm` (can be specified multiple times)
    #[arg(long, action = ArgAction::Append, help_heading = "Service Discovery (Slurm)")]
    slurm_job_name: Vec<String>,

    /// Slurm job name whose nodes are encode workers (can be specified
    /// multiple times)
    #[arg(long, action = ArgAction::Append, help_heading = "Service Discovery (Slurm)")]
    slurm_encode_job_name: Vec<String>,

    /// Slurm job name whose nodes are prefill workers (can be specified
    /// multiple times)
    #[arg(long, action = ArgAction::Append, help_heading = "Service Discovery (Slurm)")]
    slurm_prefill_job_name: Vec<String>,

    /// Slurm job name whose nodes are decode workers (can be specified
    /// multiple times)
    #[arg(long, action = ArgAction::Append, help_heading = "Service Discovery (Slurm)")]
    slurm_decode_job_name: Vec<String>,

    /// Port of the inference server on every node of a discovered job
    /// (required with `--discovery-provider slurm`)
    #[arg(long, help_heading = "Service Discovery (Slurm)")]
    slurm_port: Option<u16>,

    /// Bootstrap port of the Slurm-discovered encode and prefill workers
    #[arg(long, help_heading = "Service Discovery (Slurm)")]
    slurm_bootstrap_port: Option<u16>,

    /// Discover this Slurm user's jobs, by name or uid (default: the user the
    /// gateway runs as)
    #[arg(long, help_heading = "Service Discovery (Slurm)")]
    slurm_user: Option<String>,

    /// Discover only jobs charged to this Slurm account
    #[arg(long, help_heading = "Service Discovery (Slurm)")]
    slurm_account: Option<String>,

    /// Discover only jobs in this Slurm partition
    #[arg(long, help_heading = "Service Discovery (Slurm)")]
    slurm_partition: Option<String>,

    // ==================== Service Discovery (Consul) ====================
    /// Consul service whose instances with passing health checks are the
    /// workers (required with `--discovery-provider consul`). Each instance's
    /// `smg_*` service metadata configures its worker
    #[arg(long, help_heading = "Service Discovery (Consul)")]
    consul_service: Option<String>,

    /// Consul's HTTP API address (default: `CONSUL_HTTP_ADDR`, else
    /// 127.0.0.1:8500; HTTPS for one with no scheme when `CONSUL_HTTP_SSL` is
    /// true). The ACL token and TLS settings come from
    /// Consul's environment variables: `CONSUL_HTTP_TOKEN` or
    /// `CONSUL_HTTP_TOKEN_FILE`, `CONSUL_CACERT`, `CONSUL_CLIENT_CERT` and
    /// `CONSUL_CLIENT_KEY`
    #[arg(long, help_heading = "Service Discovery (Consul)")]
    consul_address: Option<String>,

    /// Consul datacenter to read (default: the Consul agent's own)
    #[arg(long, help_heading = "Service Discovery (Consul)")]
    consul_datacenter: Option<String>,
}

#[derive(clap::Args, Debug)]
#[group(skip)]
struct ServingArgs {
    // ==================== Logging ====================
    /// Directory for the log files, created at start-up when missing (under
    /// a writable directory); an existing path must be a writable directory
    /// (unset: console only)
    #[arg(long, help_heading = "Logging")]
    log_dir: Option<String>,

    /// Set the logging level
    #[arg(long, default_value = "info", value_parser = ["debug", "info", "warn", "error"], help_heading = "Logging")]
    log_level: String,

    /// Output logs as JSON
    #[arg(long, default_value_t = false, help_heading = "Logging")]
    log_json: bool,

    /// Optional fields of the access-log record, comma-separated:
    /// client_addr, forwarded_for, user_agent, tenant, key_id,
    /// request_bytes, response_bytes, worker (default: none, the record
    /// keeps the fields it has always had)
    #[arg(long, value_delimiter = ',', value_parser = parse_access_log_field, help_heading = "Logging")]
    access_log_fields: Vec<AccessLogField>,

    /// Include the routed worker address in the x-smg-routed-worker-id response header.
    /// The access log can record the worker independently with --access-log-fields worker.
    #[arg(long, default_value_t = false, help_heading = "Logging")]
    debug_headers: bool,

    // ==================== Prometheus Metrics ====================
    /// Port to expose Prometheus metrics (at least 1). Each listener (--port,
    /// --prometheus-port, --health-check-port, --mesh-port) needs its own
    /// port.
    #[arg(long, default_value_t = 29000, help_heading = "Prometheus Metrics")]
    prometheus_port: u16,

    /// Host address to bind the Prometheus metrics server. Defaults to the
    /// unspecified address of `--host`'s family: `::` for an IPv6 host,
    /// `0.0.0.0` otherwise.
    #[arg(long, help_heading = "Prometheus Metrics")]
    prometheus_host: Option<String>,

    /// Custom buckets for Prometheus duration metrics
    #[arg(long, num_args = 0.., help_heading = "Prometheus Metrics")]
    prometheus_duration_buckets: Vec<f64>,

    /// Report worker-reported token usage by authenticated tenant on regular
    /// HTTP workers (`smg_tenant_tokens_total` and
    /// `smg_tenant_token_usage_outcomes_total`). Only configured
    /// `tenant_api_keys` tenants are labelled.
    #[arg(long, default_value_t = false, help_heading = "Prometheus Metrics")]
    tenant_token_metrics_enabled: bool,

    // ==================== Profiling ====================
    /// Directory where `POST /heap_profile` (an admin route) writes a jemalloc
    /// heap profile of this gateway. Needs a build with the `jemalloc-profiling`
    /// feature, started with `_RJEM_MALLOC_CONF=prof:true,prof_active:true`;
    /// unset, the route answers 404
    #[arg(long, help_heading = "Profiling")]
    jemalloc_prof_dir: Option<String>,

    // ==================== Request Handling ====================
    /// Custom HTTP headers to check for request IDs. The first one present
    /// is honoured when its value is 1 to 128 visible-ASCII characters;
    /// otherwise a fresh id is generated
    #[arg(long, num_args = 0.., help_heading = "Request Handling")]
    request_id_headers: Vec<String>,

    /// Map HTTP headers into storage hook request context (format: header=context_key)
    #[arg(long, num_args = 0.., help_heading = "Request Handling")]
    storage_context_headers: Vec<String>,

    /// Trust an upstream-provided tenant header for canonical tenant resolution.
    /// Stored responses and conversations are scoped to the tenant that created
    /// them: another tenant's id answers 404; records stored without a tenant
    /// identity stay readable by every caller.
    #[arg(long, default_value_t = false, help_heading = "Request Handling")]
    trust_tenant_header: bool,

    /// Header name to use when --trust-tenant-header is enabled.
    #[arg(
        long,
        default_value = "x-smg-tenant-id",
        help_heading = "Request Handling"
    )]
    tenant_header_name: String,

    /// Request timeout in seconds.
    ///
    /// Bounds the read of a request's body overall (a 408 past it), and each
    /// attempt at an HTTP worker from its dispatch to its last message: an
    /// attempt the worker has not finished within it ends with the gateway's
    /// 504 (`call_upstream_timeout`; on a stream, the error event that ends
    /// it). That 504 is the request's answer, not replayed. A worker's own
    /// `timeout_secs` in its HTTP pool configuration takes this value's
    /// place, on an HTTP worker and on a ZMQ worker's link, whose streams
    /// carry the same bound. A request to a gRPC worker is bounded by
    /// --grpc-request-timeout-secs instead.
    #[arg(long, default_value_t = 1800, help_heading = "Request Handling")]
    request_timeout_secs: u64,

    /// Seconds a request to a gRPC worker may take, from its dispatch to its
    /// last message: an attempt the worker has not finished within it ends
    /// with the gateway's 504 (`call_upstream_timeout`; on a stream, the error
    /// event that ends it) and the call to the worker is dropped, which
    /// cancels the request on the worker; that 504 is the request's answer,
    /// not replayed. 0 arms no deadline (the default): the bound is opt-in.
    #[arg(long, default_value_t = 0, help_heading = "Request Handling")]
    grpc_request_timeout_secs: u64,

    /// Seconds of upstream silence after which an open SSE stream carries a
    /// keep-alive frame (an SSE comment on the OpenAI-shaped endpoints, the
    /// `ping` event on /v1/messages), so an idle-timeout proxy does not cut
    /// a stream that is waiting on a long prefill. Nothing is sent while
    /// frames flow. 0 sends none.
    #[arg(long, default_value_t = 15, help_heading = "Request Handling")]
    sse_keepalive_secs: u64,

    /// Idle timeout in seconds for pooled upstream connections. Must stay
    /// below the backend HTTP server's keep-alive timeout (vLLM and SGLang
    /// default to 5), or reused connections the server already closed fail
    /// non-idempotent sends. 0 keeps idle connections forever. While a
    /// nonzero value is below the interval the load monitor polls a worker
    /// at (the router's, unless a worker of its group sets its own), an idle
    /// HTTP worker is connected anew for every load poll; where the server's
    /// keep-alive can be raised above that interval, a value between the two
    /// keeps the connection.
    #[arg(long, default_value_t = 3, help_heading = "Request Handling")]
    upstream_pool_idle_timeout_secs: u64,

    /// Grace period in seconds to wait for in-flight requests during shutdown
    #[arg(
        long,
        default_value_t = DEFAULT_SHUTDOWN_GRACE_SECS,
        help_heading = "Request Handling"
    )]
    shutdown_grace_period_secs: u64,

    /// Keep accepting connections after readiness fails. Defaults to 5 seconds;
    /// the window is capped at half the shutdown grace period.
    #[arg(long, help_heading = "Request Handling")]
    shutdown_settle_secs: Option<u64>,

    /// Maximum payload size in bytes
    #[arg(long, default_value_t = 536870912, help_heading = "Request Handling")]
    max_payload_size: usize,

    /// Most bytes the router may hold for a request it buffers only to keep
    /// it retryable. The router decides per request: a request it must parse
    /// (text-routing policy without a routing hint, body-mutating worker,
    /// WASM request hooks, missing Content-Length, PD/batch backends) always
    /// buffers, bounded by max-payload-size; an eligible request buffers up
    /// to this many bytes when router retries are enabled, and otherwise
    /// streams to the worker verbatim — forfeiting router-level retries. A
    /// streamed request reaches the worker as the client sent it: JSON
    /// validation defers to the worker, and the provider profile's request
    /// normalization (which the buffered path applies) is skipped. This also
    /// bounds the transcription audio held for one resend after a pre-response
    /// connection failure and for the retries that take a failed transcription
    /// to another worker; 0 disables both kinds of buffering.
    #[arg(long, default_value_t = 1_048_576, help_heading = "Request Handling")]
    max_buffered_request_bytes: u64,

    /// Abort a streamed request body once the upstream sender has waited on
    /// the client for this many seconds (408, request_body_stalled). The
    /// clock pauses while the worker applies backpressure, so a slow worker
    /// read never trips it. Applies only to streamed request bodies. 0
    /// disables
    #[arg(long, default_value_t = 300, help_heading = "Request Handling")]
    stream_body_stall_timeout_secs: u64,

    /// Close a connection that has not sent a complete request head within
    /// this many seconds of being accepted (and a keep-alive connection whose
    /// next request head stalls for this long after its first byte). 0
    /// disables
    #[arg(long, default_value_t = 30, help_heading = "Request Handling")]
    header_read_timeout_secs: u64,

    /// Close a keep-alive connection that has had no request in flight for
    /// this many seconds; an open streaming response counts as in flight. The
    /// bound starts with the connection's first request (a connection that
    /// never sends one is bounded by --header-read-timeout-secs alone). Keep
    /// it above the idle timeout of any proxy or load balancer in front of the
    /// gateway, so that side closes an idle connection first; otherwise a
    /// request can be sent on a connection the gateway is closing and fail
    /// with a reset. A connection the proxy opened ahead of time and never
    /// used is bounded by --header-read-timeout-secs instead: keep the
    /// proxy's idle timeout under that too, or do not pre-open. 0 keeps idle
    /// connections open until the client closes them
    #[arg(long, default_value_t = 90, help_heading = "Request Handling")]
    idle_connection_timeout_secs: u64,

    /// Most client connections the data listener (--port) holds open at
    /// once, counted from accept to close (idle keep-alive connections,
    /// connections inside a TLS handshake and upgraded connections included).
    /// A connection beyond the bound is closed at once, before any TLS
    /// handshake and without a response: the client sees its connection end
    /// (an end of stream, or a reset when it had already sent its request)
    /// and should retry with backoff; each is counted in
    /// smg_http_connections_rejected_total. Readiness is unaffected. Probes
    /// on the data port are subject to the bound like any connection: point
    /// them at --health-check-port, which no bound covers. --admin-port is
    /// outside this bound (the control plane stays reachable while the data
    /// plane is saturated) and inside its own, --admin-max-connections. 0 =
    /// no bound
    #[arg(long, default_value_t = 0, help_heading = "Request Handling")]
    max_connections: usize,

    /// Enable authenticated GET upgrades on /v1/responses for store:false sessions
    #[arg(long, help_heading = "Request Handling")]
    enable_responses_websocket: bool,

    /// Most client connections the admin listener (--admin-port) holds open
    /// at once, the bound --max-connections puts on the data listener: a
    /// connection beyond it is closed at accept, unanswered, and counted in
    /// smg_http_connections_rejected_total. 0 = no bound. The bound is the
    /// admin listener's own, so the control plane stays reachable while the
    /// data plane is saturated, and a client that reaches the admin listener
    /// cannot hold it open without limit. Needs --admin-port. Probes on the
    /// admin port fall under the bound like any connection: point them at
    /// --health-check-port, which no bound covers
    #[arg(long, default_value_t = 0, help_heading = "Request Handling")]
    admin_max_connections: usize,

    /// Origins a browser may call the gateway from (exact origins,
    /// space-separated), or `*` alone for any origin. Without this flag the
    /// gateway makes no cross-origin allowance
    #[arg(long, num_args = 0.., help_heading = "Request Handling")]
    cors_allowed_origins: Vec<String>,

    // ==================== Rate Limiting ====================
    /// Maximum standing concurrent requests. Each admission permit is held
    /// for the full response, including streaming bodies. -1 (default)
    /// derives the bound from the host (1024 per available core, at least
    /// 4096) so an overloaded router sheds with 429/503 instead of queueing
    /// without bound; 0 disables the bound.
    #[arg(long, default_value_t = -1, allow_negative_numbers = true, help_heading = "Rate Limiting")]
    max_concurrent_requests: i32,

    /// Queue size for pending requests when limit reached
    #[arg(long, default_value_t = 100, help_heading = "Rate Limiting")]
    queue_size: usize,

    /// Maximum time in seconds a request can wait in queue, and the longest a
    /// request may sit inside the gRPC router ahead of worker selection (counted
    /// from its admission, or its acceptance without an admission layer) before
    /// it is refused with a 503, the prefill admission wait of a PD or EPD request
    /// included; the HTTP relay and the HTTP PD router are not bounded
    #[arg(long, default_value_t = 60, help_heading = "Rate Limiting")]
    queue_timeout_secs: u64,

    /// Sustained admission rate in requests per second, bursting up to
    /// --max-concurrent-requests, which keeps bounding standing concurrency
    /// (a completed request frees its slot, not rate budget). Unset or 0 =
    /// no rate limit: --max-concurrent-requests bounds concurrency alone.
    #[arg(long, allow_negative_numbers = true, help_heading = "Rate Limiting")]
    rate_limit_tokens_per_second: Option<i32>,

    /// Most Responses API requests with background: true in flight at once;
    /// one beyond answers 429. 0 switches background mode off: such requests
    /// then run in the foreground.
    #[arg(long, default_value_t = 1024, help_heading = "Rate Limiting")]
    max_background_responses: usize,

    // ==================== Priority Scheduler ====================
    /// Enable the priority-aware admission scheduler. When unset (default),
    /// the legacy concurrency-limit middleware stays wired. Refused together
    /// with --grand-central on, where no --policy-spec and no
    /// --grand-central-address is given and the flags make a pair wait: a
    /// prefill cap (a pair mode, or --enable-igw), or the decode admission
    /// (a pair over gRPC or ZMQ, or --enable-igw; not with
    /// --disable-pd-admission, nor with --pd-admission-wait-secs 0)
    #[arg(long, help_heading = "Priority Scheduler")]
    priority_scheduler_enabled: bool,

    /// Max priority class for tenants not listed in the scheduler YAML
    /// (system | interactive | default | bulk).
    #[arg(long, default_value = "default", help_heading = "Priority Scheduler")]
    priority_scheduler_default_max_class: String,

    /// Optional path to the priority-scheduler YAML config. With
    /// --priority-scheduler-enabled, a file that cannot be read, parsed or
    /// validated is a start-up error; without a path the built-in class
    /// defaults apply.
    #[arg(long, help_heading = "Priority Scheduler")]
    priority_scheduler_config: Option<String>,

    /// Cap on the distinct tenants the scheduler's clamp and unknown-priority
    /// counters keep as `tenant` series of their own (the first N seen; the
    /// remainder bucket under `tenant="other"`).
    #[arg(long, default_value_t = 32, help_heading = "Priority Scheduler")]
    priority_scheduler_tenant_metric_top_n: u32,

    // ==================== Tenant Rate Limit ====================
    /// Enable per-tenant LLM token/request rate limiting. When unset
    /// (default), no rate limiter is constructed.
    #[arg(long, help_heading = "Tenant Rate Limit")]
    tenant_rate_limit_enabled: bool,

    /// Path to the tenant-rate-limit YAML. Required when
    /// `--tenant-rate-limit-enabled` is set.
    #[arg(long, help_heading = "Tenant Rate Limit")]
    tenant_rate_limit_config: Option<String>,

    // ==================== Retry Configuration ====================
    /// Default attempts per request in all, the first one included (1 disables retries).
    /// A worker's per-model retry override takes precedence.
    #[arg(long, default_value_t = 5, help_heading = "Retry Configuration")]
    retry_max_retries: u32,

    /// Initial backoff delay in milliseconds
    #[arg(long, default_value_t = 50, help_heading = "Retry Configuration")]
    retry_initial_backoff_ms: u64,

    /// Maximum backoff delay in milliseconds
    #[arg(long, default_value_t = 30000, help_heading = "Retry Configuration")]
    retry_max_backoff_ms: u64,

    /// Multiplier for exponential backoff (finite, at least 1.0)
    #[arg(long, default_value_t = 1.5, help_heading = "Retry Configuration")]
    retry_backoff_multiplier: f32,

    /// Jitter factor (0.0-1.0) for retry delays
    #[arg(long, default_value_t = 0.2, help_heading = "Retry Configuration")]
    retry_jitter_factor: f32,

    /// Disable automatic retries
    #[arg(long, default_value_t = false, help_heading = "Retry Configuration")]
    disable_retries: bool,

    // ==================== Circuit Breaker ====================
    /// Number of failed requests before the circuit opens (a request's retries
    /// on a worker count once)
    #[arg(long, default_value_t = DEFAULT_CB_FAILURE_THRESHOLD, help_heading = "Circuit Breaker")]
    cb_failure_threshold: u32,

    /// Successes needed in half-open state to close
    #[arg(long, default_value_t = DEFAULT_CB_SUCCESS_THRESHOLD, help_heading = "Circuit Breaker")]
    cb_success_threshold: u32,

    /// Seconds before attempting to close open circuit
    #[arg(long, default_value_t = DEFAULT_CB_TIMEOUT_DURATION_SECS, help_heading = "Circuit Breaker")]
    cb_timeout_duration_secs: u64,

    /// While the circuit is closed, a failed request more than this many
    /// seconds after the last one starts the count anew (at least 1)
    #[arg(long, default_value_t = DEFAULT_CB_WINDOW_DURATION_SECS, help_heading = "Circuit Breaker")]
    cb_window_duration_secs: u64,

    /// Disable circuit breaker
    #[arg(long, default_value_t = false, help_heading = "Circuit Breaker")]
    disable_circuit_breaker: bool,

    // ==================== Health Checks ====================
    /// Consecutive probe failures before a worker is taken out of rotation
    /// (at least 1)
    #[arg(long, default_value_t = 3, help_heading = "Health Checks")]
    health_failure_threshold: u32,

    /// Consecutive probe successes before a taken-out or failed worker returns
    /// to rotation (at least 1), its reads a probe timeout apart (or an
    /// interval, if that is shorter) once one passes; a pending worker enters on
    /// its first passing probe
    #[arg(long, default_value_t = 2, help_heading = "Health Checks")]
    health_success_threshold: u32,

    /// Timeout in seconds for a single health probe (at least 1)
    #[arg(long, default_value_t = 5, help_heading = "Health Checks")]
    health_check_timeout_secs: u64,

    /// Interval in seconds between health probes of each worker (at least
    /// 1; --disable-health-check turns probing off)
    #[arg(long, default_value_t = 60, help_heading = "Health Checks")]
    health_check_interval_secs: u64,

    /// HTTP path probed on each worker
    #[arg(long, default_value = "/health", help_heading = "Health Checks")]
    health_check_endpoint: String,

    /// Disable all worker health probing
    #[arg(long, default_value_t = false, help_heading = "Health Checks")]
    disable_health_check: bool,

    /// Recover failed workers by removal: a worker that stays unhealthy
    /// long enough (Failed, ~12 minutes at the default thresholds) is
    /// removed from the registry so service discovery re-registers and
    /// re-probes it once its engine returns. Without this a Failed worker
    /// stays registered, out of rotation, and keeps being probed, so it
    /// rejoins in place as soon as it answers again. Unset, it follows
    /// discovery: with a discovery provider it removes only the workers that
    /// provider discovered, which it re-registers, while static and
    /// API-added workers, which nothing would re-add, recover in place. Pass
    /// it to remove every failed local worker, or =false to remove none.
    #[arg(
        long,
        visible_alias = "worker-auto-recovery",
        num_args = 0..=1,
        default_missing_value = "true",
        help_heading = "Health Checks"
    )]
    remove_unhealthy_workers: Option<bool>,

    /// Seconds to keep a Ready worker in `Draining` before removing it from
    /// the registry. Applies to all RemoveWorker submissions (K8s deletion,
    /// `--remove-unhealthy-workers`, manual API). Per-worker overrides are
    /// supported via `WorkerSpec::health.drain_settle_secs`. Set to `0` to
    /// remove immediately without draining.
    #[arg(long, default_value_t = 5, help_heading = "Health Checks")]
    drain_settle_secs: u64,
}

#[derive(clap::Args, Debug)]
#[group(skip)]
struct ModelArgs {
    // ==================== Tokenizer ====================
    /// Model path for loading tokenizer (HuggingFace ID, fetched lazily, or a
    /// local path: one that exists must hold a tokenizer layout; one that
    /// does not is left to the worker's tokenizer where a gRPC worker can
    /// still register, refused otherwise); not read as a tokenizer source
    /// beside --tokenizer-path
    #[arg(long, alias = "model", help_heading = "Tokenizer")]
    model_path: Option<String>,

    /// Explicit tokenizer path (overrides model_path); a local path follows
    /// the same rule as --model-path
    #[arg(long, help_heading = "Tokenizer")]
    tokenizer_path: Option<String>,

    /// Chat template path: an existing, non-empty template file
    #[arg(long, help_heading = "Tokenizer")]
    chat_template: Option<String>,

    /// Allow Python chat rendering from --tokenizer-path or, if unset, --model-path
    #[arg(long, help_heading = "Tokenizer")]
    trust_remote_code: bool,

    /// Disable automatic tokenizer loading at startup and worker registration
    #[arg(long, default_value_t = false, help_heading = "Tokenizer")]
    disable_tokenizer_autoload: bool,

    /// Enable L0 (exact match) tokenizer cache
    #[arg(long, default_value_t = false, help_heading = "Tokenizer")]
    tokenizer_cache_enable_l0: bool,

    /// Maximum entries in L0 tokenizer cache
    #[arg(long, default_value_t = 10000, help_heading = "Tokenizer")]
    tokenizer_cache_l0_max_entries: usize,

    /// Maximum memory for L0 tokenizer cache in bytes (texts, ids and per-entry overhead)
    #[arg(long, default_value_t = 268435456, help_heading = "Tokenizer")]
    tokenizer_cache_l0_max_memory: usize,

    /// Enable L1 (prefix matching) tokenizer cache
    #[arg(long, default_value_t = false, help_heading = "Tokenizer")]
    tokenizer_cache_enable_l1: bool,

    /// Maximum memory for L1 tokenizer cache in bytes
    #[arg(long, default_value_t = 52428800, help_heading = "Tokenizer")]
    tokenizer_cache_l1_max_memory: usize,

    // ==================== Parsers ====================
    /// Native Symphony format for reasoning (e.g. qwen3). A known checkpoint keeps
    /// its native format when only this flag names a format. If both flags name formats,
    /// --tool-call-parser selects the format for both channels. Worker format labels take
    /// precedence. Use hf for the tokenizer's response template (the other flag must be hf or unset).
    #[arg(long, help_heading = "Parsers")]
    reasoning_parser: Option<String>,

    /// Native Symphony format for tool calls (e.g. json or qwen3). When both flags
    /// name formats, this format reads both tool calls and reasoning. Worker format labels
    /// take precedence. Use hf for the tokenizer's response template (the other flag must be hf or unset).
    #[arg(long, help_heading = "Parsers")]
    tool_call_parser: Option<String>,

    /// Path to MCP server configuration file
    #[arg(long, help_heading = "Parsers")]
    mcp_config_path: Option<String>,

    // ==================== Backend ====================
    /// Backend runtime to use (auto-detected if not specified)
    #[arg(long, value_enum, alias = "runtime", help_heading = "Backend")]
    backend: Option<Backend>,

    /// History storage backend
    #[arg(long, default_value = "memory", value_parser = ["memory", "none", "oracle", "postgres", "redis"], help_heading = "Backend")]
    history_backend: String,

    /// Most stored responses the memory history backend keeps; the oldest go
    /// first, on every write (a stored response takes about 12 KB). The
    /// Messages thread store keeps that many turns under every history
    /// backend, the oldest evicted first.
    #[arg(long, default_value_t = 10_000, help_heading = "Backend")]
    history_memory_max_responses: usize,

    /// Most conversation items the memory history backend keeps; the oldest
    /// go first and leave every conversation that listed them (memory backend
    /// only; an item takes about 1.5 KB).
    #[arg(long, default_value_t = 100_000, help_heading = "Backend")]
    history_memory_max_items: usize,

    /// How long the memory history backend keeps a record, in seconds, checked
    /// on every write; 0 keeps a record until a count bound drops it. A
    /// conversation is kept that long after its last use (created, read or
    /// updated); a background response still running is not dropped by a
    /// count bound. The Messages thread store keeps a turn that long after it
    /// was written, under every history backend.
    #[arg(long, default_value_t = 86_400, help_heading = "Backend")]
    history_memory_retention_secs: u64,

    /// Enable WebAssembly support
    #[arg(long, default_value_t = false, help_heading = "Backend")]
    enable_wasm: bool,

    /// Path to a WASM component implementing storage hooks
    #[arg(long, help_heading = "Backend")]
    storage_hook_wasm_path: Option<String>,

    /// Path to a YAML schema config file for storage table/column remapping; `auto_migrate: true` in it applies pending schema migrations at start-up (the environment variable DB_AUTO_MIGRATE=true does the same without a file)
    #[arg(long, help_heading = "Backend")]
    schema_config: Option<String>,
}

#[derive(clap::Args, Debug)]
#[group(skip)]
struct IntegrationArgs {
    // ==================== Oracle Database ====================
    /// Path to Oracle ATP wallet directory
    #[arg(long, env = "ATP_WALLET_PATH", help_heading = "Oracle Database")]
    oracle_wallet_path: Option<String>,

    /// Oracle TNS alias from tnsnames.ora
    #[arg(long, env = "ATP_TNS_ALIAS", help_heading = "Oracle Database")]
    oracle_tns_alias: Option<String>,

    /// Oracle connection descriptor/DSN
    #[arg(long, env = "ATP_DSN", help_heading = "Oracle Database")]
    oracle_dsn: Option<String>,

    /// Oracle database username
    #[arg(long, env = "ATP_USER", help_heading = "Oracle Database")]
    oracle_user: Option<String>,

    /// Oracle database password
    #[arg(
        long,
        env = "ATP_PASSWORD",
        hide_env_values = true,
        help_heading = "Oracle Database"
    )]
    oracle_password: Option<String>,

    /// Enable Oracle external authentication
    #[arg(
        long,
        env = "ATP_EXTERNAL_AUTH",
        default_value_t = false,
        help_heading = "Oracle Database"
    )]
    oracle_external_auth: bool,

    /// Minimum Oracle connection pool size
    #[arg(
        long,
        env = "ATP_POOL_MIN",
        allow_negative_numbers = true,
        help_heading = "Oracle Database"
    )]
    oracle_pool_min: Option<usize>,

    /// Maximum Oracle connection pool size
    #[arg(
        long,
        env = "ATP_POOL_MAX",
        allow_negative_numbers = true,
        help_heading = "Oracle Database"
    )]
    oracle_pool_max: Option<usize>,

    /// Oracle connection pool timeout in seconds
    #[arg(long, env = "ATP_POOL_TIMEOUT_SECS", help_heading = "Oracle Database")]
    oracle_pool_timeout_secs: Option<u64>,

    /// Bound in seconds on each call to the Oracle store (pool wait, connect and the statement); a call past it is answered 503 storage_unavailable (default: 5)
    #[arg(long, env = "ATP_OP_TIMEOUT_SECS", help_heading = "Oracle Database")]
    oracle_op_timeout_secs: Option<u64>,

    // ==================== PostgreSQL Database ====================
    /// PostgreSQL database connection URL (env: SMG_POSTGRES_DB_URL; or a
    /// file holding it, --postgres-db-url-file). The flag beats the
    /// environment; a URL and a URL file together are refused
    #[arg(long, help_heading = "PostgreSQL Database")]
    postgres_db_url: Option<String>,

    /// File holding the PostgreSQL connection URL alone, such as a mounted
    /// secret; the surrounding whitespace is dropped (env:
    /// SMG_POSTGRES_DB_URL_FILE). Read when the history backend is postgres
    #[arg(long, help_heading = "PostgreSQL Database")]
    postgres_db_url_file: Option<PathBuf>,

    /// Maximum PostgreSQL connection pool size
    #[arg(long, help_heading = "PostgreSQL Database")]
    postgres_pool_max_size: Option<usize>,

    /// Bound in seconds on each call to the PostgreSQL store (pool wait, connect and the statement); a call past it is answered 503 storage_unavailable (default: 5)
    #[arg(long, help_heading = "PostgreSQL Database")]
    postgres_op_timeout_secs: Option<u64>,

    // ==================== Redis Database ====================
    /// Redis connection URL (env: SMG_REDIS_URL; or a file holding it,
    /// --redis-url-file). The flag beats the environment; a URL and a URL
    /// file together are refused
    #[arg(long, help_heading = "Redis Database")]
    redis_url: Option<String>,

    /// File holding the Redis connection URL alone, such as a mounted
    /// secret; the surrounding whitespace is dropped (env:
    /// SMG_REDIS_URL_FILE). Read when the history backend is redis
    #[arg(long, help_heading = "Redis Database")]
    redis_url_file: Option<PathBuf>,

    /// Maximum Redis connection pool size
    #[arg(long, help_heading = "Redis Database")]
    redis_pool_max_size: Option<usize>,

    /// Redis data retention in days (at least 1; -1 for persistent; default 30)
    #[arg(long, allow_negative_numbers = true, help_heading = "Redis Database")]
    redis_retention_days: Option<i64>,

    /// Bound in seconds on each call to the Redis store (pool wait, connect and the command; replaces the client library's 500 ms / 1 s defaults); a call past it is answered 503 storage_unavailable (default: 5)
    #[arg(long, help_heading = "Redis Database")]
    redis_op_timeout_secs: Option<u64>,

    // ==================== TLS/mTLS Security ====================
    /// Path to server TLS certificate (PEM format)
    #[arg(long, help_heading = "TLS/mTLS Security")]
    tls_cert_path: Option<String>,

    /// Path to server TLS private key (PEM format)
    #[arg(long, help_heading = "TLS/mTLS Security")]
    tls_key_path: Option<String>,

    /// CA certificates (PEM) inbound client TLS certificates are verified
    /// against (mTLS); several paths per flag, and the flag repeats. Requires
    /// --tls-cert-path and --tls-key-path
    #[arg(long, num_args = 1.., help_heading = "TLS/mTLS Security")]
    tls_client_ca_paths: Vec<String>,

    /// Inbound client certificate verification mode when --tls-client-ca-paths
    /// is set: required (default when CAs are given) or optional
    #[arg(
        long,
        value_parser = ["required", "optional"],
        help_heading = "TLS/mTLS Security"
    )]
    tls_client_auth: Option<String>,

    /// URI names an inbound client's certificate may carry: an exact name,
    /// a name that ends in `*` (any name with that start), or a pattern
    /// with `{model}`. Several per flag, and the flag repeats. With
    /// --tls-cert-path, --tls-key-path and --tls-client-ca-paths it puts the
    /// HTTPS listener under the peer rules: TLS 1.3 alone, a certificate
    /// from every client, and a client that passes no more loses its
    /// connection
    #[arg(long, num_args = 1.., help_heading = "TLS/mTLS Security")]
    tls_client_peer_names: Vec<String>,

    /// File of certificate serial numbers, one per line in lowercase
    /// hexadecimal, that no inbound client may present. Read again when it
    /// changes; a client on it loses its connection. With
    /// --tls-client-peer-names
    #[arg(long, help_heading = "TLS/mTLS Security")]
    tls_client_deny_list_path: Option<String>,

    /// File of certificate serial numbers, one per line in lowercase
    /// hexadecimal: an inbound client presents one of them or is refused.
    /// An empty file admits no client. Read again when it changes. With
    /// --tls-client-peer-names
    #[arg(long, help_heading = "TLS/mTLS Security")]
    tls_client_allow_list_path: Option<String>,

    /// Client certificate (PEM) presented to workers for mTLS; with
    /// --client-key-path, both or neither
    #[arg(long, help_heading = "TLS/mTLS Security")]
    client_cert_path: Option<String>,

    /// Client private key (PEM) for mTLS with workers; with --client-cert-path
    #[arg(long, help_heading = "TLS/mTLS Security")]
    client_key_path: Option<String>,

    /// CA certificates (PEM) the workers' TLS certificates are verified
    /// against; several paths per flag, and the flag repeats
    #[arg(long, num_args = 0.., help_heading = "TLS/mTLS Security")]
    ca_cert_paths: Vec<String>,

    /// Require TLS under the peer rules at both ends, and nothing beside
    /// it. The gateway starts only with the rules of its HTTPS listener
    /// (--tls-cert-path, --tls-key-path, --tls-client-ca-paths,
    /// --tls-client-peer-names) and of its workers (--client-cert-path,
    /// --client-key-path, --ca-cert-paths, --worker-peer-names). It takes
    /// grpcs:// workers and no other, sends no cache-trace header, and
    /// refuses to start with a feature that carries request text outside
    /// these connections: the mesh, an external provider, MCP servers, a
    /// history backend other than memory or none, a media transport other
    /// than inline, a controller's worker list (--grand-central-address),
    /// the Gateway API listeners (--gateway-api) and the RL proxy
    /// (--enable-rl)
    #[arg(long, default_value_t = false, help_heading = "TLS/mTLS Security")]
    require_peer_tls: bool,

    /// URI names a grpcs:// worker's certificate may carry: an exact name,
    /// a name that ends in `*` (any name with that start), or a pattern
    /// with `{model}` (the worker's model at that place). Several per flag,
    /// and the flag repeats. With --client-cert-path, --client-key-path and
    /// --ca-cert-paths it turns on grpcs:// workers
    #[arg(long, num_args = 1.., help_heading = "TLS/mTLS Security")]
    worker_peer_names: Vec<String>,

    /// File of certificate serial numbers, one per line in lowercase
    /// hexadecimal, that no grpcs:// worker may present. Read again when it
    /// changes; a worker on it loses its connection
    #[arg(long, help_heading = "TLS/mTLS Security")]
    worker_deny_list_path: Option<String>,

    /// File of certificate serial numbers, one per line in lowercase
    /// hexadecimal: a grpcs:// worker presents one of them or is refused.
    /// An empty file admits no worker. Read again when it changes
    #[arg(long, help_heading = "TLS/mTLS Security")]
    worker_allow_list_path: Option<String>,

    // ==================== Tracing (OpenTelemetry) ====================
    /// Enable OpenTelemetry tracing
    #[arg(
        long,
        default_value_t = false,
        help_heading = "Tracing (OpenTelemetry)"
    )]
    enable_trace: bool,

    /// OTLP collector endpoint (format: host:port)
    #[arg(
        long,
        default_value = "localhost:4317",
        help_heading = "Tracing (OpenTelemetry)"
    )]
    otlp_traces_endpoint: String,

    // ==================== Control Plane Authentication ====================
    /// Shared API key the serving routes require and the admin routes fall
    /// back to (env: SMG_API_KEY; or a file holding it, --api-key-file). The
    /// flag beats the environment; a key and a key file together are refused
    #[arg(long, help_heading = "Control Plane Authentication")]
    api_key: Option<String>,

    /// File holding the shared API key alone, such as a mounted secret; the
    /// surrounding whitespace is dropped (env: SMG_API_KEY_FILE)
    #[arg(long, help_heading = "Control Plane Authentication")]
    api_key_file: Option<PathBuf>,

    /// JWT issuer URL for OIDC authentication
    #[arg(
        long,
        env = "JWT_ISSUER",
        help_heading = "Control Plane Authentication"
    )]
    jwt_issuer: Option<String>,

    /// Expected JWT audience claim
    #[arg(
        long,
        env = "JWT_AUDIENCE",
        help_heading = "Control Plane Authentication"
    )]
    jwt_audience: Option<String>,

    /// Explicit JWKS URI (discovered from issuer if not set)
    #[arg(
        long,
        env = "JWT_JWKS_URI",
        help_heading = "Control Plane Authentication"
    )]
    jwt_jwks_uri: Option<String>,

    /// JWT claim name containing the role
    #[arg(
        long,
        default_value = "roles",
        help_heading = "Control Plane Authentication"
    )]
    jwt_role_claim: String,

    /// Role mapping from IDP to gateway role (format: idp_role=gateway_role)
    #[arg(long, action = ArgAction::Append, help_heading = "Control Plane Authentication")]
    jwt_role_mapping: Vec<String>,

    /// API keys for control plane access (format: id:name:role:key; role `admin` reaches every
    /// control plane route, `user` the read-only GET/HEAD routes). Also read from the environment
    /// (CONTROL_PLANE_API_KEYS, entries separated by ',' or a newline) or a file
    /// (--control-plane-api-keys-file); the flag beats the environment, and entries together
    /// with a file are refused
    #[arg(long = "control-plane-api-keys", action = ArgAction::Append, help_heading = "Control Plane Authentication")]
    control_plane_api_keys: Vec<String>,

    /// File holding the control-plane API keys, one id:name:role:key per line (blank lines and
    /// lines starting with # are skipped), such as a mounted secret (env: CONTROL_PLANE_API_KEYS_FILE)
    #[arg(long, help_heading = "Control Plane Authentication")]
    control_plane_api_keys_file: Option<PathBuf>,

    /// Disable the control-plane audit lines (the admission line and the mutation outcome line)
    #[arg(
        long,
        default_value_t = false,
        help_heading = "Control Plane Authentication"
    )]
    disable_audit_logging: bool,

    // ==================== Data Plane Authentication ====================
    /// Per-tenant API keys for serving-path auth (format: tenant_id:key,
    /// repeatable). Layers on top of `--api-key`, each resolving to its own
    /// tenant identity. Stored responses and conversations are scoped to the
    /// tenant that created them: another tenant's id answers 404; records
    /// stored without a tenant identity stay readable by every caller.
    /// Also read from the environment (SMG_TENANT_API_KEYS, entries
    /// separated by ',' or a newline) or a file (--tenant-api-keys-file);
    /// the flag beats the environment, and entries together with a file are
    /// refused.
    #[arg(long = "tenant-api-key", action = ArgAction::Append, help_heading = "Data Plane Authentication")]
    tenant_api_keys: Vec<String>,

    /// File holding the per-tenant API keys, one tenant_id:key per line
    /// (blank lines and lines starting with # are skipped), such as a
    /// mounted secret (env: SMG_TENANT_API_KEYS_FILE)
    #[arg(long, help_heading = "Data Plane Authentication")]
    tenant_api_keys_file: Option<PathBuf>,

    /// Where the secrets above were read from, filled by
    /// `resolve_secret_sources` for the start-up record; not a flag.
    #[arg(skip)]
    secret_sources: SecretSources,

    /// The files the keys above were read from, where a file was the
    /// source, filled by `resolve_secret_sources` for the reload route; not
    /// a flag.
    #[arg(skip)]
    secret_files: SecretFiles,

    /// Watch the key files (`--api-key-file`, `--tenant-api-keys-file`,
    /// `--control-plane-api-keys-file`), server TLS files (`--tls-cert-path`,
    /// `--tls-key-path`, `--tls-client-ca-paths`), and worker TLS files
    /// (`--client-cert-path`, `--client-key-path`, `--ca-cert-paths`) and put
    /// changed files in force without a restart: a mounted secret or
    /// certificate rotated in
    /// place takes effect automatically. Off by default; a start with no
    /// watched file has nothing to watch and says so.
    #[arg(
        long,
        default_value_t = false,
        help_heading = "Control Plane Authentication"
    )]
    secrets_auto_reload: bool,

    // ==================== Mesh Server ====================
    /// Start the mesh: several gateways find each other, keep one membership
    /// table and replicate the workers each of them registered locally.
    #[arg(long, default_value_t = false)]
    enable_mesh: bool,

    /// This node's name in the mesh: the owner stamped on the worker keys it
    /// publishes, the `peer` of its metrics and log lines. Give it a name
    /// that survives restarts (the chart passes the pod's); the default,
    /// `Mesh_` and four random characters, does not, and the old name stays
    /// in the members' tables.
    #[arg(long)]
    mesh_server_name: Option<String>,

    /// Bind address for the mesh listener: an IP literal, IPv6 with or
    /// without brackets (`::`, `[::]`).
    #[arg(long, default_value = "0.0.0.0")]
    mesh_host: String,

    /// Advertised address for this mesh node.
    /// Required when `--mesh-host` is an unspecified bind address such as `0.0.0.0`.
    #[arg(long)]
    mesh_advertise_host: Option<String>,

    /// The mesh listener's port, advertised with `--mesh-advertise-host`;
    /// must differ from the other listeners' ports and cannot be 0.
    #[arg(long, default_value_t = 39527)]
    mesh_port: u16,

    /// Where to join, as `ip:port` of other members' mesh listeners,
    /// space- or comma-separated: while the membership table holds nobody
    /// else, the entries are dialed in turn under the retry backoff until
    /// one answers, and the rest of the mesh is learned from that member. On
    /// Kubernetes `--router-selector` finds the members instead.
    #[arg(long, num_args = 0.., value_delimiter = ',')]
    mesh_peer_urls: Vec<String>,

    /// The CA certificate (PEM) the mesh peers' certificates chain to. With
    /// `--mesh-tls-cert` and `--mesh-tls-key` the mesh listener serves TLS
    /// and requires peer certificates, and every dial presents this node's.
    #[arg(long, requires_all = ["mesh_tls_cert", "mesh_tls_key"])]
    mesh_tls_ca_cert: Option<String>,

    /// This mesh node's certificate (PEM), with the node's IP as a SAN.
    #[arg(long, requires_all = ["mesh_tls_ca_cert", "mesh_tls_key"])]
    mesh_tls_cert: Option<String>,

    /// This mesh node's private key (PKCS#8 PEM).
    #[arg(long, requires_all = ["mesh_tls_ca_cert", "mesh_tls_cert"])]
    mesh_tls_key: Option<String>,

    // ==================== WebRTC ====================
    /// Bind address for WebRTC UDP sockets (client-facing ICE candidate IP).
    /// Default: the unspecified address of `--host`'s family (`::`, dual-stack
    /// on Linux, for an IPv6 host; `0.0.0.0` otherwise), the candidate IP
    /// auto-detected via the routing table.
    /// Set to 127.0.0.1 (or ::1) for local development on the same machine.
    #[arg(long, help_heading = "WebRTC")]
    webrtc_bind_addr: Option<std::net::IpAddr>,

    /// STUN server for ICE candidate gathering (host:port).
    /// Set to your own STUN server for enterprise deployments that
    /// restrict outbound traffic to external STUN servers.
    /// Defaults to `stun.l.google.com:19302`. Set to "none" to disable.
    #[arg(long, help_heading = "WebRTC")]
    webrtc_stun_server: Option<String>,

    // ==================== Runtime ====================
    /// Explicit async runtime worker-thread count, from 1 to 4096 on every
    /// host (a refusal names the ceiling); a count above 4 x the CPUs
    /// available to the process starts with a warning, since a worker thread
    /// beyond the CPUs only waits for one. Leave unset to use tokio's default
    /// (`available_parallelism()`), which already honors the cgroup CPU quota
    /// on Rust 1.95+ and is therefore container-aware.
    #[arg(long, help_heading = "Runtime")]
    runtime_worker_threads: Option<usize>,
}

/// A version flag before `--` wins even if other arguments are invalid.
fn version_flag(args: &[std::ffi::OsString]) -> Option<String> {
    let mut flags = args.iter().skip(1).take_while(|arg| *arg != "--");
    flags.find_map(|arg| match arg.to_str()? {
        "--version" | "-V" => Some(version::get_version_string()),
        "--version-verbose" => Some(version::get_verbose_version_string()),
        _ => None,
    })
}

impl Cli {
    fn launch_args(self) -> Result<CliArgs, clap::Error> {
        use clap::error::ErrorKind;

        match self.command {
            Some(Commands::Launch(args)) => Ok(*args),
            None => Ok(self.router_args),
            Some(Commands::Spec(_)) => Err(spec::usage_error(
                ErrorKind::ArgumentConflict,
                "spec must precede all options",
            )),
        }
    }
}

/// Phase 4, serve: the async runtime (tokio's container-aware default size
/// unless `--runtime-worker-threads` pins one; the size is logged by
/// startup once the log subscriber is up), then [`server::run_with`]: the
/// server until it stops, the log writers flushed and the tracer shut down
/// on every exit, a clean stop and a failed start-up alike. The runtime is
/// built only now: a refusal before this point costs no threads.
fn serve(
    server_config: ServerConfig,
    extensions: Extensions,
) -> Result<(), Box<dyn std::error::Error>> {
    let runtime = match server_config.router_config.runtime_worker_threads {
        Some(n) => tokio::runtime::Builder::new_multi_thread()
            .worker_threads(n)
            .enable_all()
            .build()?,
        None => tokio::runtime::Runtime::new()?,
    };
    server::run_with(&runtime, server_config, extensions)
}

/// A host may exit as soon as the document is printed. Success requires
/// both a flushed document and a passing check.
pub(super) fn print_policy_spec(answer: &PolicySpecPrint) -> bool {
    use std::io::Write as _;

    if let Err(error) = answer.write_document(io::stdout().lock()) {
        let _ = writeln!(
            io::stderr().lock(),
            "error: failed to write policy spec: {error}"
        );
        return false;
    }
    if let Some(refusal) = answer.refusal() {
        let _ = writeln!(io::stderr().lock(), "error: {refusal}");
        return false;
    }
    true
}

pub(super) fn check_policy_spec(
    config: &ServerConfig,
    extensions: Extensions,
) -> Result<(), String> {
    let router = &config.router_config;
    ConfigValidator::validate_policy_document(router).map_err(|refusal| refusal.to_string())?;
    let Some(document) = &router.policy_spec else {
        let field = "policy_spec".to_owned();
        return Err(ConfigError::MissingRequired { field }.to_string());
    };
    let rows = warning_rows(BoxMakeWriter::new(io::stderr));
    let _rows_until_the_answer = tracing::subscriber::set_default(rows);
    server::policy_spec_checked(config, extensions)?;
    let file = router.policy_spec_path.as_deref().unwrap_or("(inline)");
    match write_policy_check(io::stdout().lock(), file, document) {
        // A reader may stop at the original pass line.
        Err(error) if error.kind() == io::ErrorKind::BrokenPipe => Ok(()),
        result => result.map_err(|error| format!("failed to write policy spec check: {error}")),
    }
}

fn write_policy_check(mut out: impl io::Write, file: &str, spec: &PolicySpec) -> io::Result<()> {
    writeln!(
        out,
        "Grand Central: the policy spec {file} passes this gateway's checks"
    )?;
    writeln!(out, "Grand Central: stages named by each profile")?;
    for (name, profile) in &spec.profiles {
        let filters: Vec<_> = profile.filter.iter().map(FilterSpec::name).collect();
        let scores = profile
            .score
            .iter()
            .map(|score| match score {
                ScoreSpec::Params(_) => serde_json::to_string(score),
                score => Ok(format!("{:?}", score.name())),
            })
            .collect::<Result<Vec<_>, _>>()?
            .join(", ");
        let pick = match &profile.pick {
            pick @ PickSpec::Params(_) => serde_json::to_string(pick)?,
            pick => format!("{:?}", pick.name()),
        };
        writeln!(
            out,
            "- {name:?}: filter={filters:?} score=[{scores}] pick={pick}"
        )?;
    }
    out.flush()
}

/// The check runs before logging starts. Use startup's `TextFields` to escape line breaks
/// so each warning or error fits one WARNING row without a clock, level, source or colour.
fn warning_rows(out: BoxMakeWriter) -> impl tracing::Subscriber + Send + Sync {
    let word: fn(&mut Writer<'_>) -> std::fmt::Result = |row| row.write_str("WARNING:");
    tracing_subscriber::fmt()
        .with_writer(out)
        .with_max_level(tracing::Level::WARN)
        .with_timer(word)
        .with_level(false)
        .with_target(false)
        .with_ansi(false)
        .fmt_fields(TextFields)
        .finish()
}

/// `spec` skips gateway setup. `--print-policy-spec` reads no secrets and
/// writes only the document to stdout or its refusal to stderr.
///
/// `--check-policy-spec` builds the startup configuration, including secrets and the file,
/// before capturing warnings. It returns startup errors before the banner.
#[expect(clippy::print_stdout, reason = "the answer of the version flags")]
pub(super) fn main_from_args(
    extensions: Extensions,
) -> Result<ExitCode, Box<dyn std::error::Error>> {
    use std::ffi::OsString;

    use clap::error::ErrorKind;

    let args: Vec<_> = std::env::args_os().collect();
    if let Some(version) = version_flag(&args) {
        println!("{version}");
        return Ok(ExitCode::SUCCESS);
    }
    if args.get(1).is_some_and(|name| name == "spec") {
        return Ok(spec::Spec::parse_from(args.into_iter().skip(1)).run());
    }
    let args = args
        .into_iter()
        .map(OsString::into_string)
        .collect::<Result<Vec<_>, _>>()
        .unwrap_or_else(|_| clap::Error::new(ErrorKind::InvalidUtf8).exit());
    let command_line = CommandLine::split(&args);
    let mut cli_args = Cli::parse_from(command_line.clap_args)
        .launch_args()
        .unwrap_or_else(|error| error.exit());
    if cli_args.routing.print_policy_spec {
        let (prefill, encode) = (command_line.prefill_urls, command_line.encode_urls);
        let answer = cli_args.policy_spec_print(prefill, encode);
        return Ok(if print_policy_spec(&answer) {
            ExitCode::SUCCESS
        } else {
            ExitCode::FAILURE
        });
    }
    cli_args.resolve_secret_sources(&process_env)?;
    if cli_args.routing.check_policy_spec {
        let config = cli_args.configure(command_line.prefill_urls, command_line.encode_urls)?;
        check_policy_spec(&config, extensions)?;
        return Ok(ExitCode::SUCCESS);
    }
    cli_args.announce(&command_line.prefill_urls, &command_line.encode_urls);
    let server_config = cli_args.configure(command_line.prefill_urls, command_line.encode_urls)?;
    serve(server_config, extensions)?;
    Ok(ExitCode::SUCCESS)
}

#[cfg(test)]
mod tests {
    use std::path::Path;

    use smg_auth::Role;
    use smg_service_discovery::RuntimeDiscoveryConfig;
    use smg_worker::identity::basic::{ConnectionMode, RuntimeType};

    use super::*;
    use crate::{
        config::{
            CacheIndexKind, ConfigError, ConfigResult, ConsulDiscoveryConfig, DiscoveryConfig,
            FileDiscoveryConfig, ManualAssignmentMode, PolicyConfig, SlurmDiscoveryConfig,
            UnhealthyRemovalScope, DEFAULT_DISCOVERY_CHECK_INTERVAL_SECS,
        },
        server::posture::SecretSource,
    };

    /// Exercise both generated builders and startup parsing on Rust's default
    /// thread stack. A subprocess contains stack overflow's process-wide abort.
    #[test]
    fn cli_startup_fits_a_two_mib_thread_stack() {
        const CHILD: &str = "SMG_CLI_STACK_TEST_CHILD";
        if std::env::var_os(CHILD).is_some() {
            std::thread::Builder::new()
                .stack_size(2 * 1024 * 1024)
                .spawn(|| {
                    use clap::CommandFactory;

                    Cli::command().debug_assert();
                    Cli::command_for_update().debug_assert();
                    for prefix in [&["smg"][..], &["smg", "launch"], &["smg", "start"]] {
                        let cli =
                            Cli::try_parse_from(prefix.iter().copied().chain(["--port", "31000"]))
                                .unwrap();
                        let mut args = cli.launch_args().unwrap();
                        args.resolve_secret_sources(&|_| Ok(None)).unwrap();
                        let router = args.to_router_config(vec![], vec![]).unwrap();
                        let server = args.to_server_config(router).unwrap();
                        assert_eq!(server.router_config.port, 31000);
                    }
                })
                .unwrap()
                .join()
                .unwrap();
            return;
        }

        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "cli::tests::cli_startup_fits_a_two_mib_thread_stack",
                "--nocapture",
            ])
            .env(CHILD, "1")
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "CLI startup exceeded its thread stack or failed: {}\n{}\n{}",
            output.status,
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr),
        );
    }

    /// Parse top-level CLI args into the flattened `CliArgs` the binary uses.
    fn cli_args_from(args: &[&str]) -> CliArgs {
        let argv: Vec<String> = std::iter::once("smg".to_string())
            .chain(args.iter().map(|s| (*s).to_string()))
            .collect();
        Cli::parse_from(argv).router_args
    }

    #[test]
    fn the_switch_flows_into_router_config() {
        use clap::error::ErrorKind;

        for (flags, enabled) in [
            (&[][..], false),
            (&["--grand-central", "on"][..], true),
            (&["--grand-central", "off"][..], false),
            (&["--policy-controller", "on"][..], true),
            (&["--policy-controller", "off"][..], false),
        ] {
            let config = cli_args_from(flags)
                .to_router_config(vec![], vec![])
                .expect("the routing configuration");
            assert_eq!(config.grand_central, enabled, "{flags:?}");
        }
        let refusal = Cli::try_parse_from(["smg", "--grand-central", "other"])
            .expect_err("the switch takes only on and off");
        assert_eq!(refusal.kind(), ErrorKind::InvalidValue);
        assert!(refusal.to_string().contains("--grand-central"));
    }

    /// `--help` names the switch's earlier spelling beside it, so a launch
    /// check that reads the help for the flags it passes finds it.
    #[test]
    fn the_help_names_the_switchs_earlier_spelling() {
        use clap::CommandFactory;

        let help = Cli::command().render_long_help().to_string();
        assert!(help.contains("--grand-central"), "{help}");
        assert!(help.contains("[alias: --policy-controller]"), "{help}");
    }

    fn policy_file(
        name: &str,
    ) -> Result<(tempfile::NamedTempFile, PolicySpec), Box<dyn std::error::Error>> {
        let file = tempfile::NamedTempFile::new()?;
        let document = PolicySpec::preset(name)?;
        serde_yaml::to_writer(file.as_file(), &document)?;
        Ok((file, document))
    }

    #[test]
    fn the_plain_start_takes_the_document() {
        let (file, document) = policy_file("round_robin").expect("a policy document file");
        let path = file.path().to_str().expect("a UTF-8 path");
        let config = cli_args_from(&["--grand-central", "on", "--policy-spec", path])
            .to_router_config(vec![], vec![])
            .expect("the routing configuration");
        assert_eq!(config.policy_spec_path.as_deref(), Some(path));
        assert_eq!(config.policy_spec.as_ref(), Some(&document));
        assert_eq!(config.policy_document_in_force(), Ok(document));
    }

    /// A supplied document states its own load limits: either overload
    /// threshold typed beside it is refused, at its default value too.
    #[test]
    fn numeric_overload_flags_conflict_with_a_supplied_spec() {
        let (file, _) = policy_file("round_robin").expect("a policy document file");
        let path = file.path().to_str().expect("a UTF-8 path");
        for (flag, value) in [
            ("--worker-overload-waiting-requests", "8"),
            ("--worker-overload-token-usage", "0.9"),
        ] {
            let line = [
                "smg",
                "--grand-central",
                "on",
                "--policy-spec",
                path,
                flag,
                value,
            ];
            let refusal =
                Cli::try_parse_from(line).expect_err("the flag is typed beside a document");
            assert_eq!(
                refusal.kind(),
                clap::error::ErrorKind::ArgumentConflict,
                "{flag}: {refusal}"
            );
        }
    }

    /// The flags under the routing policy heading a document does not
    /// replace: the controller's own, and what the gateway reads itself.
    const BESIDE_A_DOCUMENT: [&str; 10] = [
        "grand_central",
        "grand_central_address",
        "grand_central_answer_wait_ms",
        "grand_central_ca_cert_path",
        "policy_spec",
        "print_policy_spec",
        "check_policy_spec",
        "dp_aware",
        "routing_key_headers",
        "enable_igw",
    ];

    #[test]
    fn every_routing_flag_is_replaced_by_a_document_or_stays_beside_it() {
        use clap::CommandFactory;

        let command = Cli::command();
        for arg in command.get_arguments() {
            if arg.get_help_heading() != Some("Routing Policy") {
                continue;
            }
            let id = arg.get_id().as_str();
            assert_ne!(
                DOCUMENT_REPLACES.contains(&id),
                BESIDE_A_DOCUMENT.contains(&id),
                "{id}: a routing flag stands in exactly one of the two lists"
            );
        }
    }

    #[test]
    fn a_routing_flag_typed_beside_a_document_is_refused_by_both_names() {
        use clap::{error::ErrorKind, CommandFactory};

        let command = Cli::command();
        for id in DOCUMENT_REPLACES {
            let arg = command
                .get_arguments()
                .find(|arg| arg.get_id() == id)
                .unwrap_or_else(|| panic!("{id} is no flag of the command line"));
            let flag = format!("--{}", arg.get_long().expect("a long flag"));
            let mut line = vec!["smg", "--policy-spec", "routing.yaml", flag.as_str()];
            // The flag's own default where it has one: the parser refuses
            // by where the value came from, never by the value.
            let default = arg
                .get_default_values()
                .first()
                .map(|value| value.to_string_lossy().into_owned());
            let choice = arg
                .get_possible_values()
                .first()
                .map(|value| value.get_name().to_owned());
            let value = default.or(choice).unwrap_or_else(|| "1".to_owned());
            if arg.get_action().takes_values() {
                line.push(&value);
            }
            let refusal =
                Cli::try_parse_from(&line).expect_err("the flag is typed beside a document");
            assert_eq!(
                refusal.kind(),
                ErrorKind::ArgumentConflict,
                "{flag}: {refusal}"
            );
            let message = refusal.to_string();
            assert!(
                message.contains("--policy-spec") && message.contains(&flag),
                "{message}"
            );
        }
    }

    #[test]
    fn a_line_with_no_document_builds_cache_aware_as_before() {
        for (flags, threshold) in [(&[][..], 0.3), (&["--cache-threshold", "0.7"][..], 0.7)] {
            let config = cli_args_from(flags)
                .to_router_config(vec![], vec![])
                .expect("the routing configuration");
            assert!(
                matches!(config.policy, PolicyConfig::CacheAware { cache_threshold, .. }
                    if (cache_threshold - threshold).abs() < f32::EPSILON),
                "{flags:?}: {:?}",
                config.policy
            );
        }
    }

    #[test]
    fn the_print_flag_refuses_a_document_beside_it() {
        use clap::error::ErrorKind;

        let line = [
            "smg",
            "--print-policy-spec",
            "--policy-spec",
            "routing.yaml",
        ];
        let refusal = Cli::try_parse_from(line).expect_err("the print and input flags conflict");
        assert_eq!(refusal.kind(), ErrorKind::ArgumentConflict);
        let message = refusal.to_string();
        assert!(message.contains("--print-policy-spec"));
        assert!(message.contains("--policy-spec"));
    }

    /// The CLI preserves independent role thresholds and rounds percentages up.
    #[test]
    fn pd_readiness_cli_flags_flow_into_router_config() {
        let config = cli_args_from(&[
            "--pd-disaggregation",
            "--prefill-expected-workers",
            "8",
            "--prefill-min-ready-workers",
            "4",
            "--prefill-min-ready-percent",
            "80",
            "--decode-min-ready-workers",
            "2",
            "--decode-expected-workers",
            "4",
            "--decode-min-ready-percent",
            "75",
        ])
        .to_router_config(vec![], vec![])
        .unwrap();

        let readiness = config.pd_readiness.unwrap();
        assert_eq!(readiness.prefill.expected_workers, Some(8));
        assert_eq!(readiness.prefill.min_healthy_workers, 4);
        assert_eq!(readiness.prefill.min_healthy_percent, Some(80));
        assert_eq!(readiness.prefill.required_workers(), 7);
        assert_eq!(readiness.decode.expected_workers, Some(4));
        assert_eq!(readiness.decode.min_healthy_percent, Some(75));
        assert_eq!(readiness.decode.required_workers(), 3);
    }

    /// An expected size alone preserves the legacy one-worker minimum.
    #[test]
    fn pd_readiness_expected_count_does_not_enable_a_percentage_gate() {
        let config = cli_args_from(&["--pd-disaggregation", "--prefill-expected-workers", "8"])
            .to_router_config(vec![], vec![])
            .unwrap();

        let readiness = config.pd_readiness.unwrap();
        assert_eq!(readiness.prefill.min_healthy_percent, None);
        assert_eq!(readiness.prefill.required_workers(), 1);
        assert_eq!(readiness.decode.required_workers(), 1);
    }

    /// An absolute floor remains effective when the percentage asks for fewer workers.
    #[test]
    fn pd_readiness_uses_the_larger_absolute_and_percentage_gate() {
        let config = cli_args_from(&[
            "--pd-disaggregation",
            "--prefill-expected-workers",
            "4",
            "--prefill-min-ready-workers",
            "3",
            "--prefill-min-ready-percent",
            "50",
        ])
        .to_router_config(vec![], vec![])
        .unwrap();

        let readiness = config.pd_readiness.unwrap();
        assert_eq!(readiness.prefill.required_workers(), 3);
    }

    /// A percentage without a stable denominator is rejected at startup.
    #[test]
    fn pd_readiness_percentage_requires_expected_count() {
        let result = cli_args_from(&["--pd-disaggregation", "--prefill-min-ready-percent", "80"])
            .to_router_config(vec![], vec![]);
        assert!(matches!(result, Err(ConfigError::MissingRequired { .. })));
    }

    /// Role thresholds cannot silently do nothing in regular routing mode.
    #[test]
    fn pd_readiness_flags_are_rejected_outside_disaggregated_mode() {
        let result =
            cli_args_from(&["--prefill-min-ready-workers", "2"]).to_router_config(vec![], vec![]);
        assert!(matches!(
            result,
            Err(ConfigError::IncompatibleConfig { .. })
        ));
    }

    /// `--prefill` / `--encode` take an optional trailing bootstrap port (a
    /// number or `none`, any case); one token rule parses the pairs and
    /// strips them from the line clap parses, so a following flag or url is
    /// kept, and a flag without a url is left for clap to refuse.
    #[test]
    fn url_port_flags_are_split_from_argv_by_one_token_rule() {
        let args: Vec<String> = [
            "smg",
            "--pd-disaggregation",
            "--prefill",
            "http://p1:1",
            "9001",
            "--prefill",
            "http://p2:2",
            "NONE",
            "--encode",
            "http://e1:3",
            "--prefill",
            "http://p3:4",
            "--decode",
            "http://d1:5",
            "--encode",
            "http://e2:6",
            "--prefill",
        ]
        .iter()
        .map(|s| (*s).to_string())
        .collect();
        let line = CommandLine::split(&args);
        assert_eq!(
            line.prefill_urls,
            vec![
                ("http://p1:1".to_string(), Some(9001)),
                ("http://p2:2".to_string(), None),
                ("http://p3:4".to_string(), None),
            ]
        );
        assert_eq!(
            line.encode_urls,
            vec![
                ("http://e1:3".to_string(), None),
                ("http://e2:6".to_string(), None),
            ]
        );
        assert_eq!(
            line.clap_args,
            [
                "smg",
                "--pd-disaggregation",
                "--decode",
                "http://d1:5",
                "--prefill"
            ]
        );
    }

    /// The banner names the worker nodes of the two disaggregated modes with
    /// each address masked: a userinfo whole, a query cut, and an address the
    /// parser refuses as its marker. An address with none of them reads as it
    /// was given, so the lines of a fleet with no credential keep their
    /// bytes. A mode with no node list prints no node line.
    #[test]
    fn the_banners_node_lines_mask_every_address() {
        let node = |url: &str, port: Option<u16>| (url.to_string(), port);
        let plain = cli_args_from(&["--pd-disaggregation", "--decode", "http://d1:5/"]);
        assert_eq!(
            plain.node_lines(
                &[node("http://p1:1", Some(9001)), node("http://p2:2/", None)],
                &[]
            ),
            [
                r#"Prefill nodes: [("http://p1:1", Some(9001)), ("http://p2:2/", None)]"#,
                r#"Decode nodes: ["http://d1:5/"]"#,
            ]
        );
        assert!(plain.node_lines(&[], &[]).is_empty());

        let prefill = [
            node("http://user:s3cret@10.0.0.7:9", Some(9001)),
            node("http://p2:2/v1?token=s3cret", None),
        ];
        let decode = [
            "--decode",
            "http://user:s3cret@10.0.0.7:10",
            "--decode",
            "http://user:s3cret@10.0.0.7:port",
        ];
        let pd = cli_args_from(&[&["--pd-disaggregation"], &decode[..]].concat());
        assert_eq!(
            pd.node_lines(&prefill, &[]),
            [
                r#"Prefill nodes: [("http://***@10.0.0.7:9", Some(9001)), ("http://p2:2/v1", None)]"#,
                r#"Decode nodes: ["http://***@10.0.0.7:10", "<unparsable address>"]"#,
            ]
        );
        let epd = cli_args_from(&[&["--epd-disaggregation"], &decode[..]].concat());
        assert_eq!(
            epd.node_lines(&prefill, &[node("http://user:s3cret@10.0.0.7:8", None)]),
            [
                r#"Encode nodes: [("http://***@10.0.0.7:8", None)]"#,
                r#"Prefill nodes: [("http://***@10.0.0.7:9", Some(9001)), ("http://p2:2/v1", None)]"#,
                r#"Decode nodes: ["http://***@10.0.0.7:10", "<unparsable address>"]"#,
            ]
        );
        let regular = cli_args_from(&["--worker-urls", "http://user:s3cret@10.0.0.7:9"]);
        assert!(regular.node_lines(&prefill, &[]).is_empty());
    }

    /// A flag whose value has a required shape is refused by name when the
    /// shape is wrong, where it used to be dropped or passed on in silence;
    /// the well-formed spellings pass.
    #[test]
    fn malformed_flag_values_are_refused_by_name() {
        for (args, field) in [
            (
                vec!["--cors-allowed-origins", "http://[bad"],
                "cors_allowed_origins",
            ),
            (
                vec!["--cors-allowed-origins", "example.com"],
                "cors_allowed_origins",
            ),
            (
                vec!["--cors-allowed-origins", "https://example.com/"],
                "cors_allowed_origins",
            ),
            (
                vec!["--cors-allowed-origins", "https://Example.com"],
                "cors_allowed_origins",
            ),
            (
                vec!["--cors-allowed-origins", "https://example.com:443"],
                "cors_allowed_origins",
            ),
            (
                vec!["--cors-allowed-origins", "https://user@example.com"],
                "cors_allowed_origins",
            ),
            (
                vec!["--health-check-endpoint", "health"],
                "health_check.endpoint",
            ),
            (
                vec!["--prometheus-duration-buckets", "2", "1"],
                "prometheus_duration_buckets",
            ),
            (
                vec!["--prometheus-duration-buckets", "nan"],
                "prometheus_duration_buckets",
            ),
            (
                vec!["--prometheus-duration-buckets", "0"],
                "prometheus_duration_buckets",
            ),
            (
                vec!["--storage-context-headers", "noeq"],
                "storage_context_headers",
            ),
            (vec!["--selector", "app=engine", "tier"], "selector"),
            (vec!["--selector", "=engine"], "selector"),
            (vec!["--selector", "app=engine tier"], "selector"),
            (vec!["--selector", " "], "selector"),
            (vec!["--encode-selector", "noeq"], "encode_selector"),
            (vec!["--prefill-selector", "noeq"], "prefill_selector"),
            (vec!["--decode-selector", "noeq"], "decode_selector"),
            (vec!["--router-selector", "noeq"], "router_selector"),
            (
                vec!["--request-id-headers", "bad header"],
                "request_id_headers",
            ),
            (
                vec!["--cors-allowed-origins", "*", "https://example.com"],
                "cors_allowed_origins",
            ),
            (vec!["--api-key", ""], "api_key"),
            (vec!["--jwt-role-mapping", "noeq"], "jwt_role_mapping"),
            (vec!["--jwt-role-mapping", "ops=root"], "jwt_role_mapping"),
        ] {
            let err = cli_args_from(&args)
                .to_router_config(vec![], vec![])
                .expect_err(&args.join(" "));
            match err {
                ConfigError::InvalidValue { field: named, .. } => {
                    assert_eq!(named, field, "{}", args.join(" "));
                }
                other => panic!("{}: {other}", args.join(" ")),
            }
        }
        cli_args_from(&[
            "--cors-allowed-origins",
            "https://example.com:8443",
            "--health-check-endpoint",
            "/health",
            "--prometheus-duration-buckets",
            "0.1",
            "1",
            "--storage-context-headers",
            "x-tenant=tenant",
            "--selector",
            "app=engine",
            "tier=prod",
            "--prefill-selector",
            "app=engine role=prefill",
            "--router-selector",
            "role=router",
            "--request-id-headers",
            "x-request-id",
            "--api-key",
            "secret",
            "--jwt-role-mapping",
            "ops=admin",
        ])
        .to_router_config(vec![], vec![])
        .expect("well-formed values pass");
        cli_args_from(&["--cors-allowed-origins", "*"])
            .to_router_config(vec![], vec![])
            .expect("a lone '*' is the open policy");
    }

    /// The names `--backend` and `--discovery-provider` accept are the ones
    /// their values print, so a message that names a value spells it as the
    /// flag takes it.
    #[test]
    fn a_backend_and_a_discovery_provider_print_the_names_their_flags_accept() {
        let backends: Vec<String> = Backend::value_variants()
            .iter()
            .map(ToString::to_string)
            .collect();
        assert_eq!(
            backends,
            [
                "sglang",
                "vllm",
                "trtllm",
                "tokenspeed",
                "openai",
                "anthropic",
                "gemini"
            ]
        );
        let providers: Vec<String> = DiscoveryProvider::value_variants()
            .iter()
            .map(ToString::to_string)
            .collect();
        assert_eq!(providers, ["kubernetes", "file", "slurm", "consul"]);
    }

    /// A flag that only acts with a companion is named when the companion is
    /// absent, where it used to be ignored in silence; with the companion
    /// present nothing is named.
    #[test]
    fn flags_without_their_companion_are_named() {
        let prefill = [("http://127.0.0.1:1".to_string(), None)];
        let encode = [("http://127.0.0.1:3".to_string(), None)];
        let ignored = cli_args_from(&[
            "--decode",
            "http://127.0.0.1:2",
            "--decode-policy",
            "random",
            "--prefill-policy",
            "random",
            "--encode-policy",
            "random",
            "--selector",
            "a=b",
            "--priority-scheduler-config",
            "/dev/null",
            "--tenant-rate-limit-config",
            "/dev/null",
        ])
        .ignored_companions(&prefill, &encode);
        for flag in [
            "--prefill",
            "--decode",
            "--decode-policy",
            "--prefill-policy",
            "--encode",
            "--encode-policy",
            "--selector",
            "--priority-scheduler-config",
            "--tenant-rate-limit-config",
        ] {
            assert!(
                ignored.iter().any(|m| m.starts_with(flag)),
                "{flag} is named in {ignored:?}"
            );
        }
        let both = cli_args_from(&[
            "--worker-urls",
            "http://127.0.0.1:1",
            "--service-discovery",
            "--selector",
            "a=b",
        ])
        .ignored_companions(&[], &[]);
        assert!(
            both.iter()
                .any(|m| m.contains("--worker-urls") && m.contains("--service-discovery")),
            "{both:?}"
        );
        // Another provider ignores the selectors too, and the worker-urls
        // note names the provider that was given.
        let under_file = cli_args_from(&[
            "--discovery-provider",
            "file",
            "--selector",
            "a=b",
            "--worker-urls",
            "http://127.0.0.1:1",
        ])
        .ignored_companions(&[], &[]);
        assert!(
            under_file
                .iter()
                .any(|m| m.starts_with("--selector") && m.contains("--discovery-provider file")),
            "{under_file:?}"
        );
        assert!(
            under_file.iter().any(|m| m.starts_with("--worker-urls")
                && m.contains("--discovery-provider file")
                && !m.contains("--service-discovery")),
            "{under_file:?}"
        );
        let under_kubernetes =
            cli_args_from(&["--discovery-provider", "kubernetes", "--selector", "a=b"])
                .ignored_companions(&[], &[]);
        assert!(under_kubernetes.is_empty(), "{under_kubernetes:?}");
        let epd = cli_args_from(&["--epd-disaggregation", "--encode-policy", "random"])
            .ignored_companions(&[], &encode);
        assert!(epd.is_empty(), "{epd:?}");
        let paired = cli_args_from(&[
            "--pd-disaggregation",
            "--decode",
            "http://127.0.0.1:2",
            "--decode-policy",
            "random",
            "--service-discovery",
            "--selector",
            "a=b",
            "--priority-scheduler-enabled",
            "--priority-scheduler-config",
            "/dev/null",
            "--tenant-rate-limit-enabled",
            "--tenant-rate-limit-config",
            "/dev/null",
        ])
        .ignored_companions(&prefill, &[]);
        assert!(paired.is_empty(), "{paired:?}");
    }

    /// The scheduler's file with the scheduler off. With Grand Central off
    /// the launcher's note reads as it always read, word for word, with
    /// the option written out or left at its default. With Grand Central
    /// on the note is not said: the spec built from the flags takes the
    /// file's classes as its tenants' caps there.
    #[test]
    fn the_schedulers_file_is_named_ignored_with_grand_central_off_alone() {
        let file = ["--priority-scheduler-config", "/dev/null"];
        let noted = |option: &[&str]| {
            let flags = [option, &file].concat();
            cli_args_from(&flags).ignored_companions(&[], &[])
        };
        let note = "--priority-scheduler-config is ignored without --priority-scheduler-enabled";
        assert_eq!(noted(&[]), [note]);
        assert_eq!(noted(&["--grand-central", "off"]), [note]);
        assert_eq!(noted(&["--grand-central", "on"]), [""; 0]);
    }

    /// The arguments of `smg launch ...`, the form a deployment uses.
    fn launch_args_from(args: &[&str]) -> CliArgs {
        let argv: Vec<String> = ["smg", "launch"]
            .into_iter()
            .map(str::to_string)
            .chain(args.iter().map(|s| (*s).to_string()))
            .collect();
        Cli::parse_from(argv).launch_args().unwrap()
    }

    /// A flag whose documented domain has a negative sentinel takes it in the
    /// space-separated spelling as in the `=` one, with and without the
    /// `launch` subcommand, and a flag without such a domain refuses the
    /// value by name instead of reporting an unexpected argument.
    #[test]
    fn negative_sentinels_parse_in_both_spellings() {
        let spaced = [
            "--max-concurrent-requests",
            "-1",
            "--prefill-max-inflight-requests-per-worker",
            "-1",
            "--redis-retention-days",
            "-1",
            "--rate-limit-tokens-per-second",
            "-1",
        ];
        // `parse_from` exits the process on a refusal: the sentinels are
        // tried first, so a refusal reads as the parser's message.
        for argv in [vec!["smg"], vec!["smg", "launch"]] {
            let argv: Vec<&str> = argv.into_iter().chain(spaced).collect();
            if let Err(e) = Cli::try_parse_from(argv.iter().copied()) {
                panic!("the sentinels are refused: {e}");
            }
        }
        for args in [cli_args_from(&spaced), launch_args_from(&spaced)] {
            assert_eq!(args.serving.max_concurrent_requests, -1);
            assert_eq!(args.workers.prefill_max_inflight_requests_per_worker, -1);
            assert_eq!(args.integrations.redis_retention_days, Some(-1));
            // Refused later by the validator, by name, as a negative rate.
            assert_eq!(args.serving.rate_limit_tokens_per_second, Some(-1));
        }
        assert_eq!(
            launch_args_from(&["--max-concurrent-requests=-1"])
                .serving
                .max_concurrent_requests,
            -1
        );
        for flag in ["--oracle-pool-min", "--oracle-pool-max"] {
            for argv in [vec!["smg", flag, "-1"], vec!["smg", "launch", flag, "-1"]] {
                let err = Cli::try_parse_from(argv).expect_err("an unsigned pool size refuses -1");
                let text = err.to_string();
                assert!(
                    text.contains(flag) && !text.contains("unexpected argument"),
                    "the refusal names the flag: {text}"
                );
            }
        }
    }

    /// The bound on a history store call is five seconds unless the flag of
    /// the backend sets it; zero is refused with the backend's other checks.
    #[test]
    fn store_call_bounds_default_to_five_seconds_and_follow_their_flags() {
        let stores = [
            "--postgres-db-url",
            "postgres://u:p@h:5432/d",
            "--redis-url",
            "redis://h:6379",
            "--oracle-dsn",
            "tcps://h:1522/s",
            "--oracle-user",
            "u",
            "--oracle-password",
            "p",
        ];
        let args = cli_args_from(&stores);
        assert_eq!(args.build_postgres_config(None).unwrap().op_timeout_secs, 5);
        assert_eq!(args.build_redis_config(None).unwrap().op_timeout_secs, 5);
        assert_eq!(args.build_oracle_config(None).unwrap().op_timeout_secs, 5);

        let mut argv = stores.to_vec();
        argv.extend([
            "--postgres-op-timeout-secs",
            "12",
            "--redis-op-timeout-secs",
            "3",
            "--oracle-op-timeout-secs",
            "7",
        ]);
        let args = cli_args_from(&argv);
        assert_eq!(
            args.build_postgres_config(None).unwrap().op_timeout_secs,
            12
        );
        assert_eq!(args.build_redis_config(None).unwrap().op_timeout_secs, 3);
        assert_eq!(args.build_oracle_config(None).unwrap().op_timeout_secs, 7);

        let mut argv = stores.to_vec();
        argv.extend([
            "--postgres-op-timeout-secs",
            "0",
            "--redis-op-timeout-secs",
            "0",
            "--oracle-op-timeout-secs",
            "0",
        ]);
        let args = cli_args_from(&argv);
        let err = args.build_postgres_config(None).unwrap_err().to_string();
        assert!(err.contains("op_timeout_secs"), "{err}");
        let err = args.build_redis_config(None).unwrap_err().to_string();
        assert!(err.contains("op_timeout_secs"), "{err}");
        let err = args.build_oracle_config(None).unwrap_err().to_string();
        assert!(err.contains("op_timeout_secs"), "{err}");
    }

    /// `-1` is the one spelling of persistent Redis records on the command
    /// line; 0 and any other negative value are refused by name.
    #[test]
    fn a_redis_retention_other_than_minus_one_below_one_is_refused() {
        let persistent =
            cli_args_from(&["--redis-url", "redis://h:6379", "--redis-retention-days=-1"]);
        assert_eq!(
            persistent.build_redis_config(None).unwrap().retention_days,
            None
        );
        for value in ["-2", "0"] {
            let flag = format!("--redis-retention-days={value}");
            let args = cli_args_from(&["--redis-url", "redis://h:6379", flag.as_str()]);
            match args.build_redis_config(None) {
                Err(ConfigError::InvalidValue {
                    field,
                    value: shown,
                    reason,
                }) => {
                    assert_eq!(field, "redis_retention_days");
                    assert_eq!(shown, value);
                    assert!(reason.contains("-1 keeps records persistent"), "{reason}");
                }
                other => panic!("expected {value} refused by name, got {other:?}"),
            }
        }
    }

    /// Every `--mesh-peer-urls` entry is a join peer, in the order given; an
    /// entry that is no socket address is refused by name, whatever its
    /// position.
    #[test]
    fn every_mesh_peer_url_is_a_join_peer_and_a_bad_one_is_refused_by_name() {
        let mesh = cli_args_from(&[
            "--enable-mesh",
            "--mesh-host",
            "127.0.0.1",
            "--mesh-peer-urls",
            "10.0.0.2:39527",
            "10.0.0.3:39527",
        ])
        .build_mesh_server_config()
        .expect("a valid mesh configuration")
        .expect("the mesh is on");
        let expected: Vec<std::net::SocketAddr> = vec![
            "10.0.0.2:39527".parse().unwrap(),
            "10.0.0.3:39527".parse().unwrap(),
        ];
        assert_eq!(mesh.init_peers, expected, "every entry, in order");

        let err = cli_args_from(&[
            "--enable-mesh",
            "--mesh-host",
            "127.0.0.1",
            "--mesh-peer-urls",
            "10.0.0.2:39527",
            "not-an-address",
        ])
        .build_mesh_server_config()
        .err()
        .expect("a second entry that is no socket address must be refused");
        let text = err.to_string();
        assert!(
            text.contains("mesh_peer_urls") && text.contains("not-an-address"),
            "the refusal names the field and the value: {text}"
        );
    }

    /// The peer URLs may stand as separate values or as one comma-separated
    /// list; both read as the same join peers, in the order given.
    #[test]
    fn mesh_peer_urls_parse_the_same_comma_separated_and_as_separate_values() {
        let init_peers = |peer_args: &[&str]| {
            let mut args = vec![
                "--enable-mesh",
                "--mesh-host",
                "127.0.0.1",
                "--mesh-peer-urls",
            ];
            args.extend_from_slice(peer_args);
            cli_args_from(&args)
                .build_mesh_server_config()
                .expect("a valid mesh configuration")
                .expect("the mesh is on")
                .init_peers
        };
        let expected: Vec<std::net::SocketAddr> = vec![
            "10.0.0.2:39527".parse().unwrap(),
            "10.0.0.3:39527".parse().unwrap(),
        ];
        assert_eq!(
            init_peers(&["10.0.0.2:39527", "10.0.0.3:39527"]),
            expected,
            "separate values, in order"
        );
        assert_eq!(
            init_peers(&["10.0.0.2:39527,10.0.0.3:39527"]),
            expected,
            "one comma-separated list reads as the same join peers"
        );
    }

    /// Mesh bind and advertise hosts go through the shared bind-host rule, so
    /// IPv6 works with or without brackets, as it does for `--host`.
    #[test]
    fn mesh_hosts_accept_both_ipv6_spellings() {
        for (host, advertise, expected_bind, expected_advertise) in [
            ("::", "::1", "[::]:39527", "[::1]:39527"),
            ("[::]", "[::1]", "[::]:39527", "[::1]:39527"),
            ("0.0.0.0", "127.0.0.1", "0.0.0.0:39527", "127.0.0.1:39527"),
        ] {
            let mesh = cli_args_from(&[
                "--enable-mesh",
                "--mesh-host",
                host,
                "--mesh-advertise-host",
                advertise,
            ])
            .build_mesh_server_config()
            .unwrap()
            .unwrap();
            assert_eq!(mesh.bind_addr.to_string(), expected_bind, "host {host}");
            assert_eq!(
                mesh.advertise_addr.to_string(),
                expected_advertise,
                "advertise {advertise}"
            );
        }
        let err = cli_args_from(&["--enable-mesh", "--mesh-host", "mesh-host"])
            .build_mesh_server_config()
            .err()
            .expect("a mesh host that is not an IP literal must be rejected");
        assert!(
            err.to_string().contains("invalid bind host 'mesh-host'"),
            "got: {err}"
        );
    }

    /// Three non-empty files for a set of TLS flags (the worker flags' files are
    /// read into the config and must not be empty; nothing parses the PEM).
    fn tls_files(kind: &str, names: [&str; 3], tag: &str) -> [String; 3] {
        let dir = std::env::temp_dir().join(format!("smg-{kind}-tls-{}-{tag}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        names.map(|name| {
            let path = dir.join(name);
            std::fs::write(&path, b"test").unwrap();
            path.to_string_lossy().into_owned()
        })
    }

    /// Three files for the mesh TLS flags.
    fn mesh_tls_files(tag: &str) -> [String; 3] {
        tls_files("mesh", ["ca.pem", "node.pem", "node-key.pem"], tag)
    }

    /// `--bucket-adjust-interval-secs` reaches the bucket policy, which only
    /// the Python launcher could set until now; without the flag the interval
    /// stays at 5 s, zero is refused by the validator, a negative by the parser.
    #[test]
    fn bucket_adjust_interval_flag_reaches_the_bucket_policy() {
        let interval = |args: &[&str]| match cli_args_from(args)
            .to_router_config(vec![], vec![])
            .unwrap()
            .policy
        {
            PolicyConfig::Bucket {
                bucket_adjust_interval_secs,
                ..
            } => bucket_adjust_interval_secs,
            other => panic!("expected the bucket policy, got {other:?}"),
        };
        assert_eq!(interval(&["--policy", "bucket"]), 5);
        assert_eq!(
            interval(&["--policy", "bucket", "--bucket-adjust-interval-secs", "9"]),
            9
        );

        let err = cli_args_from(&["--policy", "bucket", "--bucket-adjust-interval-secs", "0"])
            .to_router_config(vec![], vec![])
            .expect_err("a zero interval is refused");
        assert!(
            err.to_string().contains("bucket_adjust_interval_secs"),
            "{err}"
        );
        assert!(Cli::try_parse_from(["smg", "--bucket-adjust-interval-secs", "-1"]).is_err());
    }

    /// Three files for the worker mTLS flags.
    fn worker_tls_files(tag: &str) -> [String; 3] {
        tls_files("worker", ["ca.pem", "client.pem", "client-key.pem"], tag)
    }

    /// The worker mTLS flags reach the config as the launcher's options of the
    /// same names do: the certificate and key are read into the client
    /// identity, every CA path into the trust list (several per flag, the
    /// flag repeats), and a certificate without its key is refused.
    #[test]
    fn worker_mtls_flags_reach_the_config() {
        let [ca, cert, key] = worker_tls_files("all");
        let [second_ca, _, _] = worker_tls_files("second");
        let args = cli_args_from(&[
            "--client-cert-path",
            &cert,
            "--client-key-path",
            &key,
            "--ca-cert-paths",
            &ca,
            &second_ca,
            "--ca-cert-paths",
            &ca,
        ]);
        assert_eq!(args.integrations.ca_cert_paths, [ca.clone(), second_ca, ca]);
        let config = args.to_router_config(vec![], vec![]).unwrap();
        assert!(
            config.client_identity.is_some(),
            "certificate and key form the identity"
        );
        assert_eq!(config.client_key_path(), Some(key.as_str()));
        assert_eq!(config.ca_certificates.len(), 3);

        let err = cli_args_from(&["--client-cert-path", &cert])
            .to_router_config(vec![], vec![])
            .expect_err("a certificate without its key is refused");
        assert!(err.to_string().contains("--client-key-path"), "{err}");

        let plain = cli_args_from(&[]).to_router_config(vec![], vec![]).unwrap();
        assert!(
            plain.client_identity.is_none(),
            "no flags, no client identity"
        );
        assert!(plain.ca_certificates.is_empty(), "no flags, no CA list");
    }

    /// The rules of `grpcs://` workers reach the config beside the three
    /// worker TLS files, and with all of them a `grpcs://` worker passes the
    /// start-up validation. Without a name there is no dial, and a rule
    /// without what it stands on is refused by the names of what is missing.
    #[test]
    fn worker_peer_rule_flags_reach_the_config() {
        let [ca, cert, key] = worker_tls_files("peer-rules");
        let [deny, allow, _] = tls_files("worker", ["deny.txt", "allow.txt", "-"], "peer-rules");
        let files = [
            "--client-cert-path",
            &cert,
            "--client-key-path",
            &key,
            "--ca-cert-paths",
            &ca,
        ];
        let with = |more: &[&str]| cli_args_from(&[&files[..], more].concat());

        let args = with(&[
            "--worker-peer-names",
            "spiffe://example/engine/{model}",
            "spiffe://example/encoder",
            "--worker-deny-list-path",
            &deny,
            "--worker-allow-list-path",
            &allow,
            "--worker-urls",
            "grpcs://worker:50051",
        ]);
        let config = args.to_router_config(vec![], vec![]).unwrap();
        let dial = config.worker_peer_tls().expect("every part of the dial");
        assert_eq!(
            dial.names,
            [
                "spiffe://example/engine/{model}",
                "spiffe://example/encoder"
            ]
        );
        assert_eq!(dial.files.cert_chain.to_str(), Some(cert.as_str()));
        assert_eq!(dial.files.private_key.to_str(), Some(key.as_str()));
        assert_eq!(dial.files.roots.len(), 1);
        assert_eq!(dial.files.roots[0].to_str(), Some(ca.as_str()));
        assert_eq!(
            dial.files
                .deny_list
                .as_deref()
                .and_then(|path| path.to_str()),
            Some(deny.as_str())
        );
        assert_eq!(
            dial.files
                .allow_list
                .as_deref()
                .and_then(|path| path.to_str()),
            Some(allow.as_str())
        );

        // The three files alone are the HTTP workers' mTLS, as before.
        let plain = with(&[]).to_router_config(vec![], vec![]).unwrap();
        assert!(plain.worker_peer_tls().is_none());
        let err = with(&["--worker-urls", "grpcs://worker:50051"])
            .to_router_config(vec![], vec![])
            .expect_err("a grpcs:// worker without a name to hold it to");
        assert!(err.to_string().contains("--worker-peer-names"), "{err}");

        for (given, missing) in [
            (
                vec!["--worker-peer-names", "spiffe://example/engine/*"],
                "--client-cert-path, --client-key-path, --ca-cert-paths",
            ),
            (
                [&files[..], &["--worker-deny-list-path", &deny]].concat(),
                "also need --worker-peer-names",
            ),
            (
                [
                    &files[..4],
                    &["--worker-peer-names", "spiffe://example/router"],
                ]
                .concat(),
                "also need --ca-cert-paths",
            ),
        ] {
            let err = cli_args_from(&given)
                .to_router_config(vec![], vec![])
                .expect_err("a rule without what it stands on");
            assert!(err.to_string().contains(missing), "{given:?}: {err}");
        }

        let err = with(&["--worker-peer-names", "spiffe://example/*/engine"])
            .to_router_config(vec![], vec![])
            .expect_err("a name that is no rule");
        assert!(err.to_string().contains("worker_peer_names"), "{err}");
    }

    /// A peer-names flag with no name is refused where the line is read.
    /// It would set no rule, and the listener or the worker dial would run
    /// without the name check its flag asks for.
    #[test]
    fn a_peer_names_flag_with_no_name_is_refused() {
        use clap::error::ErrorKind;

        for flag in ["--tls-client-peer-names", "--worker-peer-names"] {
            for line in [vec!["smg", flag], vec!["smg", flag, "--port", "31000"]] {
                let refusal = Cli::try_parse_from(&line).expect_err("a flag with no name");
                assert_eq!(
                    refusal.kind(),
                    ErrorKind::InvalidValue,
                    "{line:?}: {refusal}"
                );
            }
            let named = Cli::try_parse_from(["smg", flag, "spiffe://example/a", "spiffe://b/*"]);
            assert!(named.is_ok(), "{flag}: {:?}", named.err());
        }
    }

    /// The rules of the HTTPS listener's clients reach the config beside
    /// the listener's three TLS files, and a rule without what it stands on
    /// is refused by the names of what is missing.
    #[test]
    fn listener_peer_rule_flags_reach_the_config() {
        let [ca, cert, key] = tls_files(
            "listener",
            ["ca.pem", "server.pem", "server-key.pem"],
            "peer-rules",
        );
        let [deny, allow, _] = tls_files("listener", ["deny.txt", "allow.txt", "-"], "peer-rules");
        let files = [
            "--tls-cert-path",
            &cert,
            "--tls-key-path",
            &key,
            "--tls-client-ca-paths",
            &ca,
        ];
        let with = |more: &[&str]| cli_args_from(&[&files[..], more].concat());

        let config = with(&[
            "--tls-client-peer-names",
            "spiffe://example/gateway",
            "--tls-client-deny-list-path",
            &deny,
            "--tls-client-allow-list-path",
            &allow,
        ])
        .to_router_config(vec![], vec![])
        .unwrap();
        let listener = config.listener_peer_tls().expect("every part of the rules");
        assert_eq!(listener.names, ["spiffe://example/gateway"]);
        assert_eq!(listener.files.cert_chain.to_str(), Some(cert.as_str()));
        assert_eq!(listener.files.private_key.to_str(), Some(key.as_str()));
        assert_eq!(listener.files.roots.len(), 1);
        assert_eq!(listener.files.roots[0].to_str(), Some(ca.as_str()));
        assert_eq!(
            listener
                .files
                .deny_list
                .as_deref()
                .and_then(|path| path.to_str()),
            Some(deny.as_str())
        );
        assert_eq!(
            listener
                .files
                .allow_list
                .as_deref()
                .and_then(|path| path.to_str()),
            Some(allow.as_str())
        );

        // The three files alone are the listener's mTLS as before.
        let plain = with(&[]).to_router_config(vec![], vec![]).unwrap();
        assert!(plain.listener_peer_tls().is_none());

        for (given, missing) in [
            (
                vec!["--tls-client-peer-names", "spiffe://example/gateway"],
                "also need --tls-cert-path, --tls-key-path, --tls-client-ca-paths",
            ),
            (
                [&files[..], &["--tls-client-allow-list-path", &allow]].concat(),
                "also need --tls-client-peer-names",
            ),
            (
                [
                    &files[..4],
                    &["--tls-client-peer-names", "spiffe://example/gateway"],
                ]
                .concat(),
                "also need --tls-client-ca-paths",
            ),
            (
                [
                    &files[..],
                    &[
                        "--tls-client-peer-names",
                        "spiffe://example/gateway",
                        "--tls-client-auth",
                        "optional",
                    ],
                ]
                .concat(),
                "--tls-client-auth optional cannot be set with --tls-client-peer-names",
            ),
        ] {
            let err = cli_args_from(&given)
                .to_router_config(vec![], vec![])
                .expect_err("a rule without what it stands on");
            assert!(err.to_string().contains(missing), "{given:?}: {err}");
        }

        let err = with(&["--tls-client-peer-names", "spiffe://example/*/gateway"])
            .to_router_config(vec![], vec![])
            .expect_err("a name that is no rule");
        assert!(err.to_string().contains("tls_client_peer_names"), "{err}");
    }

    #[test]
    fn server_tls_client_auth_flags_parse_and_validate() {
        let dir = tempfile::tempdir().expect("temp dir");
        let cert = dir.path().join("server.crt");
        let key = dir.path().join("server.key");
        let ca1 = dir.path().join("ca1.pem");
        let ca2 = dir.path().join("ca2.pem");
        std::fs::write(&cert, b"cert-pem").expect("write cert");
        std::fs::write(&key, b"key-pem").expect("write key");
        std::fs::write(&ca1, b"ca1-pem").expect("write ca1");
        std::fs::write(&ca2, b"ca2-pem").expect("write ca2");
        let cert_s = cert.to_str().expect("utf8");
        let key_s = key.to_str().expect("utf8");
        let ca1_s = ca1.to_str().expect("utf8");
        let ca2_s = ca2.to_str().expect("utf8");

        // Repeatable --tls-client-ca-paths defaults to required client auth
        let cfg = cli_args_from(&[
            "--tls-cert-path",
            cert_s,
            "--tls-key-path",
            key_s,
            "--tls-client-ca-paths",
            ca1_s,
            "--tls-client-ca-paths",
            ca2_s,
        ])
        .to_router_config(vec![], vec![])
        .expect("repeatable client CA paths build");
        assert_eq!(cfg.server_client_ca_certs().len(), 2);
        assert_eq!(cfg.server_client_ca_paths(), &[ca1_s, ca2_s]);
        assert_eq!(
            cfg.effective_server_client_auth(),
            Some(crate::config::TlsClientAuthMode::Required)
        );

        // Explicit --tls-client-auth optional
        let opt_cfg = cli_args_from(&[
            "--tls-cert-path",
            cert_s,
            "--tls-key-path",
            key_s,
            "--tls-client-ca-paths",
            ca1_s,
            "--tls-client-auth",
            "optional",
        ])
        .to_router_config(vec![], vec![])
        .expect("optional client auth builds");
        assert_eq!(
            opt_cfg.effective_server_client_auth(),
            Some(crate::config::TlsClientAuthMode::Optional)
        );

        // --tls-client-ca-paths without server cert/key is refused
        let err = cli_args_from(&["--tls-client-ca-paths", ca1_s])
            .to_router_config(vec![], vec![])
            .expect_err("client CAs without server TLS refused");
        assert!(err.to_string().contains("--tls-cert-path"), "{err}");

        // --tls-client-auth without --tls-client-ca-paths is refused
        let err = cli_args_from(&[
            "--tls-cert-path",
            cert_s,
            "--tls-key-path",
            key_s,
            "--tls-client-auth",
            "required",
        ])
        .to_router_config(vec![], vec![])
        .expect_err("client auth without CAs refused");
        assert!(err.to_string().contains("--tls-client-ca-paths"), "{err}");

        // Invalid --tls-client-auth value is rejected by clap
        assert!(CliArgs::try_parse_from(["smg", "--tls-client-auth", "invalid"]).is_err());
    }

    #[test]
    fn mesh_tls_flags_configure_mtls_with_client_certificates_required() {
        let [ca, cert, key] = mesh_tls_files("all");
        let mesh = cli_args_from(&[
            "--enable-mesh",
            "--mesh-host",
            "127.0.0.1",
            "--mesh-tls-ca-cert",
            &ca,
            "--mesh-tls-cert",
            &cert,
            "--mesh-tls-key",
            &key,
        ])
        .build_mesh_server_config()
        .unwrap()
        .unwrap();

        let mtls = mesh.mtls_config.expect("the three flags configure mTLS");
        assert_eq!(mtls.ca_cert_path.to_string_lossy(), ca);
        assert_eq!(mtls.server_cert_path.to_string_lossy(), cert);
        assert_eq!(mtls.server_key_path.to_string_lossy(), key);
        assert!(mtls.require_client_cert, "peers must present a certificate");

        let plain = cli_args_from(&["--enable-mesh", "--mesh-host", "127.0.0.1"])
            .build_mesh_server_config()
            .unwrap()
            .unwrap();
        assert!(plain.mtls_config.is_none(), "no flags, no mTLS");
    }

    #[test]
    fn the_mesh_tls_flags_come_together() {
        let [ca, cert, _key] = mesh_tls_files("partial");
        for partial in [
            vec!["--mesh-tls-cert", cert.as_str()],
            vec![
                "--mesh-tls-ca-cert",
                ca.as_str(),
                "--mesh-tls-cert",
                cert.as_str(),
            ],
        ] {
            let argv: Vec<&str> = ["smg", "--enable-mesh", "--mesh-host", "127.0.0.1"]
                .into_iter()
                .chain(partial.iter().copied())
                .collect();
            let err = Cli::try_parse_from(argv).expect_err("a partial set is rejected");
            assert!(
                err.to_string().contains("--mesh-tls-"),
                "the error names the missing flag: {err}"
            );
        }
    }

    #[test]
    fn a_missing_mesh_tls_file_is_a_configuration_error() {
        let [ca, cert, _key] = mesh_tls_files("missing");
        let err = cli_args_from(&[
            "--enable-mesh",
            "--mesh-host",
            "127.0.0.1",
            "--mesh-tls-ca-cert",
            &ca,
            "--mesh-tls-cert",
            &cert,
            "--mesh-tls-key",
            "/nonexistent/node-key.pem",
        ])
        .build_mesh_server_config()
        .err()
        .expect("an unreadable key file is rejected at start-up");
        assert!(
            err.to_string().contains("mesh_tls_key"),
            "the error names the flag: {err}"
        );
    }

    /// With no `--prometheus-host`, the metrics listener follows the serving
    /// listener's address family, so an IPv6-bound gateway is scraped over
    /// IPv6 too; an explicit value is kept as written.
    #[test]
    fn metrics_host_defaults_to_the_serving_family() {
        for (args, expected) in [
            (vec!["--host", "[::]"], "::"),
            (vec!["--host", "::"], "::"),
            (vec!["--host", "[fd00::1]"], "::"),
            (vec![], "0.0.0.0"),
            (vec!["--host", "127.0.0.1"], "0.0.0.0"),
            (
                vec!["--host", "[::]", "--prometheus-host", "127.0.0.1"],
                "127.0.0.1",
            ),
            (vec!["--host", "0.0.0.0", "--prometheus-host", "::"], "::"),
        ] {
            let cli = cli_args_from(&args);
            assert_eq!(cli.metrics_host(), expected, "args {args:?}");
            let router_config = cli.to_router_config(vec![], vec![]).unwrap();
            assert_eq!(
                router_config.metrics.unwrap().host,
                expected,
                "args {args:?}"
            );
        }
    }

    /// A malformed `--control-plane-api-keys` entry or an unknown role used to
    /// be dropped with a stderr line, which started the control plane open:
    /// every such entry is now a configuration error, a valid one still works.
    #[test]
    fn control_plane_api_key_entries_fail_closed() {
        for bad in [
            &["--control-plane-api-keys", "bad"][..],
            &["--control-plane-api-keys", "i:n:bogus:s3cr3t"][..],
            // the fields out of order: the role field is the credential
            &[
                "--control-plane-api-keys",
                "ops:Ops Key:sk-live-abc123:admin",
            ][..],
            &["--control-plane-api-keys", ""][..],
            &[
                "--control-plane-api-keys",
                "i:n:admin:s3cr3t",
                "--control-plane-api-keys",
                "bad",
            ][..],
        ] {
            let err = cli_args_from(bad)
                .build_control_plane_auth_config()
                .expect_err("a malformed control-plane key entry must refuse the start");
            let text = err.to_string();
            assert!(text.contains("control-plane-api-keys"), "{bad:?}: {text}");
            assert!(
                !text.contains("s3cr3t")
                    && !text.contains("sk-live-abc123")
                    && !text.contains("'bad'"),
                "the entry (it carries the credential) must not be echoed: {text}"
            );
        }
        let config = cli_args_from(&["--control-plane-api-keys", "i:n:admin:s3cr3t"])
            .build_control_plane_auth_config()
            .expect("a valid entry");
        assert!(config.is_enabled());
        assert_eq!(config.api_keys.len(), 1);
    }

    /// `--jwt-issuer` without `--jwt-audience` (and the reverse) used to
    /// disable JWT authentication silently; both halves are required together.
    #[test]
    fn jwt_issuer_and_audience_are_required_together() {
        assert!(cli_args_from(&["--jwt-issuer", "https://issuer.example"])
            .build_control_plane_auth_config()
            .is_err());
        assert!(cli_args_from(&["--jwt-audience", "aud"])
            .build_control_plane_auth_config()
            .is_err());
        let config = cli_args_from(&[
            "--jwt-issuer",
            "https://issuer.example",
            "--jwt-audience",
            "aud",
            "--jwt-jwks-uri",
            "https://issuer.example/jwks",
        ])
        .build_control_plane_auth_config()
        .expect("a complete JWT configuration");
        assert!(config.jwt.is_some());
        assert!(cli_args_from(&[])
            .build_control_plane_auth_config()
            .expect("no auth configured")
            .jwt
            .is_none());
    }

    /// A malformed `--jwt-role-mapping` entry used to be dropped with a stderr
    /// line; an empty map grants the gateway's admin role to any token whose
    /// roles claim says `admin`, so every such entry is a configuration error.
    #[test]
    fn jwt_role_mapping_entries_fail_closed() {
        let jwt = [
            "--jwt-issuer",
            "https://issuer.example",
            "--jwt-audience",
            "aud",
        ];
        for bad in ["admin:user", "gw-admins=root", "gw-admins"] {
            let args: Vec<&str> = jwt
                .iter()
                .copied()
                .chain(["--jwt-role-mapping", bad])
                .collect();
            let err = cli_args_from(&args)
                .build_control_plane_auth_config()
                .expect_err("a malformed role mapping must refuse the start");
            assert!(err.to_string().contains("jwt-role-mapping"), "{bad}: {err}");
        }
        let args: Vec<&str> = jwt
            .iter()
            .copied()
            .chain(["--jwt-role-mapping", "gw-admins=admin"])
            .collect();
        let config = cli_args_from(&args)
            .build_control_plane_auth_config()
            .expect("a valid role mapping");
        let jwt_config = config.jwt.expect("JWT configured");
        assert!(matches!(
            jwt_config.role_mapping.get("gw-admins"),
            Some(Role::Admin)
        ));
    }

    #[test]
    fn engine_counts_reach_the_config_and_reject_zero() {
        let flags = [
            "--engine-count",
            "--prefill-engine-count",
            "--decode-engine-count",
            "--encode-engine-count",
        ];
        let args = cli_args_from(&[flags[0], "2", flags[1], "3", flags[2], "4", flags[3], "5"]);
        let config = args.to_router_config(vec![], vec![]).unwrap();
        assert_eq!(
            [
                config.engine_count,
                config.prefill_engine_count,
                config.decode_engine_count,
                config.encode_engine_count
            ],
            [Some(2), Some(3), Some(4), Some(5)]
        );
        for flag in flags {
            for bad in ["0", "-1"] {
                assert!(
                    Cli::try_parse_from(["smg", flag, bad]).is_err(),
                    "{flag} {bad}"
                );
            }
        }
        let aliases = cli_args_from(&["--zmq-engine-count", "2", "--decode-zmq-engine-count", "4"]);
        assert_eq!(
            (
                aliases.routing.zmq_engine_count,
                aliases.routing.decode_zmq_engine_count
            ),
            (Some(2), Some(4))
        );
    }

    /// The deprecated `--kv-index`, `--kv-indexer-ttl-secs` and
    /// `--kv-indexer-max-entries` flags went with the positional indexer they
    /// configured: a launch line that still carries one is refused at parse
    /// time as an unknown argument, not accepted and ignored.
    #[test]
    fn removed_kv_index_flags_are_refused_at_parse_time() {
        for argv in [
            ["smg", "--kv-index", "chain"],
            ["smg", "--kv-indexer-ttl-secs", "600"],
            ["smg", "--kv-indexer-max-entries", "500000"],
        ] {
            let err = Cli::try_parse_from(argv).expect_err("a removed flag is refused");
            assert_eq!(
                err.kind(),
                clap::error::ErrorKind::UnknownArgument,
                "{}: {err}",
                argv[1]
            );
            assert!(
                err.to_string().contains(argv[1]),
                "the refusal names the flag: {err}"
            );
        }
    }

    /// The retry-buffer cap must flow through both conversion paths.
    #[test]
    fn max_buffered_request_bytes_flows_into_both_config_paths() {
        let defaults = cli_args_from(&[]).to_router_config(vec![], vec![]).unwrap();
        assert_eq!(defaults.max_buffered_request_bytes, 1_048_576);

        let cli = cli_args_from(&["--max-buffered-request-bytes", "4096"]);
        let router_config = cli.to_router_config(vec![], vec![]).unwrap();
        assert_eq!(router_config.max_buffered_request_bytes, 4096);
        let server_config = cli.to_server_config(router_config).unwrap();
        assert_eq!(server_config.router_config.max_buffered_request_bytes, 4096);

        let zeroed = cli_args_from(&["--max-buffered-request-bytes", "0"])
            .to_router_config(vec![], vec![])
            .unwrap();
        assert_eq!(zeroed.max_buffered_request_bytes, 0);
    }

    /// Job queue sizing must flow through both conversion paths: into
    /// `RouterConfig` and through the `RouterConfig` carried by
    /// `ServerConfig`, which is what constructs the queue at startup.
    #[test]
    fn job_queue_flags_flow_into_both_config_paths() {
        let cli = cli_args_from(&[
            "--job-queue-capacity",
            "20000",
            "--job-queue-concurrency",
            "500",
        ]);
        let router_config = cli.to_router_config(vec![], vec![]).unwrap();
        assert_eq!(router_config.job_queue_capacity, 20_000);
        assert_eq!(router_config.job_queue_concurrency, 500);

        let server_config = cli.to_server_config(router_config).unwrap();
        assert_eq!(server_config.router_config.job_queue_capacity, 20_000);
        assert_eq!(server_config.router_config.job_queue_concurrency, 500);

        let defaults = cli_args_from(&[]).to_router_config(vec![], vec![]).unwrap();
        assert_eq!(defaults.job_queue_capacity, 1000);
        assert_eq!(defaults.job_queue_concurrency, 200);
    }

    /// A zero-capacity channel panics at construction and a zero-permit
    /// dispatcher never dequeues; both bounds are enforced at parse time.
    #[test]
    fn job_queue_flags_reject_out_of_range_values() {
        for (flag, bad) in [
            ("--job-queue-capacity", "0"),
            ("--job-queue-capacity", "1000001"),
            ("--job-queue-concurrency", "0"),
            ("--job-queue-concurrency", "100001"),
        ] {
            let argv = ["smg", flag, bad];
            assert!(
                Cli::try_parse_from(argv).is_err(),
                "{flag} {bad} should be rejected"
            );
        }
    }

    /// The PD admission wait is a router-only setting and must flow into
    /// `RouterConfig`, where the dispatch path latches it at startup.
    #[test]
    fn pd_admission_wait_flag_flows_into_router_config() {
        let cli = cli_args_from(&["--pd-admission-wait-secs", "5", "--disable-pd-admission"]);
        let router_config = cli.to_router_config(vec![], vec![]).unwrap();
        assert_eq!(router_config.pd_admission_wait_secs, 5);
        let server_config = cli.to_server_config(router_config).unwrap();
        assert_eq!(server_config.router_config.pd_admission_wait_secs, 5);
        assert!(server_config.router_config.disable_pd_admission);

        let defaults = cli_args_from(&[]).to_router_config(vec![], vec![]).unwrap();
        assert_eq!(defaults.pd_admission_wait_secs, 30);
        assert!(!defaults.disable_pd_admission);
    }

    /// The streamed-body stall timeout is a router-only setting and must
    /// flow into `RouterConfig`.
    #[test]
    fn stream_stall_timeout_flag_flows_into_router_config() {
        let cli = cli_args_from(&["--stream-body-stall-timeout-secs", "120"]);
        let router_config = cli.to_router_config(vec![], vec![]).unwrap();
        assert_eq!(router_config.stream_body_stall_timeout_secs, 120);

        let defaults = cli_args_from(&[]).to_router_config(vec![], vec![]).unwrap();
        assert_eq!(defaults.stream_body_stall_timeout_secs, 300);
    }

    #[test]
    fn role_dp_awareness_flows_into_worker_registration() {
        use smg_worker::worker::WorkerType;

        for (flag, grouped) in [
            ("--prefill-dp-aware", WorkerType::Prefill),
            ("--decode-dp-aware", WorkerType::Decode),
            ("--encode-dp-aware", WorkerType::Encode),
        ] {
            let router = cli_args_from(&[flag, "false"])
                .to_router_config(vec![], vec![])
                .unwrap();
            let settings = router.registration_settings();
            for role in [
                WorkerType::Regular,
                WorkerType::Prefill,
                WorkerType::Decode,
                WorkerType::Encode,
            ] {
                assert_eq!(
                    settings.dp_aware_for(role),
                    role != grouped,
                    "{flag}, {role}"
                );
            }
        }
    }

    /// The connection-level timeouts of the HTTP edge are router settings
    /// and must flow into `RouterConfig`, with zero kept as "disabled".
    #[test]
    fn connection_timeout_flags_flow_into_router_config() {
        let cli = cli_args_from(&[
            "--header-read-timeout-secs",
            "5",
            "--idle-connection-timeout-secs",
            "0",
        ]);
        let router_config = cli.to_router_config(vec![], vec![]).unwrap();
        assert_eq!(router_config.header_read_timeout_secs, 5);
        assert_eq!(router_config.idle_connection_timeout_secs, 0);

        let defaults = cli_args_from(&[]).to_router_config(vec![], vec![]).unwrap();
        assert_eq!(defaults.header_read_timeout_secs, 30);
        assert_eq!(defaults.idle_connection_timeout_secs, 90);
    }

    /// The connection limit is a router setting and must flow into
    /// `RouterConfig`; without the flag there is no bound.
    #[test]
    fn max_connections_flag_flows_into_router_config() {
        let bounded = cli_args_from(&["--max-connections", "4096"])
            .to_router_config(vec![], vec![])
            .unwrap();
        assert_eq!(bounded.max_connections, 4096);

        let defaults = cli_args_from(&[]).to_router_config(vec![], vec![]).unwrap();
        assert_eq!(defaults.max_connections, 0);
    }

    #[test]
    fn responses_websocket_requires_the_cli_flag() {
        let config = |flags: &[&str]| {
            cli_args_from(flags)
                .to_router_config(vec![], vec![])
                .unwrap()
        };
        assert!(!config(&[]).enable_responses_websocket);
        assert!(config(&["--enable-responses-websocket"]).enable_responses_websocket);
    }

    /// `--admin-max-connections` is the admin listener's own bound and must
    /// flow into `RouterConfig`; without the flag there is no bound.
    #[test]
    fn admin_max_connections_flag_flows_into_router_config() {
        let bounded = cli_args_from(&["--admin-max-connections", "64", "--admin-port", "9001"])
            .to_router_config(vec![], vec![])
            .unwrap();
        assert_eq!(bounded.admin_max_connections, 64);

        let defaults = cli_args_from(&[]).to_router_config(vec![], vec![]).unwrap();
        assert_eq!(defaults.admin_max_connections, 0);
    }

    /// The SSE keep-alive interval is a router-only setting and must flow
    /// into `RouterConfig`; it is on by default.
    #[test]
    fn sse_keepalive_flag_flows_into_router_config() {
        let cli = cli_args_from(&["--sse-keepalive-secs", "40"]);
        let router_config = cli.to_router_config(vec![], vec![]).unwrap();
        assert_eq!(router_config.sse_keepalive_secs, 40);

        let off = cli_args_from(&["--sse-keepalive-secs", "0"]);
        assert_eq!(
            off.to_router_config(vec![], vec![])
                .unwrap()
                .sse_keepalive_secs,
            0
        );

        let defaults = cli_args_from(&[]).to_router_config(vec![], vec![]).unwrap();
        assert_eq!(defaults.sse_keepalive_secs, 15);
    }

    #[test]
    fn routing_key_flags_flow_into_router_config() {
        // The override enables with no other configuration; the sticky map
        // defaults to delegate while the manual policy default stays random.
        let cli = cli_args_from(&["--routing-key-override"]);
        let config = cli.to_router_config(vec![], vec![]).unwrap();
        let override_cfg = &config.routing_key_override;
        assert!(override_cfg.enabled);
        assert_eq!(override_cfg.assignment_mode, ManualAssignmentMode::Delegate);

        // An explicit --assignment-mode overrides the sticky-map default.
        let explicit = cli_args_from(&["--routing-key-override", "--assignment-mode", "min_load"])
            .to_router_config(vec![], vec![])
            .unwrap();
        assert_eq!(
            explicit.routing_key_override.assignment_mode,
            ManualAssignmentMode::MinLoad
        );

        let defaults = cli_args_from(&[]).to_router_config(vec![], vec![]).unwrap();
        assert!(!defaults.routing_key_override.enabled);
        assert_eq!(
            defaults.routing_key_override.headers,
            vec!["x-smg-routing-key".to_string()]
        );
    }

    #[test]
    fn routing_key_headers_flow_into_router_config() {
        // Space-separated list, order preserved; names normalize to lowercase.
        let config = cli_args_from(&[
            "--routing-key-headers",
            "X-Routing-Key",
            "x-smg-routing-key",
        ])
        .to_router_config(vec![], vec![])
        .unwrap();
        assert_eq!(
            config.routing_key_override.headers,
            vec!["x-routing-key".to_string(), "x-smg-routing-key".to_string()]
        );

        for bad in ["has space", "bad\u{7f}name", ""] {
            let argv = ["smg", "--routing-key-headers", bad];
            assert!(
                Cli::try_parse_from(argv).is_err(),
                "--routing-key-headers {bad:?} should be rejected"
            );
        }
    }

    #[test]
    fn grouped_dp_sticky_flag_flows_into_router_config() {
        // Off by default: no request is pinned to an engine of a grouped worker.
        let defaults = cli_args_from(&[]).to_router_config(vec![], vec![]).unwrap();
        assert_eq!(defaults.grouped_dp_sticky, GroupedDpSticky::Off);

        for (flag, sticky) in [
            ("off", GroupedDpSticky::Off),
            ("hash", GroupedDpSticky::Hash),
        ] {
            let config = cli_args_from(&["--grouped-dp-sticky", flag])
                .to_router_config(vec![], vec![])
                .unwrap();
            assert_eq!(
                config.grouped_dp_sticky, sticky,
                "--grouped-dp-sticky {flag}"
            );
        }

        for bad in ["", "on", "1", "least_load", "HASH"] {
            let argv = ["smg", "--grouped-dp-sticky", bad];
            assert!(
                Cli::try_parse_from(argv).is_err(),
                "--grouped-dp-sticky {bad:?} should be rejected"
            );
        }
    }

    #[test]
    fn manual_policy_assignment_default_stays_random() {
        // One invocation, both contexts: the manual policy keeps its random
        // default while the override sticky map defaults to delegate.
        let config = cli_args_from(&["--policy", "manual", "--routing-key-override"])
            .to_router_config(vec![], vec![])
            .unwrap();
        match &config.policy {
            PolicyConfig::Manual {
                assignment_mode, ..
            } => assert_eq!(*assignment_mode, ManualAssignmentMode::Random),
            other => panic!("expected manual policy, got {other:?}"),
        }
        assert_eq!(
            config.routing_key_override.assignment_mode,
            ManualAssignmentMode::Delegate
        );
    }

    #[test]
    fn alias_flags_parse_identically_to_canonical() {
        let canonical = cli_args_from(&[
            "--policy",
            "cache_aware",
            "--cache-threshold",
            "0.6",
            "--balance-abs-threshold",
            "8",
            "--balance-rel-threshold",
            "1.2",
            "--max-idle-secs",
            "300",
            "--routing-key-override",
            "--remove-unhealthy-workers",
        ])
        .to_router_config(vec![], vec![])
        .unwrap();
        let aliased = cli_args_from(&[
            "--policy",
            "cache_aware",
            "--cache-match-threshold",
            "0.6",
            "--spill-abs-threshold",
            "8",
            "--spill-rel-threshold",
            "1.2",
            "--sticky-key-idle-secs",
            "300",
            "--sticky-sessions",
            "--worker-auto-recovery",
        ])
        .to_router_config(vec![], vec![])
        .unwrap();
        assert_eq!(format!("{canonical:?}"), format!("{aliased:?}"));
    }

    /// Mesh-router discovery has its own task and lifetime, but is still
    /// configured through Kubernetes `discovery`, which only a selected
    /// Kubernetes provider populates. `--router-selector` alone therefore
    /// still does nothing until router discovery gets its own config surface.
    #[test]
    fn router_selector_alone_does_not_yet_configure_mesh_discovery() {
        let cli = cli_args_from(&["--router-selector", "role=router"]);
        let router = cli.to_router_config(vec![], vec![]).unwrap();
        assert!(router.discovery.is_none());

        let server = cli.to_server_config(router).unwrap();
        assert!(server.service_discovery_config.is_none());
        assert!(server.mesh_discovery_config.is_none());
    }

    #[test]
    fn mesh_discovery_is_absent_without_a_router_selector() {
        let cli = cli_args_from(&["--service-discovery", "--selector", "app=worker"]);
        let router = cli.to_router_config(vec![], vec![]).unwrap();
        let server = cli.to_server_config(router).unwrap();
        assert!(server.service_discovery_config.is_some());
        assert!(server.mesh_discovery_config.is_none());
    }

    /// One selector argument may carry several `key=value` pairs separated
    /// by whitespace, the form a quoted chart value passes; the CLI reads
    /// them as the launcher does, into one map.
    #[test]
    fn service_discovery_selector_reads_several_pairs_in_one_argument() {
        let cli = cli_args_from(&[
            "--service-discovery",
            "--selector",
            "app=engine role=prefill",
        ]);
        let router = cli.to_router_config(vec![], vec![]).unwrap();
        let server = cli.to_server_config(router).unwrap();
        let RuntimeDiscoveryConfig::Kubernetes(discovery) = server
            .service_discovery_config
            .expect("service discovery config")
        else {
            panic!("the selector configures Kubernetes discovery");
        };
        assert_eq!(
            discovery.selector.get("app").map(String::as_str),
            Some("engine")
        );
        assert_eq!(
            discovery.selector.get("role").map(String::as_str),
            Some("prefill")
        );
    }

    /// The refusal names the offending token, the text the launcher prints
    /// for the same line.
    #[test]
    fn a_bad_selector_token_is_named_in_the_refusal() {
        let error = cli_args_from(&["--selector", "app=engine tier"])
            .to_router_config(vec![], vec![])
            .unwrap_err();
        let text = error.to_string();
        assert!(text.contains("tier - expected 'key=value'"), "{text}");
        assert!(!text.contains("app=engine tier -"), "{text}");
    }

    /// The router selector reaches the new independent mesh task unchanged.
    #[test]
    fn service_discovery_router_selector_reaches_mesh_discovery() {
        let cli = cli_args_from(&[
            "--service-discovery",
            "--selector",
            "app=worker",
            "--router-selector",
            "role=router",
        ]);
        let router = cli.to_router_config(vec![], vec![]).unwrap();
        let server = cli.to_server_config(router).unwrap();
        let mesh = server.mesh_discovery_config.expect("mesh discovery config");
        assert_eq!(
            mesh.router_selector.get("role").map(String::as_str),
            Some("router")
        );
    }

    /// Port 0 parses as a socket address, so nothing downstream rejects it:
    /// it would be advertised to peers and used as the fallback mesh port for
    /// router Pods with no usable annotation, publishing `IP:0` peers.
    #[test]
    fn mesh_port_zero_is_rejected() {
        let cli = cli_args_from(&[
            "--enable-mesh",
            "--mesh-advertise-host",
            "10.0.0.1",
            "--mesh-port",
            "0",
        ]);
        let router = cli.to_router_config(vec![], vec![]).unwrap();
        // `ServerConfig` is not `Debug`, so unwrap the error by hand.
        let Err(err) = cli.to_server_config(router) else {
            panic!("mesh port 0 must be rejected");
        };
        assert!(
            format!("{err}").contains("mesh port cannot be 0"),
            "unexpected error: {err}"
        );
    }

    /// The same configuration with a real port still builds, so the guard is
    /// not rejecting every meshed setup.
    #[test]
    fn mesh_port_nonzero_is_accepted() {
        let cli = cli_args_from(&[
            "--enable-mesh",
            "--mesh-advertise-host",
            "10.0.0.1",
            "--mesh-port",
            "39527",
        ]);
        let router = cli.to_router_config(vec![], vec![]).unwrap();
        let server = cli.to_server_config(router).unwrap();
        let mesh = server.mesh_server_config.expect("mesh server config");
        assert_eq!(mesh.advertise_addr.port(), 39527);
    }

    #[test]
    fn kv_annotation_flags_flow_into_both_configs() {
        let cli = cli_args_from(&[
            "--service-discovery",
            "--selector",
            "app=worker",
            "--kv-connector-annotation",
            "example.com/connector",
            "--kv-engine-id-annotation",
            "example.com/engine-id",
        ]);
        let router = cli.to_router_config(vec![], vec![]).unwrap();
        let Some(DiscoveryConfig::Kubernetes(discovery)) = &router.discovery else {
            panic!("expected Kubernetes discovery");
        };
        assert_eq!(discovery.kv_connector_annotation, "example.com/connector");
        assert_eq!(discovery.kv_engine_id_annotation, "example.com/engine-id");

        let server = cli.to_server_config(router).unwrap();
        let Some(RuntimeDiscoveryConfig::Kubernetes(discovery)) = &server.service_discovery_config
        else {
            panic!("expected Kubernetes runtime discovery");
        };
        assert_eq!(discovery.kv_connector_annotation, "example.com/connector");
        assert_eq!(discovery.kv_engine_id_annotation, "example.com/engine-id");

        let defaults = cli_args_from(&["--service-discovery", "--selector", "app=worker"])
            .to_router_config(vec![], vec![])
            .unwrap();
        let Some(DiscoveryConfig::Kubernetes(defaults)) = &defaults.discovery else {
            panic!("expected Kubernetes discovery");
        };
        assert_eq!(defaults.kv_connector_annotation, "smg.ai/kv-connector");
        assert_eq!(defaults.kv_engine_id_annotation, "smg.ai/kv-engine-id");
    }

    #[test]
    fn the_pairing_protocol_label_flows_into_both_configs() {
        let cli = cli_args_from(&[
            "--service-discovery",
            "--selector",
            "app=worker",
            "--pairing-protocol-label",
            "example.com/rollout",
        ]);
        let router = cli.to_router_config(vec![], vec![]).unwrap();
        let Some(DiscoveryConfig::Kubernetes(discovery)) = &router.discovery else {
            panic!("expected Kubernetes discovery");
        };
        assert_eq!(discovery.pairing_protocol_label, "example.com/rollout");

        let server = cli.to_server_config(router).unwrap();
        let Some(RuntimeDiscoveryConfig::Kubernetes(discovery)) = &server.service_discovery_config
        else {
            panic!("expected Kubernetes runtime discovery");
        };
        assert_eq!(discovery.pairing_protocol_label, "example.com/rollout");

        let defaults = cli_args_from(&["--service-discovery", "--selector", "app=worker"])
            .to_router_config(vec![], vec![])
            .unwrap();
        let Some(DiscoveryConfig::Kubernetes(defaults)) = &defaults.discovery else {
            panic!("expected Kubernetes discovery");
        };
        assert_eq!(defaults.pairing_protocol_label, "smg.ai/pairing-protocol");
    }

    /// `--discovery-provider kubernetes` is `--service-discovery` under its
    /// new name: the same detail flags build the same configuration, worker
    /// and router discovery alike.
    #[test]
    fn discovery_provider_kubernetes_matches_service_discovery() {
        let details = [
            "--selector",
            "app=worker",
            "--service-discovery-port",
            "9000",
            "--service-discovery-namespace",
            "prod",
            "--kv-connector-annotation",
            "example.com/connector",
            "--model-id-from",
            "namespace",
            "--router-selector",
            "role=router",
        ];
        let build = |selection: &[&str]| {
            let args: Vec<&str> = selection.iter().chain(details.iter()).copied().collect();
            let cli = cli_args_from(&args);
            let router = cli.to_router_config(vec![], vec![]).unwrap();
            let discovery = router.discovery.clone();
            let server = cli.to_server_config(router).unwrap();
            (
                discovery,
                format!("{:?}", server.service_discovery_config),
                format!("{:?}", server.mesh_discovery_config),
            )
        };

        let legacy = build(&["--service-discovery"]);
        let tagged = build(&["--discovery-provider", "kubernetes"]);
        assert!(matches!(legacy.0, Some(DiscoveryConfig::Kubernetes(_))));
        assert_eq!(legacy, tagged);
    }

    /// Two spellings of one choice: giving both is a usage error, not a
    /// precedence rule to remember.
    #[test]
    fn service_discovery_and_discovery_provider_conflict() {
        let err = Cli::try_parse_from([
            "smg",
            "--service-discovery",
            "--discovery-provider",
            "kubernetes",
        ])
        .expect_err("both spellings must be rejected");
        assert_eq!(err.kind(), clap::error::ErrorKind::ArgumentConflict);
    }

    /// `--discovery-provider file` builds a file configuration with the
    /// interval defaulted. Worker discovery runs from it; router discovery,
    /// configured only inside Kubernetes discovery, does not.
    #[test]
    fn discovery_provider_file_builds_a_file_config() {
        let cli = cli_args_from(&[
            "--discovery-provider",
            "file",
            "--discovery-file",
            "/run/smg/workers.json",
        ]);
        let router = cli.to_router_config(vec![], vec![]).unwrap();
        assert_eq!(
            router.discovery,
            Some(DiscoveryConfig::File(FileDiscoveryConfig {
                path: "/run/smg/workers.json".into(),
                check_interval_secs: DEFAULT_DISCOVERY_CHECK_INTERVAL_SECS,
            }))
        );
        // Recovery by removal works here too: the next reread re-adds the worker.
        assert_eq!(
            router.unhealthy_removal_scope(),
            UnhealthyRemovalScope::DiscoveryOwned
        );

        let server = cli.to_server_config(router).unwrap();
        assert!(matches!(
            server.service_discovery_config,
            Some(RuntimeDiscoveryConfig::File(_))
        ));
        assert!(server.mesh_discovery_config.is_none());

        let tuned = cli_args_from(&[
            "--discovery-provider",
            "file",
            "--discovery-file",
            "w.json",
            "--discovery-check-interval-secs",
            "5",
        ])
        .to_router_config(vec![], vec![])
        .unwrap();
        assert!(matches!(
            tuned.discovery,
            Some(DiscoveryConfig::File(FileDiscoveryConfig {
                check_interval_secs: 5,
                ..
            }))
        ));
    }

    #[test]
    fn file_provider_needs_a_manifest() {
        let err = cli_args_from(&["--discovery-provider", "file"])
            .to_router_config(vec![], vec![])
            .unwrap_err();
        assert!(
            matches!(err, ConfigError::MissingRequired { ref field } if field == "--discovery-file"),
            "{err}"
        );
    }

    /// The file flags configure nothing else, so a forgotten
    /// `--discovery-provider file` is reported instead of ignored.
    #[test]
    fn file_flags_need_the_file_provider() {
        for args in [
            &["--discovery-file", "w.json"][..],
            &["--discovery-check-interval-secs", "5"][..],
            &[
                "--service-discovery",
                "--selector",
                "app=w",
                "--discovery-file",
                "w.json",
            ][..],
        ] {
            let err = cli_args_from(args)
                .to_router_config(vec![], vec![])
                .unwrap_err();
            assert!(
                matches!(err, ConfigError::IncompatibleConfig { .. }),
                "{args:?}: {err}"
            );
        }
    }

    /// Under the file provider the Kubernetes flags are ignored, the router
    /// selector included, as they are without discovery.
    #[test]
    fn kubernetes_flags_are_ignored_under_the_file_provider() {
        let cli = cli_args_from(&[
            "--discovery-provider",
            "file",
            "--discovery-file",
            "w.json",
            "--selector",
            "app=w",
            "--service-discovery-namespace",
            "prod",
            "--router-selector",
            "role=router",
        ]);
        let router = cli.to_router_config(vec![], vec![]).unwrap();
        assert!(matches!(router.discovery, Some(DiscoveryConfig::File(_))));
        let server = cli.to_server_config(router).unwrap();
        assert!(server.mesh_discovery_config.is_none());
    }

    /// `--discovery-provider slurm` builds a Slurm configuration from the
    /// `--slurm-*` flags, the shared interval included. Worker discovery runs
    /// from it; router discovery does not.
    #[test]
    fn discovery_provider_slurm_builds_a_slurm_config() {
        let cli = cli_args_from(&[
            "--discovery-provider",
            "slurm",
            "--pd-disaggregation",
            "--slurm-prefill-job-name",
            "prefill-a",
            "--slurm-prefill-job-name",
            "prefill-b",
            "--slurm-decode-job-name",
            "decode",
            "--slurm-port",
            "8000",
            "--slurm-bootstrap-port",
            "8998",
            "--slurm-user",
            "svc",
            "--slurm-account",
            "acct",
            "--slurm-partition",
            "gpu",
            "--discovery-check-interval-secs",
            "10",
        ]);
        let router = cli.to_router_config(vec![], vec![]).unwrap();
        assert_eq!(
            router.discovery,
            Some(DiscoveryConfig::Slurm(SlurmDiscoveryConfig {
                job_names: vec![],
                encode_job_names: vec![],
                prefill_job_names: vec!["prefill-a".to_string(), "prefill-b".to_string()],
                decode_job_names: vec!["decode".to_string()],
                port: 8000,
                bootstrap_port: Some(8998),
                user: Some("svc".to_string()),
                account: Some("acct".to_string()),
                partition: Some("gpu".to_string()),
                check_interval_secs: 10,
            }))
        );
        assert_eq!(
            router.unhealthy_removal_scope(),
            UnhealthyRemovalScope::DiscoveryOwned
        );

        let server = cli.to_server_config(router).unwrap();
        assert!(matches!(
            server.service_discovery_config,
            Some(RuntimeDiscoveryConfig::Slurm(_))
        ));
        assert!(server.mesh_discovery_config.is_none());

        let defaults = cli_args_from(&[
            "--discovery-provider",
            "slurm",
            "--slurm-job-name",
            "smg-worker",
            "--slurm-port",
            "8000",
        ])
        .to_router_config(vec![], vec![])
        .unwrap();
        assert!(matches!(
            defaults.discovery,
            Some(DiscoveryConfig::Slurm(SlurmDiscoveryConfig {
                check_interval_secs: DEFAULT_DISCOVERY_CHECK_INTERVAL_SECS,
                user: None,
                ..
            }))
        ));
    }

    /// `--discovery-provider consul` builds a Consul configuration from the
    /// `--consul-*` flags, the shared interval included. Worker discovery runs
    /// from it; router discovery does not.
    #[test]
    fn discovery_provider_consul_builds_a_consul_config() {
        let cli = cli_args_from(&[
            "--discovery-provider",
            "consul",
            "--pd-disaggregation",
            "--consul-service",
            "smg-worker",
            "--consul-address",
            "http://consul.internal:8500",
            "--consul-datacenter",
            "dc2",
            "--discovery-check-interval-secs",
            "10",
        ]);
        let router = cli.to_router_config(vec![], vec![]).unwrap();
        assert_eq!(
            router.discovery,
            Some(DiscoveryConfig::Consul(ConsulDiscoveryConfig {
                service: "smg-worker".to_string(),
                address: Some("http://consul.internal:8500".to_string()),
                datacenter: Some("dc2".to_string()),
                check_interval_secs: 10,
            }))
        );
        assert_eq!(
            router.unhealthy_removal_scope(),
            UnhealthyRemovalScope::DiscoveryOwned
        );

        let server = cli.to_server_config(router).unwrap();
        assert!(matches!(
            server.service_discovery_config,
            Some(RuntimeDiscoveryConfig::Consul(_))
        ));
        assert!(server.mesh_discovery_config.is_none());

        let err = cli_args_from(&["--discovery-provider", "consul"])
            .to_router_config(vec![], vec![])
            .unwrap_err();
        assert!(
            matches!(err, ConfigError::MissingRequired { ref field } if field == "--consul-service"),
            "{err}"
        );
    }

    /// The Consul flags configure nothing else, so they need their provider.
    #[test]
    fn consul_flags_need_the_consul_provider() {
        for args in [
            &["--consul-service", "smg-worker"][..],
            &["--consul-address", "http://consul:8500"][..],
            &[
                "--discovery-provider",
                "slurm",
                "--slurm-job-name",
                "w",
                "--slurm-port",
                "8000",
                "--consul-datacenter",
                "dc2",
            ][..],
        ] {
            let err = cli_args_from(args)
                .to_router_config(vec![], vec![])
                .unwrap_err();
            assert!(
                matches!(err, ConfigError::IncompatibleConfig { .. }),
                "{args:?}: {err}"
            );
        }
    }

    #[test]
    fn slurm_provider_needs_a_port() {
        let err = cli_args_from(&["--discovery-provider", "slurm", "--slurm-job-name", "w"])
            .to_router_config(vec![], vec![])
            .unwrap_err();
        assert!(
            matches!(err, ConfigError::MissingRequired { ref field } if field == "--slurm-port"),
            "{err}"
        );
    }

    /// The Slurm flags configure nothing else, and the interval needs a
    /// provider to apply to, so either given elsewhere is an error.
    #[test]
    fn slurm_flags_need_the_slurm_provider() {
        for args in [
            &["--slurm-job-name", "w"][..],
            &["--slurm-port", "8000"][..],
            &["--slurm-partition", "gpu"][..],
            &[
                "--discovery-provider",
                "file",
                "--discovery-file",
                "w.json",
                "--slurm-job-name",
                "w",
            ][..],
            &["--discovery-check-interval-secs", "5"][..],
        ] {
            let err = cli_args_from(args)
                .to_router_config(vec![], vec![])
                .unwrap_err();
            assert!(
                matches!(err, ConfigError::IncompatibleConfig { .. }),
                "{args:?}: {err}"
            );
        }
    }

    /// The interval applies to Kubernetes discovery too, by either spelling,
    /// with the default every provider has.
    #[test]
    fn the_interval_applies_to_kubernetes_discovery() {
        for selection in [
            &["--service-discovery"][..],
            &["--discovery-provider", "kubernetes"][..],
        ] {
            let interval = |extra: &[&str]| {
                let args: Vec<&str> = selection
                    .iter()
                    .chain(["--selector", "app=w"].iter())
                    .chain(extra.iter())
                    .copied()
                    .collect();
                let router = cli_args_from(&args)
                    .to_router_config(vec![], vec![])
                    .unwrap();
                let Some(DiscoveryConfig::Kubernetes(kubernetes)) = router.discovery else {
                    panic!("expected Kubernetes discovery for {args:?}");
                };
                kubernetes.check_interval_secs
            };
            assert_eq!(interval(&[]), DEFAULT_DISCOVERY_CHECK_INTERVAL_SECS);
            assert_eq!(interval(&["--discovery-check-interval-secs", "15"]), 15);
        }
    }

    #[test]
    fn selecting_a_discovery_provider_enables_igw() {
        let discovery = (true, Some("service discovery is turned on"));
        for provider in DiscoveryProvider::value_variants() {
            let cli = cli_args_from(&["--discovery-provider", &provider.to_string()]);
            assert_eq!(cli.igw_mode(), discovery, "{provider}");
        }

        assert_eq!(
            cli_args_from(&["--service-discovery"]).igw_mode(),
            discovery
        );
        let explicit = cli_args_from(&["--service-discovery", "--enable-igw"]);
        assert_eq!(explicit.igw_mode(), (true, None));
        let native = cli_args_from(&[
            "--service-discovery",
            "--epd-disaggregation",
            "--backend=sglang",
        ]);
        assert_eq!(native.igw_mode(), (false, None));
        assert_eq!(cli_args_from(&[]).igw_mode(), (false, None));
    }

    #[cfg(any(target_os = "linux", target_os = "macos"))]
    #[test]
    fn following_a_controllers_worker_list_enables_igw() {
        let under = ["--grand-central=on", "--grand-central-address=ctl:30100"];
        let why =
            Some("the gateway follows its controller's worker list (--grand-central-address)");
        for (flags, enabled, reason) in [
            (&[][..], true, why),
            (&["--backend", "sglang"], true, why),
            (&["--backend", "vllm"], true, why),
            (&["--backend", "trtllm"], true, why),
            (&["--backend", "tokenspeed"], true, why),
            (&["--epd-disaggregation", "--backend=tokenspeed"], true, why),
            (&["--epd-disaggregation", "--backend=sglang"], false, None),
            (&["--enable-igw"], true, None),
        ] {
            let cli = launch_args_from(&[&under[..], flags].concat());
            let config = cli.to_router_config(vec![], vec![]).expect("valid launch");
            assert_eq!(config.enable_igw, enabled, "{flags:?}");
            assert_eq!(cli.igw_mode(), (enabled, reason), "{flags:?}");
        }
        for backend in ["openai", "anthropic", "gemini"] {
            let mut flags = [&under[..], &["--backend", backend]].concat();
            let cli = launch_args_from(&flags);
            assert_eq!(cli.igw_mode(), (false, None), "{backend}");
            let error = cli
                .to_router_config(vec![], vec![])
                .expect_err("provider alone");
            let error = error.to_string();
            assert!(error.contains("grand_central_address"), "{error}");
            assert!(error.contains(&format!("mode = {backend}")), "{error}");
            flags.push("--enable-igw");
            let explicit = launch_args_from(&flags);
            assert_eq!(explicit.igw_mode(), (true, None), "{backend}");
            let config = explicit
                .to_router_config(vec![], vec![])
                .expect("explicit IGW");
            assert!(config.enable_igw);
            assert_eq!(config.mode_type(), backend);
        }
    }

    /// `--worker-auto-recovery` follows discovery when it is not given:
    /// recovery works by removal plus re-registration, so by default it
    /// covers exactly the workers a provider discovered, which the provider
    /// registers again, and none without discovery, where removal would
    /// shrink a static fleet for good. An explicit value wins in both
    /// directions, `true` taking every local worker. The CLI keeps the
    /// setting as given; `unhealthy_removal_scope` resolves it.
    #[test]
    fn worker_auto_recovery_follows_service_discovery_by_default() {
        let scope = |args: &[&str]| {
            let router = cli_args_from(args)
                .to_router_config(vec![], vec![])
                .unwrap();
            (
                router.health_check.remove_unhealthy_workers,
                router.unhealthy_removal_scope(),
            )
        };
        use UnhealthyRemovalScope::{AllLocal, Disabled, DiscoveryOwned};
        assert_eq!(
            scope(&["--service-discovery", "--selector", "app=w"]),
            (None, DiscoveryOwned)
        );
        assert_eq!(
            scope(&["--discovery-provider", "kubernetes", "--selector", "app=w"]),
            (None, DiscoveryOwned)
        );
        assert_eq!(scope(&[]), (None, Disabled));
        assert_eq!(
            scope(&[
                "--service-discovery",
                "--selector",
                "app=w",
                "--remove-unhealthy-workers=false",
            ]),
            (Some(false), Disabled)
        );
        assert_eq!(
            scope(&["--remove-unhealthy-workers"]),
            (Some(true), AllLocal)
        );
        assert_eq!(
            scope(&[
                "--service-discovery",
                "--selector",
                "app=w",
                "--worker-auto-recovery",
            ]),
            (Some(true), AllLocal)
        );
    }

    /// `--health-check-port` reaches `RouterConfig`, the one home of the
    /// listener settings, which the server configuration nests: there is no
    /// second copy for a wiring to miss.
    #[test]
    fn health_check_port_flows_into_the_router_config() {
        let cli = cli_args_from(&["--health-check-port", "8081"]);

        let router_config = cli.to_router_config(vec![], vec![]).unwrap();
        assert_eq!(
            router_config.health_check_port,
            Some(8081),
            "health_check_port must reach RouterConfig via to_router_config"
        );

        let server_config = cli.to_server_config(router_config).unwrap();
        assert_eq!(server_config.router_config.health_check_port, Some(8081));
    }

    /// Unset `--health-check-port` means the dedicated probe listener is off:
    /// `None` reaches the server configuration (backward-compatible default).
    #[test]
    fn health_check_port_defaults_to_none() {
        let cli = cli_args_from(&[]);

        let router_config = cli.to_router_config(vec![], vec![]).unwrap();
        assert_eq!(router_config.health_check_port, None);

        let server_config = cli.to_server_config(router_config).unwrap();
        assert_eq!(server_config.router_config.health_check_port, None);
    }

    /// `--admin-port` and `--admin-host` flow into `RouterConfig`, the copy
    /// the validator checks and `startup` reads, and reach `ServerConfig`
    /// nested in it; unset, the control plane stays on the data listener.
    #[test]
    fn admin_listener_flags_flow_into_the_router_config() {
        let cli = cli_args_from(&["--admin-port", "9001", "--admin-host", "127.0.0.1"]);
        let router_config = cli.to_router_config(vec![], vec![]).unwrap();
        assert_eq!(router_config.admin_port, Some(9001));
        assert_eq!(router_config.admin_host.as_deref(), Some("127.0.0.1"));
        let server_config = cli.to_server_config(router_config).unwrap();
        assert_eq!(server_config.router_config.admin_port, Some(9001));
        assert_eq!(
            server_config.router_config.admin_host.as_deref(),
            Some("127.0.0.1")
        );

        let router_config = cli_args_from(&[]).to_router_config(vec![], vec![]).unwrap();
        assert_eq!(router_config.admin_port, None);
        assert_eq!(router_config.admin_host, None);
    }

    /// `--engine-metrics` must flow into `RouterConfig` and survive nesting
    /// into `ServerConfig.router_config` — the consumer (load monitor) reads it
    /// off `RouterConfig`. Two-path config-plumbing guard.
    #[test]
    fn engine_metrics_flows_into_both_configs() {
        let cli = cli_args_from(&["--engine-metrics"]);

        let router_config = cli.to_router_config(vec![], vec![]).unwrap();
        assert!(
            router_config.engine_metrics,
            "engine_metrics must reach RouterConfig via to_router_config"
        );

        let server_config = cli.to_server_config(router_config).unwrap();
        assert!(
            server_config.router_config.engine_metrics,
            "engine_metrics must survive into ServerConfig via to_server_config"
        );
    }

    /// The overload thresholds must reach `RouterConfig` and survive nesting
    /// into `ServerConfig.router_config` — the consumer (load monitor) reads
    /// them off `RouterConfig`. Two-path config-plumbing guard.
    #[test]
    fn worker_overload_thresholds_flow_into_both_configs() {
        let cli = cli_args_from(&[
            "--worker-overload-waiting-requests",
            "64",
            "--worker-overload-token-usage",
            "0.9",
        ]);

        let router_config = cli.to_router_config(vec![], vec![]).unwrap();
        assert_eq!(
            router_config.worker_overload_waiting_requests,
            Some(64),
            "worker_overload_waiting_requests must reach RouterConfig via to_router_config"
        );
        assert_eq!(
            router_config.worker_overload_token_usage,
            Some(0.9),
            "worker_overload_token_usage must reach RouterConfig via to_router_config"
        );

        let server_config = cli.to_server_config(router_config).unwrap();
        assert_eq!(
            server_config.router_config.worker_overload_waiting_requests,
            Some(64),
            "worker_overload_waiting_requests must survive into ServerConfig"
        );
        assert_eq!(
            server_config.router_config.worker_overload_token_usage,
            Some(0.9),
            "worker_overload_token_usage must survive into ServerConfig"
        );
    }

    /// Protection is on by default on both signals, steering only, on both
    /// config paths.
    #[test]
    fn worker_overload_protection_defaults_to_on_and_steering_in_both_configs() {
        let cli = cli_args_from(&[]);

        let router_config = cli.to_router_config(vec![], vec![]).unwrap();
        assert!(router_config.worker_overload_protection);
        assert_eq!(router_config.worker_overload_waiting_requests, Some(8));
        assert_eq!(router_config.worker_overload_token_usage, Some(0.8));
        assert!(!router_config.worker_overload_shed);

        let server_config = cli.to_server_config(router_config).unwrap();
        assert!(server_config.router_config.worker_overload_protection);
        assert_eq!(
            server_config.router_config.worker_overload_waiting_requests,
            Some(8)
        );
        assert_eq!(
            server_config.router_config.worker_overload_token_usage,
            Some(0.8)
        );
        assert!(!server_config.router_config.worker_overload_shed);
    }

    /// The two opt-outs: `--disable-worker-overload-protection` switches the
    /// gateway thresholds off, `--worker-overload-shed` turns steering into
    /// refusal; both must survive into `ServerConfig.router_config`.
    #[test]
    fn worker_overload_opt_outs_flow_into_both_configs() {
        let cli = cli_args_from(&["--disable-worker-overload-protection"]);
        let router_config = cli.to_router_config(vec![], vec![]).unwrap();
        assert!(!router_config.worker_overload_protection);
        let server_config = cli.to_server_config(router_config).unwrap();
        assert!(!server_config.router_config.worker_overload_protection);

        let cli = cli_args_from(&["--worker-overload-shed"]);
        let router_config = cli.to_router_config(vec![], vec![]).unwrap();
        assert!(router_config.worker_overload_shed);
        assert!(router_config.worker_overload_protection);
        let server_config = cli.to_server_config(router_config).unwrap();
        assert!(server_config.router_config.worker_overload_shed);
    }

    /// Both thresholds are `>=` comparisons, so the excluded ends of their
    /// ranges would veto every worker unconditionally. Reject them at parse
    /// time rather than letting a typo shed all traffic.
    #[test]
    fn degenerate_worker_overload_thresholds_are_rejected_at_parse_time() {
        for argv in [
            vec!["smg", "--worker-overload-waiting-requests", "0"],
            vec!["smg", "--worker-overload-token-usage", "0"],
            vec!["smg", "--worker-overload-token-usage", "1.5"],
            vec!["smg", "--worker-overload-token-usage", "-0.5"],
        ] {
            assert!(
                Cli::try_parse_from(&argv).is_err(),
                "{argv:?} must be rejected at parse time"
            );
        }

        // The inclusive ends of the accepted ranges must still parse.
        assert!(Cli::try_parse_from(["smg", "--worker-overload-waiting-requests", "1"]).is_ok());
        assert!(Cli::try_parse_from(["smg", "--worker-overload-token-usage", "1.0"]).is_ok());
    }

    /// `--worker-overload-protection` and `--disable-load-monitoring` must
    /// reach `RouterConfig` and survive nesting into
    /// `ServerConfig.router_config`. Two-path config-plumbing guard.
    #[test]
    fn overload_protection_and_monitoring_flags_flow_into_both_configs() {
        let cli = cli_args_from(&["--worker-overload-protection", "--disable-load-monitoring"]);

        let router_config = cli.to_router_config(vec![], vec![]).unwrap();
        assert!(
            router_config.worker_overload_protection,
            "worker_overload_protection must reach RouterConfig via to_router_config"
        );
        assert!(
            router_config.disable_load_monitoring,
            "disable_load_monitoring must reach RouterConfig via to_router_config"
        );
        // The flag changes nothing: the defaults are already on.
        assert_eq!(router_config.worker_overload_waiting_requests, Some(8));
        assert_eq!(router_config.worker_overload_token_usage, Some(0.8));

        let server_config = cli.to_server_config(router_config).unwrap();
        assert!(
            server_config.router_config.worker_overload_protection,
            "worker_overload_protection must survive into ServerConfig"
        );
        assert!(
            server_config.router_config.disable_load_monitoring,
            "disable_load_monitoring must survive into ServerConfig"
        );
    }

    /// Defaults: protection on, monitoring on (opt-out false) — both carried
    /// by the defaults here.
    #[test]
    fn overload_protection_and_monitoring_default_on_in_both_configs() {
        let cli = cli_args_from(&[]);

        let router_config = cli.to_router_config(vec![], vec![]).unwrap();
        assert!(router_config.worker_overload_protection);
        assert!(!router_config.disable_load_monitoring);

        let server_config = cli.to_server_config(router_config).unwrap();
        assert!(server_config.router_config.worker_overload_protection);
        assert!(!server_config.router_config.disable_load_monitoring);
    }

    /// `--load-monitor-interval-ms` reaches both configurations beside the
    /// seconds option, which keeps its own value, and is the monitor's
    /// interval over it. With no word of it the seconds are the interval,
    /// ten by default. A value under the monitor's least is refused when
    /// the line is read.
    #[test]
    fn the_load_monitor_interval_in_milliseconds_flows_into_both_configs() {
        use std::time::Duration;

        use smg_worker::load::monitor::LEAST_POLL_INTERVAL;

        let cli = cli_args_from(&[
            "--load-monitor-interval",
            "5",
            "--load-monitor-interval-ms",
            "250",
        ]);
        let router_config = cli.to_router_config(vec![], vec![]).unwrap();
        assert_eq!(router_config.load_monitor_interval_secs, 5);
        assert_eq!(router_config.load_monitor_interval_ms, Some(250));
        assert_eq!(
            router_config.load_monitor_interval(),
            Duration::from_millis(250)
        );
        let server_config = cli.to_server_config(router_config).unwrap();
        let nested = &server_config.router_config;
        assert_eq!(nested.load_monitor_interval_secs, 5);
        assert_eq!(nested.load_monitor_interval_ms, Some(250));

        let seconds = |flags: &[&str]| {
            let config = cli_args_from(flags).to_router_config(vec![], vec![]);
            let config = config.unwrap();
            assert_eq!(config.load_monitor_interval_ms, None);
            config.load_monitor_interval()
        };
        assert_eq!(
            seconds(&["--load-monitor-interval", "5"]),
            Duration::from_secs(5)
        );
        assert_eq!(seconds(&[]), Duration::from_secs(10));

        let least = LEAST_POLL_INTERVAL.as_millis();
        for (millis, taken) in [(least - 1, false), (least, true)] {
            let millis = millis.to_string();
            let line = ["smg", "--load-monitor-interval-ms", millis.as_str()];
            assert_eq!(Cli::try_parse_from(line).is_ok(), taken, "{millis} ms");
        }
    }

    /// Cache-index flags must reach the cache_aware policy variant and the
    /// shared `RouterConfig.cache_boundaries`, and survive into
    /// `ServerConfig.router_config`. Two-path config-plumbing guard.
    #[test]
    fn cache_index_flags_flow_into_both_configs() {
        let cli = cli_args_from(&[
            "--cache-boundaries",
            "2048,8192",
            "--cache-index",
            "hash",
            "--cache-ttl-secs",
            "60",
        ]);
        let router_config = cli.to_router_config(vec![], vec![]).unwrap();
        assert_eq!(router_config.cache_boundaries, vec![2048, 8192]);
        match &router_config.policy {
            PolicyConfig::CacheAware {
                cache_index,
                cache_ttl_secs,
                cache_boundaries,
                ..
            } => {
                assert_eq!(*cache_index, CacheIndexKind::Hash);
                assert_eq!(*cache_ttl_secs, 60);
                assert_eq!(*cache_boundaries, vec![2048, 8192]);
            }
            other => panic!("expected cache_aware policy, got {other:?}"),
        }

        let server_config = cli.to_server_config(router_config).unwrap();
        assert_eq!(
            server_config.router_config.cache_boundaries,
            vec![2048, 8192],
            "cache_boundaries must survive into ServerConfig via to_server_config"
        );

        let defaults = cli_args_from(&[]).to_router_config(vec![], vec![]).unwrap();
        assert!(defaults.cache_boundaries.is_empty());
        match &defaults.policy {
            PolicyConfig::CacheAware {
                cache_index,
                cache_ttl_secs,
                cache_boundaries,
                ..
            } => {
                assert_eq!(*cache_index, CacheIndexKind::Tree);
                assert_eq!(*cache_ttl_secs, 180);
                assert!(cache_boundaries.is_empty());
            }
            other => panic!("expected cache_aware policy, got {other:?}"),
        }
    }

    #[test]
    fn balance_prefix_margin_tokens_flag_reaches_the_cache_aware_policy() {
        let priced = cli_args_from(&["--balance-prefix-margin-tokens", "4096"])
            .to_router_config(vec![], vec![])
            .unwrap();
        match &priced.policy {
            PolicyConfig::CacheAware {
                balance_prefix_margin_tokens,
                ..
            } => assert_eq!(*balance_prefix_margin_tokens, 4096),
            other => panic!("expected cache_aware policy, got {other:?}"),
        }
        let defaults = cli_args_from(&[]).to_router_config(vec![], vec![]).unwrap();
        match &defaults.policy {
            PolicyConfig::CacheAware {
                balance_prefix_margin_tokens,
                ..
            } => assert_eq!(*balance_prefix_margin_tokens, 0),
            other => panic!("expected cache_aware policy, got {other:?}"),
        }
    }

    #[test]
    fn balance_uncached_credit_flag_reaches_the_cache_aware_policy_and_defaults_off() {
        let on = cli_args_from(&["--balance-uncached-credit"])
            .to_router_config(vec![], vec![])
            .unwrap();
        match &on.policy {
            PolicyConfig::CacheAware {
                balance_uncached_credit,
                ..
            } => assert!(*balance_uncached_credit),
            other => panic!("expected cache_aware policy, got {other:?}"),
        }
        let off = cli_args_from(&[]).to_router_config(vec![], vec![]).unwrap();
        match &off.policy {
            PolicyConfig::CacheAware {
                balance_uncached_credit,
                ..
            } => assert!(!*balance_uncached_credit),
            other => panic!("expected cache_aware policy, got {other:?}"),
        }
    }

    #[test]
    fn cache_ttl_secs_zero_rejected_at_parse() {
        assert!(Cli::try_parse_from(["smg", "--cache-ttl-secs", "0"]).is_err());
    }

    /// Millisecond fetch budgets and retry backoff flags accept only positive
    /// integers, while `--mm-fetch-max-retries` accepts 0 or positive integers.
    #[test]
    fn mm_fetch_timeout_flags_reject_invalid_values() {
        for flag in [
            "--mm-fetch-timeout-ms",
            "--mm-video-fetch-timeout-ms",
            "--mm-fetch-initial-backoff-ms",
            "--mm-fetch-max-backoff-ms",
        ] {
            for value in ["0", "-1", "invalid", "1.5"] {
                assert!(Cli::try_parse_from(["smg", flag, value]).is_err());
            }
        }
        assert!(Cli::try_parse_from(["smg", "--mm-fetch-max-retries", "0"]).is_ok());
        for value in ["-1", "invalid", "1.5"] {
            assert!(Cli::try_parse_from(["smg", "--mm-fetch-max-retries", value]).is_err());
        }
    }

    /// The media placement and engine-side media flags must reach both
    /// `RouterConfig` and the wrapped `ServerConfig.router_config`.
    #[test]
    fn mm_settings_flow_into_both_configs() {
        let cli = cli_args_from(&[
            "--mm-processing",
            "worker",
            "--mm-fetch-timeout-ms",
            "60000",
            "--mm-video-fetch-timeout-ms",
            "120000",
            "--mm-fetch-max-retries",
            "3",
            "--mm-fetch-initial-backoff-ms",
            "100",
            "--mm-fetch-max-backoff-ms",
            "2000",
            "--mm-pixel-cache-mb",
            "256",
            "--mm-pixel-rdma",
            "--rdma-listen-ip",
            "10.0.0.7",
            "--rdma-slot-ttl-s",
            "600",
            "--log-mm-timing",
            "--mm-allowed-media-domains",
            "media.example,cdn.example",
            "--mm-allow-private-media-hosts",
            "--mm-turbojpeg",
            "require",
        ]);
        let domains = Some(vec!["media.example".to_string(), "cdn.example".to_string()]);

        let router_config = cli.to_router_config(vec![], vec![]).unwrap();
        assert_eq!(router_config.mm_processing, Some(MmProcessingMode::Worker));
        assert_eq!(router_config.mm_pixel_cache_mb, Some(256));
        assert_eq!(router_config.mm_fetch_timeout_ms, Some(60000));
        assert_eq!(router_config.mm_video_fetch_timeout_ms, Some(120000));
        assert_eq!(router_config.mm_fetch_max_retries, Some(3));
        assert_eq!(router_config.mm_fetch_initial_backoff_ms, Some(100));
        assert_eq!(router_config.mm_fetch_max_backoff_ms, Some(2000));
        assert!(router_config.mm_pixel_rdma);
        assert_eq!(router_config.rdma_listen_ip.as_deref(), Some("10.0.0.7"));
        assert_eq!(router_config.rdma_slot_ttl_s, Some(600));
        assert!(router_config.log_mm_timing);
        assert_eq!(router_config.mm_allowed_media_domains, domains);
        assert!(router_config.mm_allow_private_media_hosts);
        assert_eq!(router_config.mm_turbojpeg, Some(TurboJpegPolicy::Require));

        let server_config = cli.to_server_config(router_config).unwrap();
        let nested = &server_config.router_config;
        assert_eq!(nested.mm_processing, Some(MmProcessingMode::Worker));
        assert_eq!(nested.mm_pixel_cache_mb, Some(256));
        assert_eq!(nested.mm_fetch_timeout_ms, Some(60000));
        assert_eq!(nested.mm_video_fetch_timeout_ms, Some(120000));
        assert_eq!(nested.mm_fetch_max_retries, Some(3));
        assert_eq!(nested.mm_fetch_initial_backoff_ms, Some(100));
        assert_eq!(nested.mm_fetch_max_backoff_ms, Some(2000));
        assert!(nested.mm_pixel_rdma);
        assert_eq!(nested.rdma_listen_ip.as_deref(), Some("10.0.0.7"));
        assert_eq!(nested.rdma_slot_ttl_s, Some(600));
        assert!(nested.log_mm_timing);
        assert_eq!(nested.mm_allowed_media_domains, domains);
        assert!(nested.mm_allow_private_media_hosts);
        assert_eq!(nested.mm_turbojpeg, Some(TurboJpegPolicy::Require));
    }

    #[test]
    fn mm_settings_default_to_unset_in_both_configs() {
        let cli = cli_args_from(&[]);
        let router_config = cli.to_router_config(vec![], vec![]).unwrap();
        assert_eq!(router_config.mm_processing, None);
        assert_eq!(router_config.mm_pixel_cache_mb, None);
        assert!(!router_config.mm_pixel_rdma);
        assert_eq!(router_config.rdma_listen_ip, None);
        assert_eq!(router_config.rdma_slot_ttl_s, None);
        assert!(!router_config.log_mm_timing);
        assert_eq!(router_config.mm_allowed_media_domains, None);
        assert!(!router_config.mm_allow_private_media_hosts);
        assert_eq!(router_config.mm_turbojpeg, None);
        assert_eq!(router_config.mm_fetch_timeout_ms, None);
        assert_eq!(router_config.mm_video_fetch_timeout_ms, None);
        assert_eq!(router_config.mm_fetch_max_retries, None);
        assert_eq!(router_config.mm_fetch_initial_backoff_ms, None);
        assert_eq!(router_config.mm_fetch_max_backoff_ms, None);

        let server_config = cli.to_server_config(router_config).unwrap();
        assert_eq!(server_config.router_config.mm_processing, None);
        assert_eq!(server_config.router_config.mm_turbojpeg, None);
        assert!(!server_config.router_config.log_mm_timing);
        assert!(!server_config.router_config.mm_allow_private_media_hosts);
    }

    /// `--debug-headers` turns the routed worker's response header on, in
    /// both configs; without it the header stays off.
    #[test]
    fn debug_headers_flow_into_both_configs() {
        let cli = cli_args_from(&["--debug-headers"]);
        let router_config = cli.to_router_config(vec![], vec![]).unwrap();
        assert!(router_config.debug_headers);
        let server_config = cli.to_server_config(router_config).unwrap();
        assert!(server_config.router_config.debug_headers);

        let unset = cli_args_from(&[]).to_router_config(vec![], vec![]).unwrap();
        assert!(!unset.debug_headers);
    }

    /// `--access-log-fields` takes the record's optional fields by name,
    /// comma-separated or repeated, into both configs; without the flag the
    /// record keeps its fields; an unknown name is refused with the known
    /// ones.
    #[test]
    fn access_log_fields_flow_into_both_configs() {
        let cli = cli_args_from(&[
            "--access-log-fields",
            "client_addr,worker",
            "--access-log-fields",
            "response_bytes",
        ]);
        let selected = vec![
            AccessLogField::ClientAddr,
            AccessLogField::Worker,
            AccessLogField::ResponseBytes,
        ];
        let router_config = cli.to_router_config(vec![], vec![]).unwrap();
        assert_eq!(router_config.access_log_fields, selected);
        let server_config = cli.to_server_config(router_config).unwrap();
        assert_eq!(server_config.router_config.access_log_fields, selected);

        let unset = cli_args_from(&[]).to_router_config(vec![], vec![]).unwrap();
        assert!(unset.access_log_fields.is_empty());

        let err = Cli::try_parse_from(["smg", "--access-log-fields", "client_addr,peer"])
            .expect_err("an unknown field is refused");
        let text = err.to_string();
        assert!(
            text.contains("peer") && text.contains("forwarded_for"),
            "the refusal names the unknown field and the known ones: {text}"
        );
    }

    #[test]
    fn tenant_token_metrics_enabled_defaults_false_and_flows_to_router_config() {
        let default_cfg = cli_args_from(&[]).to_router_config(vec![], vec![]).unwrap();
        assert!(!default_cfg.tenant_token_metrics_enabled);

        let enabled_cfg = cli_args_from(&["--tenant-token-metrics-enabled"])
            .to_router_config(vec![], vec![])
            .unwrap();
        assert!(enabled_cfg.tenant_token_metrics_enabled);
    }

    #[test]
    fn mm_processing_rejects_unknown_modes_at_parse_time() {
        assert!(Cli::try_parse_from(["smg", "--mm-processing", "routers"]).is_err());
        assert!(Cli::try_parse_from(["smg", "--rdma-slot-ttl-s", "soon"]).is_err());
        assert!(Cli::try_parse_from(["smg", "--mm-pixel-cache-mb", "-1"]).is_err());
        let cli = cli_args_from(&["--mm-processing", "Router"]);
        assert_eq!(cli.workers.mm_processing, Some(MmProcessingMode::Router));
        assert!(Cli::try_parse_from(["smg", "--mm-turbojpeg", "required"]).is_err());
        let cli = cli_args_from(&["--mm-turbojpeg", "Require"]);
        assert_eq!(cli.workers.mm_turbojpeg, Some(TurboJpegPolicy::Require));
    }

    /// The multimodal transport flags must reach both `RouterConfig` and the
    /// wrapped `ServerConfig.router_config`. Two-path config-plumbing guard.
    #[test]
    fn multimodal_transport_flows_into_both_configs() {
        let cli = cli_args_from(&[
            "--multimodal-tensor-transport",
            "shm",
            "--multimodal-shm-min-bytes",
            "1024",
            "--multimodal-max-inflight-bytes",
            "2048",
            "--mm-per-request-image-limit",
            "128",
        ]);

        let router_config = cli.to_router_config(vec![], vec![]).unwrap();
        assert_eq!(
            router_config.multimodal_tensor_transport,
            Some(TransportMode::Shm),
            "transport mode must reach RouterConfig via to_router_config"
        );
        assert_eq!(router_config.multimodal_shm_min_bytes, Some(1024));
        assert_eq!(router_config.multimodal_max_inflight_bytes, Some(2048));
        assert_eq!(router_config.mm_per_request_image_limit, Some(128));

        let server_config = cli.to_server_config(router_config).unwrap();
        assert_eq!(
            server_config.router_config.multimodal_tensor_transport,
            Some(TransportMode::Shm),
            "transport mode must survive into ServerConfig via to_server_config"
        );
        assert_eq!(
            server_config.router_config.multimodal_shm_min_bytes,
            Some(1024)
        );
        assert_eq!(
            server_config.router_config.multimodal_max_inflight_bytes,
            Some(2048)
        );
        assert_eq!(
            server_config.router_config.mm_per_request_image_limit,
            Some(128)
        );

        // clap rejects a zero limit outright.
        assert!(Cli::try_parse_from(["smg", "--mm-per-request-image-limit", "0"]).is_err());
    }

    /// Default is off: the flag stays false through both conversions so
    /// existing deployments keep the routing-gated polling behavior.
    #[test]
    fn engine_metrics_defaults_to_false_in_both_configs() {
        let cli = cli_args_from(&[]);

        let router_config = cli.to_router_config(vec![], vec![]).unwrap();
        assert!(!router_config.engine_metrics);

        let server_config = cli.to_server_config(router_config).unwrap();
        assert!(!server_config.router_config.engine_metrics);
    }

    /// clap rejects out-of-range probe ports at parse time (the `u16`
    /// value_parser), matching `--port` validation — no runtime crash.
    #[test]
    fn health_check_port_out_of_range_is_rejected_at_parse_time() {
        let argv = ["smg", "--health-check-port", "70000"];
        assert!(
            Cli::try_parse_from(argv).is_err(),
            "a port above u16::MAX must fail clap parsing"
        );
    }

    /// The `--runtime-worker-threads` override reaches `RouterConfig`, from
    /// which `serve` sizes the runtime; the server configuration nests it.
    #[test]
    fn runtime_worker_threads_flows_into_the_router_config() {
        let cli = cli_args_from(&["--runtime-worker-threads", "3"]);

        let router_config = cli.to_router_config(vec![], vec![]).unwrap();
        assert_eq!(router_config.runtime_worker_threads, Some(3));

        let server_config = cli.to_server_config(router_config).unwrap();
        assert_eq!(server_config.router_config.runtime_worker_threads, Some(3));
    }

    /// Unset, the flag reaches the server configuration as `None`, so the
    /// runtime uses tokio's container-aware default.
    #[test]
    fn runtime_worker_threads_default_to_none() {
        let cli = cli_args_from(&[]);

        let router_config = cli.to_router_config(vec![], vec![]).unwrap();
        assert_eq!(router_config.runtime_worker_threads, None);

        let server_config = cli.to_server_config(router_config).unwrap();
        assert_eq!(server_config.router_config.runtime_worker_threads, None);
    }

    /// Both values the validator bounds are checked on the command line's own
    /// path, after the flags are parsed and before the runtime is built: a
    /// count above the ceiling is refused naming the field and the
    /// ceiling, a listener address that is not an IP address naming its field
    /// and the value; the smallest count and a plain address pass.
    #[test]
    fn runtime_worker_threads_and_rdma_listen_ip_are_validated_on_the_cli_path() {
        // The builder validates as it builds the configuration, and the
        // configure phase validates once more before the runtime is built;
        // the refusal reads the same from either.
        let refusal = |args: &[&str]| match cli_args_from(args).to_router_config(vec![], vec![]) {
            Err(err) => err.to_string(),
            Ok(config) => config.validate().expect_err("refused").to_string(),
        };
        let text = refusal(&["--runtime-worker-threads", "100000"]);
        assert!(
            text.contains("runtime_worker_threads") && text.contains("Must be at most"),
            "{text}"
        );
        let text = refusal(&["--rdma-listen-ip", "999.1.1.1", "--mm-pixel-rdma"]);
        assert!(
            text.contains("rdma_listen_ip")
                && text.contains("999.1.1.1")
                && text.contains("expected an IP address"),
            "{text}"
        );
        cli_args_from(&[
            "--runtime-worker-threads",
            "1",
            "--rdma-listen-ip",
            "10.0.0.7",
            "--mm-pixel-rdma",
        ])
        .to_router_config(vec![], vec![])
        .unwrap()
        .validate()
        .unwrap();
    }

    /// The flag's help states the ceiling the validator refuses above and
    /// the multiple of the CPUs the start-up warns above, as the constants
    /// hold them.
    #[test]
    fn the_runtime_flag_help_names_the_bound() {
        use clap::CommandFactory;
        let help = Cli::command().render_long_help().to_string();
        let help = help.split_whitespace().collect::<Vec<_>>().join(" ");
        let ceiling = format!(
            "from 1 to {} on every host",
            crate::config::RUNTIME_WORKER_THREADS_CEILING
        );
        let advised = format!(
            "above {} x the CPUs available to the process starts with a warning",
            crate::config::RUNTIME_WORKER_THREADS_PER_CPU
        );
        assert!(help.contains(&ceiling) && help.contains(&advised), "{help}");
    }

    /// Over ZMQ, `--backend` pins the startup workers' runtime (the shared
    /// EngineCore handshake cannot be probed for a wire protocol). The pin must
    /// reach `RouterConfig` and survive nesting into
    /// `ServerConfig.router_config` — two-path config-plumbing guard.
    #[test]
    fn zmq_backend_pins_startup_worker_runtime_in_both_configs() {
        let cli = cli_args_from(&[
            "--backend",
            "tokenspeed",
            "--worker-urls",
            "ipc:///tmp/smg-zmq/engine-0",
        ]);

        let router_config = cli.to_router_config(vec![], vec![]).unwrap();
        assert_eq!(router_config.connection_mode, ConnectionMode::Zmq);
        assert_eq!(
            router_config.startup_worker_runtime_type,
            Some(RuntimeType::TokenSpeed),
            "--backend tokenspeed must pin the ZMQ startup worker runtime"
        );

        let server_config = cli.to_server_config(router_config).unwrap();
        assert_eq!(
            server_config.router_config.startup_worker_runtime_type,
            Some(RuntimeType::TokenSpeed),
            "the runtime pin must survive into ServerConfig via to_server_config"
        );

        let sglang = cli_args_from(&[
            "--backend",
            "sglang",
            "--worker-urls",
            "ipc:///tmp/smg-zmq/engine-0",
        ]);
        assert_eq!(
            sglang
                .to_router_config(vec![], vec![])
                .unwrap()
                .startup_worker_runtime_type,
            Some(RuntimeType::Sglang),
            "--backend sglang must pin the ZMQ startup worker runtime"
        );
    }

    /// The runtime pin only disambiguates the ZMQ wire protocol: gRPC (and
    /// HTTP) workers keep backend auto-detection even when `--backend` names an
    /// engine, and a ZMQ deployment without `--backend` stays unpinned
    /// (the registration's ZMQ label step applies its vLLM default).
    #[test]
    fn startup_worker_runtime_stays_unpinned_off_the_zmq_path() {
        let grpc = cli_args_from(&[
            "--backend",
            "tokenspeed",
            "--worker-urls",
            "grpc://localhost:30001",
        ]);
        let router_config = grpc.to_router_config(vec![], vec![]).unwrap();
        assert_eq!(router_config.connection_mode, ConnectionMode::Grpc);
        assert_eq!(router_config.startup_worker_runtime_type, None);

        let zmq_no_backend = cli_args_from(&["--worker-urls", "ipc:///tmp/smg-zmq/engine-0"]);
        let router_config = zmq_no_backend.to_router_config(vec![], vec![]).unwrap();
        assert_eq!(router_config.connection_mode, ConnectionMode::Zmq);
        assert_eq!(router_config.startup_worker_runtime_type, None);

        let zmq_vllm = cli_args_from(&[
            "--backend",
            "vllm",
            "--worker-urls",
            "ipc:///tmp/smg-zmq/engine-0",
        ]);
        let router_config = zmq_vllm.to_router_config(vec![], vec![]).unwrap();
        assert_eq!(
            router_config.startup_worker_runtime_type,
            Some(RuntimeType::Vllm)
        );
    }

    /// The shared `--cache-boundaries` flag must also reach the prefix_hash
    /// policy's resolved copy (the shared-field flow is covered by
    /// `cache_index_flags_flow_into_both_configs`).
    #[test]
    fn cache_boundaries_flow_into_prefix_hash_policy() {
        let cli = cli_args_from(&[
            "--policy",
            "prefix_hash",
            "--cache-boundaries",
            "2048,8192,32768",
        ]);

        let router_config = cli.to_router_config(vec![], vec![]).unwrap();
        match &router_config.policy {
            PolicyConfig::PrefixHash {
                cache_boundaries, ..
            } => assert_eq!(cache_boundaries, &vec![2048, 8192, 32768]),
            other => panic!("expected prefix_hash policy, got {other:?}"),
        }

        let defaults = cli_args_from(&["--policy", "prefix_hash"])
            .to_router_config(vec![], vec![])
            .unwrap();
        match &defaults.policy {
            PolicyConfig::PrefixHash {
                cache_boundaries, ..
            } => assert!(cache_boundaries.is_empty()),
            other => panic!("expected prefix_hash policy, got {other:?}"),
        }
    }

    #[test]
    fn non_ascending_cache_boundaries_are_rejected() {
        for bad in ["8192,2048", "0,2048", "2048,2048"] {
            let cli = cli_args_from(&["--cache-boundaries", bad]);
            assert!(
                matches!(
                    cli.to_router_config(vec![], vec![]),
                    Err(ConfigError::InvalidValue { ref field, .. })
                        if field == "cache_boundaries"
                ),
                "--cache-boundaries {bad} should be rejected"
            );
        }
    }

    #[test]
    fn conflicting_model_aliases_are_rejected() {
        let cli = cli_args_from(&["--model-alias", "x=a", "--model-alias", "x=b"]);

        assert!(matches!(
            cli.to_router_config(vec![], vec![]),
            Err(ConfigError::InvalidValue { field, reason, .. })
                if field == "model_alias" && reason == "Alias maps to both 'a' and 'b'"
        ));
    }

    // ==================== Secret sources ====================

    /// An environment lookup over a table: no test here touches the
    /// process environment.
    fn env_of<'a>(
        vars: &'a [(&'a str, &'a str)],
    ) -> impl Fn(&str) -> ConfigResult<Option<String>> + 'a {
        move |name| {
            Ok(vars
                .iter()
                .find(|(var, _)| *var == name)
                .map(|(_, value)| (*value).to_string()))
        }
    }

    fn resolved(args: &[&str], vars: &[(&str, &str)]) -> ConfigResult<CliArgs> {
        let mut cli = cli_args_from(args);
        cli.resolve_secret_sources(&env_of(vars))?;
        Ok(cli)
    }

    /// Every secret is read from its environment variable when its flag is
    /// absent, the tenant entries split at ',' and at line ends with the
    /// whitespace around them dropped, and the built configuration carries
    /// the values; the record names the environment as the source.
    #[test]
    fn secrets_are_read_from_the_environment_when_the_flags_are_absent() {
        let vars = [
            ("SMG_API_KEY", "env-shared-key"),
            (
                "SMG_TENANT_API_KEYS",
                "red:env-red, blue:env-blue\n green:env-green ,",
            ),
            (
                "SMG_POSTGRES_DB_URL",
                "postgresql://u:env-pg-pass@db.example:5432/smg",
            ),
            (
                "SMG_REDIS_URL",
                "redis://:env-redis-pass@cache.example:6379/0",
            ),
            (
                "CONTROL_PLANE_API_KEYS",
                "ops:Ops:admin:env-ops-key, ro:Read:user:env-ro-key",
            ),
        ];

        let cli = resolved(&["--history-backend", "postgres"], &vars).expect("resolves");
        assert_eq!(cli.integrations.api_key.as_deref(), Some("env-shared-key"));
        assert_eq!(
            cli.integrations.tenant_api_keys,
            vec!["red:env-red", "blue:env-blue", "green:env-green"]
        );
        assert_eq!(
            cli.integrations.control_plane_api_keys,
            vec!["ops:Ops:admin:env-ops-key", "ro:Read:user:env-ro-key"]
        );
        assert_eq!(
            cli.integrations.postgres_db_url.as_deref(),
            Some("postgresql://u:env-pg-pass@db.example:5432/smg")
        );
        assert_eq!(
            cli.integrations.secret_sources,
            SecretSources {
                api_key: Some(SecretSource::Environment),
                tenant_api_keys: Some((SecretSource::Environment, 3)),
                control_plane_api_keys: Some((SecretSource::Environment, 2)),
                postgres_db_url: Some(SecretSource::Environment),
                redis_url: None,
            }
        );
        let control_plane = cli
            .build_control_plane_auth_config()
            .expect("the resolved entries build the control-plane configuration");
        assert_eq!(
            control_plane
                .api_keys
                .iter()
                .map(|entry| entry.id.as_str())
                .collect::<Vec<_>>(),
            vec!["ops", "ro"]
        );
        let config = cli
            .to_router_config(vec![], vec![])
            .expect("the resolved secrets build a configuration");
        assert_eq!(config.api_key.as_deref(), Some("env-shared-key"));
        assert_eq!(
            config
                .tenant_api_keys
                .iter()
                .map(|entry| (entry.tenant_id.as_str(), entry.key.as_str()))
                .collect::<Vec<_>>(),
            vec![
                ("red", "env-red"),
                ("blue", "env-blue"),
                ("green", "env-green")
            ]
        );
        assert_eq!(
            config.postgres.expect("a postgres store").db_url,
            "postgresql://u:env-pg-pass@db.example:5432/smg"
        );

        let cli = resolved(&["--history-backend", "redis"], &vars).expect("resolves");
        assert_eq!(
            cli.integrations.redis_url.as_deref(),
            Some("redis://:env-redis-pass@cache.example:6379/0")
        );
        assert_eq!(
            cli.integrations.secret_sources.redis_url,
            Some(SecretSource::Environment)
        );
        assert_eq!(cli.integrations.secret_sources.postgres_db_url, None);
        let config = cli.to_router_config(vec![], vec![]).expect("builds");
        assert_eq!(
            config.redis.expect("a redis store").url,
            "redis://:env-redis-pass@cache.example:6379/0"
        );
    }

    /// A value from the environment is trimmed as a file's content is: a
    /// Secret made from a file carries the editor's trailing newline into
    /// the variable, and no header could carry such a key.
    #[test]
    fn a_value_from_the_environment_is_trimmed_like_a_file() {
        let vars = [
            ("SMG_API_KEY", "env-shared-key\n"),
            (
                "SMG_POSTGRES_DB_URL",
                " postgresql://u:env-pg-pass@db.example:5432/smg\n",
            ),
        ];
        let cli = resolved(&["--history-backend", "postgres"], &vars).expect("resolves");
        assert_eq!(cli.integrations.api_key.as_deref(), Some("env-shared-key"));
        assert_eq!(
            cli.integrations.postgres_db_url.as_deref(),
            Some("postgresql://u:env-pg-pass@db.example:5432/smg")
        );
    }

    /// A variable set to bytes that are not UTF-8 is refused by name, not
    /// read as unset: the gateway would otherwise start with no serving key
    /// where the operator set one.
    #[test]
    fn a_variable_that_is_not_utf8_is_refused_not_passed_over() {
        assert_eq!(
            secrets::env_value("SMG_API_KEY", None).expect("unset"),
            None
        );
        assert_eq!(
            secrets::env_value("SMG_API_KEY", Some("k".into())).expect("set"),
            Some("k".to_string())
        );
        #[cfg(unix)]
        {
            use std::os::unix::ffi::OsStringExt;
            let raw = std::ffi::OsString::from_vec(vec![b'k', 0xff, b'y']);
            let err = secrets::env_value("SMG_API_KEY", Some(raw)).expect_err("not UTF-8");
            assert!(
                matches!(&err, ConfigError::InvalidValue { field, value, .. }
                    if field == "SMG_API_KEY" && value == "<not UTF-8>"),
                "{err}"
            );
        }
        let refusing = |name: &str| -> ConfigResult<Option<String>> {
            if name == "SMG_API_KEY" {
                Err(ConfigError::InvalidValue {
                    field: name.to_string(),
                    value: "<not UTF-8>".to_string(),
                    reason: "set, but its value is not UTF-8".to_string(),
                })
            } else {
                Ok(None)
            }
        };
        let mut cli = cli_args_from(&[]);
        let err = cli.resolve_secret_sources(&refusing).expect_err("refused");
        assert!(
            matches!(&err, ConfigError::InvalidValue { field, .. } if field == "SMG_API_KEY"),
            "{err}"
        );
        assert_eq!(cli.integrations.api_key, None);
    }

    /// The command line beats the environment for every secret, and the
    /// record says so.
    #[test]
    fn the_command_line_beats_the_environment() {
        let vars = [
            ("SMG_API_KEY", "env-shared-key"),
            ("SMG_TENANT_API_KEYS", "red:env-red"),
            ("CONTROL_PLANE_API_KEYS", "ops:Ops:admin:env-ops-key"),
            (
                "SMG_POSTGRES_DB_URL",
                "postgresql://u:env@db.example:5432/smg",
            ),
        ];
        let cli = resolved(
            &[
                "--api-key",
                "flag-shared-key",
                "--tenant-api-key",
                "blue:flag-blue",
                "--control-plane-api-keys",
                "ci:CI:admin:flag-ci-key",
                "--history-backend",
                "postgres",
                "--postgres-db-url",
                "postgresql://u:flag@db.example:5432/smg",
            ],
            &vars,
        )
        .expect("resolves");

        assert_eq!(cli.integrations.api_key.as_deref(), Some("flag-shared-key"));
        assert_eq!(cli.integrations.tenant_api_keys, vec!["blue:flag-blue"]);
        assert_eq!(
            cli.integrations.control_plane_api_keys,
            vec!["ci:CI:admin:flag-ci-key"]
        );
        assert_eq!(
            cli.integrations.postgres_db_url.as_deref(),
            Some("postgresql://u:flag@db.example:5432/smg")
        );
        assert_eq!(
            cli.integrations.secret_sources,
            SecretSources {
                api_key: Some(SecretSource::Flag),
                tenant_api_keys: Some((SecretSource::Flag, 1)),
                control_plane_api_keys: Some((SecretSource::Flag, 1)),
                postgres_db_url: Some(SecretSource::Flag),
                redis_url: None,
            }
        );
    }

    /// Without a source, nothing is set and nothing is recorded.
    #[test]
    fn without_a_source_no_secret_is_set() {
        let cli = resolved(&["--history-backend", "postgres"], &[]).expect("resolves");

        assert_eq!(cli.integrations.api_key, None);
        assert!(cli.integrations.tenant_api_keys.is_empty());
        assert!(cli.integrations.control_plane_api_keys.is_empty());
        assert_eq!(cli.integrations.postgres_db_url, None);
        assert_eq!(cli.integrations.redis_url, None);
        assert_eq!(cli.integrations.secret_sources, SecretSources::default());
        assert!(!cli.integrations.secret_sources.any());
    }

    /// A secret file is read whole with its trailing newline dropped, a
    /// tenant key file one entry per line with blank and comment lines
    /// skipped; the file is named by its flag or by its environment
    /// variable, and the record names the file as the source.
    #[test]
    fn secrets_are_read_from_files() {
        let dir = tempfile::tempdir().expect("tempdir");
        let api_key = dir.path().join("api-key");
        let tenants = dir.path().join("tenants");
        let pg = dir.path().join("pg-url");
        let redis = dir.path().join("redis-url");
        let operators = dir.path().join("control-plane-keys");
        std::fs::write(&api_key, "file-shared-key\n").unwrap();
        std::fs::write(
            &operators,
            "# the operators\n\nops:Ops:admin:file-ops-key\r\n  ro:Read:user:file-ro-key  \n",
        )
        .unwrap();
        std::fs::write(
            &tenants,
            "# the tenants\r\n\nred:file-red\r\n  blue : file-blue  \n\n# trailing comment\n",
        )
        .unwrap();
        std::fs::write(&pg, "postgresql://u:file-pg@db.example:5432/smg").unwrap();
        std::fs::write(&redis, "  redis://:file-redis@cache.example:6379/1\n\n").unwrap();
        let (api_key, tenants, pg, redis, operators) = (
            api_key.to_str().unwrap(),
            tenants.to_str().unwrap(),
            pg.to_str().unwrap(),
            redis.to_str().unwrap(),
            operators.to_str().unwrap(),
        );

        let by_flag = resolved(
            &[
                "--api-key-file",
                api_key,
                "--tenant-api-keys-file",
                tenants,
                "--control-plane-api-keys-file",
                operators,
                "--history-backend",
                "postgres",
                "--postgres-db-url-file",
                pg,
            ],
            &[],
        )
        .expect("resolves");
        assert_eq!(
            by_flag.integrations.api_key.as_deref(),
            Some("file-shared-key")
        );
        assert_eq!(
            by_flag.integrations.tenant_api_keys,
            vec!["red:file-red", "blue : file-blue"]
        );
        assert_eq!(
            by_flag.integrations.control_plane_api_keys,
            vec!["ops:Ops:admin:file-ops-key", "ro:Read:user:file-ro-key"]
        );
        assert_eq!(
            by_flag.integrations.postgres_db_url.as_deref(),
            Some("postgresql://u:file-pg@db.example:5432/smg")
        );
        assert_eq!(
            by_flag.integrations.secret_sources,
            SecretSources {
                api_key: Some(SecretSource::File),
                tenant_api_keys: Some((SecretSource::File, 2)),
                control_plane_api_keys: Some((SecretSource::File, 2)),
                postgres_db_url: Some(SecretSource::File),
                redis_url: None,
            }
        );
        let control_plane = by_flag
            .build_control_plane_auth_config()
            .expect("the file's entries build the control-plane configuration");
        assert_eq!(control_plane.api_keys.len(), 2);
        assert_eq!(control_plane.api_keys[1].id, "ro");
        let config = by_flag.to_router_config(vec![], vec![]).expect("builds");
        assert_eq!(
            config
                .tenant_api_keys
                .iter()
                .map(|entry| (entry.tenant_id.as_str(), entry.key.as_str()))
                .collect::<Vec<_>>(),
            vec![("red", "file-red"), ("blue", "file-blue")]
        );

        let by_env = resolved(
            &["--history-backend", "redis"],
            &[
                ("SMG_API_KEY_FILE", api_key),
                ("SMG_TENANT_API_KEYS_FILE", tenants),
                ("CONTROL_PLANE_API_KEYS_FILE", operators),
                ("SMG_REDIS_URL_FILE", redis),
            ],
        )
        .expect("resolves");
        assert_eq!(
            by_env.integrations.api_key.as_deref(),
            Some("file-shared-key")
        );
        assert_eq!(by_env.integrations.tenant_api_keys.len(), 2);
        assert_eq!(by_env.integrations.control_plane_api_keys.len(), 2);
        assert_eq!(
            by_env.integrations.redis_url.as_deref(),
            Some("redis://:file-redis@cache.example:6379/1")
        );
        assert_eq!(
            by_env.integrations.secret_sources,
            SecretSources {
                api_key: Some(SecretSource::File),
                tenant_api_keys: Some((SecretSource::File, 2)),
                control_plane_api_keys: Some((SecretSource::File, 2)),
                postgres_db_url: None,
                redis_url: Some(SecretSource::File),
            }
        );
    }

    /// A value (from the flag or the environment) and a file for the same
    /// secret are refused, whichever way each is given; the refusal names
    /// the four sources and carries no value.
    #[test]
    fn a_value_and_a_file_for_one_secret_are_refused() {
        let dir = tempfile::tempdir().expect("tempdir");
        let file = dir.path().join("secret");
        std::fs::write(&file, "file-secret").unwrap();
        let file = file.to_str().unwrap();
        let backend = ["--history-backend", "redis"];
        /// The command line, the environment and the flag the refusal names.
        type Case<'a> = (Vec<&'a str>, Vec<(&'a str, &'a str)>, &'a str);
        let cases: Vec<Case> = vec![
            (
                vec!["--api-key", "flag-secret", "--api-key-file", file],
                vec![],
                "--api-key",
            ),
            (
                vec!["--api-key", "flag-secret"],
                vec![("SMG_API_KEY_FILE", file)],
                "--api-key",
            ),
            (
                vec![],
                vec![("SMG_API_KEY", "env-secret"), ("SMG_API_KEY_FILE", file)],
                "--api-key",
            ),
            (
                vec!["--api-key-file", file],
                vec![("SMG_API_KEY", "env-secret")],
                "--api-key",
            ),
            (
                vec![
                    "--tenant-api-key",
                    "red:flag-secret",
                    "--tenant-api-keys-file",
                    file,
                ],
                vec![],
                "--tenant-api-key",
            ),
            (
                vec!["--tenant-api-keys-file", file],
                vec![("SMG_TENANT_API_KEYS", "red:env-secret")],
                "--tenant-api-key",
            ),
            (
                vec![
                    "--control-plane-api-keys",
                    "ci:CI:admin:flag-secret",
                    "--control-plane-api-keys-file",
                    file,
                ],
                vec![],
                "--control-plane-api-keys",
            ),
            (
                vec!["--control-plane-api-keys-file", file],
                vec![("CONTROL_PLANE_API_KEYS", "ci:CI:admin:env-secret")],
                "--control-plane-api-keys",
            ),
            (
                vec![
                    "--history-backend",
                    "postgres",
                    "--postgres-db-url",
                    "postgresql://u:flag-secret@db.example/smg",
                    "--postgres-db-url-file",
                    file,
                ],
                vec![],
                "--postgres-db-url",
            ),
            (
                backend.to_vec(),
                vec![
                    ("SMG_REDIS_URL", "redis://:env-secret@cache.example/0"),
                    ("SMG_REDIS_URL_FILE", file),
                ],
                "--redis-url",
            ),
        ];
        for (args, vars, flag) in cases {
            let err = resolved(&args, &vars).expect_err(&format!("{args:?} {vars:?}"));
            let text = err.to_string();
            assert!(
                matches!(err, ConfigError::IncompatibleConfig { .. }),
                "{args:?}: {text}"
            );
            let file_flag = if flag == "--tenant-api-key" {
                "--tenant-api-keys-file".to_string()
            } else {
                format!("{flag}-file")
            };
            for named in [flag, file_flag.as_str()] {
                assert!(
                    text.contains(named),
                    "{args:?}: {named} missing from {text}"
                );
            }
            assert!(
                text.contains("SMG_") || text.contains("CONTROL_PLANE_API_KEYS"),
                "{args:?}: {text}"
            );
            for secret in ["flag-secret", "env-secret", "file-secret"] {
                assert!(!text.contains(secret), "{args:?}: {text}");
            }
        }
    }

    /// A file that is missing, empty, or holds more than one value where
    /// one is expected, and a tenant key file without an entry, are
    /// refused under the file flag's name with the path; the content is
    /// never in the message.
    #[test]
    fn secret_files_that_cannot_be_used_are_refused_by_path() {
        let dir = tempfile::tempdir().expect("tempdir");
        let missing = dir.path().join("missing");
        let empty = dir.path().join("empty");
        let two_lines = dir.path().join("two-lines");
        let comments_only = dir.path().join("comments-only");
        std::fs::write(&empty, "\n").unwrap();
        std::fs::write(&two_lines, "first-secret\nsecond-secret\n").unwrap();
        std::fs::write(&comments_only, "# nothing here\n\n").unwrap();
        let path = |p: &Path| p.to_str().unwrap().to_string();
        let cases: Vec<(Vec<String>, &str, &str)> = vec![
            (
                vec!["--api-key-file".into(), path(&missing)],
                "api-key-file",
                "cannot be read",
            ),
            (
                vec!["--api-key-file".into(), path(&empty)],
                "api-key-file",
                "is empty",
            ),
            (
                vec!["--api-key-file".into(), path(&two_lines)],
                "api-key-file",
                "more than one line",
            ),
            (
                vec!["--tenant-api-keys-file".into(), path(&comments_only)],
                "tenant-api-keys-file",
                "holds no entry",
            ),
            (
                vec!["--tenant-api-keys-file".into(), path(&missing)],
                "tenant-api-keys-file",
                "cannot be read",
            ),
            (
                vec!["--control-plane-api-keys-file".into(), path(&comments_only)],
                "control-plane-api-keys-file",
                "holds no entry",
            ),
            (
                vec!["--control-plane-api-keys-file".into(), path(&missing)],
                "control-plane-api-keys-file",
                "cannot be read",
            ),
            (
                vec![
                    "--history-backend".into(),
                    "postgres".into(),
                    "--postgres-db-url-file".into(),
                    path(&two_lines),
                ],
                "postgres-db-url-file",
                "more than one line",
            ),
            (
                vec![
                    "--history-backend".into(),
                    "redis".into(),
                    "--redis-url-file".into(),
                    path(&missing),
                ],
                "redis-url-file",
                "cannot be read",
            ),
        ];
        for (args, field, reason) in cases {
            let argv: Vec<&str> = args.iter().map(String::as_str).collect();
            let err = resolved(&argv, &[]).expect_err(&args.join(" "));
            let text = err.to_string();
            match &err {
                ConfigError::InvalidValue {
                    field: named,
                    value,
                    reason: why,
                } => {
                    assert_eq!(named, field, "{text}");
                    assert!(value.starts_with(dir.path().to_str().unwrap()), "{text}");
                    assert!(why.contains(reason), "{text}");
                }
                other => panic!("{}: {other}", args.join(" ")),
            }
            assert!(!text.contains("first-secret"), "{text}");
        }
    }

    /// A tenant source that is set but holds no entry is refused: it was
    /// meant to close the serving routes. A malformed entry from the
    /// environment is refused where a flag's is, without an echo.
    #[test]
    fn tenant_entries_from_the_environment_are_checked_like_the_flags() {
        let err = resolved(&[], &[("SMG_TENANT_API_KEYS", " , \n")]).expect_err("no entry");
        assert!(
            matches!(&err, ConfigError::InvalidValue { field, .. } if field == "SMG_TENANT_API_KEYS"),
            "{err}"
        );

        let cli = resolved(&[], &[("SMG_TENANT_API_KEYS", "no-separator-secret")])
            .expect("the shape is checked by the parser");
        let err = cli
            .to_router_config(vec![], vec![])
            .expect_err("a tenant entry without ':' is refused");
        let text = err.to_string();
        assert!(text.contains("tenant-api-key"), "{text}");
        assert!(!text.contains("no-separator-secret"), "{text}");
    }

    /// A store URL source is read for the selected history backend alone:
    /// a PostgreSQL URL file named in the environment of a start on the
    /// memory backend is not opened, and the record does not name it.
    #[test]
    fn store_urls_are_resolved_for_the_selected_backend_alone() {
        let vars = [
            ("SMG_POSTGRES_DB_URL_FILE", "/nonexistent/pg-url"),
            ("SMG_REDIS_URL_FILE", "/nonexistent/redis-url"),
        ];

        let cli = resolved(&[], &vars).expect("the memory backend reads no store URL");
        assert_eq!(cli.integrations.postgres_db_url, None);
        assert_eq!(cli.integrations.redis_url, None);
        assert_eq!(cli.integrations.secret_sources, SecretSources::default());

        let err = resolved(&["--history-backend", "postgres"], &vars).expect_err("opened");
        assert!(
            matches!(&err, ConfigError::InvalidValue { field, .. } if field == "postgres-db-url-file"),
            "{err}"
        );
        let err = resolved(&["--history-backend", "redis"], &vars).expect_err("opened");
        assert!(
            matches!(&err, ConfigError::InvalidValue { field, .. } if field == "redis-url-file"),
            "{err}"
        );
    }

    /// The sources travel into the server configuration, for the start-up
    /// record.
    #[test]
    fn the_secret_sources_reach_the_server_config() {
        let dir = tempfile::tempdir().expect("tempdir");
        let api_key = dir.path().join("api-key");
        std::fs::write(&api_key, "file-shared-key\n").unwrap();

        let cli = resolved(
            &["--api-key-file", api_key.to_str().unwrap()],
            &[("SMG_TENANT_API_KEYS", "red:env-red")],
        )
        .expect("resolves");
        let server_config = cli.configure(vec![], vec![]).expect("configures");

        assert_eq!(
            server_config.secret_sources,
            SecretSources {
                api_key: Some(SecretSource::File),
                tenant_api_keys: Some((SecretSource::Environment, 1)),
                control_plane_api_keys: None,
                postgres_db_url: None,
                redis_url: None,
            }
        );
        assert_eq!(
            server_config.router_config.api_key.as_deref(),
            Some("file-shared-key")
        );
    }

    /// `--help` names the environment variables and the file flags of the
    /// secrets, and the variables clap reads itself are declared with their
    /// values hidden, so a set one never shows. Asserted on the command's
    /// arguments rather than by setting the variables: the other tests of
    /// this module parse through clap in parallel and would read them.
    #[test]
    fn the_help_names_the_sources_and_hides_the_values() {
        use clap::CommandFactory;

        let mut command = Cli::command();
        let id = "oracle_password";
        let arg = command
            .get_arguments()
            .find(|arg| arg.get_id().as_str() == id)
            .unwrap_or_else(|| panic!("{id} is an argument"));
        assert!(
            arg.is_hide_env_values_set(),
            "{id} would show its environment value in the help"
        );
        let help = command.render_long_help().to_string();

        for named in [
            "SMG_API_KEY",
            "--api-key-file",
            "SMG_API_KEY_FILE",
            "SMG_TENANT_API_KEYS",
            "--tenant-api-keys-file",
            "SMG_POSTGRES_DB_URL",
            "--postgres-db-url-file",
            "SMG_REDIS_URL",
            "--redis-url-file",
            "[env: ATP_PASSWORD]",
            "CONTROL_PLANE_API_KEYS",
            "--control-plane-api-keys-file",
            "CONTROL_PLANE_API_KEYS_FILE",
        ] {
            assert!(help.contains(named), "{named} missing from the help");
        }
        assert!(!help.contains("hunter2"), "a value in the help:\n{help}");
    }

    /// The three start-up bounds hold for every worker the gateway starts
    /// with, so the help lists them with the worker settings and not under
    /// the disaggregation heading.
    #[test]
    fn the_worker_start_up_bounds_are_listed_under_worker_configuration() {
        use clap::CommandFactory;

        let command = Cli::command();
        for id in [
            "worker_startup_timeout_secs",
            "worker_startup_delay",
            "worker_startup_check_interval",
        ] {
            let arg = command
                .get_arguments()
                .find(|arg| arg.get_id().as_str() == id)
                .unwrap_or_else(|| panic!("{id} is an argument"));
            assert_eq!(
                arg.get_help_heading(),
                Some("Worker Configuration"),
                "{id} is listed under another heading"
            );
        }
    }

    /// The listener settings the server reads (the bind host and port, the
    /// probe port, the body limit, the request timeout, the request-id
    /// headers, the runtime size) live on the router configuration the
    /// server configuration nests: the value the validator checked is the
    /// one the listeners bind.
    #[test]
    fn the_server_configuration_reads_its_listener_settings_from_the_router_configuration() {
        let cli = cli_args_from(&[
            "--host",
            "127.0.0.1",
            "--port",
            "31234",
            "--health-check-port",
            "31235",
            "--max-payload-size",
            "4096",
            "--request-timeout-secs",
            "7",
            "--request-id-headers",
            "x-trace-id",
            "--runtime-worker-threads",
            "2",
        ]);
        let server_config = cli.configure(vec![], vec![]).expect("configures");
        let listener = &server_config.router_config;
        assert_eq!(
            (listener.host.as_str(), listener.port),
            ("127.0.0.1", 31234)
        );
        assert_eq!(listener.health_check_port, Some(31235));
        assert_eq!(listener.max_payload_size, 4096);
        assert_eq!(listener.request_timeout_secs, 7);
        assert_eq!(
            listener.request_id_headers.as_deref(),
            Some(&["x-trace-id".to_string()][..])
        );
        assert_eq!(listener.runtime_worker_threads, Some(2));
    }

    /// Observe real scheduler-file opens through the original configure path.
    /// Keep the fixture on an anonymous inode so unrelated traversal of named
    /// temporary files cannot open it. CLOEXEC keeps its owner descriptor out
    /// of the subprocesses other CLI tests start in the same test process.
    #[cfg(target_os = "linux")]
    fn scheduler_read_events_after_configuration(
        configure_calls: usize,
    ) -> (usize, usize, Vec<u32>) {
        use std::{io::Write, mem::MaybeUninit, os::fd::AsRawFd};

        use rustix::fs::{
            inotify::{self, CreateFlags, ReadFlags, WatchFlags},
            memfd_create, MemfdFlags,
        };

        let mut scheduler_file = std::fs::File::from(
            memfd_create("smg-scheduler-config-read-oracle", MemfdFlags::CLOEXEC).unwrap(),
        );
        scheduler_file.write_all(b"{}\n").unwrap();
        assert!(scheduler_file.metadata().unwrap().is_file());
        let scheduler = format!("/proc/self/fd/{}", scheduler_file.as_raw_fd());
        let watch = inotify::init(CreateFlags::NONBLOCK | CreateFlags::CLOEXEC).unwrap();
        inotify::add_watch(
            &watch,
            scheduler.as_str(),
            WatchFlags::OPEN | WatchFlags::CLOSE_NOWRITE,
        )
        .unwrap();

        let cli = cli_args_from(&[
            "--priority-scheduler-enabled",
            "--priority-scheduler-config",
            scheduler.as_str(),
        ]);
        for _ in 0..configure_calls {
            cli.configure(vec![], vec![]).expect("configures");
        }

        // Count and drain every event. OPEN prevents identical queued CLOSE
        // events from coalescing when the witness configures twice.
        let mut buf = [MaybeUninit::<u8>::uninit(); 4096];
        let mut events = inotify::Reader::new(&watch, &mut buf);
        let mut reads = 0;
        let mut opens = 0;
        let mut observed_events = Vec::new();
        loop {
            match events.next() {
                Ok(event) => {
                    let flags = event.events();
                    // Keep a bounded diagnostic prefix, but count and drain every event.
                    if observed_events.len() < 32 {
                        observed_events.push(flags.bits());
                    }
                    if flags.contains(ReadFlags::OPEN) {
                        opens += 1;
                    }
                    if flags.contains(ReadFlags::CLOSE_NOWRITE) {
                        reads += 1;
                    }
                }
                Err(rustix::io::Errno::WOULDBLOCK) => break,
                Err(error) => panic!("reading the inotify events: {error}"),
            }
        }
        (reads, opens, observed_events)
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn configure_reads_the_scheduler_file_once() {
        let (reads, opens, observed_events) = scheduler_read_events_after_configuration(1);
        assert_eq!(
            reads, 1,
            "configure read the scheduler file {reads} times; observed {opens} opens; \
             event flag prefix {observed_events:?}"
        );
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn scheduler_read_observer_detects_repeated_configuration() {
        let (reads, opens, observed_events) = scheduler_read_events_after_configuration(2);
        assert_eq!(
            reads, 2,
            "two configurations must read twice; observed {reads} closes and {opens} opens; \
             event flag prefix {observed_events:?}"
        );
        assert_eq!(
            opens, 2,
            "two configurations must open twice; event flag prefix {observed_events:?}"
        );
    }
}

#[cfg(test)]
#[path = "../../tests/unit/cli/warning_rows_tests.rs"]
mod warning_rows_tests;

#[cfg(test)]
#[path = "../../tests/unit/cli/check_policy_spec_tests.rs"]
mod check_policy_spec_tests;
