#[cfg(test)]
use std::net::{IpAddr, Ipv4Addr, SocketAddr};
use std::{
    borrow::Cow,
    collections::HashMap,
    sync::{atomic::Ordering, Arc},
    time::Duration,
};

use llm_tokenizer::{
    cache::{cache_activity_stats, CacheActivityStats},
    decode_activity_stats, encode_fallbacks, encode_path_loads,
};
use metrics::{counter, describe_counter, describe_gauge, describe_histogram, gauge, histogram};
use metrics_exporter_prometheus::{
    DistributionBuilder, Matcher, PrometheusBuilder, PrometheusHandle,
};
use metrics_util::parse_quantiles;
use parking_lot::Mutex;
use smg_external_router::metrics::Metrics as RouterMetrics;
pub use smg_external_router::metrics::{
    bool_to_static_str, error_reason_from_status, intern_model_label, intern_tool_label,
    metrics_labels, STREAMING_FALSE, STREAMING_TRUE,
};
use smg_grand_central::engine::{
    DecisionEngine, InProcess, ShadowKind, ShadowSide, POLICY_FAULTS_HELP, POLICY_FAULTS_TOTAL,
    POLICY_FAULT_KINDS,
};
use smg_worker::metrics::{
    series as worker_series,
    series::{WorkerSeries, WorkerSeriesRecorder},
    writers::{
        describe_series as describe_worker_series, intern_string, KV_EVENT_APPLY_SECONDS,
        KV_EVENT_LAG_SECONDS,
    },
};

use crate::{
    config::{ConfigError, ConfigResult},
    policies::selection_tag::PickClass,
    routers::grpc::regular::symphony::telemetry as symphony_telemetry,
};

/// Per-thread handles for the gateway's per-request metrics. The worker
/// keeps its own caches in `smg_worker::metrics::writers`. Both use the
/// worker crate's helpers and installed flag.
mod handles {
    use std::{
        cell::{OnceCell, RefCell},
        collections::HashMap,
        hash::Hash,
        sync::{
            atomic::{AtomicU64, Ordering},
            Arc,
        },
        thread::LocalKey,
    };

    use metrics::{Counter, Gauge, Histogram};
    use rustc_hash::FxHashMap;
    #[cfg(test)]
    pub(super) use smg_external_router::metrics::handles::force_on_this_thread;
    pub(super) use smg_external_router::metrics::handles::{
        is_sentinel, keep_handles, nested, recorder_installed, with_handle, with_model_handle,
        ByLabels, MAX_KEPT_PER_MAP,
    };

    use super::{intern_model_label, intern_string, PickClass};

    /// Only the matched path is computed per request here. The gateway owns it, so we use FxHash.
    pub(super) type ByPath<H> = FxHashMap<String, H>;
    pub(super) type ByMethodAndPath<H> = FxHashMap<&'static str, ByPath<H>>;
    /// Key by matched path, status, then error code. Keep the standard hasher for error codes
    /// because response middleware can pass through a worker's code.
    pub(super) type ByPathStatusAndError =
        FxHashMap<String, FxHashMap<u16, HashMap<String, Counter>>>;

    #[derive(Clone, Copy, PartialEq, Eq, Hash)]
    pub(super) struct StreamLabels {
        pub(super) router_type: &'static str,
        pub(super) backend_type: &'static str,
        pub(super) endpoint: &'static str,
    }

    #[derive(Clone, Copy, PartialEq, Eq, Hash)]
    pub(super) struct SelectionLabels {
        pub(super) worker_type: &'static str,
        pub(super) connection_mode: &'static str,
        pub(super) policy: &'static str,
    }

    /// Create each series on its first observation so unused series stay absent.
    #[derive(Default)]
    pub(super) struct StreamHandles {
        pub(super) ttft: OnceCell<Histogram>,
        pub(super) dispatch_wait: OnceCell<Histogram>,
        pub(super) dispatch_wait_after_body: OnceCell<Histogram>,
        pub(super) tpot: OnceCell<Histogram>,
        pub(super) first_token: OnceCell<Histogram>,
        pub(super) per_output_token: OnceCell<Histogram>,
        pub(super) generation: OnceCell<Histogram>,
        pub(super) input_tokens: OnceCell<Counter>,
        pub(super) output_tokens: OnceCell<Counter>,
        pub(super) cached_tokens: OnceCell<Counter>,
    }

    /// Like [`StreamHandles`], leave unused HTTP tenant series absent.
    #[derive(Default)]
    pub(super) struct TenantTokenHandles {
        pub(super) input_tokens: OnceCell<Counter>,
        pub(super) output_tokens: OnceCell<Counter>,
        pub(super) cached_tokens: OnceCell<Counter>,
        pub(super) cache_write_tokens: OnceCell<Counter>,
        pub(super) outcome_reported: OnceCell<Counter>,
        pub(super) outcome_unreported: OnceCell<Counter>,
        pub(super) outcome_interrupted: OnceCell<Counter>,
    }

    fn find_interned<'a, V>(map: &'a HashMap<Arc<str>, V>, key: &str) -> Option<&'a V> {
        if map.len() == 1 {
            map.iter()
                .next()
                .filter(|&(label, _)| &**label == key)
                .map(|(_, value)| value)
        } else {
            map.get(key)
        }
    }

    type TenantModelHandles = HashMap<Arc<str>, TenantTokenHandles>;
    type EndpointTenantHandles = HashMap<Arc<str>, TenantModelHandles>;

    /// Bound the per-thread cache by the number of `(endpoint, tenant, model)` tuples.
    #[derive(Default)]
    pub(super) struct TenantTokenCache {
        by_endpoint: FxHashMap<&'static str, EndpointTenantHandles>,
        entries: usize,
    }

    impl TenantTokenCache {
        pub(super) fn with_handles(
            &mut self,
            endpoint: &'static str,
            tenant_id: &str,
            model_id: &str,
            use_kept: impl FnOnce(&TenantTokenHandles),
            fallback: impl FnOnce(),
        ) {
            if let Some(by_tenant) = self.by_endpoint.get(endpoint) {
                if let Some(by_model) = find_interned(by_tenant, tenant_id) {
                    if let Some(handles) = find_interned(by_model, model_id) {
                        use_kept(handles);
                        return;
                    }
                }
            }
            if self.entries >= MAX_KEPT_PER_MAP {
                fallback();
                return;
            }
            let model = intern_model_label(model_id);
            if is_sentinel(&model) {
                fallback();
                return;
            }
            let tenant = intern_string(tenant_id);
            let by_model = self
                .by_endpoint
                .entry(endpoint)
                .or_default()
                .entry(tenant)
                .or_default();
            let handles = by_model.entry(model).or_insert_with(|| {
                self.entries += 1;
                TenantTokenHandles::default()
            });
            use_kept(handles);
        }

        #[cfg(test)]
        pub(super) fn len(&self) -> usize {
            self.entries
        }

        #[cfg(test)]
        pub(super) fn clear(&mut self) {
            self.by_endpoint.clear();
            self.entries = 0;
        }
    }

    /// Policy specs put in force in this process ([`super::Metrics::policy_spec_applied`]).
    pub(super) static SPECS_APPLIED: AtomicU64 = AtomicU64::new(0);

    /// `smg_worker_selection_total` handles by static labels, then model. Profile names come
    /// from the spec: a thread keeps at most [`MAX_KEPT_PER_MAP`] label sets, and drops them
    /// all where it meets a new one behind a later spec. A thread whose first count under a new
    /// name lands between the apply and the bump of [`SPECS_APPLIED`] drops the retired names one
    /// spec late.
    #[derive(Default)]
    pub(super) struct SelectionCache {
        by_labels: ByLabels<SelectionLabels, Counter>,
        specs: u64,
    }

    impl SelectionCache {
        #[inline]
        pub(super) fn count(
            &mut self,
            labels: SelectionLabels,
            model_id: &str,
            build: impl FnOnce(Arc<str>) -> Counter,
        ) {
            let by_model = match self.by_labels.get_mut(&labels) {
                Some(by_model) => by_model,
                None => match self.under_new_labels(labels) {
                    Some(by_model) => by_model,
                    None => {
                        build(intern_model_label(model_id)).increment(1);
                        return;
                    }
                },
            };
            with_model_handle(by_model, model_id, build, |count| count.increment(1));
        }

        /// The one read of the spec count: counts under held labels skip it; growth follows it.
        #[cold]
        #[inline(never)]
        fn under_new_labels(
            &mut self,
            labels: SelectionLabels,
        ) -> Option<&mut HashMap<Arc<str>, Counter>> {
            let specs = SPECS_APPLIED.load(Ordering::Relaxed);
            if self.specs != specs {
                *self = Self {
                    specs,
                    ..Self::default()
                };
            }
            let room = self.by_labels.len() < MAX_KEPT_PER_MAP;
            room.then(|| self.by_labels.entry(labels).or_default())
        }

        #[cfg(test)]
        pub(super) fn len(&self) -> usize {
            self.by_labels.values().map(HashMap::len).sum()
        }
    }

    /// For a series without dynamic labels, reuse the thread's first handle while caching is
    /// on. Otherwise build one per call.
    pub(super) fn with_single<H>(
        kept: &'static LocalKey<RefCell<Option<H>>>,
        build: impl FnOnce() -> H,
        use_handle: impl FnOnce(&H),
    ) {
        if !keep_handles() {
            use_handle(&build());
            return;
        }
        kept.with_borrow_mut(|slot| use_handle(slot.get_or_insert_with(build)));
    }

    /// Use gateway constants or tuples of them. They are trusted keys for FxHash and form a
    /// finite set, so the map needs no cap. Reuse handles per key as in [`with_single`].
    pub(super) fn with_static<K: Copy + Eq + Hash, H>(
        kept: &'static LocalKey<RefCell<FxHashMap<K, H>>>,
        label: K,
        build: impl FnOnce() -> H,
        use_handle: impl FnOnce(&H),
    ) {
        if !keep_handles() {
            use_handle(&build());
            return;
        }
        kept.with_borrow_mut(|map| use_handle(map.entry(label).or_insert_with(build)));
    }

    thread_local! {
        /// `smg_http_requests_total`.
        pub(super) static HTTP_REQUESTS: RefCell<ByMethodAndPath<Counter>> = RefCell::new(FxHashMap::default());
        /// `smg_http_request_duration_seconds`.
        pub(super) static HTTP_DURATIONS: RefCell<ByMethodAndPath<Histogram>> = RefCell::new(FxHashMap::default());
        /// `smg_http_responses_total`.
        pub(super) static HTTP_RESPONSES: RefCell<ByPathStatusAndError> = RefCell::new(FxHashMap::default());
        /// `smg_http_rate_limit_total` by result.
        pub(super) static HTTP_RATE_LIMITS: RefCell<FxHashMap<&'static str, Counter>> = RefCell::new(FxHashMap::default());
        /// `smg_http_connections_active`: one series, a handle to it per worker.
        pub(super) static HTTP_CONNECTIONS_ACTIVE: RefCell<Option<Gauge>> = const { RefCell::new(None) };
        /// The stream-timing set by its static labels, then the model.
        pub(super) static STREAMS: RefCell<ByLabels<StreamLabels, StreamHandles>> = RefCell::new(FxHashMap::default());
        /// `smg_worker_selection_total` by its static labels, then the model.
        pub(super) static WORKER_SELECTIONS: RefCell<SelectionCache> = RefCell::new(SelectionCache::default());
        /// `smg_mm_request_images` by source class, then the model.
        pub(super) static MM_REQUEST_IMAGES: RefCell<ByLabels<&'static str, Histogram>> = RefCell::new(FxHashMap::default());
        /// `smg_cache_aware_policy_branch_total` by selection policy and branch.
        pub(super) static CACHE_AWARE_BRANCHES: RefCell<FxHashMap<(&'static str, &'static str), Counter>> = RefCell::new(FxHashMap::default());
        /// `smg_selection_decisions_total` by selection policy and outcome.
        pub(super) static SELECTION_DECISIONS: RefCell<FxHashMap<PickClass, Counter>> = RefCell::new(FxHashMap::default());
        /// `smg_selection_time_to_first_token_seconds` by selection policy and outcome, then the model.
        pub(super) static SELECTION_TTFTS: RefCell<ByLabels<PickClass, Histogram>> = RefCell::new(FxHashMap::default());
        /// `smg_manual_policy_branch_total` by branch.
        pub(super) static MANUAL_BRANCHES: RefCell<FxHashMap<&'static str, Counter>> = RefCell::new(FxHashMap::default());
        /// `smg_consistent_hashing_policy_branch_total` by branch.
        pub(super) static CONSISTENT_HASHING_BRANCHES: RefCell<FxHashMap<&'static str, Counter>> = RefCell::new(FxHashMap::default());
        /// `smg_prefix_hash_policy_branch_total` by branch.
        pub(super) static PREFIX_HASH_BRANCHES: RefCell<FxHashMap<&'static str, Counter>> = RefCell::new(FxHashMap::default());
        /// `smg_cache_aware_match_ratio` by selection policy.
        pub(super) static CACHE_AWARE_MATCH_RATIO: RefCell<FxHashMap<&'static str, Histogram>> = RefCell::new(FxHashMap::default());
        /// `smg_kv_index_lookup_seconds` by index.
        pub(super) static KV_INDEX_LOOKUPS: RefCell<FxHashMap<&'static str, Histogram>> = RefCell::new(FxHashMap::default());
        /// `smg_routing_key_source_total` by source.
        pub(super) static ROUTING_KEY_SOURCES: RefCell<FxHashMap<&'static str, Counter>> = RefCell::new(FxHashMap::default());
        /// `smg_admission_queue_depth`: one series.
        pub(super) static ADMISSION_QUEUE_DEPTH: RefCell<Option<Gauge>> = const { RefCell::new(None) };
        /// `smg_admission_inflight`: one series.
        pub(super) static ADMISSION_INFLIGHT: RefCell<Option<Gauge>> = const { RefCell::new(None) };
        /// `smg_router_request_body_path_total` by path, then reason.
        pub(super) static REQUEST_BODY_PATHS: RefCell<FxHashMap<(&'static str, &'static str), Counter>> = RefCell::new(FxHashMap::default());
        /// `smg_router_controller_ask_duration_seconds` by kind, then outcome.
        pub(super) static CONTROLLER_ASKS: RefCell<FxHashMap<(&'static str, &'static str), Histogram>> = RefCell::new(FxHashMap::default());
        /// `smg_router_request_buffers_released_early_bytes_total`: one series.
        pub(super) static REQUEST_BUFFERS_RELEASED_EARLY: RefCell<Option<Counter>> = const { RefCell::new(None) };
        /// `smg_tenant_tokens_total` and `smg_tenant_token_usage_outcomes_total`.
        pub(super) static TENANT_TOKENS: RefCell<TenantTokenCache> = RefCell::new(TenantTokenCache::default());
    }

    /// Restore the installed flag's control on this thread. Reset worker handles separately.
    #[cfg(test)]
    pub(super) fn reset() {
        force_on_this_thread(None);
        HTTP_REQUESTS.with_borrow_mut(HashMap::clear);
        HTTP_DURATIONS.with_borrow_mut(HashMap::clear);
        HTTP_RESPONSES.with_borrow_mut(HashMap::clear);
        HTTP_RATE_LIMITS.with_borrow_mut(HashMap::clear);
        HTTP_CONNECTIONS_ACTIVE.set(None);
        STREAMS.with_borrow_mut(HashMap::clear);
        WORKER_SELECTIONS.set(SelectionCache::default());
        MM_REQUEST_IMAGES.with_borrow_mut(HashMap::clear);
        CACHE_AWARE_BRANCHES.with_borrow_mut(HashMap::clear);
        SELECTION_DECISIONS.with_borrow_mut(HashMap::clear);
        SELECTION_TTFTS.with_borrow_mut(HashMap::clear);
        MANUAL_BRANCHES.with_borrow_mut(HashMap::clear);
        CONSISTENT_HASHING_BRANCHES.with_borrow_mut(HashMap::clear);
        PREFIX_HASH_BRANCHES.with_borrow_mut(HashMap::clear);
        CACHE_AWARE_MATCH_RATIO.with_borrow_mut(HashMap::clear);
        KV_INDEX_LOOKUPS.with_borrow_mut(HashMap::clear);
        ROUTING_KEY_SOURCES.with_borrow_mut(HashMap::clear);
        ADMISSION_QUEUE_DEPTH.set(None);
        ADMISSION_INFLIGHT.set(None);
        REQUEST_BODY_PATHS.with_borrow_mut(HashMap::clear);
        CONTROLLER_ASKS.with_borrow_mut(HashMap::clear);
        REQUEST_BUFFERS_RELEASED_EARLY.set(None);
        TENANT_TOKENS.with_borrow_mut(TenantTokenCache::clear);
    }
}

/// Common status codes avoid allocation. Other codes return `None`.
#[inline]
pub fn status_code_to_static_str(code: u16) -> Option<&'static str> {
    // Using a match with explicit arms is faster than a lookup table for this size
    match code {
        200 => Some("200"),
        201 => Some("201"),
        204 => Some("204"),
        400 => Some("400"),
        401 => Some("401"),
        403 => Some("403"),
        404 => Some("404"),
        408 => Some("408"),
        422 => Some("422"),
        429 => Some("429"),
        500 => Some("500"),
        502 => Some("502"),
        503 => Some("503"),
        504 => Some("504"),
        _ => None,
    }
}

pub(crate) mod http_methods {
    pub const GET: &str = "GET";
    pub const POST: &str = "POST";
    pub const PUT: &str = "PUT";
    pub const DELETE: &str = "DELETE";
    pub const PATCH: &str = "PATCH";
    pub const HEAD: &str = "HEAD";
    pub const OPTIONS: &str = "OPTIONS";
}

/// Unrecognized methods map to `OTHER`.
#[inline]
pub fn method_to_static_str(method: &str) -> &'static str {
    match method {
        "GET" => http_methods::GET,
        "POST" => http_methods::POST,
        "PUT" => http_methods::PUT,
        "DELETE" => http_methods::DELETE,
        "PATCH" => http_methods::PATCH,
        "HEAD" => http_methods::HEAD,
        "OPTIONS" => http_methods::OPTIONS,
        _ => "OTHER",
    }
}

/// Get status code as Cow - static for common codes, allocated for rare ones.
#[inline]
pub fn status_code_to_cow(code: u16) -> Cow<'static, str> {
    match status_code_to_static_str(code) {
        Some(s) => Cow::Borrowed(s),
        None => Cow::Owned(code.to_string()),
    }
}

#[derive(Debug, Clone)]
pub struct PrometheusConfig {
    pub port: u16,
    pub host: String,
    pub duration_buckets: Option<Vec<f64>>,
}

impl Default for PrometheusConfig {
    fn default() -> Self {
        Self {
            port: 29000,
            host: "0.0.0.0".to_string(),
            duration_buckets: None,
        }
    }
}

impl PrometheusConfig {
    /// Use this check on every construction path so the CLI and Python report the same errors.
    /// Require finite, positive bounds in strictly increasing order to preserve `le` ordering.
    pub fn validate_duration_buckets(buckets: &[f64]) -> ConfigResult<()> {
        if let Some(bad) = buckets.iter().find(|b| !b.is_finite() || **b <= 0.0) {
            return Err(ConfigError::invalid_value(
                "prometheus_duration_buckets",
                bad,
                "every bucket bound must be a finite number above 0",
            ));
        }
        if let Some(pair) = buckets.windows(2).find(|w| w[1] <= w[0]) {
            return Err(ConfigError::invalid_value(
                "prometheus_duration_buckets",
                format!("{} {}", pair[0], pair[1]),
                "bucket bounds must ascend strictly",
            ));
        }
        Ok(())
    }
}

/// Upkeep interval for histogram maintenance. Must match the value passed to
/// `PrometheusBuilder::upkeep_timeout()` in `start_prometheus`.
pub(crate) const UPKEEP_INTERVAL_SECS: u64 = 5 * 60;

/// Deciles of matched/input (0..1). The zero bucket isolates requests with no cached prefix.
pub(crate) const CACHE_AWARE_MATCH_RATIO_BUCKETS: &[f64] =
    &[0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0];

/// Same observations as `smg_router_ttft_seconds` on buckets tuned for first-token latency.
pub(crate) const TIME_TO_FIRST_TOKEN_SECONDS: &str = "smg_router_time_to_first_token_seconds";
/// The same first token, by the class of the cache-aware pick the answer came from, on the
/// same edges. Named so that the `ttft_seconds` suffix matcher does not also claim it.
pub(crate) const SELECTION_TIME_TO_FIRST_TOKEN_SECONDS: &str =
    "smg_selection_time_to_first_token_seconds";
/// Same per-request mean as `smg_router_tpot_seconds`. The name follows the servicer's
/// `request_time_per_output_token` to distinguish it from the gap between individual tokens.
pub(crate) const REQUEST_TIME_PER_OUTPUT_TOKEN_SECONDS: &str =
    "smg_router_request_time_per_output_token_seconds";

/// See [`StreamingMetricsParams::dispatch_wait`] for the clock and
/// [`Metrics::record_streaming_metrics`] for which answers count.
pub(crate) const DISPATCH_WAIT_SECONDS: &str = "smg_router_dispatch_wait_seconds";

/// Exclude the interval from the first pending body read until the reader releases the body.
/// Multipart uploads use the same measure in the body timeout layer's stall-only mode.
pub(crate) const DISPATCH_WAIT_AFTER_BODY_SECONDS: &str =
    "smg_router_dispatch_wait_after_body_seconds";

/// Time spent waiting for a decode admission slot in PD mode.
pub(crate) const PD_ADMISSION_WAIT_SECONDS: &str = "smg_pd_admission_wait_seconds";

const CONTROLLER_ASK_DURATION_SECONDS: &str = "smg_router_controller_ask_duration_seconds";

/// Six buckets per decade cover first-token objectives from 10 ms to 10 s. Coarser buckets
/// extend to two minutes, beyond which first tokens fall in the `+Inf` timeout bucket.
pub(crate) const TIME_TO_FIRST_TOKEN_BUCKETS: &[f64] = &[
    0.01, 0.015, 0.02, 0.03, 0.05, 0.075, 0.1, 0.15, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 5.0,
    7.5, 10.0, 20.0, 30.0, 60.0, 120.0,
];

/// Six buckets per decade cover per-token objectives from 1 ms to 1 s. The last two bounds
/// cover stalled decodes.
pub(crate) const REQUEST_TIME_PER_OUTPUT_TOKEN_BUCKETS: &[f64] = &[
    0.001, 0.0015, 0.002, 0.003, 0.005, 0.0075, 0.01, 0.015, 0.02, 0.03, 0.05, 0.075, 0.1, 0.15,
    0.2, 0.3, 0.5, 0.75, 1.0, 2.5, 10.0,
];

/// KV lookups take microseconds and batch applies tens of microseconds, below the first
/// default request bucket. Bounds span about 0.5 µs to 0.25 s.
pub(crate) const KV_INDEX_MICRO_BUCKETS: &[f64] = &[
    0.000_000_5,
    0.000_001,
    0.000_002,
    0.000_004,
    0.000_008,
    0.000_016,
    0.000_032,
    0.000_064,
    0.000_128,
    0.000_256,
    0.000_512,
    0.001_024,
    0.002_048,
    0.004_096,
    0.008_192,
    0.016_384,
    0.065_536,
    0.262_144,
];

/// Batch age at apply spans publisher to router clocks. Publication and transport usually take
/// a few milliseconds, but relay replay or router backlog can push lag to seconds or more.
pub(crate) const KV_EVENT_LAG_BUCKETS: &[f64] = &[
    0.000_1, 0.000_25, 0.000_5, 0.001, 0.002_5, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5,
    5.0, 10.0, 30.0, 60.0,
];

/// Sleep before an upstream retry follows exponential backoff with jitter. The initial delay
/// and maximum are configurable and default to 50 ms and 30 s.
pub(crate) const WORKER_RETRY_BACKOFF_BUCKETS: &[f64] = &[
    0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0, 60.0,
];

/// Stages and fetches range from sub-millisecond token expansion or inline data to seconds
/// for video decoding or slow hosts.
pub(crate) const MM_SECONDS_BUCKETS: &[f64] = &[
    0.0005, 0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0,
];

/// Buckets of the media items a request carries, per modality.
pub(crate) const MM_MEDIA_PER_REQUEST_BUCKETS: &[f64] =
    &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0, 16.0, 32.0, 64.0];

/// Dense around common image counts. See [`Metrics::record_mm_request_images`] for zero.
pub(crate) const MM_REQUEST_IMAGES_BUCKETS: &[f64] = &[
    0.0, 1.0, 2.0, 3.0, 5.0, 8.0, 12.0, 20.0, 30.0, 50.0, 100.0, 200.0,
];

fn mm_modality_label(modality: llm_multimodal::Modality) -> &'static str {
    match modality {
        llm_multimodal::Modality::Image => "image",
        llm_multimodal::Modality::ImageEmbeds => "image_embeds",
        llm_multimodal::Modality::Audio => "audio",
        llm_multimodal::Modality::Video => "video",
    }
}

/// [`crate::stock_allocator!`] and the Python bindings export `_rjem_malloc_conf` beside
/// the global allocator. Keep the copy in `crates/multimodal/examples/mm_baseline.rs` identical.
///
/// Where supported, background purging reclaims dirty pages after 10 s and muzzy pages at once.
/// By default idle threads can retain pages until they allocate again. Each arena keeps at least
/// one partly used slab per active size class (64 KiB on the aarch64 build). Sixteen arenas
/// limit slab costs on many-core hosts without the extra contention seen at four. Below four CPUs
/// this exceeds the default of four arenas per CPU in the affinity mask (one on a single CPU).
///
/// At or above `oversize_threshold`, a dedicated arena returns pages to the OS on free. Raising
/// the 8 MiB default to 32 MiB lets gRPC image buffers reuse dirty pages (9 and 24 MiB for
/// 1024×768 and 1920×1080 bfloat16 images). Zero-filled frame and wire buffers still fault
/// because jemalloc purges pages before zeroed reuse. Pooling them reduces repeated faults.
///
/// Reusing dirty pages from tokenizer loading can keep unused vocabulary table tails resident
/// for the process lifetime (about 5 MB per tokenizer). Jemalloc counts the whole size class
/// either way. Shorter decay can purge image buffers between requests but cannot purge live tables.
/// Both can use the 10 MiB class. A lower threshold costs reuse at and above it, and exact fits
/// lose reuse when jemalloc merges extents. `_RJEM_MALLOC_CONF` overrides individual entries.
/// For text alone, restore the default with `_RJEM_MALLOC_CONF=oversize_threshold:8388608`.
pub const SERVER_MALLOC_CONF: &[u8; 100] =
    b"background_thread:true,dirty_decay_ms:10000,muzzy_decay_ms:0,narenas:16,oversize_threshold:33554432\0";

#[cfg(all(
    feature = "jemalloc-stats",
    not(target_env = "msvc"),
    not(target_env = "musl")
))]
const ALLOCATOR_PROBE_BYTES: usize = 4096;

/// Probe once. If a Rust allocation leaves this thread's jemalloc byte count unchanged,
/// another allocator serves the process and we skip publishing the linked jemalloc's stats.
#[cfg(all(
    feature = "jemalloc-stats",
    not(target_env = "msvc"),
    not(target_env = "musl")
))]
pub(crate) fn jemalloc_is_global() -> bool {
    static FOUND: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FOUND.get_or_init(|| {
        let Ok(allocated) = tikv_jemalloc_ctl::thread::allocatedp::read() else {
            return false;
        };
        let before = allocated.get();
        let probe = std::hint::black_box(Vec::<u8>::with_capacity(ALLOCATOR_PROBE_BYTES));
        let after = allocated.get();
        drop(probe);
        after > before
    })
}

pub(crate) fn init_metrics() {
    describe_counter!(
        symphony_telemetry::OUTPUTS,
        "Outputs a Symphony table read to their end, by table and outcome: clean, malformed (a call region the table gave up on, or a marker of the table where no row leads, kept as content; not such a marker in an output the request ran past the model's own end with ignore_eos, which counts as nothing), failed (the table refused the output and the request failed), empty (no text, reasoning or call: whitespace and framing alone, or nothing), unknown_tool (read whole, with a call to a function the request did not declare, delivered as the model named it), panicked (the gateway's reading of the output panicked, caught at the request's boundary; the request failed under reader_panicked)"
    );
    describe_counter!(
        symphony_telemetry::MALFORMED,
        "Malformed runs in the outputs a Symphony table read, by table and reason: the crate's own name of the reason (unterminated_region, invalid_arguments, unknown_tool, tag_out_of_place, text_where_the_name_should_be, key_without_a_value, ..., marker_out_of_place, open_at_the_stop, open_at_the_marker, open_at_a_siblings_tag, stray_closing_tag), other for a reason this build does not name"
    );
    describe_histogram!(
        symphony_telemetry::MALFORMED_BYTES,
        "Bytes of the malformed runs of one output a Symphony table read, by table; observed for every output counted malformed"
    );
    describe_counter!(
        symphony_telemetry::CALLS_SUPPRESSED,
        "Tool calls after the first that a Symphony table read and the gateway dropped under parallel_tool_calls: false, by table"
    );
    describe_counter!(
        symphony_telemetry::CALLS_FORBIDDEN,
        "Tool calls a Symphony table read and the gateway dropped under a tool_choice that forbids them (every call under none; a call outside the callable tools under a named function, an allowed list or required), by table"
    );
    describe_counter!(
        symphony_telemetry::REFUSED,
        "Whole Messages responses a Symphony table read that the gateway refused (HTTP 500), by table and reason (tool_use_input: a tool_use block cannot carry the arguments the model wrote); the output stays counted under smg_symphony_outputs_total by its own outcome"
    );
    describe_counter!("smg_tokenizer_cache_lookups_total", "Tokenizer cache lookups by layer and result; L1 includes inputs without cacheable boundaries and excludes L0 hits");
    describe_counter!(
        "smg_tokenizer_cache_evictions_total",
        "Tokenizer cache entries removed for capacity; excludes clear, drop and replacement"
    );
    describe_counter!("smg_tokenizer_cache_reused_bytes_total", "UTF-8 input bytes served by tokenizer cache hits: whole inputs for L0, matched prefixes for L1; not memory usage");
    describe_counter!("smg_detokenize_prefix_mismatch_total", "Incremental decode steps and end-of-input finishes whose output no longer started with the text already decoded and went on with the remainder (several per stream are possible; unary responses count too), by kind: byte_run (an invalid byte collapsed a ByteFallback run whose characters were already decoded) or decoder (another decoder step rewrote the decoded prefix)");
    describe_counter!("smg_tokenizer_encode_path_loads_total", "Hugging Face tokenizers loaded, by the encode path chosen at load: v1 (the opt-in tokenizers v1 pipeline), native (one of the crate's direct encoders: byte-level BPE or WordPiece) or tokenizers (the reference implementation); a tokenizer loaded twice counts twice");
    describe_counter!("smg_tokenizer_encode_fallbacks_total", "Inputs the direct byte-level encoder gave up to the reference implementation after the load's choice, by reason: piece_declined (the model declined a piece)");

    #[cfg(all(
        feature = "jemalloc-stats",
        not(target_env = "msvc"),
        not(target_env = "musl")
    ))]
    allocator_stats::describe();

    describe_counter!(
        "smg_http_requests_total",
        "Total HTTP requests by method and path"
    );
    describe_histogram!(
        "smg_http_request_duration_seconds",
        "HTTP request duration by method and path"
    );
    describe_gauge!(
        "smg_http_inflight_request_age_count",
        "In-flight HTTP requests per age bucket (gt < age <= le, non-cumulative)"
    );
    describe_counter!(
        "smg_http_responses_total",
        "Total HTTP responses by path, status_code and error_code, counted once the \
         response has gone out in full (its last frame, or the length it declared); a \
         request whose client closed the connection first counts as status_code 499 \
         with error_code client_closed_request, as does the rare request the server \
         dropped unanswered (a handler panic, a forced shutdown); a response whose body \
         failed after its head (an upstream stream that broke mid-body, or a streamed \
         body its producer ended with an error event, whatever the failure's cause) \
         keeps its head's status_code with error_code stream_error, unless the head \
         carried a gateway error code"
    );
    describe_gauge!(
        "smg_http_connections_active",
        "HTTP requests in flight at the edge layer, not open connections: an idle keep-alive connection carries no request and one HTTP/2 connection carries many"
    );
    describe_counter!(
        "smg_http_connection_timeouts_total",
        "HTTP connections closed for carrying no request, by the timeout that closed them (header_read, idle)"
    );
    describe_counter!(
        "smg_http_connections_rejected_total",
        "HTTP connections closed at accept for arriving beyond a listener's connection limit (max_connections on the data listener, admin_max_connections on the admin listener): nothing was read from or written to them"
    );
    describe_counter!(
        "smg_http_rate_limit_total",
        "Rate limiting decisions by result (allowed/rejected)"
    );
    describe_gauge!(
        "smg_admission_queue_depth",
        "Requests currently parked in the admission queue"
    );
    describe_counter!(
        "smg_admission_queue_rejected_total",
        "Requests rejected at admission by reason (full/timeout), or refused ahead of worker selection after waiting longer than the queue timeout inside the gateway (selection_timeout)"
    );
    describe_gauge!(
        "smg_admission_inflight",
        "Requests currently holding an admission token"
    );

    describe_counter!(
        "smg_router_requests_total",
        "Total routed requests by router_type, backend_type, connection_mode, model, endpoint, streaming; model is the served model's id, unknown for a request that names no model, or other for a model the gateway does not serve"
    );
    describe_histogram!(
        "smg_router_request_duration_seconds",
        "Router request duration by router_type, backend_type, connection_mode, model, endpoint"
    );
    describe_counter!(
        "smg_router_request_errors_total",
        "Router errors by router_type, backend_type, connection_mode, model, endpoint, error_type, reason; model is the served model's id, unknown for a request that names no model, or other for a model the gateway does not serve; reason is the cause behind the error_type as far as the router could tell it (deadline, transport_disconnect, engine_error, engine_internal, engine_unavailable, overloaded, rate_limited, overload_shed, selection_queue_timeout, no_available_workers, no_capable_worker, model_not_found, invalid_request, media_fault, constraint_failed, bad_response, internal, other)"
    );
    describe_counter!(
        "smg_router_upstream_responses_total",
        "Upstream backend HTTP responses by router_type, status_code, error_code"
    );
    describe_counter!(
        "smg_router_upstream_send_retries_total",
        "Single-shot resends after a pre-response transport failure, by router_type"
    );
    describe_counter!(
        "smg_router_request_buffers_released_early_bytes_total",
        "Serialized size of request buffers freed at dispatch instead of response completion (retries disabled)"
    );
    describe_counter!(
        "smg_router_request_body_path_total",
        "Per-request body-path decisions by path (streamed/buffered) and dominant reason"
    );

    describe_histogram!(
        "smg_router_ttft_seconds",
        "Time to first token of streamed answers by router_type, backend_type, model, endpoint (gRPC only; a collected answer records no first token); the clock starts at the answering attempt's RPC dispatch (the prefill dispatch of a prefill-decode pair, after the encode call when encode pushes), so a refused attempt's wait and its backoff are in smg_router_request_duration_seconds, the backoff alone in smg_worker_retry_backoff_seconds, and the refused attempt counted by smg_worker_retries_total, not here"
    );
    describe_histogram!(
        DISPATCH_WAIT_SECONDS,
        "Dispatch wait of streamed and collected answers by router_type, backend_type, model, endpoint (gRPC only; none is recorded for a background Responses request that is not streamed): from the request's entry at the edge to the answering attempt's RPC dispatch (the prefill dispatch of a prefill-decode pair, after the encode call when encode pushes), where the clock of smg_router_ttft_seconds starts, so the body read, admission, tokenizing, templating, worker selection, a refused attempt's wait and its backoff are here; observed once per answer, under the labels of smg_router_ttft_seconds; for a streamed answer the two add up to the time to first token from the request's receipt; a collected answer records no first token, so this family's count also holds the collected answers and is not the count of smg_router_ttft_seconds; a Responses tool loop observes one per turn, streamed or collected: the first turn's from the request's entry, a later turn's from that turn's start, after the generations and tool calls before it, so a later streamed turn's two add up to the time to first token from the turn's start"
    );
    describe_histogram!(
        DISPATCH_WAIT_AFTER_BODY_SECONDS,
        "Dispatch wait without the upload of the request body, by router_type, backend_type, model, endpoint (gRPC only; observed wherever smg_router_dispatch_wait_seconds is, under the same labels and buckets): smg_router_dispatch_wait_seconds less the time the read of the request body waited for the client; authentication, the wait for an admission permit, the run of WASM modules, parsing, tokenizing, templating, worker selection, a refused attempt's wait and its backoff are in both; the body's upload is in smg_router_dispatch_wait_seconds alone; a body that came whole and a later turn of a Responses tool loop take nothing off and observe the same value in both; a multipart upload is measured as any other body"
    );
    describe_histogram!(
        CONTROLLER_ASK_DURATION_SECONDS,
        "Time from the start of a controller ask until the answer or the end of the wait, once per newly queued frame, by kind (single, pair or decode) and outcome (answered for a readable decision or Busy, unanswered for a timeout, cancellation, session loss or unreadable reply)"
    );
    describe_histogram!(
        "smg_router_tpot_seconds",
        "Time per output token of streamed answers by router_type, backend_type, model, endpoint (gRPC only; a collected answer records no first token, so no time per token)"
    );
    describe_histogram!(
        TIME_TO_FIRST_TOKEN_SECONDS,
        "Time to first token of streamed answers by router_type, backend_type, model, endpoint (gRPC only; a collected answer records no first token): the observations of smg_router_ttft_seconds on buckets that resolve them (six per decade from 10 ms to 10 s; the request-duration bucket flag does not apply), on the same clock from the answering attempt's RPC dispatch"
    );
    describe_histogram!(
        REQUEST_TIME_PER_OUTPUT_TOKEN_SECONDS,
        "Per-request mean time per output token of streamed answers by router_type, backend_type, model, endpoint (gRPC only; a collected answer records no first token, so no time per token): the observations of smg_router_tpot_seconds on buckets that resolve them (six per decade from 1 ms to 1 s; the request-duration bucket flag does not apply); a per-request mean, as the servicer's request_time_per_output_token family, not the per-interval gap"
    );
    describe_counter!(
        "smg_router_tokens_total",
        "Total tokens processed by router_type, backend_type, model, endpoint, token_type (gRPC only); token_type is input, output, or cached (the prompt tokens the engine reports it served from its cache, a share of input counted again, so cached / input is the cache hit share the router's overlap prediction is judged by)"
    );
    describe_counter!(
        "smg_tenant_tokens_total",
        "Worker-reported tokens by authenticated tenant, model, endpoint, and token_type on HTTP workers (opt-in via --tenant-token-metrics-enabled); token_type is input, output, cached, or cache_write, where cached and cache_write are subsets of input"
    );
    describe_counter!(
        "smg_tenant_token_usage_outcomes_total",
        "Selected HTTP responses eligible for per-tenant token metrics by authenticated tenant, model, endpoint, and outcome (reported, unreported, or interrupted)"
    );
    describe_histogram!(
        "smg_router_generation_duration_seconds",
        "Total generation time by router_type, backend_type, model, endpoint (gRPC only): from the answering attempt's RPC dispatch (the prefill dispatch of a prefill-decode pair, after the encode call when encode pushes) to the answer's end, so a refused attempt's wait and its backoff are in smg_router_request_duration_seconds, the backoff alone in smg_worker_retry_backoff_seconds, and the refused attempt counted by smg_worker_retries_total, not here"
    );
    describe_counter!(
        "smg_router_local_stop_aborts_total",
        "Streamed requests the gateway aborted at the engine because its own stop (a stop string or stop token id matched in the gateway, not by the engine) had ended every choice for the client while the engine was still generating, by router_type, backend_type, model, endpoint (gRPC only)"
    );
    describe_counter!(
        "smg_router_local_stop_tail_tokens_total",
        "Output tokens the engine streamed for a choice after the gateway's own stop had ended that choice, read before the request was aborted (the tail generated for nobody; what the abort cuts on the engine side is never read, so never counted), by router_type, backend_type, model, endpoint (gRPC only)"
    );

    describe_histogram!(
        "smg_pd_prefill_duration_seconds",
        "PD prefill phase: prefill dispatch to the end of the prefill response, the prefill engine's queueing and compute included, by backend_type, model, runtime"
    );
    describe_histogram!(
        "smg_pd_kv_transfer_duration_seconds",
        "PD relay phase (sequential dispatch): end of the prefill response to the decode dispatch, gateway work only; not the engines' KV transfer, which runs inside smg_pd_decode_ttft_seconds; by backend_type, model, runtime"
    );
    describe_histogram!(
        "smg_pd_decode_ttft_seconds",
        "PD decode phase: decode dispatch to the first decode token, the engines' KV transfer and the decode scheduling included (the whole TTFT under parallel dispatch), by backend_type, model, runtime"
    );
    describe_histogram!(
        "smg_pd_ttft_seconds",
        "PD time to first token: prefill dispatch to the first decode token (the decode response head on the HTTP router); under sequential dispatch the prefill, relay and decode phases add up to it; by backend_type, model, runtime"
    );
    describe_counter!(
        "smg_pd_kv_connector_mode_total",
        "KV connector mode decisions by mode (mooncake/nixl/moriio/store/passthrough)"
    );
    describe_counter!(
        "smg_pd_bootstrap_failures_total",
        "PD bootstrap injection failures"
    );
    describe_counter!(
        "smg_pd_kv_transfer_failures_total",
        "PD KV-transfer failures (missing connector params at decode handoff)"
    );
    describe_gauge!(
        "smg_pd_prefill_admission_inflight",
        "Prefill requests admitted by SMG per worker"
    );
    describe_gauge!(
        "smg_pd_prefill_admission_queued",
        "Requests waiting in the SMG Prefill admission queue"
    );
    describe_histogram!(
        "smg_pd_prefill_admission_wait_seconds",
        "Time spent waiting in the SMG Prefill admission queue"
    );
    describe_counter!(
        "smg_pd_prefill_admission_rejections_total",
        "Prefill admission rejections by reason"
    );
    describe_gauge!(
        "smg_pd_admission_queued",
        "PD dispatches waiting for a decode admission slot"
    );
    describe_histogram!(
        PD_ADMISSION_WAIT_SECONDS,
        "Time spent waiting for a decode admission slot"
    );
    describe_counter!(
        "smg_pd_admission_waits_total",
        "PD dispatches that waited for a decode admission slot"
    );
    describe_counter!(
        "smg_pd_admission_sheds_total",
        "PD dispatches shed because no decode admission slot freed in time"
    );
    describe_gauge!(
        "smg_pd_admission_window",
        "Running window the PD admission gate bounds a decode worker by; 0 when admission is off for that worker"
    );

    describe_worker_series();
    describe_counter!(
        "smg_worker_selection_total",
        "Worker selection events by worker_type, connection_mode, model, policy"
    );
    describe_counter!(
        "smg_worker_errors_total",
        "Worker-level errors by worker_type, connection_mode, error_type"
    );
    describe_histogram!(
        "smg_kv_index_lookup_seconds",
        "Time of one KV index lookup (overlap scoring of a request's block hashes) \
         in cache-aware routing, by index kind"
    );
    describe_gauge!(
        "smg_log_dropped_lines",
        "Log lines the lossy writer queue dropped since the process started, by sink \
         (stdout, file)"
    );
    describe_counter!(
        "smg_worker_overload_shed_total",
        "Requests shed because every worker for the model is overloaded, by stage \
         (selection, dispatch)"
    );
    describe_counter!(
        "smg_worker_overload_fallback_total",
        "Requests placed when every eligible worker in a pool is overloaded and shedding \
         is off, by stage. A prefill/decode pair counts once"
    );
    describe_counter!(
        "smg_worker_liveness_fallback_total",
        "Requests routed to the least-loaded ready worker because every worker for the model \
         is vetoed and the ready ones are vetoed by the liveness tracker, by stage"
    );
    describe_gauge!(
        "smg_manual_policy_cache_entries",
        "Number of routing entries in manual policy cache. Under Grand Central: the keys its \
         session table holds, each recorded for a request under a sessions rule, placed or not"
    );
    describe_counter!(
        "smg_manual_policy_branch_total",
        "Manual policy selection branch (no_healthy_workers, occupied_hit, occupied_miss, \
         vacant, no_routing_id, cap_respill)"
    );
    describe_counter!(
        "smg_consistent_hashing_policy_branch_total",
        "Consistent hashing policy selection branch (no_healthy_workers, target_worker_hit, \
         target_worker_miss, routing_key_hit, random_fallback)"
    );
    describe_counter!(
        "smg_prefix_hash_policy_branch_total",
        "Prefix hash policy selection branch (no_healthy_workers, no_routing_key, ring_hit, \
         load_balance_walk, fallback_least_load)"
    );
    describe_counter!(
        "smg_routing_key_source_total",
        "Keyed requests by the source that supplied the sticky routing key"
    );
    describe_gauge!(
        "smg_cache_tree_chars",
        "Cache-aware string tree size by model: cached characters plus 1024 for each node, summed across tenants"
    );
    describe_gauge!(
        "smg_cache_tree_tokens",
        "Cache-aware token tree cached tokens by model (summed across tenants)"
    );
    describe_gauge!(
        "smg_cache_tree_tenants",
        "Cache-aware tree tenant count by model and tree (string/token)"
    );
    describe_gauge!(
        "smg_cache_placement_entries",
        "Cache-aware hash-index placement entries by model (keys with a live holder)"
    );
    describe_counter!(
        "smg_cache_aware_policy_branch_total",
        "Cache-aware selection branch by selection policy: tree mode (tree_match, spill, \
         expected_wait_fallback, first_healthy_fallback) and event mode (event_hit, event_miss, \
         event_spill, warmup_slice, warmup_divert)"
    );
    describe_counter!(
        "smg_selection_decisions_total",
        "Prefill and single-worker picks a cache-aware decision made in tree or event mode, by \
         selection policy and outcome against the deepest prefix a worker the decision \
         read holds, as the tree or KV index held it at the decision (blocks the selection's \
         accounting only predicts are not held): miss (no such worker holds one), \
         deepest_holder, shallower_holder, non_holder (holds none, the decision having read \
         every holder), not_deepest (not among the deepest holders the decision gathered, its \
         own prefix unread: shorter, none, or as deep where the gather drew a sample of many \
         tied holders); picks, not requests: a pick a later pass of the same request replaces \
         is counted too"
    );
    describe_histogram!(
        SELECTION_TIME_TO_FIRST_TOKEN_SECONDS,
        "Time to first token of streamed answers by the selection policy and outcome of the \
         prefill or single-worker pick they answered from, and the model smg_router_ttft_seconds \
         labels them with (gRPC only; the clock of smg_router_ttft_seconds, on the buckets of \
         smg_router_time_to_first_token_seconds)"
    );
    describe_counter!(
        "smg_cache_aware_prefix_margin_held_total",
        "Cache-aware affinity picks the spill gate's swing-sized margin alone would have spilled, \
         kept on their holder by the price of the prefix it holds (--balance-prefix-margin-tokens)"
    );
    describe_counter!(
        "smg_policy_inflight_reconciled_total",
        "Policy bookings released at the per-poll in-flight reconciliation because their \
         completion never arrived, by policy"
    );
    describe_counter!(
        "smg_policy_shadow_decisions_total",
        "Shadow decisions of Grand Central beside live ones, by the binding's place in the \
         policy document from 0 (15 stands for every binding from the sixteenth on), by the side \
         the shadow is asked beside (single, prefill, decode, decode-again) and by kind \
         (agreed, other-target, other-outcome, skipped); a shadow that panicked is not counted"
    );
    describe_counter!(POLICY_FAULTS_TOTAL, POLICY_FAULTS_HELP);
    describe_histogram!(
        "smg_cache_aware_match_ratio",
        "The predicted overlap of a cache-aware routing decision as a ratio (0..1), one observation per decision: in tree mode the best prefix match in the tree (matched/input units, whatever branch the decision took); in event mode the chosen worker's overlap in blocks over the request's blocks (0 where the chosen worker holds none: a miss, a spill, a warm-up placement). \
         With --grand-central on: the share of the request's blocks that the policy \
         engine's placement states the chosen worker holds, one observation per placement \
         that states a share. By selection: the selection policy that decided, or engine where \
         the policy engine placed the request"
    );

    describe_counter!(
        "smg_worker_retries_total",
        "Total retry attempts by worker_type and endpoint"
    );
    describe_counter!(
        "smg_worker_retries_exhausted_total",
        "Requests that exhausted all retries by worker_type and endpoint"
    );
    describe_histogram!(
        "smg_worker_retry_backoff_seconds",
        "Retry backoff duration by attempt number"
    );

    smg_service_discovery::describe_series();

    describe_counter!(
        "smg_mcp_tool_calls_total",
        "Total MCP tool invocations by model, tool_name, result"
    );
    describe_histogram!(
        "smg_mcp_tool_duration_seconds",
        "MCP tool execution duration by model, tool_name"
    );
    describe_gauge!("smg_mcp_servers_active", "Active MCP server connections");
    describe_counter!(
        "smg_mcp_tool_iterations_total",
        "Tool loop iterations in Responses API by model"
    );

    describe_counter!(
        "smg_mm_tensors_total",
        "Multimodal tensors sent, by runtime and transport path (shm/inline)"
    );
    describe_counter!(
        "smg_mm_tensor_bytes_total",
        "Multimodal tensor bytes sent, by runtime and transport path (shm/inline)"
    );
    describe_counter!(
        "smg_mm_shm_write_failures_total",
        "SHM tensor write attempts that failed and fell back to inline, by runtime"
    );
    describe_counter!(
        "smg_mm_processing_total",
        "Multimodal requests by processing location (router/worker) and resolution reason"
    );
    describe_gauge!(
        "smg_mm_turbojpeg_available",
        "1 when JPEGs decode through libjpeg-turbo (PIL's pixels), 0 through the pure-Rust fallback"
    );
    describe_gauge!(
        "smg_mm_webp_available",
        "1 when WebP files decode through libwebp, 0 through the pure-Rust fallback"
    );
    // The router-side pixel cache (--mm-pixel-cache-mb): one per process,
    // shared by every model, keyed by image and model configuration.
    describe_counter!(
        "smg_mm_pixel_cache_hits_total",
        "Pixel cache lookups that found the image's preprocessed encoder input, by model"
    );
    describe_counter!(
        "smg_mm_pixel_cache_misses_total",
        "Pixel cache lookups that had to preprocess the image, by model"
    );
    describe_counter!(
        "smg_mm_pixel_cache_budget_bypasses_total",
        "Image requests that bypassed the pixel cache because their working set exceeds its byte budget, by model"
    );
    describe_counter!(
        "smg_mm_pixel_cache_evictions_total",
        "Entries the pixel cache dropped to stay within its byte budget"
    );
    describe_gauge!(
        "smg_mm_pixel_cache_bytes",
        "Bytes of preprocessed encoder inputs the pixel cache holds"
    );
    describe_gauge!("smg_mm_pixel_cache_entries", "Images the pixel cache holds");
    describe_gauge!(
        "smg_mm_inflight_bytes",
        "Bytes of preprocessed media the gateway holds in flight for engines, summed over every router of the process (a gateway in IGW mode builds three, each with the configured budget, so the gauge may read up to three budgets)"
    );
    describe_histogram!(
        "smg_mm_processing_seconds",
        "Seconds a multimodal request spent in a processing stage (config_lookup, media_fetch_decode, preprocess, token_expand, total), by model; pool_queue is one observation per blocking task, the wait for a pool thread, so its count is tasks, not requests"
    );
    describe_histogram!(
        "smg_mm_media_per_request",
        "Media items a generation request carried, by model and modality, counted before any refusal or limit (a refused request counts; a token count does not)"
    );
    describe_histogram!(
        "smg_mm_request_images",
        "Images a generation request carried, by model and the source class of its media (none, inline, remote, hybrid: inline is a data: URL or carried bytes, remote a fetched URL, read over every modality), observed once per request that reaches media resolution, a request without media included (0 under none)"
    );
    describe_counter!(
        "smg_mm_media_items_total",
        "Media items generation requests carried, by model, modality and source (url, data_url, inline, read as the fetch reads them), counted before any refusal or limit"
    );
    describe_histogram!(
        "smg_mm_media_fetch_seconds",
        "Seconds one media fetch and decode took, by model, modality, source and outcome (ok, too_large, client_fault, host_fault)"
    );
    describe_counter!(
        "smg_mm_media_fetch_bytes_total",
        "Bytes the media fetches brought in, by model, modality and source"
    );
    describe_counter!(
        "smg_responses_stream_failures_total",
        "Responses streams that ended with a response.failed terminal, by model and reason"
    );
    describe_counter!(
        "smg_responses_not_stored_total",
        "Responses with store: true whose record or conversation linking was not written, by mode (foreground: the request was answered with the failure; background: the record keeps what it had) and step (record: nothing is stored; linking: the record is stored, its items are not in the conversation)"
    );
    describe_counter!(
        "smg_messages_thread_turns_total",
        "Message-thread turns on the Messages route, by op (create, continue) and outcome (stored: the answer is kept under its id; reissued: kept under a fresh id, the answer's id being a stored turn's; unstored: answered, not kept, a stream cut before its message_stop among them; not_found, mismatch: a continue refused before the model ran)"
    );

    super::runtime_metrics::describe();
    super::history_metrics::describe();

    smg_mesh::init_mesh_metrics();

    // RL control plane metrics (emit only when the plane is enabled).
    smg_rl::init_rl_metrics();

    // Priority scheduler metrics (no-op at scrape time unless the scheduler
    // is enabled and recording).
    use crate::middleware::scheduler::metrics as scheduler_metrics;
    scheduler_metrics::describe();
}

/// Call after recorder installation (see [`start_prometheus`]). Publish protection and retry
/// counters at zero for every label the recording paths can emit. Without a baseline, dashboards
/// cannot distinguish zero from missing data, `absent()` can fire on healthy gateways and
/// `increase()` can miss the first event after restart. Repeating `absolute(0)` is harmless
/// because it never lowers a counter.
pub fn init_startup_series() {
    use metrics_labels::{
        ENDPOINT_AUDIO_TRANSCRIPTIONS, ENDPOINT_CHAT, ENDPOINT_COMPLETIONS, ENDPOINT_DECISIONS,
        ENDPOINT_GENERATE, ENDPOINT_MESSAGES, ENDPOINT_RERANK, ENDPOINT_RESPONSES,
        ENDPOINT_SYSTEMONE, WORKER_DECODE, WORKER_PREFILL, WORKER_REGULAR,
    };
    use smg_worker::health::overload::{STAGE_DISPATCH, STAGE_PD_ADMISSION, STAGE_SELECTION};

    // All stages can shed. Both fallbacks apply only while assembling the candidate pool.
    for stage in [STAGE_SELECTION, STAGE_DISPATCH, STAGE_PD_ADMISSION] {
        counter!("smg_worker_overload_shed_total", "stage" => stage).absolute(0);
    }
    counter!("smg_worker_overload_fallback_total", "stage" => STAGE_SELECTION).absolute(0);
    counter!("smg_worker_liveness_fallback_total", "stage" => STAGE_SELECTION).absolute(0);
    // Expose zero refusals from the first scrape even without a connection limit.
    counter!("smg_http_connections_rejected_total").absolute(0);

    // Keep retry endpoints in sync with `route_to_endpoint` for regular and PD workers.
    for worker_type in [WORKER_REGULAR, WORKER_PREFILL, WORKER_DECODE] {
        for endpoint in [
            ENDPOINT_CHAT,
            ENDPOINT_GENERATE,
            ENDPOINT_COMPLETIONS,
            ENDPOINT_RERANK,
            ENDPOINT_RESPONSES,
            ENDPOINT_DECISIONS,
            ENDPOINT_SYSTEMONE,
            ENDPOINT_MESSAGES,
            ENDPOINT_AUDIO_TRANSCRIPTIONS,
            "other",
        ] {
            counter!(
                "smg_worker_retries_total",
                "worker_type" => worker_type,
                "endpoint" => endpoint
            )
            .absolute(0);
            counter!(
                "smg_worker_retries_exhausted_total",
                "worker_type" => worker_type,
                "endpoint" => endpoint
            )
            .absolute(0);
        }
    }
    // Register the first attempt without a sample so the histogram starts empty.
    let _ = histogram!("smg_worker_retry_backoff_seconds", "attempt" => "1");
    super::heap_profile::init_series();
}

/// Publish process-lifetime totals without scanning or retaining tokenizer instances.
pub(super) fn record_tokenizer_cache_activity() {
    for stats in cache_activity_stats() {
        record_tokenizer_cache_activity_snapshot(stats);
    }
}

pub(super) fn record_detokenize_activity() {
    for stats in decode_activity_stats() {
        counter!("smg_detokenize_prefix_mismatch_total", "kind" => stats.kind)
            .absolute(stats.prefix_mismatches);
    }
}

/// Process-lifetime totals for encode paths chosen at load and inputs the direct encoder declined.
pub(super) fn record_tokenizer_encode_activity() {
    for stats in encode_path_loads() {
        counter!("smg_tokenizer_encode_path_loads_total", "path" => stats.path.as_str())
            .absolute(stats.loads);
    }
    for stats in encode_fallbacks() {
        counter!("smg_tokenizer_encode_fallbacks_total", "reason" => stats.reason)
            .absolute(stats.encodes);
    }
}

#[derive(Default)]
pub(super) struct ShadowsPublished(Mutex<LastRead>);

#[derive(Default)]
struct LastRead {
    document: u64,
    counts: HashMap<(u32, ShadowSide, ShadowKind), u64>,
}

/// At scrape time only, publish shadow counts by binding position, side and kind, including
/// zeros on the first scrape. The last binding row combines all positions from that row on.
/// Hold the lock across the read and increments so concurrent scrapes add each delta once.
/// A new policy document starts at zero. Add its counts in full or absolute counters would
/// stall until they passed the previous values. The previous document's increments after its
/// last scrape go unpublished.
pub(super) fn record_policy_shadow_activity(engine: &InProcess, published: &ShadowsPublished) {
    let mut published = published.0.lock();
    let mut counts = Vec::new();
    let read_under = engine.shadow_counts(|count| counts.push(count));
    if published.document != read_under {
        published.document = read_under;
        published.counts.clear();
    }
    for count in counts {
        let key = (count.binding, count.side, count.kind);
        let last = published.counts.entry(key).or_default();
        let grew = count.count.saturating_sub(*last);
        *last = count.count;
        counter!(
            "smg_policy_shadow_decisions_total",
            "binding" => count.binding.to_string(),
            "side" => count.side.as_str(),
            "kind" => count.kind.as_str()
        )
        .increment(grew);
    }
}

/// Scrape only. Publish caught panics in decisions, stage callbacks for lease or membership
/// events, and upkeep steps, including zero counts on the first scrape. Counts never reset
/// across policy documents during the engine's lifetime, so concurrent scrapes keep the higher
/// value without tracking earlier reads.
pub(super) fn record_policy_fault_activity(engine: &InProcess) {
    let held = [engine.faults(), engine.unheard(), engine.upkeep_faults()];
    for (kind, held) in POLICY_FAULT_KINDS.into_iter().zip(held) {
        counter!(POLICY_FAULTS_TOTAL, "kind" => kind).absolute(held);
    }
}

/// Scrape only. `PolicyRegistry::for_engine` creates no classic manual policy, so this is the
/// sole writer of its cache gauge on gateways running the engine. A sessions rule records a key
/// when it reads it for a decision if space permits, even without placement. Keys survive policy
/// changes until their lifetime ends. An empty table reports zero. The last concurrent write
/// wins, so a scrape may show another scrape's count.
pub(super) fn record_policy_session_keys(engine: &InProcess) {
    let keys = engine.spec().engine().sessions().len();
    gauge!("smg_manual_policy_cache_entries").set(keys as f64);
}

fn record_tokenizer_cache_activity_snapshot(stats: CacheActivityStats) {
    counter!("smg_tokenizer_cache_lookups_total", "layer" => stats.layer, "result" => "hit")
        .absolute(stats.hits);
    counter!("smg_tokenizer_cache_lookups_total", "layer" => stats.layer, "result" => "miss")
        .absolute(stats.misses);
    counter!("smg_tokenizer_cache_evictions_total", "layer" => stats.layer)
        .absolute(stats.evictions);
    counter!("smg_tokenizer_cache_reused_bytes_total", "layer" => stats.layer)
        .absolute(stats.reused_bytes);
}

#[expect(
    clippy::expect_used,
    reason = "startup initialization — metrics exporter must be installed or the process cannot serve metrics"
)]
pub fn start_prometheus(config: PrometheusConfig) -> PrometheusHandle {
    let bucket_overrides = histogram_bucket_overrides(config.duration_buckets);
    let mut builder =
        PrometheusBuilder::new().upkeep_timeout(Duration::from_secs(UPKEEP_INTERVAL_SECS));
    for (matcher, buckets) in &bucket_overrides {
        builder = builder
            .set_buckets_for_metric(matcher.clone(), buckets)
            .expect("histogram bucket overrides are not empty");
    }
    let recorder = builder.build_recorder();
    let handle = recorder.handle();

    // Keep worker series removable with their worker and match the exporter's buckets and
    // quantiles. If `keep_histograms` succeeds, bucketed histograms without a `worker` label
    // also use the store's fixed cells and render after the exporter's text.
    let workers = Arc::new(WorkerSeries::new(DistributionBuilder::new(
        parse_quantiles(DEFAULT_SUMMARY_QUANTILES),
        None,
        None,
        None,
        Some(bucket_overrides),
        None,
    )));
    worker_series::install(Arc::clone(&workers));
    metrics::set_global_recorder(WorkerSeriesRecorder::new(recorder, workers))
        .expect("failed to install Prometheus recorder");
    handles::recorder_installed();
    #[cfg(all(
        feature = "jemalloc-stats",
        not(target_env = "msvc"),
        not(target_env = "musl")
    ))]
    allocator_stats::start_reporting();

    // Register descriptions after `set_global_recorder` or the no-op recorder discards them,
    // leaving `/metrics` with `# TYPE` lines but no `# HELP`.
    init_metrics();

    handle
}

/// The exporter's default summary quantiles, for the summaries of the
/// per-worker store (`PrometheusBuilder` keeps its own copy private).
const DEFAULT_SUMMARY_QUANTILES: &[f64] = &[0.0, 0.5, 0.9, 0.95, 0.99, 0.999, 1.0];

/// Matched names render as histograms. Others yield summary quantiles, unsuitable for heatmaps
/// or aggregation across workers, gateways or time windows. TTFT and TPOT keep request-duration
/// buckets for recording rules that depend on `le`. Both dispatch waits and decode admission wait
/// share those buckets. `--prometheus-duration-buckets` overrides them but leaves the dedicated
/// first-token and per-output-token buckets alone.
fn histogram_bucket_overrides(duration_buckets: Option<Vec<f64>>) -> HashMap<Matcher, Vec<f64>> {
    let duration_matcher = Matcher::Suffix(String::from("duration_seconds"));
    let duration_bucket: Vec<f64> = duration_buckets.unwrap_or_else(|| {
        vec![
            0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 15.0, 30.0, 45.0,
            60.0, 90.0, 120.0, 180.0, 240.0, 300.0, 480.0, 900.0, 1200.0, 1800.0, 2700.0, 3600.0,
            5400.0, 7200.0,
        ]
    });

    // Default request buckets are too coarse for 0–1 s of event-loop wake drift.
    let canary_matcher = Matcher::Full(super::runtime_metrics::EVENT_LOOP_DELAY_SECONDS.into());

    let ttft_matcher = Matcher::Suffix(String::from("ttft_seconds"));
    let tpot_matcher = Matcher::Suffix(String::from("tpot_seconds"));

    let dispatch_wait_matcher = Matcher::Full(String::from(DISPATCH_WAIT_SECONDS));
    let dispatch_wait_after_body_matcher =
        Matcher::Full(String::from(DISPATCH_WAIT_AFTER_BODY_SECONDS));
    let pd_admission_wait_matcher = Matcher::Full(String::from(PD_ADMISSION_WAIT_SECONDS));

    let first_token_matcher = Matcher::Full(String::from(TIME_TO_FIRST_TOKEN_SECONDS));
    let selection_first_token_matcher =
        Matcher::Full(String::from(SELECTION_TIME_TO_FIRST_TOKEN_SECONDS));
    let per_output_token_matcher =
        Matcher::Full(String::from(REQUEST_TIME_PER_OUTPUT_TOKEN_SECONDS));

    let match_ratio_matcher = Matcher::Full(String::from("smg_cache_aware_match_ratio"));

    let kv_lag_matcher = Matcher::Full(String::from(KV_EVENT_LAG_SECONDS));

    let kv_lookup_matcher = Matcher::Full(String::from("smg_kv_index_lookup_seconds"));
    let kv_apply_matcher = Matcher::Full(String::from(KV_EVENT_APPLY_SECONDS));

    let retry_backoff_matcher = Matcher::Full(String::from("smg_worker_retry_backoff_seconds"));

    // Malformed runs can span a single marker or a whole answer.
    let malformed_bytes_matcher = Matcher::Full(String::from(symphony_telemetry::MALFORMED_BYTES));
    let mm_processing_matcher = Matcher::Full(String::from("smg_mm_processing_seconds"));
    let mm_fetch_matcher = Matcher::Full(String::from("smg_mm_media_fetch_seconds"));
    let mm_per_request_matcher = Matcher::Full(String::from("smg_mm_media_per_request"));
    let mm_request_images_matcher = Matcher::Full(String::from("smg_mm_request_images"));

    HashMap::from([
        (duration_matcher, duration_bucket.clone()),
        (ttft_matcher, duration_bucket.clone()),
        (tpot_matcher, duration_bucket.clone()),
        (dispatch_wait_matcher, duration_bucket.clone()),
        (dispatch_wait_after_body_matcher, duration_bucket.clone()),
        (pd_admission_wait_matcher, duration_bucket),
        (first_token_matcher, TIME_TO_FIRST_TOKEN_BUCKETS.to_vec()),
        (
            selection_first_token_matcher,
            TIME_TO_FIRST_TOKEN_BUCKETS.to_vec(),
        ),
        (
            per_output_token_matcher,
            REQUEST_TIME_PER_OUTPUT_TOKEN_BUCKETS.to_vec(),
        ),
        (
            canary_matcher,
            super::runtime_metrics::EVENT_LOOP_DELAY_BUCKETS.to_vec(),
        ),
        (
            match_ratio_matcher,
            CACHE_AWARE_MATCH_RATIO_BUCKETS.to_vec(),
        ),
        (kv_lookup_matcher, KV_INDEX_MICRO_BUCKETS.to_vec()),
        (kv_apply_matcher, KV_INDEX_MICRO_BUCKETS.to_vec()),
        (kv_lag_matcher, KV_EVENT_LAG_BUCKETS.to_vec()),
        (retry_backoff_matcher, WORKER_RETRY_BACKOFF_BUCKETS.to_vec()),
        (
            malformed_bytes_matcher,
            symphony_telemetry::MALFORMED_BYTES_BUCKETS.to_vec(),
        ),
        (mm_processing_matcher, MM_SECONDS_BUCKETS.to_vec()),
        (mm_fetch_matcher, MM_SECONDS_BUCKETS.to_vec()),
        (
            mm_per_request_matcher,
            MM_MEDIA_PER_REQUEST_BUCKETS.to_vec(),
        ),
        (
            mm_request_images_matcher,
            MM_REQUEST_IMAGES_BUCKETS.to_vec(),
        ),
    ])
}

#[cfg(all(
    feature = "jemalloc-stats",
    not(target_env = "msvc"),
    not(target_env = "musl")
))]
pub(crate) mod allocator_stats;

/// Intern dynamic labels to share allocations. Static labels use the metrics crate's cache.
pub struct Metrics;

/// A gRPC stream aborted at the engine after the gateway's own stop ended every choice for
/// the client while the engine was still generating.
pub struct LocalStopAbort<'a> {
    pub router_type: &'static str,
    pub backend_type: &'static str,
    pub model_id: &'a str,
    pub endpoint: &'static str,
    /// Output tokens read before abort that the engine streamed past each choice's own stop.
    pub tail_tokens: u64,
}

/// See [`Metrics::record_streaming_metrics`] for when to report each gRPC answer.
pub struct StreamingMetricsParams<'a> {
    pub router_type: &'static str,
    pub backend_type: &'static str,
    pub model_id: &'a str,
    pub endpoint: &'static str,
    /// Time to first token. `None` for collected answers or streams without a first-token timestamp.
    pub ttft: Option<Duration>,
    /// Edge entry to the answering attempt's RPC dispatch, or `None` without an entry stamp.
    /// For later Responses tool turns, measure from the start of the turn.
    pub dispatch_wait: Option<Duration>,
    /// Supply with `dispatch_wait`, subtracting only time spent waiting for the client upload.
    /// The waits are equal if the body arrived whole or the generation read no body.
    pub dispatch_wait_after_body: Option<Duration>,
    pub generation_duration: Duration,
    /// Input token count (None for endpoints that don't track this)
    pub input_tokens: Option<u64>,
    /// Prompt tokens the engine reported it served from its cache (None for
    /// endpoints that don't track this)
    pub cached_tokens: Option<u64>,
    pub output_tokens: u64,
    /// The class of the cache-aware pick the answer came from, when one
    /// chose its worker: its first token is filed under it too.
    pub selection: Option<PickClass>,
}

impl Metrics {
    pub fn record_router_request(
        router_type: &'static str,
        backend_type: &'static str,
        connection_mode: &'static str,
        model_id: &str,
        endpoint: &'static str,
        streaming: &'static str,
    ) {
        RouterMetrics::record_router_request(
            router_type,
            backend_type,
            connection_mode,
            model_id,
            endpoint,
            streaming,
        );
    }
    pub fn record_router_duration(
        router_type: &'static str,
        backend_type: &'static str,
        connection_mode: &'static str,
        model_id: &str,
        endpoint: &'static str,
        duration: Duration,
    ) {
        RouterMetrics::record_router_duration(
            router_type,
            backend_type,
            connection_mode,
            model_id,
            endpoint,
            duration,
        );
    }
    pub fn record_router_error(
        router_type: &'static str,
        backend_type: &'static str,
        connection_mode: &'static str,
        model_id: &str,
        endpoint: &'static str,
        error_type: &'static str,
        reason: &'static str,
    ) {
        RouterMetrics::record_router_error(
            router_type,
            backend_type,
            connection_mode,
            model_id,
            endpoint,
            error_type,
            reason,
        );
    }
    pub fn record_worker_retry(worker_type: &'static str, endpoint: &'static str) {
        RouterMetrics::record_worker_retry(worker_type, endpoint);
    }
    pub fn record_worker_retries_exhausted(worker_type: &'static str, endpoint: &'static str) {
        RouterMetrics::record_worker_retries_exhausted(worker_type, endpoint);
    }
    pub fn record_worker_retry_backoff(attempt: u32, duration: Duration) {
        RouterMetrics::record_worker_retry_backoff(attempt, duration);
    }
    pub fn record_mcp_tool_call(model_id: &str, tool_name: &str, result: &'static str) {
        RouterMetrics::record_mcp_tool_call(model_id, tool_name, result);
    }
    pub fn record_mcp_tool_duration(model_id: &str, tool_name: &str, duration: Duration) {
        RouterMetrics::record_mcp_tool_duration(model_id, tool_name, duration);
    }
    pub fn record_mcp_tool_iteration(model_id: &str) {
        RouterMetrics::record_mcp_tool_iteration(model_id);
    }
    /// Count arrivals immediately so the metric reflects when clients send requests.
    pub fn record_http_request(method: &'static str, path: &str) {
        let build = || {
            let path_interned = intern_string(path);
            counter!(
                "smg_http_requests_total",
                "method" => method,
                "path" => path_interned,
            )
        };
        if !handles::keep_handles() {
            build().increment(1);
            return;
        }
        handles::HTTP_REQUESTS.with_borrow_mut(|by_method| {
            handles::with_handle(
                by_method.entry(method).or_default(),
                path,
                build,
                |counter| {
                    counter.increment(1);
                },
            );
        });
    }

    pub fn record_http_duration(method: &'static str, path: &str, duration: Duration) {
        let build = || {
            let path_interned = intern_string(path);
            histogram!(
                "smg_http_request_duration_seconds",
                "method" => method,
                "path" => path_interned
            )
        };
        let seconds = duration.as_secs_f64();
        if !handles::keep_handles() {
            build().record(seconds);
            return;
        }
        handles::HTTP_DURATIONS.with_borrow_mut(|by_method| {
            handles::with_handle(
                by_method.entry(method).or_default(),
                path,
                build,
                |histogram| {
                    histogram.record(seconds);
                },
            );
        });
    }

    /// Despite the name, pass the edge tracker's count of in-flight HTTP requests.
    pub fn set_http_connections_active(count: usize) {
        handles::with_single(
            &handles::HTTP_CONNECTIONS_ACTIVE,
            || gauge!("smg_http_connections_active"),
            |active| active.set(count as f64),
        );
    }

    pub fn record_http_response(path: &str, status_code: u16, error_code: &str) {
        let build = || {
            let path_interned = intern_string(path);
            let status_str: Cow<'static, str> = status_code_to_cow(status_code);
            let error_interned = intern_string(error_code);
            counter!(
                "smg_http_responses_total",
                "path" => path_interned,
                "status_code" => status_str,
                "error_code" => error_interned
            )
        };
        if !handles::keep_handles() {
            build().increment(1);
            return;
        }
        handles::HTTP_RESPONSES.with_borrow_mut(|by_path| {
            handles::with_handle(
                handles::nested(by_path, path)
                    .entry(status_code)
                    .or_default(),
                error_code,
                build,
                |counter| counter.increment(1),
            );
        });
    }

    /// Count connections closed by the HTTP edge's `header_read` or `idle` timeout.
    pub fn record_http_connection_timeout(timeout: &'static str) {
        counter!(
            "smg_http_connection_timeouts_total",
            "timeout" => timeout
        )
        .increment(1);
    }

    /// Count connections closed at accept for exceeding the connection limit.
    pub fn record_http_connection_rejected() {
        counter!("smg_http_connections_rejected_total").increment(1);
    }

    pub fn record_http_rate_limit(result: &'static str) {
        handles::with_static(
            &handles::HTTP_RATE_LIMITS,
            result,
            || counter!("smg_http_rate_limit_total", "result" => result),
            |count| count.increment(1),
        );
    }

    pub fn record_admission_queue_entered() {
        handles::with_single(
            &handles::ADMISSION_QUEUE_DEPTH,
            || gauge!("smg_admission_queue_depth"),
            |depth| depth.increment(1.0),
        );
    }

    /// Track a request leaving the admission queue (admitted, rejected, or cancelled).
    pub fn record_admission_queue_exited() {
        handles::with_single(
            &handles::ADMISSION_QUEUE_DEPTH,
            || gauge!("smg_admission_queue_depth"),
            |depth| depth.decrement(1.0),
        );
    }

    pub fn record_admission_rejected(reason: &'static str) {
        counter!(
            "smg_admission_queue_rejected_total",
            "reason" => reason
        )
        .increment(1);
    }

    /// Count one request per acquired admission permit, regardless of its token count.
    pub fn record_admission_inflight_acquired() {
        handles::with_single(
            &handles::ADMISSION_INFLIGHT,
            || gauge!("smg_admission_inflight"),
            |inflight| inflight.increment(1.0),
        );
    }

    pub fn record_admission_inflight_released() {
        handles::with_single(
            &handles::ADMISSION_INFLIGHT,
            || gauge!("smg_admission_inflight"),
            |inflight| inflight.decrement(1.0),
        );
    }

    /// Record one multimodal tensor sent over `path` ("inline"|"shm"|"remote") for `runtime`.
    pub fn record_mm_tensor(runtime: &'static str, path: &'static str, nbytes: usize) {
        counter!("smg_mm_tensors_total", "runtime" => runtime, "path" => path).increment(1);
        counter!("smg_mm_tensor_bytes_total", "runtime" => runtime, "path" => path)
            .increment(nbytes as u64);
    }

    /// Record a SHM tensor write that failed and fell back to inline, for `runtime`.
    pub fn record_mm_shm_write_failure(runtime: &'static str) {
        counter!("smg_mm_shm_write_failures_total", "runtime" => runtime).increment(1);
    }

    pub fn set_mm_turbojpeg_available(available: bool) {
        gauge!("smg_mm_turbojpeg_available").set(if available { 1.0 } else { 0.0 });
    }

    pub fn set_mm_webp_available(available: bool) {
        gauge!("smg_mm_webp_available").set(if available { 1.0 } else { 0.0 });
    }

    /// Call at pixel cache construction so occupancy and evictions appear on the first scrape.
    pub fn init_mm_pixel_cache_series() {
        counter!("smg_mm_pixel_cache_evictions_total").absolute(0);
        gauge!("smg_mm_pixel_cache_bytes").set(0.0);
        gauge!("smg_mm_pixel_cache_entries").set(0.0);
    }

    /// Call at media pipeline construction so in-flight bytes appear on the first scrape.
    pub fn init_mm_inflight_series() {
        gauge!("smg_mm_inflight_bytes").set(0.0);
    }

    /// Count preprocessed media bytes from reservation to release, even without a budget.
    /// With a budget, count the bytes it charges. The gauge sums requests across all routers in
    /// the process. In IGW mode three gRPC routers each have the configured budget, so the gauge
    /// may reach three budgets without refusals.
    pub fn record_mm_inflight_reserved(bytes: usize) {
        gauge!("smg_mm_inflight_bytes").increment(bytes as f64);
    }

    pub fn record_mm_inflight_released(bytes: usize) {
        gauge!("smg_mm_inflight_bytes").decrement(bytes as f64);
    }

    /// Hits reuse preprocessed encoder input. Misses preprocess the image. Publish both counters
    /// from the model's first lookup so the hit rate is available immediately.
    pub fn record_mm_pixel_cache_lookup(model_id: &str, hit: bool) {
        let model = intern_model_label(model_id);
        counter!("smg_mm_pixel_cache_hits_total", "model" => model.clone())
            .increment(u64::from(hit));
        counter!("smg_mm_pixel_cache_misses_total", "model" => model).increment(u64::from(!hit));
    }

    /// A request bypassed pixel cache lookup because its working set is too large.
    pub fn record_mm_pixel_cache_budget_bypass(model_id: &str) {
        counter!(
            "smg_mm_pixel_cache_budget_bypasses_total",
            "model" => intern_model_label(model_id)
        )
        .increment(1);
    }

    /// Pass evictions needed to meet the budget and the bytes and entries left after insertion.
    pub fn record_mm_pixel_cache_insert(evicted: u64, bytes: usize, entries: usize) {
        counter!("smg_mm_pixel_cache_evictions_total").increment(evicted);
        gauge!("smg_mm_pixel_cache_bytes").set(bytes as f64);
        gauge!("smg_mm_pixel_cache_entries").set(entries as f64);
    }

    /// For streams ending in `response.failed`, limit `reason` to `stream_error`, `server_error`
    /// or `other`.
    pub fn record_responses_stream_failure(model_id: &str, reason: &'static str) {
        let model = intern_model_label(model_id);
        counter!(
            "smg_responses_stream_failures_total",
            "model" => model,
            "reason" => reason
        )
        .increment(1);
    }

    /// For `store: true` in `foreground` or `background` mode, use `record` if the response
    /// write failed. Use `linking` if the record was stored but its items were left unlinked.
    pub fn record_response_not_stored(mode: &'static str, step: &'static str) {
        counter!(
            "smg_responses_not_stored_total",
            "mode" => mode,
            "step" => step
        )
        .increment(1);
    }

    /// For `create` or `continue`, report the turn's outcome.
    /// - `stored` keeps the answer's ID. On collision with a stored turn, `reissued` uses a
    ///   fresh ID in both the store and the answer.
    /// - `unstored` includes cut streams, errors, unreadable replies and refused writes.
    /// - `not_found` and `mismatch` reject a continuation before the model runs.
    pub fn record_message_thread_turn(op: &'static str, outcome: &'static str) {
        counter!(
            "smg_messages_thread_turns_total",
            "op" => op,
            "outcome" => outcome
        )
        .increment(1);
    }

    /// Record where a multimodal request's media is processed and why.
    pub fn record_mm_processing(model_id: &str, mode: &'static str, reason: &'static str) {
        let model = intern_model_label(model_id);
        counter!(
            "smg_mm_processing_total",
            "model" => model,
            "mode" => mode,
            "reason" => reason
        )
        .increment(1);
    }

    pub fn interned_model_label(model_id: &str) -> Arc<str> {
        intern_model_label(model_id)
    }

    /// Use the timing log's clock readings for `config_lookup`, `media_fetch_decode`,
    /// `preprocess`, `token_expand` and `total`. For `pool_queue`, record the wait before
    /// execution once per blocking task.
    pub fn record_mm_processing_stage(model_id: &str, stage: &'static str, seconds: f64) {
        let model = intern_model_label(model_id);
        histogram!("smg_mm_processing_seconds", "model" => model, "stage" => stage).record(seconds);
    }

    /// Count each modality present once per generation request before checking limits. Split
    /// `count` by `url`, `data_url` and `inline` in `by_source`. Zero source counts are skipped.
    pub fn record_mm_request_media(
        model_id: &str,
        modality: llm_multimodal::Modality,
        count: usize,
        by_source: &[(&'static str, usize)],
    ) {
        let model = intern_model_label(model_id);
        let modality = mm_modality_label(modality);
        histogram!(
            "smg_mm_media_per_request",
            "model" => model.clone(),
            "modality" => modality
        )
        .record(count as f64);
        for (source, items) in by_source {
            if *items > 0 {
                counter!(
                    "smg_mm_media_items_total",
                    "model" => model.clone(),
                    "modality" => modality,
                    "source" => *source
                )
                .increment(*items as u64);
            }
        }
    }

    /// Record once per generation request reaching media resolution. Classify sources across all
    /// modalities (`none`, `inline`, `remote`, `hybrid`). No media means zero under `none`.
    /// The zero bucket also includes requests carrying only other modalities.
    pub fn record_mm_request_images(model_id: &str, source_class: &'static str, images: usize) {
        let build = |model: Arc<str>| {
            histogram!(
                "smg_mm_request_images",
                "model" => model,
                "source_class" => source_class
            )
        };
        if !handles::keep_handles() {
            build(intern_model_label(model_id)).record(images as f64);
            return;
        }
        handles::MM_REQUEST_IMAGES.with_borrow_mut(|by_class| {
            handles::with_model_handle(
                by_class.entry(source_class).or_default(),
                model_id,
                build,
                |seen| seen.record(images as f64),
            );
        });
    }

    pub fn record_mm_fetch(model_id: &str, report: &llm_multimodal::FetchReport) {
        let model = intern_model_label(model_id);
        let modality = mm_modality_label(report.modality);
        let source = report.source.as_str();
        histogram!(
            "smg_mm_media_fetch_seconds",
            "model" => model.clone(),
            "modality" => modality,
            "source" => source,
            "outcome" => report.outcome.as_str()
        )
        .record(report.duration.as_secs_f64());
        if report.bytes > 0 {
            counter!(
                "smg_mm_media_fetch_bytes_total",
                "model" => model,
                "modality" => modality,
                "source" => source
            )
            .increment(report.bytes as u64);
        }
    }

    /// Record a single-shot resend after a pre-response transport failure.
    pub fn record_upstream_send_retry(router_type: &'static str) {
        counter!(
            "smg_router_upstream_send_retries_total",
            "router_type" => router_type
        )
        .increment(1);
    }

    pub(crate) fn record_controller_ask(kind: &'static str, heard: bool, elapsed: Duration) {
        let outcome = if heard { "answered" } else { "unanswered" };
        let build =
            || histogram!(CONTROLLER_ASK_DURATION_SECONDS, "kind" => kind, "outcome" => outcome);
        let record = |h: &metrics::Histogram| h.record(elapsed.as_secs_f64());
        handles::with_static(&handles::CONTROLLER_ASKS, (kind, outcome), build, record);
    }

    /// Record one per-request body-path decision with its dominant reason.
    pub fn record_request_body_path(path: &'static str, reason: &'static str) {
        handles::with_static(
            &handles::REQUEST_BODY_PATHS,
            (path, reason),
            || {
                counter!(
                    "smg_router_request_body_path_total",
                    "path" => path,
                    "reason" => reason
                )
            },
            |count| count.increment(1),
        );
    }

    /// With retries disabled, measure buffers freed at dispatch by serialized upstream body size.
    pub fn record_request_buffers_released_early(bytes: usize) {
        handles::with_single(
            &handles::REQUEST_BUFFERS_RELEASED_EARLY,
            || counter!("smg_router_request_buffers_released_early_bytes_total"),
            |total| total.increment(bytes as u64),
        );
    }

    pub fn record_router_upstream_response(
        router_type: &'static str,
        status_code: u16,
        error_code: &str,
    ) {
        let status_str: Cow<'static, str> = status_code_to_cow(status_code);
        let error_interned = intern_string(error_code);
        counter!(
            "smg_router_upstream_responses_total",
            "router_type" => router_type,
            "status_code" => status_str,
            "error_code" => error_interned
        )
        .increment(1);
    }

    /// Record [`LocalStopAbort`] at most once per stream, so handles need no caching.
    pub fn record_local_stop_abort(abort: LocalStopAbort<'_>) {
        let LocalStopAbort {
            router_type,
            backend_type,
            model_id,
            endpoint,
            tail_tokens,
        } = abort;
        let model = intern_model_label(model_id);
        counter!(
            "smg_router_local_stop_aborts_total",
            "router_type" => router_type,
            "backend_type" => backend_type,
            "model" => model.clone(),
            "endpoint" => endpoint
        )
        .increment(1);
        counter!(
            "smg_router_local_stop_tail_tokens_total",
            "router_type" => router_type,
            "backend_type" => backend_type,
            "model" => model,
            "endpoint" => endpoint
        )
        .increment(tail_tokens);
    }

    /// Record once per gRPC answer (once per Responses tool turn), at stream end or when building
    /// a collected response. Collection exposes no first token, so it records no TTFT or TPOT.
    /// Record supplied dispatch waits even for collected answers and streams without a first token.
    /// Both waits end at dispatch and share TTFT's labels. They retain authentication, admission
    /// wait and WASM execution in that interval. When a stream has both TTFT and `dispatch_wait`,
    /// their sum gives time to first token from edge entry or the later tool turn's start.
    pub fn record_streaming_metrics(params: StreamingMetricsParams<'_>) {
        let StreamingMetricsParams {
            router_type,
            backend_type,
            model_id,
            endpoint,
            ttft,
            dispatch_wait,
            dispatch_wait_after_body,
            generation_duration,
            input_tokens,
            cached_tokens,
            output_tokens,
            selection,
        } = params;
        if let (Some(class), Some(ttft)) = (selection, ttft) {
            Self::record_selection_first_token(model_id, class, ttft);
        }

        // TPOT is only meaningful past the first token.
        let tpot = ttft.and_then(|ttft| {
            (output_tokens > 1)
                .then(|| generation_duration.saturating_sub(ttft) / (output_tokens as u32 - 1))
        });

        let model = || intern_model_label(model_id);
        let duration_histogram = |name: &'static str| {
            histogram!(
                name,
                "router_type" => router_type,
                "backend_type" => backend_type,
                "model" => model(),
                "endpoint" => endpoint
            )
        };
        let ttft_histogram = || duration_histogram("smg_router_ttft_seconds");
        let dispatch_wait_histogram = || duration_histogram(DISPATCH_WAIT_SECONDS);
        let dispatch_wait_after_body_histogram =
            || duration_histogram(DISPATCH_WAIT_AFTER_BODY_SECONDS);
        let tpot_histogram = || duration_histogram("smg_router_tpot_seconds");
        let first_token_histogram = || duration_histogram(TIME_TO_FIRST_TOKEN_SECONDS);
        let per_output_token_histogram =
            || duration_histogram(REQUEST_TIME_PER_OUTPUT_TOKEN_SECONDS);
        let generation_histogram = || duration_histogram("smg_router_generation_duration_seconds");
        let tokens_counter = |token_type: &'static str| {
            counter!(
                "smg_router_tokens_total",
                "router_type" => router_type,
                "backend_type" => backend_type,
                "model" => model(),
                "endpoint" => endpoint,
                "token_type" => token_type
            )
        };
        let input_counter = || tokens_counter(metrics_labels::TOKEN_INPUT);
        let output_counter = || tokens_counter(metrics_labels::TOKEN_OUTPUT);
        let cached_counter = || tokens_counter(metrics_labels::TOKEN_CACHED);

        if !handles::keep_handles() {
            if let Some(ttft) = ttft {
                let seconds = ttft.as_secs_f64();
                ttft_histogram().record(seconds);
                first_token_histogram().record(seconds);
            }
            if let Some(wait) = dispatch_wait {
                dispatch_wait_histogram().record(wait.as_secs_f64());
            }
            if let Some(wait) = dispatch_wait_after_body {
                dispatch_wait_after_body_histogram().record(wait.as_secs_f64());
            }
            if let Some(tpot) = tpot {
                let seconds = tpot.as_secs_f64();
                tpot_histogram().record(seconds);
                per_output_token_histogram().record(seconds);
            }
            generation_histogram().record(generation_duration.as_secs_f64());
            if let Some(input) = input_tokens {
                input_counter().increment(input);
            }
            if let Some(cached) = cached_tokens {
                cached_counter().increment(cached);
            }
            output_counter().increment(output_tokens);
            return;
        }

        let labels = handles::StreamLabels {
            router_type,
            backend_type,
            endpoint,
        };
        handles::STREAMS.with_borrow_mut(|by_labels| {
            handles::with_model_handle(
                by_labels.entry(labels).or_default(),
                model_id,
                |_label| handles::StreamHandles::default(),
                |kept| {
                    if let Some(ttft) = ttft {
                        let seconds = ttft.as_secs_f64();
                        kept.ttft.get_or_init(ttft_histogram).record(seconds);
                        kept.first_token
                            .get_or_init(first_token_histogram)
                            .record(seconds);
                    }
                    if let Some(wait) = dispatch_wait {
                        kept.dispatch_wait
                            .get_or_init(dispatch_wait_histogram)
                            .record(wait.as_secs_f64());
                    }
                    if let Some(wait) = dispatch_wait_after_body {
                        kept.dispatch_wait_after_body
                            .get_or_init(dispatch_wait_after_body_histogram)
                            .record(wait.as_secs_f64());
                    }
                    if let Some(tpot) = tpot {
                        let seconds = tpot.as_secs_f64();
                        kept.tpot.get_or_init(tpot_histogram).record(seconds);
                        kept.per_output_token
                            .get_or_init(per_output_token_histogram)
                            .record(seconds);
                    }
                    kept.generation
                        .get_or_init(generation_histogram)
                        .record(generation_duration.as_secs_f64());
                    if let Some(input) = input_tokens {
                        kept.input_tokens
                            .get_or_init(input_counter)
                            .increment(input);
                    }
                    if let Some(cached) = cached_tokens {
                        kept.cached_tokens
                            .get_or_init(cached_counter)
                            .increment(cached);
                    }
                    kept.output_tokens
                        .get_or_init(output_counter)
                        .increment(output_tokens);
                },
            );
        });
    }

    /// From prefill dispatch through draining its response. See [`Self::record_pd_ttft`].
    pub fn record_pd_prefill_duration(
        backend_type: &'static str,
        model_id: &str,
        runtime: &'static str,
        duration: Duration,
    ) {
        let model = intern_model_label(model_id);
        histogram!(
            "smg_pd_prefill_duration_seconds",
            "backend_type" => backend_type,
            "model" => model,
            "runtime" => runtime
        )
        .record(duration.as_secs_f64());
    }

    /// Sequential dispatch only. The name stays for compatibility. Measure just the gateway relay
    /// from drained prefill response to decode dispatch. The engines' KV transfer falls within
    /// [`Self::record_pd_decode_ttft`].
    pub fn record_pd_kv_transfer_duration(
        backend_type: &'static str,
        model_id: &str,
        runtime: &'static str,
        duration: Duration,
    ) {
        let model = intern_model_label(model_id);
        histogram!(
            "smg_pd_kv_transfer_duration_seconds",
            "backend_type" => backend_type,
            "model" => model,
            "runtime" => runtime
        )
        .record(duration.as_secs_f64());
    }

    /// From decode dispatch to the first decode token, including engine KV transfer and decode
    /// scheduling under sequential dispatch. See [`Self::record_pd_ttft`] for parallel dispatch.
    pub fn record_pd_decode_ttft(
        backend_type: &'static str,
        model_id: &str,
        runtime: &'static str,
        duration: Duration,
    ) {
        let model = intern_model_label(model_id);
        histogram!(
            "smg_pd_decode_ttft_seconds",
            "backend_type" => backend_type,
            "model" => model,
            "runtime" => runtime
        )
        .record(duration.as_secs_f64());
    }

    /// Measure PD durations on a monotonic clock once per request, never per retry. Only the
    /// gateway sees both sides. TTFT runs from prefill dispatch to the first decode token (the
    /// decode response head on HTTP). On gRPC streams `smg_router_ttft_seconds{backend_type="pd"}`
    /// shares that start. This family adds the runtime label.
    /// Under sequential gRPC dispatch, prefill, relay and decode add up exactly to TTFT.
    /// Parallel dispatch sends both sides together, so decode covers all of TTFT without a relay.
    pub fn record_pd_ttft(
        backend_type: &'static str,
        model_id: &str,
        runtime: &'static str,
        duration: Duration,
    ) {
        let model = intern_model_label(model_id);
        histogram!(
            "smg_pd_ttft_seconds",
            "backend_type" => backend_type,
            "model" => model,
            "runtime" => runtime
        )
        .record(duration.as_secs_f64());
    }

    /// Record a KV connector mode decision (mooncake/nixl/moriio/store/passthrough).
    pub fn record_pd_kv_connector_mode(mode: &'static str) {
        counter!(
            "smg_pd_kv_connector_mode_total",
            "mode" => mode
        )
        .increment(1);
    }

    /// Record a PD bootstrap injection failure.
    pub fn record_pd_bootstrap_failure() {
        counter!("smg_pd_bootstrap_failures_total").increment(1);
    }

    /// Record a PD KV-transfer failure (missing connector params at handoff).
    pub fn record_pd_kv_transfer_failure() {
        counter!("smg_pd_kv_transfer_failures_total").increment(1);
    }

    /// Record a PD dispatch that had to wait for a decode admission slot.
    pub fn record_pd_admission_wait() {
        counter!("smg_pd_admission_waits_total").increment(1);
    }

    /// Track a PD dispatch entering the decode admission wait queue.
    pub fn record_pd_admission_queue_entered() {
        gauge!("smg_pd_admission_queued").increment(1.0);
    }

    /// Track a PD dispatch leaving the decode admission wait queue.
    pub fn record_pd_admission_queue_exited() {
        gauge!("smg_pd_admission_queued").decrement(1.0);
    }

    /// Record time spent waiting in the decode admission queue.
    pub fn record_pd_admission_wait_duration(duration: Duration) {
        histogram!(PD_ADMISSION_WAIT_SECONDS).record(duration.as_secs_f64());
    }

    /// Record a PD dispatch shed because no decode slot freed in time.
    pub fn record_pd_admission_shed() {
        counter!("smg_pd_admission_sheds_total").increment(1);
    }

    /// The PD gate claims slots against the decode worker's running window. When the engine
    /// reports none, the gate abstains for that worker and the gauge reads zero.
    pub fn set_pd_admission_window(worker_url: &str, window: Option<u16>) {
        let worker = intern_string(worker_url);
        gauge!("smg_pd_admission_window", "worker" => worker).set(window.map_or(0.0, f64::from));
    }

    /// Set the number of requests SMG has admitted to a prefill worker.
    pub fn set_pd_prefill_admission_inflight(worker_url: &str, count: usize) {
        let worker = intern_string(worker_url);
        gauge!(
            "smg_pd_prefill_admission_inflight",
            "worker" => worker
        )
        .set(count as f64);
    }

    /// Set the depth of the Router-wide Prefill admission queue.
    pub fn set_pd_prefill_admission_queued(depth: usize) {
        gauge!("smg_pd_prefill_admission_queued").set(depth as f64);
    }

    pub fn record_pd_prefill_admission_wait(duration: Duration) {
        histogram!("smg_pd_prefill_admission_wait_seconds").record(duration.as_secs_f64());
    }

    /// Record a Prefill admission rejection (queue full or timeout).
    pub fn record_pd_prefill_admission_rejection(reason: &'static str) {
        counter!(
            "smg_pd_prefill_admission_rejections_total",
            "reason" => reason
        )
        .increment(1);
    }

    pub fn record_worker_selection(
        worker_type: &'static str,
        connection_mode: &'static str,
        model_id: &str,
        policy: &'static str,
    ) {
        let build = |model: Arc<str>| {
            counter!(
                "smg_worker_selection_total",
                "worker_type" => worker_type,
                "connection_mode" => connection_mode,
                "model" => model,
                "policy" => policy
            )
        };
        if !handles::keep_handles() {
            build(intern_model_label(model_id)).increment(1);
            return;
        }
        let labels = handles::SelectionLabels {
            worker_type,
            connection_mode,
            policy,
        };
        handles::WORKER_SELECTIONS
            .with_borrow_mut(|selections| selections.count(labels, model_id, build));
    }

    /// A policy spec was put in force: a thread's next new selection labels drop its handles.
    pub(crate) fn policy_spec_applied() {
        // Relaxed: the count orders no other memory, and a late reader only drops later.
        handles::SPECS_APPLIED.fetch_add(1, Ordering::Relaxed);
    }

    pub fn record_worker_error(
        worker_type: &'static str,
        connection_mode: &'static str,
        error_type: &'static str,
    ) {
        counter!(
            "smg_worker_errors_total",
            "worker_type" => worker_type,
            "connection_mode" => connection_mode,
            "error_type" => error_type
        )
        .increment(1);
    }

    /// Use `selection` for an overloaded pool, `dispatch` for an overloaded pick at dispatch and
    /// `pd_admission` when the selected decode window could not admit the request in time.
    pub fn record_worker_overload_shed(stage: &'static str) {
        counter!(
            "smg_worker_overload_shed_total",
            "stage" => stage
        )
        .increment(1);
    }

    /// Count a request placed after lifting a pool's overload veto.
    pub fn record_worker_overload_fallback(stage: &'static str) {
        counter!(
            "smg_worker_overload_fallback_total",
            "stage" => stage
        )
        .increment(1);
    }

    /// When all otherwise routable candidates are vetoed, count least-load fallbacks that cross
    /// a liveness veto. A prefill/decode pair counts once.
    pub fn record_worker_liveness_fallback(stage: &'static str) {
        counter!(
            "smg_worker_liveness_fallback_total",
            "stage" => stage
        )
        .increment(1);
    }

    pub fn record_worker_manual_policy_branch(branch: &'static str) {
        handles::with_static(
            &handles::MANUAL_BRANCHES,
            branch,
            || counter!("smg_manual_policy_branch_total", "branch" => branch),
            |count| count.increment(1),
        );
    }

    /// Count an insertion only if the manual policy map lacked the key.
    pub fn manual_policy_cache_entry_added() {
        gauge!("smg_manual_policy_cache_entries").increment(1.0);
    }

    /// Include entries lost when the policy drops its map as well as those removed by eviction.
    pub fn manual_policy_cache_entries_evicted(count: usize) {
        gauge!("smg_manual_policy_cache_entries").decrement(count as f64);
    }

    /// Record which source supplied the sticky routing key for a keyed request
    pub fn record_routing_key_source(source: &'static str) {
        handles::with_static(
            &handles::ROUTING_KEY_SOURCES,
            source,
            || counter!("smg_routing_key_source_total", "source" => source),
            |count| count.increment(1),
        );
    }

    /// Set the cache-aware string-tree size for a model
    pub fn set_cache_tree_chars(model_id: &str, chars: usize) {
        let model = intern_model_label(model_id);
        gauge!("smg_cache_tree_chars", "model" => model).set(chars as f64);
    }

    /// Set cache-aware token-tree cached tokens for a model
    pub fn set_cache_tree_tokens(model_id: &str, tokens: usize) {
        let model = intern_model_label(model_id);
        gauge!("smg_cache_tree_tokens", "model" => model).set(tokens as f64);
    }

    /// Set cache-aware tree tenant count for a model and tree kind ("string"/"token")
    pub fn set_cache_tree_tenants(model_id: &str, tree: &'static str, count: usize) {
        let model = intern_model_label(model_id);
        gauge!("smg_cache_tree_tenants", "model" => model, "tree" => tree).set(count as f64);
    }

    /// Set cache-aware hash-index placement entry count for a model
    pub fn set_cache_placement_entries(model_id: &str, count: usize) {
        let model = intern_model_label(model_id);
        gauge!("smg_cache_placement_entries", "model" => model).set(count as f64);
    }

    /// Record cache-aware policy execution branch for tree-mode routing
    /// decisions, under the selection policy that decided
    pub fn record_worker_cache_aware_policy_branch(selection: &'static str, branch: &'static str) {
        handles::with_static(
            &handles::CACHE_AWARE_BRANCHES,
            (selection, branch),
            || {
                counter!(
                    "smg_cache_aware_policy_branch_total",
                    "selection" => selection,
                    "branch" => branch
                )
            },
            |count| count.increment(1),
        );
    }

    /// Count the class of a prefill or single-worker pick a cache-aware decision made.
    pub fn record_selection_decision(class: PickClass) {
        handles::with_static(
            &handles::SELECTION_DECISIONS,
            class,
            || {
                counter!(
                    "smg_selection_decisions_total",
                    "selection" => class.selection,
                    "outcome" => class.outcome
                )
            },
            |count| count.increment(1),
        );
    }

    /// A streamed answer's time to first token, under the class of the pick it answered from
    /// and the model `smg_router_ttft_seconds` files it under.
    pub fn record_selection_first_token(model_id: &str, class: PickClass, ttft: Duration) {
        let build = |model: Arc<str>| {
            histogram!(
                SELECTION_TIME_TO_FIRST_TOKEN_SECONDS,
                "model" => model,
                "selection" => class.selection,
                "outcome" => class.outcome
            )
        };
        let seconds = ttft.as_secs_f64();
        if !handles::keep_handles() {
            build(intern_model_label(model_id)).record(seconds);
            return;
        }
        handles::SELECTION_TTFTS.with_borrow_mut(|by_class| {
            handles::with_model_handle(
                by_class.entry(class).or_default(),
                model_id,
                build,
                |first_token| first_token.record(seconds),
            );
        });
    }

    /// The held prefix's price kept an affinity pick on its holder when the spill gate's
    /// swing-sized margin alone would have spilled it.
    pub fn record_cache_aware_prefix_margin_held() {
        counter!("smg_cache_aware_prefix_margin_held_total").increment(1);
    }

    /// Count bookings released at reconciliation because the policy never received completion.
    pub fn record_policy_inflight_reconciled(policy: &'static str, released: usize) {
        counter!(
            "smg_policy_inflight_reconciled_total",
            "policy" => policy
        )
        .increment(released as u64);
    }

    /// Predicted overlap (0..1) is the best prefix match in tree mode or the chosen worker's
    /// share of request blocks in event mode. For Grand Central, use the share its placement
    /// states the chosen worker holds. `selection` names the selection policy that decided.
    pub fn record_cache_aware_match_ratio(selection: &'static str, ratio: f64) {
        handles::with_static(
            &handles::CACHE_AWARE_MATCH_RATIO,
            selection,
            || histogram!("smg_cache_aware_match_ratio", "selection" => selection),
            |ratios| ratios.record(ratio),
        );
    }

    pub fn record_worker_consistent_hashing_policy_branch(branch: &'static str) {
        handles::with_static(
            &handles::CONSISTENT_HASHING_BRANCHES,
            branch,
            || counter!("smg_consistent_hashing_policy_branch_total", "branch" => branch),
            |count| count.increment(1),
        );
    }

    pub fn record_worker_prefix_hash_policy_branch(branch: &'static str) {
        handles::with_static(
            &handles::PREFIX_HASH_BRANCHES,
            branch,
            || counter!("smg_prefix_hash_policy_branch_total", "branch" => branch),
            |count| count.increment(1),
        );
    }

    /// Record a routing index lookup after it returns, outside all locks.
    pub fn record_kv_index_lookup(index: &'static str, seconds: f64) {
        handles::with_static(
            &handles::KV_INDEX_LOOKUPS,
            index,
            || histogram!("smg_kv_index_lookup_seconds", "index" => index),
            |lookups| lookups.record(seconds),
        );
    }

    /// Publish the lines a log writer's queue has dropped so far, by sink.
    pub fn set_log_dropped_lines(sink: &'static str, dropped: usize) {
        gauge!("smg_log_dropped_lines", "sink" => sink).set(dropped as f64);
    }

    pub fn set_mcp_servers_active(count: usize) {
        gauge!("smg_mcp_servers_active").set(count as f64);
    }

    /// Include unreported and interrupted outcomes for selected HTTP responses to configured
    /// `tenant_api_keys` tenants, even without counts for [`Self::record_tenant_tokens`].
    pub fn record_tenant_usage_outcome(
        tenant_id: &str,
        model_id: &str,
        endpoint: &'static str,
        outcome: &'static str,
    ) {
        let outcome_counter = || {
            let tenant = intern_string(tenant_id);
            let model = intern_model_label(model_id);
            counter!(
                "smg_tenant_token_usage_outcomes_total",
                "tenant" => tenant,
                "model" => model,
                "endpoint" => endpoint,
                "outcome" => outcome
            )
        };
        if !handles::keep_handles() {
            outcome_counter().increment(1);
            return;
        }
        handles::TENANT_TOKENS.with_borrow_mut(|cache| {
            cache.with_handles(
                endpoint,
                tenant_id,
                model_id,
                |kept| match outcome {
                    metrics_labels::USAGE_OUTCOME_REPORTED => {
                        kept.outcome_reported
                            .get_or_init(outcome_counter)
                            .increment(1);
                    }
                    metrics_labels::USAGE_OUTCOME_UNREPORTED => {
                        kept.outcome_unreported
                            .get_or_init(outcome_counter)
                            .increment(1);
                    }
                    metrics_labels::USAGE_OUTCOME_INTERRUPTED => {
                        kept.outcome_interrupted
                            .get_or_init(outcome_counter)
                            .increment(1);
                    }
                    _ => outcome_counter().increment(1),
                },
                || outcome_counter().increment(1),
            );
        });
    }

    /// Use worker counts for selected HTTP responses to configured `tenant_api_keys` tenants.
    /// `cached_tokens` and `cache_write_tokens` are subsets of `input_tokens`. Pass `None` for
    /// unreported counts to keep them distinct from reported zeros.
    pub fn record_tenant_tokens(
        tenant_id: &str,
        model_id: &str,
        endpoint: &'static str,
        input_tokens: u64,
        output_tokens: u64,
        cached_tokens: Option<u64>,
        cache_write_tokens: Option<u64>,
    ) {
        let model_label = std::cell::OnceCell::new();
        let build_counter = |token_type: &'static str| {
            let tenant = intern_string(tenant_id);
            let model = model_label
                .get_or_init(|| intern_model_label(model_id))
                .clone();
            counter!(
                "smg_tenant_tokens_total",
                "tenant" => tenant,
                "model" => model,
                "endpoint" => endpoint,
                "token_type" => token_type
            )
        };
        let input_counter = || build_counter(metrics_labels::TOKEN_INPUT);
        let output_counter = || build_counter(metrics_labels::TOKEN_OUTPUT);
        let cached_counter = || build_counter(metrics_labels::TOKEN_CACHED);
        let cache_write_counter = || build_counter(metrics_labels::TOKEN_CACHE_WRITE);
        let uncached = || {
            input_counter().increment(input_tokens);
            output_counter().increment(output_tokens);
            if let Some(cached) = cached_tokens {
                cached_counter().increment(cached);
            }
            if let Some(cache_write) = cache_write_tokens {
                cache_write_counter().increment(cache_write);
            }
        };
        if !handles::keep_handles() {
            uncached();
            return;
        }
        handles::TENANT_TOKENS.with_borrow_mut(|cache| {
            cache.with_handles(
                endpoint,
                tenant_id,
                model_id,
                |kept| {
                    kept.input_tokens
                        .get_or_init(input_counter)
                        .increment(input_tokens);
                    kept.output_tokens
                        .get_or_init(output_counter)
                        .increment(output_tokens);
                    if let Some(cached) = cached_tokens {
                        kept.cached_tokens
                            .get_or_init(cached_counter)
                            .increment(cached);
                    }
                    if let Some(cache_write) = cache_write_tokens {
                        kept.cache_write_tokens
                            .get_or_init(cache_write_counter)
                            .increment(cache_write);
                    }
                },
                uncached,
            );
        });
    }
}

#[cfg(test)]
#[path = "../../tests/unit/observability/metrics/test_support.rs"]
pub(crate) mod test_support;

#[cfg(test)]
#[path = "../../tests/unit/observability/metrics/tests.rs"]
mod tests;
