use std::{
    any::{Any, TypeId},
    collections::HashMap,
    fmt,
    sync::{
        atomic::{fence, AtomicBool, Ordering},
        Arc, OnceLock,
    },
    time::{Duration, Instant},
};

use arc_swap::{ArcSwap, ArcSwapOption, Guard};
use async_trait::async_trait;
#[cfg(feature = "workflow")]
use bitflags::bitflags;
use rustc_hash::FxHashMap;
use tokio::{
    sync::{mpsc, watch, Notify, OnceCell},
    task::AbortHandle,
    time,
};

use super::{
    metadata::http_route_url,
    running_window::{ReportedWindow, WindowSource},
};
pub use super::{
    metadata::WorkerMetadata,
    running_window::{running_window, WINDOW_LABELS},
};
pub(crate) use crate::runtime::COLD_PREFILL_TOKENS_PER_SEC;
// The wire type, re-exported beside the worker that carries it
pub use crate::worker::ConnectionMode;
use crate::{
    connection::{
        backend_tls::PoolTlsPolicyGuard,
        engine::{
            ConnectionSlot, EngineConnection, EngineConnectionCache, EngineConnector, LoadSource,
            ZmqLink, NO_ENGINE_CONNECTOR,
        },
        engine_admin::{
            admin_backend_client, admin_grpc_result, admin_http_post, failed, FLUSH_HTTP_TIMEOUT,
            PROFILE_HTTP_TIMEOUT,
        },
        http_client::{LazyHttpClient, STALE_POOL_TLS_POLICY},
    },
    health::{
        circuit_breaker::{CircuitBreaker, CircuitBreakerConfig, CircuitState},
        liveness,
        resilience::{ResolvedResilience, StatusTables},
    },
    identity::{
        error::{WorkerError, WorkerResult},
        metadata::WorkerKeyCheck,
    },
    load::state::LoadKey,
    metrics::writers::{Metrics, WorkerHandles},
    model_card::ModelCard,
    pd::{pairing::PdPairing, prepared_input::PreparedInputCapability},
    registry::event::{WorkerConnected, WorkerSignal},
    runtime::{
        routing_state_series, EngineActivity, AVAILABLE_CODE, BREAKER_OPEN_BIT,
        ROUTING_STATE_SERIES, SERIES_MASK, STALE_BIT,
    },
    worker::{
        EngineDial, ProviderType, TransportState, TransportStateHook, WorkerInfo,
        WorkerLoadResponse, WorkerModels, WorkerStatus,
    },
};
pub use crate::{
    load::inflight::{GuardKept, WorkerLoadGuard, WorkerRoutingKeyLoad},
    runtime::{PdTry, RoutingState, StallReason, WorkerRuntime},
    worker::{ProfileOptions, RuntimeType, WorkerType},
};

pub(crate) const GRPC_CONNECT_FAILED: &str = "Failed to connect to gRPC server: ";

async fn connect_zmq_backend(
    connector: Arc<dyn EngineConnector>,
    link: ZmqLink,
) -> WorkerResult<Arc<dyn EngineConnection>> {
    let base_url = link.base_url.clone();
    connector
        .connect_zmq(link)
        .await
        .map_err(|reason| WorkerError::ConnectionFailed {
            url: base_url,
            reason,
        })
}

/// Default bootstrap port for PD disaggregation (a bootstrap server's, and the Mooncake
/// connector's)
pub const DEFAULT_BOOTSTRAP_PORT: u16 = 8998;

/// The Mooncake KV connector's name.
pub const MOONCAKE_CONNECTOR: &str = "MooncakeConnector";

/// The NIXL KV connector's name.
pub const NIXL_CONNECTOR: &str = "NixlConnector";

/// The MoRI-IO KV connector's name.
pub const MORIIO_CONNECTOR: &str = "MoRIIOConnector";

/// Worker label naming a MoRI-IO engine's transfer mode, `read` or `write`.
pub const MORIIO_MODE_LABEL: &str = "moriio_mode";

/// The order is the one the card's read (`create_worker::card_from_labels`) prefers.
pub const CONTEXT_WINDOW_LABELS: [&str; 5] = [
    "context_length",
    "max_context_length",
    "max_model_len",
    "max_total_tokens",
    "max_seq_len",
];

/// A hand-set running or context window drops the engine's figure under every other spelling of
/// that family, which the reader may otherwise prefer.
pub fn merge_labels(
    current: &HashMap<String, String>,
    by_hand: &HashMap<String, String>,
) -> HashMap<String, String> {
    let mut labels = current.clone();
    for family in [&WINDOW_LABELS[..], &CONTEXT_WINDOW_LABELS[..]] {
        if family.iter().any(|key| by_hand.contains_key(*key)) {
            for key in family {
                if !by_hand.contains_key(*key) {
                    labels.remove(*key);
                }
            }
        }
    }
    for (key, value) in by_hand {
        labels.insert(key.clone(), value.clone());
    }
    labels
}

/// Core worker abstraction that represents a backend service
///
/// [`Any`] is a supertrait: a caller that must know the concrete type of a
/// worker asks the object itself (`let object: &dyn Any = worker;` from a
/// `&dyn Worker`), where [`Worker::as_any`] is each implementation's own
/// answer. A handle (`Arc<dyn Worker>`) is [`Any`] too: from a reference to
/// a handle (`&Arc<dyn Worker>`) the same line compiles and names the
/// handle, never the worker, so deref down to the `dyn Worker` first:
/// `&*worker` from a handle, `&**worker` from a reference to one. Every
/// `'static` type is [`Any`], so an implementation writes nothing for it.
///
/// ```
/// use std::{any::Any, sync::Arc};
///
/// use smg_worker::identity::{
///     basic::{BasicWorker, Worker},
///     builder::BasicWorkerBuilder,
/// };
///
/// let builder: BasicWorkerBuilder = BasicWorkerBuilder::new("http://worker:8000");
/// let worker: Arc<dyn Worker> = Arc::new(builder.build());
///
/// let object: &dyn Any = &*worker;
/// assert!(object.is::<BasicWorker>());
///
/// let held: &Arc<dyn Worker> = &worker;
/// let object: &dyn Any = &**held;
/// assert!(object.is::<BasicWorker>());
///
/// let handle: &dyn Any = held;
/// assert!(!handle.is::<BasicWorker>());
/// ```
#[async_trait]
pub trait Worker: Any + Send + Sync + fmt::Debug + 'static {
    /// This worker as [`Any`], for a caller that downcasts it to its concrete type.
    fn as_any(&self) -> &dyn Any;

    /// The URL the worker is registered under, its key in the registry.
    fn url(&self) -> &str;
    /// The URL as response headers and request events show it: the registered URL, redacted when
    /// it has userinfo, a query or a fragment.
    fn redacted_url(&self) -> &str {
        &self.metadata().redacted_url
    }
    fn api_key(&self) -> Option<&String>;
    /// The worker's type: Regular, Prefill, Decode or Encode.
    fn worker_type(&self) -> &WorkerType;

    /// The worker's connection mode: HTTP, gRPC or ZMQ.
    fn connection_mode(&self) -> &ConnectionMode;

    /// Get the worker's lifecycle status.
    fn status(&self) -> WorkerStatus;

    /// Get the current monotonic worker revision.
    fn revision(&self) -> u64 {
        0
    }

    /// Raise the revision to at least `floor`; a worker whose revision is always `0` ignores it.
    fn raise_revision_to(&self, _floor: u64) {}

    /// Epochs reported during metadata discovery, as the registration advertises them: current only
    /// while [`Self::cache_trace_epochs_valid`] holds.
    fn advertised_cache_trace_epochs(&self) -> Vec<String> {
        Vec::new()
    }

    /// Whether the advertised epochs are current: a health failure withdraws them.
    fn cache_trace_epochs_valid(&self) -> bool {
        false
    }

    /// Set the worker's lifecycle status.
    fn set_status(&self, status: WorkerStatus);

    /// Adopt the shared runtime state of `other`, the worker this one replaces; `false` when this
    /// worker cannot adopt from that kind of worker.
    fn inherit_shared_state_from(&self, _other: &dyn Worker) -> bool {
        false
    }

    /// A worker's state is not swapped once it can take a stream: the one swap,
    /// [`Self::inherit_shared_state_from`], runs on a replacement before the registry publishes it.
    fn runtime_state(&self) -> Option<Arc<WorkerRuntime>> {
        None
    }

    /// Per-engine streaming activity counters and busy clock for this worker handle.
    fn engine_activity(&self) -> Option<Arc<EngineActivity>> {
        self.runtime_state().map(|rt| rt.engine_activity())
    }

    /// Check if the worker is currently healthy (status == Ready).
    fn is_healthy(&self) -> bool {
        self.status() == WorkerStatus::Ready
    }

    /// Perform an async health check on the worker.
    async fn check_health_async(&self) -> WorkerResult<()>;

    /// Get the current load (number of active requests)
    fn load(&self) -> usize;

    /// Enable bounded load-transition recording on this worker for sample-time baseline
    /// reconciliation.
    fn enable_load_timeline(&self) {
        if let Some(runtime) = self.runtime_state() {
            runtime.enable_load_timeline();
        }
    }

    /// `None` when unknown: timeline inactive, `start` predates retained history, or local load
    /// changed across `(start, end]`.
    fn load_at_window(&self, start: Instant, end: Instant) -> Option<usize> {
        match self.runtime_state() {
            Some(runtime) => runtime.load_at_window(start, end),
            None => (start == end).then(|| self.load()),
        }
    }

    fn increment_load(&self);

    /// Atomic implementations should override this with a compare-and-update; this fallback can
    /// reject usable capacity under concurrent attempts.
    fn try_increment_load(&self, max: usize) -> bool {
        self.increment_load();
        if self.load() <= max {
            true
        } else {
            self.decrement_load();
            false
        }
    }

    fn decrement_load(&self);

    /// The request-completion observer installed on this worker, if any (see
    /// [`RequestCompletionSink`]).
    fn completion_sink(&self) -> Option<Arc<dyn RequestCompletionSink>> {
        None
    }

    /// Install (or clear) the request-completion observer.
    fn set_completion_sink(&self, _sink: Option<Arc<dyn RequestCompletionSink>>) {}

    /// Any implementation that reports a running window must override this, `release_pd` and
    /// `pd_admitted` with a real claim, or the window is not enforced.
    fn try_admit_pd(&self, _count: usize, _window: usize) -> bool {
        true
    }

    /// Release `count` rooms claimed by [`Worker::try_admit_pd`].
    fn release_pd(&self, _count: usize) {}

    /// Rooms currently claimed on this worker.
    fn pd_admitted(&self) -> usize {
        0
    }

    /// Rooms the places waiting in this worker's admission queue need ([`Worker::pd_enqueue`]), so
    /// a selection can tell a free room from one a waiter is already in line for.
    fn pd_waiting_rooms(&self) -> usize {
        0
    }

    /// The default joins and leaves the queue with no shared lock; a real queue should override
    /// this and `pd_try_admit_or_enqueue` to check under one lock.
    #[must_use]
    fn pd_try_claim_immediate(&self, rooms: usize, window: usize) -> bool {
        let place = self.pd_enqueue(rooms);
        let claimed = self.pd_may_claim(place) && self.try_admit_pd(rooms, window);
        self.pd_dequeue(place);
        claimed
    }

    /// A returned [`PdTry::Queued`] place must go back through [`Worker::pd_dequeue`]. The default
    /// holds no lock across its steps; a real queue should override it.
    fn pd_try_admit_or_enqueue(&self, rooms: usize, window: usize) -> PdTry {
        let place = self.pd_enqueue(rooms);
        if self.pd_may_claim(place) && self.try_admit_pd(rooms, window) {
            self.pd_dequeue(place);
            PdTry::Claimed
        } else {
            PdTry::Queued {
                place,
                wake: self.pd_wake(place),
            }
        }
    }

    /// The place is given back through `Worker::pd_dequeue` however the wait ends.
    fn pd_enqueue(&self, _rooms: usize) -> u64 {
        0
    }

    /// Whether `place` may claim: no older place still waiting needs as few rooms as it does, or
    /// fewer.
    fn pd_may_claim(&self, _place: u64) -> bool {
        true
    }

    /// Give `place` back, whether its dispatch claimed, was shed, or stopped waiting early; the
    /// places behind it move up.
    fn pd_dequeue(&self, _place: u64) {}

    /// The notifier of `place`, fired when it is worth trying again: rooms were released, or a
    /// place ahead of it left.
    fn pd_wake(&self, _place: u64) -> Option<Arc<Notify>> {
        None
    }

    /// Number of distinct routing keys with requests in flight on this worker.
    fn routing_key_load(&self) -> usize;

    /// In-flight requests for one routing key on this worker.
    fn routing_key_inflight(&self, routing_key: &str) -> usize;

    /// Increment the routing-key load tracker for an active key.
    fn increment_routing_key_load(&self, routing_key: &str);

    /// Decrement the routing-key load tracker for a completed key.
    fn decrement_routing_key_load(&self, routing_key: &str);

    fn processed_requests(&self) -> usize;

    /// Increment the processed requests counter.
    fn increment_processed(&self);

    /// Get worker-specific metadata.
    fn metadata(&self) -> &WorkerMetadata;

    /// The PD pairing descriptor placement compares across a prefill and a decode.
    fn pd_pairing(&self) -> &PdPairing {
        &self.metadata().pd_pairing
    }

    /// The prepared-input capability the worker carries, parsed once when the worker was built.
    fn prepared_input(&self) -> Option<&PreparedInputCapability> {
        None
    }

    /// Worker-reported in-flight capacity: the window the labels name
    /// ([`WorkerMetadata::running_window`]), which a hand-set label makes the
    /// operator's, else the window the newest complete load record states
    /// (see [`Self::record_running_window`]). `None` when neither states one.
    ///
    /// `WorkerCapacity` uses this to derive total fleet capacity when
    /// every worker reports; falls back to a configured per-worker
    /// estimate otherwise. The PD admission gate uses it as the decode
    /// side's admission bound.
    fn max_running_requests(&self) -> Option<u16> {
        self.metadata()
            .running_window
            .or_else(|| self.reported_window().and_then(WindowSource::get))
    }

    /// Keep the running window `load` states, for [`Self::max_running_requests`].
    fn record_running_window(&self, load: &WorkerLoadResponse) {
        if self.metadata().running_window.is_none() {
            if let Some(source) = self.reported_window() {
                source.record(load);
            }
        }
    }

    /// Live running-window source for workers without a fixed label; [`Self::running_window_moves`]
    /// and `RoutingSnapshot` both subscribe through it. While it is `Some` and no fixed label is
    /// set, [`Self::max_running_requests`] must answer its [`WindowSource::get`].
    fn reported_window(&self) -> Option<WindowSource<'_>> {
        None
    }

    /// Told of each move a load record makes to [`Self::max_running_requests`], which no registry
    /// event says. Override [`Self::reported_window`] instead: `RoutingSnapshot` cannot track a
    /// window it learns of only here, so it leaves that decode's buckets unbounded.
    fn running_window_moves(&self) -> Option<watch::Receiver<u16>> {
        if self.metadata().running_window.is_some() {
            return None;
        }
        self.reported_window().map(WindowSource::moves)
    }

    /// Whether this worker can serve the Realtime API (WS/WebRTC/REST relay).
    fn is_realtime_capable(&self) -> bool {
        self.metadata()
            .spec
            .labels
            .get("realtime")
            .is_some_and(|v| v == "true")
    }

    /// Validated native gRPC Realtime capabilities discovered at registration, parsed once when
    /// the worker was built; `None` for HTTP, direct-ZMQ, older gRPC workers, and workers that
    /// only carry the legacy `"realtime"` label.
    fn native_realtime_capabilities(&self) -> Option<&crate::realtime::NativeRealtimeCapabilities> {
        None
    }

    /// Whether this worker supports the gateway's native gRPC Realtime protocol version and, when
    /// pinned to a DP rank, advertises that rank (treating an empty rank list as `[0]`). Live
    /// readiness is enforced via worker availability and retryable pre-open refusals.
    fn is_native_realtime_capable(&self) -> bool {
        let Some(caps) = self.native_realtime_capabilities() else {
            return false;
        };
        if caps.max_sessions == 0
            || !caps.supports_version(crate::realtime::REALTIME_PROTOCOL_VERSION)
        {
            return false;
        }
        match self.dp_rank() {
            Some(rank) => u32::try_from(rank).is_ok_and(|r| caps.supports_dp_rank(r)),
            None => true,
        }
    }

    /// Whether this worker's native gRPC Realtime capability serves `model_id`.
    ///
    /// When the worker declares model cards, resolution follows `card_by_name` precedence (first
    /// exact `card.id`, then first matching alias) so a canonical card or earlier alias shadows a
    /// later alias; `caps.model_id` must match the resolved card's canonical `id`.
    fn supports_native_realtime_model(&self, model_id: &str) -> bool {
        let Some(caps) = self.native_realtime_capabilities() else {
            return false;
        };
        if model_id == crate::UNKNOWN_MODEL_ID {
            return true;
        }
        let mut has_cards = false;
        let mut exact: Option<bool> = None;
        let mut first_alias: Option<bool> = None;
        self.any_model(&mut |card| {
            has_cards = true;
            if card.id == model_id {
                exact = Some(card.id == caps.model_id);
                return true;
            }
            if first_alias.is_none() && card.aliases.iter().any(|a| a == model_id) {
                first_alias = Some(card.id == caps.model_id);
            }
            false
        });
        if has_cards {
            exact.or(first_alias).unwrap_or(false)
        } else {
            caps.model_id == model_id
        }
    }

    /// Whether this worker serves Realtime as an HTTP relay or natively over gRPC.
    fn realtime_transport_kind(&self) -> Option<crate::realtime::RealtimeTransportKind> {
        match self.connection_mode() {
            ConnectionMode::Grpc if self.native_realtime_capabilities().is_some() => {
                Some(crate::realtime::RealtimeTransportKind::NativeGrpc)
            }
            ConnectionMode::Http if self.is_realtime_capable() => {
                Some(crate::realtime::RealtimeTransportKind::HttpRelay)
            }
            ConnectionMode::Http | ConnectionMode::Grpc | ConnectionMode::Zmq => None,
        }
    }

    /// Get the current circuit breaker state for observability/debugging.
    fn circuit_breaker_state(&self) -> CircuitState;

    /// Check whether the current circuit breaker state allows execution.
    fn circuit_breaker_can_execute(&self) -> bool;

    /// Record a request outcome against the circuit breaker.
    fn record_circuit_breaker_outcome(&self, success: bool);

    /// Whether the worker can take a request: healthy, its circuit not open, and vetoed by neither
    /// the overload guard nor the liveness tracker.
    fn is_available(&self) -> bool {
        self.is_healthy()
            && self.circuit_breaker_can_execute()
            && !self.is_overloaded()
            && self.stall_reason().is_none()
    }

    /// Whether [`Self::is_healthy`] holds and neither the overload guard nor the liveness tracker
    /// vetoes the worker.
    fn is_healthy_and_eligible(&self) -> bool {
        self.is_healthy() && !self.is_overloaded() && self.stall_reason().is_none()
    }

    /// Whether this worker's published routing state is [`crate::runtime::PublishedRouting::Overloaded`].
    fn is_published_overloaded(&self) -> bool {
        !self.is_available()
            && self.is_healthy()
            && self.is_overloaded()
            && self.circuit_breaker_can_execute()
    }

    /// Whether this worker's published routing state is stalled (`unreachable`/`wedged`, healthy,
    /// not overloaded, and circuit breaker executable).
    fn is_published_stalled(&self) -> bool {
        !self.is_available()
            && self.is_healthy()
            && !self.is_overloaded()
            && self.stall_reason().is_some()
            && self.circuit_breaker_can_execute()
    }

    /// Publish the series this worker carries while it is registered: its health, its HTTP/2 flag
    /// and its circuit breaker's state.
    fn publish_series(&self) {
        Metrics::set_worker_health(self.url(), self.is_healthy());
        Metrics::set_worker_http2(self.url(), self.http2());
        Metrics::set_worker_cb_state(self.url(), self.circuit_breaker_state().as_int());
    }

    /// Publish the worker's routing state and reason again, whether or not they changed, for an
    /// address whose series were dropped.
    fn republish_state(&self) {}

    /// The handles this worker's request and engine-load records go through.
    fn metric_handles(&self) -> Option<&WorkerHandles> {
        None
    }

    /// Whether the absolute overload guard currently vetoes this worker.
    fn is_overloaded(&self) -> bool {
        false
    }

    /// Route writes through
    /// [`WorkerRegistry::set_worker_overloaded`](crate::registry::WorkerRegistry::set_worker_overloaded):
    /// the per-model counters and gauge move only on transitions.
    fn set_overloaded(&self, _overloaded: bool) -> bool {
        false
    }

    /// Why the liveness tracker vetoes this worker, if it does.
    fn stall_reason(&self) -> Option<StallReason> {
        None
    }

    /// Set or clear the liveness veto, returning `true` when it changed.
    /// Route writes through the `liveness` module, which logs and counts the
    /// transition. A worker that holds its registry's signal sender says
    /// each change to the manager's loop, which tells the health sink
    /// ([`HealthSink::liveness_moved`](crate::health::port::HealthSink::liveness_moved)).
    fn set_stall(&self, _reason: Option<StallReason>) -> bool {
        false
    }

    /// Since the worker's last token or completion, while a stream past its first is open; `None`
    /// when none is, or the worker does not track it. The age is that of the last response the
    /// gateway read, not the engine's last production, so a stream whose reader stopped polling
    /// still ages.
    fn output_silence(&self) -> Option<Duration> {
        None
    }

    /// Ask the health manager to promote the worker now, on the strength of a successful contact,
    /// instead of at its next scheduled probe.
    fn signal_connected(&self) {}

    /// Close the circuit breaker: a liveness veto was cleared by a contact, so the failures that
    /// opened it belong to the outage.
    fn reset_circuit_breaker(&self) {}

    /// The worker's health returned: put its open circuit breaker on trial (half-open) now, as its
    /// timeout would, or forget the failure streak a still-closed breaker banked during the outage.
    fn readmit_circuit_breaker(&self) -> bool {
        false
    }

    /// Time since the worker last became routable; `Duration::MAX` for a worker that does not track
    /// it (never warming).
    fn admitted_age(&self) -> Duration {
        Duration::MAX
    }

    /// Blocks the worker's index has gained since its current admission, for the warm-up slice;
    /// `indexed` is what the index holds for it now.
    fn warmup_growth(&self, indexed: usize) -> usize {
        indexed
    }

    /// Gateway time (ms) before which this thin worker, while it has requests in flight, takes no
    /// further diverted hit; zero for a worker that does not track it.
    fn divert_until_ms(&self) -> u64 {
        0
    }

    /// A hit was diverted to this thin worker; the next one waits until `until_ms` while it has
    /// anything in flight.
    fn note_diverted(&self, _until_ms: u64) {}

    /// How long ago the worker last answered a prompt with its first token (or a non-streaming
    /// answer); `None` when it has not or does not track it.
    fn prefill_answered_ago(&self) -> Option<Duration> {
        None
    }

    /// A decode side showed a handoff of this prefill worker's: on the parallel dispatch shape, its
    /// first output, which the decode engine produces from the KV the worker handed off.
    fn note_prefill_handoff(&self) {}

    /// How long ago a decode side last showed a handoff of this worker's
    /// ([`Self::note_prefill_handoff`]); `None` when none has, or the worker does not track it.
    fn prefill_handed_off_ago(&self) -> Option<Duration> {
        None
    }

    /// The worker's health, breaker, load, processed count and vetoes read together, for a
    /// selection loop that reads them for many workers.
    fn routing_state(&self) -> RoutingState {
        RoutingState {
            healthy: self.is_healthy(),
            can_execute: self.circuit_breaker_can_execute(),
            load: self.load(),
            processed: self.processed_requests(),
            overloaded: self.is_overloaded(),
            stalled: self.stall_reason().is_some(),
        }
    }

    /// Returns `false` by default for a worker that publishes no routing state. Pool-level
    /// availability checks read [`PoolRoutingSummary`](crate::runtime::PoolRoutingSummary), which
    /// tracks [`BasicWorker`] lists only; overriding this method on a custom `Worker` does not
    /// make its pool stand.
    fn published_available(&self) -> bool {
        false
    }

    /// With no HTTP response, pass the status the client gets (502 for a send error, 504 for a
    /// timeout).
    fn record_outcome(&self, status_code: u16) {
        // Capacity pushback records no breaker sample: a failure would turn backpressure into
        // unavailability, and a success would close a half-open breaker on a refused request.
        if self.resilience().is_capacity_status(status_code) {
            return;
        }
        self.record_circuit_breaker_outcome(!self.is_breaker_failure(status_code));
    }

    /// Whether `status_code` counts as a circuit-breaker failure for this worker: a status in its
    /// `retryable_status_codes` that is not capacity pushback.
    fn is_breaker_failure(&self, status_code: u16) -> bool {
        let resilience = self.resilience();
        resilience.is_retryable_status(status_code) && !resilience.is_capacity_status(status_code)
    }

    /// Get the resolved resilience config for this worker.
    fn resilience(&self) -> &ResolvedResilience;

    /// Get the per-worker HTTP client.
    fn http_client(&self) -> Arc<reqwest::Client>;

    /// Must not force a deferred client into existence.
    fn http_client_handle_if_initialized(&self) -> Option<Arc<reqwest::Client>>;

    /// Strong handle to the worker's engine connection (gRPC or ZMQ), if its lazy connect landed.
    fn engine_connection_if_initialized(&self) -> Option<Arc<dyn EngineConnection>> {
        None
    }

    /// What makes this worker's engine connection: the connector it was built with, when it holds
    /// one.
    fn engine_connector(&self) -> Option<Arc<dyn EngineConnector>> {
        None
    }

    /// Get the bootstrap hostname for PD mode.
    fn bootstrap_host(&self) -> &str {
        self.metadata().bootstrap_host()
    }

    /// Get the bootstrap port for PD mode.
    fn bootstrap_port(&self) -> Option<u16> {
        self.metadata().bootstrap_port()
    }

    /// Get the base URL without any DP rank suffix.
    fn base_url(&self) -> &str {
        self.metadata().base_url()
    }

    /// Base URL used for worker-directed HTTP requests (inference dispatch, health probes, admin
    /// calls, native load and metrics scrapes, and label refresh).
    fn http_base_url(&self) -> &str {
        self.base_url()
    }

    /// Join a route before the query of [`Self::http_base_url`] in one allocation.
    fn endpoint_url(&self, route: &str) -> String {
        let base = self.http_base_url();
        http_route_url(base, route)
    }

    /// Whether the router speaks HTTP/2 prior knowledge to this worker.
    fn http2(&self) -> bool {
        self.metadata().http2()
    }

    /// Check if this worker is DP-aware.
    fn is_dp_aware(&self) -> bool {
        self.metadata().is_dp_aware()
    }

    /// Get DP rank if this is a DP-aware worker.
    fn dp_rank(&self) -> Option<usize> {
        self.metadata().dp_rank()
    }

    /// Get DP size if this worker is part of a DP group.
    fn dp_size(&self) -> Option<usize> {
        self.metadata().dp_size()
    }

    /// The KV transfer engine id the worker's engine currently reports: the spec's, unless a
    /// recovery re-read it (see [`Self::refresh_kv_engine_id`]).
    fn kv_engine_id(&self) -> Option<String> {
        self.metadata().spec.kv_engine_id.clone()
    }

    /// Replace the engine id after a re-read.
    fn refresh_kv_engine_id(&self, _kv_engine_id: Option<String>) -> bool {
        false
    }

    /// Whether the engine id in force has been confirmed by the engine since the worker last
    /// recovered.
    fn kv_engine_id_confirmed(&self) -> bool {
        true
    }

    /// Record the outcome of a re-read (see [`Self::kv_engine_id_confirmed`]).
    fn set_kv_engine_id_confirmed(&self, _confirmed: bool) {}

    /// Any override that edits the body must also override [`Worker::mutates_request`] to return
    /// `true`.
    fn prepare_request(&self, req: serde_json::Value) -> WorkerResult<serde_json::Value> {
        self.metadata().prepare_request(req)
    }

    /// Whether [`Worker::prepare_request`] rewrites the body.
    fn mutates_request(&self) -> bool {
        self.metadata().mutates_request()
    }

    /// An implementation with its own `prepare_request` keeps the default, `false`, so its edits
    /// and errors still run.
    fn uses_builtin_prepare_request(&self) -> bool {
        false
    }

    /// Get the model ID this worker serves.
    fn model_id(&self) -> &str {
        self.metadata().model_id()
    }

    /// Get the priority of this worker (higher value = higher priority).
    fn priority(&self) -> u32 {
        self.metadata().priority()
    }

    /// Get the cost factor of this worker (baseline = 1.0).
    fn cost(&self) -> f32 {
        self.metadata().cost()
    }

    /// Get the default provider type for this worker.
    fn default_provider(&self) -> Option<&ProviderType> {
        self.metadata().default_provider()
    }

    /// Spec-only provider for `model_id`; see [`Self::effective_provider_for_model`].
    fn provider_for_model(&self, model_id: &str) -> Option<&ProviderType> {
        self.metadata().provider_for_model(model_id)
    }

    /// Effective provider for `model_id`: active card, spec card, then [`Self::default_provider`].
    fn effective_provider_for_model(&self, model_id: &str) -> Option<ProviderType> {
        self.known_card_provider(model_id)
            .flatten()
            .or_else(|| self.default_provider().cloned())
    }

    /// Recorded provider for `model_id`: `None` if no card names it, `Some(None)` if a card has no
    /// provider, or `Some(Some(p))`.
    fn known_card_provider(&self, model_id: &str) -> Option<Option<ProviderType>> {
        self.metadata()
            .find_model(model_id)
            .map(|c| c.provider.clone())
    }

    /// Single provider shared by every registered spec card, if non-empty and uniform.
    fn single_spec_provider(&self) -> Option<&ProviderType> {
        shared_card_provider(self.metadata().spec.models.all())
    }

    /// Check if this worker supports a specific model.
    fn supports_model(&self, model_id: &str) -> bool {
        self.metadata().supports_model(model_id)
    }

    /// The id of the model card that `model_id` names, by its id or else by an alias.
    fn canonical_model_id(&self, model_id: &str) -> Option<String> {
        let mut named = None;
        self.any_model(&mut |card| {
            let id = card.id == model_id;
            if id || (named.is_none() && card.matches(model_id)) {
                named = Some(card.id.clone());
            }
            id
        });
        named
    }

    /// Get all models this worker can serve.
    fn models(&self) -> Vec<ModelCard> {
        self.metadata().spec.models.all().to_vec()
    }

    /// Whether any of this worker's model cards satisfies `pred`, read without cloning them.
    fn any_model(&self, pred: &mut dyn FnMut(&ModelCard) -> bool) -> bool {
        self.metadata().spec.models.all().iter().any(pred)
    }

    /// Context window (in tokens) this worker advertises for `model_id`, from the matching model
    /// card (falling back to the primary card).
    fn context_length(&self, model_id: &str) -> Option<u32> {
        self.metadata()
            .find_model(model_id)
            .or_else(|| self.metadata().spec.models.primary())
            .and_then(|card| card.context_length)
    }

    /// A worker in a registry takes new cards through the registry's `refresh_models`, which
    /// publishes the snapshots again.
    fn set_models(&self, _models: Vec<ModelCard>) {
        // Default: no-op. BasicWorker overrides this.
    }

    /// This worker's engine connection, made on first call: `None` for an HTTP worker, `Some` for
    /// a gRPC or ZMQ worker.
    async fn engine_connection(&self) -> WorkerResult<Option<Arc<dyn EngineConnection>>>;

    /// The load source an HTTP worker's connector gives ([`EngineConnector::http_load_source`]),
    /// asked once and kept; `None` for other workers or one without a connector.
    async fn load_source(&self) -> Option<Arc<dyn LoadSource>> {
        None
    }

    /// Release background work owned by this worker instance.
    fn abort_background_tasks(&self) {}

    /// Flush the KV cache on this worker's backend. `WorkerManager` admin fan-out dispatches
    /// directly per engine group and does not invoke this trait method.
    async fn flush_cache(&self) -> WorkerResult<()> {
        match self.connection_mode() {
            ConnectionMode::Http => {
                let client = admin_http_client(self, "flush_cache")?;
                admin_http_post(
                    &client,
                    self.endpoint_url("/flush_cache"),
                    self.api_key(),
                    None,
                    "flush_cache",
                    FLUSH_HTTP_TIMEOUT,
                )
                .await
            }
            ConnectionMode::Grpc | ConnectionMode::Zmq => {
                let client = admin_backend_client(
                    self.url(),
                    "flush_cache",
                    self.engine_connection().await?,
                )?;
                let result = client.flush_cache(0.0).await;
                admin_grpc_result(self.url(), "flush_cache", result)
            }
        }
    }

    /// Start a profiling run on this worker's backend. `WorkerManager` admin fan-out dispatches
    /// directly per engine group and does not invoke this trait method.
    async fn start_profile(&self, options: &ProfileOptions) -> WorkerResult<()> {
        match self.connection_mode() {
            ConnectionMode::Http => {
                let body = serde_json::to_value(options).map_err(|e| {
                    failed(
                        self.url(),
                        "start_profile",
                        format!("failed to serialize profile options: {e}"),
                    )
                })?;
                let client = admin_http_client(self, "start_profile")?;
                admin_http_post(
                    &client,
                    self.endpoint_url("/start_profile"),
                    self.api_key(),
                    Some(body),
                    "start_profile",
                    PROFILE_HTTP_TIMEOUT,
                )
                .await
            }
            ConnectionMode::Grpc | ConnectionMode::Zmq => {
                let client = admin_backend_client(
                    self.url(),
                    "start_profile",
                    self.engine_connection().await?,
                )?;
                let result = client.start_profile(options).await;
                admin_grpc_result(self.url(), "start_profile", result)
            }
        }
    }

    /// Stop the in-flight profiling run on this worker's backend and export traces.
    /// `WorkerManager` admin fan-out dispatches directly per engine group and does not invoke
    /// this trait method.
    async fn stop_profile(&self) -> WorkerResult<()> {
        match self.connection_mode() {
            ConnectionMode::Http => {
                let client = admin_http_client(self, "stop_profile")?;
                admin_http_post(
                    &client,
                    self.endpoint_url("/stop_profile"),
                    self.api_key(),
                    None,
                    "stop_profile",
                    PROFILE_HTTP_TIMEOUT,
                )
                .await
            }
            ConnectionMode::Grpc | ConnectionMode::Zmq => {
                let client = admin_backend_client(
                    self.url(),
                    "stop_profile",
                    self.engine_connection().await?,
                )?;
                let result = client.stop_profile().await;
                admin_grpc_result(self.url(), "stop_profile", result)
            }
        }
    }
}

// Check the actual type first. A wrapper can forward as_any but supply its own client and key.
fn basic_worker<W: Worker + ?Sized>(worker: &W) -> Option<&BasicWorker> {
    (Any::type_id(worker) == TypeId::of::<BasicWorker>())
        .then(|| worker.as_any().downcast_ref::<BasicWorker>())
        .flatten()
}

/// A worker's HTTP client for an ask that can answer a failure: the client, or why the host built
/// none for the worker.
pub fn try_http_client<W: Worker + ?Sized>(worker: &W) -> Result<Arc<reqwest::Client>, &str> {
    match basic_worker(worker) {
        Some(basic) => basic.http_client.try_client(),
        None => Ok(worker.http_client()),
    }
}

/// Whether `worker`'s `InferencePool` TLS policy guard still matches the active policy; `true`
/// when it has none.
pub fn is_tls_policy_current<W: Worker + ?Sized>(worker: &W) -> bool {
    basic_worker(worker).is_none_or(|basic| basic.http_client.is_policy_current())
}

/// Return a clone of `worker`'s attached live `InferencePool` TLS policy guard, if any.
pub fn tls_policy_guard<W: Worker + ?Sized>(worker: &W) -> Option<PoolTlsPolicyGuard> {
    basic_worker(worker).and_then(|basic| basic.http_client.policy_guard().cloned())
}

impl EngineDial {
    /// A refused discovery key is absent from the spec, but still forbids a dial.
    pub fn for_worker(worker: &dyn Worker) -> Result<Self, &'static str> {
        let basic = basic_worker(worker);
        let prepare = || {
            if let Some(basic) = basic {
                basic.key_check.result()?;
            }
            let dial = Self::for_key(worker.api_key().map(String::as_str))
                .with_policy_guard(tls_policy_guard(worker));
            let supports_tls = *worker.connection_mode() == ConnectionMode::Grpc
                && worker
                    .engine_connector()
                    .is_some_and(|connector| connector.supports_tls());
            dial.check_grpc_pair_with_tls(worker.url(), worker.base_url(), supports_tls)?;
            Ok(dial)
        };
        match basic {
            Some(basic) => basic.grpc_dial.get_or_init(prepare).clone(),
            None => prepare(),
        }
    }
}

fn admin_http_client<W: Worker + ?Sized>(
    worker: &W,
    operation: &str,
) -> WorkerResult<Arc<reqwest::Client>> {
    try_http_client(worker).map_err(|cause| failed(worker.url(), operation, cause.to_string()))
}

/// Gives a `ConnectionMode` its metric label.
pub trait ConnectionModeExt {
    fn as_metric_label(&self) -> &'static str;
}

impl ConnectionModeExt for ConnectionMode {
    fn as_metric_label(&self) -> &'static str {
        self.as_str()
    }
}

/// Gives a `WorkerType` its metric label.
pub trait WorkerTypeExt {
    fn as_metric_label(&self) -> &'static str;
}

impl WorkerTypeExt for WorkerType {
    fn as_metric_label(&self) -> &'static str {
        self.as_str()
    }
}

/// Observer of request completions on a worker.
pub trait RequestCompletionSink: Send + Sync + fmt::Debug {
    fn request_completed(&self, worker: &dyn Worker);
}

#[derive(Debug, Default, Clone)]
pub(crate) enum ZmqRankDiscovery {
    #[default]
    Disabled,
    #[cfg(feature = "workflow")]
    AwaitingHandshake,
    #[cfg(feature = "workflow")]
    Expanded {
        id: crate::registry::WorkerId,
        revision: u64,
    },
}

#[cfg(feature = "workflow")]
bitflags! {
    /// Card fields supplied by the operator at registration; label updates keep them pinned.
    #[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
    pub(crate) struct ExplicitCardFields: u16 {
        const MODEL_TYPE = 1 << 0;
        const MODEL_VISION = 1 << 1;
        const HF_MODEL_TYPE = 1 << 2;
        const ARCHITECTURES = 1 << 3;
        const ID2LABEL = 1 << 4;
        const NUM_LABELS = 1 << 5;
        const CONTEXT_LENGTH = 1 << 6;
        const TOKENIZER_PATH = 1 << 7;
        const TOOL_PARSER = 1 << 8;
        const REASONING_PARSER = 1 << 9;
    }
}

#[cfg(feature = "workflow")]
impl ExplicitCardFields {
    pub(crate) fn from_operator_card(card: &ModelCard) -> Self {
        let mut fields = Self::MODEL_TYPE;
        fields.set(Self::MODEL_VISION, card.model_type.supports_vision());
        fields.set(Self::HF_MODEL_TYPE, card.hf_model_type.is_some());
        fields.set(Self::ARCHITECTURES, !card.architectures.is_empty());
        fields.set(Self::ID2LABEL, !card.id2label.is_empty());
        fields.set(
            Self::NUM_LABELS,
            !card.id2label.is_empty() || card.num_labels > 0,
        );
        fields.set(Self::CONTEXT_LENGTH, card.context_length.is_some());
        fields.set(Self::TOKENIZER_PATH, card.tokenizer_path.is_some());
        fields.set(Self::TOOL_PARSER, card.tool_parser.is_some());
        fields.set(Self::REASONING_PARSER, card.reasoning_parser.is_some());
        fields
    }
}

struct ActiveCards {
    models: Arc<WorkerModels>,
    index: FxHashMap<String, usize>,
}

pub(crate) struct CardIndex {
    active: ArcSwap<ActiveCards>,
    single_spec: Option<ProviderType>,
}

impl CardIndex {
    pub(crate) fn from_spec(cards: &[ModelCard]) -> Self {
        Self {
            active: ArcSwap::from_pointee(ActiveCards {
                models: Arc::new(WorkerModels::Wildcard),
                index: FxHashMap::default(),
            }),
            single_spec: shared_card_provider(cards).cloned(),
        }
    }
}

pub(crate) fn card_by_name<'a>(
    models: &'a WorkerModels,
    index: &FxHashMap<String, usize>,
    id: &str,
) -> Option<&'a ModelCard> {
    match models.all() {
        [] => None,
        [card] if card.aliases.is_empty() => (card.id == id).then_some(card),
        cards => index.get(id).and_then(|&i| cards.get(i)),
    }
}

pub(crate) fn index_card_names(cards: &[ModelCard]) -> FxHashMap<String, usize> {
    match cards {
        [] => return FxHashMap::default(),
        [card] if card.aliases.is_empty() => return FxHashMap::default(),
        _ => {}
    }
    let capacity = cards.iter().map(|c| 1 + c.aliases.len()).sum();
    let mut out = FxHashMap::with_capacity_and_hasher(capacity, Default::default());
    for (idx, card) in cards.iter().enumerate() {
        out.entry(card.id.clone()).or_insert(idx);
    }
    for (idx, card) in cards.iter().enumerate() {
        for alias in &card.aliases {
            out.entry(alias.clone()).or_insert(idx);
        }
    }
    out
}

fn shared_card_provider(cards: &[ModelCard]) -> Option<&ProviderType> {
    let first = cards.first()?.provider.as_ref()?;
    cards
        .iter()
        .all(|c| c.provider.as_ref() == Some(first))
        .then_some(first)
}

#[derive(Debug)]
pub(crate) struct WorkerLivenessGuard {
    retired: Arc<AtomicBool>,
    slot: ConnectionSlot,
    breaker: Arc<CircuitBreaker>,
}

pub struct BasicWorker {
    pub(crate) grpc_dial: OnceLock<Result<EngineDial, &'static str>>,
    pub(crate) key_check: WorkerKeyCheck,
    pub(crate) zmq_rank_discovery: ZmqRankDiscovery,
    pub metadata: WorkerMetadata,
    pub(crate) prepared_input: Option<Arc<PreparedInputCapability>>,
    pub(crate) native_realtime_capabilities:
        Option<Arc<crate::realtime::NativeRealtimeCapabilities>>,
    pub runtime: ArcSwap<WorkerRuntime>,
    pub(crate) engine_activity: ArcSwap<EngineActivity>,
    pub circuit_breaker: ArcSwap<CircuitBreaker>,
    pub engine_connection: Arc<EngineConnectionCache>,
    pub engine_connector: Option<Arc<dyn EngineConnector>>,
    pub load_source: Arc<OnceCell<Option<Arc<dyn LoadSource>>>>,
    pub zmq_connect_started: Arc<AtomicBool>,
    pub zmq_connect_abort: Arc<ArcSwapOption<AbortHandle>>,
    /// Set when the registry retires this instance (a removal, or a same-URL
    /// replacement that took over the shared runtime). A retired instance
    /// asserts no shared state code: the replacement's routing reads answer
    /// from that code, and a replacement built with another breaker config
    /// keeps a breaker of its own. A fact the retired instance still writes
    /// (a trip of a shared breaker behind a request in flight, a stall) marks
    /// the code stale, and the replacement's next read publishes it again.
    pub superseded: AtomicBool,
    pub(crate) liveness_retired: Arc<AtomicBool>,
    /// The running window this worker's newest complete load record states.
    pub(crate) reported_window: ReportedWindow,
    /// The registry's signal sender ([`WorkerSignal`]). It wakes the
    /// manager the instant the ZMQ handshake completes or a demoted worker
    /// is heard from again, and it says each move of the liveness veto. Set
    /// for a worker built for a registry; `None` elsewhere (tests), where
    /// promotion stays poll-driven and no sink is told of the veto.
    pub connect_signal_tx: Option<mpsc::UnboundedSender<WorkerSignal>>,
    pub(crate) card_index: Arc<CardIndex>,
    pub kv_engine_id: Arc<ArcSwapOption<String>>,
    pub kv_engine_id_unconfirmed: Arc<AtomicBool>,
    pub http_client: Arc<LazyHttpClient>,
    pub http_request_base_url: Option<String>,
    pub resilience: ResolvedResilience,
    pub(crate) status_tables: StatusTables,
    pub completion_sink: Arc<std::sync::RwLock<Option<Arc<dyn RequestCompletionSink>>>>,
    pub metric_handles: Arc<WorkerHandles>,
    pub(crate) load_key: LoadKey,
    /// Card fields set by hand at registration; carried by `BasicWorkerBuilder::carrying`
    /// and replaced on registration.
    #[cfg(feature = "workflow")]
    pub(crate) explicit_card_fields: ExplicitCardFields,
}

impl Clone for BasicWorker {
    fn clone(&self) -> Self {
        Self {
            grpc_dial: self.grpc_dial.clone(),
            key_check: self.key_check.clone(),
            metadata: self.metadata.clone(),
            zmq_rank_discovery: self.zmq_rank_discovery.clone(),
            prepared_input: self.prepared_input.clone(),
            native_realtime_capabilities: self.native_realtime_capabilities.clone(),
            completion_sink: Arc::clone(&self.completion_sink),
            metric_handles: Arc::clone(&self.metric_handles),
            load_key: self.load_key.clone(),
            runtime: ArcSwap::from(self.runtime.load_full()),
            engine_activity: ArcSwap::from(self.engine_activity.load_full()),
            circuit_breaker: ArcSwap::from(self.circuit_breaker.load_full()),
            engine_connection: Arc::clone(&self.engine_connection),
            engine_connector: self.engine_connector.clone(),
            load_source: Arc::clone(&self.load_source),
            zmq_connect_started: Arc::clone(&self.zmq_connect_started),
            zmq_connect_abort: Arc::clone(&self.zmq_connect_abort),
            connect_signal_tx: self.connect_signal_tx.clone(),
            card_index: Arc::clone(&self.card_index),
            kv_engine_id: Arc::new(ArcSwapOption::new(self.kv_engine_id.load_full())),
            kv_engine_id_unconfirmed: Arc::new(AtomicBool::new(
                self.kv_engine_id_unconfirmed.load(Ordering::Relaxed),
            )),
            superseded: AtomicBool::new(self.superseded.load(Ordering::Relaxed)),
            liveness_retired: Arc::new(AtomicBool::new(self.superseded.load(Ordering::Relaxed))),
            reported_window: self.reported_window.clone(),
            http_client: Arc::clone(&self.http_client),
            http_request_base_url: self.http_request_base_url.clone(),
            resilience: self.resilience.clone(),
            status_tables: self.status_tables.clone(),
            #[cfg(feature = "workflow")]
            explicit_card_fields: self.explicit_card_fields,
        }
    }
}

impl fmt::Debug for BasicWorker {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let runtime = self.runtime.load();
        f.debug_struct("BasicWorker")
            .field("metadata", &self.metadata)
            .field("status", &runtime.status())
            .field("revision", &runtime.revision())
            .field("circuit_breaker_state", &self.circuit_breaker_state())
            .field("grpc_client", &"<OnceCell>")
            .finish()
    }
}

impl BasicWorker {
    /// Dense slot handle for O(1) scored-load lookup in [`crate::load::state::LoadSnapshot`].
    #[inline]
    pub fn load_key(&self) -> &LoadKey {
        &self.load_key
    }

    /// Keep the live KV state across a metadata update.
    pub fn share_kv_engine_state(&mut self, previous: &BasicWorker) {
        self.kv_engine_id = Arc::clone(&previous.kv_engine_id);
        self.kv_engine_id_unconfirmed = Arc::clone(&previous.kv_engine_id_unconfirmed);
    }

    /// The circuit breaker configuration this worker runs with: the gateway defaults plus its own
    /// overrides, as resolved at registration.
    pub fn circuit_breaker_config(&self) -> CircuitBreakerConfig {
        self.circuit_breaker.load().config().clone()
    }

    /// A writer can store after another's newer store, so each rereads and stores until the count
    /// matches; the fence keeps the store from settling after that read.
    fn update_running_requests_metrics(&self, runtime: &WorkerRuntime) {
        fence(Ordering::SeqCst);
        let mut stored = runtime.load();
        loop {
            Metrics::set_worker_requests_active(&self.metric_handles, stored);
            fence(Ordering::SeqCst);
            let current = runtime.load();
            if current == stored {
                return;
            }
            stored = current;
        }
    }

    fn is_retryable_status(&self, status: u16) -> bool {
        self.status_tables
            .is_retryable(status)
            .unwrap_or_else(|| self.resilience.is_retryable_status(status))
    }

    fn is_capacity_status(&self, status: u16) -> bool {
        self.status_tables
            .is_capacity(status)
            .unwrap_or_else(|| self.resilience.is_capacity_status(status))
    }

    fn shared_runtime(&self) -> Arc<WorkerRuntime> {
        self.runtime.load_full()
    }

    #[cfg(feature = "workflow")]
    pub(crate) fn drained_at(&self) -> u64 {
        self.runtime.load().drained_at()
    }

    /// The handshake is never driven inline: it can take as long as a model load, so callers peek
    /// the cell and report unavailable until the driver lands.
    fn spawn_zmq_connect_driver(&self, cell: &Arc<OnceCell<Arc<dyn EngineConnection>>>) {
        if self.superseded.load(Ordering::Acquire) {
            return;
        }
        let Some(connector) = self.engine_connector.clone() else {
            return;
        };
        if self.zmq_connect_started.swap(true, Ordering::SeqCst) {
            return;
        }
        let cell = Arc::clone(cell);
        let started = Arc::clone(&self.zmq_connect_started);
        let link = ZmqLink {
            base_url: self.metadata.base_url().to_string(),
            model_id: self.metadata.model_id().to_string(),
            runtime: self.metadata.spec.runtime_type,
            worker_type: self.metadata.spec.worker_type,
            handshake_address: self.metadata.spec.zmq_handshake_address.clone(),
            engine_count: self.metadata.zmq_engine_count(),
            pinned_by_rank: self.metadata.is_dp_aware(),
            startup: self.metadata.zmq_startup_timeout,
            request_timeout: self.metadata.zmq_request_timeout,
        };
        let url = self.metadata.spec.url.clone();
        // The manager promotes only if this revision still matches, so a same-URL replacement
        // racing the handshake is discarded.
        let signal_tx = self.connect_signal_tx.clone();
        let revision = self.revision();
        #[expect(
            clippy::disallowed_methods,
            reason = "detached one-shot handshake driver; the OnceCell dedupes with the request path and the guard clears when the handshake completes"
        )]
        let handle = tokio::spawn(async move {
            match cell
                .get_or_try_init(|| connect_zmq_backend(connector, link))
                .await
            {
                Ok(_) => {
                    started.store(false, Ordering::SeqCst);
                    if let Some(tx) = &signal_tx {
                        let _ = tx.send(WorkerConnected { url, revision }.into());
                    }
                }
                Err(e) => {
                    tracing::warn!(
                        "ZMQ backend handshake failed for {}: {e}; will retry on the next health probe",
                        super::endpoint::Endpoint::redacted_str(&url)
                    );
                    started.store(false, Ordering::SeqCst);
                }
            }
        });
        let published = Some(Arc::new(handle.abort_handle()));
        self.zmq_connect_abort.store(published.clone());
        // Retirement can take the previous handle between the entry check
        // and publication. Cancel this task even if retirement missed it.
        if self.superseded.load(Ordering::Acquire) {
            handle.abort();
            self.zmq_connect_abort.compare_and_swap(&published, None);
        }
    }

    #[inline]
    fn breaker_state(&self, rt: &Arc<WorkerRuntime>) -> CircuitState {
        let breaker = self.circuit_breaker.load();
        let state = breaker.peek_state();
        if state == CircuitState::Open {
            return self.breaker_state_when_open(rt, breaker);
        }
        drop(breaker);
        if rt.published_state() & BREAKER_OPEN_BIT != 0 && !self.superseded.load(Ordering::Acquire)
        {
            self.publish_state_under(rt, false, None);
        }
        state
    }

    /// A read that moves the breaker publishes even with `BREAKER_OPEN_BIT` clear: a publish in
    /// flight may have read `Open` before the move and set the bit only after this check.
    #[cold]
    #[inline(never)]
    fn breaker_state_when_open(
        &self,
        rt: &Arc<WorkerRuntime>,
        breaker: Guard<Arc<CircuitBreaker>>,
    ) -> CircuitState {
        let g = breaker
            .open_window_left()
            .is_none()
            .then(|| self.begin_routing_mutation());
        let (state, transitioned) = breaker.state_with_transition();
        drop(breaker);
        if transitioned
            || (state != CircuitState::Open
                && rt.published_state() & BREAKER_OPEN_BIT != 0
                && !self.superseded.load(Ordering::Acquire))
        {
            self.publish_state_under(rt, false, g);
        }
        state
    }

    /// Probe an expired open circuit breaker on behalf of a [`PoolRoutingSummary`].
    ///
    /// Revalidates breaker ownership against `rt.is_active_breaker` under `publish_lock` so only
    /// the live breaker publishes recovery without marking `STALE_BIT`.
    pub(crate) fn probe_due_breaker(&self) -> crate::runtime::DueBreakerProbe {
        use crate::runtime::DueBreakerProbe;

        let rt = self.runtime.load();
        let breaker = self.circuit_breaker.load_full();
        if !rt.is_active_breaker(&breaker) {
            return DueBreakerProbe::Superseded;
        }
        if breaker.peek_state() != CircuitState::Open {
            if rt.published_state() & BREAKER_OPEN_BIT != 0
                && !self.publish_breaker_probe(&rt, &breaker, None)
            {
                return DueBreakerProbe::Superseded;
            }
            return DueBreakerProbe::Recovered;
        }
        let g = breaker
            .open_window_left()
            .is_none()
            .then(|| rt.begin_routing_mutation());
        let (state, transitioned) = breaker.state_with_transition();
        if (transitioned
            || (state != CircuitState::Open && rt.published_state() & BREAKER_OPEN_BIT != 0))
            && !self.publish_breaker_probe(&rt, &breaker, g)
        {
            return DueBreakerProbe::Superseded;
        }
        if !rt.is_active_breaker(&breaker) {
            return DueBreakerProbe::Superseded;
        }
        if state == CircuitState::Open {
            DueBreakerProbe::StillOpen
        } else {
            DueBreakerProbe::Recovered
        }
    }

    // Kept out of line so `routing_state` and `is_available` do not spill registers on the
    // `AVAILABLE_CODE` fast path.
    #[inline(never)]
    fn breaker_allows(&self, rt: &Arc<WorkerRuntime>) -> bool {
        self.breaker_state(rt) != CircuitState::Open
    }

    pub(crate) fn publish_breaker_probe(
        &self,
        rt: &Arc<WorkerRuntime>,
        breaker: &Arc<CircuitBreaker>,
        in_flight: Option<crate::runtime::RoutingMutationGuard>,
    ) -> bool {
        let _defer = WorkerRuntime::defer_readiness_notifications();
        let mut publish = rt.publish_lock();
        let active = rt.is_active_breaker(breaker);
        let notify = if active {
            self.publish_state_for_breaker_locked(rt, breaker, false)
        } else {
            false
        };
        publish.record_readiness(notify);
        drop(publish);
        drop(in_flight);
        active
    }

    /// Every fact is stored before its publish is called, so the last publish in lock order reads
    /// every fact that moved.
    fn publish_state_under(
        &self,
        rt: &Arc<WorkerRuntime>,
        forget_previous: bool,
        in_flight: Option<crate::runtime::RoutingMutationGuard>,
    ) {
        let _defer = WorkerRuntime::defer_readiness_notifications();
        let mut publish = rt.publish_lock();
        let notify = self.publish_state_locked(rt, forget_previous);
        publish.record_readiness(notify);
        drop(publish);
        drop(in_flight);
    }

    fn publish_state_locked(&self, rt: &WorkerRuntime, forget_previous: bool) -> bool {
        if self.superseded.load(Ordering::Acquire) {
            return rt
                .update_published_state_raw(|p| (p & STALE_BIT == 0).then_some(p | STALE_BIT), None)
                .1;
        }
        let breaker = self.circuit_breaker.load();
        self.publish_state_for_breaker_locked(rt, &breaker, forget_previous)
    }

    fn publish_state_for_breaker_locked(
        &self,
        rt: &WorkerRuntime,
        breaker: &CircuitBreaker,
        forget_previous: bool,
    ) -> bool {
        if forget_previous {
            let _ = rt.update_published_state_raw(|p| (p != 0).then_some(0), None);
        }
        let (status, stall) = (rt.status(), rt.stall_reason());
        let open_until_ms = breaker.open_until_ms();
        let circuit_open = open_until_ms.is_some();
        let index = routing_state_series(status, rt.is_overloaded(), stall, circuit_open);
        let series = index as u8 + 1;
        let code = series | (u8::from(circuit_open) * BREAKER_OPEN_BIT);
        let ready = status == WorkerStatus::Ready && !circuit_open && stall.is_none();
        let (prev, notify) = rt.update_published_state_with_breaker(
            |p| (p != code).then_some(code),
            Some(ready),
            open_until_ms,
        );
        let previous = prev & SERIES_MASK;
        if previous == series {
            return notify;
        }
        let (state, reason) = ROUTING_STATE_SERIES[index];
        Metrics::set_worker_state(self.url(), state, reason, true);
        if let Some(left) = (previous as usize).checked_sub(1) {
            let (state, reason) = ROUTING_STATE_SERIES[left];
            Metrics::set_worker_state(self.url(), state, reason, false);
        }
        notify
    }

    fn same_engine_identity(
        &self,
        connection_mode: ConnectionMode,
        runtime_type: RuntimeType,
        base_url: &str,
    ) -> bool {
        self.metadata.spec.connection_mode == connection_mode
            && self.metadata.spec.runtime_type == runtime_type
            && self.metadata.base_url() == base_url
    }

    fn attach_liveness_guard(&self, replace: bool) {
        let g = Some(Arc::new(WorkerLivenessGuard {
            retired: Arc::clone(&self.liveness_retired),
            slot: self.engine_connection.slot_weak(),
            breaker: self.circuit_breaker.load_full(),
        }));
        let slot = &self.runtime.load().liveness_guard;
        if replace {
            slot.store(g);
            return;
        }
        slot.compare_and_swap(&None::<Arc<WorkerLivenessGuard>>, g);
    }

    fn liveness_view(&self) -> Self {
        let mut view = self.clone();
        view.engine_connection = Arc::new(EngineConnectionCache::new(OnceCell::new()));
        view.engine_connector = None;
        view.completion_sink = Arc::new(std::sync::RwLock::new(None));
        view.superseded = AtomicBool::new(false);
        view
    }

    pub(crate) fn with_liveness_target(
        &self,
        rt: &WorkerRuntime,
        worker: &Arc<dyn Worker>,
        need_target: bool,
        f: impl FnOnce(&Arc<dyn Worker>),
    ) -> bool {
        let guard = rt.liveness_guard.load();
        if let Some(g) = guard.as_deref() {
            if g.retired.load(Ordering::Acquire) || !self.engine_connection.slot_ptr_eq(&g.slot) {
                return false;
            }
            if need_target
                && (self.superseded.load(Ordering::Acquire)
                    || !Arc::ptr_eq(&self.circuit_breaker.load(), &g.breaker))
            {
                let view = self.liveness_view();
                view.circuit_breaker.store(Arc::clone(&g.breaker));
                #[cfg(test)]
                tests::fire_liveness_guard_hook();
                f(&(Arc::new(view) as Arc<dyn Worker>));
                return true;
            }
        } else if self.liveness_retired.load(Ordering::Acquire) {
            return false;
        }
        #[cfg(test)]
        tests::fire_liveness_guard_hook();
        f(worker);
        true
    }

    fn primary_transport_hook(&self) -> TransportStateHook {
        self.attach_liveness_guard(false);
        let worker = Arc::new(self.liveness_view());
        let slot = self.engine_connection.slot_weak();
        Arc::new(move |state| {
            let Some(g) = slot
                .upgrade()
                .and_then(|_| worker.runtime.load().liveness_guard.load_full())
                .filter(|g| !g.retired.load(Ordering::Acquire) && slot.ptr_eq(&g.slot))
            else {
                return;
            };
            if !Arc::ptr_eq(&worker.circuit_breaker.load(), &g.breaker) {
                worker.circuit_breaker.store(Arc::clone(&g.breaker));
            }
            let target = Arc::clone(&worker) as Arc<dyn Worker>;
            match state {
                TransportState::Connected => liveness::on_primary_transport_connected(&target),
                TransportState::Failed => {
                    liveness::on_primary_transport_failed(&target, "primary transport");
                }
            }
        })
    }

    pub(crate) fn notify_stall_changed(&self) {
        self.publish_state();
        self.signal_liveness();
    }

    fn install_shared_state_from_basic(&self, other: &BasicWorker) {
        let shared_runtime = other.shared_runtime();
        let same_engine = self.same_engine_identity(
            other.metadata.spec.connection_mode,
            other.metadata.spec.runtime_type,
            other.metadata.base_url(),
        );
        shared_runtime.bump_revision();
        if same_engine {
            self.engine_activity
                .store(other.engine_activity.load_full());
        }
        let existing_cb = self.circuit_breaker.load_full();
        let other_cb = other.circuit_breaker.load_full();
        if other_cb.config() == existing_cb.config() {
            self.circuit_breaker.store(Arc::clone(&other_cb));
            shared_runtime.set_active_breaker(other_cb);
            self.runtime.store(Arc::clone(&shared_runtime));
        } else {
            {
                let _publish = shared_runtime.publish_lock();
                other.superseded.store(true, Ordering::Release);
                shared_runtime.set_active_breaker(existing_cb);
            }
            self.runtime.store(Arc::clone(&shared_runtime));
            shared_runtime.invalidate_routing_summaries();
        }
        self.publish_state();

        self.adopt_backend_client_from(other);
        self.attach_liveness_guard(true);
        if !same_engine {
            let _liveness = shared_runtime.liveness_lock();
            shared_runtime.forget_load_records();
            shared_runtime.note_engine_stall(false);
            shared_runtime.replace_activity(self.engine_activity.load_full());
        }
    }

    /// Adopt the replaced worker's backend-client cell so a same-URL
    /// replacement (a metadata-only update, say) keeps talking over the
    /// connection the old worker already established. Decisive for ZMQ: SMG
    /// binds the sockets and the engine handshakes only at its own startup, so
    /// a replacement starting from an empty cell would unbind the live sockets,
    /// rebind, and wait for a HELLO that never arrives.
    ///
    /// Only a replacement that dials the same base address adopts it. The
    /// URL alone does not say so: a host may key a worker by a URL of its own
    /// and state the engine's address beside it, and a replacement under that
    /// key whose address moved reads another engine. A gRPC channel also
    /// retains its key, live policy, and TLS connector (adopted only from the same `Arc`).
    ///
    /// `zmq_connect_started` is deliberately left cleared rather than copied:
    /// the shared cell already dedupes a handshake in flight, and a cleared
    /// guard lets the replacement retry (and signal under its own revision) if
    /// that handshake fails.
    fn adopt_backend_client_from(&self, other: &BasicWorker) {
        let different_tls = match (&self.engine_connector, &other.engine_connector) {
            // A channel keeps the CA, client identity and SNI it was dialled
            // with, so only the same connector hands it on.
            (Some(a), Some(b)) if a.supports_tls() || b.supports_tls() => !Arc::ptr_eq(a, b),
            (Some(c), None) | (None, Some(c)) => c.supports_tls(),
            _ => false,
        };
        if self.key_check.result().is_err()
            || self.metadata.spec.connection_mode != other.metadata.spec.connection_mode
            || self.metadata.spec.runtime_type != other.metadata.spec.runtime_type
            || self.metadata.base_url() != other.metadata.base_url()
            || (self.metadata.spec.connection_mode == ConnectionMode::Grpc
                && (self.api_key() != other.api_key()
                    || self.http_client_policy_guard().is_some()
                    || different_tls
                    || other.http_client_policy_guard().is_some()))
            || self.engine_connection.load_full().get().is_some()
        {
            return;
        }
        self.engine_connection.adopt(&other.engine_connection);
    }
}

impl BasicWorker {
    /// How many ZMQ ranks the connected engine routes, while this worker awaits rank discovery and
    /// there is more than one; else `None`.
    #[cfg(feature = "workflow")]
    pub fn discovered_zmq_ranks(&self) -> Option<usize> {
        if matches!(self.zmq_rank_discovery, ZmqRankDiscovery::AwaitingHandshake) {
            return self
                .engine_connection
                .load_full()
                .get()
                .filter(|connection| connection.is_alive())?
                .routable_zmq_ranks()
                .filter(|size| *size > 1);
        }
        None
    }

    /// Active model-card override set by [`Worker::set_models`], or [`WorkerModels::Wildcard`] when
    /// unset.
    pub fn models_override(&self) -> Arc<WorkerModels> {
        Arc::clone(&self.card_index.active.load().models)
    }

    fn with_model_cards<R>(&self, read: impl FnOnce(&[ModelCard]) -> R) -> R {
        let active = self.card_index.active.load();
        if !active.models.is_wildcard() {
            return read(active.models.all());
        }
        read(self.metadata.spec.models.all())
    }

    fn begin_routing_mutation(&self) -> crate::runtime::RoutingMutationGuard {
        self.runtime.load().begin_routing_mutation()
    }

    fn publish_state(&self) {
        self.publish_state_with(None);
    }

    fn publish_state_with(&self, in_flight: Option<crate::runtime::RoutingMutationGuard>) {
        self.publish_state_under(&self.runtime.load(), false, in_flight);
    }

    /// Record an outcome on `breaker` only while its circuit is closed, and return whether it was
    /// recorded.
    pub fn record_outcome_while_closed(&self, breaker: &CircuitBreaker, success: bool) -> bool {
        let in_flight = (!success).then(|| self.begin_routing_mutation());
        let recorded = breaker.record_outcome_while_closed(success);
        if recorded && breaker.peek_state() == CircuitState::Open {
            self.publish_state_with(in_flight);
        }
        recorded
    }

    fn signal_liveness(&self) {
        let Some(tx) = &self.connect_signal_tx else {
            return;
        };
        if self.runtime.load().mark_liveness_signalled() {
            let _ = tx.send(WorkerSignal::LivenessMoved {
                url: self.url().to_string(),
            });
        }
    }

    async fn grpc_health_check(&self) -> WorkerResult<bool> {
        let timeout = Duration::from_secs(self.metadata.health_config.timeout_secs);
        let rpc_started = AtomicBool::new(false);
        let probe = async {
            let Some(backend_client) = self.engine_connection().await? else {
                tracing::error!(
                    "Worker {} is not a gRPC worker but connection mode is gRPC",
                    self.metadata.redacted_url
                );
                return Ok(false);
            };
            rpc_started.store(true, Ordering::Relaxed);
            match backend_client.health_check().await {
                Ok(healthy) => {
                    tracing::debug!(
                        "gRPC health OK for {}: healthy={}",
                        self.metadata.redacted_url,
                        healthy
                    );
                    Ok(healthy)
                }
                Err(err) => {
                    tracing::warn!(
                        "gRPC health RPC error for {}: {err:?}",
                        self.metadata.redacted_url
                    );
                    Ok(false)
                }
            }
        };
        time::timeout(timeout, probe).await.unwrap_or_else(|_| {
            let phase = if rpc_started.load(Ordering::Relaxed) {
                "awaiting the health RPC"
            } else {
                "connecting"
            };
            tracing::warn!(
                "gRPC health timed out after {}s {phase} for {}",
                timeout.as_secs(),
                self.metadata.redacted_url
            );
            Ok(false)
        })
    }

    /// Liveness check for a ZMQ worker.
    pub fn zmq_health_check(&self) -> bool {
        // Never drive or cancel the handshake from the probe: model load outlasts the health
        // timeout, and cancelling would rebind the sockets on every probe.
        let cell = self.engine_connection.load_full();
        if let Some(backend_client) = cell.get() {
            if backend_client.is_alive() {
                return true;
            }
            // A ZMQ client cannot reconnect in place (liveness is latched), so evict it and reset
            // the guard to rebind on a later probe.
            tracing::warn!(
                "ZMQ engine for {} is no longer alive; evicting the dead client and rebinding on a later probe",
                self.metadata.redacted_url
            );
            self.engine_connection.evict(&cell);
            self.zmq_connect_started.store(false, Ordering::SeqCst);
            return false;
        }
        self.spawn_zmq_connect_driver(&cell);
        false
    }

    /// The explicit HTTP request base URL override (e.g. SNI origin), if set.
    pub fn http_request_base_url(&self) -> Option<&str> {
        self.http_request_base_url.as_deref()
    }

    /// Live `InferencePool` TLS policy guard attached to this worker's HTTP client, if any.
    pub fn http_client_policy_guard(&self) -> Option<&PoolTlsPolicyGuard> {
        self.http_client.policy_guard()
    }

    async fn http_health_check(&self) -> WorkerResult<bool> {
        let timeout = Duration::from_secs(self.metadata.health_config.timeout_secs);

        let health_url = self.endpoint_url(&self.metadata.health_endpoint);

        let client =
            self.http_client
                .try_client()
                .map_err(|cause| WorkerError::ConnectionFailed {
                    url: self.metadata.spec.url.clone(),
                    reason: cause.to_string(),
                })?;
        let mut req = client.get(&health_url).timeout(timeout);
        if let Some(api_key) = &self.metadata.spec.api_key {
            req = req.bearer_auth(api_key);
        }

        match req.send().await {
            Ok(resp) => {
                let status = resp.status();
                if status.is_success() {
                    Ok(true)
                } else {
                    tracing::warn!(
                        "HTTP health check returned non-success status for {}: {}",
                        super::endpoint::Endpoint::redacted_str(&health_url),
                        status
                    );
                    Ok(false)
                }
            }
            Err(err) => {
                tracing::warn!(
                    "HTTP health check failed for {}: {:?}",
                    super::endpoint::Endpoint::redacted_str(&health_url),
                    err.without_url()
                );
                Ok(false)
            }
        }
    }
}

#[async_trait]
impl Worker for BasicWorker {
    fn uses_builtin_prepare_request(&self) -> bool {
        true
    }

    fn kv_engine_id(&self) -> Option<String> {
        self.kv_engine_id.load_full().map(|id| (*id).clone())
    }

    fn refresh_kv_engine_id(&self, kv_engine_id: Option<String>) -> bool {
        let previous = self.kv_engine_id.load_full();
        if previous.as_deref() == kv_engine_id.as_ref() {
            return false;
        }
        self.kv_engine_id.store(kv_engine_id.map(Arc::new));
        true
    }

    fn kv_engine_id_confirmed(&self) -> bool {
        !self.kv_engine_id_unconfirmed.load(Ordering::Relaxed)
    }

    fn set_kv_engine_id_confirmed(&self, confirmed: bool) {
        self.kv_engine_id_unconfirmed
            .store(!confirmed, Ordering::Relaxed);
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn metric_handles(&self) -> Option<&WorkerHandles> {
        Some(&self.metric_handles)
    }

    fn prepared_input(&self) -> Option<&PreparedInputCapability> {
        self.prepared_input.as_deref()
    }

    fn native_realtime_capabilities(&self) -> Option<&crate::realtime::NativeRealtimeCapabilities> {
        self.native_realtime_capabilities.as_deref()
    }

    fn url(&self) -> &str {
        &self.metadata.spec.url
    }

    fn http_base_url(&self) -> &str {
        self.http_request_base_url
            .as_deref()
            .unwrap_or_else(|| self.base_url())
    }

    fn redacted_url(&self) -> &str {
        &self.metadata.redacted_url
    }

    fn api_key(&self) -> Option<&String> {
        self.metadata.spec.api_key.as_ref()
    }

    fn worker_type(&self) -> &WorkerType {
        &self.metadata.spec.worker_type
    }

    fn connection_mode(&self) -> &ConnectionMode {
        &self.metadata.spec.connection_mode
    }

    fn status(&self) -> WorkerStatus {
        self.runtime.load().status()
    }

    fn revision(&self) -> u64 {
        self.runtime.load().revision()
    }

    fn raise_revision_to(&self, floor: u64) {
        self.runtime.load().raise_revision_to(floor);
    }

    fn advertised_cache_trace_epochs(&self) -> Vec<String> {
        self.metadata
            .spec
            .labels
            .get("cache_trace_epochs")
            .and_then(|epochs| serde_json::from_str(epochs).ok())
            .unwrap_or_default()
    }

    fn cache_trace_epochs_valid(&self) -> bool {
        self.runtime.load().cache_trace_epochs_valid()
    }

    fn set_status(&self, status: WorkerStatus) {
        let in_flight = self.begin_routing_mutation();
        self.runtime.load().set_status(status);
        Metrics::set_worker_health(self.url(), status == WorkerStatus::Ready);
        self.publish_state_with(Some(in_flight));
    }

    fn inherit_shared_state_from(&self, other: &dyn Worker) -> bool {
        let Some(other) = other.as_any().downcast_ref::<BasicWorker>() else {
            return false;
        };
        self.install_shared_state_from_basic(other);
        true
    }

    async fn check_health_async(&self) -> WorkerResult<()> {
        if self.metadata.health_config.disable_health_check {
            return Ok(());
        }

        let probe_ok = match &self.metadata.spec.connection_mode {
            ConnectionMode::Http => self.http_health_check().await?,
            ConnectionMode::Grpc => self.grpc_health_check().await?,
            ConnectionMode::Zmq => {
                if self.engine_connector.is_none()
                    && self.engine_connection.load_full().get().is_none()
                {
                    return Err(WorkerError::ConnectionFailed {
                        url: self.metadata.spec.url.clone(),
                        reason: NO_ENGINE_CONNECTOR.to_string(),
                    });
                }
                self.zmq_health_check()
            }
        };

        if probe_ok {
            Ok(())
        } else {
            Err(WorkerError::HealthCheckFailed {
                url: self.metadata.spec.url.clone(),
                reason: "health probe returned non-success".to_string(),
            })
        }
    }

    fn load(&self) -> usize {
        self.runtime.load().load()
    }

    fn enable_load_timeline(&self) {
        self.runtime.load().enable_load_timeline();
    }

    fn reported_window(&self) -> Option<WindowSource<'_>> {
        self.metadata
            .running_window
            .is_none()
            .then(|| self.reported_window.source())
    }

    fn load_at_window(&self, start: Instant, end: Instant) -> Option<usize> {
        self.runtime.load().load_at_window(start, end)
    }

    fn increment_load(&self) {
        let runtime = self.runtime.load();
        runtime.increment_load_on(&self.engine_activity.load());
        self.update_running_requests_metrics(&runtime);
    }

    fn try_increment_load(&self, max: usize) -> bool {
        let runtime = self.runtime.load();
        let incremented = runtime.try_increment_load_on(&self.engine_activity.load(), max);
        if incremented {
            self.update_running_requests_metrics(&runtime);
        }
        incremented
    }

    fn decrement_load(&self) {
        let runtime = self.runtime.load();
        if !runtime.try_decrement_load_on(&self.engine_activity.load()) {
            tracing::warn!(
                worker_url = %self.metadata.redacted_url,
                "Attempted to decrement load counter that is already at 0"
            );
        }
        self.update_running_requests_metrics(&runtime);
    }

    fn try_admit_pd(&self, count: usize, window: usize) -> bool {
        self.runtime.load().try_admit_pd(count, window)
    }

    fn release_pd(&self, count: usize) {
        self.runtime.load().release_pd(count);
    }

    fn pd_admitted(&self) -> usize {
        self.runtime.load().pd_admitted()
    }

    fn pd_waiting_rooms(&self) -> usize {
        self.runtime.load().pd_waiting_rooms()
    }

    fn pd_try_claim_immediate(&self, rooms: usize, window: usize) -> bool {
        self.runtime.load().pd_try_claim_immediate(rooms, window)
    }

    fn pd_try_admit_or_enqueue(&self, rooms: usize, window: usize) -> PdTry {
        self.runtime.load().pd_try_admit_or_enqueue(rooms, window)
    }

    fn pd_enqueue(&self, rooms: usize) -> u64 {
        self.runtime.load().pd_enqueue(rooms)
    }

    fn pd_may_claim(&self, place: u64) -> bool {
        self.runtime.load().pd_may_claim(place)
    }

    fn pd_dequeue(&self, place: u64) {
        self.runtime.load().pd_dequeue(place);
    }

    fn pd_wake(&self, place: u64) -> Option<Arc<Notify>> {
        self.runtime.load().pd_wake(place)
    }

    fn routing_key_load(&self) -> usize {
        self.runtime.load().routing_key_load()
    }

    fn routing_key_inflight(&self, routing_key: &str) -> usize {
        self.runtime.load().routing_key_inflight(routing_key)
    }

    fn increment_routing_key_load(&self, routing_key: &str) {
        self.runtime.load().increment_routing_key_load(routing_key);
    }

    fn decrement_routing_key_load(&self, routing_key: &str) {
        self.runtime.load().decrement_routing_key_load(routing_key);
    }

    fn processed_requests(&self) -> usize {
        self.runtime.load().processed_requests()
    }

    fn increment_processed(&self) {
        self.runtime.load().increment_processed();
    }

    fn metadata(&self) -> &WorkerMetadata {
        &self.metadata
    }

    fn circuit_breaker_state(&self) -> CircuitState {
        self.breaker_state(&self.runtime.load())
    }

    fn circuit_breaker_can_execute(&self) -> bool {
        self.breaker_allows(&self.runtime.load())
    }

    fn is_overloaded(&self) -> bool {
        self.runtime.load().is_overloaded()
    }

    fn set_overloaded(&self, overloaded: bool) -> bool {
        let in_flight = self.begin_routing_mutation();
        let changed = self.runtime.load().set_overloaded(overloaded);
        if changed {
            self.publish_state_with(Some(in_flight));
        }
        changed
    }

    fn stall_reason(&self) -> Option<StallReason> {
        self.runtime.load().stall_reason()
    }

    fn set_stall(&self, reason: Option<StallReason>) -> bool {
        let in_flight = self.begin_routing_mutation();
        let changed = self.runtime.load().set_stall(reason);
        if changed {
            self.publish_state_with(Some(in_flight));
            self.signal_liveness();
        }
        changed
    }

    fn runtime_state(&self) -> Option<Arc<WorkerRuntime>> {
        Some(self.runtime.load_full())
    }

    fn engine_activity(&self) -> Option<Arc<EngineActivity>> {
        Some(self.engine_activity.load_full())
    }

    fn signal_connected(&self) {
        if let Some(tx) = &self.connect_signal_tx {
            let _ = tx.send(WorkerSignal::Connected(WorkerConnected {
                url: self.url().to_string(),
                revision: self.revision(),
            }));
        }
    }

    fn reset_circuit_breaker(&self) {
        let in_flight = self.begin_routing_mutation();
        self.circuit_breaker.load().reset();
        self.publish_state_with(Some(in_flight));
    }

    fn readmit_circuit_breaker(&self) -> bool {
        let rt = self.runtime.load();
        let g = rt.begin_routing_mutation();
        if self.circuit_breaker.load().readmit() {
            self.publish_state_under(&rt, false, Some(g));
            return true;
        }
        if rt.published_state() & BREAKER_OPEN_BIT != 0 && !self.superseded.load(Ordering::Acquire)
        {
            self.publish_state_under(&rt, false, Some(g));
        }
        false
    }

    fn admitted_age(&self) -> Duration {
        self.runtime.load().admitted_age()
    }

    fn warmup_growth(&self, indexed: usize) -> usize {
        self.runtime.load().warmup_growth(indexed)
    }

    fn divert_until_ms(&self) -> u64 {
        self.runtime.load().divert_until_ms()
    }

    fn note_diverted(&self, until_ms: u64) {
        self.runtime.load().note_diverted(until_ms);
    }

    fn prefill_answered_ago(&self) -> Option<Duration> {
        self.engine_activity.load().prefill_answered_ago()
    }

    fn note_prefill_handoff(&self) {
        self.engine_activity.load().note_prefill_handoff();
    }

    fn prefill_handed_off_ago(&self) -> Option<Duration> {
        self.engine_activity.load().prefill_handed_off_ago()
    }

    fn output_silence(&self) -> Option<Duration> {
        self.engine_activity.load().output_silence()
    }

    fn is_available(&self) -> bool {
        let rt = self.runtime.load();
        let code = rt.published_state();
        if code == AVAILABLE_CODE {
            return true;
        }
        if code & STALE_BIT != 0 {
            self.publish_state_under(&rt, false, None);
        }
        rt.status() == WorkerStatus::Ready
            && !rt.is_overloaded()
            && rt.stall_reason().is_none()
            && self.breaker_allows(&rt)
    }

    fn is_healthy_and_eligible(&self) -> bool {
        let rt = self.runtime.load();
        rt.status() == WorkerStatus::Ready && !rt.is_overloaded() && rt.stall_reason().is_none()
    }

    fn is_published_overloaded(&self) -> bool {
        use crate::runtime::PublishedRouting;
        self.runtime.load().published_routing() == PublishedRouting::Overloaded
    }

    fn is_published_stalled(&self) -> bool {
        self.runtime.load().is_published_stalled()
    }

    fn completion_sink(&self) -> Option<Arc<dyn RequestCompletionSink>> {
        self.completion_sink
            .read()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .clone()
    }

    fn set_completion_sink(&self, sink: Option<Arc<dyn RequestCompletionSink>>) {
        *self
            .completion_sink
            .write()
            .unwrap_or_else(|poisoned| poisoned.into_inner()) = sink;
    }

    fn routing_state(&self) -> RoutingState {
        let rt = self.runtime.load();
        // Every writer of a veto publishes, so an `available` code answers without the breaker's
        // guard; a stale code is published again from the facts first.
        let code = rt.published_state();
        if code == AVAILABLE_CODE {
            return RoutingState {
                healthy: true,
                can_execute: true,
                load: rt.load(),
                processed: rt.processed_requests(),
                overloaded: false,
                stalled: false,
            };
        }
        if code & STALE_BIT != 0 {
            self.publish_state_under(&rt, false, None);
        }
        RoutingState {
            healthy: rt.status() == WorkerStatus::Ready,
            can_execute: self.breaker_allows(&rt),
            load: rt.load(),
            processed: rt.processed_requests(),
            overloaded: rt.is_overloaded(),
            stalled: rt.stall_reason().is_some(),
        }
    }

    fn published_available(&self) -> bool {
        self.runtime.load().published_state() == AVAILABLE_CODE
    }

    fn record_circuit_breaker_outcome(&self, success: bool) {
        let in_flight = (!success).then(|| self.begin_routing_mutation());
        let breaker = self.circuit_breaker.load();
        // The timeout's move from open to half-open belongs to the routing decision's read, not to
        // this record.
        let before = breaker.peek_state();
        breaker.record_outcome(success);
        let after = breaker.peek_state();
        // A record that finds the breaker open publishes too: a selection's read may have moved it
        // to half-open, and the series to available, between the peek and the record.
        if after != before || after == CircuitState::Open {
            self.publish_state_with(in_flight);
        }
    }

    fn publish_series(&self) {
        Metrics::set_worker_health(self.url(), self.is_healthy());
        Metrics::set_worker_http2(self.url(), self.http2());
        let breaker = self.circuit_breaker.load();
        breaker.publish_zero_counters();
        breaker.publish_metrics();
    }

    fn republish_state(&self) {
        self.publish_state_under(&self.runtime.load(), true, None);
    }

    fn record_outcome(&self, status_code: u16) {
        if self.is_capacity_status(status_code) {
            return;
        }
        self.record_circuit_breaker_outcome(!self.is_retryable_status(status_code));
    }

    fn is_breaker_failure(&self, status_code: u16) -> bool {
        self.is_retryable_status(status_code) && !self.is_capacity_status(status_code)
    }

    fn resilience(&self) -> &ResolvedResilience {
        &self.resilience
    }

    fn http_client(&self) -> Arc<reqwest::Client> {
        self.http_client.client()
    }

    fn http_client_handle_if_initialized(&self) -> Option<Arc<reqwest::Client>> {
        self.http_client.handle_if_initialized()
    }

    fn engine_connection_if_initialized(&self) -> Option<Arc<dyn EngineConnection>> {
        if !self.http_client.is_policy_current() {
            return None;
        }
        self.engine_connection.load_full().get().cloned()
    }

    fn engine_connector(&self) -> Option<Arc<dyn EngineConnector>> {
        self.engine_connector.clone()
    }

    fn provider_for_model(&self, model_id: &str) -> Option<&ProviderType> {
        self.metadata.provider_for_model(model_id)
    }

    fn supports_model(&self, model_id: &str) -> bool {
        let active = self.card_index.active.load();
        if !active.models.is_wildcard() {
            return card_by_name(&active.models, &active.index, model_id).is_some();
        }
        self.metadata.supports_model(model_id)
    }

    fn supports_native_realtime_model(&self, model_id: &str) -> bool {
        let Some(caps) = self.native_realtime_capabilities() else {
            return false;
        };
        if model_id == crate::UNKNOWN_MODEL_ID {
            return true;
        }
        let active = self.card_index.active.load();
        if !active.models.is_wildcard() {
            return card_by_name(&active.models, &active.index, model_id)
                .is_some_and(|card| card.id == caps.model_id);
        }
        if self.metadata.spec.models.is_wildcard() {
            caps.model_id == model_id
        } else {
            self.metadata
                .find_model(model_id)
                .is_some_and(|card| card.id == caps.model_id)
        }
    }

    fn canonical_model_id(&self, model_id: &str) -> Option<String> {
        let active = self.card_index.active.load();
        let card = if active.models.is_wildcard() {
            self.metadata.find_model(model_id)
        } else {
            card_by_name(&active.models, &active.index, model_id)
        };
        card.map(|card| card.id.clone())
    }

    fn models(&self) -> Vec<ModelCard> {
        self.with_model_cards(<[ModelCard]>::to_vec)
    }

    fn any_model(&self, pred: &mut dyn FnMut(&ModelCard) -> bool) -> bool {
        self.with_model_cards(|cards| cards.iter().any(pred))
    }

    fn known_card_provider(&self, model_id: &str) -> Option<Option<ProviderType>> {
        let active = self.card_index.active.load();
        let active_provider =
            card_by_name(&active.models, &active.index, model_id).map(|c| c.provider.clone());
        let spec_provider = self
            .metadata
            .find_model(model_id)
            .map(|c| c.provider.clone());
        match (active_provider, spec_provider) {
            (Some(a), Some(s)) => Some(a.or(s)),
            (a, s) => a.or(s),
        }
    }

    fn single_spec_provider(&self) -> Option<&ProviderType> {
        self.card_index.single_spec.as_ref()
    }

    fn context_length(&self, model_id: &str) -> Option<u32> {
        let active = self.card_index.active.load();
        if active.models.is_wildcard() {
            self.metadata
                .find_model(model_id)
                .or_else(|| self.metadata.spec.models.primary())
        } else {
            card_by_name(&active.models, &active.index, model_id)
                .or_else(|| active.models.primary())
        }
        .and_then(|c| c.context_length)
    }

    fn set_models(&self, models: Vec<ModelCard>) {
        tracing::debug!(
            "Setting {} models for worker {} via lazy discovery",
            models.len(),
            self.metadata.redacted_url
        );
        self.card_index.active.store(Arc::new(ActiveCards {
            index: index_card_names(&models),
            models: Arc::new(WorkerModels::from(models)),
        }));
    }

    async fn load_source(&self) -> Option<Arc<dyn LoadSource>> {
        if self.metadata.spec.connection_mode != ConnectionMode::Http {
            return None;
        }
        let connector = self.engine_connector.as_ref()?;
        self.load_source
            .get_or_init(|| {
                connector
                    .http_load_source(self.metadata.base_url(), self.metadata.spec.runtime_type)
            })
            .await
            .clone()
    }

    async fn engine_connection(&self) -> WorkerResult<Option<Arc<dyn EngineConnection>>> {
        match self.metadata.spec.connection_mode {
            ConnectionMode::Http => Ok(None),
            ConnectionMode::Grpc => {
                let refused = |reason: &str| WorkerError::ConnectionFailed {
                    url: self.metadata.spec.url.clone(),
                    reason: reason.to_owned(),
                };
                self.key_check.result().map_err(refused)?;
                let stale_err = || refused(STALE_POOL_TLS_POLICY);
                if !self.http_client.is_policy_current() {
                    return Err(stale_err());
                }
                let cell = self.engine_connection.load_full();
                if let Some(client) = cell.get() {
                    return Ok(Some(Arc::clone(client)));
                }
                let failed_before = self.engine_connection.failed.count();
                let client = cell
                    .get_or_try_init(|| {
                        Box::pin(async {
                            if !self.http_client.is_policy_current() {
                                return Err(stale_err());
                            }
                            let failure = |e: &str| WorkerError::ConnectionFailed {
                                url: self.metadata.spec.url.clone(),
                                reason: format!("{GRPC_CONNECT_FAILED}{e}"),
                            };
                            if let Some(e) = self.engine_connection.failed.since(failed_before) {
                                return Err(failure(&e));
                            }
                            let runtime = self.metadata.spec.runtime_type;
                            tracing::info!(
                                "Lazily initializing gRPC client ({runtime}) for worker: {}",
                                self.metadata.redacted_url
                            );
                            // DP-expanded workers carry a `{base}@{rank}` URL; connect to the base
                            let connected = match &self.engine_connector {
                                Some(connector) => {
                                    let dial = EngineDial::for_worker(self)
                                        .map_err(refused)?
                                        .with_transport_hook(Some(self.primary_transport_hook()));
                                    connector
                                        .connect_grpc_with(self.metadata.base_url(), runtime, &dial)
                                        .await
                                }
                                None => Err(NO_ENGINE_CONNECTOR.to_string()),
                            };
                            if !self.http_client.is_policy_current() {
                                return Err(stale_err());
                            }
                            match connected {
                                Ok(client) => {
                                    tracing::info!(
                                        "Successfully connected gRPC client ({runtime}) for worker: {}",
                                        self.metadata.redacted_url
                                    );
                                    Ok(client)
                                }
                                Err(e) => {
                                    tracing::error!(
                                        "Failed to connect gRPC client for worker {}: {}",
                                        self.metadata.redacted_url,
                                        e
                                    );
                                    Err(failure(&self.engine_connection.failed.record(e)))
                                }
                            }
                        })
                    })
                    .await?;
                if !self.http_client.is_policy_current() {
                    return Err(stale_err());
                }
                Ok(Some(Arc::clone(client)))
            }
            ConnectionMode::Zmq => {
                // Peek only: the background driver owns the handshake, which can outlast any
                // caller's deadline.
                let cell = self.engine_connection.load_full();
                if let Some(client) = cell.get() {
                    return Ok(Some(Arc::clone(client)));
                }
                if self.engine_connector.is_none() {
                    return Err(WorkerError::ConnectionFailed {
                        url: self.metadata.spec.url.clone(),
                        reason: NO_ENGINE_CONNECTOR.to_string(),
                    });
                }
                // A worker with its health check disabled has no probe to start the driver.
                self.spawn_zmq_connect_driver(&cell);
                Err(WorkerError::ConnectionFailed {
                    url: self.metadata.spec.url.clone(),
                    reason: "ZMQ backend handshake has not completed yet".to_string(),
                })
            }
        }
    }

    fn abort_background_tasks(&self) {
        self.superseded.store(true, Ordering::Release);
        self.liveness_retired.store(true, Ordering::Release);
        if let Some(handle) = self.zmq_connect_abort.swap(None) {
            handle.abort();
            // The bound sockets are released with the cancelled future; reset
            // the guard so any instance still sharing this state can retry.
            self.zmq_connect_started.store(false, Ordering::SeqCst);
        }
    }
}

/// Helper to convert Worker trait object to WorkerInfo struct.
///
/// Both `is_healthy` and `status` are derived from the same atomic snapshot
/// to avoid TOCTOU between the two fields. The `status` field exposes the
/// real lifecycle state (Pending/Ready/NotReady/Failed) so API consumers
/// can distinguish "starting up" from "broken" — `is_healthy` collapses
/// everything to a routability bool for backwards compatibility.
pub fn worker_to_info(worker: &Arc<dyn Worker>) -> WorkerInfo {
    let metadata = worker.metadata();
    let spec = metadata.spec.clone();
    let status = worker.status();
    let pd_pairing = matches!(spec.worker_type, WorkerType::Prefill | WorkerType::Decode)
        .then(|| metadata.pd_pairing.key());

    WorkerInfo {
        id: worker.url().to_string(),
        model_id: spec.models.primary().map(|m| m.id.clone()),
        spec,
        is_healthy: status == WorkerStatus::Ready,
        status: Some(status),
        load: worker.load(),
        http2: metadata.http2,
        pd_pairing,
        stalled: worker
            .stall_reason()
            .map(|reason| reason.as_str().to_string()),
        engine_load: None,
        job_status: None,
        operator_bootstrap_port: metadata.operator_bootstrap_port(),
    }
}

#[cfg(test)]
pub(crate) mod tests;
