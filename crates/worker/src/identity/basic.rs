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

use arc_swap::{ArcSwap, ArcSwapOption};
use async_trait::async_trait;
use tokio::{
    sync::{mpsc, watch, Notify, OnceCell},
    task::AbortHandle,
    time,
};

use super::{metadata::http_route_url, running_window::ReportedWindow};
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
            EngineConnection, EngineConnectionCache, EngineConnector, LoadSource, ZmqLink,
            NO_ENGINE_CONNECTOR,
        },
        engine_admin::{
            admin_backend_client, admin_grpc_result, admin_http_post, failed, FLUSH_HTTP_TIMEOUT,
            PROFILE_HTTP_TIMEOUT,
        },
        http_client::{LazyHttpClient, STALE_POOL_TLS_POLICY},
    },
    health::{
        circuit_breaker::{CircuitBreaker, CircuitBreakerConfig, CircuitState},
        resilience::{ResolvedResilience, StatusTables},
    },
    identity::{
        error::{WorkerError, WorkerResult},
        metadata::WorkerKeyCheck,
    },
    metrics::writers::{Metrics, WorkerHandles},
    model_card::ModelCard,
    pd::{pairing::PdPairing, prepared_input::PreparedInputCapability},
    registry::event::{WorkerConnected, WorkerSignal},
    runtime::{
        routing_state_series, AVAILABLE_CODE, BREAKER_OPEN_BIT, ROUTING_STATE_SERIES, SERIES_MASK,
        STALE_BIT,
    },
    worker::{
        EngineDial, ProviderType, WorkerInfo, WorkerLoadResponse, WorkerModels, WorkerStatus,
    },
};
pub use crate::{
    load::inflight::{GuardKept, WorkerLoadGuard, WorkerRoutingKeyLoad},
    runtime::{PdTry, RoutingState, StallReason, WorkerRuntime},
    worker::{ProfileOptions, RuntimeType, WorkerType},
};

/// Connect the ZMQ backend for this worker. All connect mechanics — address
/// derivation, socket-dir prep, EOS resolution, handshake, and the check of
/// the role each engine declared against the worker's — live behind the
/// host's connector ([`EngineConnector::connect_zmq`]); the worker layer
/// keeps the connection in its slot and maps the error.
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

/// Default bootstrap port for PD disaggregation (a bootstrap server's, and the Mooncake connector's)
pub const DEFAULT_BOOTSTRAP_PORT: u16 = 8998;

/// The Mooncake KV connector's name
pub const MOONCAKE_CONNECTOR: &str = "MooncakeConnector";

/// The NIXL KV connector's name
pub const NIXL_CONNECTOR: &str = "NixlConnector";

/// The MoRI-IO KV connector's name
pub const MORIIO_CONNECTOR: &str = "MoRIIOConnector";

/// Worker label naming a MoRI-IO engine's transfer mode, `read` or `write`.
pub const MORIIO_MODE_LABEL: &str = "moriio_mode";

/// Context window advertised for `model_id` in `models`: the matching card's
/// (aliases included), else the primary card's. Borrows only, so it is safe on
/// the per-request path.
fn context_length_from(models: &WorkerModels, model_id: &str) -> Option<u32> {
    models
        .find(model_id)
        .or_else(|| models.primary())
        .and_then(|card| card.context_length)
}

/// The labels that name a model's context window (one spelling per engine
/// family's model info), in the order the card's read
/// (`create_worker::card_from_labels`) prefers them.
pub const CONTEXT_WINDOW_LABELS: [&str; 5] = [
    "context_length",
    "max_context_length",
    "max_model_len",
    "max_total_tokens",
    "max_seq_len",
];

/// A worker's labels after a merge: `current` (the discovered labels at
/// registration, the worker's own on a label update) with `by_hand` (the
/// spec's own labels, the request's) on top. A window the operator set by
/// hand is the worker's only window of its kind: the running window
/// (`WINDOW_LABELS`) and the context window (`CONTEXT_WINDOW_LABELS`) each
/// have a spelling per engine family and a reader that prefers one spelling
/// to another, so the engine's figure under another spelling, which the
/// reader would take over the operator's, on every worker, expanded per rank
/// or not, is dropped. Registration, the admin label update, its early cap
/// check and a refresh (`refreshed_labels`) all merge through here.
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
    /// Downcast support for same-URL replace state sharing.
    fn as_any(&self) -> &dyn Any;

    /// Get the worker's URL
    fn url(&self) -> &str;
    /// The URL as a request's success path shows it (the routed-worker
    /// response header, the cache-trace header, the request-sent event): the
    /// registered URL byte for byte when it has no userinfo, query or
    /// fragment, otherwise its redacted form by the spec's own rule
    /// (`WorkerSpec::redacted_url`), which reads a rank out of the address
    /// its spec ranks alone. Computed once at construction
    /// (`WorkerMetadata::redacted_url`).
    fn redacted_url(&self) -> &str {
        &self.metadata().redacted_url
    }
    /// Get the worker's API key
    fn api_key(&self) -> Option<&String>;
    /// Get the worker's type (Regular, Prefill, or Decode)
    /// Returns a reference to avoid cloning on every access
    fn worker_type(&self) -> &WorkerType;

    /// Get the worker's connection mode (HTTP or gRPC)
    /// Returns a reference to avoid cloning on every access
    fn connection_mode(&self) -> &ConnectionMode;

    /// Get the worker's lifecycle status. A worker that returns a runtime
    /// state ([`Self::runtime_state`]) reads its status from it: the
    /// registry's health sink reads the status that stands there.
    fn status(&self) -> WorkerStatus;

    /// Get the current monotonic worker revision.
    ///
    /// Same-URL `replace()` increments the revision so stale probe outcomes
    /// can be discarded without mutating the newly installed worker object.
    fn revision(&self) -> u64 {
        0
    }

    /// Raise the revision to at least `floor`, for a worker that keeps one
    /// (nothing happens for a worker whose revision is always `0`): the
    /// registry raises a claimed mesh import's revision past the version
    /// its peers hold for the key, so the claim's publication outranks it.
    fn raise_revision_to(&self, _floor: u64) {}

    /// Epochs reported during metadata discovery, as the registration
    /// advertises them: current only while
    /// [`Self::cache_trace_epochs_valid`] holds. These are observations, not
    /// proof against an undetected restart.
    fn advertised_cache_trace_epochs(&self) -> Vec<String> {
        Vec::new()
    }

    /// Whether the advertised epochs are current: a health failure withdraws
    /// them. The epochs' one live read: a routing-evidence row keeps this
    /// bit where its pick runs and reads the advertised list when the
    /// evidence is written.
    fn cache_trace_epochs_valid(&self) -> bool {
        false
    }

    /// Set the worker's lifecycle status.
    fn set_status(&self, status: WorkerStatus);

    /// Adopt shared mutable runtime state from a previous worker object.
    ///
    /// Used by same-URL `replace()` so in-flight traffic and counters remain
    /// attached to a single shared runtime across the old and new objects.
    fn inherit_shared_state_from(&self, _other: &dyn Worker) -> bool {
        false
    }

    /// The worker's own state, for the code that owns a concern: the health
    /// probes, the liveness watch, the load collectors and the pair path read
    /// and write it here, each taking it once at the top of a pass, and a
    /// stream captures it once at its start (see `TrackedStream`) to note its
    /// progress on. It is the shared [`WorkerRuntime`] every handle of the
    /// worker reaches. `None` for a worker that keeps none: it has no probe
    /// counts, no contact or progress age and no tracked load, and the code
    /// that asks reads zero for each.
    ///
    /// A dispatch takes it here too, once at its booking. The request's place
    /// in the pile and its prompt's prefill are noted on the state the
    /// booking took (see `DispatchBooking`), and its output on the state its
    /// stream captured, each at its start and at its end, so an end lands
    /// where its start did. A worker that returns its state has its
    /// dispatches counted on it, and one that keeps none has none counted.
    ///
    /// A handle taken at a pass's top is the worker's state for the whole
    /// pass, and a stream keeps noting the state it captured, because a
    /// worker's state is not swapped once the worker can take a stream: the
    /// one swap, [`Self::inherit_shared_state_from`], runs on a replacement
    /// before the registry publishes it.
    fn runtime_state(&self) -> Option<Arc<WorkerRuntime>> {
        None
    }

    /// Check if the worker is currently healthy (status == Ready).
    ///
    /// This is a routing predicate — returns true only for `Ready` workers.
    /// A `Pending` worker is not "unhealthy", just unverified.
    fn is_healthy(&self) -> bool {
        self.status() == WorkerStatus::Ready
    }

    /// Perform an async health check on the worker.
    ///
    /// Pure probe — does not mutate worker status and keeps no count of its
    /// outcomes. The state machine lives in `WorkerManager`, which counts
    /// them on the worker's state (see [`Self::runtime_state`]) and applies
    /// transitions via `WorkerRegistry::transition_status()`.
    async fn check_health_async(&self) -> WorkerResult<()>;

    /// Get the current load (number of active requests)
    fn load(&self) -> usize;

    /// Enable bounded load-transition recording on this worker for sample-time
    /// baseline reconciliation. No-op for implementations without a timeline.
    fn enable_load_timeline(&self) {}

    /// Reconciled local in-flight count across `[start, end]`, or `None` when
    /// unknown (timeline inactive, `start` predates retained history, or local
    /// load changed across `(start, end]`). Defaults to `Some(self.load())`
    /// only when `start == end` for minimal test doubles without a timeline.
    fn load_at_window(&self, start: Instant, end: Instant) -> Option<usize> {
        (start == end).then(|| self.load())
    }

    /// Increment the load counter
    fn increment_load(&self);

    /// Increment the load counter only when the resulting value does not exceed `max`.
    ///
    /// Implementations backed by an atomic counter should override this method
    /// with a compare-and-update operation. This fallback preserves the limit
    /// for existing external implementations, but can reject usable capacity
    /// during concurrent attempts.
    fn try_increment_load(&self, max: usize) -> bool {
        self.increment_load();
        if self.load() <= max {
            true
        } else {
            self.decrement_load();
            false
        }
    }

    /// Decrement the load counter
    fn decrement_load(&self);

    /// The request-completion observer installed on this worker, if any
    /// (see [`RequestCompletionSink`]).
    fn completion_sink(&self) -> Option<Arc<dyn RequestCompletionSink>> {
        None
    }

    /// Install (or clear) the request-completion observer.
    fn set_completion_sink(&self, _sink: Option<Arc<dyn RequestCompletionSink>>) {}

    /// Claim `count` PD bootstrap rooms while the worker's claimed total
    /// stays within `window`; a refusal claims nothing.
    ///
    /// The PD admission gate reserves through this rather than comparing
    /// [`Worker::load`] to the window: a read-then-send lets two dispatches
    /// both take the last free slot, which is exactly the over-window burst
    /// the gate exists to prevent.
    ///
    /// The defaults admit unconditionally and track nothing. They exist for
    /// implementations that carry no shared runtime (the language bindings,
    /// test doubles): the gate only reaches a worker that reports a running
    /// window, and any implementation that does report one must override
    /// these three with a real claim, or the window is not enforced (and
    /// the three queue methods after them with a real order, or the wait
    /// is not first come, first served).
    fn try_admit_pd(&self, _count: usize, _window: usize) -> bool {
        true
    }

    /// Release `count` rooms claimed by [`Worker::try_admit_pd`].
    fn release_pd(&self, _count: usize) {}

    /// Rooms currently claimed on this worker.
    fn pd_admitted(&self) -> usize {
        0
    }

    /// Rooms the places waiting in this worker's admission queue need
    /// ([`Worker::pd_enqueue`]), so a selection can tell a free room from one
    /// a waiter is already in line for. The default never queues, so zero.
    fn pd_waiting_rooms(&self) -> usize {
        0
    }

    /// Try to claim `rooms` immediately when no older waiter needs as few rooms.
    ///
    /// The default runs through the queue hooks, preserving queue order, but
    /// joins and leaves the queue around the check with no shared lock; an
    /// implementation with a real queue should override this and
    /// [`Worker::pd_try_admit_or_enqueue`] to check under one lock, as
    /// `BasicWorker` does.
    #[must_use]
    fn pd_try_claim_immediate(&self, rooms: usize, window: usize) -> bool {
        let place = self.pd_enqueue(rooms);
        let claimed = self.pd_may_claim(place) && self.try_admit_pd(rooms, window);
        self.pd_dequeue(place);
        claimed
    }

    /// Claim `rooms` immediately if unblocked, or else join the queue.
    ///
    /// A returned [`PdTry::Queued`] place must go back through [`Worker::pd_dequeue`].
    /// The default runs through the queue hooks, preserving queue order. It joins
    /// the queue before it checks, with no lock held across the steps, so an arrival
    /// of the same size at the same moment can see that place and queue while a
    /// room is free. An implementation with a real queue should override this and
    /// [`Worker::pd_try_claim_immediate`] to check and join under one lock, as
    /// `BasicWorker` does.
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

    /// Take a place at the back of this worker's admission queue for a
    /// dispatch that needs `rooms`. The gate lets it claim only while no older
    /// place needs as few rooms ([`Worker::pd_may_claim`]), which is what
    /// hands a freed room to the request that has waited longest for one;
    /// the place is given back through [`Worker::pd_dequeue`] however the
    /// wait ends.
    fn pd_enqueue(&self, _rooms: usize) -> u64 {
        0
    }

    /// Whether `place` may claim: no older place still waiting needs as few
    /// rooms as it does, or fewer. The default never queues, so it always may.
    fn pd_may_claim(&self, _place: u64) -> bool {
        true
    }

    /// Give `place` back, whether its dispatch claimed, was shed, or stopped
    /// waiting early; the places behind it move up.
    fn pd_dequeue(&self, _place: u64) {}

    /// The notifier of `place`, fired when it is worth trying again: rooms
    /// were released, or a place ahead of it left. `None` (the default, or a
    /// place already given back) leaves the gate to its retry interval.
    fn pd_wake(&self, _place: u64) -> Option<Arc<Notify>> {
        None
    }

    /// Get the current routing-key load cardinality.
    fn routing_key_load(&self) -> usize;

    /// In-flight requests for one routing key on this worker.
    fn routing_key_inflight(&self, routing_key: &str) -> usize;

    /// Increment the routing-key load tracker for an active key.
    fn increment_routing_key_load(&self, routing_key: &str);

    /// Decrement the routing-key load tracker for a completed key.
    fn decrement_routing_key_load(&self, routing_key: &str);

    /// Get the number of processed requests
    fn processed_requests(&self) -> usize;

    /// Increment the processed requests counter
    fn increment_processed(&self);

    /// Get worker-specific metadata
    fn metadata(&self) -> &WorkerMetadata;

    /// The PD pairing descriptor placement compares across a prefill and a
    /// decode.
    fn pd_pairing(&self) -> &PdPairing {
        &self.metadata().pd_pairing
    }

    /// The prepared-input capability the worker carries, parsed once when
    /// the worker was built. A worker that holds none answers `None`.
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
        self.metadata().running_window
    }

    /// Keep the running window `load` states, for
    /// [`Self::max_running_requests`]. No-op for implementations that keep
    /// none.
    fn record_running_window(&self, _load: &WorkerLoadResponse) {}

    /// Told of each move a load record makes to [`Self::max_running_requests`],
    /// which no registry event says. `None` when no record can move it.
    fn running_window_moves(&self) -> Option<watch::Receiver<u16>> {
        None
    }

    /// Whether this worker can serve the Realtime API (WS/WebRTC/REST
    /// relay). Reads the `realtime` label (`"true"`) populated via
    /// discovery, worker registration, or static config. Defaults to
    /// `false` so only explicitly-marked workers receive realtime traffic.
    fn is_realtime_capable(&self) -> bool {
        self.metadata()
            .spec
            .labels
            .get("realtime")
            .is_some_and(|v| v == "true")
    }

    /// Get the current circuit breaker state for observability/debugging.
    fn circuit_breaker_state(&self) -> CircuitState;

    /// Check whether the current circuit breaker state allows execution.
    fn circuit_breaker_can_execute(&self) -> bool;

    /// Record a request outcome against the circuit breaker.
    fn record_circuit_breaker_outcome(&self, success: bool);

    /// Check if the worker is available (healthy + circuit closed/half-open +
    /// not vetoed by the absolute overload guard).
    fn is_available(&self) -> bool {
        self.is_healthy()
            && self.circuit_breaker_can_execute()
            && !self.is_overloaded()
            && self.stall_reason().is_none()
    }

    /// [`Self::is_healthy`] fused with the overload veto. For the hash policies,
    /// which route on health alone and never consult the circuit breaker;
    /// `BasicWorker` overrides it to read both under a single runtime guard.
    fn is_healthy_and_eligible(&self) -> bool {
        self.is_healthy() && !self.is_overloaded() && self.stall_reason().is_none()
    }

    /// Publish the series this worker carries while it is registered: its
    /// health, its HTTP/2 flag and its circuit breaker's state. The registry
    /// calls this where the worker enters, at a registration and at a
    /// replacement. Building a worker writes none of them, so a worker that
    /// is built and never enters leaves the series of its address as they
    /// stood.
    fn publish_series(&self) {
        Metrics::set_worker_health(self.url(), self.is_healthy());
        Metrics::set_worker_http2(self.url(), self.http2());
        Metrics::set_worker_cb_state(self.url(), self.circuit_breaker_state().as_int());
    }

    /// Publish the worker's routing state for an address whose series were
    /// dropped and come back (a registration): the current pair of state and
    /// reason is set whether or not it was the one published before.
    fn republish_state(&self) {}

    /// The handles this worker's request and engine-load records go
    /// through. A worker that holds none answers `None`, and each of its
    /// records builds its key.
    fn metric_handles(&self) -> Option<&WorkerHandles> {
        None
    }

    /// Whether the absolute overload guard currently vetoes this worker.
    ///
    /// Written through the registry, by whoever judges the worker's load:
    /// the load monitor, once per ingested load report, or a host that
    /// judges load in a store of its own and mirrors each verdict. Always
    /// `false` while overload protection is unconfigured.
    fn is_overloaded(&self) -> bool {
        false
    }

    /// Set the overload veto, returning `true` when the flag actually changed.
    ///
    /// Route writes through [`WorkerRegistry::set_worker_overloaded`](crate::registry::WorkerRegistry::set_worker_overloaded) instead of
    /// calling this directly: the per-model counters and the
    /// `smg_workers_overloaded` gauge move only on transitions.
    fn set_overloaded(&self, _overloaded: bool) -> bool {
        false
    }

    /// Why the liveness tracker vetoes this worker, if it does.
    fn stall_reason(&self) -> Option<StallReason> {
        None
    }

    /// The code of the rule by which this side refuses the certificate of
    /// the worker's engine, as things stand
    /// ([`EngineConnection::peer_refusal`]). `None` for a worker that
    /// passes, for one whose connection is under no such rules, and for
    /// one that holds no connection yet.
    ///
    /// No routing read asks it: it reads the connection, under its locks.
    /// The host that keeps such rules asks it where they change, and takes
    /// a refused worker out of service by its status
    /// ([`WorkerRegistry::transition_status`](crate::registry::WorkerRegistry::transition_status)),
    /// which routing does read. The worker's health probe dials under the
    /// rules in use, so a worker that passes again is promoted as one that
    /// came back is.
    fn peer_refusal(&self) -> Option<&'static str> {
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

    /// How long the worker has produced nothing while it still holds streams
    /// it had been producing for: `Some(age)` when at least one stream past
    /// its first token or completion is open and the last token or
    /// completion from the worker was `age` ago; `None` when no such stream
    /// is open (an idle worker, one whose streams all ended, one whose
    /// in-flight work has shown nothing yet: nothing to judge it by), or for
    /// a worker that does not track it. The signal a disaggregated request
    /// reads on its decode partner when its prefill side's silence bound
    /// passes on the parallel dispatch shape, where the prefill's first
    /// response waits for the decode side. The age is that of the last
    /// response the gateway read, not of the engine's last production: a
    /// stream whose reader stops polling (a client that stays connected and
    /// stops reading its bounded channel) keeps its open count and ages, so
    /// a decode whose only open producing streams belong to such readers
    /// can read as silent while a frozen prefill is the cause; the two
    /// conditions together are the limit of this signal.
    fn output_silence(&self) -> Option<Duration> {
        None
    }

    /// Ask the health manager to promote the worker now, on the strength of a
    /// successful contact, instead of at its next scheduled probe.
    fn signal_connected(&self) {}

    /// Close the circuit breaker: a liveness veto was cleared by a contact,
    /// so the failures that opened it belong to the outage. It reopens on
    /// fresh failures like any closed breaker. A health promotion goes
    /// through [`Self::readmit_circuit_breaker`] instead: an open breaker is
    /// put on trial, not closed.
    fn reset_circuit_breaker(&self) {}

    /// The worker's health returned: put its open circuit breaker on trial
    /// (half-open) now, as its timeout would, or forget the failure streak a
    /// still-closed breaker banked during the outage. Returns whether an
    /// open breaker went on trial; a worker without a breaker never does.
    fn readmit_circuit_breaker(&self) -> bool {
        false
    }

    /// Time since the worker last became routable; `Duration::MAX` for a
    /// worker that does not track it (never warming).
    fn admitted_age(&self) -> Duration {
        Duration::MAX
    }

    /// Blocks the worker's index has gained since its current admission, for
    /// the warm-up slice; `indexed` is what the index holds for it now. A
    /// worker that does not track admissions reports the count itself.
    fn warmup_growth(&self, indexed: usize) -> usize {
        indexed
    }

    /// Gateway clock (`liveness::now_ms`) before which a thin worker with
    /// requests in flight takes no further diverted hit (see
    /// `CacheAwarePolicy::warmup_divert`); zero for a worker that does not
    /// track it.
    fn divert_until_ms(&self) -> u64 {
        0
    }

    /// A hit was diverted to this thin worker; the next one waits until
    /// `until_ms` while it has anything in flight.
    fn note_diverted(&self, _until_ms: u64) {}

    /// How long ago a prompt dispatched to the worker was last answered with
    /// its first token (or, for a non-streaming generation, its one answer):
    /// the worker's latest first response, the evidence that it answers at
    /// all. `None` for a worker that has answered none since the gateway
    /// started, or does not track it. A handoff is not an answer (see
    /// [`Self::prefill_handed_off_ago`]).
    fn prefill_answered_ago(&self) -> Option<Duration> {
        None
    }

    /// A decode side showed a handoff of this prefill worker's: on the
    /// parallel dispatch shape, its first output, which the decode engine
    /// produces from the KV the worker handed off. Evidence for
    /// `liveness::prefill_side_reprieve` only: no prompt is released,
    /// nothing is timed, no run is answered.
    fn note_prefill_handoff(&self) {}

    /// How long ago a decode side last showed a handoff of this worker's
    /// ([`Self::note_prefill_handoff`]); `None` for a worker that has shown
    /// none since the gateway started, or does not track it.
    fn prefill_handed_off_ago(&self) -> Option<Duration> {
        None
    }

    /// One-shot routing snapshot for the per-request O(workers) selection loops:
    /// reads status, load, processed and the overload veto together so the hot
    /// path takes one `ArcSwap` guard per backing cell per worker instead of one
    /// per accessor (that guard traffic is a large share of routing CPU at
    /// scale). `BasicWorker` overrides this to share the runtime guard.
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

    /// Whether the routing state this worker published last says that no
    /// routing veto holds: the one case [`Self::routing_state`] answers
    /// without a read of the worker's facts. Every write that changes a
    /// published state moves the process's word
    /// ([`published_word`](crate::runtime::published_word)), so a caller
    /// that read the word before it asked, and reads the same value later,
    /// knows the answer still stands.
    ///
    /// `false` for a worker that publishes no routing state, the default:
    /// what such a worker says is read from its facts at every decision.
    /// A worker type that answers `true` moves the process's word at every
    /// change of this answer, behind the change: a caller keeps a `true`
    /// for as long as the word stands.
    fn published_available(&self) -> bool {
        false
    }

    /// Record the outcome of a request based on the HTTP status code.
    ///
    /// Statuses in the per-worker `capacity_status_codes` set (default: 429)
    /// record nothing at all — neither failure nor success. Any other status
    /// is a circuit-breaker failure when it appears in `retryable_status_codes`,
    /// which by default leaves 408, 500, 502, 503 and 504 tripping the breaker.
    /// 429 is in that set too, but the capacity check returns before it is read.
    /// Callers just pass the status — no need to interpret it.
    ///
    /// For transport/connection errors where no HTTP response is received,
    /// pass the status code returned to the client (e.g., 502 for a send
    /// error, 504 for a timeout).
    fn record_outcome(&self, status_code: u16) {
        // Capacity pushback (429 by default) is a routing signal, not a
        // worker fault: the request is retried elsewhere, but no
        // circuit-breaker sample is recorded in either direction — opening
        // the breaker on backpressure would amplify a load spike into
        // unavailability, and crediting a success would close a half-open
        // breaker on a request the worker refused.
        if self.resilience().is_capacity_status(status_code) {
            return;
        }
        self.record_circuit_breaker_outcome(!self.is_breaker_failure(status_code));
    }

    /// Whether `status_code` counts as a circuit-breaker failure for this
    /// worker: a status in its `retryable_status_codes` that is not capacity
    /// pushback. The per-request accounting in
    /// `routers::common::attempt_ledger` asks this before charging, so a
    /// request's retries charge a worker once.
    fn is_breaker_failure(&self, status_code: u16) -> bool {
        // Most statuses are successes, which no retryable set holds: asked
        // first, it answers them in one read.
        let resilience = self.resilience();
        resilience.is_retryable_status(status_code) && !resilience.is_capacity_status(status_code)
    }

    /// Get the resolved resilience config for this worker.
    fn resilience(&self) -> &ResolvedResilience;

    /// Get the per-worker HTTP client. A [`BasicWorker`] built with none
    /// builds its fallback client at the first ask: on a host with no root
    /// certificate that client has no root store, and reaches plaintext
    /// workers alone.
    ///
    /// # Panics
    ///
    /// A [`BasicWorker`]'s, where no fallback client builds at all
    /// ([`LazyHttpClient::client`]).
    fn http_client(&self) -> Arc<reqwest::Client>;

    /// Strong handle to the worker's HTTP client, if one was materialized.
    /// Must not force a deferred client into existence; cache-fed workers
    /// return the shared handle so a replacement worker keeps the cache
    /// entry alive.
    fn http_client_handle_if_initialized(&self) -> Option<Arc<reqwest::Client>>;

    /// Strong handle to the worker's engine connection (gRPC or ZMQ), if its
    /// lazy connect landed. Never drives the connect: a worker still
    /// connecting, or an HTTP worker, has none.
    fn engine_connection_if_initialized(&self) -> Option<Arc<dyn EngineConnection>> {
        None
    }

    /// What makes this worker's engine connection: the connector it was
    /// built with, when it holds one. A caller that needs a connection of
    /// its own to the worker's engine connects through it.
    fn engine_connector(&self) -> Option<Arc<dyn EngineConnector>> {
        None
    }

    // ── Metadata convenience delegates ──────────────────────────────
    //
    // These default impls forward to the canonical implementation on
    // [`WorkerMetadata`] so callers can write `worker.foo()` instead
    // of the longer `worker.metadata().foo()`. Adding a new metadata
    // accessor means adding it to `impl WorkerMetadata` first and
    // then forwarding it here. Implementors of `Worker` should never
    // need to override these — `BasicWorker` and the FFI workers
    // both rely on the defaults.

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

    /// Base URL used for worker-directed HTTP requests (inference dispatch,
    /// health probes, admin calls, native load and metrics scrapes, and label
    /// refresh).
    ///
    /// Defaults to [`Self::base_url`]; overridden when a pinned TLS client
    /// dials an IP-hosted backend using its `BackendTLSPolicy` SNI origin so
    /// the TLS ClientHello carries wire SNI while [`Self::base_url`] retains
    /// the canonical Pod-IP identity.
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

    /// The KV transfer engine id the worker's engine currently reports: the
    /// spec's, unless a recovery re-read it (see
    /// [`Self::refresh_kv_engine_id`]). A PD handoff must be minted for the
    /// engine process that is there now, not the one discovered at
    /// registration (#2491).
    fn kv_engine_id(&self) -> Option<String> {
        self.metadata().spec.kv_engine_id.clone()
    }

    /// Replace the engine id after a re-read. Returns `true` when it changed.
    fn refresh_kv_engine_id(&self, _kv_engine_id: Option<String>) -> bool {
        false
    }

    /// Whether the engine id in force has been confirmed by the engine since
    /// the worker last recovered. `false` after a re-read that failed,
    /// expired or returned no id, so the next probe tries again instead of
    /// the worker serving with a possibly stale id until its next outage.
    fn kv_engine_id_confirmed(&self) -> bool {
        true
    }

    /// Record the outcome of a re-read (see [`Self::kv_engine_id_confirmed`]).
    fn set_kv_engine_id_confirmed(&self, _confirmed: bool) {}

    /// Transform a request for DP-aware routing.
    ///
    /// When the worker has a `dp_rank`, injects `data_parallel_rank`
    /// into the request body. Otherwise returns the request unchanged.
    ///
    /// Any override that edits the body must also override
    /// [`Worker::mutates_request`] to return `true`.
    fn prepare_request(&self, req: serde_json::Value) -> WorkerResult<serde_json::Value> {
        self.metadata().prepare_request(req)
    }

    /// Whether [`Worker::prepare_request`] rewrites the body. The HTTP proxy
    /// path skips the `serde_json::Value` round-trip when this is `false`.
    fn mutates_request(&self) -> bool {
        self.metadata().mutates_request()
    }

    /// Whether [`Worker::prepare_request`] is the built-in edit, the
    /// `data_parallel_rank` insert for a DP-aware worker, and nothing else.
    /// The HTTP proxy path then applies that edit on raw JSON slices instead
    /// of round-tripping the body through `serde_json::Value`. An
    /// implementation with its own `prepare_request` keeps the default,
    /// `false`, so its edits and errors still run.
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
    /// `None` means native/passthrough.
    fn default_provider(&self) -> Option<&ProviderType> {
        self.metadata().default_provider()
    }

    /// Get the provider for a specific model. Priority:
    /// `ModelCard.provider` > `worker.default_provider()`.
    fn provider_for_model(&self, model_id: &str) -> Option<&ProviderType> {
        self.metadata().provider_for_model(model_id)
    }

    /// Recorded provider for `model_id`: `None` if no card names it, `Some(None)` if a card
    /// has no provider, or `Some(Some(p))`. Default reads the first matching spec card only;
    /// `BasicWorker` checks active then spec cards in O(1) (override if overriding `set_models`).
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
    ///
    /// `BasicWorker` overrides this to consult its lazy-discovered
    /// `models_override`; the default delegates to the underlying
    /// [`WorkerMetadata::supports_model`].
    fn supports_model(&self, model_id: &str) -> bool {
        self.metadata().supports_model(model_id)
    }

    /// Get all models this worker can serve.
    fn models(&self) -> Vec<ModelCard> {
        self.metadata().spec.models.all().to_vec()
    }

    /// Whether any model card of this worker satisfies `pred`: the same
    /// cards [`Self::models`] returns, read in place. For a check on the
    /// request path, which [`Self::models`] would answer by cloning every
    /// card.
    fn any_model(&self, pred: &mut dyn FnMut(&ModelCard) -> bool) -> bool {
        self.metadata().spec.models.all().iter().any(pred)
    }

    /// Context window (in tokens) this worker advertises for `model_id`, from
    /// the matching model card (falling back to the primary card). `None`
    /// when the worker never advertised one; callers then leave the length
    /// check to the engine.
    ///
    /// `BasicWorker` overrides this to consult its lazy-discovered
    /// `models_override`, as `supports_model` does.
    fn context_length(&self, model_id: &str) -> Option<u32> {
        context_length_from(&self.metadata().spec.models, model_id)
    }

    /// Set models for this worker (for lazy discovery).
    /// Default implementation does nothing - only BasicWorker supports this.
    ///
    /// A worker in a registry takes new cards through the registry's
    /// `refresh_models`: a snapshot keeps figures read from the cards, and
    /// the refresh publishes the snapshots again.
    fn set_models(&self, _models: Vec<ModelCard>) {
        // Default: no-op. BasicWorker overrides this.
    }

    /// Get or create this worker's engine connection
    /// Returns None for HTTP workers, Some(connection) for gRPC and ZMQ workers
    async fn engine_connection(&self) -> WorkerResult<Option<Arc<dyn EngineConnection>>>;

    /// The host's load source of this worker, where it is an HTTP worker
    /// whose connector keeps one ([`EngineConnector::http_load_source`]):
    /// asked at the first call and kept once the connector has answered.
    /// `None` for every other worker, which the load monitor polls over its
    /// own wire.
    async fn load_source(&self) -> Option<Arc<dyn LoadSource>> {
        None
    }

    /// Release background work owned by this worker instance.
    ///
    /// Called by the registry when the worker leaves it (removal) or is
    /// superseded by a replacement. `BasicWorker` aborts the detached ZMQ
    /// handshake driver: it holds the handshake and data-plane socket binds
    /// until it lands, so an orphaned driver would keep them for up to the
    /// connect timeout and collide with a same-URL re-registration. It also
    /// stops asserting the shared state code, which a replacement reads: a
    /// fact the retired instance still writes marks the code stale instead.
    fn abort_background_tasks(&self) {}

    // ── Admin operations ────────────────────────────────────────────
    //
    // Dual-path dispatch on connection mode, mirroring
    // `check_health_async`: HTTP workers receive a POST to the engine's
    // native admin endpoint, gRPC workers receive the corresponding RPC.
    // Backends without the RPC surface the dispatcher's `Unimplemented`
    // status as an `OperationFailed` error.

    /// Flush the KV cache on this worker's backend.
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

    /// Start a profiling run on this worker's backend.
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

    /// Stop the in-flight profiling run on this worker's backend and
    /// export traces.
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

/// A worker's HTTP client for an ask that can answer a failure: the client,
/// or why the host built none for the worker. It is the slot's own ask
/// (`LazyHttpClient::try_client`, whose doc says who takes which) for a
/// worker behind its trait, where [`Worker::http_client`] panics.
///
/// A [`BasicWorker`]'s slot costs at most two type tests to find.
/// Any other implementation is asked by the trait, as before. One that
/// forwards its accessor to a [`BasicWorker`] whose slot built no client
/// still panics there.
pub fn try_http_client<W: Worker + ?Sized>(worker: &W) -> Result<Arc<reqwest::Client>, &str> {
    match basic_worker(worker) {
        Some(basic) => basic.http_client.try_client(),
        None => Ok(worker.http_client()),
    }
}

/// Whether `worker`'s attached `InferencePool` TLS policy guard (if any) still
/// matches the active policy in [`PoolBackendTlsRegistry`](crate::connection::backend_tls::PoolBackendTlsRegistry).
pub fn is_tls_policy_current<W: Worker + ?Sized>(worker: &W) -> bool {
    basic_worker(worker).is_none_or(|basic| basic.http_client.is_policy_current())
}

/// Return a clone of `worker`'s attached live `InferencePool` TLS policy guard,
/// if any.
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
            dial.check_grpc(worker.url())?;
            dial.check_grpc(worker.base_url())?;
            Ok(dial)
        };
        match basic {
            Some(basic) => basic.grpc_dial.get_or_init(prepare).clone(),
            None => prepare(),
        }
    }
}

/// The client of an HTTP worker's admin post, or the post's failure where
/// the host built no client for the worker.
fn admin_http_client<W: Worker + ?Sized>(
    worker: &W,
    operation: &str,
) -> WorkerResult<Arc<reqwest::Client>> {
    try_http_client(worker).map_err(|cause| failed(worker.url(), operation, cause.to_string()))
}

/// Extension trait for model_gateway-specific ConnectionMode methods.
pub trait ConnectionModeExt {
    fn as_metric_label(&self) -> &'static str;
}

impl ConnectionModeExt for ConnectionMode {
    fn as_metric_label(&self) -> &'static str {
        self.as_str()
    }
}

/// Extension trait for model_gateway-specific WorkerType methods.
pub trait WorkerTypeExt {
    fn as_metric_label(&self) -> &'static str;
}

impl WorkerTypeExt for WorkerType {
    fn as_metric_label(&self) -> &'static str {
        self.as_str()
    }
}

/// Observer of request completions on a worker. The request's load guard
/// notifies it when it drops, which is the one point every path that holds
/// worker load (HTTP, gRPC, both PD sides, admitted prefill) passes through on
/// success, error and client disconnect alike. The policy registry installs
/// one on each worker it learns about, so policies that book state at
/// dispatch (reservations, bookings) see the request end.
pub trait RequestCompletionSink: Send + Sync + fmt::Debug {
    fn request_completed(&self, worker: &dyn Worker);
}

/// How registration uses the topology of a ZMQ connection. A discovered
/// rank remembers its original registration so a removal already queued
/// against that registration can still select it.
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

/// Precomputed spec and active card-provider indexes kept in step with `models_override`.
pub(crate) struct CardProviders {
    spec: HashMap<String, Option<ProviderType>>,
    active: ArcSwap<HashMap<String, Option<ProviderType>>>,
    single_spec: Option<ProviderType>,
}

impl CardProviders {
    pub(crate) fn from_spec(cards: &[ModelCard]) -> Self {
        Self {
            spec: index_card_providers(cards),
            active: ArcSwap::from_pointee(HashMap::new()),
            single_spec: shared_card_provider(cards).cloned(),
        }
    }
}

fn index_card_providers(cards: &[ModelCard]) -> HashMap<String, Option<ProviderType>> {
    let mut out: HashMap<String, Option<ProviderType>> = HashMap::with_capacity(cards.len());
    for card in cards {
        for name in std::iter::once(&card.id).chain(&card.aliases) {
            let slot = out.entry(name.clone()).or_default();
            if slot.is_none() {
                slot.clone_from(&card.provider);
            }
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

/// Basic worker implementation
pub struct BasicWorker {
    pub(crate) grpc_dial: OnceLock<Result<EngineDial, &'static str>>,
    pub(crate) key_check: WorkerKeyCheck,
    pub(crate) zmq_rank_discovery: ZmqRankDiscovery,
    pub metadata: WorkerMetadata,
    /// The prepared-input capability among the worker's labels, parsed once
    /// by the builder beside the pairing descriptor; `Worker::prepared_input`
    /// reads it, so nothing on a request path parses the label. Labels
    /// written into a built worker in place are not read again.
    pub(crate) prepared_input: Option<Arc<PreparedInputCapability>>,
    pub runtime: ArcSwap<WorkerRuntime>,
    pub circuit_breaker: ArcSwap<CircuitBreaker>,
    /// Lazily initialized engine connection (gRPC or ZMQ) for local workers.
    /// Compatible replacements share the slot in [`EngineConnectionCache`].
    /// Its current cell deduplicates handshakes; a ZMQ probe on either
    /// worker can evict that cell when the connection dies.
    pub engine_connection: Arc<EngineConnectionCache>,
    /// What makes the engine connection: the host's connector, as the
    /// builder resolved it. Without one a gRPC or ZMQ connect is refused.
    pub engine_connector: Option<Arc<dyn EngineConnector>>,
    /// The host's load source of an HTTP worker, as its connector answered
    /// at the worker's first load poll: kept once the connector answers,
    /// `None` inside where the connector keeps none. Clones share the slot.
    pub load_source: Arc<OnceCell<Option<Arc<dyn LoadSource>>>>,
    /// Guards the one-shot background ZMQ handshake driver so the health probe
    /// never cancels a long (model-load) handshake. Clears at completion to
    /// allow a retry. Unused for HTTP/gRPC.
    pub zmq_connect_started: Arc<AtomicBool>,
    /// Abort handle for that driver, so removing or replacing the worker
    /// releases the sockets the in-flight handshake has bound instead of
    /// leaving them held until it times out. `None` until a driver is spawned.
    pub zmq_connect_abort: Arc<ArcSwapOption<AbortHandle>>,
    /// Set when the registry retires this instance (a removal, or a same-URL
    /// replacement that took over the shared runtime). A retired instance
    /// asserts no shared state code: the replacement's routing reads answer
    /// from that code, and a replacement built with another breaker config
    /// keeps a breaker of its own. A fact the retired instance still writes
    /// (a trip of a shared breaker behind a request in flight, a stall) marks
    /// the code stale, and the replacement's next read publishes it again.
    pub superseded: AtomicBool,
    /// The running window this worker's newest complete load record states.
    pub(crate) reported_window: ReportedWindow,
    /// The registry's signal sender ([`WorkerSignal`]). It wakes the
    /// manager the instant the ZMQ handshake completes or a demoted worker
    /// is heard from again, and it says each move of the liveness veto. Set
    /// for a worker built for a registry; `None` elsewhere (tests), where
    /// promotion stays poll-driven and no sink is told of the veto.
    pub connect_signal_tx: Option<mpsc::UnboundedSender<WorkerSignal>>,
    /// Runtime-mutable models override (for lazy discovery).
    /// When not `Wildcard`, overrides metadata.models for routing decisions.
    /// Lock-free reads (`supports_model`); update via `set_models` so `card_providers` stays in sync.
    pub models_override: Arc<ArcSwap<WorkerModels>>,
    /// O(1) provider index for spec and active cards; updated alongside `models_override` by `set_models`.
    pub(crate) card_providers: Arc<CardProviders>,
    /// The KV transfer engine id in force, seeded from the spec and replaced
    /// when a recovered engine reports a new one (see
    /// [`Worker::refresh_kv_engine_id`]). A metadata update shares this state
    /// with the old worker. A fresh discovery starts from its own spec.
    pub kv_engine_id: Arc<ArcSwapOption<String>>,
    /// Set while a recovery re-read of the engine id has not succeeded yet
    /// (see [`Worker::kv_engine_id_confirmed`]).
    pub kv_engine_id_unconfirmed: Arc<AtomicBool>,
    /// Worker-directed HTTP client, shared across same-config workers, built
    /// on first use (see [`LazyHttpClient`]).
    pub http_client: Arc<LazyHttpClient>,
    /// Transient HTTP dial base URL (for example an SNI origin
    /// `https://<sni>:<port>` paired with a Pod-IP-pinned TLS client). Never
    /// serialized and distinct from canonical [`Worker::base_url`] identity.
    pub http_request_base_url: Option<String>,
    /// Resolved resilience config (retry + circuit breaker settings).
    /// The breaker accounting reads its two status sets as they stand at the
    /// build.
    pub resilience: ResolvedResilience,
    /// The status sets of `resilience` as bit tables, made with them.
    pub(crate) status_tables: StatusTables,
    /// Request-completion observer, installed by the policy registry; shared
    /// by clones so a DP-rank view reports to the same sink.
    pub completion_sink: Arc<std::sync::RwLock<Option<Arc<dyn RequestCompletionSink>>>>,
    /// The handles of the series this worker writes for its requests and
    /// its engine load; shared by clones, which write the same series.
    pub metric_handles: Arc<WorkerHandles>,
}

impl Clone for BasicWorker {
    fn clone(&self) -> Self {
        Self {
            grpc_dial: self.grpc_dial.clone(),
            key_check: self.key_check.clone(),
            metadata: self.metadata.clone(),
            zmq_rank_discovery: self.zmq_rank_discovery.clone(),
            prepared_input: self.prepared_input.clone(),
            completion_sink: Arc::clone(&self.completion_sink),
            metric_handles: Arc::clone(&self.metric_handles),
            runtime: ArcSwap::from(self.runtime.load_full()),
            circuit_breaker: ArcSwap::from(self.circuit_breaker.load_full()),
            engine_connection: Arc::clone(&self.engine_connection),
            engine_connector: self.engine_connector.clone(),
            load_source: Arc::clone(&self.load_source),
            zmq_connect_started: Arc::clone(&self.zmq_connect_started),
            zmq_connect_abort: Arc::clone(&self.zmq_connect_abort),
            connect_signal_tx: self.connect_signal_tx.clone(),
            models_override: Arc::clone(&self.models_override),
            card_providers: Arc::clone(&self.card_providers),
            kv_engine_id: Arc::new(ArcSwapOption::new(self.kv_engine_id.load_full())),
            kv_engine_id_unconfirmed: Arc::new(AtomicBool::new(
                self.kv_engine_id_unconfirmed.load(Ordering::Relaxed),
            )),
            superseded: AtomicBool::new(self.superseded.load(Ordering::Relaxed)),
            reported_window: self.reported_window.clone(),
            http_client: Arc::clone(&self.http_client),
            http_request_base_url: self.http_request_base_url.clone(),
            resilience: self.resilience.clone(),
            status_tables: self.status_tables.clone(),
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
    /// Keep the live KV state across a metadata update.
    pub fn share_kv_engine_state(&mut self, previous: &BasicWorker) {
        self.kv_engine_id = Arc::clone(&previous.kv_engine_id);
        self.kv_engine_id_unconfirmed = Arc::clone(&previous.kv_engine_id_unconfirmed);
    }

    /// The circuit breaker configuration this worker runs with: the gateway
    /// defaults plus its own overrides, as resolved at registration.
    pub fn circuit_breaker_config(&self) -> CircuitBreakerConfig {
        self.circuit_breaker.load().config().clone()
    }

    /// Writes the running-request gauge. A writer that read the count before
    /// another's change can store after that change's own store, so each
    /// reads the count again and stores until the one it stored is the count.
    /// The fence keeps the store from settling after that read, which would
    /// let a change made between the two store its own count first.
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

    /// Whether `status` is in the retryable set of the settings, asked of
    /// its bit table.
    fn is_retryable_status(&self, status: u16) -> bool {
        self.status_tables
            .is_retryable(status)
            .unwrap_or_else(|| self.resilience.is_retryable_status(status))
    }

    /// Whether `status` is in the capacity set of the settings, asked of its
    /// bit table.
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

    /// Start the one-shot background ZMQ handshake driver for `cell` unless one
    /// is already in flight.
    ///
    /// The handshake is never driven inline: it can take as long as a model
    /// load, so any caller awaiting it (request pipeline, load monitor, health
    /// probe) would block far past its own deadline. Callers peek the cell and
    /// report unavailable until the driver lands.
    ///
    /// A worker built without a connector has no handshake to drive, and
    /// none starts: with no connection in its slot its acquisition refuses,
    /// and its health check answers the same refusal. A connection the
    /// builder was handed is served by both.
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
        // Capture the readiness signal and the revision at hand-off. The
        // manager only promotes if this revision still matches, so a
        // same-URL replacement racing the handshake is discarded.
        let signal_tx = self.connect_signal_tx.clone();
        let revision = self.revision();
        #[expect(
            clippy::disallowed_methods,
            reason = "detached one-shot handshake driver; the OnceCell dedupes with the request path and the guard clears when the handshake completes"
        )]
        // Detached: only the AbortHandle is kept, so the task keeps running
        // until it completes or the worker leaves the registry.
        let handle = tokio::spawn(async move {
            match cell
                .get_or_try_init(|| connect_zmq_backend(connector, link))
                .await
            {
                Ok(_) => {
                    // Only an in-flight handshake needs this guard. A probe
                    // holding another worker can evict the shared connection.
                    started.store(false, Ordering::SeqCst);
                    // Handshake landed: wake the manager to promote now
                    // rather than on the next poll. A dropped signal (no
                    // manager, or receiver gone) is harmless — polling
                    // still promotes on the first passing probe.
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

    /// Whether the breaker permits execution. A breaker that moves from open
    /// to half-open on this read (its timeout) moves the worker's routing
    /// state with it, and the breaker has no view of that state: the series
    /// is published here whenever the published code carries `BREAKER_OPEN_BIT`.
    fn breaker_allows(&self, rt: &WorkerRuntime) -> bool {
        let allows = self.circuit_breaker.load().can_execute();
        if allows && rt.published_state() & BREAKER_OPEN_BIT != 0 {
            self.publish_state_under(rt, false);
        }
        allows
    }

    /// [`Self::publish_state`] under the runtime guard the caller holds:
    /// the pair the facts give now is set to 1 and the pair published before
    /// it to 0, when they differ; with `forget_previous` (a registration,
    /// whose address's series were dropped) the pair is set whether or not
    /// it was the one published before. One publish at a time, from the
    /// facts to the last write: every fact is stored before its publish is
    /// called, so the last publish in lock order reads every fact that
    /// moved, and the series end on the pair the facts give. The breaker is
    /// read as stored: its timeout's move belongs to the routing decision's
    /// read ([`Self::breaker_allows`]), which publishes it. An instance the
    /// registry retired asserts no pair: its replacement may keep a breaker
    /// of its own, or share this one, so the fact that moved is real. It
    /// marks the code stale under the same lock, and the replacement's next
    /// routing read publishes from the facts, after or before this whole
    /// publish, never inside it.
    fn publish_state_under(&self, rt: &WorkerRuntime, forget_previous: bool) {
        let _publish = rt.publish_lock();
        if self.superseded.load(Ordering::Acquire) {
            rt.mark_published_stale();
            return;
        }
        if forget_previous {
            rt.swap_published_state(0);
        }
        let circuit_open = self.circuit_breaker.load().peek_state() == CircuitState::Open;
        let index = routing_state_series(
            rt.status(),
            rt.is_overloaded(),
            rt.stall_reason(),
            circuit_open,
        );
        let series = index as u8 + 1;
        let code = series | (u8::from(circuit_open) * BREAKER_OPEN_BIT);
        let previous = rt.swap_published_state(code) & SERIES_MASK;
        if previous == series {
            return;
        }
        let (state, reason) = ROUTING_STATE_SERIES[index];
        Metrics::set_worker_state(self.url(), state, reason, true);
        if let Some(left) = (previous as usize).checked_sub(1) {
            let (state, reason) = ROUTING_STATE_SERIES[left];
            Metrics::set_worker_state(self.url(), state, reason, false);
        }
    }

    /// The adoption writes no health and no breaker series: the registry has
    /// the replacement publish its own once it has entered
    /// ([`Worker::publish_series`]). The routing state moves here, from the
    /// pair the replaced instance published.
    fn install_shared_state_from_basic(&self, other: &BasicWorker) {
        let shared_runtime = other.shared_runtime();
        shared_runtime.bump_revision();
        self.runtime.store(shared_runtime);

        let existing_cb = self.circuit_breaker.load();
        let other_cb = other.circuit_breaker.load_full();
        if other_cb.config() == existing_cb.config() {
            self.circuit_breaker.store(other_cb);
        }
        self.publish_state();

        self.adopt_backend_client_from(other);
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
    /// retains its key and live policy, which can belong to another registry.
    ///
    /// `zmq_connect_started` is deliberately left cleared rather than copied:
    /// the shared cell already dedupes a handshake in flight, and a cleared
    /// guard lets the replacement retry (and signal under its own revision) if
    /// that handshake fails.
    ///
    /// A gRPC connection is bound to the models of the worker that dialled
    /// it ([`Self::bound_model_names`]). A replacement that serves other
    /// models dials its own, which is bound to its own.
    fn adopt_backend_client_from(&self, other: &BasicWorker) {
        if self.key_check.result().is_err()
            || self.metadata.spec.connection_mode != other.metadata.spec.connection_mode
            || self.metadata.spec.runtime_type != other.metadata.spec.runtime_type
            || self.metadata.base_url() != other.metadata.base_url()
            || (self.metadata.spec.connection_mode == ConnectionMode::Grpc
                && (self.api_key() != other.api_key()
                    || self.http_client_policy_guard().is_some()
                    || other.http_client_policy_guard().is_some()))
            || self.engine_connection.load_full().get().is_some()
            || (self.metadata.spec.connection_mode == ConnectionMode::Grpc
                && self.bound_model_names() != other.bound_model_names())
        {
            return;
        }
        self.engine_connection.adopt(&other.engine_connection);
    }

    /// The names a gRPC connection of this worker is bound to
    /// ([`WorkerSpec::model_names`]).
    fn bound_model_names(&self) -> Vec<&str> {
        self.metadata.spec.model_names().collect()
    }
}

impl BasicWorker {
    /// Rank workers still to be registered once an opted-in endpoint has
    /// connected. A single engine keeps its original address.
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

    /// The model cards this worker answers for, read in place: the lazily
    /// discovered list when one was set, the metadata's cards otherwise. The
    /// one place that chooses, so `models` and `any_model` cannot drift
    /// apart.
    fn with_model_cards<R>(&self, read: impl FnOnce(&[ModelCard]) -> R) -> R {
        let overridden = self.models_override.load();
        if overridden.is_wildcard() {
            read(self.metadata.spec.models.all())
        } else {
            read(overridden.all())
        }
    }

    /// Publish the worker's routing state as the `smg_worker_state` series:
    /// 1 on the state and reason the routing decision reads now, 0 on the
    /// pair it left; nothing when the pair did not move. Called where a fact
    /// of the decision moves (the status, the overload veto, the liveness
    /// veto, the circuit breaker).
    fn publish_state(&self) {
        self.publish_state_under(&self.runtime.load(), false);
    }

    /// [`Worker::record_circuit_breaker_outcome`] for a caller whose word
    /// must move no circuit that is open or on trial: the outcome is
    /// recorded where the circuit stands closed, and nowhere else
    /// ([`CircuitBreaker::record_outcome_while_closed`]). Returns whether it
    /// was recorded.
    ///
    /// `breaker` is the one its caller loaded from
    /// [`Self::circuit_breaker`], and the record goes on that one: what the
    /// caller read of it and what it records are of one breaker. A
    /// replacement stands with a breaker of its own until it takes its
    /// predecessor's over, and a record on the one that goes is let go with
    /// it.
    ///
    /// A record that leaves the circuit open publishes the routing state,
    /// as the worker's own record does. Any other publishes nothing, so
    /// the steady path takes no lock.
    pub fn record_outcome_while_closed(&self, breaker: &CircuitBreaker, success: bool) -> bool {
        let recorded = breaker.record_outcome_while_closed(success);
        // This call's trip, or another thread's across it: the publish
        // returns early where the series says circuit_open already.
        if recorded && breaker.peek_state() == CircuitState::Open {
            self.publish_state();
        }
        recorded
    }

    /// Say to the manager's loop that the liveness veto moved
    /// ([`WorkerSignal::LivenessMoved`]), where the worker holds its
    /// registry's signal sender. The running state is marked at the send,
    /// and the loop takes the mark before it tells the health sink. So at
    /// most one such signal of a worker waits in the channel, however often
    /// the veto moves and whether or not a loop reads.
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
        let maybe = self.engine_connection().await?;
        let Some(backend_client) = maybe else {
            tracing::error!(
                "Worker {} is not a gRPC worker but connection mode is gRPC",
                self.metadata.redacted_url
            );
            return Ok(false);
        };

        match time::timeout(timeout, backend_client.health_check()).await {
            Ok(Ok(healthy)) => {
                tracing::debug!(
                    "gRPC health OK for {}: healthy={}",
                    self.metadata.redacted_url,
                    healthy
                );
                Ok(healthy)
            }
            Ok(Err(err)) => {
                tracing::warn!(
                    "gRPC health RPC error for {}: {err:?}",
                    self.metadata.redacted_url
                );
                Ok(false)
            }
            Err(_) => {
                tracing::warn!("gRPC health timed out for {}", self.metadata.redacted_url);
                Ok(false)
            }
        }
    }

    /// Liveness check for a ZMQ worker. Unlike gRPC there is no health RPC on
    /// the raw wire: liveness is local (handshake completed and the engine has
    /// not signalled `ENGINE_CORE_DEAD`).
    ///
    /// # Panics
    ///
    /// Outside a Tokio runtime, where it starts the connect driver.
    pub fn zmq_health_check(&self) -> bool {
        // Never drive (or cancel) the handshake from the probe: model load can
        // take far longer than the health timeout, and cancelling it mid-flight
        // would rebind the sockets on every probe and never connect. Peek the
        // cached client instead — if it isn't there yet, kick the handshake off
        // once in the background and report not-ready until it lands. Thereafter
        // liveness is local (the connector marks the client closed on
        // ENGINE_CORE_DEAD or a transport failure); there is no health RPC on
        // the raw ZMQ wire.
        let cell = self.engine_connection.load_full();
        if let Some(backend_client) = cell.get() {
            if backend_client.is_alive() {
                return true;
            }
            // The engine behind this client died, and a ZMQ client cannot
            // reconnect in place (liveness is latched). Evict the dead client
            // and reset the handshake guard so the next probe re-runs
            // connect_zmq_backend, rebinding the sockets for a replacement
            // engine to dial into. Eviction cannot race an in-flight connect:
            // a cell only becomes non-empty once its connect finished, and
            // compare_and_swap keeps a lagging probe from clobbering a fresh
            // cell another probe already swapped in.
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

    /// Live `InferencePool` TLS policy guard attached to this worker's HTTP
    /// client, if any.
    pub fn http_client_policy_guard(&self) -> Option<&PoolTlsPolicyGuard> {
        self.http_client.policy_guard()
    }

    async fn http_health_check(&self) -> WorkerResult<bool> {
        let timeout = Duration::from_secs(self.metadata.health_config.timeout_secs);

        let health_url = self.endpoint_url(&self.metadata.health_endpoint);

        // A host that built no client for the worker cannot ask it: the
        // probe fails with why, as the check does for a worker with no
        // connector, and its loop goes on to the next worker.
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
    /// [`BasicWorker`] keeps the trait's default `prepare_request`, so the
    /// HTTP proxy path may apply the DP-rank edit on raw slices.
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
        self.runtime.load().set_status(status);
        Metrics::set_worker_health(self.url(), status == WorkerStatus::Ready);
        self.publish_state();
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
                // With no connection in the slot and no connector, no
                // handshake will ever complete: the check says why, as the
                // acquisition does, where a bare not-ready names no cause. A
                // connection the builder was handed is served as it stands.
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

    fn max_running_requests(&self) -> Option<u16> {
        self.metadata
            .running_window
            .or_else(|| self.reported_window.get())
    }

    fn record_running_window(&self, load: &WorkerLoadResponse) {
        self.reported_window.record(load);
    }

    fn running_window_moves(&self) -> Option<watch::Receiver<u16>> {
        let labelled = self.metadata.running_window.is_some();
        (!labelled).then(|| self.reported_window.moves())
    }

    fn load_at_window(&self, start: Instant, end: Instant) -> Option<usize> {
        self.runtime.load().load_at_window(start, end)
    }

    fn increment_load(&self) {
        let runtime = self.runtime.load();
        runtime.increment_load();
        self.update_running_requests_metrics(&runtime);
    }

    fn try_increment_load(&self, max: usize) -> bool {
        let runtime = self.runtime.load();
        let incremented = runtime.try_increment_load(max);
        if incremented {
            self.update_running_requests_metrics(&runtime);
        }
        incremented
    }

    fn decrement_load(&self) {
        let runtime = self.runtime.load();
        if !runtime.try_decrement_load() {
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
        self.circuit_breaker.load().state()
    }

    fn circuit_breaker_can_execute(&self) -> bool {
        self.breaker_allows(&self.runtime.load())
    }

    fn is_overloaded(&self) -> bool {
        self.runtime.load().is_overloaded()
    }

    fn set_overloaded(&self, overloaded: bool) -> bool {
        let changed = self.runtime.load().set_overloaded(overloaded);
        if changed {
            self.publish_state();
        }
        changed
    }

    fn stall_reason(&self) -> Option<StallReason> {
        self.runtime.load().stall_reason()
    }

    fn peer_refusal(&self) -> Option<&'static str> {
        self.engine_connection
            .load_full()
            .get()
            .and_then(|connection| connection.peer_refusal())
    }

    fn set_stall(&self, reason: Option<StallReason>) -> bool {
        let changed = self.runtime.load().set_stall(reason);
        if changed {
            self.publish_state();
            self.signal_liveness();
        }
        changed
    }

    fn runtime_state(&self) -> Option<Arc<WorkerRuntime>> {
        Some(self.runtime.load_full())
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
        self.circuit_breaker.load().reset();
        self.publish_state();
    }

    fn readmit_circuit_breaker(&self) -> bool {
        let breaker = self.circuit_breaker.load();
        if breaker.try_half_open() {
            self.publish_state();
            return true;
        }
        breaker.clear_failure_streak();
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
        self.runtime.load().prefill_answered_ago()
    }

    fn note_prefill_handoff(&self) {
        self.runtime.load().note_prefill_handoff();
    }

    fn prefill_handed_off_ago(&self) -> Option<Duration> {
        self.runtime.load().prefill_handed_off_ago()
    }

    fn output_silence(&self) -> Option<Duration> {
        self.runtime.load().output_silence()
    }

    fn is_available(&self) -> bool {
        // The published code answers `available` under the runtime guard
        // alone (see `routing_state`); any other code reads the vetoes, which
        // ride that guard, and the breaker under its own.
        let rt = self.runtime.load();
        let code = rt.published_state();
        if code == AVAILABLE_CODE {
            return true;
        }
        if code & STALE_BIT != 0 {
            self.publish_state_under(&rt, false);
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
        // One runtime guard covers status + load + processed + the overload veto
        // (all live in `self.runtime`); the circuit breaker is a separate
        // ArcSwap, so it needs its own guard.
        let rt = self.runtime.load();
        // The published `smg_worker_state` code summarises the four vetoes as
        // of the last publish, and every writer of a veto publishes: a status
        // change, an overload or liveness edge, a breaker move (the timeout's
        // move to half-open is published by the read that makes it, below).
        // `available` says none holds, so the common case answers from the
        // code and never takes the breaker's guard. Any other code (a veto
        // in force, or no publish yet) reads the facts; a code a retired
        // instance marked stale is published again first, from these facts.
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
            self.publish_state_under(&rt, false);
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
        let breaker = self.circuit_breaker.load();
        // The state as stored, before and after: the timeout's move from
        // open to half-open belongs to the routing decision's read, as
        // before this series existed, not to a record that happens to land
        // after the timeout.
        let before = breaker.peek_state();
        breaker.record_outcome(success);
        let after = breaker.peek_state();
        // A trip or a close moved the routing state. A record that finds the
        // breaker open publishes as well: its request was in flight across
        // the trip, and a selection's read may have moved the breaker to
        // half-open, and the series to available, between the peek and the
        // record (open, half-open, open reads as no move); the publish
        // returns early under the lock when the series already says
        // circuit_open. A record that left a closed or half-open breaker
        // where it was publishes nothing, so the steady path takes no lock.
        if after != before || after == CircuitState::Open {
            self.publish_state();
        }
    }

    /// The breaker publishes itself, under the lock that orders its gauge
    /// writes: a transition that races the entry cannot leave the gauge
    /// behind the state. Its counters are on the scrape from zero.
    fn publish_series(&self) {
        Metrics::set_worker_health(self.url(), self.is_healthy());
        Metrics::set_worker_http2(self.url(), self.http2());
        let breaker = self.circuit_breaker.load();
        breaker.publish_zero_counters();
        breaker.publish_metrics();
    }

    fn republish_state(&self) {
        self.publish_state_under(&self.runtime.load(), true);
    }

    // The reading of the default method, each set asked of its table.
    fn record_outcome(&self, status_code: u16) {
        if self.is_capacity_status(status_code) {
            return;
        }
        // Past the capacity return, a breaker failure is a retryable status.
        self.record_circuit_breaker_outcome(!self.is_retryable_status(status_code));
    }

    // The reading of the default method, each set asked of its table.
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

    fn supports_model(&self, model_id: &str) -> bool {
        let overridden = self.models_override.load();
        if !overridden.is_wildcard() {
            return overridden.supports(model_id);
        }
        self.metadata.supports_model(model_id)
    }

    fn models(&self) -> Vec<ModelCard> {
        self.with_model_cards(<[ModelCard]>::to_vec)
    }

    fn any_model(&self, pred: &mut dyn FnMut(&ModelCard) -> bool) -> bool {
        self.with_model_cards(|cards| cards.iter().any(pred))
    }

    fn known_card_provider(&self, model_id: &str) -> Option<Option<ProviderType>> {
        let active = self.card_providers.active.load();
        match (active.get(model_id), self.card_providers.spec.get(model_id)) {
            (Some(a), Some(s)) => Some(a.clone().or_else(|| s.clone())),
            (a, s) => a.or(s).cloned(),
        }
    }

    fn single_spec_provider(&self) -> Option<&ProviderType> {
        self.card_providers.single_spec.as_ref()
    }

    fn context_length(&self, model_id: &str) -> Option<u32> {
        let overridden = self.models_override.load();
        if overridden.is_wildcard() {
            context_length_from(&self.metadata.spec.models, model_id)
        } else {
            context_length_from(&overridden, model_id)
        }
    }

    fn set_models(&self, models: Vec<ModelCard>) {
        tracing::debug!(
            "Setting {} models for worker {} via lazy discovery",
            models.len(),
            self.metadata.redacted_url
        );
        self.card_providers
            .active
            .store(Arc::new(index_card_providers(&models)));
        self.models_override
            .store(Arc::new(WorkerModels::from(models)));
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
                // OnceCell provides lock-free reads after initialization.
                // Box the first dial so its state machine stays out of each call's trait future.
                let cell = self.engine_connection.load_full();
                // A connected worker answers from the cell, with no read of
                // the failed connects.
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
                                reason: format!("Failed to connect to gRPC server: {e}"),
                            };
                            // A connect that failed while this caller queued
                            // is its answer too (`FailedConnects`).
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
                                    let dial = EngineDial::for_worker(self).map_err(refused)?;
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
                                    client.bind_models(&self.bound_model_names());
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
                // SMG binds the handshake + data-plane sockets; the
                // operator-launched engine dials them. Peek only: the handshake
                // is owned by the background driver (it can outlast any
                // caller's deadline — see spawn_zmq_connect_driver), so fail
                // fast instead of blocking a request or a load poll behind it.
                // Kicking the driver off here also covers workers whose health
                // checks are disabled, where no probe ever runs.
                let cell = self.engine_connection.load_full();
                if let Some(client) = cell.get() {
                    return Ok(Some(Arc::clone(client)));
                }
                if self.engine_connector.is_none() {
                    // No handshake will complete: refuse now, as the gRPC
                    // arm does.
                    return Err(WorkerError::ConnectionFailed {
                        url: self.metadata.spec.url.clone(),
                        reason: NO_ENGINE_CONNECTOR.to_string(),
                    });
                }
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
    // Only PD workers pair; a regular worker's descriptor would be noise.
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
mod tests;
