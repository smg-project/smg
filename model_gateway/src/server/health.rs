//! Liveness, readiness, and health endpoints: O(1) event-maintained readiness
//! state and an optional isolated probe listener. Not k8s-specific, though
//! Kubernetes is the motivating consumer.
//!
//! # Why this exists (#1694)
//!
//! `/readiness` used to scan the whole fleet on every probe (`get_all()`
//! Arc-clones every worker plus a tokenizer lookup per gRPC worker —
//! O(workers) per probe), and all probes were ordinary tasks on the request
//! runtime behind the full middleware stack. Under reactor starvation at fleet
//! scale, probe latency spiked past the caller's timeout (e.g. a kubelet
//! liveness deadline) and pods were killed while perfectly able to serve.
//!
//! Two countermeasures, both additive:
//!
//! 1. **O(1) readiness reads.** A background maintainer task derives the
//!    readiness decision from `WorkerRegistry` state and publishes it as a
//!    [`ReadinessSnapshot`] behind an [`ArcSwap`]. Probe handlers load the
//!    snapshot (one atomic pointer load) and never touch the registry. The
//!    maintainer recomputes on every `WorkerEvent` (bursts coalesced) and on
//!    a short checkpoint interval. Every status write on a registered worker
//!    goes through `WorkerRegistry::transition_under_lock` and emits
//!    `StatusChanged` (`ActivateWorkersStep`, the worker manager's health
//!    state machine, the mesh inbound refresh in
//!    `WorkerRegistry::on_remote_worker_state`), so the checkpoint covers
//!    what no event carries: tokenizer registrations and removals. (A
//!    lagged broadcast recomputes in the event arm itself.)
//!
//! 2. **Dedicated probe listener.** When `--health-check-port` (config
//!    `health_check_port`) is set, `/liveness`, `/readiness`, and `/health`
//!    are *also* served on that port by a minimal router with no middleware,
//!    running on a current-thread tokio runtime driven by its own OS thread
//!    (the `build_in_runtime` pattern), so probes cannot be starved by the
//!    request runtime. The routes always remain on the main listener too;
//!    point the orchestrator's probes at the dedicated port. Unset means no
//!    extra listener. The listener is plain HTTP and serves until process
//!    exit, so probes stay answerable through the entire drain window.
//!
//! # The per-model section
//!
//! Both readiness bodies carry `models`: one entry per served model with the
//! gateway's own predicates applied to that model's workers (`ready`, a
//! `reason` when it is not, its healthy and registered worker counts), so a
//! rollout or a traffic switch can ask about one model from the same probe
//! while the status keeps answering for the gateway as a whole. A model whose
//! last worker left is no longer listed.
//!
//! Under encode-prefill-decode a model with an encode worker is ready only
//! where its workers hold one prepared-input pipeline
//! (`no_compatible_epd_pipeline` where they hold none). The pipeline is
//! judged under the pairing mode and the shed word in force, read where a
//! pair's placement reads them: a policy spec's own where the gateway runs
//! one, else the gateway's two settings.
//!
//! With built-in policies, SGLang EPD can still serve text during an encoder
//! outage. The gateway reports `degraded_mode: "text_only"` when a compatible pair remains but
//! no model has a complete pipeline. Role and model diagnostics stay visible.
//!
//! # Drain semantics
//!
//! Once graceful shutdown begins (`InFlightRequestTracker::begin_drain`),
//! `/readiness` reports `503` with reason `"draining"` on **both** listeners
//! while `/liveness` and `/health` keep returning `200`, so the load balancer
//! or orchestrator stops routing new connections during the
//! endpoint-propagation window without restarting the process.
//!
//! A listener's failure with no shutdown signal takes the gateway down and
//! sets the same flag. From then on only the dedicated probe listener still
//! accepts connections, so a new probe is answered there alone:
//! `/readiness` with the same `503`, until the process exits.
//!
//! # Under a controller
//!
//! A gateway under a controller (`--grand-central-address`) serves the
//! controller's worker list. Until its follower has taken a first snapshot
//! of that list whole, `/readiness` reports `503` on both listeners, with a
//! reason that names the option. The drain's `503` comes first. From then
//! on the registry holds the list, and readiness is derived from it as on
//! any gateway. It stays so while the controller is away: the gateway keeps
//! the list it last followed.

use std::{
    net::SocketAddr,
    sync::{Arc, Weak},
    time::Duration,
};

use arc_swap::ArcSwap;
use axum::{
    extract::State,
    http::StatusCode,
    response::{IntoResponse, Response},
    routing::get,
    Json, Router,
};
use llm_tokenizer::TokenizerRegistry;
use openai_protocol::{
    worker::{MmProcessingMode, WorkerStatus},
    UNKNOWN_MODEL_ID,
};
use serde::Serialize;
use serde_json::json;
use smg_worker::{
    identity::basic::{Worker, WorkerType},
    pd::prepared_input,
    registry::event::WorkerEvent,
};
use tokio::{
    sync::broadcast::{
        error::{RecvError, TryRecvError},
        Receiver,
    },
    task::JoinHandle,
};
use tracing::{debug, error, info, warn};

use crate::{
    app_context::ListFollower,
    config::{
        bind_socket_addr, types::PdPairingMode, ReadinessRoleConfig, RouterConfig, RoutingMode,
    },
    middleware::ProbeResponse,
    observability::inflight_tracker::InFlightRequestTracker,
    policies::PolicyRegistry,
    routers::{
        common::{
            overload,
            pair_index::PdWire,
            snapshot::{ModelWorkerSnapshot, RoutingPool, WorkerRegistry, WorkerRegistryExt},
        },
        grpc::multimodal::{mm_settings, models_without_media_processing},
    },
    server::{connection_timeouts::ConnectionTimeouts, http_acceptor},
};

/// Bounds staleness of what no event carries (tokenizers, pairing mode, shed word); shorter than
/// the metrics 3s checkpoint so a readiness flip lands within one probe interval.
const CHECKPOINT_INTERVAL: Duration = Duration::from_secs(1);

pub(crate) const NO_LIST_FROM_THE_CONTROLLER: &str =
    "no worker list from the controller yet (--grand-central-address)";

pub(crate) const NO_COUNT_OF_GATEWAYS: &str =
    "no count of gateways yet for `share: auto` (the mesh, --router-selector or the controller)";

/// Result of one readiness evaluation.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct ReadinessSnapshot {
    pub workers_ready: bool,
    /// SGLang EPD has a text pair but no complete pipeline.
    pub text_only: bool,
    /// Tokenizer-autoload gate: every advertised model of every healthy
    /// gRPC/ZMQ worker has a registered tokenizer (`true` when autoload is
    /// disabled — the gateway does not manage tokenizers at all then).
    pub tokenizers_ready: bool,
    /// Number of healthy workers (reported in the ready response body).
    pub healthy_workers: usize,
    pub total_workers: usize,
    pub models_without_media_processing: Vec<String>,
    pub roles: Option<ReadinessRolesSnapshot>,
    pub models: Vec<ModelReadiness>,
}

/// One served model's readiness, the `models` section of the `/readiness`
/// body. The same predicates the gateway-level decision reads, over the
/// workers of this model alone: a Ready worker (one per role the PD/EPD mode
/// needs; the fleet-level thresholds stay the gateway's), then this model's
/// tokenizer whenever a healthy worker on the gRPC pipeline serves it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct ModelReadiness {
    pub model: String,
    pub ready: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reason: Option<&'static str>,
    pub healthy_workers: usize,
    pub total_workers: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum EpdCapacity {
    Full,
    TextOnly,
    Unavailable,
}

impl ModelReadiness {
    fn derive(
        model: String,
        workers: &[Arc<dyn Worker>],
        router_config: &RouterConfig,
        capacity: EpdCapacity,
        tokenizer_registered: &impl Fn(&str) -> bool,
    ) -> Self {
        let healthy_of = |role: Option<WorkerType>| {
            workers
                .iter()
                .filter(|worker| {
                    worker.is_healthy() && role.is_none_or(|role| *worker.worker_type() == role)
                })
                .count()
        };
        let healthy_workers = healthy_of(None);
        const PREFILL: (WorkerType, &str) = (WorkerType::Prefill, "no_healthy_prefill_worker");
        const DECODE: (WorkerType, &str) = (WorkerType::Decode, "no_healthy_decode_worker");
        const ENCODE: (WorkerType, &str) = (WorkerType::Encode, "no_healthy_encode_worker");
        let has_encode_worker = || {
            workers
                .iter()
                .any(|worker| *worker.worker_type() == WorkerType::Encode)
        };
        let roles_needed: &[(WorkerType, &'static str)] = match &router_config.mode {
            RoutingMode::PrefillDecode { .. } => &[PREFILL, DECODE],
            RoutingMode::EncodePrefillDecode { .. } if has_encode_worker() => {
                &[ENCODE, PREFILL, DECODE]
            }
            RoutingMode::EncodePrefillDecode { .. } => &[PREFILL, DECODE],
            RoutingMode::Regular { .. }
            | RoutingMode::OpenAI { .. }
            | RoutingMode::Anthropic { .. }
            | RoutingMode::Gemini { .. } => &[],
        };
        let reason = if healthy_workers == 0 {
            if workers
                .iter()
                .all(|worker| worker.status() == WorkerStatus::Draining)
            {
                Some("draining")
            } else {
                Some("no_healthy_worker")
            }
        } else if let Some((_, lacking)) = roles_needed
            .iter()
            .find(|(role, _)| healthy_of(Some(*role)) == 0)
        {
            Some(*lacking)
        } else if capacity == EpdCapacity::Unavailable
            || (capacity == EpdCapacity::TextOnly && has_encode_worker())
        {
            Some("no_compatible_epd_pipeline")
        } else if !router_config.disable_tokenizer_autoload
            && workers
                .iter()
                .any(|worker| worker.is_healthy() && worker.connection_mode().uses_grpc_pipeline())
            && !tokenizer_registered(&model)
        {
            Some("tokenizer_not_ready")
        } else {
            None
        };
        Self {
            model,
            ready: reason.is_none(),
            reason,
            healthy_workers,
            total_workers: workers.len(),
        }
    }
}

/// Cached readiness evaluation for one pipeline role.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct ReadinessRoleSnapshot {
    #[serde(rename = "healthy")]
    pub healthy_workers: usize,
    #[serde(rename = "registered")]
    pub registered_workers: usize,
    #[serde(rename = "expected", skip_serializing_if = "Option::is_none")]
    pub expected_workers: Option<usize>,
    #[serde(rename = "minimum")]
    pub min_healthy_workers: usize,
    #[serde(rename = "minimum_percent", skip_serializing_if = "Option::is_none")]
    pub min_healthy_percent: Option<u8>,
    #[serde(rename = "required")]
    pub required_workers: usize,
    pub ready: bool,
}

/// Role snapshots included in PD/EPD readiness responses.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct ReadinessRolesSnapshot {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub encode: Option<ReadinessRoleSnapshot>,
    pub prefill: ReadinessRoleSnapshot,
    pub decode: ReadinessRoleSnapshot,
}

/// The state the probes read: the cached readiness snapshot and whether the gateway is draining.
pub struct ProbeState {
    readiness: ArcSwap<ReadinessSnapshot>,
    inflight_tracker: Arc<InFlightRequestTracker>,
    follower: Option<Weak<ListFollower>>,
    policies: Option<Weak<PolicyRegistry>>,
}

impl std::fmt::Debug for ProbeState {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ProbeState")
            .field("readiness", &self.readiness.load())
            .field("draining", &self.inflight_tracker.is_draining())
            .finish_non_exhaustive()
    }
}

impl ProbeState {
    /// Create probe state with an all-not-ready snapshot.
    pub fn new(inflight_tracker: Arc<InFlightRequestTracker>) -> Arc<Self> {
        Self::following(inflight_tracker, None, None)
    }

    pub(crate) fn following(
        inflight_tracker: Arc<InFlightRequestTracker>,
        follower: Option<&Arc<ListFollower>>,
        policies: Option<&Arc<PolicyRegistry>>,
    ) -> Arc<Self> {
        Arc::new(Self {
            readiness: ArcSwap::from_pointee(ReadinessSnapshot::default()),
            inflight_tracker,
            follower: follower.map(Arc::downgrade),
            policies: policies.map(Arc::downgrade),
        })
    }

    fn awaits_hosts(&self) -> bool {
        let policies = self.policies.as_ref().and_then(Weak::upgrade);
        let engine = policies.and_then(|policies| policies.engine());
        engine.is_some_and(|engine| engine.awaits_hosts())
    }

    fn pairing_in_force(&self, router_config: &RouterConfig) -> PdPairingMode {
        match self.policies.as_ref().and_then(Weak::upgrade) {
            Some(policies) => policies.pd_pairing_mode(),
            None => router_config.pd_pairing_in_force(),
        }
    }

    /// A follower that is gone means the gateway is stopping, and it keeps waiting.
    fn waits_for_the_controllers_list(&self) -> bool {
        self.follower.as_ref().is_some_and(|follower| {
            !follower
                .upgrade()
                .is_some_and(|follower| follower.has_first_snapshot())
        })
    }

    /// Current readiness snapshot (single atomic pointer load).
    pub fn readiness(&self) -> Arc<ReadinessSnapshot> {
        self.readiness.load_full()
    }

    /// Re-derive the readiness snapshot from live state.
    pub fn recompute(
        &self,
        worker_registry: &WorkerRegistry,
        tokenizer_registry: &TokenizerRegistry,
        router_config: &RouterConfig,
    ) {
        self.recompute_with(
            worker_registry,
            router_config,
            |model_id| tokenizer_registry.get(model_id).is_some(),
            mm_settings().processing.value,
        );
    }

    fn recompute_with(
        &self,
        worker_registry: &WorkerRegistry,
        router_config: &RouterConfig,
        tokenizer_registered: impl Fn(&str) -> bool,
        mm_processing: MmProcessingMode,
    ) {
        let workers = worker_registry.get_routing_workers();
        let healthy_workers: Vec<_> = workers.iter().filter(|w| w.is_healthy()).collect();

        let allow_text = router_config.is_sglang_epd()
            && router_config.policy_spec.is_none()
            && router_config.grand_central_address.is_none();
        let role_snapshot = |worker_type: WorkerType, threshold: ReadinessRoleConfig| {
            let registered_workers = workers
                .iter()
                .filter(|worker| *worker.worker_type() == worker_type)
                .count();
            let healthy_count = healthy_workers
                .iter()
                .filter(|worker| *worker.worker_type() == worker_type)
                .count();
            let required_workers = threshold.required_workers();
            ReadinessRoleSnapshot {
                healthy_workers: healthy_count,
                registered_workers,
                expected_workers: threshold.expected_workers,
                min_healthy_workers: threshold.min_healthy_workers,
                min_healthy_percent: threshold.min_healthy_percent,
                required_workers,
                ready: healthy_count >= required_workers,
            }
        };

        // PD/EPD capacity gates take precedence over the IGW shortcut: service discovery enables
        // IGW, so checking IGW first would reduce configured role thresholds to "any healthy
        // worker".
        let (workers_ready, roles) = match &router_config.mode {
            RoutingMode::PrefillDecode { .. } => {
                let thresholds = router_config.pd_readiness.unwrap_or_default();
                let prefill = role_snapshot(WorkerType::Prefill, thresholds.prefill);
                let decode = role_snapshot(WorkerType::Decode, thresholds.decode);
                (
                    prefill.ready && decode.ready,
                    Some(ReadinessRolesSnapshot {
                        encode: None,
                        prefill,
                        decode,
                    }),
                )
            }
            RoutingMode::EncodePrefillDecode { .. } => {
                let thresholds = router_config.pd_readiness.unwrap_or_default();
                let encode = role_snapshot(WorkerType::Encode, Default::default());
                let prefill = role_snapshot(WorkerType::Prefill, thresholds.prefill);
                let decode = role_snapshot(WorkerType::Decode, thresholds.decode);
                (
                    (allow_text || encode.ready) && prefill.ready && decode.ready,
                    Some(ReadinessRolesSnapshot {
                        encode: Some(encode),
                        prefill,
                        decode,
                    }),
                )
            }
            RoutingMode::Regular { .. }
            | RoutingMode::OpenAI { .. }
            | RoutingMode::Anthropic { .. }
            | RoutingMode::Gemini { .. } => (!healthy_workers.is_empty(), None),
        };

        // A worker reports healthy (engine SERVING) as soon as its process is
        // up, but the gateway autoloads each gRPC-pipeline worker's tokenizer
        // asynchronously afterward (`SubmitTokenizerJobStep`,
        // fire-and-forget). Until that lands, generation requests are answered
        // 503 `tokenizer_not_ready` (503 `tokenizer_load_failed` once a load
        // was skipped or failed for good, or the tokenizer was removed), so
        // `/readiness` must not report ready yet.
        // Hold readiness until every advertised model of every healthy gRPC
        // and ZMQ worker has a registered tokenizer — both ride the gRPC
        // pipeline and speak tokens on the wire. HTTP/proxy workers never
        // autoload a local tokenizer and are exempt; when autoload is disabled
        // the gateway does not manage tokenizers at all.
        let tokenizers_ready = router_config.disable_tokenizer_autoload
            || healthy_workers
                .iter()
                .copied()
                .filter(|w| w.connection_mode().uses_grpc_pipeline())
                .all(|w| worker_tokenizers_registered(w.as_ref(), &tokenizer_registered));

        // Under worker-side media placement, a model whose workers report a
        // vision encoder and none of which processes media references refuses
        // every request that forwards media references
        // (`no_media_ref_capable_worker`): the ready body names it, and the
        // change is said once, here, not per probe.
        // Readiness itself is not held on it: the router still serves the
        // model's text requests and every other model, and a failed probe
        // would take the whole pod out of rotation for all of them.
        let media_unserved = models_without_media_processing(mm_processing, &workers);

        let mut model_ids = worker_registry.get_models();
        model_ids.sort_unstable();
        let pairing = self.pairing_in_force(router_config);
        let shed = worker_registry.overload_shed_enabled();
        let mut full_pipeline = false;
        let mut text_pair = false;
        let models: Vec<_> = model_ids
            .into_iter()
            .filter(|model| model != UNKNOWN_MODEL_ID)
            .filter_map(|model| {
                let workers = worker_registry.model_routing_snapshot(&model)?;
                if workers.is_empty() {
                    return None;
                }
                let capacity = if allow_text {
                    epd_capacity(&workers, router_config, pairing, shed, true)
                } else if router_config.is_sglang_epd()
                    && workers
                        .iter()
                        .any(|w| *w.worker_type() == WorkerType::Encode)
                    && !prepared_pipeline_ready(&workers, pairing, shed)
                {
                    EpdCapacity::Unavailable
                } else {
                    EpdCapacity::Full
                };
                let entry = ModelReadiness::derive(
                    model,
                    &workers,
                    router_config,
                    capacity,
                    &tokenizer_registered,
                );
                full_pipeline |= capacity == EpdCapacity::Full && entry.ready;
                // Encoder health may change between the pair scan and the per-role counts.
                text_pair |= capacity == EpdCapacity::TextOnly
                    || (allow_text
                        && capacity == EpdCapacity::Full
                        && entry.reason == Some("no_healthy_encode_worker")
                        && epd_capacity(&workers, router_config, pairing, shed, false)
                            == EpdCapacity::TextOnly);
                Some(entry)
            })
            .collect();
        {
            let previous = self.readiness.load();
            if media_unserved != previous.models_without_media_processing {
                if media_unserved.is_empty() {
                    info!(
                        models = ?previous.models_without_media_processing,
                        "every multimodal model has a worker that processes media references \
                         again; /readiness no longer names any"
                    );
                } else {
                    warn!(
                        models = ?media_unserved,
                        "no worker processes media references for a model whose workers report \
                         a vision encoder: under --mm-processing worker its requests that \
                         forward media references are refused (no_media_ref_capable_worker) and \
                         /readiness names the model under models_without_media_processing until \
                         such a worker registers"
                    );
                }
            }
        }

        self.readiness.store(Arc::new(ReadinessSnapshot {
            workers_ready: workers_ready
                && (!router_config.is_sglang_epd() || full_pipeline || text_pair),
            text_only: text_pair && !full_pipeline,
            tokenizers_ready,
            healthy_workers: healthy_workers.len(),
            total_workers: workers.len(),
            roles,
            models_without_media_processing: media_unserved,
            models,
        }));
    }

    /// The follower lays a snapshot's workers into the registry one by one, so the cached state can
    /// read ready over part of the first list; the follower's wait is checked before that state.
    pub fn readiness_response(&self) -> Response {
        if self.inflight_tracker.is_draining() {
            return mark_probe(
                (
                    StatusCode::SERVICE_UNAVAILABLE,
                    Json(json!({
                        "status": "not ready",
                        "reason": "draining"
                    })),
                )
                    .into_response(),
            );
        }
        let waits = if self.waits_for_the_controllers_list() {
            Some(NO_LIST_FROM_THE_CONTROLLER)
        } else {
            self.awaits_hosts().then_some(NO_COUNT_OF_GATEWAYS)
        };
        if let Some(reason) = waits {
            return mark_probe(
                (
                    StatusCode::SERVICE_UNAVAILABLE,
                    Json(json!({
                        "status": "not ready",
                        "reason": reason
                    })),
                )
                    .into_response(),
            );
        }

        let snapshot = self.readiness.load();
        if snapshot.workers_ready && snapshot.tokenizers_ready {
            let mut body = json!({
                "status": "ready",
                "healthy_workers": snapshot.healthy_workers,
                "total_workers": snapshot.total_workers
            });
            if snapshot.text_only {
                body["degraded"] = json!(true);
                body["degraded_mode"] = json!("text_only");
            }
            if let Some(roles) = snapshot.roles {
                body["roles"] = json!(roles);
            }
            if !snapshot.models_without_media_processing.is_empty() {
                body["models_without_media_processing"] =
                    json!(snapshot.models_without_media_processing);
            }
            body["models"] = json!(snapshot.models);
            mark_probe((StatusCode::OK, Json(body)).into_response())
        } else {
            let reason = if snapshot.workers_ready {
                "tokenizer not yet registered"
            } else {
                "insufficient healthy workers"
            };
            let mut body = json!({"status": "not ready", "reason": reason});
            if let Some(roles) = snapshot.roles {
                body["roles"] = json!(roles);
            }
            body["models"] = json!(snapshot.models);
            mark_probe((StatusCode::SERVICE_UNAVAILABLE, Json(body)).into_response())
        }
    }
}

/// Liveness stays OK while draining: the process is healthy, just not accepting new work.
pub fn liveness_response() -> Response {
    mark_probe((StatusCode::OK, "OK").into_response())
}

fn mark_probe(mut response: Response) -> Response {
    response.extensions_mut().insert(ProbeResponse);
    response
}

/// Holds the registries by Weak: the registry owns the event Sender, so a strong Arc would keep it
/// alive and the task would never see `RecvError::Closed` or exit.
pub fn spawn_readiness_maintainer(
    probe_state: Arc<ProbeState>,
    worker_registry: Arc<WorkerRegistry>,
    tokenizer_registry: Arc<TokenizerRegistry>,
    router_config: RouterConfig,
) -> JoinHandle<()> {
    // Subscribe before the first recompute, so no event falls between them. The broadcast Receiver
    // is independent of the registry Arc and reports `Closed` once every Sender is gone.
    let mut rx = worker_registry.subscribe_events();
    // Initial synchronous recompute while the strong Arcs are still in scope,
    // so workers registered before this call are reflected on return.
    probe_state.recompute(&worker_registry, &tokenizer_registry, &router_config);

    let worker_registry = Arc::downgrade(&worker_registry);
    let tokenizer_registry = Arc::downgrade(&tokenizer_registry);

    #[expect(
        clippy::disallowed_methods,
        reason = "readiness maintainer runs for the lifetime of the server (and exits when the registry is dropped)"
    )]
    tokio::spawn(async move {
        let mut checkpoint = tokio::time::interval(CHECKPOINT_INTERVAL);
        // Recompute is idempotent, so a starved maintainer needs one catch-up tick, not a burst.
        checkpoint.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
        checkpoint.tick().await; // skip first immediate tick

        loop {
            tokio::select! {
                event = rx.recv() => {
                    match event {
                        Ok(_) => drain_pending(&mut rx),
                        Err(RecvError::Lagged(n)) => {
                            warn!("readiness maintainer lagged by {n} worker events, recomputing");
                        }
                        Err(RecvError::Closed) => {
                            debug!("worker broadcast closed, readiness maintainer stopping");
                            break;
                        }
                    }
                }
                _ = checkpoint.tick() => {
                    // Catch what no event carries: tokenizer registrations
                    // and removals, and the two words in force.
                }
            }

            let (Some(workers), Some(tokenizers)) =
                (worker_registry.upgrade(), tokenizer_registry.upgrade())
            else {
                debug!("worker registry dropped, readiness maintainer stopping");
                break;
            };
            probe_state.recompute(&workers, &tokenizers, &router_config);
        }
    })
}

fn drain_pending(rx: &mut Receiver<WorkerEvent>) {
    loop {
        match rx.try_recv() {
            Ok(_) => {}
            Err(TryRecvError::Empty | TryRecvError::Closed) => break,
            Err(TryRecvError::Lagged(n)) => {
                warn!("readiness maintainer lagged by {n} worker events while draining");
            }
        }
    }
}

async fn probe_liveness() -> Response {
    liveness_response()
}

async fn probe_readiness(State(state): State<Arc<ProbeState>>) -> Response {
    state.readiness_response()
}

/// The router of the dedicated probe listener: only `/liveness`, `/readiness` and `/health`, with
/// no middleware.
pub fn probe_router(probe_state: Arc<ProbeState>) -> Router {
    Router::new()
        .route("/liveness", get(probe_liveness))
        .route("/readiness", get(probe_readiness))
        .route("/health", get(probe_liveness))
        .with_state(probe_state)
}

/// Dropping this handle does not shut down the listener.
pub(crate) struct ProbeListenerHandle {
    handle: axum_server::Handle<SocketAddr>,
    thread: Option<std::thread::JoinHandle<()>>,
}

impl ProbeListenerHandle {
    pub(crate) fn request_shutdown(&self) {
        self.handle.shutdown();
    }

    pub(crate) async fn shutdown(&mut self) {
        self.handle.shutdown();
        if let Some(thread) = self.thread.take() {
            let _ = tokio::task::spawn_blocking(move || {
                let _ = thread.join();
            })
            .await;
        }
    }
}

/// The probe thread and runtime live until process exit: probes must stay answerable through the
/// whole drain window.
pub fn start_probe_listener(
    host: &str,
    port: u16,
    probe_state: Arc<ProbeState>,
    timeouts: ConnectionTimeouts,
) -> Result<SocketAddr, String> {
    start_probe_listener_with_handle(host, port, probe_state, timeouts).map(|(addr, _)| addr)
}

pub(crate) fn start_probe_listener_with_handle(
    host: &str,
    port: u16,
    probe_state: Arc<ProbeState>,
    timeouts: ConnectionTimeouts,
) -> Result<(SocketAddr, ProbeListenerHandle), String> {
    // A bad host is a hard error rather than a rebind to 0.0.0.0; `port` may be 0 here for
    // ephemeral-port tests, config rejects 0 at validation.
    let addr = bind_socket_addr(host, port).map_err(|err| format!("probe listener: {err}"))?;

    let listener = std::net::TcpListener::bind(addr)
        .map_err(|err| format!("failed to bind probe listener on {addr}: {err}"))?;
    listener
        .set_nonblocking(true)
        .map_err(|err| format!("failed to set probe listener non-blocking: {err}"))?;
    let local_addr = listener
        .local_addr()
        .map_err(|err| format!("failed to read probe listener address: {err}"))?;
    let handle = axum_server::Handle::new();
    let server_handle = handle.clone();

    let thread = std::thread::Builder::new()
        .name("smg-probe".to_string())
        .spawn(move || {
            let runtime = match tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
            {
                Ok(runtime) => runtime,
                Err(err) => {
                    error!("Failed to build probe listener runtime: {err}");
                    return;
                }
            };
            runtime.block_on(async move {
                let server = match axum_server::from_tcp(listener) {
                    Ok(server) => server
                        .acceptor(http_acceptor(timeouts))
                        .handle(server_handle),
                    Err(err) => {
                        error!("Failed to adopt probe listener socket: {err}");
                        return;
                    }
                };
                info!(
                    "Probe listener serving /liveness, /readiness, /health on {local_addr} \
                     (dedicated current-thread runtime)"
                );
                if let Err(err) = server
                    .serve(probe_router(probe_state).into_make_service())
                    .await
                {
                    error!("Probe listener error: {err}");
                }
            });
        })
        .map_err(|err| format!("failed to spawn probe listener thread: {err}"))?;

    Ok((
        local_addr,
        ProbeListenerHandle {
            handle,
            thread: Some(thread),
        },
    ))
}

fn worker_tokenizers_registered(w: &dyn Worker, has: &impl Fn(&str) -> bool) -> bool {
    let mut saw_card = false;
    let missing = w.any_model(&mut |card| {
        saw_card = true;
        !has(&card.id)
    });
    if saw_card {
        !missing
    } else {
        has(w.model_id())
    }
}

fn admitted(worker: &dyn Worker, lift_overload: bool) -> bool {
    worker.is_available() || (lift_overload && overload::vetoed_by_overload_alone(worker))
}

fn epd_capacity(
    workers: &ModelWorkerSnapshot,
    config: &RouterConfig,
    mode: PdPairingMode,
    shed: bool,
    check_media: bool,
) -> EpdCapacity {
    use openai_protocol::worker::RuntimeType;

    use crate::{
        config::types::PolicyConfig,
        routers::{
            common::kv_transfer::is_moriio_worker,
            grpc::common::stages::{
                pd_protocol::{PdDispatch, PdProtocol},
                WorkerSelectionStage,
            },
        },
    };

    let pairs = workers.pd_pairs(PdWire::Grpc, mode);
    let cache_aware = matches!(
        config.mode.get_prefill_policy(&config.policy),
        PolicyConfig::CacheAware { .. }
    );
    let lift_prefill = !shed && cache_aware;
    let bare = |w: &dyn Worker| {
        !w.metadata()
            .spec
            .labels
            .contains_key(prepared_input::CAPABILITY_LABEL)
    };
    let fits = |p: &dyn Worker, d: &dyn Worker, media: bool| {
        if media {
            return p.metadata().spec.runtime_type == RuntimeType::Sglang
                && prepared_input::pd_pair_fits(p, d);
        }
        let runtime = p.metadata().spec.runtime_type;
        let Some(protocol) = PdProtocol::for_runtime(runtime) else {
            return false;
        };
        d.metadata().spec.runtime_type == runtime
            && (protocol.dispatch != PdDispatch::Sequential
                || !(is_moriio_worker(p) || is_moriio_worker(d)))
            && ((bare(p) && bare(d))
                || (runtime == RuntimeType::Sglang && prepared_input::pd_pair_fits(p, d)))
    };

    let mut engine = config.engine_decides();
    let candidates =
        check_media.then(|| WorkerSelectionStage::reference_candidates(workers, &pairs, shed));
    let mut served = candidates.as_ref().map(|select| select(engine));
    loop {
        let media = served.is_some();
        let eligible =
            |w: &Arc<dyn Worker>| served.as_ref().is_none_or(|pool| pool.contains(w.url()));
        let lift = |pool: &[Arc<dyn Worker>]| {
            !shed && !pool.iter().any(|w| eligible(w) && w.is_available())
        };
        let lift_decode = lift(&pairs.decode_pool);
        let mut open = false;
        for retry in [false, true] {
            // Even an open pair that cannot dispatch prevents a whole-pair retry.
            if retry && (open || !(lift_decode || lift(&pairs.prefill))) {
                break;
            }
            for (p, partners) in pairs.prefill.iter().zip(&pairs.partners) {
                if !eligible(p) || !admitted(p.as_ref(), lift_prefill || retry) {
                    continue;
                }
                for d in partners
                    .iter()
                    .filter(|d| eligible(d) && admitted(d.as_ref(), lift_decode || retry))
                {
                    open = true;
                    if fits(p.as_ref(), d.as_ref(), media) {
                        return if media {
                            EpdCapacity::Full
                        } else {
                            EpdCapacity::TextOnly
                        };
                    }
                }
            }
        }
        // A placement miss retries with Classic's filter, but Grand Central
        // still enforces the original encoder classes on the second ask.
        let (Some(pool), Some(select)) = (&served, &candidates) else {
            return EpdCapacity::Unavailable;
        };
        if engine && !open && pairs.prefill.iter().any(eligible) {
            let mut retry = select(false);
            retry.retain(|url| pool.contains(url));
            served = Some(retry);
            engine = false;
        } else {
            served = None;
        }
    }
}

pub(crate) fn prepared_pipeline_ready(
    workers: &[Arc<dyn Worker>],
    mode: PdPairingMode,
    overload_shed: bool,
) -> bool {
    let admitted: Vec<&dyn Worker> = workers
        .iter()
        .map(|w| w.as_ref())
        .filter(|w| admitted(*w, !overload_shed))
        .filter(|w| w.prepared_input().is_some())
        .collect();
    let of = |pool: RoutingPool| -> Vec<&dyn Worker> {
        admitted
            .iter()
            .copied()
            .filter(|w| pool.matches(*w))
            .collect()
    };
    prepared_input::pipeline_ready(
        &of(RoutingPool::GrpcEncode),
        &of(RoutingPool::GrpcPrefill),
        &of(RoutingPool::GrpcDecode),
        mode,
    )
}

#[cfg(test)]
#[path = "../../tests/unit/server/health/tests.rs"]
mod tests;
