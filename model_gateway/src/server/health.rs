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
//! (`no_compatible_epd_pipeline` where they hold none), while a model with no
//! encode worker whose workers report prepared-input capabilities must still
//! hold one compatible prefill/decode pair. The pipeline or pair is judged
//! under the pairing mode and the shed word in force, read where a pair's
//! placement reads them: a policy spec's own where the gateway runs one, else
//! the gateway's two settings.
//!
//! At the gateway level, encode-prefill-decode stays ready (`200 OK`) in
//! degraded `"text_only"` mode whenever healthy prefill and decode pools meet
//! their configured thresholds (and, under SGLang prepared-input EPD, at least
//! one model holds a compatible prefill/decode pair) even when no healthy
//! compatible encode pipeline is available. Plain-text requests continue to be
//! served on prefill and decode while multimodal requests return `503`.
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
        bind_socket_addr,
        types::{PdPairingMode, PolicyConfig},
        ReadinessRoleConfig, RouterConfig, RoutingMode,
    },
    middleware::ProbeResponse,
    observability::inflight_tracker::InFlightRequestTracker,
    policies::PolicyRegistry,
    routers::{
        common::{
            overload,
            pair_index::PdWire,
            snapshot::{RoutingPool, WorkerRegistry, WorkerRegistryExt},
        },
        grpc::multimodal::{mm_settings, models_without_media_processing},
    },
    server::{connection_timeouts::ConnectionTimeouts, http_acceptor},
};

/// How often the maintainer re-derives readiness from the registry even
/// without worker events. This bounds the staleness of what no event
/// carries (tokenizer registrations and removals, and the pairing mode and
/// the shed word in force) and is deliberately
/// shorter than the metrics collectors' 3s checkpoint: readiness gates
/// traffic, so a flip should land within one probe interval.
const CHECKPOINT_INTERVAL: Duration = Duration::from_secs(1);

/// The reason `/readiness` gives while a gateway under a controller has
/// taken no first snapshot of the controller's worker list.
pub(crate) const NO_LIST_FROM_THE_CONTROLLER: &str =
    "no worker list from the controller yet (--grand-central-address)";

/// Degraded readiness mode reported in `/readiness` when an EPD gateway has
/// healthy prefill and decode capacity to serve plain-text requests but lacks
/// a healthy compatible encode pipeline for multimodal requests.
pub(crate) const DEGRADED_MODE_TEXT_ONLY: &str = "text_only";

/// Result of one readiness evaluation. Field semantics are identical to the
/// values the `/readiness` handler used to compute inline per probe.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct ReadinessSnapshot {
    /// Per-mode worker capacity: any healthy worker in IGW/single-pool modes,
    /// or the required prefill/decode pipeline roles meeting their configured
    /// thresholds in PD/EPD.
    pub workers_ready: bool,
    /// Tokenizer-autoload gate: every healthy gRPC/ZMQ worker's tokenizer is
    /// registered (`true` when autoload is disabled — the gateway does not
    /// manage tokenizers at all then).
    pub tokenizers_ready: bool,
    /// Degraded serving mode when the gateway stays ready without full EPD
    /// encode capacity (such as `DEGRADED_MODE_TEXT_ONLY`); `None` when
    /// serving at full capacity or when not ready.
    pub degraded_mode: Option<&'static str>,
    /// Number of healthy workers (reported in the ready response body).
    pub healthy_workers: usize,
    /// Total number of registered workers (reported in the ready response
    /// body).
    pub total_workers: usize,
    /// Models whose requests that forward media references worker-side media
    /// placement (`--mm-processing worker`) cannot serve: a worker of the model
    /// reports a vision encoder and no worker of it processes media references
    /// (`multimodal::models_without_media_processing`, over every registered
    /// worker: the capability is configuration, not health). Every such
    /// request is refused `no_media_ref_capable_worker`; the ready body names
    /// the models (and the change is logged once) rather than holding
    /// readiness, since the router still serves the model's text requests
    /// and every other model, and a probe that failed would take all of them
    /// out of rotation. Empty under the other placements.
    pub models_without_media_processing: Vec<String>,
    /// Per-role capacity details for PD/EPD modes.
    pub roles: Option<ReadinessRolesSnapshot>,
    /// One entry per served model, sorted by id: the gateway's predicates
    /// above applied to the model's own workers (reported in both bodies).
    pub models: Vec<ModelReadiness>,
}

/// One served model's readiness, the `models` section of the `/readiness`
/// body. The same predicates the gateway-level decision reads, over the
/// workers of this model alone: a Ready worker (one per role the PD/EPD mode
/// needs; the fleet-level thresholds stay the gateway's), then the tokenizer
/// of every healthy worker on the gRPC pipeline.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct ModelReadiness {
    pub model: String,
    pub ready: bool,
    /// Why the model is not ready (`no_healthy_worker`, `draining` when every
    /// worker of it drains, `no_healthy_prefill_worker` and its encode and
    /// decode siblings, `tokenizer_not_ready`); absent on a ready model.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reason: Option<&'static str>,
    pub healthy_workers: usize,
    pub total_workers: usize,
}

impl ModelReadiness {
    /// The entry for `model` from its workers (at least one: a model with
    /// none is not served and gets no entry), under the gateway's mode and
    /// tokenizer rule.
    ///
    /// `placement` holds the active pairing, overload-shed, and prefill
    /// load-affinity words that pair placement reads
    /// ([`PolicyRegistry::pd_pairing_mode`],
    /// [`WorkerRegistry::overload_shed_enabled`], and
    /// `LoadBalancingPolicy::balances_load_against_affinity`). A prepared-input
    /// pipeline or text pair is judged under them, so a model reads ready where
    /// its pairs are placed. With no policy spec they are the gateway's own
    /// settings. Under a spec they are the spec's own.
    fn derive(
        model: String,
        workers: &[Arc<dyn Worker>],
        router_config: &RouterConfig,
        placement: EpdPlacementPolicy,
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
        // The roles the mode needs a healthy worker of, with the reason a
        // model that lacks one reports. Under encode-prefill-decode the
        // encode role is asked of a model that has an encode worker
        // registered: routing asks for one only when a request carries
        // media, so a text-only model on that pipeline serves all of its
        // traffic on prefill and decode alone, and a model whose encode
        // pool is down still serves its text requests but is not whole.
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
        } else if matches!(router_config.mode, RoutingMode::EncodePrefillDecode { .. })
            && if router_config.is_sglang_epd() {
                if has_encode_worker() {
                    !prepared_pipeline_ready_for_policy(workers, placement)
                } else {
                    !sglang_epd_text_pair_ready(workers, placement)
                }
            } else {
                !non_sglang_epd_text_pair_ready(workers, placement)
            }
        {
            Some("no_compatible_epd_pipeline")
        } else if !router_config.disable_tokenizer_autoload
            && !workers
                .iter()
                .filter(|worker| {
                    worker.is_healthy() && worker.connection_mode().uses_grpc_pipeline()
                })
                .all(|worker| tokenizer_registered(worker.model_id()))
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

/// Shared O(1) probe state: the cached readiness snapshot plus the drain
/// flag. Handlers on the main listener and on the dedicated probe listener
/// read the same instance.
pub struct ProbeState {
    readiness: ArcSwap<ReadinessSnapshot>,
    inflight_tracker: Arc<InFlightRequestTracker>,
    /// The follower of a controller's worker list, where the gateway is
    /// under a controller: readiness waits for its first snapshot. It is
    /// held weakly. The dedicated listener keeps this state until the
    /// process exits, and the follower's task ends with its context.
    follower: Option<Weak<ListFollower>>,
    /// The policy registry of the gateway's own server, which the pairing
    /// mode in force is read off ([`Self::pairing_in_force`]). It is held
    /// weakly, as the follower is.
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
    /// Create probe state with an all-not-ready snapshot (matches the
    /// previous behaviour for an empty registry). The first recompute by
    /// the maintainer replaces it.
    pub fn new(inflight_tracker: Arc<InFlightRequestTracker>) -> Arc<Self> {
        Self::following(inflight_tracker, None, None)
    }

    /// [`Self::new`] over the follower of a controller's worker list, where
    /// the gateway is under a controller (`--grand-central-address`):
    /// readiness then waits for the follower's first snapshot
    /// ([`Self::readiness_response`]). And over the policy registry the
    /// gateway's routes read, for the pairing mode in force
    /// ([`Self::pairing_in_force`]). With neither it is [`Self::new`].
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

    /// The pairing mode in force, which a prepared-input pipeline is judged
    /// under: the policy registry's word, where a pair's route reads it at
    /// each request. A state that holds no registry, or whose registry went
    /// with its context, reads the word the configuration puts in force at
    /// a start. With no policy spec both are the gateway's own setting.
    fn pairing_in_force(&self, router_config: &RouterConfig) -> PdPairingMode {
        match self.policies.as_ref().and_then(Weak::upgrade) {
            Some(policies) => policies.pd_pairing_mode(),
            None => router_config.pd_pairing_in_force(),
        }
    }

    /// Whether `model`'s active prefill placement weighs load against cache
    /// affinity, matching the prefill overload lift in Classic (`placement.rs`)
    /// and Grand Central (`InProcess::lifts_prefills`).
    fn prefill_weighs_load(&self, model: &str, router_config: &RouterConfig) -> bool {
        if let Some(weighs) = self
            .policies
            .as_ref()
            .and_then(Weak::upgrade)
            .and_then(|policies| policies.prefill_weighs_load(model))
        {
            return weighs;
        }
        matches!(
            router_config.mode.get_prefill_policy(&router_config.policy),
            PolicyConfig::CacheAware { .. }
        )
    }

    /// Whether a gateway under a controller still waits for the first
    /// snapshot of the controller's worker list. Never under no controller.
    /// A follower that is gone went with its context: the gateway is
    /// stopping, and it waits on.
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
    ///
    /// This is the exact computation the `/readiness` handler used to run
    /// inline per probe (see `server::readiness` before #1694), relocated
    /// onto the maintainer task so probes become O(1) reads.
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

    /// Core of [`Self::recompute`] with the tokenizer lookup and the media
    /// placement injected, so tests can exercise the gating logic without
    /// loading real tokenizers or seeding the process-wide settings.
    ///
    /// A prepared-input pipeline is judged under the two words in force,
    /// read here where a pair's placement reads them: the pairing mode
    /// ([`Self::pairing_in_force`]) and the shed word of `worker_registry`.
    ///
    /// The workers come from the registry's immutable membership snapshot
    /// (the one the routing paths and the liveness sweep read): one pointer
    /// load while the fleet is stable, so the one-second checkpoint does not
    /// walk the worker map, lock its shards and clone every worker out of it
    /// when nothing has changed. Health and status are read live from each
    /// worker, as before.
    fn recompute_with(
        &self,
        worker_registry: &WorkerRegistry,
        router_config: &RouterConfig,
        tokenizer_registered: impl Fn(&str) -> bool,
        mm_processing: MmProcessingMode,
    ) {
        let workers = worker_registry.get_routing_workers();
        let healthy_workers: Vec<_> = workers.iter().filter(|w| w.is_healthy()).collect();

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

        // PD/EPD capacity gates take precedence over the IGW shortcut. Service
        // discovery automatically enables IGW, so checking IGW first would
        // silently reduce configured role thresholds back to "any healthy
        // worker" in the deployment mode that needs them most.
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
                // Keep encode telemetry in `roles.encode`, but gate gateway
                // readiness on prefill and decode so plain-text traffic keeps
                // flowing in degraded `text_only` mode when no encode worker
                // is healthy or registered.
                (
                    prefill.ready && decode.ready,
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
        // Hold readiness until every healthy gRPC and ZMQ worker's tokenizer
        // is registered — both ride the gRPC pipeline and speak tokens on the
        // wire. HTTP/proxy workers never autoload a local tokenizer and are
        // exempt; when autoload is disabled the gateway does not manage
        // tokenizers at all.
        let mut tokenizers_ready = router_config.disable_tokenizer_autoload
            || healthy_workers
                .iter()
                .filter(|w| w.connection_mode().uses_grpc_pipeline())
                .all(|w| tokenizer_registered(w.model_id()));

        // Under worker-side media placement, a model whose workers report a
        // vision encoder and none of which processes media references refuses
        // every request that forwards media references
        // (`no_media_ref_capable_worker`): the ready body names it, and the
        // change is said once, here, not per probe.
        // Readiness itself is not held on it: the router still serves the
        // model's text requests and every other model, and a failed probe
        // would take the whole pod out of rotation for all of them.
        let media_unserved = models_without_media_processing(mm_processing, &workers);

        // The per-model section, from the registry's model index (a worker
        // that serves several models counts for each); the gateway's own
        // wildcard id is not a model, and a model whose last worker left
        // between the two reads has no entry (the removal's own recompute
        // follows).
        let mut model_ids = worker_registry.get_models();
        model_ids.sort_unstable();
        let pairing = self.pairing_in_force(router_config);
        let overload_shed = worker_registry.overload_shed_enabled();
        let is_epd = matches!(router_config.mode, RoutingMode::EncodePrefillDecode { .. });
        let mut epd_full_ready = false;
        let mut epd_text_only_ready = false;
        let models: Vec<_> = model_ids
            .into_iter()
            .filter_map(|model| {
                let of_model = worker_registry.get_by_model(&model);
                if of_model.is_empty() {
                    return None;
                }
                let placement = EpdPlacementPolicy {
                    pairing,
                    overload_shed,
                    prefill_weighs_load: self.prefill_weighs_load(&model, router_config),
                };
                let is_wildcard = model == UNKNOWN_MODEL_ID;
                let entry = (!is_wildcard).then(|| {
                    ModelReadiness::derive(
                        model,
                        &of_model,
                        router_config,
                        placement,
                        &tokenizer_registered,
                    )
                });
                if entry
                    .as_ref()
                    .is_some_and(|e| e.reason == Some("tokenizer_not_ready"))
                {
                    tokenizers_ready = false;
                }
                if is_epd {
                    if router_config.is_sglang_epd() {
                        let has_encode = of_model
                            .iter()
                            .any(|worker| *worker.worker_type() == WorkerType::Encode);
                        // A model waiting solely on tokenizer autoload already has
                        // a compatible worker pipeline; only models with an encode
                        // worker count toward full EPD readiness.
                        let model_ready_for_workers = match &entry {
                            Some(entry) => {
                                entry.ready || entry.reason == Some("tokenizer_not_ready")
                            }
                            None => {
                                if has_encode {
                                    prepared_pipeline_ready_for_policy(&of_model, placement)
                                } else {
                                    sglang_epd_text_pair_ready(&of_model, placement)
                                }
                            }
                        };
                        if model_ready_for_workers {
                            if has_encode {
                                epd_full_ready = true;
                            }
                            epd_text_only_ready = true;
                        } else if !epd_text_only_ready
                            && sglang_epd_text_pair_ready(&of_model, placement)
                        {
                            epd_text_only_ready = true;
                        }
                    } else if non_sglang_epd_text_pair_ready(&of_model, placement) {
                        epd_text_only_ready = true;
                        if of_model.iter().any(|worker| {
                            *worker.worker_type() == WorkerType::Encode
                                && worker_admitted(worker.as_ref(), !placement.overload_shed)
                        }) {
                            epd_full_ready = true;
                        }
                    }
                }
                entry
            })
            .collect();

        let final_workers_ready =
            workers_ready && (!is_epd || epd_full_ready || epd_text_only_ready);
        let gateway_ready = final_workers_ready && tokenizers_ready;
        let encode_role = roles.and_then(|r| r.encode);
        let degraded_mode = if gateway_ready && is_epd && !epd_full_ready {
            Some(DEGRADED_MODE_TEXT_ONLY)
        } else {
            None
        };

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
            match (previous.degraded_mode, degraded_mode) {
                (None, Some(mode)) => {
                    warn!(
                        degraded_mode = mode,
                        healthy_encode = encode_role.map_or(0, |e| e.healthy_workers),
                        registered_encode = encode_role.map_or(0, |e| e.registered_workers),
                        "EPD readiness entered degraded mode ({mode}): no healthy compatible \
                         encode pipeline; plain-text requests remain served while multimodal \
                         requests return 503"
                    );
                }
                (Some(prev_mode), None) if gateway_ready => {
                    info!(
                        previous_degraded_mode = prev_mode,
                        healthy_encode = encode_role.map_or(0, |e| e.healthy_workers),
                        "EPD readiness recovered from degraded mode ({prev_mode}): healthy \
                         compatible encode pipeline is available"
                    );
                }
                (Some(prev_mode), None) => {
                    warn!(
                        previous_degraded_mode = prev_mode,
                        workers_ready = final_workers_ready,
                        tokenizers_ready,
                        healthy_prefill = roles.map_or(0, |r| r.prefill.healthy_workers),
                        healthy_decode = roles.map_or(0, |r| r.decode.healthy_workers),
                        "EPD readiness lost degraded mode ({prev_mode}): gateway is no longer ready"
                    );
                }
                (Some(prev_mode), Some(mode)) if prev_mode != mode => {
                    warn!(
                        previous_degraded_mode = prev_mode,
                        degraded_mode = mode,
                        "EPD readiness degraded mode changed from {prev_mode} to {mode}"
                    );
                }
                _ => {}
            }
        }

        self.readiness.store(Arc::new(ReadinessSnapshot {
            workers_ready: final_workers_ready,
            tokenizers_ready,
            degraded_mode,
            healthy_workers: healthy_workers.len(),
            total_workers: workers.len(),
            roles,
            models_without_media_processing: media_unserved,
            models,
        }));
    }

    /// Build the `/readiness` response from cached state only: one drain
    /// flag load plus one snapshot pointer load — no registry access.
    ///
    /// While draining, readiness reports not-ready with reason `"draining"`
    /// so load balancers stop routing new connections during shutdown
    /// (liveness intentionally stays OK). Under worker-side media placement,
    /// the ready body names models no worker processes media for under
    /// `models_without_media_processing`; status stays ready because the pod
    /// serves everything else. In EPD mode without a healthy compatible encode
    /// pipeline, the ready body adds `"degraded": true` and
    /// `"degraded_mode": "text_only"` while status stays ready for plain-text
    /// traffic. PD/EPD responses additionally expose the cached per-role
    /// capacity decision. Both bodies carry the per-model section (`models`).
    ///
    /// A gateway under a controller reports not-ready, behind the drain's
    /// answer, until its follower has taken a first snapshot of the
    /// controller's worker list (`NO_LIST_FROM_THE_CONTROLLER`): one more
    /// flag read, and none under no controller. The follower lays a snapshot's
    /// workers into the registry one after another, so the cached state can
    /// read ready over a part of the first list. The follower's word comes
    /// behind the whole of it.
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
        if self.waits_for_the_controllers_list() {
            return mark_probe(
                (
                    StatusCode::SERVICE_UNAVAILABLE,
                    Json(json!({
                        "status": "not ready",
                        "reason": NO_LIST_FROM_THE_CONTROLLER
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
            if let Some(degraded_mode) = snapshot.degraded_mode {
                body["degraded"] = json!(true);
                body["degraded_mode"] = json!(degraded_mode);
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

/// Body served by `/liveness` and `/health` on both listeners. Liveness
/// deliberately stays OK while draining: the process is healthy, it is
/// just not accepting new work.
pub fn liveness_response() -> Response {
    mark_probe((StatusCode::OK, "OK").into_response())
}

/// Attach the [`ProbeResponse`] logging marker: probe statuses (503 "not
/// ready" included) are expected states polled on a tight interval, and the
/// HTTP logging layer demotes marked responses to DEBUG.
fn mark_probe(mut response: Response) -> Response {
    response.extensions_mut().insert(ProbeResponse);
    response
}

/// Spawn the readiness maintainer: recomputes the snapshot on every
/// `WorkerRegistry` event (bursts coalesced into one recompute) and on a
/// checkpoint interval that catches what no event carries, which the doc of
/// `CHECKPOINT_INTERVAL` lists (a lagged broadcast recomputes in the event
/// arm itself). The loop runs on the caller's runtime — if that runtime is
/// starved the snapshot goes stale but probes still answer in O(1), which
/// is the failure mode we want (stale-but-served, never timed out).
///
/// The initial snapshot is computed synchronously, after subscribing (so no
/// event can fall between snapshot and subscription): workers registered
/// before this call are reflected the moment it returns.
///
/// The task holds the worker and tokenizer registries by [`Weak`] and
/// `upgrade()`s them each iteration, stopping the moment the owning server
/// drops them. Holding strong `Arc`s would form a reference cycle — the
/// registry owns the event `Sender`, so a task that also owned a registry
/// `Arc` would keep that `Sender` (and thus the whole registry graph and
/// `ProbeState`) alive for the entire process, never observing
/// `RecvError::Closed` and never exiting. That leak is invisible for a
/// single long-lived process but matters for tests and embedded callers that
/// create and drop servers. This task takes the Weak route since readiness
/// gates traffic and the fix is self-contained. `probe_state` stays a strong
/// `Arc` because the dedicated listener thread shares it and outlives the
/// maintainer.
pub fn spawn_readiness_maintainer(
    probe_state: Arc<ProbeState>,
    worker_registry: Arc<WorkerRegistry>,
    tokenizer_registry: Arc<TokenizerRegistry>,
    router_config: RouterConfig,
) -> JoinHandle<()> {
    // Subscribe before downgrading: the broadcast `Receiver` is independent
    // of the registry `Arc`, so it keeps delivering events (and reports
    // `Closed` once every `Sender` is gone) even though the task no longer
    // holds the registry strongly.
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
        // Recompute is idempotent, so a starved maintainer only needs one
        // catch-up tick, not the default `Burst` of backlogged ticks.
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

            // Stop once the owning server drops the registries: upgrading
            // fails, breaking the would-be reference cycle so the task and
            // the registries deallocate on teardown.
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

/// Drain every event already queued behind the one just received so a burst
/// collapses into a single recompute. The recompute reads live registry
/// state, so dropped/lagged event payloads are irrelevant.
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

// ── Dedicated probe listener ────────────────────────────────────────────

async fn probe_liveness() -> Response {
    liveness_response()
}

async fn probe_readiness(State(state): State<Arc<ProbeState>>) -> Response {
    state.readiness_response()
}

/// Minimal router for the dedicated probe listener: the three trivial probe
/// routes only (`health_generate` stays on the main listener — it proxies
/// to workers and is not an orchestrator probe), no middleware, no fallback
/// surprises beyond axum's default 404.
pub fn probe_router(probe_state: Arc<ProbeState>) -> Router {
    Router::new()
        .route("/liveness", get(probe_liveness))
        .route("/readiness", get(probe_readiness))
        .route("/health", get(probe_liveness))
        .with_state(probe_state)
}

/// Handle to a running dedicated probe listener and its OS thread, allowing
/// startup error paths to shut the listener down and wait for its socket to
/// close before returning.
///
/// Dropping this handle does NOT shut down the listener (so
/// [`start_probe_listener`] keeps running for process lifetime, and
/// `ObservabilityGuard::disarm` leaves probes alive across shutdown drain).
pub(crate) struct ProbeListenerHandle {
    handle: axum_server::Handle<SocketAddr>,
    thread: Option<std::thread::JoinHandle<()>>,
}

impl ProbeListenerHandle {
    /// Non-blocking shutdown signal used by `ObservabilityGuard::drop` as a
    /// best-effort fallback when the future is dropped without awaiting
    /// [`Self::shutdown`].
    pub(crate) fn request_shutdown(&self) {
        self.handle.shutdown();
    }

    /// Request shutdown and wait for the dedicated probe thread to exit so the
    /// bound socket is closed and immediately rebindable before returning.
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

/// Start the dedicated probe listener on `host:port`.
///
/// Binds synchronously so startup fails fast on port conflicts, then serves
/// the [`probe_router`] from a current-thread tokio runtime that drives the
/// event loop directly on its own OS thread (the `build_in_runtime`
/// pattern): probes keep answering even when every request-runtime worker is
/// busy, and the O(1) handlers never need extra worker threads. The thread
/// and runtime live until process exit — probes must stay answerable through
/// the whole drain window. `timeouts` bound a connection that carries no
/// request, as on the data listener. Returns the bound address (useful when
/// `port` is `0`).
pub fn start_probe_listener(
    host: &str,
    port: u16,
    probe_state: Arc<ProbeState>,
    timeouts: ConnectionTimeouts,
) -> Result<SocketAddr, String> {
    start_probe_listener_with_handle(host, port, probe_state, timeouts).map(|(addr, _)| addr)
}

/// Like [`start_probe_listener`], also returning a [`ProbeListenerHandle`] so
/// `server::startup_with` can shut down and join the probe listener thread if
/// a later startup step fails before serving begins.
pub(crate) fn start_probe_listener_with_handle(
    host: &str,
    port: u16,
    probe_state: Arc<ProbeState>,
    timeouts: ConnectionTimeouts,
) -> Result<(SocketAddr, ProbeListenerHandle), String> {
    // Parse host+port exactly like the main listener (server.rs), through the
    // shared bind-host rule: IPv6 with or without brackets (`::`, `[::]`,
    // `::1`), and a bad host is a hard error rather than a silent rebind to
    // 0.0.0.0 (which would hide a config typo and widen exposure). `port` may
    // be 0 here on purpose — the ephemeral-port tests bind through this path;
    // the config-sourced value is rejected for 0 at the validation layer.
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

/// Active placement words that govern EPD pair and pipeline admission in
/// readiness probes.
#[derive(Debug, Clone, Copy)]
pub(crate) struct EpdPlacementPolicy {
    pub pairing: PdPairingMode,
    pub overload_shed: bool,
    pub prefill_weighs_load: bool,
}

/// Filter `workers` belonging to `pool`.
fn collect_pool_workers(workers: &[Arc<dyn Worker>], pool: RoutingPool) -> Vec<&dyn Worker> {
    workers
        .iter()
        .map(Arc::as_ref)
        .filter(|w| pool.matches(*w))
        .collect()
}

/// Whether `worker` is admitted under `lift`: either currently available or,
/// when `lift` is true, vetoed by overload thresholds alone.
fn worker_admitted(worker: &dyn Worker, lift: bool) -> bool {
    worker.is_available() || (lift && overload::vetoed_by_overload_alone(worker))
}

/// Compute pool-level overload lift flags `(lift_prefill, lift_decode)` for
/// `prefills` and `decodes`, matching pair placement in `placement.rs` and
/// `grand_central`:
///
/// - Under `overload_shed`, overload is never lifted on either side.
/// - Otherwise, if every statically pairable prefill (`pairs.prefill`) or
///   every decode in `decodes` is unavailable, the all-vetoed pool fallback
///   lifts overload on both sides; otherwise overload is lifted on prefills
///   only when the active prefill policy weighs load against affinity.
fn pd_overload_lifts(
    prefills: &[&dyn Worker],
    decodes: &[&dyn Worker],
    wire: PdWire,
    placement: EpdPlacementPolicy,
) -> (bool, bool) {
    if placement.overload_shed {
        return (false, false);
    }
    let prefill_all_vetoed = !prefills.iter().any(|p| {
        p.is_available()
            && decodes.iter().any(|d| {
                wire.mismatch(p.pd_pairing(), d.pd_pairing(), placement.pairing)
                    .is_none()
            })
    });
    let decode_all_vetoed = !decodes.iter().any(|d| d.is_available());
    let any_side_all_vetoed = prefill_all_vetoed || decode_all_vetoed;
    (
        any_side_all_vetoed || placement.prefill_weighs_load,
        any_side_all_vetoed,
    )
}

/// Whether `worker` is routable under `relaxed_pair`'s liveness fallback tier
/// (`placement.rs:2727`): healthy, circuit breaker closed, and not overloaded
/// when `overload_shed` is enabled.
fn worker_routable_for_liveness_fallback(worker: &dyn Worker, overload_shed: bool) -> bool {
    overload::routable_but_for_veto(worker) && !(overload_shed && worker.is_overloaded())
}

/// Whether `prefills` and `decodes` on `wire` trigger `relaxed_pair`'s
/// all-vetoed liveness fallback (`placement.rs:2677, 2726-2728`): at least one
/// side (statically pairable prefills or all decodes) has no available worker
/// and is not both all-overloaded and shedding.
fn liveness_fallback_applies(
    prefills: &[&dyn Worker],
    decodes: &[&dyn Worker],
    wire: PdWire,
    placement: EpdPlacementPolicy,
) -> bool {
    let pool_all_vetoed_for_liveness = |pool: &[&dyn Worker]| -> bool {
        let mut routable = pool
            .iter()
            .copied()
            .filter(|w| overload::routable_but_for_veto(*w))
            .peekable();
        if routable.peek().is_none() {
            return false;
        }
        let mut any_available = false;
        let mut all_overloaded = true;
        for w in routable {
            if w.is_available() {
                any_available = true;
            }
            if !w.is_overloaded() {
                all_overloaded = false;
            }
        }
        !any_available && !(placement.overload_shed && all_overloaded)
    };
    let paired_prefills: Vec<&dyn Worker> = prefills
        .iter()
        .copied()
        .filter(|p| {
            decodes.iter().any(|d| {
                wire.mismatch(p.pd_pairing(), d.pd_pairing(), placement.pairing)
                    .is_none()
            })
        })
        .collect();
    pool_all_vetoed_for_liveness(&paired_prefills) || pool_all_vetoed_for_liveness(decodes)
}

/// Whether `workers` hold an admitted, wire-compatible plain-text P/D pair for
/// a non-SGLang EPD model under `placement` (checking both gRPC and HTTP wires
/// with the same pool-level overload and liveness fallbacks as pair placement).
fn non_sglang_epd_text_pair_ready(
    workers: &[Arc<dyn Worker>],
    placement: EpdPlacementPolicy,
) -> bool {
    [PdWire::Grpc, PdWire::Http].into_iter().any(|wire| {
        let (prefill_pool, decode_pool) = wire.pools();
        let all_prefills = collect_pool_workers(workers, prefill_pool);
        let all_decodes = collect_pool_workers(workers, decode_pool);
        let (lift_prefill, lift_decode) =
            pd_overload_lifts(&all_prefills, &all_decodes, wire, placement);
        let normal_or_overload = all_prefills
            .iter()
            .copied()
            .filter(|p| worker_admitted(*p, lift_prefill))
            .any(|p| {
                all_decodes
                    .iter()
                    .copied()
                    .filter(|d| worker_admitted(*d, lift_decode))
                    .any(|d| {
                        wire.mismatch(p.pd_pairing(), d.pd_pairing(), placement.pairing)
                            .is_none()
                    })
            });
        if normal_or_overload {
            return true;
        }
        liveness_fallback_applies(&all_prefills, &all_decodes, wire, placement)
            && all_prefills
                .iter()
                .copied()
                .filter(|p| worker_routable_for_liveness_fallback(*p, placement.overload_shed))
                .any(|p| {
                    all_decodes
                        .iter()
                        .copied()
                        .filter(|d| {
                            worker_routable_for_liveness_fallback(*d, placement.overload_shed)
                        })
                        .any(|d| {
                            wire.mismatch(p.pd_pairing(), d.pd_pairing(), placement.pairing)
                                .is_none()
                        })
                })
    })
}

/// Whether `prefill` and `decode` are statically compatible for plain-text
/// SGLang EPD pairing under `mode`.
///
/// A bare pair requires neither worker to advertise `sglang_prepared` (so a
/// malformed `sglang_prepared` label that failed to parse cannot masquerade
/// as a bare worker); a prepared pair requires [`prepared_input::pd_pair_fits`].
/// Both cases must pass [`PdWire::mismatch`] on `PdWire::Grpc`, enforcing
/// matching known runtimes and `sglang_prepared_key` even under
/// `PdPairingMode::Off`.
fn sglang_epd_text_pair_compatible(
    prefill: &dyn Worker,
    decode: &dyn Worker,
    mode: PdPairingMode,
) -> bool {
    let cap_compatible = match (prefill.prepared_input(), decode.prepared_input()) {
        (None, None) => {
            !prefill
                .metadata()
                .spec
                .labels
                .contains_key(prepared_input::CAPABILITY_LABEL)
                && !decode
                    .metadata()
                    .spec
                    .labels
                    .contains_key(prepared_input::CAPABILITY_LABEL)
        }
        (Some(_), Some(_)) => prepared_input::pd_pair_fits(prefill, decode),
        _ => false,
    };
    cap_compatible
        && PdWire::Grpc
            .mismatch(prefill.pd_pairing(), decode.pd_pairing(), mode)
            .is_none()
}

/// Whether the admitted workers hold one prepared-input pipeline: an encoder, a prefill
/// and a decode under the contracts, the pairing rule and the overload fallback that
/// request placement applies.
#[cfg(test)]
pub(crate) fn prepared_pipeline_ready(
    workers: &[Arc<dyn Worker>],
    mode: PdPairingMode,
    overload_shed: bool,
) -> bool {
    prepared_pipeline_ready_for_policy(
        workers,
        EpdPlacementPolicy {
            pairing: mode,
            overload_shed,
            prefill_weighs_load: false,
        },
    )
}

/// Whether the admitted workers hold one prepared-input pipeline under the
/// active [`EpdPlacementPolicy`].
///
/// Mirrors multimodal EPD placement (`worker_selection.rs`): overload lifting
/// on prefill/decode is evaluated over the subset of P/D workers compatible
/// with the candidate encoder pool (`prepared_input::compatible`), so bare or
/// contract-incompatible workers cannot suppress overload fallback for a
/// compatible pipeline. Tries available encoders first and, when shedding is
/// disabled, falls back to overload-vetoed encoders.
fn prepared_pipeline_ready_for_policy(
    workers: &[Arc<dyn Worker>],
    placement: EpdPlacementPolicy,
) -> bool {
    let all_encoders: Vec<&dyn Worker> = collect_pool_workers(workers, RoutingPool::GrpcEncode)
        .into_iter()
        .filter(|w| w.prepared_input().is_some())
        .collect();
    let all_prefills = collect_pool_workers(workers, RoutingPool::GrpcPrefill);
    let all_decodes = collect_pool_workers(workers, RoutingPool::GrpcDecode);

    let pipeline_with_encoders = |encoders: &[&dyn Worker]| -> bool {
        if encoders.is_empty() {
            return false;
        }
        let compatible_prefills: Vec<&dyn Worker> = all_prefills
            .iter()
            .copied()
            .filter(|p| encoders.iter().any(|e| prepared_input::compatible(*e, *p)))
            .collect();
        let compatible_decodes: Vec<&dyn Worker> = all_decodes
            .iter()
            .copied()
            .filter(|d| encoders.iter().any(|e| prepared_input::compatible(*e, *d)))
            .collect();
        let (lift_prefill, lift_decode) = pd_overload_lifts(
            &compatible_prefills,
            &compatible_decodes,
            PdWire::Grpc,
            placement,
        );
        let prefills: Vec<&dyn Worker> = compatible_prefills
            .into_iter()
            .filter(|p| worker_admitted(*p, lift_prefill))
            .collect();
        let decodes: Vec<&dyn Worker> = compatible_decodes
            .into_iter()
            .filter(|d| worker_admitted(*d, lift_decode))
            .collect();
        prepared_input::pipeline_ready(encoders, &prefills, &decodes, placement.pairing)
    };

    let available_encoders: Vec<&dyn Worker> = all_encoders
        .iter()
        .copied()
        .filter(|w| w.is_available())
        .collect();
    if pipeline_with_encoders(&available_encoders) {
        return true;
    }
    if placement.overload_shed {
        return false;
    }
    // Placement adds the overloaded encoders' P/D beside the available
    // encoders' (`eligible`, `worker_selection.rs:4372-4376`): an available
    // prefill an available encoder feeds still cancels the lift, so judge the
    // union.
    let fallback_encoders: Vec<&dyn Worker> = all_encoders
        .into_iter()
        .filter(|w| w.is_available() || overload::vetoed_by_overload_alone(*w))
        .collect();
    pipeline_with_encoders(&fallback_encoders)
}

/// Whether `workers` hold one plain-text prefill/decode pair for an SGLang EPD
/// model under `placement`.
///
/// Applies pool-level overload and liveness admission (`pd_overload_lifts` and
/// `liveness_fallback_applies`) matching request placement, then evaluates each
/// admitted gRPC `(prefill, decode)` pair independently via
/// `sglang_epd_text_pair_compatible`. Evaluating per admitted pair keeps mixed
/// bare/prepared rollouts consistent while rejecting half-configured pairs,
/// malformed `sglang_prepared` labels, mixed gRPC runtimes, and incompatible
/// prepared contracts.
pub(crate) fn sglang_epd_text_pair_ready(
    workers: &[Arc<dyn Worker>],
    placement: EpdPlacementPolicy,
) -> bool {
    let all_prefills = collect_pool_workers(workers, RoutingPool::GrpcPrefill);
    let all_decodes = collect_pool_workers(workers, RoutingPool::GrpcDecode);
    let (lift_prefill, lift_decode) =
        pd_overload_lifts(&all_prefills, &all_decodes, PdWire::Grpc, placement);
    let normal_or_overload = all_prefills
        .iter()
        .copied()
        .filter(|p| worker_admitted(*p, lift_prefill))
        .any(|p| {
            all_decodes
                .iter()
                .copied()
                .filter(|d| worker_admitted(*d, lift_decode))
                .any(|d| sglang_epd_text_pair_compatible(p, d, placement.pairing))
        });
    if normal_or_overload {
        return true;
    }
    liveness_fallback_applies(&all_prefills, &all_decodes, PdWire::Grpc, placement)
        && all_prefills
            .iter()
            .copied()
            .filter(|p| worker_routable_for_liveness_fallback(*p, placement.overload_shed))
            .any(|p| {
                all_decodes
                    .iter()
                    .copied()
                    .filter(|d| worker_routable_for_liveness_fallback(*d, placement.overload_shed))
                    .any(|d| sglang_epd_text_pair_compatible(p, d, placement.pairing))
            })
}

#[cfg(test)]
#[path = "../../tests/unit/server/health/tests.rs"]
mod tests;
