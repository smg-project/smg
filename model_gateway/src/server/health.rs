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
//! Under SGLang's prepared-input encode-prefill-decode, a model with an encode
//! worker is ready when at least one reachable binding holds a compatible
//! pipeline (`no_compatible_epd_pipeline` otherwise, respecting pairing mode,
//! overload shedding, prefill load weighting, and binding label selectors), and
//! a model without an encode worker must hold an admitted compatible
//! prefill/decode pair. Under the other encode-prefill-decode runtimes, a
//! model likewise reports `no_compatible_epd_pipeline` when it lacks an
//! admitted pipeline (with encode workers) or wire-compatible prefill/decode
//! pair (without encode workers); models under a `pd-pair` policy binding remain
//! ready in `models` whenever their prefill/decode pair is admitted while the
//! gateway stays in `"text_only"` degraded mode.
//!
//! At the gateway level, encode-prefill-decode stays ready (`200 OK`) in
//! degraded `"text_only"` mode whenever healthy prefill and decode pools meet
//! their configured thresholds and at least one model holds an admitted,
//! wire-compatible prefill/decode pair across reachable bindings, even when no
//! reachable EPD binding can serve an available (or non-shed overloaded) encode
//! worker feeding a compatible pair. Plain-text requests continue to be served
//! on prefill and decode while multimodal requests return `503`.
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
    collections::HashSet,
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
    pd::{
        encode::{self, EncodeHandoff},
        prepared_input::{self, CAPABILITY_LABEL},
    },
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
    policies::{EpdBindingCheck, PolicyRegistry},
    routers::{
        common::{
            overload,
            pair_index::{PdPairIndex, PdWire},
            placement,
            snapshot::{ModelWorkerSnapshot, RoutingPool, WorkerRegistry, WorkerRegistryExt},
        },
        grpc::{
            common::stages::encoder_feeds,
            multimodal::{
                encoder_takes_ref_handoff, mm_settings, models_without_media_processing,
                worker_accepts_media_refs, worker_language_model_only,
            },
        },
    },
    server::{connection_timeouts::ConnectionTimeouts, http_acceptor},
};

/// How often the maintainer re-derives readiness from the registry even
/// without worker events. This bounds the staleness of what no event
/// carries (tokenizer registrations and removals, the pairing mode and shed
/// word in force, and any pushed Grand Central policy spec) and is
/// deliberately shorter than the metrics collectors' 3s checkpoint: readiness
/// gates traffic, so a flip should land within one probe interval.
const CHECKPOINT_INTERVAL: Duration = Duration::from_secs(1);

/// The reason `/readiness` gives while a gateway under a controller has
/// taken no first snapshot of the controller's worker list.
pub(crate) const NO_LIST_FROM_THE_CONTROLLER: &str =
    "no worker list from the controller yet (--grand-central-address)";

/// The reason `/readiness` gives while the engine waits for a first count
/// of gateways.
pub(crate) const NO_COUNT_OF_GATEWAYS: &str =
    "no count of gateways yet for `share: auto` (the mesh, --router-selector or the controller)";

/// Degraded serving mode reported by `/readiness` when an EPD gateway has
/// healthy compatible prefill/decode capacity for plain-text traffic but no
/// healthy compatible encode pipeline for multimodal traffic.
pub(crate) const DEGRADED_MODE_TEXT_ONLY: &str = "text_only";

/// Result of one readiness evaluation. Field semantics are identical to the
/// values the `/readiness` handler used to compute inline per probe.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct ReadinessSnapshot {
    /// Per-mode worker capacity: any healthy worker in IGW/single-pool modes,
    /// the required prefill/decode role thresholds in PD, and in EPD those
    /// role thresholds plus at least one model holding an admitted,
    /// wire-compatible prefill/decode pair (and prepared-input compatible
    /// under SGLang) or full EPD pipeline.
    pub workers_ready: bool,
    /// Tokenizer-autoload gate: every healthy gRPC/ZMQ worker's tokenizer is
    /// registered (`true` when autoload is disabled — the gateway does not
    /// manage tokenizers at all then).
    pub tokenizers_ready: bool,
    /// Degraded serving mode when the gateway stays ready without full EPD
    /// encode capacity (for example `"text_only"`); `None` when serving at
    /// full capacity or when not ready.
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
    /// decode siblings, `no_compatible_epd_pipeline`, `tokenizer_not_ready`);
    /// absent on a ready model.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reason: Option<&'static str>,
    pub healthy_workers: usize,
    pub total_workers: usize,
}

/// Active placement parameters shared across per-model and gateway EPD
/// readiness checks during one recompute pass.
#[derive(Clone, Copy)]
struct EpdReadinessContext<'a> {
    pairing: PdPairingMode,
    shed: bool,
    policies: Option<&'a PolicyRegistry>,
    default_prefill_weighs_load: bool,
}

impl<'a> EpdReadinessContext<'a> {
    fn binding_checks(
        &self,
        model: &str,
        snapshot: &ModelWorkerSnapshot,
        sglang_epd: bool,
    ) -> (
        Arc<PdPairIndex>,
        Option<Arc<PdPairIndex>>,
        Vec<EpdBindingCheck>,
    ) {
        match self.policies {
            Some(policies) => policies.epd_binding_checks(model, snapshot, self.shed, sglang_epd),
            None => (
                snapshot.pd_pairs(PdWire::Grpc, self.pairing),
                (!sglang_epd).then(|| snapshot.pd_pairs(PdWire::Http, self.pairing)),
                vec![EpdBindingCheck::classic(
                    self.default_prefill_weighs_load,
                    self.shed,
                )],
            ),
        }
    }
}

/// Precomputed per-model EPD readiness results shared between `ModelReadiness`
/// and gateway-level degraded-mode aggregation.
#[derive(Clone, Copy)]
struct EpdModelStatus {
    full_ready: bool,
    text_ready: bool,
    pipeline_entry_ready: bool,
    needs_encode_role: bool,
}

impl ModelReadiness {
    /// The entry for `model` from its workers (at least one: a model with
    /// none is not served and gets no entry), under the gateway's mode,
    /// active EPD binding evaluation (`epd_status`), and tokenizer rule.
    fn derive(
        model: String,
        workers: &[Arc<dyn Worker>],
        router_config: &RouterConfig,
        epd_status: Option<EpdModelStatus>,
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
        let epd_needs_encode = epd_status.is_none_or(|s| s.needs_encode_role);
        let epd_pipeline_ready = epd_status.is_some_and(|s| s.pipeline_entry_ready);
        let has_encode_worker = epd_needs_encode
            && workers
                .iter()
                .any(|worker| *worker.worker_type() == WorkerType::Encode);
        let roles_needed: &[(WorkerType, &'static str)] = match &router_config.mode {
            RoutingMode::PrefillDecode { .. } => &[PREFILL, DECODE],
            RoutingMode::EncodePrefillDecode { .. } if has_encode_worker => {
                &[ENCODE, PREFILL, DECODE]
            }
            RoutingMode::EncodePrefillDecode { .. } => &[PREFILL, DECODE],
            RoutingMode::Regular { .. }
            | RoutingMode::OpenAI { .. }
            | RoutingMode::Anthropic { .. }
            | RoutingMode::Gemini { .. } => &[],
        };
        let is_epd = matches!(router_config.mode, RoutingMode::EncodePrefillDecode { .. });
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
        } else if is_epd && !epd_pipeline_ready {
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
    /// mode in force and the wait for a count are read off. It is held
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
    /// and the wait for a count. With neither it is [`Self::new`].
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
    /// A prepared-input pipeline is judged under the pairing mode, shed word,
    /// and policy spec in force (`router_config`, `worker_registry`, and
    /// [`PolicyRegistry`]), matching placement.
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
        // wildcard id is omitted from `snapshot.models` while still counted
        // toward aggregate EPD readiness, and a model whose last worker left
        // between the two reads has no entry (the removal's own recompute
        // follows).
        let mut model_ids = worker_registry.get_models();
        model_ids.sort_unstable();
        let policies = self.policies.as_ref().and_then(Weak::upgrade);
        let pairing = router_config.pd_pairing_in_force();
        let default_prefill_weighs_load = matches!(
            router_config.mode.get_prefill_policy(&router_config.policy),
            PolicyConfig::CacheAware { .. }
        );
        let shed = worker_registry.overload_shed_enabled();
        let epd = EpdReadinessContext {
            pairing,
            shed,
            policies: policies.as_deref(),
            default_prefill_weighs_load,
        };
        let is_epd = matches!(router_config.mode, RoutingMode::EncodePrefillDecode { .. });
        let mut epd_full_ready = false;
        let mut epd_text_ready = false;
        let models: Vec<_> = model_ids
            .into_iter()
            .filter_map(|model| {
                let snapshot = worker_registry.model_routing_snapshot(&model)?;
                let of_model: &[Arc<dyn Worker>] = snapshot.as_ref();
                if of_model.is_empty() {
                    return None;
                }
                let is_wildcard = model == UNKNOWN_MODEL_ID;
                let epd_status = is_epd.then(|| {
                    epd_model_status(&model, &snapshot, router_config, epd, mm_processing)
                });
                let entry = (!is_wildcard).then(|| {
                    ModelReadiness::derive(
                        model.clone(),
                        of_model,
                        router_config,
                        epd_status,
                        &tokenizer_registered,
                    )
                });
                if entry
                    .as_ref()
                    .is_some_and(|e| e.reason == Some("tokenizer_not_ready"))
                {
                    tokenizers_ready = false;
                }
                if let Some(status) = epd_status {
                    let entry_roles_ready = entry.as_ref().map_or_else(
                        || {
                            let has_healthy = |role: WorkerType| {
                                of_model
                                    .iter()
                                    .any(|w| w.is_healthy() && *w.worker_type() == role)
                            };
                            has_healthy(WorkerType::Encode)
                                && has_healthy(WorkerType::Prefill)
                                && has_healthy(WorkerType::Decode)
                        },
                        |e| e.ready || e.reason == Some("tokenizer_not_ready"),
                    );
                    if status.full_ready && entry_roles_ready {
                        epd_full_ready = true;
                        epd_text_ready = true;
                    } else {
                        epd_text_ready |= status.text_ready;
                    }
                }
                entry
            })
            .collect();

        let workers_ready = workers_ready && (!is_epd || epd_full_ready || epd_text_ready);
        let gateway_ready = workers_ready && tokenizers_ready;
        let degraded_mode =
            (gateway_ready && is_epd && !epd_full_ready).then_some(DEGRADED_MODE_TEXT_ONLY);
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
            let encode_role = roles.and_then(|r| r.encode);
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
                        workers_ready,
                        tokenizers_ready,
                        healthy_prefill = roles.map_or(0, |r| r.prefill.healthy_workers),
                        healthy_decode = roles.map_or(0, |r| r.decode.healthy_workers),
                        "EPD readiness lost degraded mode ({prev_mode}): gateway is no longer ready"
                    );
                }
                _ => {}
            }
        }

        self.readiness.store(Arc::new(ReadinessSnapshot {
            workers_ready,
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
    /// flag read, and none under no controller; so does a wait for a count
    /// of gateways (`NO_COUNT_OF_GATEWAYS`). The follower lays a snapshot's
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
                    // and removals, pairing/shed words, and pushed policy specs.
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

/// Whether the admitted workers hold one prepared-input pipeline: an encoder, a prefill
/// and a decode under the contracts, the pairing rule and the overload fallback that
/// request placement applies.
#[cfg(test)]
pub(crate) fn prepared_pipeline_ready(
    workers: &[Arc<dyn Worker>],
    mode: PdPairingMode,
    overload_shed: bool,
) -> bool {
    let admitted: Vec<&dyn Worker> = workers
        .iter()
        .map(Arc::as_ref)
        .filter(|w| w.is_available() || (!overload_shed && overload::vetoed_by_overload_alone(*w)))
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

/// Evaluates plain-text pair, full EPD recovery, and `ModelReadiness` pipeline
/// status for one model across all reachable policy bindings.
fn epd_model_status(
    model: &str,
    snapshot: &ModelWorkerSnapshot,
    router_config: &RouterConfig,
    epd: EpdReadinessContext<'_>,
    mm_processing: MmProcessingMode,
) -> EpdModelStatus {
    let sglang_epd = router_config.is_sglang_epd();
    let (grpc_pairs, http_pairs, checks) = epd.binding_checks(model, snapshot, sglang_epd);
    if checks.is_empty() {
        return EpdModelStatus {
            full_ready: false,
            text_ready: false,
            pipeline_entry_ready: false,
            needs_encode_role: true,
        };
    }
    let workers: &[Arc<dyn Worker>] = snapshot.as_ref();
    let has_encode = workers
        .iter()
        .any(|w| *w.worker_type() == WorkerType::Encode);
    let grpc_encode = snapshot.pool(RoutingPool::GrpcEncode);
    let pair_fits_text =
        |p: &dyn Worker, d: &dyn Worker| !sglang_epd || sglang_epd_text_pair_contracts_fit(p, d);
    let grpc_media_refs = !sglang_epd
        && match mm_processing {
            MmProcessingMode::Router => false,
            MmProcessingMode::Worker => true,
            MmProcessingMode::Auto => workers
                .iter()
                .filter(|w| *w.worker_type() == WorkerType::Encode)
                .all(|w| {
                    encoder_takes_ref_handoff(w.as_ref()) && worker_accepts_media_refs(w.as_ref())
                }),
        };

    let mut text_ready = false;
    let mut full_ready = false;
    let mut pipeline_entry_ready = false;
    let mut pd_pair_admitted = false;

    for check in &checks {
        let has_url = |s: &Option<HashSet<String>>, w: &dyn Worker| {
            s.as_ref().is_none_or(|a| a.contains(w.url()))
        };
        let p_allow = |w: &dyn Worker| has_url(&check.grpc_prefill_allowed, w);
        let d_allow = |w: &dyn Worker| has_url(&check.grpc_decode_allowed, w);

        let grpc_text_ok = grpc_pairs.can_pair()
            && check.overload_modes().any(|mode| {
                placement::has_admitted_pd_pair(
                    &grpc_pairs,
                    check.shed,
                    mode,
                    p_allow,
                    d_allow,
                    pair_fits_text,
                )
            });
        let http_text_ok = http_pairs
            .as_deref()
            .filter(|p| p.can_pair())
            .is_some_and(|http| {
                check.overload_modes().any(|mode| {
                    placement::has_admitted_pd_pair(
                        http,
                        check.shed,
                        mode,
                        |w| has_url(&check.http_prefill_allowed, w),
                        |w| has_url(&check.http_decode_allowed, w),
                        |_, _| true,
                    )
                })
            });
        let binding_text_ok = grpc_text_ok || http_text_ok;
        text_ready |= binding_text_ok;

        if !has_encode {
            if !check.places_encode {
                pd_pair_admitted |= binding_text_ok;
            }
            pipeline_entry_ready |= binding_text_ok;
            continue;
        }

        let grpc_full_ok = |require_sglang_refs: bool| -> bool {
            if !grpc_pairs.can_pair() || grpc_encode.is_empty() {
                return false;
            }
            let e_allow = |w: &dyn Worker| has_url(&check.grpc_encode_allowed, w);
            let offer_ok = |w: &dyn Worker, allow_push_on_sglang: bool| {
                let refs_ok = if sglang_epd {
                    !require_sglang_refs || worker_accepts_media_refs(w)
                } else {
                    !grpc_media_refs || worker_accepts_media_refs(w)
                };
                !worker_language_model_only(w)
                    && refs_ok
                    && match encode::encode_handoff(w.metadata().spec.runtime_type) {
                        Some(EncodeHandoff::PreparedInput) => w.prepared_input().is_some_and(|c| {
                            encode::prepared_contract(c, WorkerType::Encode).is_some()
                        }),
                        Some(EncodeHandoff::Push) => {
                            (!sglang_epd || allow_push_on_sglang)
                                && encode::ec_role(&w.metadata().spec.labels, "ec_producer")
                        }
                        Some(EncodeHandoff::Rendezvous) => !sglang_epd && !grpc_media_refs,
                        None => false,
                    }
            };
            let fed_open_pair = |encs: &[&Arc<dyn Worker>]| {
                let open =
                    |w: &dyn Worker| w.is_available() || overload::vetoed_by_overload_alone(w);
                grpc_pairs
                    .prefill
                    .iter()
                    .zip(&grpc_pairs.partners)
                    .any(|(p, ds)| {
                        open(p.as_ref())
                            && encs.iter().any(|e| encoder_feeds(e.as_ref(), p.as_ref()))
                            && ds.iter().any(|d| {
                                d.metadata().spec.runtime_type == p.metadata().spec.runtime_type
                                    && open(d.as_ref())
                                    && encs.iter().any(|e| encoder_feeds(e.as_ref(), d.as_ref()))
                            })
                    })
            };
            let feeds = |pool: &[&Arc<dyn Worker>], w: &dyn Worker| {
                pool.iter().any(|e| encoder_feeds(e.as_ref(), w))
            };
            let e_open = |w: &dyn Worker, ignores: bool| {
                w.is_available() || (ignores && overload::vetoed_by_overload_alone(w))
            };
            let encs = |scoped: bool, open_with: bool, ignores: bool| -> Vec<&Arc<dyn Worker>> {
                grpc_encode
                    .iter()
                    .filter(|w| {
                        (!scoped || e_allow(w.as_ref()))
                            && offer_ok(w.as_ref(), false)
                            && if open_with {
                                e_open(w.as_ref(), ignores)
                            } else {
                                overload::vetoed_by_overload_alone(w.as_ref())
                            }
                    })
                    .collect()
            };
            let is_gc = check.is_grand_central();
            check
                .epd_overload_modes()
                .any(|(mode, encode_ignores_overload)| {
                    let try_encs =
                        |p_extra: Option<&[&Arc<dyn Worker>]>,
                         p_encs: &[&Arc<dyn Worker>],
                         d_encs: &[&Arc<dyn Worker>],
                         fit_encs: &[&Arc<dyn Worker>]| {
                            let p_ok = |w: &dyn Worker| {
                                p_allow(w)
                                    && feeds(p_encs, w)
                                    && p_extra.is_none_or(|extra| feeds(extra, w))
                            };
                            let d_ok = |w: &dyn Worker| d_allow(w) && feeds(d_encs, w);
                            let fits = |p: &dyn Worker, d: &dyn Worker| {
                                (sglang_epd
                                    || encode::encode_handoff(p.metadata().spec.runtime_type)
                                        != Some(EncodeHandoff::PreparedInput))
                                    && fit_encs.iter().any(|e| {
                                        encoder_feeds(e.as_ref(), p) && encoder_feeds(e.as_ref(), d)
                                    })
                                    && pair_fits_text(p, d)
                            };
                            placement::has_admitted_pd_pair(
                                &grpc_pairs,
                                check.shed,
                                mode,
                                p_ok,
                                d_ok,
                                fits,
                            )
                        };
                    let avail = encs(true, true, encode_ignores_overload);
                    let overloaded = if check.shed || encode_ignores_overload {
                        Vec::new()
                    } else {
                        encs(true, false, false)
                    };
                    if !is_gc {
                        if avail.is_empty() {
                            return !overloaded.is_empty()
                                && try_encs(None, &overloaded, &overloaded, &overloaded);
                        }
                        if overloaded.is_empty() || fed_open_pair(&avail) {
                            return try_encs(None, &avail, &avail, &avail);
                        }
                        let mut all = overloaded;
                        all.extend_from_slice(&avail);
                        return try_encs(None, &all, &all, &all);
                    }

                    let pass1 = if avail.is_empty() {
                        let gc_blocked = grpc_encode.iter().any(|w| {
                            e_allow(w.as_ref())
                                && e_open(w.as_ref(), encode_ignores_overload)
                                && offer_ok(w.as_ref(), true)
                        });
                        if gc_blocked || overloaded.is_empty() {
                            return false;
                        }
                        &overloaded
                    } else {
                        &avail
                    };
                    let all_enc: Vec<_> = grpc_encode.iter().collect();
                    if try_encs(None, pass1, &all_enc, pass1) {
                        return true;
                    }
                    let raw_avail = encs(false, true, false);
                    let mut raw_overloaded = if epd.shed {
                        Vec::new()
                    } else {
                        encs(false, false, false)
                    };
                    let raw_encs: &[&Arc<dyn Worker>] = if raw_avail.is_empty() {
                        if raw_overloaded.is_empty() {
                            return false;
                        }
                        &raw_overloaded
                    } else if raw_overloaded.is_empty() || fed_open_pair(&raw_avail) {
                        &raw_avail
                    } else {
                        raw_overloaded.extend_from_slice(&raw_avail);
                        &raw_overloaded
                    };
                    try_encs(Some(raw_encs), pass1, raw_encs, pass1)
                })
        };

        if check.places_encode {
            let full = grpc_full_ok(true);
            full_ready |= full;
            pipeline_entry_ready |= full || (sglang_epd && grpc_full_ok(false));
        } else {
            pd_pair_admitted |= binding_text_ok;
            pipeline_entry_ready |= binding_text_ok;
        }
    }

    let needs_encode_role = !pd_pair_admitted && checks.iter().any(|c| c.places_encode);
    EpdModelStatus {
        full_ready,
        text_ready,
        pipeline_entry_ready,
        needs_encode_role,
    }
}

/// Whether `prefill` and `decode` (already wire- and pairing-compatible in
/// [`ModelWorkerSnapshot::pd_pairs`]) align on SGLang prepared-input contracts:
/// prepared workers must pass [`prepared_input::pd_pair_fits`], and bare
/// workers must neither mix with prepared workers nor carry an unparsable
/// [`CAPABILITY_LABEL`] label.
fn sglang_epd_text_pair_contracts_fit(prefill: &dyn Worker, decode: &dyn Worker) -> bool {
    match (prefill.prepared_input(), decode.prepared_input()) {
        (Some(_), Some(_)) => prepared_input::pd_pair_fits(prefill, decode),
        (None, None) => {
            !prefill
                .metadata()
                .spec
                .labels
                .contains_key(CAPABILITY_LABEL)
                && !decode.metadata().spec.labels.contains_key(CAPABILITY_LABEL)
        }
        (Some(_), None) | (None, Some(_)) => false,
    }
}

#[cfg(test)]
#[path = "../../tests/unit/server/health/tests.rs"]
mod tests;
