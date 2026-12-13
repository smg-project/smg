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
//!    tokenizer changes and first load reports. A lagged broadcast also
//!    triggers a recompute.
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
    collections::{HashMap, HashSet},
    net::SocketAddr,
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc, Weak,
    },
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
use parking_lot::Mutex;
use serde::Serialize;
use serde_json::json;
use smg_worker::{
    identity::basic::{Worker, WorkerType},
    pd::prepared_input,
    registry::{
        event::{Standing, WorkerEvent},
        worker_model_ids,
    },
    runtime::RoutingState,
};
use tokio::{
    sync::broadcast::{
        error::{RecvError, TryRecvError},
        Receiver,
    },
    task::JoinHandle,
    time::Instant,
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
        common::snapshot::{RoutingPool, WorkerRegistry, WorkerRegistryExt},
        grpc::multimodal::{mm_settings, models_without_media_processing},
    },
    server::{connection_timeouts::ConnectionTimeouts, http_acceptor},
};

/// Recheck tokenizers, load reports, pairing and shedding even without worker events.
const CHECKPOINT_INTERVAL: Duration = Duration::from_secs(1);
const FIRST_REPORT_WAIT: Duration = Duration::from_secs(30);

/// Whether `healthy`, out of the registered `workers`, meets the gateway's
/// worker thresholds, with the per-role counts of a PD or EPD gateway.
fn roles_ready(
    router_config: &RouterConfig,
    workers: &[Arc<dyn Worker>],
    healthy: &[&Arc<dyn Worker>],
) -> (bool, Option<ReadinessRolesSnapshot>) {
    let role_snapshot = |worker_type: WorkerType, threshold: ReadinessRoleConfig| {
        let registered_workers = workers
            .iter()
            .filter(|worker| *worker.worker_type() == worker_type)
            .count();
        let healthy_count = healthy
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
    match &router_config.mode {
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
                encode.ready && prefill.ready && decode.ready,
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
        | RoutingMode::Gemini { .. } => (!healthy.is_empty(), None),
    }
}

/// Whether every one of the `healthy` workers that rides the gRPC pipeline
/// has its tokenizer registered, or the gateway manages no tokenizers.
fn tokenizers_ready(
    router_config: &RouterConfig,
    healthy: &[&Arc<dyn Worker>],
    tokenizer_registered: &impl Fn(&str) -> bool,
) -> bool {
    router_config.disable_tokenizer_autoload
        || healthy
            .iter()
            .filter(|w| w.connection_mode().uses_grpc_pipeline())
            .all(|w| tokenizer_registered(w.model_id()))
}

/// The reason `/readiness` gives while a gateway under a controller has
/// taken no first snapshot of the controller's worker list.
pub(crate) const NO_LIST_FROM_THE_CONTROLLER: &str =
    "no worker list from the controller yet (--grand-central-address)";

/// The reason `/readiness` gives while the engine waits for a first count
/// of gateways.
pub(crate) const NO_COUNT_OF_GATEWAYS: &str =
    "no count of gateways yet for `share: auto` (the mesh, --router-selector or the controller)";

/// Result of one readiness evaluation. Field semantics are identical to the
/// values the `/readiness` handler used to compute inline per probe.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct ReadinessSnapshot {
    /// Per-mode worker capacity: any healthy worker in IGW/single-pool modes,
    /// or every pipeline role meeting its configured threshold in PD/EPD.
    pub workers_ready: bool,
    /// Tokenizer-autoload gate: every healthy gRPC/ZMQ worker's tokenizer is
    /// registered (`true` when autoload is disabled — the gateway does not
    /// manage tokenizers at all then).
    pub tokenizers_ready: bool,
    /// Only startup waits for reports. Worker and tokenizer checks continue.
    pub startup_complete: bool,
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
/// of every healthy worker on the gRPC pipeline and any required load reports.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct ModelReadiness {
    pub model: String,
    pub ready: bool,
    /// Why the model is not ready (`no_healthy_worker`, `draining` when every
    /// worker of it drains, `no_healthy_prefill_worker` and its encode and
    /// decode siblings, `tokenizer_not_ready`, `load_report_not_kept`).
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
    /// `pairing` and `shed` are the two words a pair's placement reads now:
    /// the pairing mode ([`PolicyRegistry::pd_pairing_mode`]) and whether a
    /// pool whose every worker is vetoed is refused
    /// ([`WorkerRegistry::overload_shed_enabled`]). A prepared-input
    /// pipeline is judged under them, so a model reads ready where its
    /// pairs are placed. With no policy spec they are the gateway's two
    /// settings. Under a spec they are the spec's own.
    ///
    /// `state_at` gives each worker's routing state: its live one for the
    /// live entry, its status and overload veto at an earlier moment for
    /// [`batch_left_readiness`]. Health counts and the pipeline check read it.
    fn derive(
        model: String,
        workers: &[Arc<dyn Worker>],
        router_config: &RouterConfig,
        pairing: PdPairingMode,
        shed: bool,
        tokenizer_registered: &impl Fn(&str) -> bool,
        state_at: &impl Fn(&dyn Worker) -> RoutingState,
    ) -> Self {
        let healthy = |worker: &dyn Worker| state_at(worker).healthy;
        let healthy_of = |role: Option<WorkerType>| {
            workers
                .iter()
                .filter(|worker| {
                    healthy(worker.as_ref())
                        && role.is_none_or(|role| *worker.worker_type() == role)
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
        } else if router_config.is_sglang_epd()
            && has_encode_worker()
            && !pipeline_ready_judging_by(workers, pairing, shed, state_at)
        {
            Some("no_compatible_epd_pipeline")
        } else if !router_config.disable_tokenizer_autoload
            && !workers
                .iter()
                .filter(|worker| {
                    healthy(worker.as_ref()) && worker.connection_mode().uses_grpc_pipeline()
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
    /// When workers and tokenizers last became ready: startup waits for
    /// first load reports at most [`FIRST_REPORT_WAIT`] from then, however
    /// many workers join later. It restarts when workers or tokenizers stop
    /// being ready, seen by a recompute or inside a batch of events
    /// ([`Self::restart_first_report_bound`]).
    ready_since: Mutex<Option<Instant>>,
    /// Startup completed for good, written only by a recompute
    /// ([`Self::startup_latched`]) and never cleared.
    latched: AtomicBool,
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
            ready_since: Mutex::new(None),
            latched: AtomicBool::new(false),
            inflight_tracker,
            follower: follower.map(Arc::downgrade),
            policies: policies.map(Arc::downgrade),
        })
    }

    fn startup_ready(
        &self,
        healthy: &[&Arc<dyn Worker>],
        mut indexed: HashMap<usize, Vec<String>>,
        models: &mut [ModelReadiness],
        otherwise_ready: bool,
    ) -> bool {
        let Some(engine) = self
            .policies
            .as_ref()
            .and_then(Weak::upgrade)
            .and_then(|p| p.engine())
        else {
            return otherwise_ready;
        };
        let workers: Vec<_> = healthy
            .iter()
            .copied()
            .filter(|worker| !RoutingPool::External.matches(worker.as_ref()))
            // Placement lends admission only the encoders it can pick.
            .filter(|worker| {
                *worker.worker_type() != WorkerType::Encode
                    || RoutingPool::GrpcEncode.matches(worker.as_ref())
            })
            .map(|worker| {
                let models = indexed
                    .remove(&Arc::as_ptr(worker).addr())
                    .unwrap_or_default();
                (worker, models)
            })
            .collect();
        // One bound for the whole fleet: a worker that joins late gets what is
        // left of it, and once it runs out every missing report is late at
        // once, so startup completes and each late worker is named once.
        let late = {
            let mut since = self.ready_since.lock();
            if otherwise_ready {
                since.get_or_insert_with(Instant::now).elapsed() >= FIRST_REPORT_WAIT
            } else {
                *since = None;
                false
            }
        };
        let mut waiting = HashSet::new();
        engine.missing_load_reports(workers, |worker, models| {
            if late {
                warn!(worker = %worker.redacted_url(), "first load report is late");
            } else {
                waiting.extend(models);
            }
        });
        for model in models {
            if model.ready && waiting.contains(&model.model) {
                model.ready = false;
                model.reason = Some("load_report_not_kept");
            }
        }
        otherwise_ready && waiting.is_empty()
    }

    /// Whether startup has completed for good. A recompute records it, once
    /// it finds startup complete while the gateway does not wait for a first
    /// count of gateways or the bound on first reports has run out, and
    /// nothing clears it: a later reload that waits for a count holds
    /// `/readiness` on the count alone.
    ///
    /// While a count is awaited `/readiness` answers 503 whatever the
    /// snapshot says, so each recompute judges the reports of the workers
    /// then, and a worker that replaces a reported one is waited for when the
    /// count arrives. `/readiness` answers ready only once a recompute has
    /// recorded completion, so a snapshot taken before the count never
    /// answers for a worker that joined since. Only a recompute records the
    /// bound's end: the events
    /// queued ahead of it are still replayed, so an outage just before the
    /// bound ran out restarts it.
    fn startup_latched(&self) -> bool {
        self.latched.load(Ordering::Acquire)
    }

    fn awaits_hosts(&self) -> bool {
        let policies = self.policies.as_ref().and_then(Weak::upgrade);
        let engine = policies.and_then(|policies| policies.engine());
        engine.is_some_and(|engine| engine.awaits_hosts())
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

    /// Restart the bound on first load reports when the fleet was out of
    /// readiness at some moment inside a batch of events, or when events
    /// were lost. The maintainer folds a batch into one recompute, which sees
    /// only the batch's end, so an outage inside the batch would otherwise
    /// keep the old start ([`batch_left_readiness`]). Nothing to do once
    /// startup completed (the bound is read only before), nor before the
    /// bound has started (a restart only clears it).
    fn restart_first_report_bound(
        &self,
        batch: &EventBatch,
        worker_registry: &WorkerRegistry,
        router_config: &RouterConfig,
        tokenizer_registered: impl Fn(&str) -> bool,
    ) {
        if self.startup_latched() || self.ready_since.lock().is_none() {
            return;
        }
        let outage = batch.lagged
            || batch_left_readiness(
                &batch.events,
                worker_registry,
                router_config,
                self.pairing_in_force(router_config),
                &tokenizer_registered,
            );
        if outage {
            *self.ready_since.lock() = None;
        }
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
        let (workers_ready, roles) = roles_ready(router_config, &workers, &healthy_workers);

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
        let tokenizers_ready =
            tokenizers_ready(router_config, &healthy_workers, &tokenizer_registered);

        // Under worker-side media placement, a model whose workers report a
        // vision encoder and none of which processes media references refuses
        // every request that forwards media references
        // (`no_media_ref_capable_worker`): the ready body names it, and the
        // change is said once, here, not per probe.
        // Readiness itself is not held on it: the router still serves the
        // model's text requests and every other model, and a failed probe
        // would take the whole pod out of rotation for all of them.
        let media_unserved = models_without_media_processing(mm_processing, &workers);

        let started = {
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
            self.startup_latched()
        };

        // A card refresh can drop a model that the index still routes to this worker.
        let mut indexed: HashMap<_, Vec<String>> = HashMap::new();
        let mut model_ids = worker_registry.get_models();
        model_ids.sort_unstable();
        let pairing = self.pairing_in_force(router_config);
        let shed = worker_registry.overload_shed_enabled();
        let mut models: Vec<_> = model_ids
            .into_iter()
            .filter(|model| model != UNKNOWN_MODEL_ID)
            .filter_map(|model| {
                let of_model = worker_registry.get_by_model(&model);
                if !started {
                    for worker in of_model.iter() {
                        indexed
                            .entry(Arc::as_ptr(worker).addr())
                            .or_default()
                            .push(model.clone());
                    }
                }
                (!of_model.is_empty()).then(|| {
                    ModelReadiness::derive(
                        model,
                        &of_model,
                        router_config,
                        pairing,
                        shed,
                        &tokenizer_registered,
                        &|worker: &dyn Worker| worker.routing_state(),
                    )
                })
            })
            .collect();

        let workers_ready =
            workers_ready && (!router_config.is_sglang_epd() || models.iter().any(|m| m.ready));
        let startup_complete = started
            || self.startup_ready(
                &healthy_workers,
                indexed,
                &mut models,
                workers_ready && tokenizers_ready,
            );
        if startup_complete
            && !started
            && (!self.awaits_hosts()
                || self
                    .ready_since
                    .lock()
                    .is_some_and(|since| since.elapsed() >= FIRST_REPORT_WAIT))
        {
            self.latched.store(true, Ordering::Release);
        }
        self.readiness.store(Arc::new(ReadinessSnapshot {
            workers_ready,
            tokenizers_ready,
            startup_complete,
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
    /// serves everything else. PD/EPD responses additionally expose the
    /// cached per-role capacity decision. Both bodies carry the per-model
    /// section (`models`).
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
        // A snapshot taken while the count was awaited may read startup
        // complete without the latch; once the count arrives, only the next
        // recompute, which judges the workers then, may answer ready.
        if snapshot.workers_ready
            && snapshot.tokenizers_ready
            && snapshot.startup_complete
            && self.startup_latched()
        {
            let mut body = json!({
                "status": "ready",
                "healthy_workers": snapshot.healthy_workers,
                "total_workers": snapshot.total_workers
            });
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
            let reason = if !snapshot.workers_ready {
                "insufficient healthy workers"
            } else if !snapshot.tokenizers_ready {
                "tokenizer not yet registered"
            } else {
                "load report not yet kept"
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
            let mut batch = None;
            // Events first: when queued events and a due checkpoint are both
            // ready, the recompute must follow the events' restart of the
            // bound. Every event iteration recomputes too, so the checkpoint
            // is never starved.
            tokio::select! {
                biased;
                event = rx.recv() => {
                    match event {
                        Ok(event) => {
                            let mut events = EventBatch::keeping(
                                !probe_state.startup_latched(),
                            );
                            events.note(event);
                            drain_pending(&mut rx, &mut events);
                            batch = Some(events);
                        }
                        Err(RecvError::Lagged(n)) => {
                            warn!("readiness maintainer lagged by {n} worker events, recomputing");
                            let mut events = EventBatch::keeping(false);
                            events.lagged = true;
                            batch = Some(events);
                        }
                        Err(RecvError::Closed) => {
                            debug!("worker broadcast closed, readiness maintainer stopping");
                            break;
                        }
                    }
                }
                _ = checkpoint.tick() => {
                    // Recheck state that has no worker event.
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
            if let Some(batch) = &batch {
                probe_state.restart_first_report_bound(batch, &workers, &router_config, |model| {
                    tokenizers.get(model).is_some()
                });
            }
            probe_state.recompute(&workers, &tokenizers, &router_config);
        }
    })
}

/// The events of one batch, in order, kept only while startup is
/// incomplete, or `lagged` when events were lost.
#[derive(Debug)]
struct EventBatch {
    keep: bool,
    events: Vec<WorkerEvent>,
    lagged: bool,
}

impl EventBatch {
    fn keeping(keep: bool) -> Self {
        Self {
            keep,
            events: Vec::new(),
            lagged: false,
        }
    }

    fn note(&mut self, event: WorkerEvent) {
        if self.keep {
            self.events.push(event);
        }
    }
}

/// Whether the fleet was out of readiness at some moment inside the batch of
/// `events`. The registry holds the batch's end, which the recompute judges;
/// undoing the events from the last back gives each earlier moment, and
/// each is judged by the recompute's rule: the role thresholds, the
/// tokenizers, and under SGLang EPD a model that holds a compatible
/// pipeline.
///
/// Each member carries what it had at the moment: whether its status was
/// Ready, and the models it was indexed under (the live index for a member
/// of the end, its own model list for one that left). A worker replaced or
/// removed takes the status and overload veto its event read before the
/// change ([`Standing`]), since both can change then without an event of
/// their own. The circuit breaker, the liveness veto and the overload veto
/// of a worker no such event names are read live.
fn batch_left_readiness(
    events: &[WorkerEvent],
    worker_registry: &WorkerRegistry,
    router_config: &RouterConfig,
    pairing: PdPairingMode,
    tokenizer_registered: &impl Fn(&str) -> bool,
) -> bool {
    struct Member {
        worker: Arc<dyn Worker>,
        healthy: bool,
        /// The overload veto an event read, else `None`: read live.
        overloaded: Option<bool>,
        models: Vec<String>,
    }
    let epd = router_config.is_sglang_epd();
    let mut indexed: HashMap<usize, Vec<String>> = HashMap::new();
    if epd {
        for model in worker_registry.get_models() {
            for worker in worker_registry.get_by_model(&model).iter() {
                indexed
                    .entry(Arc::as_ptr(worker).addr())
                    .or_default()
                    .push(model.clone());
            }
        }
    }
    let mut fleet: HashMap<usize, Member> = worker_registry
        .get_routing_workers()
        .iter()
        .map(|w| {
            let addr = Arc::as_ptr(w).addr();
            let member = Member {
                worker: Arc::clone(w),
                healthy: w.is_healthy(),
                overloaded: None,
                models: indexed.remove(&addr).unwrap_or_default(),
            };
            (addr, member)
        })
        .collect();
    let enter = |fleet: &mut HashMap<usize, Member>, worker: &Arc<dyn Worker>, before: Standing| {
        let models = if epd {
            worker_model_ids(worker)
        } else {
            Vec::new()
        };
        fleet.insert(
            Arc::as_ptr(worker).addr(),
            Member {
                worker: Arc::clone(worker),
                healthy: before.status == WorkerStatus::Ready,
                overloaded: Some(before.overloaded),
                models,
            },
        );
    };
    let shed = worker_registry.overload_shed_enabled();
    for event in events.iter().rev() {
        match event {
            WorkerEvent::Registered { worker, .. } => {
                fleet.remove(&Arc::as_ptr(worker).addr());
            }
            WorkerEvent::Removed { worker, before, .. } => enter(&mut fleet, worker, *before),
            WorkerEvent::Replaced {
                old, new, before, ..
            } => {
                fleet.remove(&Arc::as_ptr(new).addr());
                enter(&mut fleet, old, *before);
            }
            WorkerEvent::StatusChanged {
                worker, old_status, ..
            } => {
                if let Some(member) = fleet.get_mut(&Arc::as_ptr(worker).addr()) {
                    member.healthy = *old_status == WorkerStatus::Ready;
                }
            }
        }
        let workers: Vec<_> = fleet.values().map(|m| Arc::clone(&m.worker)).collect();
        let healthy: Vec<_> = fleet
            .values()
            .filter(|m| m.healthy)
            .map(|m| &m.worker)
            .collect();
        let ready = roles_ready(router_config, &workers, &healthy).0
            && tokenizers_ready(router_config, &healthy, tokenizer_registered)
            && (!epd || {
                let state_then = |worker: &dyn Worker| {
                    let live = worker.routing_state();
                    let then = fleet.get(&std::ptr::from_ref(worker).addr());
                    RoutingState {
                        healthy: then.is_some_and(|m| m.healthy),
                        overloaded: then.and_then(|m| m.overloaded).unwrap_or(live.overloaded),
                        ..live
                    }
                };
                let models: HashSet<&str> = fleet
                    .values()
                    .flat_map(|m| m.models.iter().map(String::as_str))
                    .filter(|model| *model != UNKNOWN_MODEL_ID)
                    .collect();
                models.into_iter().any(|model| {
                    let members: Vec<_> = fleet
                        .values()
                        .filter(|m| m.models.iter().any(|of| of == model))
                        .map(|m| Arc::clone(&m.worker))
                        .collect();
                    ModelReadiness::derive(
                        model.to_owned(),
                        &members,
                        router_config,
                        pairing,
                        shed,
                        tokenizer_registered,
                        &state_then,
                    )
                    .ready
                })
            });
        if !ready {
            return true;
        }
    }
    false
}

/// Drain every event already queued behind the one just received so a burst
/// collapses into a single recompute. The recompute reads live registry
/// state, which shows only the burst's end, so the drain keeps each drained
/// event (or notes that events were lost to lag), for
/// [`ProbeState::restart_first_report_bound`].
fn drain_pending(rx: &mut Receiver<WorkerEvent>, batch: &mut EventBatch) {
    loop {
        match rx.try_recv() {
            Ok(event) => batch.note(event),
            Err(TryRecvError::Empty | TryRecvError::Closed) => break,
            Err(TryRecvError::Lagged(n)) => {
                warn!("readiness maintainer lagged by {n} worker events while draining");
                batch.lagged = true;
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

/// [`pipeline_ready_judging_by`] with each worker's live routing state: the
/// form the placement tests ask.
#[cfg(test)]
pub(crate) fn prepared_pipeline_ready(
    workers: &[Arc<dyn Worker>],
    mode: PdPairingMode,
    overload_shed: bool,
) -> bool {
    pipeline_ready_judging_by(workers, mode, overload_shed, &|w: &dyn Worker| {
        w.routing_state()
    })
}

/// Whether the admitted workers hold one prepared-input pipeline: an encoder, a prefill
/// and a decode under the contracts, the pairing rule and the overload fallback that
/// request placement applies. `state_at` gives each worker's routing state, so a
/// moment inside an event batch is judged by the state the worker had then
/// ([`batch_left_readiness`]).
fn pipeline_ready_judging_by(
    workers: &[Arc<dyn Worker>],
    mode: PdPairingMode,
    overload_shed: bool,
    state_at: &impl Fn(&dyn Worker) -> RoutingState,
) -> bool {
    let admitted: Vec<&dyn Worker> = workers
        .iter()
        .map(|w| w.as_ref())
        .filter(|w| {
            let state = state_at(*w);
            state.eligible()
                || (!overload_shed && state.overloaded && state.eligible_ignoring_overload())
        })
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
