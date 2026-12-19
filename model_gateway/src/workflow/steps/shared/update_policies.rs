//! Unified policy update step.

use std::sync::{Arc, Weak};

use async_trait::async_trait;
use smg_worker::{
    identity::basic::{ConnectionMode, RuntimeType, Worker},
    kv_events::SubscriptionKind,
};
use tracing::{debug, warn};
use wfaas::{
    StepExecutor, StepResult, WorkflowContext, WorkflowData, WorkflowError, WorkflowResult,
};

use crate::{
    app_context::AppContext,
    policies::{kv_index::event_monitor::KvEventMonitor, PolicyRegistry},
    routers::common::snapshot::{WorkerMonitor, WorkerRegistry},
    workflow::data::{require_app_context, WorkerRegistrationData},
};

fn desired_kv_stream_kind(
    worker: &Arc<dyn Worker>,
    worker_monitor: Option<&WorkerMonitor>,
    needs_kv_events: bool,
) -> Option<SubscriptionKind> {
    if *worker.connection_mode() == ConnectionMode::Http {
        return None;
    }
    if needs_kv_events && *worker.connection_mode() == ConnectionMode::Grpc {
        Some(SubscriptionKind::Events)
    } else {
        worker_monitor
            .is_some_and(|loads| loads.loads_wanted(std::slice::from_ref(worker)))
            .then_some(SubscriptionKind::Loads)
    }
}

/// Start the worker's stream on the KV event monitor, or restart it for the object given
/// when the registry replaced the worker in place.
///
/// The stream follows the policy that places the worker (the role's policy for a prefill,
/// decode or encode worker, not the model's): KV events into the model's index under a policy
/// that reads the index (`needs_kv_events`), load records alone otherwise, when the worker
/// monitor wants loads at all (always by default; `WorkerMonitor::loads_wanted`). gRPC streams
/// events; direct ZMQ streams load records only. A worker that streams nothing still tells
/// the monitor, which ends the stream a former object has under the URL (nothing else on the
/// replace path stops it). A registration and an update that rebuilt the worker both come
/// here, so they cannot choose differently. The monitor reads the registry under its slot
/// lock before it stops or starts anything, so a worker removed or replaced again while the
/// add waited for an old task to end gets no stream.
pub(crate) async fn start_kv_stream(
    app_context: &AppContext,
    worker: &Arc<dyn Worker>,
    needs_kv_events: bool,
) {
    let Some(monitor) = app_context.kv_event_monitor.as_ref() else {
        return;
    };
    let mut generation = app_context.policy_registry.spec_generation();
    let kind = desired_kv_stream_kind(
        worker,
        app_context.worker_monitor.as_deref(),
        needs_kv_events,
    );
    match kind {
        Some(kind) => monitor.on_worker_added(worker, kind).await,
        None => monitor.on_worker_added_without_stream(worker).await,
    }
    // Reconcile if a concurrent spec hot-reload landed before or during this call.
    if app_context.policy_registry.spec_generation() != generation
        || app_context
            .policy_registry
            .worker_needs_kv_events(worker.as_ref())
            != needs_kv_events
    {
        loop {
            generation = app_context.policy_registry.spec_generation();
            reconcile_kv_stream(
                &app_context.policy_registry,
                monitor,
                app_context.worker_monitor.as_deref(),
                worker,
            )
            .await;
            if app_context.policy_registry.spec_generation() == generation {
                break;
            }
        }
    }
}

/// Reconcile `worker`'s KV/load stream with the policy currently in force.
async fn reconcile_kv_stream(
    policies: &PolicyRegistry,
    monitor: &KvEventMonitor,
    worker_monitor: Option<&WorkerMonitor>,
    worker: &Arc<dyn Worker>,
) {
    let needs_kv_events = policies.worker_needs_kv_events(worker.as_ref());
    let kind = desired_kv_stream_kind(worker, worker_monitor, needs_kv_events);
    monitor.reconcile_worker(worker, kind).await;
}

/// Reconcile registered workers' KV/load streams with the active policy,
/// retiring obsolete event streams before opening new ones so a policy shift
/// between sides of a model does not transiently exhaust its KV-index cap.
pub(crate) async fn reconcile_kv_streams(
    policies: &PolicyRegistry,
    workers: &WorkerRegistry,
    monitor: &KvEventMonitor,
    worker_monitor: Option<&WorkerMonitor>,
) {
    loop {
        let generation = policies.spec_generation();
        let mut candidates = workers.get_all_with_ids();
        monitor.retire_unheld().await;
        if policies.spec_generation() != generation {
            continue;
        }
        // Reconcile the workers that need no Events stream first, so their
        // downgrades free index rows, then recheck the queued Events candidates
        // so one removed or replaced mid-sweep frees its row before any open.
        // This ends: candidates never grow, and another pass runs only after
        // one that dropped a candidate, or once (`revalidated`) after one that
        // saw a replacement and dropped none. A candidate that changes after
        // its last recheck can still open ahead of a stale row (#13255).
        let mut revalidated = false;
        while !candidates.is_empty() && policies.spec_generation() == generation {
            let before = candidates.len();
            let mut replaced_any = false;
            let mut next = Vec::new();
            for (id, worker) in candidates {
                if policies.spec_generation() != generation {
                    break;
                }
                let Some(current) = workers.get(&id) else {
                    monitor.on_worker_removed(worker.url()).await;
                    continue;
                };
                let replaced = !std::ptr::addr_eq(Arc::as_ptr(&current), Arc::as_ptr(&worker));
                let needs = policies.worker_needs_kv_events(current.as_ref());
                let kind = desired_kv_stream_kind(&current, worker_monitor, needs);
                if kind == Some(SubscriptionKind::Events) {
                    if replaced {
                        monitor.on_worker_removed(worker.url()).await;
                        replaced_any = true;
                    }
                    next.push((id, current));
                } else {
                    monitor.reconcile_worker(&current, kind).await;
                    if !workers.get(&id).is_some_and(|now| {
                        std::ptr::addr_eq(Arc::as_ptr(&now), Arc::as_ptr(&current))
                    }) {
                        monitor.on_worker_removed(worker.url()).await;
                    }
                }
            }
            candidates = next;
            if candidates.len() < before {
                revalidated = false;
            } else if replaced_any && !revalidated {
                revalidated = true;
            } else {
                break;
            }
        }
        if policies.spec_generation() != generation {
            continue;
        }
        for (id, queued) in candidates {
            if policies.spec_generation() != generation {
                break;
            }
            match workers.get(&id) {
                Some(current) => {
                    reconcile_kv_stream(policies, monitor, worker_monitor, &current).await;
                    if !workers.get(&id).is_some_and(|now| {
                        std::ptr::addr_eq(Arc::as_ptr(&now), Arc::as_ptr(&current))
                    }) {
                        monitor.on_worker_removed(queued.url()).await;
                    }
                }
                None => monitor.on_worker_removed(queued.url()).await,
            }
        }
        if policies.spec_generation() == generation {
            break;
        }
    }
}

/// Spawns one task per policy registry that reconciles existing workers' KV/load
/// streams whenever the active policy changes on a standalone gateway. Exits
/// automatically when the registry drops.
pub(crate) fn spawn_spec_stream_reconciler(
    policies: &Arc<PolicyRegistry>,
    workers: &Arc<WorkerRegistry>,
    monitor: &Arc<KvEventMonitor>,
    worker_monitor: Option<&Arc<WorkerMonitor>>,
) {
    if !policies.claim_spec_reconciler() {
        return;
    }
    let mut changes = policies.subscribe_spec_changes();
    let policies = Arc::downgrade(policies);
    let workers = Arc::downgrade(workers);
    let monitor = Arc::downgrade(monitor);
    let worker_monitor = worker_monitor.map(Arc::downgrade);
    #[expect(
        clippy::disallowed_methods,
        reason = "ends when PolicyRegistry drops its watch sender; no shutdown join required"
    )]
    tokio::spawn(async move {
        while changes.changed().await.is_ok() {
            let _ = changes.borrow_and_update();
            let (Some(policies), Some(workers), Some(monitor)) =
                (policies.upgrade(), workers.upgrade(), monitor.upgrade())
            else {
                break;
            };
            let worker_monitor = worker_monitor.as_ref().and_then(Weak::upgrade);
            reconcile_kv_streams(&policies, &workers, &monitor, worker_monitor.as_deref()).await;
        }
    });
}

/// Updates the policy registry for registered workers: local workers (same model, possibly
/// DP-aware) and external workers (a different model per worker).
pub struct UpdatePoliciesStep;

impl UpdatePoliciesStep {
    /// Logs when cache_aware routing runs degraded: the raw ZMQ wire carries no KV-event
    /// stream, so a ZMQ worker under cache_aware is routed by the approximate radix tree
    /// alone. That is intended, but not silently.
    fn warn_on_cache_aware_without_kv_events(
        model_id: &str,
        worker: &Arc<dyn Worker>,
        cache_aware: bool,
    ) {
        if cache_aware && *worker.connection_mode() == ConnectionMode::Zmq {
            warn!(
                "cache_aware policy for model {model_id} includes ZMQ worker {}: the ZMQ \
                 transport has no KV-event stream, so cache tracking for it falls back to the \
                 approximate prefix tree",
                worker.redacted_url()
            );
        }
    }

    /// Warns on prefill/decode configuration conflicts, comparing the model's first worker
    /// of each side.
    fn check_worker_conflicts(model_id: &str, workers: &[Arc<dyn Worker>]) {
        // One walk of the model's workers, ending where both sides are found.
        let mut prefill = None;
        let mut decode = None;
        for worker in workers {
            let mode = worker.metadata().spec.labels.get("disaggregation_mode");
            match mode.map(String::as_str) {
                Some("prefill") if prefill.is_none() => prefill = Some(worker),
                Some("decode") if decode.is_none() => decode = Some(worker),
                _ => continue,
            }
            if prefill.is_some() && decode.is_some() {
                break;
            }
        }

        if let (Some(pw), Some(dw)) = (prefill, decode) {
            let pl = &pw.metadata().spec.labels;
            let dl = &dw.metadata().spec.labels;

            // SGLang's prefill side follows the room under the engine's default method (`auto`)
            // as under `follow_bootstrap_room`. The decode side is then free in width and
            // method: each request's room names the prefill rank, and the decode side places
            // the request itself.
            let method = pl.get("load_balance_method").map(String::as_str);
            let sglang = pw.metadata().spec.runtime_type == RuntimeType::Sglang;
            let follows_room =
                method == Some("follow_bootstrap_room") || (sglang && method == Some("auto"));
            let decode_side_is_free = sglang && follows_room;

            let keys_to_check = ["tp_size", "dp_size", "load_balance_method"];

            for key in keys_to_check {
                if decode_side_is_free && matches!(key, "dp_size" | "load_balance_method") {
                    continue;
                }
                let p_val = pl.get(key);
                let d_val = dl.get(key);
                if p_val != d_val {
                    warn!(
                        "Model {} has conflicting {}: prefill={:?}, decode={:?}",
                        model_id, key, p_val, d_val
                    );
                }
            }

            let prefill_ranks = pl.get("dp_size").and_then(|s| s.parse::<usize>().ok());
            if prefill_ranks.is_some_and(|ranks| ranks > 1) && !follows_room {
                warn!(
                    "Model {} has dp_size > 1 but load_balance_method is not 'follow_bootstrap_room' on prefill workers. This may cause rank mismatch in disaggregated mode.",
                    model_id
                );
            }
        }
    }
}

#[async_trait]
impl<D: WorkerRegistrationData + WorkflowData> StepExecutor<D> for UpdatePoliciesStep {
    async fn execute(&self, context: &mut WorkflowContext<D>) -> WorkflowResult<StepResult> {
        let app_context = require_app_context(context.data.get_app_context())?.clone();

        let workers = context
            .data
            .get_actual_workers()
            .ok_or_else(|| WorkflowError::ContextValueNotFound("workers".to_string()))?;

        let labels = context
            .data
            .get_labels()
            .ok_or_else(|| WorkflowError::ContextValueNotFound("labels".to_string()))?;

        let policy_hint = labels.get("policy").map(|s| s.as_str());

        Self::register(&app_context, workers, policy_hint).await;
        Ok(StepResult::Success)
    }

    fn is_retryable(&self, _error: &WorkflowError) -> bool {
        false
    }
}

impl UpdatePoliciesStep {
    /// Install each new worker in the model and role policies that place it.
    pub(crate) async fn register(
        app_context: &AppContext,
        workers: &[Arc<dyn Worker>],
        policy_hint: Option<&str>,
    ) {
        let mut updated_models = Vec::new();

        for worker in workers {
            let model_id = worker.model_id().to_string();

            app_context
                .policy_registry
                .on_worker_added(&model_id, policy_hint);
            // Policies learn of a request's end through the worker's load guard; the registry
            // routes it to the policy that placed it. Under Grand Central there is no sink.
            worker.set_completion_sink(app_context.policy_registry.worker_completion_sink());

            let all_workers = app_context.worker_registry.get_by_model(&model_id);

            Self::check_worker_conflicts(&model_id, &all_workers);
            // The registry tests the policy's type itself: a no-op unless cache-aware.
            app_context
                .policy_registry
                .init_cache_aware_policy(&model_id, &all_workers);

            // The stream follows the policy that places the worker (see `start_kv_stream`).
            let needs_kv_events = app_context
                .policy_registry
                .worker_needs_kv_events(worker.as_ref());
            start_kv_stream(app_context, worker, needs_kv_events).await;

            Self::warn_on_cache_aware_without_kv_events(&model_id, worker, needs_kv_events);

            if !updated_models.contains(&model_id) {
                updated_models.push(model_id);
            }
        }

        // Under Grand Central a `policy` label names the policy that places its model's single
        // requests in the policy spec in force; the model's first registration decides it, and
        // the registry's call above put that spec in force. A label that is not what places
        // its model is logged here, behind the step's last wait, so a retried step writes no
        // second line. Such labels: a later worker of a model another label decided; a name
        // that is no policy's; a label the spec refused; a label beside a supplied spec that
        // gives the model another profile; a label of a model whose single requests no profile
        // places. One refused label is not logged: the settings' own policy's, whose model the
        // main profile places under that policy. The label's value is free text: not written.
        if let Some(hint) = policy_hint {
            let policies = &app_context.policy_registry;
            for model_id in &updated_models {
                if policies.label_places(model_id, hint) == Some(false) {
                    let cut = crate::policies::cut_mark(model_id);
                    warn!(
                        "Worker label policy of model {model_id:.64}{cut} is not what places \
                         the model under the policy spec in force"
                    );
                }
            }
        }

        // PD policies for prefill/decode workers (local workers only). A side's list walks
        // every worker of that role, so it is made only where that side's policy reads it.
        let policies = &app_context.policy_registry;
        let registry = &app_context.worker_registry;
        let (prefill_read, decode_read) = policies.pd_lists_read();
        let prefill_workers = prefill_read.then(|| registry.get_prefill_workers());
        let prefill_workers = prefill_workers.as_deref().unwrap_or_default();
        let decode_workers = decode_read.then(|| registry.get_decode_workers());
        let decode_workers = decode_workers.as_deref().unwrap_or_default();
        policies.init_pd_cache_aware_policies(prefill_workers, decode_workers);
        if !prefill_workers.is_empty() {
            let policy = policies.get_prefill_policy();
            if policy.name() == "bucket" {
                policies.init_pd_bucket_policies(prefill_workers);
            }
        }

        debug!(
            "Updated policies for {} workers across {} models",
            workers.len(),
            updated_models.len()
        );
    }
}

#[cfg(test)]
mod tests {
    use openai_protocol::{
        model_card::ModelCard,
        worker::{HealthCheckConfig, RuntimeType, WorkerSpec, WorkerType},
    };
    use parking_lot::Mutex;
    use smg_grand_central::{
        document::{AppliedSpec, PolicySpec},
        engine::InProcess,
    };
    use smg_worker::jobs::WorkerJobAsker;
    use tracing_test::traced_test;
    use wfaas::WorkflowInstanceId;

    use super::*;
    use crate::{
        app_context::{testing::app_context_for_tests, AppContext},
        config::{PolicyConfig, RouterConfig},
        policies::{
            as_cache_aware, kv_index::event_monitor::KvEventMonitor, BucketPolicy,
            LoadBalancingPolicy, PolicyFactory, PolicyRegistry, SelectWorkerInfo,
        },
        routers::{common::snapshot::WorkerRegistry, grpc::backend_client::BasicWorkerBuilder},
        workflow::{data::WorkerRegistrationMode, steps::create_worker_workflow_data},
    };

    fn worker(url: &str, connection_mode: ConnectionMode) -> Arc<dyn Worker> {
        Arc::new(
            BasicWorkerBuilder::new(url)
                .connection_mode(connection_mode)
                .build(),
        )
    }

    const MODEL: &str = "qwen3";

    /// A gRPC worker serving [`MODEL`] as `worker_type`, at a port that refuses connections:
    /// a stream it is given reconnects in the background with no engine.
    fn grpc_worker(worker_type: WorkerType) -> Arc<dyn Worker> {
        grpc_worker_at("grpc://127.0.0.1:1", worker_type)
    }

    /// [`grpc_worker`] at `url`.
    fn grpc_worker_at(url: &str, worker_type: WorkerType) -> Arc<dyn Worker> {
        Arc::new(
            BasicWorkerBuilder::new(url)
                .worker_type(worker_type)
                .connection_mode(ConnectionMode::Grpc)
                .runtime_type(RuntimeType::TokenSpeed)
                .model(ModelCard::new(MODEL))
                .health_config(HealthCheckConfig {
                    disable_health_check: true,
                    ..Default::default()
                })
                .build(),
        )
    }

    fn cache_aware() -> PolicyConfig {
        PolicyConfig::cache_aware(0.5, 32, 1.1, 0, 4096)
    }

    /// An app context over `policy` with a KV event monitor and no worker
    /// monitor, so a worker gets a stream only for its KV events, and its
    /// model an index with the first.
    fn context_over(policy: PolicyConfig) -> (Arc<AppContext>, Arc<KvEventMonitor>) {
        let config = RouterConfig::builder().policy(policy).build_unchecked();
        let mut context = AppContext::clone(&app_context_for_tests(
            config,
            Arc::new(WorkerRegistry::new()),
        ));
        let monitor = Arc::new(KvEventMonitor::new());
        context
            .policy_registry
            .set_kv_event_monitor(Some(Arc::clone(&monitor)));
        context.kv_event_monitor = Some(Arc::clone(&monitor));
        // As the app wires the pair: the add reads the registry.
        monitor.set_worker_registry(&context.worker_registry);
        (Arc::new(context), monitor)
    }

    /// Register `worker` with `labels` and run the step over it.
    async fn register(
        app_context: &Arc<AppContext>,
        worker: Arc<dyn Worker>,
        labels: &[(&str, &str)],
    ) {
        app_context
            .worker_registry
            .register(Arc::clone(&worker))
            .unwrap();
        let mut data = create_worker_workflow_data(
            WorkerSpec::new(worker.url()),
            WorkerRegistrationMode::Upsert,
            Arc::clone(app_context),
            WorkerJobAsker::Api,
        );
        data.final_labels = labels
            .iter()
            .map(|(key, value)| (key.to_string(), value.to_string()))
            .collect();
        data.actual_workers = Some(vec![worker]);
        let mut context = WorkflowContext::new(WorkflowInstanceId::new(), data);
        UpdatePoliciesStep.execute(&mut context).await.unwrap();
    }

    /// Under Grand Central no worker of any role gets a classic policy or a completion sink;
    /// the first label places the model, a later one naming another or no policy logs once.
    #[tokio::test]
    async fn under_the_engine_a_worker_of_any_role_gets_no_classic_policy() {
        use crate::observability::logging::test_support::every_line;
        let logs = every_line();
        use crate::{app_context::AppContextBuilder, routers::common::snapshot::WorkerMonitor};

        let roles = [
            ("grpc://127.0.0.1:1", WorkerType::Regular),
            ("grpc://127.0.0.1:2", WorkerType::Prefill),
            ("grpc://127.0.0.1:3", WorkerType::Decode),
            ("grpc://127.0.0.1:4", WorkerType::Encode),
        ];
        let others = [
            ("grpc://127.0.0.1:5", "random"),
            ("grpc://127.0.0.1:6", "no-such-policy"),
        ];
        let wanted = format!("Worker label policy of model {MODEL} is not what places");
        let written = |count: usize| {
            logs.assert(|lines: &[&str]| {
                let named = lines.iter().filter(|line| line.contains(&wanted));
                match named.filter(|line| line.contains("WARN")).count() {
                    found if found == count => Ok(()),
                    found => Err(format!("the lines that name the label: {found}")),
                }
            });
        };
        for (grand_central, made) in [(true, 0), (false, 2)] {
            let mut config = RouterConfig::builder()
                .policy(PolicyConfig::RoundRobin)
                .build_unchecked();
            config.grand_central = grand_central;
            let mut context = AppContext::clone(&app_context_for_tests(
                config.clone(),
                Arc::new(WorkerRegistry::new()),
            ));
            context.policy_registry = Arc::new(PolicyRegistry::of_config(&config));
            let (policies, workers) = (&context.policy_registry, &context.worker_registry);
            let monitor =
                WorkerMonitor::new(Arc::clone(workers), Arc::clone(policies), 1, false, true);
            AppContextBuilder::start_engine_by_hand(&config, None, policies, workers, &monitor)
                .expect("the settings' own spec");
            let app_context = Arc::new(context);
            for (url, role) in roles {
                let worker = grpc_worker_at(url, role);
                register(
                    &app_context,
                    Arc::clone(&worker),
                    &[("policy", "power_of_two")],
                )
                .await;
                assert_eq!(worker.completion_sink().is_some(), !grand_central);
            }
            let policies = &app_context.policy_registry;
            assert_eq!(policies.classic_made_or_asked(), made);
            // The first label places the model and none of the four that carried it logged:
            // the engine's two lines below stand alone behind the classic pass too.
            let placing = policies.placing_profile(MODEL);
            let named = grand_central.then(|| {
                smg_grand_central::document::RoutingSettings::label_profile("power_of_two", MODEL)
            });
            assert_eq!(placing, named);
            written(if grand_central { 0 } else { others.len() });
            for (nth, (url, label)) in others.into_iter().enumerate() {
                let worker = grpc_worker_at(url, WorkerType::Regular);
                register(&app_context, worker, &[("policy", label)]).await;
                written(if grand_central { nth + 1 } else { others.len() });
            }
            assert_eq!(policies.placing_profile(MODEL), named);
        }
    }

    /// Under Grand Central a worker's stream follows the document in force, not the settings
    /// (`round_robin` both times): events, and an index, only if the document reads them.
    #[tokio::test]
    async fn under_the_engine_a_workers_events_stream_follows_the_document() {
        for (preset, streams) in [("cache_aware", true), ("round_robin", false)] {
            let mut config = RouterConfig::builder()
                .policy(PolicyConfig::RoundRobin)
                .build_unchecked();
            config.grand_central = true;
            let mut context = AppContext::clone(&app_context_for_tests(
                config.clone(),
                Arc::new(WorkerRegistry::new()),
            ));
            let policies = PolicyRegistry::of_config(&config);
            let document = PolicySpec::preset(preset).expect("a stock preset");
            let spec = AppliedSpec::validate(&document).expect("a valid document");
            policies.set_engine(Box::leak(Box::new(InProcess::new(spec))));
            context.policy_registry = Arc::new(policies);
            let monitor = Arc::new(KvEventMonitor::new());
            context.kv_event_monitor = Some(Arc::clone(&monitor));
            // As the app wires the pair: the add reads the registry.
            monitor.set_worker_registry(&context.worker_registry);
            let app_context = Arc::new(context);

            register(&app_context, grpc_worker(WorkerType::Regular), &[]).await;

            assert_eq!(monitor.get_indexer(MODEL).is_some(), streams, "{preset}");
            assert_eq!(app_context.policy_registry.classic_made_or_asked(), 0);
            monitor.stop().await;
        }
    }

    #[tokio::test]
    async fn a_prefill_worker_placed_by_cache_aware_streams_its_kv_events() {
        // `--policy round_robin --prefill-policy cache_aware`: the prefill pool is placed by
        // cache_aware, which routes on the model's index.
        let (app_context, monitor) = context_over(PolicyConfig::RoundRobin);
        app_context
            .policy_registry
            .set_prefill_policy(PolicyFactory::create_from_config(&cache_aware()));

        register(&app_context, grpc_worker(WorkerType::Prefill), &[]).await;

        assert!(monitor.get_indexer(MODEL).is_some());
        monitor.stop().await;
    }

    #[tokio::test]
    async fn a_policy_label_leaves_a_cache_aware_role_its_kv_events() {
        // A `policy` label names the model's policy, which places no decode worker: the
        // decode pool keeps the default cache_aware.
        let (app_context, monitor) = context_over(cache_aware());

        register(
            &app_context,
            grpc_worker(WorkerType::Decode),
            &[("policy", "round_robin")],
        )
        .await;

        assert!(monitor.get_indexer(MODEL).is_some());
        monitor.stop().await;
    }

    #[tokio::test]
    async fn a_prefill_worker_placed_by_round_robin_streams_no_kv_events() {
        // A `policy=cache_aware` label does not change the prefill pool's round_robin, which
        // reads no index: the worker's events would fill one nothing reads.
        let (app_context, monitor) = context_over(PolicyConfig::RoundRobin);

        register(
            &app_context,
            grpc_worker(WorkerType::Prefill),
            &[("policy", "cache_aware")],
        )
        .await;

        assert!(monitor.get_indexer(MODEL).is_none());
        monitor.stop().await;
    }

    #[tokio::test]
    async fn a_regular_worker_streams_what_its_models_policy_reads() {
        let (app_context, monitor) = context_over(PolicyConfig::RoundRobin);

        register(
            &app_context,
            grpc_worker(WorkerType::Regular),
            &[("policy", "cache_aware")],
        )
        .await;

        assert!(monitor.get_indexer(MODEL).is_some());
        monitor.stop().await;
    }

    #[tokio::test]
    async fn a_worker_under_a_cache_aware_policy_is_routed_through_the_models_tree() {
        let (app_context, monitor) = context_over(cache_aware());

        register(&app_context, grpc_worker(WorkerType::Regular), &[]).await;

        let policy = app_context
            .policy_registry
            .get_policy(MODEL)
            .expect("the model's policy");
        let tenants = as_cache_aware(policy.as_ref())
            .expect("a cache-aware policy")
            .tree_tenants_for_test(MODEL);
        assert_eq!(tenants, ["grpc://127.0.0.1:1"]);
        monitor.stop().await;
    }

    /// A cache-aware policy on one side of a pair is handed that side's
    /// workers, and no worker of the other side, whose policy reads no list.
    #[tokio::test]
    async fn a_cache_aware_side_of_a_pair_is_handed_its_own_workers() {
        for (side, own) in [
            (WorkerType::Prefill, "grpc://127.0.0.1:1"),
            (WorkerType::Decode, "grpc://127.0.0.1:2"),
        ] {
            let (app_context, monitor) = context_over(PolicyConfig::RoundRobin);
            let policy = PolicyFactory::create_from_config(&cache_aware());
            let other = PolicyFactory::create_from_config(&PolicyConfig::RoundRobin);
            let registry = &app_context.policy_registry;
            if side == WorkerType::Prefill {
                registry.set_prefill_policy(Arc::clone(&policy));
                registry.set_decode_policy(other);
            } else {
                registry.set_prefill_policy(other);
                registry.set_decode_policy(Arc::clone(&policy));
            }

            let prefill = grpc_worker_at("grpc://127.0.0.1:1", WorkerType::Prefill);
            register(&app_context, prefill, &[]).await;
            let decode = grpc_worker_at("grpc://127.0.0.1:2", WorkerType::Decode);
            register(&app_context, decode, &[]).await;

            let tenants = as_cache_aware(policy.as_ref())
                .expect("a cache-aware policy")
                .tree_tenants_for_test(MODEL);
            assert_eq!(tenants, [own], "{side:?}");
            monitor.stop().await;
        }
    }

    /// A router made while a registration runs sets the prefill side to a
    /// bucket policy: the registration under way hands it the prefill workers.
    #[traced_test]
    #[tokio::test]
    async fn a_prefill_policy_set_during_a_registration_is_handed_its_workers() {
        /// The decode side's policy. Once it is armed, the first test of its
        /// type sets the prefill policy, as the making of a router does.
        #[derive(Debug, Default)]
        struct SetsPrefill(Mutex<Option<Arc<PolicyRegistry>>>);
        impl LoadBalancingPolicy for SetsPrefill {
            fn select_worker(&self, _: &[Arc<dyn Worker>], _: &SelectWorkerInfo) -> Option<usize> {
                None
            }
            fn name(&self) -> &'static str {
                "sets_prefill"
            }
            fn as_any(&self) -> &dyn std::any::Any {
                let armed = self.0.lock().take();
                if let Some(registry) = armed {
                    registry.set_prefill_policy(Arc::new(BucketPolicy::new()));
                }
                self
            }
        }

        let (app_context, monitor) = context_over(PolicyConfig::RoundRobin);
        let registry = &app_context.policy_registry;
        let decode = Arc::new(SetsPrefill::default());
        registry.set_decode_policy(Arc::<SetsPrefill>::clone(&decode));
        *decode.0.lock() = Some(Arc::clone(registry));

        register(&app_context, grpc_worker(WorkerType::Prefill), &[]).await;

        assert!(logs_contain(
            "Initializing prefill bucket policy with 1 workers"
        ));
        monitor.stop().await;
    }

    /// A bucket policy already on the prefill side before a prefill worker registers, as a
    /// start-up pair router sets it, is handed that worker by the registration.
    #[traced_test]
    #[tokio::test]
    async fn a_bucket_prefill_policy_set_before_a_registration_is_handed_its_workers() {
        let (app_context, monitor) = context_over(PolicyConfig::RoundRobin);
        let registry = &app_context.policy_registry;
        registry.set_prefill_policy(Arc::new(BucketPolicy::new()));
        registry.set_decode_policy(PolicyFactory::create_from_config(&PolicyConfig::RoundRobin));

        register(&app_context, grpc_worker(WorkerType::Prefill), &[]).await;

        assert!(logs_contain(
            "Initializing prefill bucket policy with 1 workers"
        ));
        monitor.stop().await;
    }

    #[traced_test]
    #[test]
    fn cache_aware_over_zmq_warns_that_kv_events_are_missing() {
        // The ZMQ wire has no KV-event stream, so cache tracking is the approximate prefix
        // tree alone: fine to degrade, not silently.
        UpdatePoliciesStep::warn_on_cache_aware_without_kv_events(
            "glm-5.2",
            &worker("ipc:///tmp/smg-zmq/a.ipc", ConnectionMode::Zmq),
            true,
        );

        assert!(logs_contain("has no KV-event stream"));
        assert!(logs_contain("glm-5.2"));
        assert!(logs_contain("ipc:///tmp/smg-zmq/a.ipc"));
    }

    #[test]
    fn kv_event_capable_and_non_cache_aware_workers_stay_quiet() {
        use crate::observability::logging::test_support::every_line;
        let logs = every_line();
        // gRPC has the KV-event stream, so cache_aware is served in full...
        UpdatePoliciesStep::warn_on_cache_aware_without_kv_events(
            "glm-5.2",
            &worker("grpc://worker:8080", ConnectionMode::Grpc),
            true,
        );
        // ...and a ZMQ worker under any other policy loses nothing to warn about.
        UpdatePoliciesStep::warn_on_cache_aware_without_kv_events(
            "glm-5.2",
            &worker("ipc:///tmp/smg-zmq/a.ipc", ConnectionMode::Zmq),
            false,
        );

        assert!(!logs.contain("has no KV-event stream"));
    }

    /// One value per side of a pair: the prefill side's, then the decode
    /// side's.
    type Sides = (&'static str, &'static str);

    /// The pair check over one prefill and one decode worker of `runtime`,
    /// at the two sides' widths and methods; its lines name `model`.
    fn check_a_pair(model: &str, runtime: RuntimeType, widths: Sides, methods: Sides) {
        let side = |role: &str, width: &str, method: &str| -> Arc<dyn Worker> {
            Arc::new(
                BasicWorkerBuilder::new(format!("grpc://{role}:30000"))
                    .runtime_type(runtime)
                    .label("disaggregation_mode", role)
                    .label("dp_size", width)
                    .label("load_balance_method", method)
                    .build(),
            )
        };
        UpdatePoliciesStep::check_worker_conflicts(
            model,
            &[
                side("prefill", widths.0, methods.0),
                side("decode", widths.1, methods.1),
            ],
        );
    }

    /// Pairs the check is quiet about: an SGLang prefill side that follows the room (by the
    /// default method or by name) beside a decode side of another width or method.
    const SERVED: [(&str, Sides, Sides); 3] = [
        ("replicas-by-default", ("2", "1"), ("auto", "auto")),
        (
            "replicas-by-name",
            ("2", "1"),
            ("follow_bootstrap_room", "auto"),
        ),
        ("decode-replicas", ("1", "2"), ("auto", "auto")),
    ];

    /// Pairs that keep every warning (two prefill ranks, one decode rank of another method):
    /// a prefill side off the room, and an engine not known to follow it under `auto`.
    const WARNED: [(&str, RuntimeType, Sides); 2] = [
        ("off-the-room", RuntimeType::Sglang, ("round_robin", "auto")),
        (
            "another-engine",
            RuntimeType::TokenSpeed,
            ("auto", "round_robin"),
        ),
    ];

    /// Runs the check over every pair and reads `line` (the words after the
    /// model's name) through the test's own `logged`: no served pair logs
    /// it, each warned pair does.
    fn only_the_warned_pairs_log(line: &str, logged: impl Fn(&str) -> bool) {
        for (model, widths, methods) in SERVED {
            check_a_pair(model, RuntimeType::Sglang, widths, methods);
            assert!(
                !logged(&format!("Model {model} {line}")),
                "the served pair {model} logs `{line}`"
            );
        }
        for (model, runtime, methods) in WARNED {
            check_a_pair(model, runtime, ("2", "1"), methods);
            assert!(
                logged(&format!("Model {model} {line}")),
                "the pair {model} does not log `{line}`"
            );
        }
    }

    #[test]
    fn a_width_of_its_own_is_a_conflict_only_off_the_room() {
        use crate::observability::logging::test_support::every_line;
        let logs = every_line();
        only_the_warned_pairs_log("has conflicting dp_size", |text| logs.contain(text));
    }

    #[test]
    fn a_method_of_its_own_is_a_conflict_only_off_the_room() {
        use crate::observability::logging::test_support::every_line;
        let logs = every_line();
        only_the_warned_pairs_log("has conflicting load_balance_method", |text| {
            logs.contain(text)
        });
    }

    #[test]
    fn several_prefill_ranks_are_warned_about_only_off_the_room() {
        use crate::observability::logging::test_support::every_line;
        let logs = every_line();
        only_the_warned_pairs_log("has dp_size > 1", |text| logs.contain(text));
    }
}
