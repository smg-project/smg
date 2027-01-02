use std::{panic::AssertUnwindSafe, sync::Arc};

use async_trait::async_trait;
use futures::FutureExt;
use smg_worker::{
    identity::basic::{ConnectionMode, RuntimeType, Worker},
    kv_events::SubscriptionKind,
    labels::{shadow_set, SHADOW_LABEL},
    registry::WorkerOrigin,
};
use tokio::{runtime::Handle, sync::watch::Receiver};
use tracing::{debug, warn};
use wfaas::{
    StepExecutor, StepResult, WorkflowContext, WorkflowData, WorkflowError, WorkflowResult,
};

use crate::{
    app_context::AppContext,
    engine_host::labels::{cut_mark, SyncSnap},
    kv_events::event_monitor::KvEventMonitor,
    policies::PolicyRegistry,
    routers::common::snapshot::{WorkerMonitor, WorkerRegistry},
    workflow::data::{require_app_context, WorkerRegistrationData},
};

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
/// here, so they cannot choose differently. The monitor reads the registry and desired kind
/// under its slot lock on every turn, so a delayed add never opens a stream for a removed
/// worker or reinstalls one retired by a newer spec.
pub(crate) async fn start_kv_stream(
    app_context: &AppContext,
    worker: &Arc<dyn Worker>,
    retire_on_drop: bool,
) {
    if *worker.connection_mode() == ConnectionMode::Http {
        return;
    }
    let Some(monitor) = app_context.kv_event_monitor.as_ref() else {
        return;
    };
    let loads = app_context.worker_monitor.as_deref();
    let p = &app_context.policy_registry;
    let desired = |w: &Arc<dyn Worker>| stream_kind(loads, w, p.worker_needs_kv_events(w.as_ref()));
    if retire_on_drop {
        monitor.reconcile_worker(worker, desired).await;
    } else {
        monitor.reconcile_worker_retrying(worker, desired).await;
    }
}

fn stream_kind(
    loads: Option<&WorkerMonitor>,
    worker: &Arc<dyn Worker>,
    needs_kv_events: bool,
) -> Option<SubscriptionKind> {
    if needs_kv_events && *worker.connection_mode() == ConnectionMode::Grpc {
        return Some(SubscriptionKind::Events);
    }
    loads
        .is_some_and(|loads| loads.loads_wanted(std::slice::from_ref(worker)))
        .then_some(SubscriptionKind::Loads)
}

/// Moves the stream of each gRPC worker of this node's own to what the spec in force now asks of it:
/// a live edit can read cache events that nothing read when the worker registered.
pub(crate) async fn follow_spec(
    events: &KvEventMonitor,
    loads: &WorkerMonitor,
    policies: &PolicyRegistry,
    workers: &WorkerRegistry,
) {
    // A worker of the mesh leaves by no workflow that would end a stream.
    let mut listed = workers.get_all_with_ids();
    listed.retain(|(id, worker)| {
        let own = workers.origin_of(id) == Some(WorkerOrigin::Local);
        own && *worker.connection_mode() == ConnectionMode::Grpc
    });
    // The ranks of one engine share the stream that its rank 0 opens.
    listed.sort_by_key(|(_, worker)| worker.dp_rank());
    for (_, worker) in &listed {
        let desired = |worker: &Arc<dyn Worker>| {
            let needs_kv_events = policies.worker_needs_kv_events(worker.as_ref());
            stream_kind(Some(loads), worker, needs_kv_events)
        };
        events.reconcile_worker(worker, desired).await;
        events.regroup_peer(workers, worker);
    }
}

struct RunnerGuard(Option<Arc<PolicyRegistry>>);

impl Drop for RunnerGuard {
    fn drop(&mut self) {
        if let Some(s) = self.0.take().as_ref().and_then(|p| p.pd_sync(false)) {
            s.finish(Err("PD stream reconciliation task aborted".into()));
        }
    }
}

fn ensure_pd_sync(app: &AppContext, refresh: bool) -> Option<(u64, u64, Receiver<SyncSnap>)> {
    let sync = app.policy_registry.pd_sync(refresh)?;
    let (e, l) = (app.kv_event_monitor.clone()?, app.worker_monitor.clone()?);
    let handle = Handle::try_current().ok()?;
    let (target, seq, rx, spawn) = sync.claim()?;
    if spawn {
        let (p, w) = (app.policy_registry.clone(), app.worker_registry.clone());
        let mut guard = RunnerGuard(Some(Arc::clone(&p)));
        handle.spawn(async move {
            if let Some(s) = p.pd_sync(false) {
                let mut g = target;
                while let Some(next) = {
                    let out = AssertUnwindSafe(follow_spec(&e, &l, &p, &w))
                        .catch_unwind()
                        .await
                        .map(|()| g)
                        .map_err(|err| {
                            let s = err.downcast_ref::<String>().map(String::as_str);
                            let m = err.downcast_ref::<&str>().copied().or(s).unwrap_or("panic");
                            format!("PD stream reconciliation panicked: {m}")
                        });
                    s.finish(out)
                } {
                    g = next;
                }
            }
            let _ = guard.0.take();
        });
    }
    Some((target, seq, rx))
}

pub(crate) async fn sync_pd_runtime(app: &AppContext) -> WorkflowResult<()> {
    let Some((target, base_seq, mut rx)) = ensure_pd_sync(app, true) else {
        return Ok(());
    };
    let done = rx
        .wait_for(|(r, p)| *r >= target || p.as_ref().is_some_and(|(s, _)| *s > base_seq))
        .await;
    match done.as_deref() {
        Ok((r, Some((_, message)))) if *r < target => Err(WorkflowError::StepFailed {
            step_id: wfaas::StepId::new("pd_stream_sync"),
            message: message.clone(),
        }),
        _ => Ok(()),
    }
}

pub(crate) fn retire_unstarted_stalls(app_context: &AppContext, workers: &[Arc<dyn Worker>]) {
    if let Some(monitor) = app_context.kv_event_monitor.as_ref() {
        monitor.retire_unstarted_stalls(workers);
    }
}

pub(crate) struct RetireUnstartedStalls<'a>(
    pub(crate) &'a AppContext,
    pub(crate) &'a [Arc<dyn Worker>],
    pub(crate) bool,
);

impl Drop for RetireUnstartedStalls<'_> {
    fn drop(&mut self) {
        if !self.1.is_empty() {
            retire_unstarted_stalls(self.0, self.1);
        }
        if self.2 {
            let _ = ensure_pd_sync(self.0, false);
        }
    }
}

/// Adds each registered worker to its model's policy in the policy registry and starts its stream
/// of KV events or loads where one is wanted (`start_kv_stream`).
pub struct UpdatePoliciesStep;

impl UpdatePoliciesStep {
    pub(crate) fn warn_on_shadow_without_copies(
        app_context: &AppContext,
        worker: &Arc<dyn Worker>,
    ) {
        let copies = app_context.policy_registry.copies.get();
        if copies.is_none_or(|copies| !copies.to_named_sets) {
            warn!(
                "Worker {} has the label {SHADOW_LABEL}, so it gets copies alone, and the \
                 policy spec has no `shadow` without `labels` to send any",
                worker.redacted_url()
            );
        }
    }

    fn warn_on_zmq_without_kv_events(
        model_id: &str,
        worker: &Arc<dyn Worker>,
        needs_kv_events: bool,
    ) {
        if needs_kv_events && *worker.connection_mode() == ConnectionMode::Zmq {
            warn!(
                "Model {model_id} needs KV events, but ZMQ worker {} has no KV-event stream; \
                 its cache events are not indexed",
                worker.redacted_url()
            );
        }
    }

    fn check_worker_conflicts(model_id: &str, workers: &[Arc<dyn Worker>]) {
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

            // SGLang's prefill side follows the room under its default method (`auto`) as under
            // `follow_bootstrap_room`; the decode side is then free in width and method.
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

        Self::register(&app_context, workers, policy_hint, false).await?;
        Ok(StepResult::Success)
    }

    fn is_retryable(&self, _error: &WorkflowError) -> bool {
        false
    }

    async fn on_failure(
        &self,
        context: &WorkflowContext<D>,
        _error: &WorkflowError,
    ) -> WorkflowResult<()> {
        let monitor = context
            .data
            .get_app_context()
            .and_then(|app| app.kv_event_monitor.as_ref());
        if let (Some(monitor), Some(workers)) = (monitor, context.data.get_actual_workers()) {
            monitor.retire_unstarted_stalls_async(workers).await;
        }
        Ok(())
    }
}

impl UpdatePoliciesStep {
    pub(crate) async fn register(
        app_context: &AppContext,
        workers: &[Arc<dyn Worker>],
        policy_hint: Option<&str>,
        retire_on_drop: bool,
    ) -> WorkflowResult<()> {
        let mut updated_models = Vec::new();
        app_context.policy_registry.pd_sync(true);
        let slice = if retire_on_drop { workers } else { &[] };
        let mut unstarted = RetireUnstartedStalls(app_context, slice, true);

        for worker in workers {
            let model_id = worker.model_id().to_string();

            let shadow = shadow_set(worker.as_ref()).is_some();
            if !shadow {
                app_context
                    .policy_registry
                    .on_worker_added(&model_id, policy_hint);
            }
            worker.set_completion_sink(app_context.policy_registry.worker_completion_sink());

            let all_workers = app_context.worker_registry.get_by_model(&model_id);

            Self::check_worker_conflicts(&model_id, &all_workers);
            app_context
                .policy_registry
                .init_cache_aware_policy(&model_id, &all_workers);

            let needs_kv_events = app_context
                .policy_registry
                .worker_needs_kv_events(worker.as_ref());
            start_kv_stream(app_context, worker, retire_on_drop).await;
            unstarted.1 = unstarted.1.split_first().map_or(&[], |(_, r)| r);

            Self::warn_on_zmq_without_kv_events(&model_id, worker, needs_kv_events);
            if shadow {
                Self::warn_on_shadow_without_copies(app_context, worker);
            }

            if !updated_models.contains(&model_id) {
                updated_models.push(model_id);
            }
        }
        let synced = sync_pd_runtime(app_context).await;
        unstarted.2 = false;
        synced?;

        // A label that does not place its model is logged here, behind the step's last wait, so a
        // retried step writes no second line; its free-text value is not written.
        if let Some(hint) = policy_hint {
            let policies = &app_context.policy_registry;
            for model_id in &updated_models {
                if policies.label_places(model_id, hint) == Some(false) {
                    let cut = cut_mark(model_id);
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
        Ok(())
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
    use smg_worker::{jobs::WorkerJobAsker, registry::RemoteWorkerState};
    use tracing_test::traced_test;
    use wfaas::WorkflowInstanceId;

    use super::*;
    use crate::{
        app_context::{
            testing::{app_context_for_tests, classic_app_context, started_app_context},
            AppContext,
        },
        config::{PolicyConfig, RouterConfig, RoutingMode},
        kv_events::event_monitor::KvEventMonitor,
        policies::{
            as_cache_aware, BucketPolicy, LoadBalancingPolicy, PolicyFactory, PolicyRegistry,
            SelectWorkerInfo,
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

    fn context_over(policy: PolicyConfig) -> (Arc<AppContext>, Arc<KvEventMonitor>) {
        let config = RouterConfig::builder().policy(policy).build_unchecked();
        reading_events(started_app_context(config))
    }

    /// A gateway of pairs: `main` places a side that has no policy of its own.
    fn pair_context_over(
        main: PolicyConfig,
        prefill: Option<PolicyConfig>,
    ) -> (Arc<AppContext>, Arc<KvEventMonitor>) {
        let mode = RoutingMode::PrefillDecode {
            prefill_urls: vec![],
            decode_urls: vec![],
            prefill_policy: prefill,
            decode_policy: None,
        };
        let config = RouterConfig::builder().mode(mode).policy(main);
        reading_events(started_app_context(config.build_unchecked()))
    }

    fn classic_context_over(policy: PolicyConfig) -> (Arc<AppContext>, Arc<KvEventMonitor>) {
        let config = RouterConfig::builder().policy(policy).build_unchecked();
        let context = classic_app_context(config);
        let (context, monitor) = reading_events(AppContext::clone(&context));
        let policies = &context.policy_registry;
        policies.set_kv_event_monitor(Some(Arc::clone(&monitor)));
        (context, monitor)
    }

    fn reading_events(mut context: AppContext) -> (Arc<AppContext>, Arc<KvEventMonitor>) {
        let monitor = Arc::new(KvEventMonitor::new());
        context.kv_event_monitor = Some(Arc::clone(&monitor));
        monitor.set_worker_registry(&context.worker_registry);
        (Arc::new(context), monitor)
    }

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
            monitor.set_worker_registry(&context.worker_registry);
            let app_context = Arc::new(context);

            register(&app_context, grpc_worker(WorkerType::Regular), &[]).await;

            assert_eq!(monitor.get_indexer(MODEL).is_some(), streams, "{preset}");
            assert_eq!(app_context.policy_registry.classic_made_or_asked(), 0);
            monitor.stop().await;
        }
    }

    #[tokio::test]
    async fn a_peers_events_stream_follows_a_live_edit_of_peer_reads() {
        let mut config = RouterConfig::builder()
            .policy(PolicyConfig::RoundRobin)
            .build_unchecked();
        config.grand_central = true;
        let spec = |generation: u64, enabled: bool| {
            let text = format!(
                r#"{{"apiVersion":"smg.policy/v1","generation":{generation},
                     "index":{{"*":{{"peer_reads":{{"enabled":false}}}},
                               "behind":{{"peer_reads":{{"enabled":{enabled}}}}}}},
                     "profiles":{{"p":{{"pick":"round-robin"}}}}}}"#
            );
            let document: PolicySpec = serde_json::from_str(&text).expect("a policy document");
            let spec = config.hosted_policy(&document, &config.stage_table(None));
            spec.expect("the gateway takes the document")
        };
        let mut context = AppContext::clone(&app_context_for_tests(
            config.clone(),
            Arc::new(WorkerRegistry::new()),
        ));
        let engine: &'static InProcess = Box::leak(Box::new(InProcess::new(spec(1, false))));
        let policies = PolicyRegistry::of_config(&config);
        policies.set_engine(engine);
        context.policy_registry = Arc::new(policies);
        let monitor = Arc::new(KvEventMonitor::new());
        context.kv_event_monitor = Some(Arc::clone(&monitor));
        monitor.set_worker_registry(&context.worker_registry);
        monitor.follow_peers(&context.policy_registry);
        let app_context = Arc::new(context);
        let peer = |url: &str, model: &str| {
            BasicWorkerBuilder::new(url)
                .connection_mode(ConnectionMode::Grpc)
                .runtime_type(RuntimeType::TokenSpeed)
                .models(vec![ModelCard::new(model), ModelCard::new("behind")])
                .label("peer_prefix_endpoints", r#"["10.0.0.2:7100"]"#)
                .label("peer_prefix_identity", "0a")
                .build()
        };
        let own = peer("grpc://127.0.0.1:2", "peers");
        register(&app_context, Arc::new(own), &[]).await;
        register(&app_context, grpc_worker(WorkerType::Regular), &[]).await;
        let imported = peer("grpc://127.0.0.1:3", "imported");
        let published = RemoteWorkerState {
            worker_id: "of-another-node".to_owned(),
            model_id: "imported".to_owned(),
            url: imported.url().to_owned(),
            health: true,
            version: 1,
            spec: serde_json::to_vec(&imported.metadata().spec).expect("a spec encodes"),
        };
        app_context
            .worker_registry
            .on_remote_worker_state(&published);
        assert!(monitor.get_indexer("peers").is_none(), "peer reads are off");

        engine.apply(spec(2, true)).expect("a later generation");
        let (policies, workers) = (&app_context.policy_registry, &app_context.worker_registry);
        let loads = WorkerMonitor::new(Arc::clone(workers), Arc::clone(policies), 1, false, true);
        follow_spec(&monitor, &loads, policies, workers).await;
        assert!(monitor.get_indexer("peers").is_some());
        assert!(monitor.get_indexer(MODEL).is_none(), "it is no peer");
        let import = workers.get_by_url(imported.url()).expect("the import");
        assert!(policies.worker_needs_kv_events(import.as_ref()));
        let streams = monitor.get_indexer("imported").is_some();
        assert!(!streams, "its own node reads its events");
        monitor.stop().await;
    }

    #[tokio::test]
    async fn under_the_engine_an_uncached_tokens_match_opens_kv_event_streams() {
        let cases = [
            (
                "single",
                r#"{ "match": { "model": "*", "uncached_tokens": { "max": 32 } }, "profile": "warm" },
                   { "match": { "model": "*" }, "profile": "cold" }"#,
                [
                    (WorkerType::Regular, true),
                    (WorkerType::Decode, false),
                    (WorkerType::Encode, false),
                ]
                .as_slice(),
            ),
            (
                "pd-pair",
                r#"{ "match": { "model": "*", "uncached_tokens": { "max": 32 } },
                     "plan": "pd-pair", "profile": { "prefill": "warm", "decode": "side" } },
                   { "match": { "model": "*" },
                     "plan": "pd-pair", "profile": { "prefill": "cold", "decode": "side" } }"#,
                &[
                    (WorkerType::Prefill, true),
                    (WorkerType::Decode, false),
                    (WorkerType::Regular, false),
                ],
            ),
            (
                "epd",
                r#"{ "match": { "model": "*", "uncached_tokens": { "max": 32 } },
                     "plan": "epd", "profile": { "encode": "side", "prefill": "warm", "decode": "side" } },
                   { "match": { "model": "*" },
                     "plan": "epd", "profile": { "encode": "side", "prefill": "cold", "decode": "side" } }"#,
                &[
                    (WorkerType::Prefill, true),
                    (WorkerType::Decode, false),
                    (WorkerType::Encode, false),
                ],
            ),
        ];
        for (plan, bindings, roles) in cases {
            let text = format!(
                r#"{{
                  "apiVersion": "smg.policy/v1",
                  "profiles": {{
                    "warm": {{ "filter": ["healthy"], "score": ["least-load"], "pick": "best" }},
                    "cold": {{ "filter": ["healthy"], "pick": "round-robin" }},
                    "side": {{ "filter": ["healthy"], "pick": "round-robin" }}
                  }},
                  "bindings": [{bindings}]
                }}"#
            );
            let document: PolicySpec = serde_json::from_str(&text).expect("a policy document");
            for &(role, streams) in roles {
                let mut config = RouterConfig::builder()
                    .policy(PolicyConfig::RoundRobin)
                    .build_unchecked();
                config.grand_central = true;
                let stages = config.stage_table(None);
                let spec = config
                    .hosted_policy(&document, &stages)
                    .expect("the gateway takes the document");
                let mut context = AppContext::clone(&app_context_for_tests(
                    config.clone(),
                    Arc::new(WorkerRegistry::new()),
                ));
                let policies = PolicyRegistry::of_config(&config);
                policies.set_engine(Box::leak(Box::new(InProcess::new(spec))));
                context.policy_registry = Arc::new(policies);
                let monitor = Arc::new(KvEventMonitor::new());
                context.kv_event_monitor = Some(Arc::clone(&monitor));
                monitor.set_worker_registry(&context.worker_registry);
                let app_context = Arc::new(context);

                register(&app_context, grpc_worker(role), &[]).await;

                assert_eq!(
                    monitor.get_indexer(MODEL).is_some(),
                    streams,
                    "{plan} {role:?}"
                );
                monitor.stop().await;
            }
        }
    }

    #[tokio::test]
    async fn a_prefill_worker_placed_by_cache_aware_streams_its_kv_events() {
        let (app_context, monitor) =
            pair_context_over(PolicyConfig::RoundRobin, Some(cache_aware()));

        register(&app_context, grpc_worker(WorkerType::Prefill), &[]).await;

        assert!(monitor.get_indexer(MODEL).is_some());
        monitor.stop().await;
    }

    #[tokio::test]
    async fn a_policy_label_leaves_a_cache_aware_role_its_kv_events() {
        let (app_context, monitor) = pair_context_over(cache_aware(), None);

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
        let (app_context, monitor) = pair_context_over(PolicyConfig::RoundRobin, None);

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
    async fn a_shadow_worker_settles_no_policy_of_its_model() {
        let (app_context, monitor) = context_over(PolicyConfig::RoundRobin);
        let before = app_context.policy_registry.placing_profile(MODEL);
        let labelled =
            smg_grand_central::document::RoutingSettings::label_profile("cache_aware", MODEL);
        assert_ne!(before.as_deref(), Some(labelled.as_str()));
        let shadow = BasicWorkerBuilder::new("http://shadow:8000").model(ModelCard::new(MODEL));
        let shadow = Arc::new(shadow.label(SHADOW_LABEL, "new").build());

        register(&app_context, shadow, &[("policy", "cache_aware")]).await;

        assert_eq!(app_context.policy_registry.placing_profile(MODEL), before);

        let live = Arc::new(
            BasicWorkerBuilder::new("http://live:8000")
                .model(ModelCard::new(MODEL))
                .build(),
        );
        register(&app_context, live, &[("policy", "cache_aware")]).await;

        assert_eq!(
            app_context
                .policy_registry
                .placing_profile(MODEL)
                .as_deref(),
            Some(labelled.as_str())
        );
        monitor.stop().await;
    }

    #[tokio::test]
    async fn classic_a_worker_under_a_cache_aware_policy_is_routed_through_the_models_tree() {
        let (app_context, monitor) = classic_context_over(cache_aware());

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

    #[tokio::test]
    async fn classic_a_cache_aware_side_of_a_pair_is_handed_its_own_workers() {
        for (side, own) in [
            (WorkerType::Prefill, "grpc://127.0.0.1:1"),
            (WorkerType::Decode, "grpc://127.0.0.1:2"),
        ] {
            let (app_context, monitor) = classic_context_over(PolicyConfig::RoundRobin);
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

    #[traced_test]
    #[tokio::test]
    async fn classic_a_prefill_policy_set_during_a_registration_is_handed_its_workers() {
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

        let (app_context, monitor) = classic_context_over(PolicyConfig::RoundRobin);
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

    #[traced_test]
    #[tokio::test]
    async fn classic_a_bucket_prefill_policy_set_before_a_registration_is_handed_its_workers() {
        let (app_context, monitor) = classic_context_over(PolicyConfig::RoundRobin);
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
    fn zmq_worker_needing_kv_events_warns_that_kv_events_are_missing() {
        UpdatePoliciesStep::warn_on_zmq_without_kv_events(
            "glm-5.2",
            &worker("ipc:///tmp/smg-zmq/a.ipc", ConnectionMode::Zmq),
            true,
        );

        assert!(logs_contain("has no KV-event stream"));
        assert!(logs_contain("glm-5.2"));
        assert!(logs_contain("ipc:///tmp/smg-zmq/a.ipc"));
        assert!(!logs_contain("cache_aware"));
        assert!(!logs_contain("approximate prefix tree"));
    }

    #[test]
    fn grpc_workers_and_zmq_workers_needing_no_kv_events_stay_quiet() {
        use crate::observability::logging::test_support::every_line;
        let logs = every_line();
        UpdatePoliciesStep::warn_on_zmq_without_kv_events(
            "glm-5.2",
            &worker("grpc://worker:8080", ConnectionMode::Grpc),
            true,
        );
        UpdatePoliciesStep::warn_on_zmq_without_kv_events(
            "glm-5.2",
            &worker("ipc:///tmp/smg-zmq/a.ipc", ConnectionMode::Zmq),
            false,
        );

        assert!(!logs.contain("has no KV-event stream"));
    }

    type Sides = (&'static str, &'static str);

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

    const SERVED: [(&str, Sides, Sides); 3] = [
        ("replicas-by-default", ("2", "1"), ("auto", "auto")),
        (
            "replicas-by-name",
            ("2", "1"),
            ("follow_bootstrap_room", "auto"),
        ),
        ("decode-replicas", ("1", "2"), ("auto", "auto")),
    ];

    const WARNED: [(&str, RuntimeType, Sides); 2] = [
        ("off-the-room", RuntimeType::Sglang, ("round_robin", "auto")),
        (
            "another-engine",
            RuntimeType::TokenSpeed,
            ("auto", "round_robin"),
        ),
    ];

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

    #[tokio::test]
    async fn canceling_update_policies_register_retires_unstarted_rank_stalls() {
        use smg_worker::identity::basic::StallReason;

        let (app_context, monitor) = context_over(cache_aware());
        let make = |index: usize| -> Arc<dyn Worker> {
            Arc::new(
                BasicWorkerBuilder::new(format!("grpc://127.0.0.1:{}", index + 1))
                    .worker_type(WorkerType::Regular)
                    .connection_mode(ConnectionMode::Grpc)
                    .runtime_type(RuntimeType::TokenSpeed)
                    .model(ModelCard::new(MODEL))
                    .health_config(HealthCheckConfig {
                        disable_health_check: true,
                        ..Default::default()
                    })
                    .build(),
            )
        };
        let arm_engine_wedge = |worker: &Arc<dyn Worker>| {
            assert!(worker.set_stall(Some(StallReason::Wedged)));
            worker
                .runtime_state()
                .expect("runtime")
                .note_engine_stall(true);
        };

        let rank0 = make(0);
        let old1 = make(1);
        let old2 = make(2);
        for w in [&rank0, &old1, &old2] {
            app_context
                .worker_registry
                .register(Arc::clone(w))
                .expect("registered");
            monitor.on_worker_added(w, SubscriptionKind::Events).await;
            arm_engine_wedge(w);
        }

        let new1 = make(1);
        let new2 = make(2);
        app_context
            .worker_registry
            .register_or_replace_clearing_drain(Arc::clone(&new1));
        app_context
            .worker_registry
            .register_or_replace_clearing_drain(Arc::clone(&new2));

        let workers = vec![Arc::clone(&rank0), Arc::clone(&new1), Arc::clone(&new2)];
        let mut step = Box::pin(UpdatePoliciesStep::register(
            &app_context,
            &workers,
            None,
            true,
        ));
        {
            let mut cx = std::task::Context::from_waker(futures::task::noop_waker_ref());
            assert!(
                std::future::Future::poll(step.as_mut(), &mut cx).is_pending(),
                "register suspends restarting rank1 before reaching rank2"
            );
        }
        drop(step);

        assert_eq!(
            rank0.stall_reason(),
            Some(StallReason::Wedged),
            "already-joined rank0 keeps its live stream's Wedged veto"
        );
        assert!(rank0.runtime_state().unwrap().engine_stalled());
        assert_eq!(
            new1.stall_reason(),
            None,
            "in-flight cancelled rank1 must retire its inherited engine wedge"
        );
        assert!(!new1.runtime_state().unwrap().engine_stalled());
        assert_eq!(
            new2.stall_reason(),
            None,
            "unstarted later rank2 must retire its inherited engine wedge on step timeout"
        );
        assert!(!new2.runtime_state().unwrap().engine_stalled());
        monitor.stop().await;
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn retryable_update_policies_timeout_keeps_wedges_until_terminal_failure_or_cancel() {
        use std::time::Duration;

        use smg_worker::identity::basic::StallReason;
        use wfaas::{
            BackoffStrategy, EventSubscriber, FailureAction, RetryPolicy, StepDefinition,
            StepStatus, WorkflowDefinition, WorkflowEngine, WorkflowEvent, WorkflowId,
            WorkflowStatus,
        };

        struct OnRetry<F: Fn() + Send + Sync>(F);
        #[async_trait]
        impl<F: Fn() + Send + Sync> EventSubscriber for OnRetry<F> {
            async fn on_event(&self, event: &WorkflowEvent) {
                if matches!(event, WorkflowEvent::StepRetrying { .. }) {
                    (self.0)();
                }
            }
        }

        let setup = || async {
            let (app_context, monitor) = context_over(cache_aware());
            let make = |index: usize| -> Arc<dyn Worker> {
                Arc::new(
                    BasicWorkerBuilder::new(format!("grpc://127.0.0.1:{}", index + 1))
                        .worker_type(WorkerType::Regular)
                        .connection_mode(ConnectionMode::Grpc)
                        .runtime_type(RuntimeType::TokenSpeed)
                        .model(ModelCard::new(MODEL))
                        .health_config(HealthCheckConfig {
                            disable_health_check: true,
                            ..Default::default()
                        })
                        .build(),
                )
            };
            let arm_engine_wedge = |worker: &Arc<dyn Worker>| {
                assert!(worker.set_stall(Some(StallReason::Wedged)));
                worker
                    .runtime_state()
                    .expect("runtime")
                    .note_engine_stall(true);
            };
            let rank0 = make(0);
            let old1 = make(1);
            let old2 = make(2);
            for w in [&rank0, &old1, &old2] {
                app_context
                    .worker_registry
                    .register(Arc::clone(w))
                    .expect("registered");
                monitor.on_worker_added(w, SubscriptionKind::Events).await;
                arm_engine_wedge(w);
            }
            let hold = monitor.hold_reservation(old1.url()).await;
            let new1 = make(1);
            let new2 = make(2);
            app_context
                .worker_registry
                .register_or_replace_clearing_drain(Arc::clone(&new1));
            app_context
                .worker_registry
                .register_or_replace_clearing_drain(Arc::clone(&new2));
            let mut data = create_worker_workflow_data(
                WorkerSpec::new(rank0.base_url()),
                WorkerRegistrationMode::Upsert,
                Arc::clone(&app_context),
                WorkerJobAsker::Api,
            );
            data.actual_workers = Some(vec![
                Arc::clone(&rank0),
                Arc::clone(&new1),
                Arc::clone(&new2),
            ]);
            (monitor, hold, rank0, new1, new2, data)
        };

        // 1. Retryable timeout followed by a successful retry keeps every rank's wedge.
        {
            let (monitor, hold, rank0, new1, new2, data) = setup().await;
            let old2_slot = monitor
                .slot_ids_for_test(new2.url())
                .await
                .0
                .expect("old2 has an active subscription");
            let engine = WorkflowEngine::new();
            let hold = Arc::new(Mutex::new(Some(hold)));
            let observed = Arc::new(Mutex::new(None));
            let (w1, w2) = (Arc::clone(&new1), Arc::clone(&new2));
            let (hold_cb, obs_cb) = (Arc::clone(&hold), Arc::clone(&observed));
            engine
                .event_bus()
                .subscribe(Arc::new(OnRetry(move || {
                    let mut slot = obs_cb.lock();
                    if slot.is_none() {
                        *slot = Some((
                            w1.stall_reason(),
                            w1.runtime_state().unwrap().engine_stalled(),
                            w2.stall_reason(),
                            w2.runtime_state().unwrap().engine_stalled(),
                        ));
                        drop(hold_cb.lock().take());
                    }
                })))
                .await;
            let def = WorkflowDefinition::new("retry_ok", "retry succeeds").add_step(
                StepDefinition::new(
                    "update_policies",
                    "Update Policies",
                    Arc::new(UpdatePoliciesStep),
                )
                .with_timeout(Duration::from_millis(500))
                .with_retry(RetryPolicy {
                    max_attempts: 3,
                    backoff: BackoffStrategy::Fixed(Duration::from_millis(10)),
                })
                .with_failure_action(FailureAction::ContinueNextStep),
            );
            engine.register_workflow(def).unwrap();
            let id = engine
                .start_workflow(WorkflowId::new("retry_ok"), data)
                .await
                .unwrap();
            let state = engine
                .wait_for_terminal_state(id, "retry_ok", Duration::from_secs(10))
                .await
                .unwrap();
            assert_eq!(
                *observed.lock(),
                Some((Some(StallReason::Wedged), true, Some(StallReason::Wedged), true)),
                "retryable timeout must keep both rank1 and rank2 inherited Wedged vetoes before retry"
            );
            assert_eq!(state.status, WorkflowStatus::Completed);
            assert_eq!(
                state.step_states[&wfaas::StepId::new("update_policies")].status,
                StepStatus::Succeeded
            );
            for (name, w) in [("rank0", &rank0), ("new1", &new1), ("new2", &new2)] {
                assert_eq!(
                    w.stall_reason(),
                    Some(StallReason::Wedged),
                    "{name} must keep its Wedged veto after successful retry without a fresh push"
                );
                assert!(w.runtime_state().unwrap().engine_stalled());
                assert!(monitor.slot_ids_for_test(w.url()).await.0.is_some());
            }
            let new2_slot = monitor
                .slot_ids_for_test(new2.url())
                .await
                .0
                .expect("new2 has an active subscription");
            assert_ne!(
                new2_slot, old2_slot,
                "successful retry must replace old2's subscription with new2's"
            );
            monitor.stop().await;
        }

        // 2. Terminal timeout exhaustion retires unstarted ranks while keeping rank0.
        {
            let (monitor, hold, rank0, new1, new2, data) = setup().await;
            let engine = WorkflowEngine::new();
            let def = WorkflowDefinition::new("retry_exhausted", "retry exhausted").add_step(
                StepDefinition::new(
                    "update_policies",
                    "Update Policies",
                    Arc::new(UpdatePoliciesStep),
                )
                .with_timeout(Duration::from_millis(50))
                .with_retry(RetryPolicy {
                    max_attempts: 2,
                    backoff: BackoffStrategy::Fixed(Duration::from_millis(20)),
                })
                .with_failure_action(FailureAction::ContinueNextStep),
            );
            engine.register_workflow(def).unwrap();
            let id = engine
                .start_workflow(WorkflowId::new("retry_exhausted"), data)
                .await
                .unwrap();
            let state = engine
                .wait_for_terminal_state(id, "retry_exhausted", Duration::from_secs(5))
                .await
                .unwrap();
            assert_eq!(state.status, WorkflowStatus::Completed);
            assert_eq!(
                state.step_states[&wfaas::StepId::new("update_policies")].status,
                StepStatus::Skipped
            );
            assert_eq!(rank0.stall_reason(), Some(StallReason::Wedged));
            assert!(rank0.runtime_state().unwrap().engine_stalled());
            assert_eq!(new1.stall_reason(), None);
            assert!(!new1.runtime_state().unwrap().engine_stalled());
            assert_eq!(new2.stall_reason(), None);
            assert!(!new2.runtime_state().unwrap().engine_stalled());
            drop(hold);
            monitor.stop().await;
        }

        // 3. Cancellation after a retryable timeout retires unstarted ranks while keeping rank0.
        {
            let (monitor, hold, rank0, new1, new2, data) = setup().await;
            let engine = WorkflowEngine::new();
            let retrying = Arc::new(tokio::sync::Notify::new());
            let retrying_cb = Arc::clone(&retrying);
            engine
                .event_bus()
                .subscribe(Arc::new(OnRetry(move || retrying_cb.notify_one())))
                .await;
            let def = WorkflowDefinition::new("retry_cancelled", "retry cancelled").add_step(
                StepDefinition::new(
                    "update_policies",
                    "Update Policies",
                    Arc::new(UpdatePoliciesStep),
                )
                .with_timeout(Duration::from_millis(50))
                .with_retry(RetryPolicy {
                    max_attempts: 3,
                    backoff: BackoffStrategy::Fixed(Duration::from_secs(30)),
                })
                .with_failure_action(FailureAction::ContinueNextStep),
            );
            engine.register_workflow(def).unwrap();
            let id = engine
                .start_workflow(WorkflowId::new("retry_cancelled"), data)
                .await
                .unwrap();
            tokio::time::timeout(Duration::from_secs(5), retrying.notified())
                .await
                .expect("attempt 1 timed out and entered retry backoff");
            engine.cancel_workflow(id).await.unwrap();
            let state = match engine
                .wait_for_terminal_state(id, "retry_cancelled_short", Duration::from_millis(50))
                .await
            {
                Ok(state) => state,
                Err(err) => {
                    assert!(err.contains("timeout"), "unexpected wait error: {err}");
                    engine
                        .wait_for_terminal_state(id, "retry_cancelled", Duration::from_secs(5))
                        .await
                        .unwrap()
                }
            };
            assert_eq!(state.status, WorkflowStatus::Cancelled);
            assert_eq!(
                state.step_states[&wfaas::StepId::new("update_policies")].status,
                StepStatus::Cancelled
            );
            assert_eq!(rank0.stall_reason(), Some(StallReason::Wedged));
            assert!(rank0.runtime_state().unwrap().engine_stalled());
            assert_eq!(new1.stall_reason(), None);
            assert!(!new1.runtime_state().unwrap().engine_stalled());
            assert_eq!(new2.stall_reason(), None);
            assert!(!new2.runtime_state().unwrap().engine_stalled());
            drop(hold);
            monitor.stop().await;
        }
    }
}
