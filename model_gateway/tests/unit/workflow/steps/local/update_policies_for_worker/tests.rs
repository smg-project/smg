use std::sync::Arc;

use openai_protocol::{
    model_card::ModelCard,
    worker::{HealthCheckConfig, RuntimeType, WorkerType, WorkerUpdateRequest},
};
use smg_worker::{
    identity::basic::{ConnectionMode, Worker},
    jobs::WorkerJobAsker,
    kv_events::SubscriptionKind,
    labels::SHADOW_LABEL,
    test_support::ready_worker,
};
use tracing_test::traced_test;
use wfaas::WorkflowInstanceId;

use super::*;
use crate::{
    app_context::{
        testing::{app_context_for_tests, classic_app_context, started_app_context},
        AppContext,
    },
    config::{PolicyConfig, RouterConfig},
    kv_events::event_monitor::KvEventMonitor,
    observability::logging::test_support::traced_lines_assert,
    routers::{common::snapshot::WorkerRegistry, grpc::backend_client::BasicWorkerBuilder},
    workflow::steps::local::create_worker_update_workflow_data,
};

const MODEL: &str = "llama-3";

fn context_with_cache_aware_model() -> Arc<AppContext> {
    let config = RouterConfig::builder()
        .policy(PolicyConfig::RoundRobin)
        .build_unchecked();
    let app_context = classic_app_context(config);
    app_context
        .policy_registry
        .on_worker_added(MODEL, Some("cache_aware"));
    app_context
}

fn tree(app_context: &AppContext) -> Vec<String> {
    let policy = app_context
        .policy_registry
        .get_policy(MODEL)
        .expect("the model's policy");
    as_cache_aware(policy.as_ref())
        .expect("a cache-aware policy")
        .tree_tenants_for_test(MODEL)
}

#[tokio::test]
async fn classic_the_step_routes_the_updated_workers_through_the_cache_aware_tree() {
    let app_context = context_with_cache_aware_model();
    let workers = vec![
        ready_worker("http://w1:8000", MODEL),
        ready_worker("http://w2:8000", MODEL),
    ];
    for worker in &workers {
        app_context
            .worker_registry
            .register(Arc::clone(worker))
            .unwrap();
    }
    assert!(
        tree(&app_context).is_empty(),
        "nothing routed before the step"
    );

    let update = WorkerUpdateRequest {
        priority: None,
        cost: None,
        labels: None,
        api_key: None,
        health: None,
    };
    let mut data = create_worker_update_workflow_data(
        "http://w1:8000".to_string(),
        update,
        Arc::clone(&app_context),
        WorkerJobAsker::Api,
    );
    data.updated_workers = Some(workers);
    let mut context = WorkflowContext::new(WorkflowInstanceId::new(), data);
    UpdatePoliciesForWorkerStep
        .execute(&mut context)
        .await
        .unwrap();

    assert_eq!(tree(&app_context), ["http://w1:8000", "http://w2:8000"]);
}

#[tokio::test]
async fn a_model_whose_last_live_worker_became_a_shadow_worker_lets_go_of_its_policy() {
    let config = RouterConfig::builder()
        .policy(PolicyConfig::RoundRobin)
        .build_unchecked();
    let app_context = Arc::new(started_app_context(config));
    app_context
        .policy_registry
        .on_worker_added(MODEL, Some("cache_aware"));
    let worker = BasicWorkerBuilder::new("http://w1:8000").model(ModelCard::new(MODEL));
    let worker: Arc<dyn Worker> = Arc::new(worker.label(SHADOW_LABEL, "new").build());
    let registry = &app_context.worker_registry;
    let live = registry.register(ready_worker("http://w2:8000", MODEL));
    registry.register(Arc::clone(&worker)).unwrap();
    let labelled =
        smg_grand_central::document::RoutingSettings::label_profile("cache_aware", MODEL);
    let update = async || {
        let mut data = create_worker_update_workflow_data(
            "http://w1:8000".to_string(),
            WorkerUpdateRequest {
                priority: None,
                cost: None,
                labels: None,
                api_key: None,
                health: None,
            },
            Arc::clone(&app_context),
            WorkerJobAsker::Api,
        );
        data.updated_workers = Some(vec![Arc::clone(&worker)]);
        let mut context = WorkflowContext::new(WorkflowInstanceId::new(), data);
        let step = UpdatePoliciesForWorkerStep.execute(&mut context);
        step.await.unwrap();
        app_context
            .policy_registry
            .placing_profile(MODEL)
            .as_deref()
            == Some(labelled.as_str())
    };
    assert!(update().await, "another worker still serves the model");
    registry.remove(&live.unwrap()).unwrap();
    assert!(!update().await);

    let replacement = ready_worker("http://w3:8000", MODEL);
    registry.register(Arc::clone(&replacement)).unwrap();
    UpdatePoliciesStep::register(&app_context, &[replacement], Some("least_load"), false)
        .await
        .expect("register");
    let next_labelled =
        smg_grand_central::document::RoutingSettings::label_profile("least_load", MODEL);
    assert_eq!(
        app_context
            .policy_registry
            .placing_profile(MODEL)
            .as_deref(),
        Some(next_labelled.as_str())
    );
}

fn grpc_worker() -> Arc<dyn Worker> {
    Arc::new(
        BasicWorkerBuilder::new("grpc://127.0.0.1:1")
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
}

fn context_under_cache_aware() -> (Arc<AppContext>, Arc<KvEventMonitor>) {
    context_under(PolicyConfig::cache_aware(0.5, 32, 1.1, 0, 4096))
}

fn context_under(policy: PolicyConfig) -> (Arc<AppContext>, Arc<KvEventMonitor>) {
    let config = RouterConfig::builder().policy(policy).build_unchecked();
    let mut context = AppContext::clone(&app_context_for_tests(
        config,
        Arc::new(WorkerRegistry::new()),
    ));
    let monitor = Arc::new(KvEventMonitor::new());
    context.kv_event_monitor = Some(Arc::clone(&monitor));
    monitor.set_worker_registry(&context.worker_registry);
    (Arc::new(context), monitor)
}

#[traced_test]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_rebuilt_worker_gets_the_stream_of_the_object_it_replaced() {
    let (app_context, monitor) = context_under_cache_aware();
    let first = grpc_worker();
    let id = app_context
        .worker_registry
        .register(Arc::clone(&first))
        .expect("the worker registers");
    monitor
        .on_worker_added(&first, SubscriptionKind::Events)
        .await;

    let second = grpc_worker();
    assert!(
        app_context.worker_registry.replace_claiming_local(
            &id,
            Arc::clone(&second),
            first.revision()
        ),
        "the rebuilt worker replaces the one the update found"
    );
    let old = Arc::downgrade(&first);
    drop(first);

    let data = WorkerUpdateWorkflowData {
        asker: WorkerJobAsker::Health,
        config: WorkerUpdateRequest {
            priority: None,
            cost: None,
            labels: None,
            api_key: None,
            health: None,
        },
        worker_url: second.url().to_string(),
        app_context: Some(Arc::clone(&app_context)),
        workers_to_update: None,
        updated_workers: Some(vec![Arc::clone(&second)]),
        refresh_discovered_labels: true,
        fresh_engine_labels: None,
        expanded_zmq_source: None,
        snapshot: None,
    };
    let mut context = WorkflowContext::new(WorkflowInstanceId::new(), data);
    UpdatePoliciesForWorkerStep
        .execute(&mut context)
        .await
        .expect("the step succeeds");

    assert!(logs_contain(
        "Restarting KV event subscription for a re-registered worker"
    ));
    assert!(
        old.upgrade().is_none(),
        "the old stream's task has ended and released the object it streamed for"
    );
    monitor.stop().await;
}

#[traced_test]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_rebuilt_worker_that_streams_nothing_ends_the_stream_of_the_object_it_replaced() {
    let (app_context, monitor) = context_under(PolicyConfig::Random);
    let first = grpc_worker();
    let id = app_context
        .worker_registry
        .register(Arc::clone(&first))
        .expect("the worker registers");
    monitor
        .on_worker_added(&first, SubscriptionKind::Events)
        .await;

    let second = grpc_worker();
    assert!(
        app_context.worker_registry.replace_claiming_local(
            &id,
            Arc::clone(&second),
            first.revision()
        ),
        "the rebuilt worker replaces the one the update found"
    );
    let old = Arc::downgrade(&first);
    drop(first);

    let data = WorkerUpdateWorkflowData {
        asker: WorkerJobAsker::Health,
        config: WorkerUpdateRequest {
            priority: None,
            cost: None,
            labels: None,
            api_key: None,
            health: None,
        },
        worker_url: second.url().to_string(),
        app_context: Some(Arc::clone(&app_context)),
        workers_to_update: None,
        updated_workers: Some(vec![Arc::clone(&second)]),
        refresh_discovered_labels: true,
        fresh_engine_labels: None,
        expanded_zmq_source: None,
        snapshot: None,
    };
    let mut context = WorkflowContext::new(WorkflowInstanceId::new(), data);
    UpdatePoliciesForWorkerStep
        .execute(&mut context)
        .await
        .expect("the step succeeds");

    assert!(logs_contain(
        "Ending the KV event subscription of a replaced worker"
    ));
    assert!(
        old.upgrade().is_none(),
        "the old stream's task has ended and released the object it streamed for"
    );
    traced_lines_assert(|lines: &[&str]| {
        match lines
            .iter()
            .filter(|line| line.contains("Starting KV event subscription"))
            .count()
        {
            1 => Ok(()),
            n => Err(format!("{n} starts: the rebuilt worker streams nothing")),
        }
    });
    monitor.stop().await;
}

#[traced_test]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_rebuilt_worker_the_registry_no_longer_holds_gets_no_stream() {
    let (app_context, monitor) = context_under_cache_aware();
    let first = grpc_worker();
    let id = app_context
        .worker_registry
        .register(Arc::clone(&first))
        .expect("the worker registers");
    monitor
        .on_worker_added(&first, SubscriptionKind::Events)
        .await;
    let second = grpc_worker();
    assert!(app_context.worker_registry.replace_claiming_local(
        &id,
        Arc::clone(&second),
        first.revision()
    ));
    assert!(
        app_context
            .worker_registry
            .remove_by_url(second.url())
            .is_some(),
        "the removal lands between the two steps"
    );

    let data = WorkerUpdateWorkflowData {
        asker: WorkerJobAsker::Health,
        config: WorkerUpdateRequest {
            priority: None,
            cost: None,
            labels: None,
            api_key: None,
            health: None,
        },
        worker_url: second.url().to_string(),
        app_context: Some(Arc::clone(&app_context)),
        workers_to_update: None,
        updated_workers: Some(vec![Arc::clone(&second)]),
        refresh_discovered_labels: true,
        fresh_engine_labels: None,
        expanded_zmq_source: None,
        snapshot: None,
    };
    let mut context = WorkflowContext::new(WorkflowInstanceId::new(), data);
    UpdatePoliciesForWorkerStep
        .execute(&mut context)
        .await
        .expect("the step succeeds");

    assert!(
        !logs_contain("Restarting KV event subscription"),
        "no restart for an object the registry no longer holds"
    );
    traced_lines_assert(|lines: &[&str]| {
        match lines
            .iter()
            .filter(|line| line.contains("Starting KV event subscription"))
            .count()
        {
            1 => Ok(()),
            n => Err(format!("{n} starts; only the first worker's expected")),
        }
    });
    monitor.stop().await;
}

/// A removal during the restart's wait finds the URL's slot already in removal and does nothing;
/// the add must re-read the registry under the slot lock and start no stream for an object it no
/// longer holds.
#[tokio::test]
async fn a_worker_removed_during_the_restarts_wait_gets_no_stream() {
    use crate::observability::logging::test_support::every_line;
    let logs = every_line();
    let (app_context, monitor) = context_under_cache_aware();
    let first = grpc_worker();
    let id = app_context
        .worker_registry
        .register(Arc::clone(&first))
        .expect("the worker registers");
    monitor
        .on_worker_added(&first, SubscriptionKind::Events)
        .await;
    let second = grpc_worker();
    assert!(app_context.worker_registry.replace_claiming_local(
        &id,
        Arc::clone(&second),
        first.revision()
    ));
    let url = second.url().to_string();

    let data = WorkerUpdateWorkflowData {
        asker: WorkerJobAsker::Health,
        config: WorkerUpdateRequest {
            priority: None,
            cost: None,
            labels: None,
            api_key: None,
            health: None,
        },
        worker_url: url.clone(),
        app_context: Some(Arc::clone(&app_context)),
        workers_to_update: None,
        updated_workers: Some(vec![Arc::clone(&second)]),
        refresh_discovered_labels: true,
        fresh_engine_labels: None,
        expanded_zmq_source: None,
        snapshot: None,
    };
    let mut context = WorkflowContext::new(WorkflowInstanceId::new(), data);
    let mut step = UpdatePoliciesForWorkerStep.execute(&mut context);
    {
        let mut cx = std::task::Context::from_waker(futures::task::noop_waker_ref());
        assert!(
            std::future::Future::poll(step.as_mut(), &mut cx).is_pending(),
            "the restart waits for the old task to end"
        );
    }
    assert!(logs.contain("Restarting KV event subscription for a re-registered worker"));
    assert!(
        app_context.worker_registry.remove_by_url(&url).is_some(),
        "the removal lands while the restart waits"
    );
    monitor.on_worker_removed(&url).await;

    step.await.expect("the step succeeds");
    assert!(
        monitor.get_indexer(MODEL).is_none(),
        "the model's index went with its last stream; nothing rebuilt it"
    );
    logs.assert(|lines: &[&str]| {
        match lines
            .iter()
            .filter(|line| line.contains("Starting KV event subscription"))
            .count()
        {
            1 => Ok(()),
            n => Err(format!("{n} starts; only the first worker's expected")),
        }
    });
    monitor.stop().await;
    assert!(
        !logs.contain("Stopping all KV event subscriptions"),
        "no stream survived the removal"
    );
}

/// The read compares objects, not URLs, so the second object gets no restart and the URL's stream
/// stays with the object it was started for.
#[traced_test]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_rebuilt_worker_replaced_again_before_the_step_keeps_the_urls_stream() {
    let (app_context, monitor) = context_under_cache_aware();
    let first = grpc_worker();
    let id = app_context
        .worker_registry
        .register(Arc::clone(&first))
        .expect("the worker registers");
    monitor
        .on_worker_added(&first, SubscriptionKind::Events)
        .await;
    let second = grpc_worker();
    assert!(app_context.worker_registry.replace_claiming_local(
        &id,
        Arc::clone(&second),
        first.revision()
    ));
    let third = grpc_worker();
    assert!(
        app_context.worker_registry.replace_claiming_local(
            &id,
            Arc::clone(&third),
            second.revision()
        ),
        "a later registration replaces the worker again before the step"
    );

    let data = WorkerUpdateWorkflowData {
        asker: WorkerJobAsker::Health,
        config: WorkerUpdateRequest {
            priority: None,
            cost: None,
            labels: None,
            api_key: None,
            health: None,
        },
        worker_url: second.url().to_string(),
        app_context: Some(Arc::clone(&app_context)),
        workers_to_update: None,
        updated_workers: Some(vec![Arc::clone(&second)]),
        refresh_discovered_labels: true,
        fresh_engine_labels: None,
        expanded_zmq_source: None,
        snapshot: None,
    };
    let mut context = WorkflowContext::new(WorkflowInstanceId::new(), data);
    UpdatePoliciesForWorkerStep
        .execute(&mut context)
        .await
        .expect("the step succeeds");

    assert!(
        !logs_contain("Restarting KV event subscription"),
        "no restart for an object the registry no longer holds"
    );
    traced_lines_assert(|lines: &[&str]| {
        match lines
            .iter()
            .filter(|line| line.contains("Starting KV event subscription"))
            .count()
        {
            1 => Ok(()),
            n => Err(format!("{n} starts; only the first worker's expected")),
        }
    });
    monitor.stop().await;
}

#[tokio::test]
async fn canceling_update_policies_for_worker_retires_unstarted_rank_stalls() {
    use smg_worker::identity::basic::StallReason;

    let (app_context, monitor) = context_under_cache_aware();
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
    app_context
        .worker_registry
        .register(Arc::clone(&rank0))
        .expect("rank0 registers");
    let id1 = app_context
        .worker_registry
        .register(Arc::clone(&old1))
        .expect("rank1 registers");
    let id2 = app_context
        .worker_registry
        .register(Arc::clone(&old2))
        .expect("rank2 registers");
    for w in [&rank0, &old1, &old2] {
        monitor.on_worker_added(w, SubscriptionKind::Events).await;
        arm_engine_wedge(w);
    }

    let new1 = make(1);
    let new2 = make(2);
    assert!(app_context.worker_registry.replace_claiming_local(
        &id1,
        Arc::clone(&new1),
        old1.revision()
    ));
    assert!(app_context.worker_registry.replace_claiming_local(
        &id2,
        Arc::clone(&new2),
        old2.revision()
    ));
    assert_eq!(new1.stall_reason(), Some(StallReason::Wedged));
    assert_eq!(new2.stall_reason(), Some(StallReason::Wedged));

    let data = WorkerUpdateWorkflowData {
        asker: WorkerJobAsker::Api,
        config: WorkerUpdateRequest {
            priority: None,
            cost: None,
            labels: None,
            api_key: None,
            health: None,
        },
        worker_url: rank0.base_url().to_string(),
        app_context: Some(Arc::clone(&app_context)),
        workers_to_update: None,
        updated_workers: Some(vec![
            Arc::clone(&rank0),
            Arc::clone(&new1),
            Arc::clone(&new2),
        ]),
        refresh_discovered_labels: false,
        fresh_engine_labels: None,
        expanded_zmq_source: None,
        snapshot: None,
    };
    let mut context = WorkflowContext::new(WorkflowInstanceId::new(), data);
    let mut step = UpdatePoliciesForWorkerStep.execute(&mut context);
    {
        let mut cx = std::task::Context::from_waker(futures::task::noop_waker_ref());
        assert!(
            std::future::Future::poll(step.as_mut(), &mut cx).is_pending(),
            "step suspends restarting rank1 before reaching rank2"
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

#[tokio::test]
async fn zmq_expansion_completes_rank_registration_and_connect_signals_when_pd_sync_panics() {
    use std::{
        sync::atomic::{AtomicBool, Ordering},
        time::Duration,
    };

    use openai_protocol::worker::WorkerStatus;
    use smg_worker::{
        health::manager::{WorkerManager, WorkerManagerConfig},
        settings::UnhealthyRemovalScope,
    };

    use crate::{
        config::RoutingMode, engine_host::labels::tests::PanicOnRankWorker,
        routers::common::snapshot::WorkerMonitor,
    };

    let mut cfg = RouterConfig::builder()
        .mode(RoutingMode::PrefillDecode {
            prefill_urls: Vec::new(),
            decode_urls: Vec::new(),
            prefill_policy: None,
            decode_policy: None,
        })
        .grpc_connection()
        .policy(PolicyConfig::cache_aware(0.5, 32, 1.1, 0, 4096))
        .build_unchecked();
    cfg.grand_central = true;
    cfg.enable_igw = true;
    let mut ctx = started_app_context(cfg);
    let loads = Arc::new(WorkerMonitor::new(
        Arc::clone(&ctx.worker_registry),
        Arc::clone(&ctx.policy_registry),
        1,
        false,
        false,
    ));
    let monitor = Arc::new(KvEventMonitor::new());
    monitor.set_worker_registry(&ctx.worker_registry);
    ctx.worker_monitor = Some(loads);
    ctx.kv_event_monitor = Some(Arc::clone(&monitor));
    let ctx = Arc::new(ctx);

    let mut health_manager = WorkerManager::start(
        Arc::clone(&ctx.worker_registry),
        WorkerManagerConfig {
            default_check_interval_secs: 60,
            remove_unhealthy: UnhealthyRemovalScope::Disabled,
        },
        None,
    );

    let armed = Arc::new(AtomicBool::new(false));
    let sd: Arc<dyn Worker> = Arc::new(PanicOnRankWorker {
        inner: Arc::new(
            BasicWorkerBuilder::new("grpc://127.0.0.1:24101")
                .worker_type(WorkerType::Decode)
                .connection_mode(ConnectionMode::Grpc)
                .runtime_type(RuntimeType::Sglang)
                .model(ModelCard::new("model-zmq-d"))
                .health_config(HealthCheckConfig {
                    disable_health_check: true,
                    ..Default::default()
                })
                .build(),
        ),
        armed: Arc::clone(&armed),
        one_shot: false,
    });
    ctx.worker_registry
        .register(Arc::clone(&sd))
        .expect("reg sd");
    UpdatePoliciesStep::register(&ctx, std::slice::from_ref(&sd), None, true)
        .await
        .expect("register sd");

    let source: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("ipc:///tmp/smg-zmq-expand-panic")
            .worker_type(WorkerType::Prefill)
            .connection_mode(ConnectionMode::Zmq)
            .runtime_type(RuntimeType::Sglang)
            .model(ModelCard::new(MODEL))
            .health_config(HealthCheckConfig {
                disable_health_check: true,
                ..Default::default()
            })
            .build(),
    );
    ctx.worker_registry
        .register(Arc::clone(&source))
        .expect("reg source");
    UpdatePoliciesStep::register(&ctx, std::slice::from_ref(&source), None, true)
        .await
        .expect("register source");

    let make_rank = |rank: usize| -> Arc<dyn Worker> {
        let w: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("ipc:///tmp/smg-zmq-expand-panic")
                .worker_type(WorkerType::Prefill)
                .connection_mode(ConnectionMode::Zmq)
                .runtime_type(RuntimeType::Sglang)
                .model(ModelCard::new(MODEL))
                .dp_config(rank, 2)
                .health_config(HealthCheckConfig {
                    disable_health_check: true,
                    ..Default::default()
                })
                .build(),
        );
        w.set_status(WorkerStatus::Pending);
        w
    };
    let rank0 = make_rank(0);
    let rank1 = make_rank(1);
    ctx.worker_registry.remove_by_url(source.url());
    ctx.worker_registry
        .register(Arc::clone(&rank0))
        .expect("reg rank0");
    ctx.worker_registry
        .register(Arc::clone(&rank1))
        .expect("reg rank1");
    assert_eq!(rank0.status(), WorkerStatus::Pending);
    assert_eq!(rank1.status(), WorkerStatus::Pending);

    // Flip PD runtime to mixed without syncing yet, then arm the gRPC worker's sync panic.
    let vp: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("grpc://127.0.0.1:24102")
            .worker_type(WorkerType::Prefill)
            .connection_mode(ConnectionMode::Grpc)
            .runtime_type(RuntimeType::Vllm)
            .model(ModelCard::new("model-zmq-vp"))
            .health_config(HealthCheckConfig {
                disable_health_check: true,
                ..Default::default()
            })
            .build(),
    );
    ctx.worker_registry
        .register(Arc::clone(&vp))
        .expect("reg vp");
    armed.store(true, Ordering::SeqCst);

    let data = WorkerUpdateWorkflowData {
        asker: WorkerJobAsker::Health,
        config: WorkerUpdateRequest {
            priority: None,
            cost: None,
            labels: None,
            api_key: None,
            health: None,
        },
        worker_url: source.url().to_string(),
        app_context: Some(Arc::clone(&ctx)),
        workers_to_update: None,
        updated_workers: Some(vec![Arc::clone(&rank0), Arc::clone(&rank1)]),
        refresh_discovered_labels: false,
        fresh_engine_labels: None,
        expanded_zmq_source: Some(Arc::clone(&source)),
        snapshot: None,
    };
    let mut context = WorkflowContext::new(WorkflowInstanceId::new(), data);
    let res = UpdatePoliciesForWorkerStep.execute(&mut context).await;
    assert!(
        matches!(res, Err(WorkflowError::StepFailed { .. })),
        "PD sync panic must still propagate as StepFailed, got: {res:?}"
    );
    assert!(
        monitor.slot_ids_for_test(rank0.url()).await.0.is_some()
            && monitor.slot_ids_for_test(rank1.url()).await.0.is_some(),
        "ZMQ ranks must still receive load streams despite PD sync panic"
    );

    tokio::time::timeout(Duration::from_secs(2), async {
        while rank0.status() != WorkerStatus::Ready || rank1.status() != WorkerStatus::Ready {
            tokio::task::yield_now().await;
        }
    })
    .await
    .expect("ZMQ ranks must still receive WorkerConnected and promote from Pending to Ready");

    armed.store(false, Ordering::SeqCst);
    health_manager.shutdown().await;
    monitor.stop().await;
}
