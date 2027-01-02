mod classic;

use std::{cell::Cell, sync::Arc};

use openai_protocol::{
    model_card::ModelCard,
    worker::{
        ConnectionMode, HealthCheckConfig, RuntimeType, WorkerSpec, WorkerType, WorkerUpdateRequest,
    },
};
use smg_grand_central::document::{RoutingSettings, PRESETS};
use smg_worker::{
    identity::basic::Worker,
    jobs::WorkerJobAsker,
    kv_events::{SubscriptionKind, MAX_CONCURRENT_SINK_REMOVALS, SINK_REMOVAL_PERMITS},
    workflow::{RemovalSelection, RemoveFromWorkerRegistryStep},
};
use wfaas::{StepExecutor, WorkflowContext, WorkflowInstanceId};

use super::{
    create_worker_removal_workflow_data, create_worker_update_workflow_data,
    create_worker_workflow_data, RegisterWorkersStep, RemoveFromPolicyRegistryStep,
    UpdatePoliciesForWorkerStep, UpdatePoliciesStep,
};
use crate::{
    app_context::{
        testing::{app_context_for_tests, classic_app_context, started_app_context},
        AppContext,
    },
    config::RouterConfig,
    kv_events::event_monitor::KvEventMonitor,
    policies::CacheAwarePolicy,
    routers::{common::snapshot::WorkerRegistry, grpc::backend_client::BasicWorkerBuilder},
    workflow::data::{WorkerRegistrationMode, WorkerRemovalWorkflowData},
};

thread_local! {
    static CLASSIC: Cell<bool> = const { Cell::new(false) };
}

fn app_context() -> Arc<AppContext> {
    let config = RouterConfig::builder()
        .round_robin_policy()
        .build_unchecked();
    if CLASSIC.get() {
        return classic::app_context(config);
    }
    Arc::new(started_app_context(config))
}

fn worker(url: &str, model: &str) -> Arc<dyn Worker> {
    Arc::new(
        BasicWorkerBuilder::new(url)
            .model(ModelCard::new(model))
            .build(),
    )
}

fn endpoint(url: &str, models: &[&str]) -> Arc<dyn Worker> {
    let cards: Vec<ModelCard> = models.iter().map(|model| ModelCard::new(*model)).collect();
    Arc::new(BasicWorkerBuilder::new(url).models(cards).build())
}

fn policy_of(app_context: &AppContext, model: &str) -> Option<&'static str> {
    if CLASSIC.get() {
        return classic::policy_of(app_context, model);
    }
    let policies = &app_context.policy_registry;
    assert_eq!(policies.classic_made_or_asked(), 0, "no policy object");
    let placing = policies.placing_profile(model)?;
    let own = |name: &str| RoutingSettings::label_profile(name, model);
    PRESETS.into_iter().find(|name| placing == own(name))
}

async fn register_as(
    app_context: &Arc<AppContext>,
    worker: Arc<dyn Worker>,
    policy: &str,
    mode: WorkerRegistrationMode,
) {
    let mut data = create_worker_workflow_data(
        WorkerSpec::new(worker.url()),
        mode,
        Arc::clone(app_context),
        WorkerJobAsker::Api,
    );
    data.final_labels
        .insert("policy".to_string(), policy.to_string());
    data.actual_workers = Some(vec![worker]);
    let mut context = WorkflowContext::new(WorkflowInstanceId::new(), data);
    RegisterWorkersStep.execute(&mut context).await.unwrap();
    UpdatePoliciesStep.execute(&mut context).await.unwrap();
}

async fn register(app_context: &Arc<AppContext>, worker: Arc<dyn Worker>, policy: &str) {
    register_as(app_context, worker, policy, WorkerRegistrationMode::Upsert).await;
}

async fn update(app_context: &Arc<AppContext>, worker: Arc<dyn Worker>) {
    let request = WorkerUpdateRequest {
        priority: None,
        cost: None,
        labels: None,
        api_key: None,
        health: None,
    };
    let mut data = create_worker_update_workflow_data(
        worker.url().to_string(),
        request,
        Arc::clone(app_context),
        WorkerJobAsker::Api,
    );
    data.updated_workers = Some(vec![worker]);
    let mut context = WorkflowContext::new(WorkflowInstanceId::new(), data);
    UpdatePoliciesForWorkerStep
        .execute(&mut context)
        .await
        .unwrap();
}

fn removal_of(
    app_context: &Arc<AppContext>,
    worker: Arc<dyn Worker>,
) -> WorkflowContext<WorkerRemovalWorkflowData> {
    let url = worker.url().to_string();
    let mut data = create_worker_removal_workflow_data(
        url.clone(),
        RemovalSelection::ByUrl(None),
        Arc::clone(app_context),
        WorkerJobAsker::Api,
    );
    data.worker_urls = vec![url];
    data.actual_workers_to_remove = Some(vec![worker]);
    WorkflowContext::new(WorkflowInstanceId::new(), data)
}

async fn remove(app_context: &Arc<AppContext>, worker: Arc<dyn Worker>) {
    let mut context = removal_of(app_context, worker);
    RemoveFromWorkerRegistryStep
        .execute(&mut context)
        .await
        .unwrap();
    RemoveFromPolicyRegistryStep
        .execute(&mut context)
        .await
        .unwrap();
}

#[tokio::test]
async fn a_batch_removal_starts_all_its_kv_cleanups_in_one_poll() {
    let monitor = Arc::new(KvEventMonitor::new());
    let mut context_with_monitor = (*app_context()).clone();
    context_with_monitor.kv_event_monitor = Some(Arc::clone(&monitor));
    let app_context = Arc::new(context_with_monitor);
    let workers: Vec<Arc<dyn Worker>> = (0..8)
        .map(|rank| {
            Arc::new(
                BasicWorkerBuilder::new(format!("grpc://127.0.0.1:{}", rank + 10))
                    .worker_type(WorkerType::Regular)
                    .connection_mode(ConnectionMode::Grpc)
                    .runtime_type(RuntimeType::TokenSpeed)
                    .model(ModelCard::new(format!("model-{rank}")))
                    .health_config(HealthCheckConfig {
                        disable_health_check: true,
                        ..Default::default()
                    })
                    .build(),
            ) as Arc<dyn Worker>
        })
        .collect();
    for worker in &workers {
        monitor
            .on_worker_added(worker, SubscriptionKind::Events)
            .await;
    }

    let permits = SINK_REMOVAL_PERMITS
        .acquire_many(MAX_CONCURRENT_SINK_REMOVALS as u32)
        .await
        .expect("the sink-removal semaphore is open");
    let mut data = create_worker_removal_workflow_data(
        workers[0].url().to_string(),
        RemovalSelection::ByUrl(None),
        Arc::clone(&app_context),
        WorkerJobAsker::Api,
    );
    data.actual_workers_to_remove = Some(workers);
    let mut context = WorkflowContext::new(WorkflowInstanceId::new(), data);
    let remaining = || {
        (0..8)
            .filter(|rank| monitor.get_indexer(&format!("model-{rank}")).is_some())
            .count()
    };
    let removal = RemoveFromPolicyRegistryStep.execute(&mut context);
    tokio::pin!(removal);
    assert!(
        futures::poll!(removal.as_mut()).is_pending(),
        "the cleanups wait at the monitor's bound"
    );
    drop(permits);

    // The step is not polled again: a cleanup it had not started stays.
    for _ in 0..200 {
        if remaining() == 0 {
            break;
        }
        tokio::time::sleep(std::time::Duration::from_millis(10)).await;
    }
    assert_eq!(remaining(), 0, "the one poll started every cleanup");
    removal.await.expect("the removal step succeeds");
    monitor.stop().await;
}

#[tokio::test]
async fn the_policy_leaves_with_the_last_worker_however_often_it_was_updated() {
    let app_context = app_context();
    let llama = worker("http://w1:8000", "llama");
    register(&app_context, Arc::clone(&llama), "cache_aware").await;
    update(&app_context, Arc::clone(&llama)).await;
    update(&app_context, Arc::clone(&llama)).await;

    remove(&app_context, llama).await;
    assert_eq!(policy_of(&app_context, "llama"), None);

    register(&app_context, worker("http://w1:8000", "llama"), "random").await;
    assert_eq!(policy_of(&app_context, "llama"), Some("random"));
}

#[tokio::test]
async fn an_update_that_lands_after_the_last_removal_builds_no_policy() {
    let app_context = app_context();
    let llama = worker("http://w1:8000", "llama");
    register(&app_context, Arc::clone(&llama), "cache_aware").await;
    remove(&app_context, Arc::clone(&llama)).await;

    update(&app_context, llama).await;
    assert_eq!(policy_of(&app_context, "llama"), None);
    register(&app_context, worker("http://w2:8000", "llama"), "random").await;
    assert_eq!(policy_of(&app_context, "llama"), Some("random"));
}

#[tokio::test]
async fn a_registration_of_a_known_url_is_the_same_worker() {
    let app_context = app_context();
    register(
        &app_context,
        worker("http://w1:8000", "llama"),
        "cache_aware",
    )
    .await;
    let again = worker("http://w1:8000", "llama");
    register(&app_context, Arc::clone(&again), "cache_aware").await;

    remove(&app_context, again).await;
    assert_eq!(policy_of(&app_context, "llama"), None);
}

#[tokio::test]
async fn the_policy_stays_while_another_worker_serves_the_model() {
    let app_context = app_context();
    let first = worker("http://w1:8000", "llama");
    register(&app_context, Arc::clone(&first), "cache_aware").await;
    let second = worker("http://w2:8000", "llama");
    register(&app_context, Arc::clone(&second), "cache_aware").await;

    remove(&app_context, first).await;
    assert_eq!(policy_of(&app_context, "llama"), Some("cache_aware"));
    remove(&app_context, second).await;
    assert_eq!(policy_of(&app_context, "llama"), None);
}

#[tokio::test]
async fn a_replacement_on_another_model_takes_the_old_models_policy() {
    let app_context = app_context();
    let llama = worker("http://w1:8000", "llama");
    register(&app_context, Arc::clone(&llama), "cache_aware").await;

    let replaces = WorkerRegistrationMode::ReplaceById {
        worker_id: app_context
            .worker_registry
            .get_id_by_url(llama.url())
            .expect("the worker is registered")
            .as_str()
            .to_string(),
        expected_revision: llama.revision(),
    };
    register_as(
        &app_context,
        worker("http://w1:8000", "qwen"),
        "random",
        replaces,
    )
    .await;

    assert_eq!(policy_of(&app_context, "llama"), None);
    assert_eq!(policy_of(&app_context, "qwen"), Some("random"));
}

#[tokio::test]
async fn the_policy_leaves_with_a_last_worker_that_serves_the_model_among_others() {
    let app_context = app_context();
    let llama = worker("http://w1:8000", "llama");
    register(&app_context, Arc::clone(&llama), "cache_aware").await;
    let both = endpoint("http://w2:8000", &["qwen", "llama"]);
    register(&app_context, Arc::clone(&both), "random").await;

    remove(&app_context, llama).await;
    assert_eq!(policy_of(&app_context, "llama"), Some("cache_aware"));
    remove(&app_context, both).await;
    assert_eq!(policy_of(&app_context, "llama"), None);
}

#[tokio::test]
async fn a_replacement_that_lists_a_model_fewer_takes_its_policy() {
    let app_context = app_context();
    let llama = worker("http://w1:8000", "llama");
    register(&app_context, Arc::clone(&llama), "cache_aware").await;
    register(
        &app_context,
        endpoint("http://w2:8000", &["qwen", "llama"]),
        "random",
    )
    .await;
    remove(&app_context, llama).await;

    register(
        &app_context,
        endpoint("http://w2:8000", &["qwen"]),
        "random",
    )
    .await;
    assert_eq!(policy_of(&app_context, "llama"), None);
    assert_eq!(policy_of(&app_context, "qwen"), Some("random"));
}

#[tokio::test]
async fn a_model_an_endpoint_stopped_listing_leaves_with_its_last_worker() {
    let app_context = app_context();
    let llama = worker("http://w1:8000", "llama");
    register(&app_context, Arc::clone(&llama), "cache_aware").await;
    let both = endpoint("http://w2:8000", &["qwen", "llama"]);
    register(&app_context, Arc::clone(&both), "random").await;
    both.set_models(vec![ModelCard::new("qwen")]);

    remove(&app_context, llama).await;
    assert_eq!(policy_of(&app_context, "llama"), None);
    assert_eq!(policy_of(&app_context, "qwen"), Some("random"));
}

#[tokio::test]
async fn a_removal_asks_after_every_model_its_worker_was_registered_with() {
    let app_context = app_context();
    let llama = worker("http://w1:8000", "llama");
    register(&app_context, Arc::clone(&llama), "cache_aware").await;
    let both = endpoint("http://w2:8000", &["qwen", "llama"]);
    register(&app_context, Arc::clone(&both), "random").await;
    remove(&app_context, llama).await;
    assert_eq!(policy_of(&app_context, "llama"), Some("cache_aware"));

    both.set_models(vec![ModelCard::new("qwen")]);
    remove(&app_context, both).await;
    assert_eq!(policy_of(&app_context, "llama"), None);
}

#[tokio::test]
async fn classic_a_removal_purges_its_worker_from_the_trees_of_the_models_it_was_registered_with() {
    let app_context = classic_app_context(RouterConfig::default());
    register(
        &app_context,
        worker("http://w1:8000", "llama"),
        "cache_aware",
    )
    .await;
    let both = endpoint("http://w2:8000", &["qwen", "llama"]);
    register(&app_context, Arc::clone(&both), "random").await;
    let policy = app_context.policy_registry.get_policy("llama").unwrap();
    let tree = policy
        .as_any()
        .downcast_ref::<CacheAwarePolicy>()
        .and_then(|policy| policy.string_tree("llama"))
        .expect("llama's cache-aware tree");
    tree.insert_text("a prompt the endpoint served", "http://w2:8000");

    both.set_models(vec![ModelCard::new("qwen")]);
    remove(&app_context, both).await;
    assert_eq!(
        classic::policy_of(&app_context, "llama"),
        Some("cache_aware")
    );
    assert!(!tree.get_tenant_char_count().contains_key("http://w2:8000"));
}

#[tokio::test]
async fn a_replacement_asks_after_a_model_its_worker_stopped_listing() {
    let app_context = app_context();
    let llama = worker("http://w1:8000", "llama");
    register(&app_context, Arc::clone(&llama), "cache_aware").await;
    let both = endpoint("http://w2:8000", &["qwen", "llama"]);
    register(&app_context, Arc::clone(&both), "random").await;
    remove(&app_context, llama).await;
    assert_eq!(policy_of(&app_context, "llama"), Some("cache_aware"));

    both.set_models(vec![ModelCard::new("qwen")]);
    register(
        &app_context,
        endpoint("http://w2:8000", &["qwen"]),
        "random",
    )
    .await;
    assert_eq!(policy_of(&app_context, "llama"), None);
    assert_eq!(policy_of(&app_context, "qwen"), Some("random"));
}

#[tokio::test]
async fn a_replacement_that_renames_the_model_takes_the_old_ids_policy() {
    let app_context = app_context();
    register(
        &app_context,
        worker("http://w1:8000", "llama-3"),
        "cache_aware",
    )
    .await;
    let renamed: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("http://w1:8000")
            .model(ModelCard::new("meta-llama/Llama-3").with_alias("llama-3"))
            .build(),
    );
    register(&app_context, renamed, "random").await;
    assert_eq!(policy_of(&app_context, "llama-3"), None);
    assert_eq!(
        policy_of(&app_context, "meta-llama/Llama-3"),
        Some("random")
    );
}

#[tokio::test]
async fn a_removal_takes_the_policy_of_the_worker_a_replacement_put_in_its_place() {
    let app_context = app_context();
    let llama = worker("http://w1:8000", "llama");
    register(&app_context, Arc::clone(&llama), "cache_aware").await;
    register(&app_context, worker("http://w1:8000", "qwen"), "random").await;

    remove(&app_context, llama).await;
    assert!(app_context
        .worker_registry
        .get_by_url("http://w1:8000")
        .is_none());
    assert_eq!(policy_of(&app_context, "qwen"), None);
}

async fn detach_exact(
    app: &Arc<AppContext>,
    url: &str,
) -> WorkflowContext<WorkerRemovalWorkflowData> {
    let registry = &app.worker_registry;
    let id = registry.get_id_by_url(url).unwrap();
    let mut ctx = removal_of(app, registry.get(&id).unwrap());
    ctx.data.config.selection =
        RemovalSelection::Exact(registry.observe_http_drain(&id).unwrap().into_parts().0);
    RemoveFromWorkerRegistryStep
        .execute(&mut ctx)
        .await
        .unwrap();
    ctx
}

#[tokio::test]
async fn strict_cleanup_republishes_labels_only_after_the_last_worker_leaves() {
    let app = app_context();
    assert_eq!(app.worker_registry.url_cleanup_wait(), None);
    let url = "http://labelled:8000";
    register(&app, worker(url, "m"), "random").await;
    assert_eq!(policy_of(&app, "m"), Some("random"));

    for rejoin in [true, false] {
        let mut ctx = detach_exact(&app, url).await;
        if rejoin {
            register(&app, worker(url, "m"), "power_of_two").await;
        }
        RemoveFromPolicyRegistryStep
            .execute(&mut ctx)
            .await
            .unwrap();
        assert_eq!(policy_of(&app, "m"), rejoin.then_some("random"));
    }
    assert_eq!(
        app.policy_registry.placing_profile("m").as_deref(),
        Some("round_robin")
    );
    register(&app, worker(url, "m"), "power_of_two").await;
    assert_eq!(policy_of(&app, "m"), Some("power_of_two"));
}

#[tokio::test]
async fn strict_cleanup_keeps_a_shadow_successor_but_releases_the_live_models_label() {
    let app = app_context();
    assert_eq!(app.worker_registry.url_cleanup_wait(), None);
    let url = "http://shadow-rejoin:8000";
    register(&app, worker(url, "m"), "random").await;
    assert_eq!(policy_of(&app, "m"), Some("random"));
    let mut ctx = detach_exact(&app, url).await;

    let shadow: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new(url)
            .model(ModelCard::new("m"))
            .label(smg_worker::labels::SHADOW_LABEL, "candidate")
            .build(),
    );
    register(&app, Arc::clone(&shadow), "least_load").await;
    RemoveFromPolicyRegistryStep
        .execute(&mut ctx)
        .await
        .unwrap();

    assert!(Arc::ptr_eq(
        &app.worker_registry.get_by_url(url).unwrap(),
        &shadow
    ));
    assert!(app.worker_registry.has_shadow_at(url));
    assert_eq!(policy_of(&app, "m"), None);
    register(&app, worker("http://live:8000", "m"), "power_of_two").await;
    assert_eq!(policy_of(&app, "m"), Some("power_of_two"));
}

#[tokio::test]
async fn an_engine_retires_labels_without_waiting_for_a_shared_registrys_url_claim() {
    use std::time::Duration;

    let app = app_context();
    let registry = &app.worker_registry;
    // A classic owner sharing this registry still needs publication guards.
    registry.enable_url_cleanup(Duration::from_secs(300));
    let url = "http://shared-registry:8000";
    register(&app, worker(url, "m"), "random").await;
    assert_eq!(policy_of(&app, "m"), Some("random"));
    let mut ctx = detach_exact(&app, url).await;
    let _held = registry.claim_url_cleanup(url).unwrap();
    tokio::time::timeout(
        Duration::from_secs(1),
        RemoveFromPolicyRegistryStep.execute(&mut ctx),
    )
    .await
    .expect("engine label retirement waited on a classic URL purge")
    .unwrap();
    assert_eq!(policy_of(&app, "m"), None);
}

#[tokio::test]
async fn exact_cleanup_retires_only_a_stream_with_no_current_owner() {
    for rejoin in [false, true] {
        let mut app = (*app_context()).clone();
        let monitor = Arc::new(KvEventMonitor::new());
        monitor.set_worker_registry(&app.worker_registry);
        app.kv_event_monitor = Some(monitor.clone());
        let app = Arc::new(app);
        let registry = &app.worker_registry;
        let url = "http://127.0.0.1:8000";
        let streaming_worker = || -> Arc<dyn Worker> {
            Arc::new(
                BasicWorkerBuilder::new(url)
                    .connection_mode(ConnectionMode::Grpc)
                    .runtime_type(RuntimeType::TokenSpeed)
                    .model(ModelCard::new("streaming"))
                    .build(),
            )
        };
        let prior = streaming_worker();
        let id = registry.register(prior.clone()).unwrap();
        monitor
            .on_worker_added(&prior, SubscriptionKind::Events)
            .await;
        assert!(registry.replace(&id, worker(url, "m")));
        let mut ctx = detach_exact(&app, url).await;
        if rejoin {
            let next = streaming_worker();
            registry.register(next.clone()).unwrap();
            monitor
                .on_worker_added(&next, SubscriptionKind::Events)
                .await;
        }
        assert!(monitor.get_indexer("streaming").is_some());
        RemoveFromPolicyRegistryStep
            .execute(&mut ctx)
            .await
            .unwrap();
        assert_eq!(monitor.get_indexer("streaming").is_some(), rejoin);
        monitor.stop().await;
    }
}

#[test]
fn classic_strict_cleanup_rechecks_publication_when_blocking_work_starts() {
    use tokio::sync::oneshot;

    // Hold only this runtime's blocking thread, not the process-wide cache semaphore.
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .max_blocking_threads(1)
        .build()
        .unwrap();
    runtime.block_on(async {
        let url = "http://strict-cleanup:8000";
        for successor in [Some("m"), Some("other"), None] {
            let app = classic_app_context(RouterConfig::default());
            assert_eq!(
                app.worker_registry.url_cleanup_wait(),
                Some(std::time::Duration::from_secs(300))
            );
            register(&app, worker(url, "m"), "cache_aware").await;
            let mut ctx = detach_exact(&app, url).await;
            let policy = app.policy_registry.get_policy("m").unwrap();
            let tree = policy
                .as_any()
                .downcast_ref::<CacheAwarePolicy>()
                .unwrap()
                .string_tree("m")
                .unwrap();
            let (release, hold) = oneshot::channel();
            let held = tokio::task::spawn_blocking(move || hold.blocking_recv());
            let cleanup = RemoveFromPolicyRegistryStep.execute(&mut ctx);
            tokio::pin!(cleanup);
            assert!(futures::poll!(&mut cleanup).is_pending());
            if let Some(model) = successor {
                register(&app, worker(url, model), "cache_aware").await;
            }
            tree.insert_text("a prompt served at this address", url);
            release.send(()).unwrap();
            held.await.unwrap().unwrap();
            cleanup.await.unwrap();
            assert_eq!(
                classic::policy_of(&app, "m").is_some(),
                successor == Some("m")
            );
            assert_eq!(
                tree.get_tenant_char_count().contains_key(url),
                successor.is_some()
            );
            if let Some(model) = successor {
                assert_eq!(classic::policy_of(&app, model), Some("cache_aware"));
            }
        }
    });
}

#[tokio::test]
async fn classic_a_removal_purges_the_cache_tenant_of_the_worker_a_replacement_put_in_its_place() {
    let app_context = classic_app_context(RouterConfig::default());
    let llama = worker("http://w1:8000", "llama");
    register(&app_context, Arc::clone(&llama), "random").await;
    register(
        &app_context,
        worker("http://w2:8000", "qwen"),
        "cache_aware",
    )
    .await;
    register(
        &app_context,
        worker("http://w1:8000", "qwen"),
        "cache_aware",
    )
    .await;
    let policy = app_context.policy_registry.get_policy("qwen").unwrap();
    let tree = policy
        .as_any()
        .downcast_ref::<CacheAwarePolicy>()
        .and_then(|policy| policy.string_tree("qwen"))
        .expect("qwen's cache-aware tree");
    tree.insert_text("a prompt the replacement served", "http://w1:8000");

    remove(&app_context, llama).await;
    assert_eq!(
        classic::policy_of(&app_context, "qwen"),
        Some("cache_aware")
    );
    assert!(!tree.get_tenant_char_count().contains_key("http://w1:8000"));
}

#[tokio::test]
async fn a_mesh_import_removed_here_leaves_the_local_workers_policy() {
    let app_context = app_context();
    register(
        &app_context,
        worker("http://w1:8000", "llama"),
        "cache_aware",
    )
    .await;
    app_context
        .worker_registry
        .on_remote_worker_state(&smg_worker::registry::RemoteWorkerState {
            worker_id: "peer-w1".to_string(),
            model_id: "llama".to_string(),
            url: "http://remote:8080".to_string(),
            health: true,
            version: 1,
            spec: vec![],
        });
    let import = app_context
        .worker_registry
        .get_by_url("http://remote:8080")
        .expect("the import");

    remove(&app_context, import).await;
    assert_eq!(policy_of(&app_context, "llama"), Some("cache_aware"));
}

async fn dial_pooled_encode_connection(
    listener: &tokio::net::TcpListener,
    url: &str,
) -> tokio::net::TcpStream {
    use std::time::Duration;

    use smg_grpc_client::tokenspeed_encoder::tokenspeed_encoder_proto::EncodeRequest;
    use smg_worker::worker::EngineDial;

    use crate::routers::{
        common::placement::CountAtSend, grpc::backend_client::send_tokenspeed_encode_rpc,
    };

    let send = tokio::time::timeout(
        Duration::from_millis(200),
        send_tokenspeed_encode_rpc(
            url,
            EngineDial::default(),
            EncodeRequest::default(),
            CountAtSend::default(),
        ),
    );
    let accept = tokio::time::timeout(Duration::from_secs(2), listener.accept());
    let (_, dialled) = tokio::join!(send, accept);
    let (pooled, _) = dialled
        .expect("the client dials inside its bound")
        .expect("the dialled connection");
    pooled
}

fn ranked_encoder(url: &str) -> Arc<dyn Worker> {
    Arc::new(
        BasicWorkerBuilder::new(url)
            .model(ModelCard::new("vision"))
            .connection_mode(ConnectionMode::Grpc)
            .dp_config(1, 2)
            .build(),
    )
}

#[tokio::test]
async fn a_removal_closes_the_encode_connection_pooled_to_its_worker() {
    use std::time::Duration;

    use tokio::io::AsyncReadExt;

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("a loopback listener");
    let url = format!("grpc://{}", listener.local_addr().expect("its address"));
    let app_context = app_context();
    let encoder = ranked_encoder(&url);
    register(&app_context, Arc::clone(&encoder), "random").await;
    let mut pooled = dial_pooled_encode_connection(&listener, &url).await;
    // Open before the removal (past the client preface), so the close below is the removal's.
    let mut preface = Vec::new();
    assert!(
        tokio::time::timeout(Duration::from_millis(200), pooled.read_to_end(&mut preface))
            .await
            .is_err(),
        "the pooled connection is open before the removal"
    );

    remove(&app_context, encoder).await;

    let mut received = Vec::new();
    tokio::time::timeout(Duration::from_secs(2), pooled.read_to_end(&mut received))
        .await
        .expect("the removal closes the pooled connection")
        .expect("a read to its end");
}

#[tokio::test]
async fn a_worker_registered_again_during_its_removal_keeps_its_pooled_encode_connection() {
    use std::time::Duration;

    use tokio::io::AsyncReadExt;

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("a loopback listener");
    let url = format!("grpc://{}", listener.local_addr().expect("its address"));
    let app_context = app_context();
    let encoder = worker(&url, "vision");
    register(&app_context, Arc::clone(&encoder), "random").await;
    let mut pooled = dial_pooled_encode_connection(&listener, &url).await;

    // A registration job does not wait for a removal job in flight: it can
    // land between the removal's two steps.
    let mut removal = removal_of(&app_context, encoder);
    RemoveFromWorkerRegistryStep
        .execute(&mut removal)
        .await
        .unwrap();
    let again = worker(&url, "vision");
    register(&app_context, Arc::clone(&again), "random").await;
    RemoveFromPolicyRegistryStep
        .execute(&mut removal)
        .await
        .unwrap();

    let mut received = Vec::new();
    assert!(
        tokio::time::timeout(
            Duration::from_millis(300),
            pooled.read_to_end(&mut received)
        )
        .await
        .is_err(),
        "the connection pooled to a URL that has a worker again stays open"
    );

    remove(&app_context, again).await;
    tokio::time::timeout(Duration::from_secs(2), pooled.read_to_end(&mut received))
        .await
        .expect("the removal that leaves no worker under the URL closes the pooled connection")
        .expect("a read to its end");
}

/// A worker imported from a mesh peer leaves by the mesh sync's registry
/// removal, which runs no removal workflow here: the task that follows the
/// registry's events closes the connections pooled to it.
async fn a_mesh_removal_closes_the_pooled_encode_connection(tokenizer_autoload_off: bool) {
    use std::time::Duration;

    use smg_worker::registry::{RemoteWorkerState, WorkerId};
    use tokio::io::AsyncReadExt;

    use crate::workflow::worker_events::spawn_worker_event_reactions;

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("a loopback listener");
    let url = format!("grpc://{}", listener.local_addr().expect("its address"));
    let config = RouterConfig::builder()
        .round_robin_policy()
        .disable_tokenizer_autoload(tokenizer_autoload_off)
        .build_unchecked();
    let app_context = app_context_for_tests(config, Arc::new(WorkerRegistry::new()));
    spawn_worker_event_reactions(&app_context);
    let encoder = ranked_encoder(&url);
    app_context
        .worker_registry
        .on_remote_worker_state(&RemoteWorkerState {
            worker_id: "peer-encoder".to_string(),
            model_id: "vision".to_string(),
            url: encoder.url().to_owned(),
            health: true,
            version: 1,
            spec: serde_json::to_vec(&encoder.metadata().spec).expect("the ranked worker"),
        });
    let mut pooled = dial_pooled_encode_connection(&listener, &url).await;
    let mut preface = Vec::new();
    assert!(
        tokio::time::timeout(Duration::from_millis(200), pooled.read_to_end(&mut preface))
            .await
            .is_err(),
        "the pooled connection is open before the removal"
    );

    app_context
        .worker_registry
        .remove_remote(&WorkerId::from_string("peer-encoder".to_string()))
        .expect("the import leaves the registry");

    let mut received = Vec::new();
    tokio::time::timeout(Duration::from_secs(2), pooled.read_to_end(&mut received))
        .await
        .expect("the mesh removal closes the pooled connection")
        .expect("a read to its end");
}

#[tokio::test]
async fn a_mesh_removal_closes_the_encode_connection_pooled_to_its_worker() {
    a_mesh_removal_closes_the_pooled_encode_connection(false).await;
}

#[tokio::test]
async fn a_mesh_removal_closes_the_pooled_encode_connection_with_tokenizer_autoload_off() {
    a_mesh_removal_closes_the_pooled_encode_connection(true).await;
}

#[tokio::test]
async fn a_worker_imported_again_under_its_url_keeps_its_pooled_encode_connection() {
    use std::time::Duration;

    use smg_worker::registry::{RemoteWorkerState, WorkerId};
    use tokio::io::AsyncReadExt;

    use crate::workflow::worker_events::spawn_worker_event_reactions;

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("a loopback listener");
    let url = format!("grpc://{}", listener.local_addr().expect("its address"));
    let config = RouterConfig::builder()
        .round_robin_policy()
        .disable_tokenizer_autoload(true)
        .build_unchecked();
    let app_context = app_context_for_tests(config, Arc::new(WorkerRegistry::new()));
    spawn_worker_event_reactions(&app_context);
    let import = |worker_id: &str| RemoteWorkerState {
        worker_id: worker_id.to_string(),
        model_id: "vision".to_string(),
        url: url.clone(),
        health: true,
        version: 1,
        spec: vec![],
    };
    app_context
        .worker_registry
        .on_remote_worker_state(&import("peer-encoder"));
    let mut pooled = dial_pooled_encode_connection(&listener, &url).await;

    // No await between the two calls: the task reads the removal with the
    // second import already under the URL.
    app_context
        .worker_registry
        .remove_remote(&WorkerId::from_string("peer-encoder".to_string()))
        .expect("the import leaves the registry");
    app_context
        .worker_registry
        .on_remote_worker_state(&import("peer-encoder-again"));
    assert!(
        app_context.worker_registry.get_by_url(&url).is_some(),
        "the second import stands under the URL"
    );

    let mut received = Vec::new();
    assert!(
        tokio::time::timeout(
            Duration::from_millis(300),
            pooled.read_to_end(&mut received)
        )
        .await
        .is_err(),
        "the connection pooled to a URL that has a worker again stays open"
    );

    app_context
        .worker_registry
        .remove_remote(&WorkerId::from_string("peer-encoder-again".to_string()))
        .expect("the second import leaves the registry");
    tokio::time::timeout(Duration::from_secs(2), pooled.read_to_end(&mut received))
        .await
        .expect("the removal that leaves no worker under the URL closes the pooled connection")
        .expect("a read to its end");
}
