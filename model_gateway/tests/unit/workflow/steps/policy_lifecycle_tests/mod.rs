//! A model's policy across the worker workflows: built from the `policy`
//! label of the model's first worker, kept through registrations, updates
//! and replacements of its workers, and dropped with the last worker this
//! node owns, so the model's next registration builds the policy its own
//! labels name.
//!
//! The cases run a second time with Grand Central on ([`engine_on`]):
//! there the label names the policy of the profile that places the model's
//! single requests in the spec in force, and no policy object is built.

mod engine_on;

use std::{cell::Cell, sync::Arc};

use openai_protocol::{
    model_card::ModelCard,
    worker::{
        ConnectionMode, HealthCheckConfig, RuntimeType, WorkerSpec, WorkerType, WorkerUpdateRequest,
    },
};
use smg_worker::{
    identity::basic::Worker,
    jobs::WorkerJobAsker,
    kv_events::{SubscriptionKind, MAX_CONCURRENT_SINK_REMOVALS, SINK_REMOVAL_PERMITS},
    workflow::RemoveFromWorkerRegistryStep,
};
use wfaas::{StepExecutor, WorkflowContext, WorkflowInstanceId};

use super::{
    create_worker_removal_workflow_data, create_worker_update_workflow_data,
    create_worker_workflow_data, RegisterWorkersStep, RemoveFromPolicyRegistryStep,
    UpdatePoliciesForWorkerStep, UpdatePoliciesStep,
};
use crate::{
    app_context::{testing::app_context_for_tests, AppContext},
    config::RouterConfig,
    policies::{kv_index::event_monitor::KvEventMonitor, CacheAwarePolicy},
    routers::{common::snapshot::WorkerRegistry, grpc::backend_client::BasicWorkerBuilder},
    workflow::data::{WorkerRegistrationMode, WorkerRemovalWorkflowData},
};

thread_local! {
    /// Whether the case on this thread runs with Grand Central on
    /// ([`engine_on::with_the_engine_on`]): its context then starts the
    /// engine, and its policy is read of the spec in force.
    static ENGINE_ON: Cell<bool> = const { Cell::new(false) };
}

fn app_context() -> Arc<AppContext> {
    let config = RouterConfig::builder()
        .round_robin_policy()
        .build_unchecked();
    if ENGINE_ON.get() {
        return engine_on::app_context(config);
    }
    app_context_for_tests(config, Arc::new(WorkerRegistry::new()))
}

fn worker(url: &str, model: &str) -> Arc<dyn Worker> {
    Arc::new(
        BasicWorkerBuilder::new(url)
            .model(ModelCard::new(model))
            .build(),
    )
}

/// A worker serving several models, as an external endpoint's worker lists
/// every model its provider serves; the first is its primary model.
fn endpoint(url: &str, models: &[&str]) -> Arc<dyn Worker> {
    let cards: Vec<ModelCard> = models.iter().map(|model| ModelCard::new(*model)).collect();
    Arc::new(BasicWorkerBuilder::new(url).models(cards).build())
}

/// The model's own policy entry, `None` once it is dropped: routing would
/// fall back to the default policy, this does not.
fn policy_of(app_context: &AppContext, model: &str) -> Option<&'static str> {
    if ENGINE_ON.get() {
        return engine_on::policy_of(app_context, model);
    }
    app_context
        .policy_registry
        .get_policy(model)
        .map(|policy| policy.name())
}

/// Register `worker` with `policy` as its `policy` label the way the
/// registration workflow does: the registry write under `mode`, then the
/// policies.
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

/// `POST /workers`, a startup or discovery registration of a known URL.
async fn register(app_context: &Arc<AppContext>, worker: Arc<dyn Worker>, policy: &str) {
    register_as(app_context, worker, policy, WorkerRegistrationMode::Upsert).await;
}

/// A `PATCH` or a label refresh: both end in the update workflow's
/// policies step.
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

/// The removal job of `DELETE /workers/{id}` for `worker`, before its steps.
fn removal_of(
    app_context: &Arc<AppContext>,
    worker: Arc<dyn Worker>,
) -> WorkflowContext<WorkerRemovalWorkflowData> {
    let url = worker.url().to_string();
    let mut data = create_worker_removal_workflow_data(
        url.clone(),
        None,
        Arc::clone(app_context),
        WorkerJobAsker::Api,
    );
    data.worker_urls = vec![url];
    data.actual_workers_to_remove = Some(vec![worker]);
    WorkflowContext::new(WorkflowInstanceId::new(), data)
}

/// `DELETE /workers/{id}`: out of the worker registry, then the policies.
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

    // Hold the monitor's purge permits, so every cleanup the step's one
    // poll starts waits at that bound.
    let permits = SINK_REMOVAL_PERMITS
        .acquire_many(MAX_CONCURRENT_SINK_REMOVALS as u32)
        .await
        .expect("the sink-removal semaphore is open");
    let mut data = create_worker_removal_workflow_data(
        workers[0].url().to_string(),
        None,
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

    // The model's next first worker names its own policy.
    register(&app_context, worker("http://w1:8000", "llama"), "random").await;
    assert_eq!(policy_of(&app_context, "llama"), Some("random"));
}

#[tokio::test]
async fn an_update_that_lands_after_the_last_removal_builds_no_policy() {
    // A PATCH found llama's only worker, then a DELETE removed it and the
    // policy before the update's policies step ran. That step leaves llama
    // without a policy, so the next registration builds its own label's.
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

    // `PUT /workers/{id}` keeps the URL; this body serves another model.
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
    // Its registration builds qwen's policy; it serves llama besides.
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

    // The endpoint registered again, its provider serving qwen alone: no
    // worker of this node serves llama any more.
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
    // A refresh of the endpoint's model list on a routing miss dropped
    // llama, and left the model index as the registration wrote it: llama's
    // own worker is its last.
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
    // The endpoint outlived llama's own worker, then a refresh dropped
    // llama from its list: its removal still asks after llama.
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
async fn a_removal_purges_its_worker_from_the_trees_of_the_models_it_was_registered_with() {
    // As above, with llama's policy kept by llama's own worker: the URL
    // leaves llama's tree, though the refreshed list no longer names llama.
    let app_context = app_context();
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
    assert_eq!(policy_of(&app_context, "llama"), Some("cache_aware"));
    assert!(!tree.get_tenant_char_count().contains_key("http://w2:8000"));
}

#[tokio::test]
async fn a_replacement_asks_after_a_model_its_worker_stopped_listing() {
    // The endpoint outlived llama's own worker, a refresh dropped llama from
    // its list, then the endpoint registered again listing qwen alone.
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
    // The replacement serves the model under a new id and keeps the old one
    // as an alias. The routers resolve an alias before any policy lookup, so
    // no request reaches the old id's policy any more.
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
    // The removal found llama's worker, then a registration replaced it at
    // its URL during the drain: the registry step removes the replacement,
    // and qwen's policy goes with qwen's last worker.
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

#[tokio::test]
async fn a_removal_purges_the_cache_tenant_of_the_worker_a_replacement_put_in_its_place() {
    // As above, with qwen's policy kept by qwen's other worker: the URL the
    // registry step removed leaves qwen's tree, not only llama's.
    let app_context = app_context();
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
    assert_eq!(policy_of(&app_context, "qwen"), Some("cache_aware"));
    assert!(!tree.get_tenant_char_count().contains_key("http://w1:8000"));
}

#[tokio::test]
async fn a_mesh_import_removed_here_leaves_the_local_workers_policy() {
    // The import never added to the model's workers here, so its removal
    // must not end a policy a local worker still routes by.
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

/// Sends one encode call to a peer that answers nothing and hands back the
/// connection the call dialled: the send ends at its bound and leaves that
/// connection in the pool. The accept is bounded too: a client that never
/// dials fails the test instead of hanging it.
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
    // Open before the removal (past the client preface), so the close below
    // is the removal's.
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

/// The removal step closes the pool of a URL only while no worker stands
/// under it: a worker registered again under the URL between the registry
/// step and the policy step, where the removal waits for its KV cleanups,
/// keeps the URL's pool.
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

    // The removal that leaves no worker under the URL closes it.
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

    // What the mesh sync does with a peer's tombstone.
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

/// The task closes the pool of a URL only while no worker stands under it: a
/// worker registered again under the URL before the task reads the removal
/// keeps the connection it dialled.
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

    // The removal that leaves no worker under the URL closes it.
    app_context
        .worker_registry
        .remove_remote(&WorkerId::from_string("peer-encoder-again".to_string()))
        .expect("the second import leaves the registry");
    tokio::time::timeout(Duration::from_secs(2), pooled.read_to_end(&mut received))
        .await
        .expect("the removal that leaves no worker under the URL closes the pooled connection")
        .expect("a read to its end");
}

/// A gRPC worker imported through mesh sync bypasses local registration
/// workflows, so the registry event loop opens its KV-event stream on import
/// and retires it when the peer removes the worker.
#[tokio::test]
async fn a_mesh_imported_grpc_worker_opens_and_retires_its_kv_event_stream() {
    use std::time::Duration;

    use smg_worker::registry::{RemoteWorkerState, WorkerId};

    use crate::{config::PolicyConfig, workflow::worker_events::spawn_worker_event_reactions};

    const MODEL: &str = "qwen3";
    let config = RouterConfig::builder()
        .policy(PolicyConfig::cache_aware(0.5, 32, 1.1, 0, 4096))
        .disable_tokenizer_autoload(true)
        .build_unchecked();
    let mut context = AppContext::clone(&app_context_for_tests(
        config,
        Arc::new(WorkerRegistry::new()),
    ));
    let monitor = Arc::new(KvEventMonitor::new());
    context
        .policy_registry
        .set_kv_event_monitor(Some(Arc::clone(&monitor)));
    context.kv_event_monitor = Some(Arc::clone(&monitor));
    monitor.set_worker_registry(&context.worker_registry);
    let app_context = Arc::new(context);
    spawn_worker_event_reactions(&app_context);

    let worker = BasicWorkerBuilder::new("grpc://127.0.0.1:1")
        .worker_type(WorkerType::Regular)
        .connection_mode(ConnectionMode::Grpc)
        .runtime_type(RuntimeType::TokenSpeed)
        .model(ModelCard::new(MODEL))
        .health_config(HealthCheckConfig {
            disable_health_check: true,
            ..Default::default()
        })
        .build();
    app_context
        .worker_registry
        .on_remote_worker_state(&RemoteWorkerState {
            worker_id: "peer-grpc".to_string(),
            model_id: MODEL.to_string(),
            url: worker.url().to_owned(),
            health: true,
            version: 1,
            spec: serde_json::to_vec(&worker.metadata().spec).expect("serializable worker spec"),
        });

    let deadline = tokio::time::Instant::now() + Duration::from_secs(2);
    while monitor.get_indexer(MODEL).is_none() && tokio::time::Instant::now() < deadline {
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    assert!(
        monitor.get_indexer(MODEL).is_some(),
        "mesh-imported gRPC worker must open a KV-event stream"
    );

    app_context
        .worker_registry
        .remove_remote(&WorkerId::from_string("peer-grpc".to_string()))
        .expect("mesh worker removed");
    let deadline = tokio::time::Instant::now() + Duration::from_secs(2);
    while monitor.get_indexer(MODEL).is_some() && tokio::time::Instant::now() < deadline {
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    assert!(
        monitor.get_indexer(MODEL).is_none(),
        "mesh worker removal must retire its KV-event stream"
    );
    monitor.stop().await;
}

/// Under `round_robin` with load monitoring enabled, a mesh-imported gRPC
/// worker opens a load-only stream, restarts it on mesh replacement, and
/// retires it on mesh removal.
#[tokio::test]
async fn a_mesh_imported_grpc_worker_opens_a_load_stream_and_restarts_on_replacement() {
    use std::time::Duration;

    use smg_worker::{
        kv_events::SubscriptionKind,
        registry::{RemoteWorkerState, WorkerId},
    };

    use crate::{
        routers::common::snapshot::WorkerMonitor,
        workflow::worker_events::spawn_worker_event_reactions,
    };

    const MODEL: &str = "qwen3";
    const URL: &str = "grpc://127.0.0.1:2";
    let config = RouterConfig::builder()
        .round_robin_policy()
        .disable_tokenizer_autoload(true)
        .build_unchecked();
    let mut context = AppContext::clone(&app_context_for_tests(
        config,
        Arc::new(WorkerRegistry::new()),
    ));
    let worker_monitor = Arc::new(WorkerMonitor::new(
        Arc::clone(&context.worker_registry),
        Arc::clone(&context.policy_registry),
        10,
        false,
        false,
    ));
    let monitor = Arc::new(KvEventMonitor::new());
    monitor.set_load_sink(&worker_monitor);
    monitor.set_worker_registry(&context.worker_registry);
    context.worker_monitor = Some(worker_monitor);
    context.kv_event_monitor = Some(Arc::clone(&monitor));
    let app_context = Arc::new(context);
    spawn_worker_event_reactions(&app_context);

    let import = |version: u64, priority: u32| {
        let worker = BasicWorkerBuilder::new(URL)
            .worker_type(WorkerType::Regular)
            .connection_mode(ConnectionMode::Grpc)
            .runtime_type(RuntimeType::TokenSpeed)
            .model(ModelCard::new(MODEL))
            .priority(priority)
            .health_config(HealthCheckConfig {
                disable_health_check: true,
                ..Default::default()
            })
            .build();
        RemoteWorkerState {
            worker_id: "peer-loads".to_string(),
            model_id: MODEL.to_string(),
            url: URL.to_string(),
            health: true,
            version,
            spec: serde_json::to_vec(&worker.metadata().spec).expect("serializable spec"),
        }
    };

    app_context
        .worker_registry
        .on_remote_worker_state(&import(1, 50));
    let deadline = tokio::time::Instant::now() + Duration::from_secs(2);
    while monitor.subscription_kind(URL).await != Some(SubscriptionKind::Loads)
        && tokio::time::Instant::now() < deadline
    {
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    assert_eq!(
        monitor.subscription_kind(URL).await,
        Some(SubscriptionKind::Loads),
        "mesh-imported gRPC worker opens a load-only stream under round_robin"
    );
    assert!(monitor.get_indexer(MODEL).is_none());
    let first_id = monitor.slot_ids(URL).await.0.expect("active load stream");

    app_context
        .worker_registry
        .on_remote_worker_state(&import(2, 60));
    let deadline = tokio::time::Instant::now() + Duration::from_secs(2);
    let mut second_id = None;
    while tokio::time::Instant::now() < deadline {
        if let Some(id) = monitor.slot_ids(URL).await.0 {
            if id != first_id {
                second_id = Some(id);
                break;
            }
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    let second_id = second_id.expect("restarted load stream");
    assert_ne!(second_id, first_id, "mesh replacement restarts the stream");
    assert_eq!(
        monitor.subscription_kind(URL).await,
        Some(SubscriptionKind::Loads)
    );

    app_context
        .worker_registry
        .remove_remote(&WorkerId::from_string("peer-loads".to_string()))
        .expect("mesh worker removed");
    let deadline = tokio::time::Instant::now() + Duration::from_secs(2);
    while monitor.slot_ids(URL).await != (None, None) && tokio::time::Instant::now() < deadline {
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    assert_eq!(monitor.slot_ids(URL).await, (None, None));
    monitor.stop().await;
}

/// Startup reconciliation opens streams for mesh workers already present in
/// the registry, and broadcast lag reconciliation opens newly imported ones
/// while retiring removed ones.
#[tokio::test]
async fn a_mesh_worker_at_startup_and_across_broadcast_lag_reconciles_its_stream() {
    use std::time::Duration;

    use openai_protocol::worker::WorkerStatus;
    use smg_worker::registry::{RemoteWorkerState, WorkerId};

    use crate::{config::PolicyConfig, workflow::worker_events::spawn_worker_event_reactions};

    const MODEL: &str = "qwen3";
    const FIRST_URL: &str = "grpc://127.0.0.1:3";
    const SECOND_URL: &str = "grpc://127.0.0.1:4";
    let config = RouterConfig::builder()
        .policy(PolicyConfig::cache_aware(0.5, 32, 1.1, 0, 4096))
        .disable_tokenizer_autoload(true)
        .build_unchecked();
    let mut context = AppContext::clone(&app_context_for_tests(
        config,
        Arc::new(WorkerRegistry::new()),
    ));
    let monitor = Arc::new(KvEventMonitor::new());
    context
        .policy_registry
        .set_kv_event_monitor(Some(Arc::clone(&monitor)));
    context.kv_event_monitor = Some(Arc::clone(&monitor));
    monitor.set_worker_registry(&context.worker_registry);
    let app_context = Arc::new(context);

    let remote = |id: &str, url: &str| {
        let worker = BasicWorkerBuilder::new(url)
            .worker_type(WorkerType::Regular)
            .connection_mode(ConnectionMode::Grpc)
            .runtime_type(RuntimeType::TokenSpeed)
            .model(ModelCard::new(MODEL))
            .health_config(HealthCheckConfig {
                disable_health_check: true,
                ..Default::default()
            })
            .build();
        RemoteWorkerState {
            worker_id: id.to_string(),
            model_id: MODEL.to_string(),
            url: url.to_string(),
            health: true,
            version: 1,
            spec: serde_json::to_vec(&worker.metadata().spec).expect("serializable spec"),
        }
    };

    // Imported before spawn_worker_event_reactions starts.
    app_context
        .worker_registry
        .on_remote_worker_state(&remote("peer-startup", FIRST_URL));
    spawn_worker_event_reactions(&app_context);

    let deadline = tokio::time::Instant::now() + Duration::from_secs(2);
    while monitor.slot_ids(FIRST_URL).await.0.is_none() && tokio::time::Instant::now() < deadline {
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    assert!(
        monitor.slot_ids(FIRST_URL).await.0.is_some(),
        "startup reconciliation opens stream for pre-existing mesh worker"
    );

    // Overflow the 1024-slot broadcast channel without yielding so the reaction
    // task observes RecvError::Lagged and reconciles against the registry.
    app_context
        .worker_registry
        .remove_remote(&WorkerId::from_string("peer-startup".to_string()))
        .expect("startup worker removed");
    app_context
        .worker_registry
        .on_remote_worker_state(&remote("peer-after-lag", SECOND_URL));
    let filler = BasicWorkerBuilder::new("http://127.0.0.1:5")
        .model(ModelCard::new(MODEL))
        .health_config(HealthCheckConfig {
            disable_health_check: true,
            ..Default::default()
        })
        .build();
    let filler_arc: Arc<dyn Worker> = Arc::new(filler);
    let filler_id = app_context
        .worker_registry
        .register(Arc::clone(&filler_arc))
        .expect("filler registered");
    for step in 0..1100 {
        let status = if step % 2 == 0 {
            WorkerStatus::Ready
        } else {
            WorkerStatus::NotReady
        };
        app_context
            .worker_registry
            .transition_status(&filler_id, status);
    }

    let deadline = tokio::time::Instant::now() + Duration::from_secs(2);
    while (monitor.slot_ids(FIRST_URL).await != (None, None)
        || monitor.slot_ids(SECOND_URL).await.0.is_none())
        && tokio::time::Instant::now() < deadline
    {
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    assert_eq!(
        monitor.slot_ids(FIRST_URL).await,
        (None, None),
        "lag reconciliation retires removed mesh worker stream"
    );
    assert!(
        monitor.slot_ids(SECOND_URL).await.0.is_some(),
        "lag reconciliation opens stream for newly imported mesh worker"
    );
    monitor.stop().await;
}

/// A gateway following a controller opens no KV-event or load streams even for
/// mesh-imported workers; the controller owns those streams.
#[tokio::test]
async fn a_controller_followed_worker_opens_no_kv_or_load_stream() {
    use std::time::Duration;

    use smg_worker::registry::RemoteWorkerState;

    use crate::{config::PolicyConfig, workflow::worker_events::spawn_worker_event_reactions};

    const MODEL: &str = "qwen3";
    const URL: &str = "grpc://127.0.0.1:6";
    let config = RouterConfig {
        grand_central: true,
        grand_central_address: Some("127.0.0.1:1".to_owned()),
        policy: PolicyConfig::cache_aware(0.5, 32, 1.1, 0, 4096),
        ..RouterConfig::default()
    };
    let app = Arc::new(
        AppContext::from_config(config, 60, None, None)
            .await
            .expect("gateway starts"),
    );
    assert!(app.follows_controller());
    spawn_worker_event_reactions(&app);

    let worker = BasicWorkerBuilder::new(URL)
        .worker_type(WorkerType::Regular)
        .connection_mode(ConnectionMode::Grpc)
        .runtime_type(RuntimeType::TokenSpeed)
        .model(ModelCard::new(MODEL))
        .health_config(HealthCheckConfig {
            disable_health_check: true,
            ..Default::default()
        })
        .build();
    app.worker_registry
        .on_remote_worker_state(&RemoteWorkerState {
            worker_id: "peer-under-controller".to_string(),
            model_id: MODEL.to_string(),
            url: URL.to_string(),
            health: true,
            version: 1,
            spec: serde_json::to_vec(&worker.metadata().spec).expect("serializable spec"),
        });
    tokio::time::sleep(Duration::from_millis(150)).await;
    let monitor = app
        .kv_event_monitor
        .as_ref()
        .expect("monitor exists on context");
    assert_eq!(monitor.slot_ids(URL).await, (None, None));
    assert!(monitor.get_indexer(MODEL).is_none());
    monitor.stop().await;
}

/// Broadcast lag recovery checks actual collector slots against the registry,
/// so a stream opened outside the event listener (for example by the spec
/// reconciler) whose registration and removal were both dropped in a lag is
/// still retired.
#[tokio::test]
async fn lag_recovery_retires_a_stream_opened_outside_worker_events() {
    use std::time::Duration;

    use openai_protocol::worker::WorkerStatus;
    use smg_worker::{
        kv_events::SubscriptionKind,
        registry::{RemoteWorkerState, WorkerId},
    };

    use crate::{config::PolicyConfig, workflow::worker_events::spawn_worker_event_reactions};

    const MODEL: &str = "qwen3";
    const ORPHAN_URL: &str = "grpc://127.0.0.1:7";
    let config = RouterConfig::builder()
        .policy(PolicyConfig::cache_aware(0.5, 32, 1.1, 0, 4096))
        .disable_tokenizer_autoload(true)
        .build_unchecked();
    let mut context = AppContext::clone(&app_context_for_tests(
        config,
        Arc::new(WorkerRegistry::new()),
    ));
    let monitor = Arc::new(KvEventMonitor::new());
    context
        .policy_registry
        .set_kv_event_monitor(Some(Arc::clone(&monitor)));
    context.kv_event_monitor = Some(Arc::clone(&monitor));
    monitor.set_worker_registry(&context.worker_registry);
    let app_context = Arc::new(context);
    spawn_worker_event_reactions(&app_context);
    tokio::time::sleep(Duration::from_millis(50)).await;

    let spec_worker = BasicWorkerBuilder::new(ORPHAN_URL)
        .worker_type(WorkerType::Regular)
        .connection_mode(ConnectionMode::Grpc)
        .runtime_type(RuntimeType::TokenSpeed)
        .model(ModelCard::new(MODEL))
        .health_config(HealthCheckConfig {
            disable_health_check: true,
            ..Default::default()
        })
        .build();
    app_context
        .worker_registry
        .on_remote_worker_state(&RemoteWorkerState {
            worker_id: "peer-orphan".to_string(),
            model_id: MODEL.to_string(),
            url: ORPHAN_URL.to_string(),
            health: true,
            version: 1,
            spec: serde_json::to_vec(&spec_worker.metadata().spec).expect("serializable spec"),
        });
    let imported = app_context
        .worker_registry
        .get_by_url(ORPHAN_URL)
        .expect("imported worker");
    // Simulate the spec reconciler opening the stream before worker_events
    // processes Registered, then losing both Registered and Removed to lag.
    monitor
        .reconcile_worker(&imported, Some(SubscriptionKind::Events))
        .await;
    assert!(monitor.slot_ids(ORPHAN_URL).await.0.is_some());

    app_context
        .worker_registry
        .remove_remote(&WorkerId::from_string("peer-orphan".to_string()))
        .expect("orphan removed");
    let filler: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("http://127.0.0.1:8")
            .model(ModelCard::new(MODEL))
            .health_config(HealthCheckConfig {
                disable_health_check: true,
                ..Default::default()
            })
            .build(),
    );
    let filler_id = app_context
        .worker_registry
        .register(filler)
        .expect("filler registered");
    for step in 0..1100 {
        let status = if step % 2 == 0 {
            WorkerStatus::Ready
        } else {
            WorkerStatus::NotReady
        };
        app_context
            .worker_registry
            .transition_status(&filler_id, status);
    }

    let deadline = tokio::time::Instant::now() + Duration::from_secs(2);
    while monitor.slot_ids(ORPHAN_URL).await != (None, None)
        && tokio::time::Instant::now() < deadline
    {
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    assert_eq!(
        monitor.slot_ids(ORPHAN_URL).await,
        (None, None),
        "lag recovery must retire streams opened outside worker_events"
    );
    monitor.stop().await;
}

/// Local worker removals belong to `RemoveFromPolicyRegistryStep::forget`, so
/// `spawn_worker_event_reactions` must not race it for local worker slots.
#[tokio::test]
async fn a_local_worker_removal_leaves_its_stream_to_the_removal_workflow() {
    use std::time::Duration;

    use smg_worker::kv_events::SubscriptionKind;

    use crate::{config::PolicyConfig, workflow::worker_events::spawn_worker_event_reactions};

    const MODEL: &str = "qwen3";
    const URL: &str = "grpc://127.0.0.1:9";
    let config = RouterConfig::builder()
        .policy(PolicyConfig::cache_aware(0.5, 32, 1.1, 0, 4096))
        .disable_tokenizer_autoload(true)
        .build_unchecked();
    let mut context = AppContext::clone(&app_context_for_tests(
        config,
        Arc::new(WorkerRegistry::new()),
    ));
    let monitor = Arc::new(KvEventMonitor::new());
    context
        .policy_registry
        .set_kv_event_monitor(Some(Arc::clone(&monitor)));
    context.kv_event_monitor = Some(Arc::clone(&monitor));
    monitor.set_worker_registry(&context.worker_registry);
    let app_context = Arc::new(context);
    spawn_worker_event_reactions(&app_context);

    let worker: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new(URL)
            .worker_type(WorkerType::Regular)
            .connection_mode(ConnectionMode::Grpc)
            .runtime_type(RuntimeType::TokenSpeed)
            .model(ModelCard::new(MODEL))
            .health_config(HealthCheckConfig {
                disable_health_check: true,
                ..Default::default()
            })
            .build(),
    );
    let id = app_context
        .worker_registry
        .register(Arc::clone(&worker))
        .expect("local worker registers");
    monitor
        .on_worker_added(&worker, SubscriptionKind::Events)
        .await;
    tokio::time::sleep(Duration::from_millis(50)).await;

    app_context
        .worker_registry
        .remove(&id)
        .expect("local worker removed");
    tokio::time::sleep(Duration::from_millis(100)).await;
    assert!(
        monitor.slot_ids(URL).await.0.is_some(),
        "event task must not claim a local worker's stream removal from the workflow"
    );

    monitor.on_worker_removed(URL).await;
    assert_eq!(monitor.slot_ids(URL).await, (None, None));
    monitor.stop().await;
}

/// Under Grand Central label mode (no supplied spec), a local worker's `policy`
/// label and later `on_model_unserved` must reconcile existing mesh imports.
#[tokio::test]
async fn a_label_policy_change_reconciles_existing_mesh_worker_streams() {
    use std::time::Duration;

    use smg_worker::{kv_events::SubscriptionKind, registry::RemoteWorkerState};

    use crate::{
        config::PolicyConfig,
        workflow::{
            steps::shared::UpdatePoliciesStep, worker_events::spawn_worker_event_reactions,
        },
    };

    const MODEL: &str = "qwen3";
    const MESH_URL: &str = "grpc://127.0.0.1:10";
    const LOCAL_URL: &str = "grpc://127.0.0.1:11";
    let config = RouterConfig {
        grand_central: true,
        policy: PolicyConfig::RoundRobin,
        disable_tokenizer_autoload: true,
        ..RouterConfig::default()
    };
    let app = Arc::new(
        Box::pin(AppContext::from_config(config, 60, None, None))
            .await
            .expect("gateway starts"),
    );
    let monitor = app
        .kv_event_monitor
        .as_ref()
        .expect("monitor exists on context");
    spawn_worker_event_reactions(&app);

    let mesh_spec = BasicWorkerBuilder::new(MESH_URL)
        .worker_type(WorkerType::Regular)
        .connection_mode(ConnectionMode::Grpc)
        .runtime_type(RuntimeType::TokenSpeed)
        .model(ModelCard::new(MODEL))
        .health_config(HealthCheckConfig {
            disable_health_check: true,
            ..Default::default()
        })
        .build();
    app.worker_registry
        .on_remote_worker_state(&RemoteWorkerState {
            worker_id: "peer-label".to_string(),
            model_id: MODEL.to_string(),
            url: MESH_URL.to_string(),
            health: true,
            version: 1,
            spec: serde_json::to_vec(&mesh_spec.metadata().spec).expect("serializable spec"),
        });
    let deadline = tokio::time::Instant::now() + Duration::from_secs(2);
    while monitor.subscription_kind(MESH_URL).await != Some(SubscriptionKind::Loads)
        && tokio::time::Instant::now() < deadline
    {
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    assert_eq!(
        monitor.subscription_kind(MESH_URL).await,
        Some(SubscriptionKind::Loads)
    );

    let local: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new(LOCAL_URL)
            .worker_type(WorkerType::Regular)
            .connection_mode(ConnectionMode::Grpc)
            .runtime_type(RuntimeType::TokenSpeed)
            .model(ModelCard::new(MODEL))
            .health_config(HealthCheckConfig {
                disable_health_check: true,
                ..Default::default()
            })
            .build(),
    );
    let local_id = app
        .worker_registry
        .register(Arc::clone(&local))
        .expect("local registers");
    UpdatePoliciesStep::register(&app, std::slice::from_ref(&local), Some("cache_aware")).await;

    let deadline = tokio::time::Instant::now() + Duration::from_secs(2);
    while monitor.subscription_kind(MESH_URL).await != Some(SubscriptionKind::Events)
        && tokio::time::Instant::now() < deadline
    {
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    assert_eq!(
        monitor.subscription_kind(MESH_URL).await,
        Some(SubscriptionKind::Events),
        "label-driven cache_aware spec must upgrade existing mesh worker to Events"
    );

    app.worker_registry.remove(&local_id);
    monitor.on_worker_removed(LOCAL_URL).await;
    app.policy_registry.on_model_unserved(MODEL);

    let deadline = tokio::time::Instant::now() + Duration::from_secs(2);
    while monitor.subscription_kind(MESH_URL).await != Some(SubscriptionKind::Loads)
        && tokio::time::Instant::now() < deadline
    {
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    assert_eq!(
        monitor.subscription_kind(MESH_URL).await,
        Some(SubscriptionKind::Loads),
        "on_model_unserved must downgrade mesh worker back to Loads"
    );
    monitor.stop().await;
}

/// Under classic policies, creating or removing a per-model policy must
/// reconcile existing mesh imports' streams.
#[tokio::test]
async fn a_classic_model_policy_change_reconciles_existing_mesh_worker_streams() {
    use std::time::Duration;

    use smg_worker::{kv_events::SubscriptionKind, registry::RemoteWorkerState};

    use crate::{
        routers::common::snapshot::WorkerMonitor,
        workflow::{
            steps::shared::UpdatePoliciesStep, worker_events::spawn_worker_event_reactions,
        },
    };

    const MODEL: &str = "qwen3";
    const MESH_URL: &str = "grpc://127.0.0.1:12";
    const LOCAL_URL: &str = "grpc://127.0.0.1:13";
    let config = RouterConfig::builder()
        .round_robin_policy()
        .disable_tokenizer_autoload(true)
        .build_unchecked();
    let mut context = AppContext::clone(&app_context_for_tests(
        config,
        Arc::new(WorkerRegistry::new()),
    ));
    let worker_monitor = Arc::new(WorkerMonitor::new(
        Arc::clone(&context.worker_registry),
        Arc::clone(&context.policy_registry),
        10,
        false,
        false,
    ));
    let monitor = Arc::new(KvEventMonitor::new());
    monitor.set_load_sink(&worker_monitor);
    monitor.set_worker_registry(&context.worker_registry);
    context
        .policy_registry
        .set_kv_event_monitor(Some(Arc::clone(&monitor)));
    context.worker_monitor = Some(worker_monitor);
    context.kv_event_monitor = Some(Arc::clone(&monitor));
    let app = Arc::new(context);
    spawn_worker_event_reactions(&app);

    let mesh_spec = BasicWorkerBuilder::new(MESH_URL)
        .worker_type(WorkerType::Regular)
        .connection_mode(ConnectionMode::Grpc)
        .runtime_type(RuntimeType::TokenSpeed)
        .model(ModelCard::new(MODEL))
        .health_config(HealthCheckConfig {
            disable_health_check: true,
            ..Default::default()
        })
        .build();
    app.worker_registry
        .on_remote_worker_state(&RemoteWorkerState {
            worker_id: "peer-classic".to_string(),
            model_id: MODEL.to_string(),
            url: MESH_URL.to_string(),
            health: true,
            version: 1,
            spec: serde_json::to_vec(&mesh_spec.metadata().spec).expect("serializable spec"),
        });
    let deadline = tokio::time::Instant::now() + Duration::from_secs(2);
    while monitor.subscription_kind(MESH_URL).await != Some(SubscriptionKind::Loads)
        && tokio::time::Instant::now() < deadline
    {
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    assert_eq!(
        monitor.subscription_kind(MESH_URL).await,
        Some(SubscriptionKind::Loads)
    );

    let local: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new(LOCAL_URL)
            .worker_type(WorkerType::Regular)
            .connection_mode(ConnectionMode::Grpc)
            .runtime_type(RuntimeType::TokenSpeed)
            .model(ModelCard::new(MODEL))
            .health_config(HealthCheckConfig {
                disable_health_check: true,
                ..Default::default()
            })
            .build(),
    );
    let local_id = app
        .worker_registry
        .register(Arc::clone(&local))
        .expect("local registers");
    UpdatePoliciesStep::register(&app, std::slice::from_ref(&local), Some("cache_aware")).await;

    let deadline = tokio::time::Instant::now() + Duration::from_secs(2);
    while monitor.subscription_kind(MESH_URL).await != Some(SubscriptionKind::Events)
        && tokio::time::Instant::now() < deadline
    {
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    assert_eq!(
        monitor.subscription_kind(MESH_URL).await,
        Some(SubscriptionKind::Events),
        "classic per-model cache_aware policy must upgrade existing mesh worker to Events"
    );

    app.worker_registry.remove(&local_id);
    monitor.on_worker_removed(LOCAL_URL).await;
    app.policy_registry.on_model_unserved(MODEL);

    let deadline = tokio::time::Instant::now() + Duration::from_secs(2);
    while monitor.subscription_kind(MESH_URL).await != Some(SubscriptionKind::Loads)
        && tokio::time::Instant::now() < deadline
    {
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    assert_eq!(
        monitor.subscription_kind(MESH_URL).await,
        Some(SubscriptionKind::Loads),
        "classic on_model_unserved must downgrade mesh worker back to Loads"
    );
    monitor.stop().await;
}

/// A mesh worker removed while `event = None` recovery (startup or lag) is
/// mid-way through `retire_unheld` (after `retire_unheld` already spared its
/// URL) must still have its stream retired when its queued `Removed` event is
/// drained.
#[tokio::test]
async fn recovery_retires_a_mesh_worker_removed_during_retire_unheld() {
    use std::time::Duration;

    use smg_worker::{
        kv_events::SubscriptionKind,
        registry::{RemoteWorkerState, WorkerId},
    };

    use crate::{config::PolicyConfig, workflow::worker_events::spawn_worker_event_reactions};

    const MODEL: &str = "qwen3";
    // `retire_unheld` walks sorted URLs, so `VICTIM_URL` is checked and spared
    // deterministically before `BLOCKER_URL` pauses on `SINK_REMOVAL_PERMITS`.
    const VICTIM_URL: &str = "grpc://127.0.0.1:4000";
    const BLOCKER_URL: &str = "grpc://127.0.0.1:4001";
    let config = RouterConfig::builder()
        .policy(PolicyConfig::cache_aware(0.5, 32, 1.1, 0, 4096))
        .disable_tokenizer_autoload(true)
        .build_unchecked();
    let mut context = AppContext::clone(&app_context_for_tests(
        config,
        Arc::new(WorkerRegistry::new()),
    ));
    let monitor = Arc::new(KvEventMonitor::new());
    context
        .policy_registry
        .set_kv_event_monitor(Some(Arc::clone(&monitor)));
    context.kv_event_monitor = Some(Arc::clone(&monitor));
    monitor.set_worker_registry(&context.worker_registry);
    let app_context = Arc::new(context);

    let import = |id: &str, url: &str| {
        let worker = BasicWorkerBuilder::new(url)
            .worker_type(WorkerType::Regular)
            .connection_mode(ConnectionMode::Grpc)
            .runtime_type(RuntimeType::TokenSpeed)
            .model(ModelCard::new(MODEL))
            .health_config(HealthCheckConfig {
                disable_health_check: true,
                ..Default::default()
            })
            .build();
        app_context
            .worker_registry
            .on_remote_worker_state(&RemoteWorkerState {
                worker_id: id.to_string(),
                model_id: MODEL.to_string(),
                url: url.to_string(),
                health: true,
                version: 1,
                spec: serde_json::to_vec(&worker.metadata().spec).expect("serializable spec"),
            });
    };

    for (id, url) in [("peer-victim", VICTIM_URL), ("peer-blocker", BLOCKER_URL)] {
        import(id, url);
        let worker = app_context
            .worker_registry
            .get_by_url(url)
            .expect("imported worker");
        monitor
            .on_worker_added(&worker, SubscriptionKind::Events)
            .await;
    }
    let deadline = tokio::time::Instant::now() + Duration::from_secs(2);
    while !monitor.get_indexer(MODEL).is_some_and(|idx| {
        idx.worker_id(VICTIM_URL).is_some() && idx.worker_id(BLOCKER_URL).is_some()
    }) && tokio::time::Instant::now() < deadline
    {
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    let indexer = monitor.get_indexer(MODEL).expect("model indexer exists");
    assert!(indexer.worker_id(VICTIM_URL).is_some());
    assert!(indexer.worker_id(BLOCKER_URL).is_some());

    // Pause `retire_unheld` on `BLOCKER_URL` after it has spared `VICTIM_URL`.
    let permits = SINK_REMOVAL_PERMITS
        .acquire_many(MAX_CONCURRENT_SINK_REMOVALS as u32)
        .await
        .expect("sink-removal semaphore open");
    app_context
        .worker_registry
        .remove_remote(&WorkerId::from_string("peer-blocker".to_string()))
        .expect("blocker worker removed");

    spawn_worker_event_reactions(&app_context);

    let deadline = tokio::time::Instant::now() + Duration::from_secs(5);
    while monitor.slot_ids(BLOCKER_URL).await.1.is_none() && tokio::time::Instant::now() < deadline
    {
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    assert!(
        monitor.slot_ids(BLOCKER_URL).await.1.is_some(),
        "retire_unheld must reach and pause on blocker after sparing victim"
    );
    assert!(
        monitor.slot_ids(VICTIM_URL).await.0.is_some(),
        "victim stream must still be active after retire_unheld spared it"
    );

    // Remove the spared victim while `retire_unheld` is paused on the blocker,
    // then release the barrier.
    app_context
        .worker_registry
        .remove_remote(&WorkerId::from_string("peer-victim".to_string()))
        .expect("victim worker removed");
    drop(permits);

    let deadline = tokio::time::Instant::now() + Duration::from_secs(2);
    while (monitor.slot_ids(BLOCKER_URL).await != (None, None)
        || monitor.slot_ids(VICTIM_URL).await != (None, None))
        && tokio::time::Instant::now() < deadline
    {
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    assert_eq!(monitor.slot_ids(BLOCKER_URL).await, (None, None));
    assert_eq!(
        monitor.slot_ids(VICTIM_URL).await,
        (None, None),
        "victim mesh worker removed while retire_unheld was paused must have its stream retired"
    );
    monitor.stop().await;
}

#[tokio::test]
async fn recovery_at_index_cap_enrolls_newcomer_after_spared_victim_is_removed() {
    use std::time::Duration;

    use smg_worker::registry::{RemoteWorkerState, WorkerId};

    use crate::{config::PolicyConfig, workflow::worker_events::spawn_worker_event_reactions};

    const MODEL: &str = "qwen3";
    // `retire_unheld` walks sorted URLs, so `KEEPER_URL` and `VICTIM_URL` are
    // spared before `BLOCKER_URL` pauses on `SINK_REMOVAL_PERMITS`. `KEEPER_URL`
    // keeps the model's indexer (and its filler slots) alive across removals.
    const KEEPER_URL: &str = "grpc://127.0.0.1:4009";
    const VICTIM_URL: &str = "grpc://127.0.0.1:4010";
    const BLOCKER_URL: &str = "grpc://127.0.0.1:4011";
    const NEWCOMER_A_URL: &str = "grpc://127.0.0.1:4012";
    const NEWCOMER_B_URL: &str = "grpc://127.0.0.1:4013";
    let config = RouterConfig::builder()
        .policy(PolicyConfig::cache_aware(0.5, 32, 1.1, 0, 4096))
        .disable_tokenizer_autoload(true)
        .build_unchecked();
    let mut context = AppContext::clone(&app_context_for_tests(
        config,
        Arc::new(WorkerRegistry::new()),
    ));
    let monitor = Arc::new(KvEventMonitor::new());
    context
        .policy_registry
        .set_kv_event_monitor(Some(Arc::clone(&monitor)));
    context.kv_event_monitor = Some(Arc::clone(&monitor));
    monitor.set_worker_registry(&context.worker_registry);
    let app_context = Arc::new(context);

    let import = |id: &str, url: &str| {
        let worker = BasicWorkerBuilder::new(url)
            .worker_type(WorkerType::Regular)
            .connection_mode(ConnectionMode::Grpc)
            .runtime_type(RuntimeType::TokenSpeed)
            .model(ModelCard::new(MODEL))
            .health_config(HealthCheckConfig {
                disable_health_check: true,
                ..Default::default()
            })
            .build();
        app_context
            .worker_registry
            .on_remote_worker_state(&RemoteWorkerState {
                worker_id: id.to_string(),
                model_id: MODEL.to_string(),
                url: url.to_string(),
                health: true,
                version: 1,
                spec: serde_json::to_vec(&worker.metadata().spec).expect("serializable spec"),
            });
    };

    for (id, url) in [
        ("peer-keeper", KEEPER_URL),
        ("peer-victim", VICTIM_URL),
        ("peer-blocker", BLOCKER_URL),
    ] {
        import(id, url);
        let worker = app_context
            .worker_registry
            .get_by_url(url)
            .expect("imported worker");
        monitor
            .on_worker_added(&worker, SubscriptionKind::Events)
            .await;
    }
    let deadline = tokio::time::Instant::now() + Duration::from_secs(2);
    while !monitor.get_indexer(MODEL).is_some_and(|idx| {
        idx.worker_id(KEEPER_URL).is_some()
            && idx.worker_id(VICTIM_URL).is_some()
            && idx.worker_id(BLOCKER_URL).is_some()
    }) && tokio::time::Instant::now() < deadline
    {
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    let indexer = monitor.get_indexer(MODEL).expect("model indexer exists");
    assert!(indexer.worker_id(KEEPER_URL).is_some());
    assert!(indexer.worker_id(VICTIM_URL).is_some());
    assert!(indexer.worker_id(BLOCKER_URL).is_some());

    // Fill the remaining 1,021 slots up to CHAIN_INDEX_MAX_WORKERS (1,024).
    for i in 0..1021 {
        indexer
            .intern_worker(&format!("filler-{i}"))
            .expect("filler fits");
    }
    assert!(indexer.intern_worker("overflow").is_err());

    let permits = SINK_REMOVAL_PERMITS
        .acquire_many(MAX_CONCURRENT_SINK_REMOVALS as u32)
        .await
        .expect("sink-removal semaphore open");
    app_context
        .worker_registry
        .remove_remote(&WorkerId::from_string("peer-blocker".to_string()))
        .expect("blocker worker removed");

    spawn_worker_event_reactions(&app_context);

    let deadline = tokio::time::Instant::now() + Duration::from_secs(5);
    while monitor.slot_ids(BLOCKER_URL).await.1.is_none() && tokio::time::Instant::now() < deadline
    {
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    assert!(
        monitor.slot_ids(BLOCKER_URL).await.1.is_some(),
        "retire_unheld must pause on blocker after sparing victim"
    );
    assert!(
        monitor.slot_ids(VICTIM_URL).await.0.is_some(),
        "victim stream must still be active after retire_unheld spared it"
    );

    // While paused on blocker, remove the spared victim and import two newcomers
    // (total fleet stays at 1,024: 1,021 fillers + keeper + 2 newcomers).
    app_context
        .worker_registry
        .remove_remote(&WorkerId::from_string("peer-victim".to_string()))
        .expect("victim worker removed");
    import("peer-newcomer-a", NEWCOMER_A_URL);
    import("peer-newcomer-b", NEWCOMER_B_URL);
    drop(permits);

    let deadline = tokio::time::Instant::now() + Duration::from_secs(5);
    while (monitor.slot_ids(BLOCKER_URL).await != (None, None)
        || monitor.slot_ids(VICTIM_URL).await != (None, None)
        || monitor.subscription_kind(NEWCOMER_A_URL).await != Some(SubscriptionKind::Events)
        || monitor.subscription_kind(NEWCOMER_B_URL).await != Some(SubscriptionKind::Events)
        || (indexer.worker_id(NEWCOMER_A_URL).is_none()
            && !monitor.task_ended(NEWCOMER_A_URL).await)
        || (indexer.worker_id(NEWCOMER_B_URL).is_none()
            && !monitor.task_ended(NEWCOMER_B_URL).await))
        && tokio::time::Instant::now() < deadline
    {
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    assert_eq!(monitor.slot_ids(BLOCKER_URL).await, (None, None));
    assert_eq!(monitor.slot_ids(VICTIM_URL).await, (None, None));
    for url in [NEWCOMER_A_URL, NEWCOMER_B_URL] {
        assert_eq!(
            monitor.subscription_kind(url).await,
            Some(SubscriptionKind::Events),
            "{url} must hold an Events stream after recovery"
        );
        assert!(
            !monitor.task_ended(url).await,
            "{url} must not fail enrollment with WorkerIdExhausted"
        );
        assert!(
            indexer.worker_id(url).is_some(),
            "{url} must be interned in the model's KV index"
        );
    }
    monitor.stop().await;
}
