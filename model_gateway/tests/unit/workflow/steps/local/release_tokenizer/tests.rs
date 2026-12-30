use std::{
    sync::{mpsc, Arc},
    thread,
    time::Duration,
};

use llm_multimodal::PreProcessorConfig;
use llm_tokenizer::{mock::MockTokenizer, traits::Tokenizer, LoadOutcome, TokenizerRegistry};
use openai_protocol::model_card::ModelCard;
use smg_worker::{
    identity::basic::{ConnectionMode, Worker},
    jobs::WorkerJobAsker,
    workflow::RemoveFromWorkerRegistryStep,
};
use tokio::sync::Notify;
use tracing::Level;
use wfaas::{StepExecutor, WorkflowContext, WorkflowInstanceId};

use super::ReleaseTokenizerStep;
use crate::{
    app_context::{testing::app_context_for_tests, AppContext},
    config::RouterConfig,
    observability::logging::test_support::{test_subscriber, LinesAtWarnOrAbove},
    routers::{
        common::snapshot::WorkerRegistry,
        grpc::{backend_client::BasicWorkerBuilder, multimodal::MultimodalModelConfig},
    },
    workflow::{
        data::WorkerRemovalWorkflowData,
        note_tokenizer_removed,
        steps::local::{create_worker_removal_workflow_data, RemoveFromPolicyRegistryStep},
        tokenizer_registration::test_support::{lock_failure_entry, model_on_other_shard},
        TokenizerLoadFailure,
    },
};

fn app_context() -> Arc<AppContext> {
    app_context_for_tests(
        RouterConfig::builder()
            .round_robin_policy()
            .build_unchecked(),
        Arc::new(WorkerRegistry::new()),
    )
}

fn worker(app_context: &AppContext, url: &str, model: &str, source: &str) -> Arc<dyn Worker> {
    let worker: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new(url)
            .model(ModelCard::new(model))
            .label("tokenizer_path", source)
            .connection_mode(ConnectionMode::Grpc)
            .build(),
    );
    app_context.worker_registry.register(Arc::clone(&worker));
    worker
}

async fn tokenizer(app_context: &AppContext, name: &str, source: &str) {
    app_context
        .tokenizer_registry
        .load(&TokenizerRegistry::generate_id(), name, source, || async {
            Ok(Arc::new(MockTokenizer::default()) as Arc<dyn Tokenizer>)
        })
        .await
        .unwrap();
}

/// As in registration, only a fresh load marks the entry as worker-owned.
async fn worker_tokenizer(app_context: &AppContext, name: &str, source: &str) {
    let outcome = app_context
        .tokenizer_registry
        .load(&TokenizerRegistry::generate_id(), name, source, || async {
            Ok(Arc::new(MockTokenizer::default()) as Arc<dyn Tokenizer>)
        })
        .await
        .unwrap();
    if let LoadOutcome::Loaded { id } = outcome {
        app_context.worker_loaded_tokenizers.insert(id);
    }
}

async fn remove_from_registries(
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
    let mut context = WorkflowContext::new(WorkflowInstanceId::new(), data);
    RemoveFromWorkerRegistryStep
        .execute(&mut context)
        .await
        .unwrap();
    RemoveFromPolicyRegistryStep
        .execute(&mut context)
        .await
        .unwrap();
    context
}

async fn remove(app_context: &Arc<AppContext>, worker: Arc<dyn Worker>) {
    let mut context = remove_from_registries(app_context, worker).await;
    ReleaseTokenizerStep.execute(&mut context).await.unwrap();
}

fn http_worker(app_context: &AppContext, url: &str, model: &str, source: &str) -> Arc<dyn Worker> {
    let worker: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new(url)
            .model(ModelCard::new(model))
            .label("tokenizer_path", source)
            .connection_mode(ConnectionMode::Http)
            .build(),
    );
    app_context.worker_registry.register(Arc::clone(&worker));
    worker
}

fn bare_http_worker(app_context: &AppContext, url: &str, model: &str) -> Arc<dyn Worker> {
    let worker: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new(url)
            .model(ModelCard::new(model))
            .connection_mode(ConnectionMode::Http)
            .build(),
    );
    app_context.worker_registry.register(Arc::clone(&worker));
    worker
}

async fn settle() {
    for _ in 0..16 {
        tokio::task::yield_now().await;
    }
}

/// Hold the per-name lock until `gate` fires. On success, record worker ownership under
/// that lock before publication, as the registration loader does.
fn competing_load(
    app_context: &Arc<AppContext>,
    name: &str,
    gate: Arc<Notify>,
    succeeds: bool,
) -> tokio::task::JoinHandle<Result<LoadOutcome, llm_tokenizer::LoadError>> {
    let registry = Arc::clone(&app_context.tokenizer_registry);
    let loaded_by_workers = Arc::clone(&app_context.worker_loaded_tokenizers);
    let name = name.to_string();
    let id = TokenizerRegistry::generate_id();
    #[expect(
        clippy::disallowed_methods,
        reason = "the test awaits the task it spawns"
    )]
    tokio::spawn(async move {
        registry
            .load(&id.clone(), &name, "/tok/m", || async move {
                gate.notified().await;
                if succeeds {
                    loaded_by_workers.insert(id);
                    Ok(Arc::new(MockTokenizer::default()) as Arc<dyn Tokenizer>)
                } else {
                    Err("the source did not load".to_string())
                }
            })
            .await
    })
}

#[tokio::test]
async fn the_tokenizer_leaves_with_the_models_last_worker() {
    let app_context = app_context();
    let first = worker(&app_context, "http://w1:8000", "m", "/tok/m");
    let second = worker(&app_context, "http://w2:8000", "m", "/tok/m");
    worker_tokenizer(&app_context, "m", "/tok/m").await;

    remove(&app_context, first).await;
    assert!(
        app_context.tokenizer_registry.contains("m"),
        "another worker serves the model"
    );
    remove(&app_context, second).await;
    assert!(
        !app_context.tokenizer_registry.contains("m"),
        "the model's last worker left"
    );
    assert!(app_context.tokenizer_registry.is_empty());
}

#[tokio::test]
async fn an_operators_tokenizer_under_a_workers_model_stays() {
    let app_context = app_context();
    let only = worker(&app_context, "http://w1:8000", "m", "/tok/m");
    tokenizer(&app_context, "m", "/tok/operator").await;

    remove(&app_context, only).await;
    assert!(
        app_context.tokenizer_registry.contains("m"),
        "no worker's registration loaded it"
    );
}

/// Release checks every advertised model ID and keeps only canonically served models.
#[tokio::test]
async fn removing_a_multi_model_worker_releases_every_unserved_model_tokenizer() {
    let app_context = app_context();
    let endpoint: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("http://e:8000")
            .models(vec![
                ModelCard::new("a"),
                ModelCard::new("b"),
                ModelCard::new("c"),
                ModelCard::new("d"),
            ])
            .label("tokenizer_path", "/tok/shared")
            .connection_mode(ConnectionMode::Grpc)
            .build(),
    );
    let peer: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("http://p:8000")
            .model(ModelCard::new("c").with_alias("d"))
            .label("tokenizer_path", "/tok/shared")
            .connection_mode(ConnectionMode::Grpc)
            .build(),
    );
    app_context.worker_registry.register(Arc::clone(&endpoint));
    for model in ["a", "b", "c", "d"] {
        worker_tokenizer(&app_context, model, "/tok/shared").await;
    }

    let mut context = remove_from_registries(&app_context, endpoint).await;
    app_context.worker_registry.register(peer);
    assert_eq!(
        app_context
            .worker_registry
            .resolve_model_alias("d")
            .as_deref(),
        Some("c")
    );
    assert!(app_context.worker_registry.contains_model("d"));
    assert!(!app_context.worker_registry.contains_canonical_model("d"));

    ReleaseTokenizerStep.execute(&mut context).await.unwrap();
    assert!(
        !app_context.tokenizer_registry.contains("a"),
        "primary model is no longer served"
    );
    assert!(
        !app_context.tokenizer_registry.contains("b"),
        "unserved secondary model is released"
    );
    assert!(
        app_context.tokenizer_registry.contains("c"),
        "secondary model still served by peer stays"
    );
    assert!(
        !app_context.tokenizer_registry.contains("d"),
        "secondary model left only as an alias is released"
    );
}

#[tokio::test]
#[expect(
    deprecated,
    reason = "the paths of release 1.17 stay until a breaking release"
)]
async fn removing_last_canonical_worker_clears_terminal_failure_and_keeps_in_flight() {
    let app_context = app_context();
    let endpoint: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("http://e:8000")
            .models(vec![
                ModelCard::new("a"),
                ModelCard::new("b"),
                ModelCard::new("c"),
            ])
            .connection_mode(ConnectionMode::Grpc)
            .build(),
    );
    let peer: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("http://p:8000")
            .model(ModelCard::new("c").with_alias("d"))
            .connection_mode(ConnectionMode::Grpc)
            .build(),
    );
    app_context.worker_registry.register(Arc::clone(&endpoint));
    app_context.worker_registry.register(peer);
    app_context.tokenizer_load_failures.load_started("a");
    app_context.tokenizer_load_failures.load_started("a");
    assert!(app_context
        .tokenizer_load_failures
        .record("b", TokenizerLoadFailure::Failed("load failed".to_owned())));
    assert!(app_context
        .tokenizer_load_failures
        .record("c", TokenizerLoadFailure::Failed("still served".to_owned())));
    assert!(app_context
        .tokenizer_load_failures
        .record("d", TokenizerLoadFailure::Failed("alias only".to_owned())));

    remove(&app_context, endpoint).await;
    assert_eq!(app_context.tokenizer_load_failures.get("b"), None);
    assert!(matches!(
        app_context.tokenizer_load_failures.get("c"),
        Some(TokenizerLoadFailure::Failed(_))
    ));
    assert!(!app_context.tokenizer_load_failures.load_ended("a"));
    assert!(app_context.tokenizer_load_failures.load_ended("a"));

    ReleaseTokenizerStep::release_if_unserved(&app_context, "d");
    ReleaseTokenizerStep::release_if_unserved(&app_context, "c");
    assert_eq!(app_context.tokenizer_load_failures.get("d"), None);
    assert!(matches!(
        app_context.tokenizer_load_failures.get("c"),
        Some(TokenizerLoadFailure::Failed(_))
    ));
}

#[tokio::test]
#[expect(
    deprecated,
    reason = "the paths of release 1.17 stay until a breaking release"
)]
async fn last_worker_cleanup_clears_in_flight_removal_marker_without_dropping_count() {
    let warns = LinesAtWarnOrAbove::default();
    let _sub = test_subscriber(warns.clone());
    let removed_warns = || {
        warns
            .lines()
            .iter()
            .filter(|(level, msg)| {
                *level == Level::WARN && msg.contains("Tokenizer removed for a served model")
            })
            .count()
    };

    let app_context = app_context();
    let endpoint: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("http://last-a:8000")
            .models(vec![ModelCard::new("a"), ModelCard::new("b")])
            .connection_mode(ConnectionMode::Grpc)
            .build(),
    );
    app_context.worker_registry.register(Arc::clone(&endpoint));
    app_context.tokenizer_load_failures.load_started("a");
    app_context.tokenizer_load_failures.load_started("a");
    app_context.tokenizer_load_failures.load_started("b");
    note_tokenizer_removed(
        &app_context.tokenizer_load_failures,
        &app_context.worker_registry,
        "a",
    );
    note_tokenizer_removed(
        &app_context.tokenizer_load_failures,
        &app_context.worker_registry,
        "b",
    );
    assert_eq!(removed_warns(), 0);

    let mut context = remove_from_registries(&app_context, endpoint).await;
    let alias_peer: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("http://alias-a:8000")
            .model(ModelCard::new("c").with_alias("a"))
            .connection_mode(ConnectionMode::Grpc)
            .build(),
    );
    app_context.worker_registry.register(alias_peer);
    assert_eq!(
        app_context
            .worker_registry
            .resolve_model_alias("a")
            .as_deref(),
        Some("c")
    );
    assert!(!app_context.worker_registry.contains_canonical_model("a"));
    ReleaseTokenizerStep.execute(&mut context).await.unwrap();

    assert_eq!(app_context.tokenizer_load_failures.in_flight_count("a"), 2);
    assert_eq!(app_context.tokenizer_load_failures.in_flight_count("b"), 1);
    assert!(!app_context.tokenizer_load_failures.load_ended("a"));
    assert!(app_context.tokenizer_load_failures.load_ended("a"));
    assert_eq!(
        app_context.tokenizer_load_failures.get("a"),
        None,
        "execute cleanup must clear stale removal marker for alias-only model without promoting Removed"
    );
    assert!(!app_context.tokenizer_load_failures.blocks_auto_reload("a"));
    assert!(app_context.tokenizer_load_failures.load_ended("b"));
    assert_eq!(
        app_context.tokenizer_load_failures.get("b"),
        None,
        "execute cleanup must clear stale removal marker for unserved model without promoting Removed"
    );
    assert_eq!(removed_warns(), 0);

    let u_worker: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("http://only-u:8000")
            .model(ModelCard::new("u"))
            .connection_mode(ConnectionMode::Grpc)
            .build(),
    );
    let u_id = app_context.worker_registry.register(u_worker).unwrap();
    app_context.tokenizer_load_failures.load_started("u");
    app_context.tokenizer_load_failures.load_started("u");
    note_tokenizer_removed(
        &app_context.tokenizer_load_failures,
        &app_context.worker_registry,
        "u",
    );
    app_context.worker_registry.remove(&u_id);
    ReleaseTokenizerStep::release_if_unserved(&app_context, "u");
    assert_eq!(app_context.tokenizer_load_failures.in_flight_count("u"), 2);
    assert!(!app_context.tokenizer_load_failures.load_ended("u"));
    assert!(app_context.tokenizer_load_failures.load_ended("u"));
    assert_eq!(
        app_context.tokenizer_load_failures.get("u"),
        None,
        "release_if_unserved must clear stale removal marker while preserving in_flight count"
    );
    assert_eq!(removed_warns(), 0);

    let _still_here = worker(&app_context, "http://kept:8000", "kept", "/tok/kept");
    app_context.tokenizer_load_failures.load_started("kept");
    note_tokenizer_removed(
        &app_context.tokenizer_load_failures,
        &app_context.worker_registry,
        "kept",
    );
    ReleaseTokenizerStep::release_if_unserved(&app_context, "kept");
    assert!(!app_context
        .tokenizer_load_failures
        .clear_if_idle("kept", || !app_context
            .worker_registry
            .contains_canonical_model("kept")));
    assert_eq!(
        app_context.tokenizer_load_failures.in_flight_count("kept"),
        1
    );
    assert!(app_context.tokenizer_load_failures.load_ended("kept"));
    assert_eq!(
        app_context.tokenizer_load_failures.get("kept"),
        Some(TokenizerLoadFailure::Removed)
    );
    assert_eq!(removed_warns(), 1);

    let lag_worker: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("http://lag-w:8000")
            .model(ModelCard::new("lag"))
            .connection_mode(ConnectionMode::Grpc)
            .build(),
    );
    let lag_id = app_context.worker_registry.register(lag_worker).unwrap();
    app_context.tokenizer_load_failures.load_started("lag");
    note_tokenizer_removed(
        &app_context.tokenizer_load_failures,
        &app_context.worker_registry,
        "lag",
    );
    app_context.worker_registry.remove(&lag_id);
    let to_reconcile = app_context.tokenizer_load_failures.failed_models();
    assert!(
        to_reconcile.iter().any(|m| m == "lag"),
        "lag reconciliation must see unserved models carrying removed_during_flight"
    );
    for model_id in to_reconcile {
        ReleaseTokenizerStep::release_if_unserved(&app_context, &model_id);
    }
    assert_eq!(
        app_context.tokenizer_load_failures.in_flight_count("lag"),
        1
    );
    assert!(app_context.tokenizer_load_failures.load_ended("lag"));
    assert_eq!(app_context.tokenizer_load_failures.get("lag"), None);
    assert_eq!(removed_warns(), 1);
}

#[tokio::test]
#[expect(
    deprecated,
    reason = "the paths of release 1.17 stay until a breaking release"
)]
async fn cleanup_does_not_erase_concurrent_replacement_no_source_failure() {
    let app_context = app_context();
    let sentinel = model_on_other_shard(&app_context.tokenizer_load_failures, "m");
    let first: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("http://w1:8000")
            .models(vec![ModelCard::new(&sentinel), ModelCard::new("m")])
            .connection_mode(ConnectionMode::Grpc)
            .build(),
    );
    app_context.worker_registry.register(Arc::clone(&first));
    assert!(app_context
        .tokenizer_load_failures
        .record(&sentinel, TokenizerLoadFailure::Failed("old".to_owned())));
    assert!(app_context
        .tokenizer_load_failures
        .record("m", TokenizerLoadFailure::Failed("old".to_owned())));
    let mut context = remove_from_registries(&app_context, first).await;

    let mut guard = lock_failure_entry(&app_context.tokenizer_load_failures, "m");
    let cleanup = thread::spawn(move || {
        tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap()
            .block_on(async move {
                ReleaseTokenizerStep.execute(&mut context).await.unwrap();
            });
    });
    tokio::time::timeout(Duration::from_secs(2), async {
        while app_context.tokenizer_load_failures.get(&sentinel).is_some() {
            tokio::task::yield_now().await;
        }
    })
    .await
    .expect("execute reached the failure cleanup loop");
    tokio::time::sleep(Duration::from_millis(30)).await;

    let replacement: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("http://w2:8000")
            .model(ModelCard::new("m"))
            .connection_mode(ConnectionMode::Grpc)
            .build(),
    );
    app_context.worker_registry.register(replacement);
    guard.set_failure(TokenizerLoadFailure::NoSource);
    drop(guard);
    cleanup.join().unwrap();
    assert_eq!(
        app_context.tokenizer_load_failures.get("m"),
        Some(TokenizerLoadFailure::NoSource),
        "ReleaseTokenizerStep::execute must not erase a replacement worker's NoSource failure"
    );

    let app_context2 = app_context_for_tests(
        RouterConfig::builder()
            .round_robin_policy()
            .build_unchecked(),
        Arc::new(WorkerRegistry::new()),
    );
    assert!(app_context2
        .tokenizer_load_failures
        .record("m", TokenizerLoadFailure::Failed("old".to_owned())));
    let mut guard2 = lock_failure_entry(&app_context2.tokenizer_load_failures, "m");
    let (started_tx, started_rx) = mpsc::channel();
    let ctx2 = Arc::clone(&app_context2);
    let cleanup2 = thread::spawn(move || {
        started_tx.send(()).unwrap();
        ReleaseTokenizerStep::release_if_unserved(&ctx2, "m");
    });
    started_rx.recv().unwrap();
    tokio::time::sleep(Duration::from_millis(30)).await;

    let replacement2: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("http://w3:8000")
            .model(ModelCard::new("m"))
            .connection_mode(ConnectionMode::Grpc)
            .build(),
    );
    app_context2.worker_registry.register(replacement2);
    guard2.set_failure(TokenizerLoadFailure::NoSource);
    drop(guard2);
    cleanup2.join().unwrap();
    assert_eq!(
        app_context2.tokenizer_load_failures.get("m"),
        Some(TokenizerLoadFailure::NoSource),
        "release_if_unserved must not erase a replacement worker's NoSource failure"
    );

    app_context2
        .tokenizer_load_failures
        .load_started("inflight-only");
    ReleaseTokenizerStep::release_if_unserved(&app_context2, "inflight-only");
    assert!(app_context2
        .tokenizer_load_failures
        .blocks_auto_reload("inflight-only"));
    assert!(app_context2
        .tokenizer_load_failures
        .load_ended("inflight-only"));
}

#[tokio::test]
async fn autoload_disabled_keeps_the_entry() {
    let app_context = app_context_for_tests(
        RouterConfig::builder()
            .round_robin_policy()
            .disable_tokenizer_autoload(true)
            .build_unchecked(),
        Arc::new(WorkerRegistry::new()),
    );
    let only = worker(&app_context, "http://w1:8000", "m", "/tok/m");
    worker_tokenizer(&app_context, "m", "/tok/m").await;

    remove(&app_context, only).await;
    assert!(
        app_context.tokenizer_registry.contains("m"),
        "the gateway manages no tokenizer with autoload off"
    );
}

#[tokio::test]
async fn a_mixed_pools_tokenizer_leaves_with_its_last_worker_of_either_wire() {
    for grpc_first in [true, false] {
        let app_context = app_context();
        let grpc = worker(&app_context, "http://w1:8000", "m", "/tok/m");
        let http = http_worker(&app_context, "http://w2:8000", "m", "/tok/m");
        worker_tokenizer(&app_context, "m", "/tok/m").await;
        let (first, last) = if grpc_first {
            (grpc, http)
        } else {
            (http, grpc)
        };

        remove(&app_context, first).await;
        assert!(
            app_context.tokenizer_registry.contains("m"),
            "a worker of the other wire serves the model (gRPC first: {grpc_first})"
        );
        remove(&app_context, last).await;
        assert!(
            !app_context.tokenizer_registry.contains("m"),
            "the model's last worker left (gRPC first: {grpc_first})"
        );
    }
}

#[tokio::test]
async fn the_startup_entry_stays_when_an_http_workers_model_is_the_model_path() {
    let app_context = app_context_for_tests(
        RouterConfig::builder()
            .round_robin_policy()
            .model_path("/models/m")
            .build_unchecked(),
        Arc::new(WorkerRegistry::new()),
    );
    tokenizer(&app_context, "/models/m", "/models/m").await;
    let only = bare_http_worker(&app_context, "http://w1:8000", "/models/m");

    remove(&app_context, only).await;
    assert!(
        app_context.tokenizer_registry.contains("/models/m"),
        "the startup entry after its last HTTP worker left"
    );

    bare_http_worker(&app_context, "http://w1:8000", "/models/m");
    assert!(
        app_context.tokenizer_registry.get("/models/m").is_some(),
        "the worker added again finds the startup entry"
    );
}

#[tokio::test]
async fn a_registration_under_the_release_keeps_the_entry() {
    let app_context = app_context();
    let first = worker(&app_context, "http://w1:8000", "m", "/tok/m");
    worker_tokenizer(&app_context, "m", "/tok/m").await;
    let id = app_context.tokenizer_registry.get_by_name("m").unwrap().id;
    remove_from_registries(&app_context, Arc::clone(&first)).await;

    let candidates = ReleaseTokenizerStep::candidates(&app_context, &[&first]);
    assert_eq!(candidates, vec![("m".to_string(), id.clone())]);
    worker(&app_context, "http://w2:8000", "m", "/tok/m");
    worker_tokenizer(&app_context, "m", "/tok/m").await;

    assert!(!ReleaseTokenizerStep::release(&app_context, "m", &id));
    settle().await;
    let entry = app_context.tokenizer_registry.get_by_name("m").unwrap();
    assert_eq!(entry.id, id, "the entry went back as it was");
}

/// Between removal and `put_back`, a registration can take the per-name lock and hold it
/// past the step's budget. A separate task lets `put_back` wait for the load to finish.
#[tokio::test]
async fn a_put_back_waits_out_a_competing_load_that_succeeds() {
    let app_context = app_context();
    let first = worker(&app_context, "http://w1:8000", "m", "/tok/m");
    worker_tokenizer(&app_context, "m", "/tok/m").await;
    let old = app_context.tokenizer_registry.get_by_name("m").unwrap().id;
    app_context.multimodal_config_registry.insert(
        old.clone(),
        Arc::new(MultimodalModelConfig::new(
            serde_json::json!({}),
            PreProcessorConfig::default(),
            None,
        )),
    );
    remove_from_registries(&app_context, Arc::clone(&first)).await;

    let removed = app_context.tokenizer_registry.remove("m").unwrap();
    worker(&app_context, "http://w2:8000", "m", "/tok/m");
    let gate = Arc::new(Notify::new());
    let competing = competing_load(&app_context, "m", Arc::clone(&gate), true);
    settle().await;
    #[expect(
        clippy::disallowed_methods,
        reason = "the test awaits the task it spawns"
    )]
    let put_back = tokio::spawn(ReleaseTokenizerStep::put_back(
        Arc::clone(&app_context),
        removed,
    ));
    settle().await;
    assert!(
        !put_back.is_finished(),
        "the put-back waits on the lock the competing load holds"
    );

    gate.notify_one();
    let outcome = competing.await.unwrap().unwrap();
    let LoadOutcome::Loaded { id: fresh } = outcome else {
        panic!("the competing load loaded afresh, not {outcome:?}");
    };
    put_back.await.unwrap();
    let entry = app_context.tokenizer_registry.get_by_name("m").unwrap();
    assert_eq!(entry.id, fresh, "the fresh entry stays");
    assert_eq!(app_context.tokenizer_registry.len(), 1, "no orphan entry");
    assert!(
        app_context.multimodal_config_registry.get(&old).is_none(),
        "the removed entry's config went with it"
    );
}

#[tokio::test]
async fn a_put_back_waits_out_a_competing_load_that_fails() {
    let app_context = app_context();
    let first = worker(&app_context, "http://w1:8000", "m", "/tok/m");
    worker_tokenizer(&app_context, "m", "/tok/m").await;
    let old = app_context.tokenizer_registry.get_by_name("m").unwrap().id;
    remove_from_registries(&app_context, Arc::clone(&first)).await;

    let removed = app_context.tokenizer_registry.remove("m").unwrap();
    worker(&app_context, "http://w2:8000", "m", "/tok/m");
    let gate = Arc::new(Notify::new());
    let competing = competing_load(&app_context, "m", Arc::clone(&gate), false);
    settle().await;
    #[expect(
        clippy::disallowed_methods,
        reason = "the test awaits the task it spawns"
    )]
    let put_back = tokio::spawn(ReleaseTokenizerStep::put_back(
        Arc::clone(&app_context),
        removed,
    ));
    settle().await;
    assert!(!put_back.is_finished());

    gate.notify_one();
    assert!(
        competing.await.unwrap().is_err(),
        "the competing load failed"
    );
    put_back.await.unwrap();
    let entry = app_context.tokenizer_registry.get_by_name("m").unwrap();
    assert_eq!(entry.id, old, "the previous tokenizer is back under its id");
    assert_eq!(app_context.tokenizer_registry.len(), 1);
}

#[tokio::test]
async fn a_fresh_load_under_the_put_back_drops_the_removed_entry_config() {
    let app_context = app_context();
    let first = worker(&app_context, "http://w1:8000", "m", "/tok/m");
    worker_tokenizer(&app_context, "m", "/tok/m").await;
    let old = app_context.tokenizer_registry.get_by_name("m").unwrap().id;
    app_context.multimodal_config_registry.insert(
        old.clone(),
        Arc::new(MultimodalModelConfig::new(
            serde_json::json!({}),
            PreProcessorConfig::default(),
            None,
        )),
    );
    remove_from_registries(&app_context, Arc::clone(&first)).await;
    assert_eq!(
        ReleaseTokenizerStep::candidates(&app_context, &[&first]),
        vec![("m".to_string(), old.clone())]
    );

    let removed = app_context.tokenizer_registry.remove("m").unwrap();
    worker(&app_context, "http://w2:8000", "m", "/tok/m");
    worker_tokenizer(&app_context, "m", "/tok/m").await;
    let fresh = app_context.tokenizer_registry.get_by_name("m").unwrap().id;
    assert_ne!(fresh, old);
    ReleaseTokenizerStep::put_back(Arc::clone(&app_context), removed).await;

    let entry = app_context.tokenizer_registry.get_by_name("m").unwrap();
    assert_eq!(entry.id, fresh, "the fresh entry stays");
    assert!(
        app_context.multimodal_config_registry.get(&old).is_none(),
        "the removed entry's config went with it"
    );
}

#[tokio::test]
async fn the_replacement_leaving_under_the_put_back_empties_the_registry() {
    let app_context = app_context();
    let first = worker(&app_context, "http://w1:8000", "m", "/tok/m");
    worker_tokenizer(&app_context, "m", "/tok/m").await;
    let id = app_context.tokenizer_registry.get_by_name("m").unwrap().id;
    app_context.multimodal_config_registry.insert(
        id.clone(),
        Arc::new(MultimodalModelConfig::new(
            serde_json::json!({}),
            PreProcessorConfig::default(),
            None,
        )),
    );
    remove_from_registries(&app_context, Arc::clone(&first)).await;

    let removed = app_context.tokenizer_registry.remove("m").unwrap();
    let second = worker(&app_context, "http://w2:8000", "m", "/tok/m");
    let gate = Arc::new(Notify::new());
    let competing = competing_load(&app_context, "m", Arc::clone(&gate), false);
    settle().await;
    #[expect(
        clippy::disallowed_methods,
        reason = "the test awaits the task it spawns"
    )]
    let put_back = tokio::spawn(ReleaseTokenizerStep::put_back(
        Arc::clone(&app_context),
        removed,
    ));
    settle().await;
    assert!(!put_back.is_finished());

    remove(&app_context, second).await;
    assert!(!app_context.worker_registry.contains_model("m"));
    gate.notify_one();
    assert!(competing.await.unwrap().is_err());
    put_back.await.unwrap();

    assert!(
        app_context.tokenizer_registry.is_empty(),
        "the put-back's second look released the entry of a model no worker serves"
    );
    assert!(
        app_context.multimodal_config_registry.get(&id).is_none(),
        "the removed entry's config went with it"
    );
    assert!(!app_context.worker_loaded_tokenizers.contains(&id));
}

#[tokio::test]
async fn the_replacement_leaving_under_a_fresh_load_empties_the_registry() {
    let app_context = app_context();
    let first = worker(&app_context, "http://w1:8000", "m", "/tok/m");
    worker_tokenizer(&app_context, "m", "/tok/m").await;
    let old = app_context.tokenizer_registry.get_by_name("m").unwrap().id;
    app_context.multimodal_config_registry.insert(
        old.clone(),
        Arc::new(MultimodalModelConfig::new(
            serde_json::json!({}),
            PreProcessorConfig::default(),
            None,
        )),
    );
    remove_from_registries(&app_context, Arc::clone(&first)).await;

    let removed = app_context.tokenizer_registry.remove("m").unwrap();
    let second = worker(&app_context, "http://w2:8000", "m", "/tok/m");
    let gate = Arc::new(Notify::new());
    let competing = competing_load(&app_context, "m", Arc::clone(&gate), true);
    settle().await;
    #[expect(
        clippy::disallowed_methods,
        reason = "the test awaits the task it spawns"
    )]
    let put_back = tokio::spawn(ReleaseTokenizerStep::put_back(
        Arc::clone(&app_context),
        removed,
    ));
    settle().await;
    remove(&app_context, second).await;
    gate.notify_one();
    let fresh = competing.await.unwrap().unwrap().id().to_string();
    put_back.await.unwrap();

    assert_ne!(fresh, old);
    assert!(
        app_context.tokenizer_registry.is_empty(),
        "the fresh entry of a model no worker serves left with the put-back's second look"
    );
    assert!(app_context.multimodal_config_registry.get(&old).is_none());
    assert!(!app_context.worker_loaded_tokenizers.contains(&old));
    assert!(!app_context.worker_loaded_tokenizers.contains(&fresh));
}

#[tokio::test]
async fn the_last_worker_leaving_under_its_own_load_empties_the_registry() {
    let app_context = app_context();
    let only = worker(&app_context, "http://w1:8000", "m", "/tok/m");
    let gate = Arc::new(Notify::new());
    let load = competing_load(&app_context, "m", Arc::clone(&gate), true);
    settle().await;
    remove(&app_context, only).await;
    assert!(
        app_context.tokenizer_registry.get_by_name("m").is_none(),
        "the removal found no entry to take"
    );

    gate.notify_one();
    let LoadOutcome::Loaded { id } = load.await.unwrap().unwrap() else {
        panic!("the load published afresh");
    };
    assert!(app_context.worker_loaded_tokenizers.contains(&id));
    ReleaseTokenizerStep::release_if_unserved(&app_context, "m");
    assert_eq!(app_context.tokenizer_registry.len(), 0, "the entry left");
    assert!(!app_context.worker_loaded_tokenizers.contains(&id));
}

#[tokio::test]
async fn a_replacement_registered_between_the_look_and_the_release_stays() {
    let app_context = app_context();
    let only = worker(&app_context, "http://w1:8000", "m", "/tok/m");
    worker_tokenizer(&app_context, "m", "/tok/m").await;
    let id = app_context.tokenizer_registry.get_by_name("m").unwrap().id;
    remove_from_registries(&app_context, Arc::clone(&only)).await;
    let candidates = ReleaseTokenizerStep::candidates(&app_context, &[&only]);
    assert_eq!(candidates, vec![("m".to_string(), id.clone())]);

    app_context
        .tokenizer_registry
        .remove_if_id("m", &id)
        .unwrap();
    app_context.worker_loaded_tokenizers.remove(&id);
    tokenizer(&app_context, "m", "/tok/operator").await;
    let replacement = app_context.tokenizer_registry.get_by_name("m").unwrap().id;

    assert!(!ReleaseTokenizerStep::release(&app_context, "m", &id));
    let entry = app_context.tokenizer_registry.get_by_name("m").unwrap();
    assert_eq!(entry.id, replacement, "the operator's replacement stays");
    assert!(!app_context.worker_loaded_tokenizers.contains(&replacement));
}

#[tokio::test]
async fn a_release_under_a_put_backs_load_of_the_same_entry_takes_nothing() {
    let app_context = app_context();
    let only = worker(&app_context, "http://w1:8000", "m", "/tok/m");
    worker_tokenizer(&app_context, "m", "/tok/m").await;
    let id = app_context.tokenizer_registry.get_by_name("m").unwrap().id;
    remove_from_registries(&app_context, Arc::clone(&only)).await;
    let candidates = ReleaseTokenizerStep::candidates(&app_context, &[&only]);
    assert_eq!(candidates, vec![("m".to_string(), id.clone())]);

    // The loader runs before both writes, so it cannot pause between storing the entry by id
    // and publishing its name. See `test_remove_if_id_leaves_an_entry_not_yet_published`.
    let removed = app_context
        .tokenizer_registry
        .remove_if_id("m", &id)
        .unwrap();
    worker(&app_context, "http://w2:8000", "m", "/tok/m");
    let gate = Arc::new(Notify::new());
    let registry = Arc::clone(&app_context.tokenizer_registry);
    let held = Arc::clone(&gate);
    #[expect(
        clippy::disallowed_methods,
        reason = "the test awaits the task it spawns"
    )]
    let put_back = tokio::spawn(async move {
        let tokenizer = Arc::clone(&removed.tokenizer);
        registry
            .load(&removed.id, &removed.name, &removed.source, || async move {
                held.notified().await;
                Ok(tokenizer)
            })
            .await
    });
    settle().await;

    assert!(!ReleaseTokenizerStep::release(&app_context, "m", &id));
    gate.notify_one();
    assert!(put_back.await.unwrap().unwrap().is_newly_loaded());
    let entry = app_context.tokenizer_registry.get_by_name("m").unwrap();
    assert_eq!(
        entry.id, id,
        "the put-back's entry is there under its own id"
    );
    assert_eq!(app_context.tokenizer_registry.len(), 1);
}

#[tokio::test]
async fn pending_restore_blocks_no_source_promotion_and_clears_state_on_put_back() {
    use crate::routers::{error, grpc::utils::missing_tokenizer_response};

    let warns = LinesAtWarnOrAbove::default();
    let _sub = test_subscriber(warns.clone());
    let no_source_warns = || {
        warns
            .lines()
            .iter()
            .filter(|(level, msg)| {
                *level == Level::WARN && msg.contains("No tokenizer source for a served model")
            })
            .count()
    };
    let failed_warns = || {
        warns
            .lines()
            .iter()
            .filter(|(level, msg)| {
                *level == Level::WARN && msg.contains("Tokenizer load failed for a served model")
            })
            .count()
    };

    let app_context = app_context();
    let first = worker(&app_context, "http://w1:8000", "m", "/tok/m");
    app_context
        .tokenizer_load_failures
        .load_started_job("m", "j-old", ("/tok/m".to_owned(), None));
    worker_tokenizer(&app_context, "m", "/tok/m").await;
    let id = app_context.tokenizer_registry.get_by_name("m").unwrap().id;
    remove_from_registries(&app_context, Arc::clone(&first)).await;

    let replacement: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("http://w2:8000")
            .model(ModelCard::new("m"))
            .connection_mode(ConnectionMode::Grpc)
            .build(),
    );
    app_context
        .worker_registry
        .register(Arc::clone(&replacement));

    assert!(!ReleaseTokenizerStep::release(&app_context, "m", &id));
    assert!(
        !app_context.tokenizer_registry.contains("m"),
        "entry is transiently absent before spawned put_back runs"
    );

    assert!(!app_context
        .tokenizer_load_failures
        .record("m", TokenizerLoadFailure::NoSource));
    app_context.tokenizer_load_failures.finish_successful_load(
        &app_context.tokenizer_registry,
        &app_context.worker_registry,
        "m",
        Some("j-old"),
    );
    assert_eq!(
        app_context.tokenizer_load_failures.get("m"),
        None,
        "pending put_back must prevent old job completion from promoting NoSource"
    );
    assert_eq!(no_source_warns(), 0);
    let during_restore = missing_tokenizer_response(
        "test",
        "m",
        true,
        true,
        app_context.tokenizer_load_failures.get("m").as_ref(),
    );
    assert_eq!(
        during_restore.status(),
        http::StatusCode::SERVICE_UNAVAILABLE
    );
    assert_eq!(
        error::extract_error_code_from_response(&during_restore),
        "tokenizer_not_ready"
    );
    assert!(
        during_restore
            .headers()
            .get(http::header::RETRY_AFTER)
            .is_some(),
        "clients must keep receiving Retry-After while put_back is pending"
    );

    settle().await;
    assert_eq!(
        app_context.tokenizer_registry.get_by_name("m").unwrap().id,
        id,
        "put_back restored the original tokenizer entry"
    );
    assert_eq!(app_context.tokenizer_load_failures.get("m"), None);
    assert_eq!(no_source_warns(), 0);

    assert!(app_context.tokenizer_registry.remove("m").is_some());
    assert_eq!(
        app_context.tokenizer_load_failures.get("m"),
        None,
        "restoration must clear any pending NoSource so a later miss stays retryable"
    );

    worker_tokenizer(&app_context, "m", "/tok/m").await;
    let id2 = app_context.tokenizer_registry.get_by_name("m").unwrap().id;
    assert!(!ReleaseTokenizerStep::release(&app_context, "m", &id2));
    assert!(!app_context.tokenizer_registry.contains("m"));
    assert!(
        !app_context
            .tokenizer_load_failures
            .record("m", TokenizerLoadFailure::NoSource),
        "even with no prior load in flight, pending put_back must defer NoSource"
    );
    assert_eq!(app_context.tokenizer_load_failures.get("m"), None);
    settle().await;
    assert_eq!(
        app_context.tokenizer_registry.get_by_name("m").unwrap().id,
        id2
    );
    assert_eq!(app_context.tokenizer_load_failures.get("m"), None);
    assert_eq!(
        app_context
            .tokenizer_load_failures
            .pending_restore_count("m"),
        0
    );
    assert_eq!(no_source_warns(), 0);

    let removed = app_context.tokenizer_registry.remove("m").unwrap();
    let gate = Arc::new(Notify::new());
    app_context.tokenizer_load_failures.load_started_job(
        "m",
        "j-competing",
        ("/tok/m".to_owned(), None),
    );
    let competing = competing_load(&app_context, "m", Arc::clone(&gate), false);
    settle().await;
    let mut put_back = std::pin::pin!(ReleaseTokenizerStep::put_back(
        Arc::clone(&app_context),
        removed,
    ));
    let mut noop_cx = std::task::Context::from_waker(std::task::Waker::noop());
    assert!(
        std::future::Future::poll(put_back.as_mut(), &mut noop_cx).is_pending(),
        "put_back must park behind competing load's per-name mutex"
    );
    assert_eq!(
        app_context
            .tokenizer_load_failures
            .pending_restore_count("m"),
        1
    );

    gate.notify_one();
    assert!(competing.await.unwrap().is_err());
    assert!(
        !app_context.tokenizer_registry.contains("m"),
        "pinned put_back must remain pending until polled again"
    );
    assert_eq!(
        app_context
            .tokenizer_load_failures
            .pending_restore_count("m"),
        1
    );
    assert!(app_context
        .tokenizer_load_failures
        .finish_failed_load(
            &app_context.tokenizer_registry,
            &app_context.worker_registry,
            "m",
            Some("j-competing"),
            "competing load failed",
            |_| false,
        )
        .is_none());
    assert!(!app_context.tokenizer_registry.contains("m"));
    assert_eq!(
        app_context
            .tokenizer_load_failures
            .pending_restore_count("m"),
        1
    );
    assert_eq!(app_context.tokenizer_load_failures.in_flight_count("m"), 0);
    assert_eq!(
        app_context.tokenizer_load_failures.terminal_failure("m"),
        None,
        "pending put_back must suppress terminal failure promotion when a competing load fails"
    );
    assert_eq!(failed_warns(), 0);
    assert_eq!(app_context.tokenizer_load_failures.get("m"), None);

    put_back.await;
    assert_eq!(
        app_context.tokenizer_registry.get_by_name("m").unwrap().id,
        id2
    );
    assert_eq!(app_context.tokenizer_load_failures.get("m"), None);
    assert_eq!(
        app_context.tokenizer_load_failures.terminal_failure("m"),
        None
    );
    assert_eq!(
        app_context
            .tokenizer_load_failures
            .pending_restore_count("m"),
        0
    );
    assert_eq!(failed_warns(), 0);

    remove(&app_context, replacement).await;
    assert!(!app_context.tokenizer_registry.contains("m"));
    assert_eq!(
        app_context
            .tokenizer_load_failures
            .pending_restore_count("m"),
        0
    );
    assert_eq!(app_context.tokenizer_load_failures.get("m"), None);
}

#[tokio::test]
async fn cancelled_restore_preserves_queued_ready_recovery_on_terminal_failure() {
    use smg_worker::worker::WorkerStatus;

    use crate::workflow::tokenizer_registration::{PendingReadyRecovery, PendingRestoreGuard};

    let app_context = app_context();
    let mut rx = app_context
        .tokenizer_load_failures
        .attach_deferred_recoveries();

    let replacement: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("grpc://w-rep:30000")
            .model(ModelCard::new("m"))
            .connection_mode(ConnectionMode::Grpc)
            .status(WorkerStatus::Ready)
            .build(),
    );
    let worker_id = app_context
        .worker_registry
        .register(Arc::clone(&replacement))
        .expect("register replacement import");
    app_context.tokenizer_load_failures.load_started_job(
        "m",
        "j-rep",
        ("/tok/rep".to_owned(), None),
    );
    assert!(app_context
        .tokenizer_load_failures
        .finish_failed_load(
            &app_context.tokenizer_registry,
            &app_context.worker_registry,
            "m",
            Some("j-rep"),
            "replacement load failed",
            |_| false,
        )
        .is_none());
    assert_eq!(
        app_context.tokenizer_load_failures.get("m"),
        Some(TokenizerLoadFailure::Failed(
            "replacement load failed".to_owned()
        ))
    );

    let restore = PendingRestoreGuard::begin(Arc::clone(&app_context), "m");
    let rec = PendingReadyRecovery {
        worker_id,
        worker: Arc::downgrade(&replacement),
        candidate: ("/tok/rep".to_owned(), None),
    };
    assert!(
        !app_context
            .tokenizer_load_failures
            .should_submit_ready_recovery("m", rec.clone()),
        "Ready event arriving during an active restore guard queues behind it"
    );
    drop(restore);

    let deferred = rx
        .try_recv()
        .expect("cancelled restore must defer queued Ready recovery instead of discarding it");
    assert_eq!(deferred.model, "m");
    let (_handoff_id, cand) = app_context
        .tokenizer_load_failures
        .finish_deferred_failed_load(
            &app_context.tokenizer_registry,
            &app_context.worker_registry,
            &deferred,
            |_| true,
        )
        .expect("standing Ready import must receive the deferred retry");
    assert_eq!(cand, rec.candidate);
}

#[tokio::test]
async fn release_reserves_restore_only_on_successful_take_under_model_lock() {
    use smg_worker::worker::WorkerStatus;

    use crate::workflow::tokenizer_registration::{PendingReadyRecovery, PendingRestoreGuard};

    let app_context = app_context();
    let first = worker(&app_context, "http://w1:8000", "m", "/tok/m");
    worker_tokenizer(&app_context, "m", "/tok/m").await;
    let id1 = app_context.tokenizer_registry.get_by_name("m").unwrap().id;
    remove_from_registries(&app_context, Arc::clone(&first)).await;
    assert!(app_context.tokenizer_registry.remove_by_id(&id1).is_some());

    let replacement: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("grpc://w2:30000")
            .model(ModelCard::new("m"))
            .connection_mode(ConnectionMode::Grpc)
            .status(WorkerStatus::Ready)
            .build(),
    );
    let worker_id = app_context
        .worker_registry
        .register(Arc::clone(&replacement))
        .expect("register replacement import");
    app_context.tokenizer_load_failures.load_started_job(
        "m",
        "j-rep",
        ("/tok/rep".to_owned(), None),
    );
    assert!(app_context
        .tokenizer_load_failures
        .finish_failed_load(
            &app_context.tokenizer_registry,
            &app_context.worker_registry,
            "m",
            Some("j-rep"),
            "replacement load failed",
            |_| false,
        )
        .is_none());

    let rec = PendingReadyRecovery {
        worker_id,
        worker: Arc::downgrade(&replacement),
        candidate: ("/tok/rep".to_owned(), None),
    };
    let (started_tx, started_rx) = mpsc::channel();
    let (done_tx, done_rx) = mpsc::channel();
    let ctx_thread = Arc::clone(&app_context);
    let rec_thread = rec.clone();
    let mut ready_thread = None;
    let mut needs_restore_called = false;
    let taken = PendingRestoreGuard::take_for_release(
        Arc::clone(&app_context),
        "m",
        || {
            assert!(
                app_context.tokenizer_load_failures.is_entry_locked("m"),
                "conditional take must hold the model-state lock"
            );
            ready_thread = Some(thread::spawn(move || {
                started_tx.send(()).unwrap();
                let submit = ctx_thread
                    .tokenizer_load_failures
                    .should_submit_ready_recovery("m", rec_thread);
                done_tx.send(submit).unwrap();
            }));
            started_rx.recv().unwrap();
            thread::sleep(Duration::from_millis(30));
            assert!(
                done_rx.try_recv().is_err(),
                "Ready recovery must wait for the model-state lock during conditional take"
            );
            app_context.tokenizer_registry.remove_if_id("m", &id1)
        },
        || {
            needs_restore_called = true;
            false
        },
    );
    assert!(taken.is_none());
    assert!(
        !needs_restore_called,
        "needs_restore must not run when conditional take returns None"
    );
    assert!(
        done_rx.recv().unwrap(),
        "stale-ID release must not reserve a restore or queue/discard the Ready retry"
    );
    ready_thread.unwrap().join().unwrap();
    assert_eq!(
        app_context
            .tokenizer_load_failures
            .pending_restore_count("m"),
        0
    );
    assert!(!ReleaseTokenizerStep::release(&app_context, "m", &id1));
    assert_eq!(
        app_context
            .tokenizer_load_failures
            .pending_restore_count("m"),
        0
    );
    assert_eq!(
        app_context.tokenizer_load_failures.get("m"),
        Some(TokenizerLoadFailure::Failed(
            "replacement load failed".to_owned()
        ))
    );
    assert!(app_context
        .tokenizer_load_failures
        .should_submit_ready_recovery("m", rec));

    worker_tokenizer(&app_context, "m", "/tok/m").await;
    let id2 = app_context.tokenizer_registry.get_by_name("m").unwrap().id;
    let (started2_tx, started2_rx) = mpsc::channel();
    let (done2_tx, done2_rx) = mpsc::channel();
    let ctx_thread2 = Arc::clone(&app_context);
    let mut record_thread = None;
    let (entry, guard) = PendingRestoreGuard::take_for_release(
        Arc::clone(&app_context),
        "m",
        || {
            assert!(app_context.tokenizer_load_failures.is_entry_locked("m"));
            app_context.tokenizer_registry.remove_if_id("m", &id2)
        },
        || {
            assert!(app_context.tokenizer_load_failures.is_entry_locked("m"));
            record_thread = Some(thread::spawn(move || {
                started2_tx.send(()).unwrap();
                let recorded = ctx_thread2
                    .tokenizer_load_failures
                    .record("m", TokenizerLoadFailure::NoSource);
                done2_tx.send(recorded).unwrap();
            }));
            started2_rx.recv().unwrap();
            thread::sleep(Duration::from_millis(30));
            assert!(done2_rx.try_recv().is_err());
            app_context.worker_registry.contains_canonical_model("m")
        },
    )
    .expect("matching published entry must be taken");
    let guard = guard.expect("served model must reserve a pending restore under the lock");
    assert!(
        !done2_rx.recv().unwrap(),
        "concurrent NoSource must observe the reserved restore atomically"
    );
    record_thread.unwrap().join().unwrap();
    assert_eq!(
        app_context
            .tokenizer_load_failures
            .pending_restore_count("m"),
        1
    );
    ReleaseTokenizerStep::put_back_with_guard(Arc::clone(&app_context), entry, None, guard).await;
    assert_eq!(
        app_context.tokenizer_registry.get_by_name("m").unwrap().id,
        id2
    );
    assert_eq!(
        app_context
            .tokenizer_load_failures
            .pending_restore_count("m"),
        0
    );
    assert_eq!(app_context.tokenizer_load_failures.get("m"), None);

    remove_from_registries(&app_context, replacement).await;
    let (released_entry, no_guard) = PendingRestoreGuard::take_for_release(
        Arc::clone(&app_context),
        "m",
        || app_context.tokenizer_registry.remove_if_id("m", &id2),
        || app_context.worker_registry.contains_canonical_model("m"),
    )
    .expect("unserved published entry must be taken");
    assert_eq!(released_entry.id, id2);
    assert!(
        no_guard.is_none(),
        "unserved release must not reserve a restore guard"
    );
    assert_eq!(
        app_context
            .tokenizer_load_failures
            .pending_restore_count("m"),
        0
    );
}

#[tokio::test]
async fn release_put_back_restores_the_published_bundle_atomically() {
    use llm_multimodal::PreProcessorConfig;

    use crate::{
        routers::grpc::multimodal::{MultimodalModelConfig, RegisteredConfigSource},
        workflow::{tokenizer_registration::PendingRestoreGuard, PublishedTokenizer},
    };

    let app = app_context_for_tests(RouterConfig::default(), Arc::new(WorkerRegistry::new()));
    app.worker_registry
        .register(Arc::new(
            BasicWorkerBuilder::new("grpc://served:30000")
                .model(ModelCard::new("m"))
                .connection_mode(ConnectionMode::Grpc)
                .build(),
        ))
        .unwrap();
    let mm = Arc::new(MultimodalModelConfig::new(
        serde_json::json!({"model_type": "test"}),
        PreProcessorConfig::default(),
        None,
    ));
    let tok: Arc<dyn Tokenizer> = Arc::new(MockTokenizer::default());
    let bundle = Arc::new(PublishedTokenizer {
        id: "tok-pb".to_owned(),
        name: "m".to_owned(),
        config_source: "/models/m".to_owned(),
        source: "/models/m".to_owned(),
        tokenizer: Arc::clone(&tok),
        chat_template_path: Some("/models/tpl.jinja".to_owned()),
        worker_owned: true,
        multimodal: Some(RegisteredConfigSource::Preloaded(Arc::clone(&mm))),
    });
    let meta: Arc<dyn std::any::Any + Send + Sync> = Arc::clone(&bundle) as _;
    app.tokenizer_registry
        .load_with_meta("tok-pb", "m", "/models/m", || async move {
            Ok((tok, Some(meta)))
        })
        .await
        .unwrap();
    app.worker_loaded_tokenizers.insert("tok-pb".to_owned());

    let (removed_entry, removed_meta) = app
        .tokenizer_registry
        .remove_if_id_with_meta("m", "tok-pb")
        .expect("entry removed with bundle");
    assert!(PublishedTokenizer::resolve(&app.tokenizer_registry, "m").is_none());
    let restore = PendingRestoreGuard::begin(Arc::clone(&app), "m");
    tokio::time::timeout(
        Duration::from_secs(5),
        ReleaseTokenizerStep::put_back_with_guard(
            Arc::clone(&app),
            removed_entry,
            removed_meta,
            restore,
        ),
    )
    .await
    .expect("put-back completed");

    let restored = PublishedTokenizer::resolve(&app.tokenizer_registry, "m").unwrap();
    assert!(Arc::ptr_eq(&restored, &bundle));
    assert_eq!(
        restored.chat_template_path.as_deref(),
        Some("/models/tpl.jinja")
    );
    assert!(restored.worker_owned);
    assert!(matches!(
        restored.multimodal,
        Some(RegisteredConfigSource::Preloaded(ref cfg)) if Arc::ptr_eq(cfg, &mm)
    ));
}
