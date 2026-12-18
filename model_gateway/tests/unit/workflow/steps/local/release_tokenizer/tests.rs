use std::sync::Arc;

use llm_multimodal::PreProcessorConfig;
use llm_tokenizer::{mock::MockTokenizer, traits::Tokenizer, LoadOutcome, TokenizerRegistry};
use openai_protocol::model_card::ModelCard;
use smg_worker::{
    identity::basic::{ConnectionMode, Worker},
    jobs::WorkerJobAsker,
    workflow::RemoveFromWorkerRegistryStep,
};
use tokio::sync::Notify;
use wfaas::{StepExecutor, WorkflowContext, WorkflowInstanceId};

use super::ReleaseTokenizerStep;
use crate::{
    app_context::{testing::app_context_for_tests, AppContext},
    config::RouterConfig,
    routers::{
        common::snapshot::WorkerRegistry,
        grpc::{backend_client::BasicWorkerBuilder, multimodal::MultimodalModelConfig},
    },
    workflow::{
        data::WorkerRemovalWorkflowData,
        steps::local::{create_worker_removal_workflow_data, RemoveFromPolicyRegistryStep},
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

/// Models a gRPC registration that loaded its tokenizer from `tokenizer_path`.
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

/// Simulates a startup or `POST /v1/tokenizers` entry loaded outside worker registration.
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

/// Match the removal workflow's order after draining and stop just before tokenizer release.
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

/// Lets the tasks the step spawned run to their next wait.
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

/// Release checks every advertised model because registration autoloads under each advertised ID;
/// operator entries for listed models still stay.
#[tokio::test]
async fn a_multi_model_worker_releases_every_advertised_worker_loaded_entry() {
    let app_context = app_context();
    let endpoint: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("http://e:8000")
            .models(vec![
                ModelCard::new("a"),
                ModelCard::new("b"),
                ModelCard::new("c"),
            ])
            .label("tokenizer_path", "/tok/shared")
            .connection_mode(ConnectionMode::Grpc)
            .build(),
    );
    app_context.worker_registry.register(Arc::clone(&endpoint));
    worker_tokenizer(&app_context, "a", "/tok/shared").await;
    worker_tokenizer(&app_context, "b", "/tok/shared").await;
    tokenizer(&app_context, "c", "/tok/operator").await;

    remove(&app_context, endpoint).await;
    assert!(
        !app_context.tokenizer_registry.contains("a"),
        "no worker serves the primary any more"
    );
    assert!(
        !app_context.tokenizer_registry.contains("b"),
        "no worker serves the secondary worker-loaded model any more"
    );
    assert!(
        app_context.tokenizer_registry.contains("c"),
        "an operator entry for a listed model stays"
    );
}

/// With autoload disabled the gateway treats all entries as the operator's and skips release.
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

/// An HTTP worker can keep the tokenizer loaded by a gRPC worker's registration.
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

/// HTTP registration loads no tokenizer. Startup names this entry after its `--model-path`.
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

/// Between candidate selection and removal, the new worker's load finds the existing entry.
/// Release must restore it under the same id.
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

/// If the competing load fails, `put_back` takes the lock and restores the original id.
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

/// A registration can claim the free name after removal but before `put_back`.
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

/// The replacement leaves while its load holds the lock, so removal finds no entry.
/// After that load fails, `put_back` must check for workers again once it restores the entry.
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

/// The replacement's successful load creates a worker-owned entry. If the last worker
/// left during that load, the second check in `put_back` releases the fresh entry.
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

/// Removal can miss an in-flight load. After publication, registration rechecks for workers.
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

/// Release must match both name and id in case an operator reused the name after another removal.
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

/// Removing the last two workers can select the same entry twice. If a new worker appears,
/// the second release must leave the entry intact while the first reloads it under the same id.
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

/// An HTTP worker whose model list refreshes from `[a]` to `[b]` stays indexed under `a`
/// (`WorkerRegistry::refresh_models`). Removing it empties `a` from the index, so
/// `ReleaseTokenizerStep` must release `a`'s worker-loaded tokenizer too.
#[tokio::test]
async fn removing_a_refreshed_worker_releases_its_registered_models_tokenizer() {
    let app_context = app_context();
    let grpc = worker(&app_context, "grpc://w1:30000", "a", "/tok/a");
    let http = bare_http_worker(&app_context, "http://w2:8000", "a");
    worker_tokenizer(&app_context, "a", "/tok/a").await;

    remove(&app_context, grpc).await;
    assert!(
        app_context.tokenizer_registry.contains("a"),
        "the HTTP worker still keeps model a indexed"
    );

    assert!(app_context
        .worker_registry
        .refresh_models(&http, vec![ModelCard::new("b")]));
    assert!(app_context.worker_registry.contains_model("a"));

    remove(&app_context, http).await;
    assert!(!app_context.worker_registry.contains_model("a"));
    assert!(
        !app_context.tokenizer_registry.contains("a"),
        "removing the refreshed worker must release its registered model's tokenizer"
    );
}

/// Both `WorkerEvent::Removed` and `WorkerEvent::Replaced` must release the worker-loaded
/// tokenizer of a registered model that a `refresh_models` call dropped from the worker's
/// live list.
#[tokio::test]
async fn worker_events_release_registered_model_tokenizer_after_refresh() {
    use std::time::Duration;

    use crate::workflow::worker_events::spawn_worker_event_reactions;

    let app_context = app_context();
    spawn_worker_event_reactions(&app_context);
    settle().await;

    // Removed path: registered with [a], refreshed to [b], then removed.
    let removed_worker = bare_http_worker(&app_context, "http://w-rem:8000", "a");
    worker_tokenizer(&app_context, "a", "/tok/a").await;
    assert!(app_context
        .worker_registry
        .refresh_models(&removed_worker, vec![ModelCard::new("b")]));
    app_context
        .worker_registry
        .remove_by_url(removed_worker.url());

    let released_on_remove = tokio::time::timeout(Duration::from_millis(500), async {
        while app_context.tokenizer_registry.contains("a") {
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    })
    .await;
    assert!(
        released_on_remove.is_ok(),
        "WorkerEvent::Removed must release refreshed-away model a's tokenizer"
    );

    // Replaced path: registered with [c], refreshed to [d], then replaced by [e].
    let old_worker: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("http://w-rep:8000")
            .model(ModelCard::new("c"))
            .connection_mode(ConnectionMode::Http)
            .build(),
    );
    let id = app_context
        .worker_registry
        .register(Arc::clone(&old_worker))
        .expect("register old worker");
    worker_tokenizer(&app_context, "c", "/tok/c").await;
    assert!(app_context
        .worker_registry
        .refresh_models(&old_worker, vec![ModelCard::new("d")]));

    let new_worker: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("http://w-rep:8000")
            .model(ModelCard::new("e"))
            .connection_mode(ConnectionMode::Http)
            .build(),
    );
    assert!(app_context.worker_registry.replace(&id, new_worker));

    let released_on_replace = tokio::time::timeout(Duration::from_millis(500), async {
        while app_context.tokenizer_registry.contains("c") {
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    })
    .await;
    assert!(
        released_on_replace.is_ok(),
        "WorkerEvent::Replaced must release refreshed-away model c's tokenizer"
    );
}

/// Replacing a canonical secondary model with an alias of another model must release the
/// stale canonical tokenizer across both `WorkerEvent::Replaced` and `ReleaseTokenizerStep`.
#[tokio::test]
async fn replacing_a_secondary_model_with_an_alias_releases_its_stale_tokenizer() {
    use std::time::Duration;

    use crate::workflow::worker_events::spawn_worker_event_reactions;

    let app_context = app_context();
    spawn_worker_event_reactions(&app_context);
    settle().await;

    // Event-driven replacement: [a, b] replaced by [c] with alias b -> c.
    let old_worker: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("grpc://w-alias:30000")
            .models(vec![ModelCard::new("a"), ModelCard::new("b")])
            .connection_mode(ConnectionMode::Grpc)
            .build(),
    );
    let id = app_context
        .worker_registry
        .register(Arc::clone(&old_worker))
        .expect("register multi-model worker");
    worker_tokenizer(&app_context, "a", "/tok/a").await;
    worker_tokenizer(&app_context, "b", "/tok/b").await;

    let replacement: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("grpc://w-alias:30000")
            .model(ModelCard::new("c").with_alias("b"))
            .connection_mode(ConnectionMode::Grpc)
            .build(),
    );
    assert!(app_context.worker_registry.replace(&id, replacement));
    assert!(
        app_context.worker_registry.contains_model("b"),
        "b now resolves as an alias of c"
    );

    let released = tokio::time::timeout(Duration::from_millis(500), async {
        while app_context.tokenizer_registry.contains("b") {
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    })
    .await;
    assert!(
        released.is_ok(),
        "stale worker-loaded tokenizer for secondary model b must be released when b becomes an alias"
    );

    // Direct local removal path (`ReleaseTokenizerStep::candidates` + `release`):
    // use a fresh context without event reactions so only the step can release d.
    let step_context = self::app_context();
    let aliased_worker: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("grpc://w-alias-e:30000")
            .model(ModelCard::new("e").with_alias("d"))
            .connection_mode(ConnectionMode::Grpc)
            .build(),
    );
    let canonical_worker: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("grpc://w-canon-d:30000")
            .model(ModelCard::new("d"))
            .connection_mode(ConnectionMode::Grpc)
            .build(),
    );
    step_context
        .worker_registry
        .register(Arc::clone(&canonical_worker))
        .expect("register canonical d");
    worker_tokenizer(&step_context, "d", "/tok/d").await;

    let mut ctx = remove_from_registries(&step_context, canonical_worker).await;
    step_context
        .worker_registry
        .register(aliased_worker)
        .expect("register e aliasing d");
    assert!(step_context.worker_registry.contains_model("d"));
    assert!(
        step_context.tokenizer_registry.contains("d"),
        "only the release step may drop d"
    );

    ReleaseTokenizerStep
        .execute(&mut ctx)
        .await
        .expect("release step runs");
    assert!(
        !step_context.tokenizer_registry.contains("d"),
        "ReleaseTokenizerStep must release d when only alias d -> e remains"
    );
}
