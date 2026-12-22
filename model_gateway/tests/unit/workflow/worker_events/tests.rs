use std::{sync::Arc, time::Duration};

use openai_protocol::model_card::ModelCard;
use smg_worker::{
    identity::basic::{ConnectionMode, Worker},
    registry::RemoteWorkerState,
    test_support::no_health_check,
};
use tokio::sync::oneshot;

use super::*;
use crate::{
    app_context::testing::app_context_for_tests,
    config::RouterConfig,
    routers::{common::snapshot::WorkerRegistry, grpc::backend_client::BasicWorkerBuilder},
    workflow::{JobQueue, JobQueueConfig, WorkflowEngines},
};

fn tokenizer_dir_with_token(token: &str) -> tempfile::TempDir {
    let dir = tempfile::tempdir().unwrap();
    let json = serde_json::json!({
        "version": "1.0",
        "truncation": null,
        "padding": null,
        "added_tokens": [],
        "normalizer": null,
        "pre_tokenizer": {"type": "Whitespace"},
        "post_processor": null,
        "decoder": null,
        "model": {
            "type": "WordLevel",
            "vocab": { token: 0, "<unk>": 1 },
            "unk_token": "<unk>"
        }
    });
    std::fs::write(dir.path().join("tokenizer.json"), json.to_string()).unwrap();
    dir
}

fn remote_state(url: &str, model: &str, source: &str, version: u64) -> RemoteWorkerState {
    let worker = BasicWorkerBuilder::new(url)
        .model(ModelCard::new(model))
        .connection_mode(ConnectionMode::Grpc)
        .label("tokenizer_path", source)
        .health_config(no_health_check())
        .build();
    RemoteWorkerState {
        worker_id: "peer-w1".to_string(),
        model_id: model.to_string(),
        url: url.to_string(),
        health: true,
        version,
        spec: serde_json::to_vec(&worker.metadata().spec).expect("serialize worker spec"),
    }
}

fn app_context_with_jobs() -> Arc<AppContext> {
    let app = app_context_for_tests(
        RouterConfig::builder()
            .round_robin_policy()
            .build_unchecked(),
        Arc::new(WorkerRegistry::new()),
    );
    app.worker_job_queue
        .set(JobQueue::new(
            JobQueueConfig::default(),
            Arc::downgrade(&app),
        ))
        .ok();
    app.workflow_engines
        .set(WorkflowEngines::new(&app.router_config))
        .ok();
    app
}

#[tokio::test]
async fn an_imported_worker_replaced_while_lock_is_held_publishes_the_replacement_source() {
    let old_dir = tokenizer_dir_with_token("old_import_tok");
    let new_dir = tokenizer_dir_with_token("new_import_tok");
    let old_source = old_dir.path().to_str().unwrap().to_string();
    let new_source = new_dir.path().to_str().unwrap().to_string();

    let app = app_context_with_jobs();
    let (hold_started_tx, hold_started_rx) = oneshot::channel();
    let (hold_fail_tx, hold_fail_rx) = oneshot::channel();
    let holder_app = Arc::clone(&app);
    #[expect(clippy::disallowed_methods, reason = "test awaits the spawned task")]
    let holder = tokio::spawn(async move {
        holder_app
            .tokenizer_registry
            .load("hold", "m", "hold-src", || async move {
                let _ = hold_started_tx.send(());
                let _ = hold_fail_rx.await;
                Err::<Arc<dyn llm_tokenizer::traits::Tokenizer>, String>(
                    "earlier load failed".to_string(),
                )
            })
            .await
    });
    hold_started_rx.await.expect("holder acquired loading lock");

    spawn_worker_event_reactions(&app);
    app.worker_registry.on_remote_worker_state(&remote_state(
        "grpc://peer:30000",
        "m",
        &old_source,
        1,
    ));
    tokio::time::sleep(Duration::from_millis(50)).await;
    app.worker_registry.on_remote_worker_state(&remote_state(
        "grpc://peer:30000",
        "m",
        &new_source,
        2,
    ));
    tokio::time::sleep(Duration::from_millis(50)).await;

    hold_fail_tx.send(()).expect("release failing holder");
    assert!(holder.await.unwrap().is_err());

    let deadline = tokio::time::Instant::now() + Duration::from_secs(10);
    while !app.tokenizer_registry.contains("m") {
        assert!(
            tokio::time::Instant::now() < deadline,
            "replacement tokenizer did not register"
        );
        tokio::time::sleep(Duration::from_millis(20)).await;
    }

    let entry = app.tokenizer_registry.get_by_name("m").unwrap();
    assert_eq!(entry.source, new_source);
    assert_eq!(entry.tokenizer.token_to_id("new_import_tok"), Some(0));
    assert_eq!(entry.tokenizer.token_to_id("old_import_tok"), None);
}
