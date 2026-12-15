//! The plain-text warning an update owes a DeepSeek-V4.1 worker whose card it rebuilds.

use super::*;
use crate::observability::logging::test_support::every_line;

/// An update a later rank fails still warns of the rank it took: a retry finds that rank as the
/// update left it, already warned about.
#[tokio::test]
async fn an_update_a_later_rank_fails_warns_of_the_rank_it_took() {
    let logs = every_line();
    let rank = |rank: usize| -> Arc<dyn Worker> {
        Arc::new(
            BasicWorkerBuilder::new("grpc://rank:8000")
                .dp_config(rank, 2)
                .connection_mode(ConnectionMode::Grpc)
                .model(ModelCard::new("my-model"))
                .status(WorkerStatus::Ready)
                .build(),
        )
    };
    let ranks = [rank(0), rank(1)];
    let app_ctx = make_app_context(&ranks);
    let snapshot = snapshot_of(&app_ctx, &ranks);
    assert!(app_ctx.worker_registry.replace(&snapshot[1].0, rank(1)));
    let data = WorkerUpdateWorkflowData {
        asker: WorkerJobAsker::Api,
        config: WorkerUpdateRequest {
            priority: None,
            cost: None,
            labels: Some(labels_of(&[("model_type", "deepseek_v41")])),
            api_key: None,
            health: None,
        },
        worker_url: "grpc://rank:8000".to_string(),
        app_context: Some(Arc::clone(&app_ctx)),
        workers_to_update: Some(ranks.to_vec()),
        updated_workers: None,
        refresh_discovered_labels: false,
        fresh_engine_labels: None,
        expanded_zmq_source: None,
        snapshot: Some(snapshot),
    };
    let mut context = WorkflowContext::new(WorkflowInstanceId::new(), data);
    let err = UpdateWorkerPropertiesStep
        .execute(&mut context)
        .await
        .expect_err("the second rank was replaced since the update found it");
    assert!(err.to_string().contains("replaced or removed"), "{err}");
    assert!(logs.contain("is a DeepSeek-V4.1 checkpoint"));
}
