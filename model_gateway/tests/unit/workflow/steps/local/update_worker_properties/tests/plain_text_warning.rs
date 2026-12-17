//! The plain-text warning an update owes a DeepSeek-V4.1 worker whose card it rebuilds.

use smg_worker::registry::RemoteWorkerState;

use super::*;
use crate::observability::logging::test_support::every_line;

/// The ranks of `grpc://rank:8000` serving `models`, the rank its place in the list.
fn ranks_serving(models: &[&str]) -> Vec<Arc<dyn Worker>> {
    models
        .iter()
        .enumerate()
        .map(|(rank, model)| -> Arc<dyn Worker> {
            Arc::new(
                BasicWorkerBuilder::new("grpc://rank:8000")
                    .dp_config(rank, models.len())
                    .connection_mode(ConnectionMode::Grpc)
                    .model(ModelCard::new(*model))
                    .status(WorkerStatus::Ready)
                    .build(),
            )
        })
        .collect()
}

/// An update of `workers` at `url` that labels each card a DeepSeek-V4.1 checkpoint's.
fn deepseek_v4_1_update(
    app_ctx: &Arc<AppContext>,
    url: &str,
    workers: &[Arc<dyn Worker>],
) -> WorkflowContext<WorkerUpdateWorkflowData> {
    let data = WorkerUpdateWorkflowData {
        asker: WorkerJobAsker::Api,
        config: WorkerUpdateRequest {
            priority: None,
            cost: None,
            labels: Some(labels_of(&[("model_type", "deepseek_v41")])),
            api_key: None,
            health: None,
        },
        worker_url: url.to_string(),
        app_context: Some(Arc::clone(app_ctx)),
        workers_to_update: Some(workers.to_vec()),
        updated_workers: None,
        refresh_discovered_labels: false,
        fresh_engine_labels: None,
        expanded_zmq_source: None,
        snapshot: Some(snapshot_of(app_ctx, workers)),
    };
    WorkflowContext::new(WorkflowInstanceId::new(), data)
}

/// An update a later rank fails still warns of the rank it took: a retry finds that rank as the
/// update left it, already warned about.
#[tokio::test]
async fn an_update_a_later_rank_fails_warns_of_the_rank_it_took() {
    let logs = every_line();
    let ranks = ranks_serving(&["my-model", "my-model"]);
    let app_ctx = make_app_context(&ranks);
    let mut context = deepseek_v4_1_update(&app_ctx, "grpc://rank:8000", &ranks);
    let rank_id = app_ctx
        .worker_registry
        .get_id_by_url(ranks[1].url())
        .expect("the rank is registered");
    assert!(app_ctx.worker_registry.replace(
        &rank_id,
        ranks_serving(&["my-model", "my-model"])[1].clone()
    ));
    let err = UpdateWorkerPropertiesStep
        .execute(&mut context)
        .await
        .expect_err("the second rank was replaced since the update found it");
    assert!(err.to_string().contains("replaced or removed"), "{err}");
    assert!(logs.contain("model 'my-model' is a DeepSeek-V4.1 checkpoint"));
}

/// One update warns of each model it makes read as plain text once, also of a second model that
/// a later rank serves.
#[tokio::test]
async fn an_update_warns_of_each_model_of_its_ranks_once() {
    let logs = every_line();
    let ranks = ranks_serving(&["first", "second"]);
    let app_ctx = make_app_context(&ranks);
    let mut context = deepseek_v4_1_update(&app_ctx, "grpc://rank:8000", &ranks);
    UpdateWorkerPropertiesStep
        .execute(&mut context)
        .await
        .expect("the update");
    for model in ["first", "second"] {
        assert!(
            logs.contain(&format!("model '{model}' is a DeepSeek-V4.1 checkpoint")),
            "{model}"
        );
    }
}

/// An update that claims a mesh peer's import warns of its card, though the imported card read so
/// too: the reader of the import's event, run after the claim, takes it for this node's own.
#[tokio::test]
async fn an_update_that_claims_an_import_warns_of_its_card() {
    let logs = every_line();
    let app_ctx = make_app_context(&[]);
    let imported: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("grpc://peer:8000")
            .connection_mode(ConnectionMode::Grpc)
            .model(ModelCard::new("claimed").with_hf_model_type("deepseek_v41"))
            .status(WorkerStatus::Ready)
            .build(),
    );
    app_ctx
        .worker_registry
        .on_remote_worker_state(&RemoteWorkerState {
            worker_id: "peer-claimed".to_string(),
            model_id: "claimed".to_string(),
            url: imported.url().to_owned(),
            health: true,
            version: 1,
            spec: serde_json::to_vec(&imported.metadata().spec).expect("the worker's spec"),
        });
    let import = app_ctx
        .worker_registry
        .get_by_url(imported.url())
        .expect("the import is registered");
    let mut context = deepseek_v4_1_update(&app_ctx, imported.url(), &[import]);
    UpdateWorkerPropertiesStep
        .execute(&mut context)
        .await
        .expect("the update");
    assert!(logs.contain("model 'claimed' is a DeepSeek-V4.1 checkpoint"));
}
