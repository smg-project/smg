use std::sync::Arc;

use llm_tokenizer::chat_template::ChatTemplateParams;
use openai_protocol::model_card::ModelCard;
use smg_worker::{
    identity::basic::ConnectionMode,
    jobs::queue::testing::QueueTest,
    registry::RemoteWorkerState,
    worker::{WorkerModels, WorkerSpec},
};
use wfaas::{StepExecutor, StepResult, WorkflowContext, WorkflowInstanceId};

use super::load_tokenizer_of_import;
use crate::{
    app_context::{testing::app_context_for_tests, AppContext},
    config::RouterConfig,
    routers::common::snapshot::WorkerRegistry,
    workflow::{
        tokenizer_registration::{
            create_tokenizer_workflow_data, test_support::tokenizer_dir, LoadTokenizerStep,
        },
        Job,
    },
};

fn tokenizer_dir_with_template(template: &str) -> tempfile::TempDir {
    let dir = tokenizer_dir();
    std::fs::write(
        dir.path().join("tokenizer_config.json"),
        serde_json::json!({ "chat_template": template }).to_string(),
    )
    .unwrap();
    dir
}

fn render_user_hi(tokenizer: &dyn llm_tokenizer::traits::Tokenizer) -> String {
    let messages = [serde_json::json!({"role": "user", "content": "hi"})];
    tokenizer
        .apply_chat_template(&messages, ChatTemplateParams::default())
        .unwrap()
}

fn import_remote_worker(
    app_context: &AppContext,
    worker_id: &str,
    url: &str,
    model: &str,
    version: u64,
    labels: &[(&str, &str)],
) {
    let mut spec = WorkerSpec::new(url);
    spec.connection_mode = ConnectionMode::Grpc;
    spec.models = WorkerModels::Single(Box::new(ModelCard::new(model)));
    for (k, v) in labels {
        spec.labels.insert((*k).to_string(), (*v).to_string());
    }
    app_context
        .worker_registry
        .on_remote_worker_state(&RemoteWorkerState {
            worker_id: worker_id.to_string(),
            model_id: model.to_string(),
            url: url.to_string(),
            health: true,
            version,
            spec: serde_json::to_vec(&spec).unwrap(),
        });
}

async fn run_tokenizer_job(app_context: &Arc<AppContext>, job: Job) {
    let Job::AddTokenizer { config } = job else {
        panic!("expected Job::AddTokenizer, got {job:?}");
    };
    let mut ctx = WorkflowContext::new(
        WorkflowInstanceId::new(),
        create_tokenizer_workflow_data(*config, Arc::clone(app_context)),
    );
    let result = LoadTokenizerStep.execute(&mut ctx).await.unwrap();
    assert_eq!(result, StepResult::Success);
}

#[tokio::test]
async fn imported_worker_with_explicit_tokenizer_path_supersedes_inferred_entry() {
    let dir_inferred = tokenizer_dir_with_template("from-inferred");
    let dir_explicit = tokenizer_dir_with_template("from-explicit");
    let inferred_path = dir_inferred.path().to_str().unwrap();
    let explicit_path = dir_explicit.path().to_str().unwrap();

    let app_context = app_context_for_tests(
        RouterConfig::builder()
            .round_robin_policy()
            .build_unchecked(),
        Arc::new(WorkerRegistry::new()),
    );
    let (queue, mut next_job) = QueueTest::recording(&app_context);
    app_context.worker_job_queue.set(queue).ok();

    import_remote_worker(
        &app_context,
        "w1",
        "grpc://127.0.0.1:9001",
        "m",
        1,
        &[("model_id", inferred_path)],
    );
    let wid1 = app_context
        .worker_registry
        .get_id_by_url("grpc://127.0.0.1:9001")
        .unwrap();
    let w1 = app_context.worker_registry.get(&wid1).unwrap();
    load_tokenizer_of_import(&app_context, &wid1, &w1, false).await;
    run_tokenizer_job(
        &app_context,
        next_job().expect("inferred import submits job"),
    )
    .await;
    assert_eq!(
        app_context
            .tokenizer_registry
            .get_by_name("m")
            .unwrap()
            .source,
        inferred_path
    );

    // Replace the imported worker with one that supplies an explicit tokenizer_path.
    import_remote_worker(
        &app_context,
        "w1",
        "grpc://127.0.0.1:9001",
        "m",
        2,
        &[
            ("model_id", inferred_path),
            ("tokenizer_path", explicit_path),
        ],
    );
    let w1_v2 = app_context.worker_registry.get(&wid1).unwrap();
    load_tokenizer_of_import(&app_context, &wid1, &w1_v2, true).await;
    let job = next_job().expect(
        "replacement import with explicit tokenizer_path must submit a superseding tokenizer job",
    );
    run_tokenizer_job(&app_context, job).await;

    let entry = app_context.tokenizer_registry.get_by_name("m").unwrap();
    assert_eq!(entry.source, explicit_path);
    assert_eq!(render_user_hi(entry.tokenizer.as_ref()), "from-explicit");
}

#[tokio::test]
async fn imported_worker_events_skip_inferred_and_protect_explicit_entries() {
    let dir_inferred = tokenizer_dir_with_template("from-inferred");
    let dir_explicit = tokenizer_dir_with_template("from-explicit");
    let inferred_path = dir_inferred.path().to_str().unwrap();
    let explicit_path = dir_explicit.path().to_str().unwrap();

    let app_context = app_context_for_tests(
        RouterConfig::builder()
            .round_robin_policy()
            .build_unchecked(),
        Arc::new(WorkerRegistry::new()),
    );
    let (queue, mut next_job) = QueueTest::recording(&app_context);
    app_context.worker_job_queue.set(queue).ok();

    import_remote_worker(
        &app_context,
        "w1",
        "grpc://127.0.0.1:9001",
        "m",
        1,
        &[("model_id", inferred_path)],
    );
    let wid1 = app_context
        .worker_registry
        .get_id_by_url("grpc://127.0.0.1:9001")
        .unwrap();
    let w1 = app_context.worker_registry.get(&wid1).unwrap();
    load_tokenizer_of_import(&app_context, &wid1, &w1, false).await;
    run_tokenizer_job(&app_context, next_job().expect("first inferred job")).await;

    // A second inferred import for the same model submits no redundant job.
    import_remote_worker(
        &app_context,
        "w2",
        "grpc://127.0.0.1:9002",
        "m",
        1,
        &[("model_id", inferred_path)],
    );
    let wid2 = app_context
        .worker_registry
        .get_id_by_url("grpc://127.0.0.1:9002")
        .unwrap();
    let w2 = app_context.worker_registry.get(&wid2).unwrap();
    load_tokenizer_of_import(&app_context, &wid2, &w2, false).await;
    assert!(
        next_job().is_none(),
        "second inferred import must not queue a duplicate job"
    );

    // An explicit import supersedes the inferred entry.
    import_remote_worker(
        &app_context,
        "w3",
        "grpc://127.0.0.1:9003",
        "m",
        1,
        &[("model_path", explicit_path)],
    );
    let wid3 = app_context
        .worker_registry
        .get_id_by_url("grpc://127.0.0.1:9003")
        .unwrap();
    let w3 = app_context.worker_registry.get(&wid3).unwrap();
    load_tokenizer_of_import(&app_context, &wid3, &w3, false).await;
    run_tokenizer_job(&app_context, next_job().expect("explicit model_path job")).await;
    assert_eq!(
        app_context
            .tokenizer_registry
            .get_by_name("m")
            .unwrap()
            .source,
        explicit_path
    );

    // Once explicit, further explicit or inferred imports return early without submitting a job.
    import_remote_worker(
        &app_context,
        "w4",
        "grpc://127.0.0.1:9004",
        "m",
        1,
        &[("tokenizer_path", inferred_path)],
    );
    let wid4 = app_context
        .worker_registry
        .get_id_by_url("grpc://127.0.0.1:9004")
        .unwrap();
    let w4 = app_context.worker_registry.get(&wid4).unwrap();
    load_tokenizer_of_import(&app_context, &wid4, &w4, false).await;
    assert!(
        next_job().is_none(),
        "import must not submit a job when an explicit entry is already registered"
    );
}

#[tokio::test]
async fn local_worker_update_with_explicit_tokenizer_path_supersedes_inferred_entry() {
    use llm_tokenizer::TokenizerProvenance;
    use openai_protocol::worker::{WorkerStatus, WorkerUpdateRequest};
    use smg_worker::{identity::basic::Worker, jobs::WorkerJobAsker};

    use super::spawn_worker_event_reactions;
    use crate::{
        routers::grpc::backend_client::BasicWorkerBuilder,
        workflow::{
            data::WorkerUpdateWorkflowData,
            steps::local::{test_support::labels_of, UpdateWorkerPropertiesStep},
        },
    };

    let dir_inferred = tokenizer_dir_with_template("from-inferred");
    let dir_explicit = tokenizer_dir_with_template("from-explicit");
    let inferred_path = dir_inferred.path().to_str().unwrap();
    let explicit_path = dir_explicit.path().to_str().unwrap();

    let workers = WorkerRegistry::new();
    let worker: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("grpc://127.0.0.1:9101")
            .model(ModelCard::new("m"))
            .connection_mode(ConnectionMode::Grpc)
            .status(WorkerStatus::Ready)
            .labels(labels_of(&[("model_id", inferred_path)]))
            .build(),
    );
    let worker_id = workers.register(Arc::clone(&worker)).unwrap();
    let app_context = app_context_for_tests(
        RouterConfig::builder()
            .round_robin_policy()
            .build_unchecked(),
        Arc::new(workers),
    );
    let (queue, mut next_job) = QueueTest::recording(&app_context);
    app_context.worker_job_queue.set(queue).ok();

    app_context
        .tokenizer_registry
        .load_with_provenance(
            "inferred-id",
            "m",
            inferred_path,
            TokenizerProvenance::WorkerInferred,
            || async {
                let tok = llm_tokenizer::factory::create_tokenizer_async_with_chat_template(
                    inferred_path,
                    None,
                )
                .await
                .map_err(|e| e.to_string())?;
                Ok(tok)
            },
        )
        .await
        .unwrap();

    spawn_worker_event_reactions(&app_context);
    // Let the initial startup walk finish before PATCH emits WorkerEvent::Replaced.
    tokio::task::yield_now().await;

    // Local PATCH adding tokenizer_path emits WorkerEvent::Replaced with origin Local.
    let mut patch_ctx = WorkflowContext::new(
        WorkflowInstanceId::new(),
        WorkerUpdateWorkflowData {
            asker: WorkerJobAsker::Api,
            config: WorkerUpdateRequest {
                priority: None,
                cost: None,
                labels: Some(labels_of(&[("tokenizer_path", explicit_path)])),
                api_key: None,
                health: None,
            },
            worker_url: worker.url().to_string(),
            app_context: Some(Arc::clone(&app_context)),
            workers_to_update: Some(vec![Arc::clone(&worker)]),
            updated_workers: None,
            refresh_discovered_labels: false,
            fresh_engine_labels: None,
            expanded_zmq_source: None,
            snapshot: Some(vec![(worker_id.clone(), worker.revision())]),
        },
    );
    assert_eq!(
        UpdateWorkerPropertiesStep
            .execute(&mut patch_ctx)
            .await
            .unwrap(),
        StepResult::Success
    );

    let mut submitted = None;
    for _ in 0..1000 {
        if let Some(job) = next_job() {
            submitted = Some(job);
            break;
        }
        tokio::task::yield_now().await;
    }
    let job = submitted.expect(
        "local PATCH adding tokenizer_path must submit a superseding explicit tokenizer job",
    );
    run_tokenizer_job(&app_context, job).await;

    let entry = app_context.tokenizer_registry.get_by_name("m").unwrap();
    assert_eq!(entry.source, explicit_path);
    assert_eq!(entry.provenance, TokenizerProvenance::Explicit);
    assert_eq!(render_user_hi(entry.tokenizer.as_ref()), "from-explicit");

    // Once explicit, another local PATCH submits no job.
    let updated = app_context
        .worker_registry
        .get_by_url("grpc://127.0.0.1:9101")
        .unwrap();
    let mut patch2 = WorkflowContext::new(
        WorkflowInstanceId::new(),
        WorkerUpdateWorkflowData {
            asker: WorkerJobAsker::Api,
            config: WorkerUpdateRequest {
                priority: None,
                cost: None,
                labels: Some(labels_of(&[("tokenizer_path", inferred_path)])),
                api_key: None,
                health: None,
            },
            worker_url: updated.url().to_string(),
            app_context: Some(Arc::clone(&app_context)),
            workers_to_update: Some(vec![Arc::clone(&updated)]),
            updated_workers: None,
            refresh_discovered_labels: false,
            fresh_engine_labels: None,
            expanded_zmq_source: None,
            snapshot: Some(vec![(worker_id, updated.revision())]),
        },
    );
    assert_eq!(
        UpdateWorkerPropertiesStep
            .execute(&mut patch2)
            .await
            .unwrap(),
        StepResult::Success
    );
    for _ in 0..64 {
        tokio::task::yield_now().await;
    }
    assert!(
        next_job().is_none(),
        "already-Explicit entry must not queue another job on local update"
    );

    // With autoload disabled, a local PATCH submits nothing even for WorkerInferred.
    let no_auto_workers = WorkerRegistry::new();
    let w2: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("grpc://127.0.0.1:9102")
            .model(ModelCard::new("m"))
            .connection_mode(ConnectionMode::Grpc)
            .status(WorkerStatus::Ready)
            .labels(labels_of(&[("model_id", inferred_path)]))
            .build(),
    );
    let w2_id = no_auto_workers.register(Arc::clone(&w2)).unwrap();
    let no_auto_ctx = app_context_for_tests(
        RouterConfig {
            disable_tokenizer_autoload: true,
            ..RouterConfig::builder()
                .round_robin_policy()
                .build_unchecked()
        },
        Arc::new(no_auto_workers),
    );
    let (queue2, mut next_job2) = QueueTest::recording(&no_auto_ctx);
    no_auto_ctx.worker_job_queue.set(queue2).ok();
    no_auto_ctx
        .tokenizer_registry
        .load_with_provenance(
            "inferred-id",
            "m",
            inferred_path,
            TokenizerProvenance::WorkerInferred,
            || async {
                Ok(Arc::new(llm_tokenizer::mock::MockTokenizer::default())
                    as Arc<dyn llm_tokenizer::traits::Tokenizer>)
            },
        )
        .await
        .unwrap();
    spawn_worker_event_reactions(&no_auto_ctx);
    tokio::task::yield_now().await;
    let mut patch_no_auto = WorkflowContext::new(
        WorkflowInstanceId::new(),
        WorkerUpdateWorkflowData {
            asker: WorkerJobAsker::Api,
            config: WorkerUpdateRequest {
                priority: None,
                cost: None,
                labels: Some(labels_of(&[("tokenizer_path", explicit_path)])),
                api_key: None,
                health: None,
            },
            worker_url: w2.url().to_string(),
            app_context: Some(Arc::clone(&no_auto_ctx)),
            workers_to_update: Some(vec![Arc::clone(&w2)]),
            updated_workers: None,
            refresh_discovered_labels: false,
            fresh_engine_labels: None,
            expanded_zmq_source: None,
            snapshot: Some(vec![(w2_id, w2.revision())]),
        },
    );
    assert_eq!(
        UpdateWorkerPropertiesStep
            .execute(&mut patch_no_auto)
            .await
            .unwrap(),
        StepResult::Success
    );
    for _ in 0..64 {
        tokio::task::yield_now().await;
    }
    assert!(
        next_job2().is_none(),
        "disabled tokenizer autoload must not submit a supersede job on local update"
    );
}
