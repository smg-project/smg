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
    load_tokenizer_of_import(&app_context, &wid1, &w1).await;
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
    load_tokenizer_of_import(&app_context, &wid1, &w1_v2).await;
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
    load_tokenizer_of_import(&app_context, &wid1, &w1).await;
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
    load_tokenizer_of_import(&app_context, &wid2, &w2).await;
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
    load_tokenizer_of_import(&app_context, &wid3, &w3).await;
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
    load_tokenizer_of_import(&app_context, &wid4, &w4).await;
    assert!(
        next_job().is_none(),
        "import must not submit a job when an explicit entry is already registered"
    );
}
