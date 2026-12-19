use std::sync::Arc;

use llm_multimodal::PreProcessorConfig;
use llm_tokenizer::{chat_template::ChatTemplateParams, TokenizerProvenance};
use openai_protocol::model_card::ModelCard;
use smg_worker::{
    identity::basic::{ConnectionMode, Worker},
    jobs::{queue::testing::QueueTest, WorkerJobAsker, WorkerRegistrationMode},
    worker::WorkerSpec,
    workflow::WorkerKind,
};
use wfaas::{StepExecutor, StepResult, WorkflowContext, WorkflowInstanceId};

use super::{
    submit_tokenizer_job, tokenizer_source, ResolvedTokenizerSource, SubmitTokenizerJobStep,
};
use crate::{
    app_context::{testing::app_context_for_tests, AppContext},
    config::RouterConfig,
    routers::{
        common::snapshot::WorkerRegistry,
        grpc::{backend_client::BasicWorkerBuilder, multimodal::MultimodalModelConfig},
    },
    workflow::{
        create_worker_workflow_data,
        steps::local::test_support::labels_of,
        tokenizer_registration::{
            create_tokenizer_workflow_data, test_support::tokenizer_dir, LoadTokenizerStep,
            TokenizerConfigRequest,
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

async fn run_submitted_tokenizer_job(app_context: &Arc<AppContext>, job: Job) {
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

/// A worker that names its model by id only, with neither a path label
/// nor a router flag: the id is the source (a local load that fails on
/// it falls back to the worker's bundle); an empty id is no source.
#[test]
fn tokenizer_source_is_the_model_id_when_nothing_else_names_a_path() {
    let id_only = labels_of(&[("model_id", "/engines/served")]);
    assert_eq!(
        tokenizer_source(&id_only, None, None),
        Some(ResolvedTokenizerSource {
            source: "/engines/served",
            inferred_from_model_id: true,
        })
    );
    assert_eq!(
        tokenizer_source(&id_only, Some(""), Some("")),
        Some(ResolvedTokenizerSource {
            source: "/engines/served",
            inferred_from_model_id: true,
        })
    );
    assert_eq!(
        tokenizer_source(&labels_of(&[("model_id", "")]), None, None),
        None
    );
    assert_eq!(tokenizer_source(&labels_of(&[]), None, None), None);
}

/// The operator's flags and the worker's path labels keep their
/// precedence over the id: `--tokenizer-path`, then `--model-path`, win
/// over an id-only worker, and a `tokenizer_path` or `model_path` label
/// wins over the flags as before.
#[test]
fn tokenizer_source_reads_the_model_id_only_after_the_flags_and_path_labels() {
    let id_only = labels_of(&[("model_id", "/engines/served")]);
    assert_eq!(
        tokenizer_source(&id_only, Some("/opt/tok"), None),
        Some(ResolvedTokenizerSource {
            source: "/opt/tok",
            inferred_from_model_id: false,
        })
    );
    assert_eq!(
        tokenizer_source(&id_only, None, Some("/opt/model")),
        Some(ResolvedTokenizerSource {
            source: "/opt/model",
            inferred_from_model_id: false,
        })
    );
    assert_eq!(
        tokenizer_source(&id_only, Some("/opt/tok"), Some("/opt/model")),
        Some(ResolvedTokenizerSource {
            source: "/opt/tok",
            inferred_from_model_id: false,
        })
    );

    let with_paths = labels_of(&[
        ("model_id", "/engines/served"),
        ("model_path", "/engines/weights"),
        ("tokenizer_path", "/engines/tok"),
    ]);
    assert_eq!(
        tokenizer_source(&with_paths, Some("/opt/tok"), None),
        Some(ResolvedTokenizerSource {
            source: "/engines/tok",
            inferred_from_model_id: false,
        })
    );
    let with_model_path = labels_of(&[
        ("model_id", "/engines/served"),
        ("model_path", "/engines/weights"),
    ]);
    assert_eq!(
        tokenizer_source(&with_model_path, Some("/opt/tok"), None),
        Some(ResolvedTokenizerSource {
            source: "/engines/weights",
            inferred_from_model_id: false,
        })
    );
}

#[tokio::test]
async fn explicit_worker_source_supersedes_inferred_model_id_entry() {
    let dir_inferred = tokenizer_dir_with_template("from-inferred");
    let dir_explicit = tokenizer_dir_with_template("from-explicit");
    let inferred_path = dir_inferred.path().to_str().unwrap();
    let explicit_path = dir_explicit.path().to_str().unwrap();

    let workers = WorkerRegistry::new();
    let worker: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("grpc://127.0.0.1:8001")
            .model(ModelCard::new("m"))
            .connection_mode(ConnectionMode::Grpc)
            .build(),
    );
    workers.register(worker).unwrap();
    let app_context = app_context_for_tests(
        RouterConfig::builder()
            .round_robin_policy()
            .build_unchecked(),
        Arc::new(workers),
    );
    let (queue, mut next_job) = QueueTest::recording(&app_context);

    // First worker has only a model_id label (inferred fallback).
    submit_tokenizer_job(
        &app_context,
        &queue,
        "m",
        &labels_of(&[("model_id", inferred_path)]),
        None,
        true,
    )
    .await;
    run_submitted_tokenizer_job(&app_context, next_job().expect("inferred job submitted")).await;

    let first_entry = app_context.tokenizer_registry.get_by_name("m").unwrap();
    let old_id = first_entry.id.clone();
    assert_eq!(first_entry.source, inferred_path);
    assert_eq!(
        render_user_hi(first_entry.tokenizer.as_ref()),
        "from-inferred"
    );
    assert!(app_context.worker_loaded_tokenizers.contains(&old_id));

    // Hold an in-flight tokenizer handle and a multimodal config for the old entry.
    let in_flight = app_context.tokenizer_registry.get("m").unwrap();
    app_context.multimodal_config_registry.insert(
        old_id.clone(),
        Arc::new(MultimodalModelConfig::new(
            serde_json::json!({}),
            PreProcessorConfig::default(),
            None,
        )),
    );

    // Later worker for the same model provides an explicit tokenizer_path label.
    submit_tokenizer_job(
        &app_context,
        &queue,
        "m",
        &labels_of(&[
            ("model_id", inferred_path),
            ("tokenizer_path", explicit_path),
        ]),
        None,
        true,
    )
    .await;
    run_submitted_tokenizer_job(&app_context, next_job().expect("explicit job submitted")).await;

    let replaced = app_context.tokenizer_registry.get_by_name("m").unwrap();
    assert_eq!(
        replaced.source, explicit_path,
        "explicit worker tokenizer_path must supersede inferred model_id entry"
    );
    assert_ne!(replaced.id, old_id);
    assert_eq!(render_user_hi(replaced.tokenizer.as_ref()), "from-explicit");
    assert_eq!(app_context.tokenizer_registry.len(), 1);
    assert!(!app_context.tokenizer_registry.contains_id(&old_id));
    assert!(!app_context.worker_loaded_tokenizers.contains(&old_id));
    assert!(app_context.worker_loaded_tokenizers.contains(&replaced.id));
    assert!(app_context
        .multimodal_config_registry
        .get(&old_id)
        .is_none());
    // In-flight requests holding the old tokenizer handle keep working.
    assert_eq!(render_user_hi(in_flight.as_ref()), "from-inferred");

    // A later inferred worker does not replace the now-explicit entry.
    submit_tokenizer_job(
        &app_context,
        &queue,
        "m",
        &labels_of(&[("model_id", inferred_path)]),
        None,
        true,
    )
    .await;
    run_submitted_tokenizer_job(&app_context, next_job().expect("job submitted")).await;
    assert_eq!(
        app_context.tokenizer_registry.get_by_name("m").unwrap().id,
        replaced.id
    );
}

#[tokio::test]
async fn explicit_worker_source_does_not_supersede_startup_or_operator_entry() {
    let dir_operator = tokenizer_dir_with_template("from-operator");
    let dir_worker = tokenizer_dir_with_template("from-worker");
    let operator_path = dir_operator.path().to_str().unwrap();
    let worker_path = dir_worker.path().to_str().unwrap();

    let workers = WorkerRegistry::new();
    let worker: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("grpc://127.0.0.1:8002")
            .model(ModelCard::new("m"))
            .connection_mode(ConnectionMode::Grpc)
            .build(),
    );
    workers.register(worker).unwrap();
    let app_context = app_context_for_tests(
        RouterConfig::builder()
            .round_robin_policy()
            .build_unchecked(),
        Arc::new(workers),
    );
    let (queue, mut next_job) = QueueTest::recording(&app_context);

    // Startup or operator registration (for_worker = false).
    run_submitted_tokenizer_job(
        &app_context,
        Job::AddTokenizer {
            config: Box::new(TokenizerConfigRequest {
                id: "operator-id".to_string(),
                name: "m".to_string(),
                source: operator_path.to_string(),
                chat_template_path: None,
                cache_config: None,
                fail_on_duplicate: false,
                for_worker: false,
                inferred_from_model_id: false,
                supersede_inferred: true,
            }),
        },
    )
    .await;

    // A worker with an explicit tokenizer_path must not replace the startup/operator entry.
    submit_tokenizer_job(
        &app_context,
        &queue,
        "m",
        &labels_of(&[("tokenizer_path", worker_path)]),
        None,
        true,
    )
    .await;
    run_submitted_tokenizer_job(&app_context, next_job().expect("worker job submitted")).await;

    let entry = app_context.tokenizer_registry.get_by_name("m").unwrap();
    assert_eq!(entry.id, "operator-id");
    assert_eq!(entry.source, operator_path);
    assert_eq!(render_user_hi(entry.tokenizer.as_ref()), "from-operator");
    assert!(!app_context.worker_loaded_tokenizers.contains("operator-id"));
}

#[tokio::test]
async fn replace_by_id_does_not_supersede_existing_inferred_entry() {
    let dir_inferred = tokenizer_dir_with_template("from-inferred");
    let dir_explicit = tokenizer_dir_with_template("from-explicit");
    let inferred_path = dir_inferred.path().to_str().unwrap();
    let explicit_path = dir_explicit.path().to_str().unwrap();

    let workers = WorkerRegistry::new();
    let worker_m: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("grpc://127.0.0.1:8003")
            .model(ModelCard::new("m"))
            .connection_mode(ConnectionMode::Grpc)
            .build(),
    );
    let worker_id = workers.register(Arc::clone(&worker_m)).unwrap();
    let app_context = app_context_for_tests(
        RouterConfig::builder()
            .round_robin_policy()
            .build_unchecked(),
        Arc::new(workers),
    );
    let (queue, mut next_job) = QueueTest::recording(&app_context);
    app_context.worker_job_queue.set(queue).ok();

    submit_tokenizer_job(
        &app_context,
        app_context.worker_job_queue.get().unwrap(),
        "m",
        &labels_of(&[("model_id", inferred_path)]),
        None,
        true,
    )
    .await;
    run_submitted_tokenizer_job(&app_context, next_job().expect("inferred job submitted")).await;
    assert_eq!(
        app_context
            .tokenizer_registry
            .get_by_name("m")
            .unwrap()
            .source,
        inferred_path
    );

    // PUT /workers/{id} (ReplaceById) on the same model submits a non-superseding job.
    let mut data = create_worker_workflow_data(
        WorkerSpec::new("grpc://127.0.0.1:8003"),
        WorkerRegistrationMode::ReplaceById {
            worker_id: worker_id.as_str().to_string(),
            expected_revision: 1,
        },
        Arc::clone(&app_context),
        WorkerJobAsker::Api,
    );
    data.worker_kind = Some(WorkerKind::Local);
    data.connection_mode = Some(ConnectionMode::Grpc);
    data.actual_workers = Some(vec![Arc::clone(&worker_m)]);
    data.final_labels = labels_of(&[
        ("model_id", inferred_path),
        ("tokenizer_path", explicit_path),
    ]);
    let mut step_ctx = WorkflowContext::new(WorkflowInstanceId::new(), data);
    assert_eq!(
        SubmitTokenizerJobStep.execute(&mut step_ctx).await.unwrap(),
        StepResult::Success
    );
    let replacement_job = next_job().expect("ReplaceById submits a non-superseding job");
    let Job::AddTokenizer { config } = &replacement_job else {
        panic!("expected Job::AddTokenizer");
    };
    assert!(!config.supersede_inferred);
    run_submitted_tokenizer_job(&app_context, replacement_job).await;
    assert_eq!(
        app_context
            .tokenizer_registry
            .get_by_name("m")
            .unwrap()
            .source,
        inferred_path
    );
    assert_eq!(
        app_context.tokenizer_registry.provenance_of("m"),
        Some(TokenizerProvenance::WorkerInferred)
    );

    // ReplaceById switching to an unseeded model still loads its tokenizer.
    let worker_m2: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("grpc://127.0.0.1:8003")
            .model(ModelCard::new("m2"))
            .connection_mode(ConnectionMode::Grpc)
            .build(),
    );
    app_context
        .worker_registry
        .register_or_replace_clearing_drain(Arc::clone(&worker_m2));
    let mut data_m2 = create_worker_workflow_data(
        WorkerSpec::new("grpc://127.0.0.1:8003"),
        WorkerRegistrationMode::ReplaceById {
            worker_id: worker_id.as_str().to_string(),
            expected_revision: 2,
        },
        Arc::clone(&app_context),
        WorkerJobAsker::Api,
    );
    data_m2.worker_kind = Some(WorkerKind::Local);
    data_m2.connection_mode = Some(ConnectionMode::Grpc);
    data_m2.actual_workers = Some(vec![worker_m2]);
    data_m2.final_labels = labels_of(&[("tokenizer_path", explicit_path)]);
    let mut step_ctx_m2 = WorkflowContext::new(WorkflowInstanceId::new(), data_m2);
    assert_eq!(
        SubmitTokenizerJobStep
            .execute(&mut step_ctx_m2)
            .await
            .unwrap(),
        StepResult::Success
    );
    let job_m2 = next_job().expect("ReplaceById loads unseeded model");
    let Job::AddTokenizer { config } = &job_m2 else {
        panic!("expected Job::AddTokenizer");
    };
    assert_eq!(config.name, "m2");
    assert_eq!(config.source, explicit_path);
    assert!(!config.supersede_inferred);
    run_submitted_tokenizer_job(&app_context, job_m2).await;
    assert_eq!(
        app_context
            .tokenizer_registry
            .get_by_name("m2")
            .unwrap()
            .source,
        explicit_path
    );
}

#[tokio::test]
async fn replace_by_id_submitted_while_inferred_load_is_queued_does_not_supersede() {
    let dir_inferred = tokenizer_dir_with_template("from-inferred");
    let dir_explicit = tokenizer_dir_with_template("from-explicit");
    let inferred_path = dir_inferred.path().to_str().unwrap();
    let explicit_path = dir_explicit.path().to_str().unwrap();

    let workers = WorkerRegistry::new();
    let worker_m: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("grpc://127.0.0.1:8004")
            .model(ModelCard::new("m"))
            .connection_mode(ConnectionMode::Grpc)
            .build(),
    );
    let worker_id = workers.register(Arc::clone(&worker_m)).unwrap();
    let app_context = app_context_for_tests(
        RouterConfig::builder()
            .round_robin_policy()
            .build_unchecked(),
        Arc::new(workers),
    );
    let (queue, mut next_job) = QueueTest::recording(&app_context);
    app_context.worker_job_queue.set(queue).ok();

    submit_tokenizer_job(
        &app_context,
        app_context.worker_job_queue.get().unwrap(),
        "m",
        &labels_of(&[("model_id", inferred_path)]),
        None,
        true,
    )
    .await;
    let inferred_job = next_job().expect("inferred job queued");

    // ReplaceById submits while the inferred load has not published yet.
    let mut data = create_worker_workflow_data(
        WorkerSpec::new("grpc://127.0.0.1:8004"),
        WorkerRegistrationMode::ReplaceById {
            worker_id: worker_id.as_str().to_string(),
            expected_revision: 1,
        },
        Arc::clone(&app_context),
        WorkerJobAsker::Api,
    );
    data.worker_kind = Some(WorkerKind::Local);
    data.connection_mode = Some(ConnectionMode::Grpc);
    data.actual_workers = Some(vec![Arc::clone(&worker_m)]);
    data.final_labels = labels_of(&[
        ("model_id", inferred_path),
        ("tokenizer_path", explicit_path),
    ]);
    let mut step_ctx = WorkflowContext::new(WorkflowInstanceId::new(), data);
    assert_eq!(
        SubmitTokenizerJobStep.execute(&mut step_ctx).await.unwrap(),
        StepResult::Success
    );
    let replacement_job = next_job().expect("replacement job queued while registry is empty");

    run_submitted_tokenizer_job(&app_context, inferred_job).await;
    run_submitted_tokenizer_job(&app_context, replacement_job).await;

    let entry = app_context.tokenizer_registry.get_by_name("m").unwrap();
    assert_eq!(entry.source, inferred_path);
    assert_eq!(render_user_hi(entry.tokenizer.as_ref()), "from-inferred");
    assert_eq!(
        app_context.tokenizer_registry.provenance_of("m"),
        Some(TokenizerProvenance::WorkerInferred)
    );
}

#[tokio::test]
async fn in_place_upsert_does_not_supersede_inferred_entry() {
    let dir_inferred = tokenizer_dir_with_template("from-inferred");
    let dir_explicit = tokenizer_dir_with_template("from-explicit");
    let inferred_path = dir_inferred.path().to_str().unwrap();
    let explicit_path = dir_explicit.path().to_str().unwrap();

    let workers = WorkerRegistry::new();
    let w1: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("grpc://127.0.0.1:8005")
            .model(ModelCard::new("m"))
            .connection_mode(ConnectionMode::Grpc)
            .build(),
    );
    workers.register(w1).unwrap();
    let w2: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("grpc://127.0.0.1:8005")
            .model(ModelCard::new("m"))
            .connection_mode(ConnectionMode::Grpc)
            .build(),
    );
    workers.register_or_replace_clearing_drain(Arc::clone(&w2));
    assert!(w2.revision() > 0, "in-place upsert bumps revision");

    let app_context = app_context_for_tests(
        RouterConfig::builder()
            .round_robin_policy()
            .build_unchecked(),
        Arc::new(workers),
    );
    let (queue, mut next_job) = QueueTest::recording(&app_context);
    app_context.worker_job_queue.set(queue).ok();

    submit_tokenizer_job(
        &app_context,
        app_context.worker_job_queue.get().unwrap(),
        "m",
        &labels_of(&[("model_id", inferred_path)]),
        None,
        true,
    )
    .await;
    let inferred_job = next_job().expect("inferred job queued");

    let mut data = create_worker_workflow_data(
        WorkerSpec::new("grpc://127.0.0.1:8005"),
        WorkerRegistrationMode::Upsert,
        Arc::clone(&app_context),
        WorkerJobAsker::Discovery,
    );
    data.worker_kind = Some(WorkerKind::Local);
    data.connection_mode = Some(ConnectionMode::Grpc);
    data.actual_workers = Some(vec![w2]);
    data.final_labels = labels_of(&[
        ("model_id", inferred_path),
        ("tokenizer_path", explicit_path),
    ]);
    let mut step_ctx = WorkflowContext::new(WorkflowInstanceId::new(), data);
    assert_eq!(
        SubmitTokenizerJobStep.execute(&mut step_ctx).await.unwrap(),
        StepResult::Success
    );
    let replacement_job = next_job().expect("upsert job queued");

    run_submitted_tokenizer_job(&app_context, inferred_job).await;
    run_submitted_tokenizer_job(&app_context, replacement_job).await;

    let entry = app_context.tokenizer_registry.get_by_name("m").unwrap();
    assert_eq!(entry.source, inferred_path);
    assert_eq!(
        app_context.tokenizer_registry.provenance_of("m"),
        Some(TokenizerProvenance::WorkerInferred)
    );
}
