use std::sync::Arc;

use openai_protocol::{model_card::ModelCard, UNKNOWN_MODEL_ID};
use smg_worker::{
    identity::basic::Worker,
    jobs::{queue::testing::QueueTest, WorkerJobAsker},
    worker::WorkerModels,
};
use wfaas::WorkflowInstanceId;

use super::*;
use crate::{
    app_context::testing::create_test_app_context,
    routers::grpc::backend_client::BasicWorkerBuilder,
    workflow::{
        create_worker_workflow_data, steps::local::test_support::labels_of, WorkerRegistrationMode,
        WorkerSpec,
    },
};

#[tokio::test]
async fn a_batch_of_ranks_queues_one_load_for_each_model_and_template() {
    let context = create_test_app_context();
    let (queue, mut next) = QueueTest::recording(&context);
    context.worker_job_queue.set(queue).ok();
    let url = "grpc://10.0.0.7:8000";
    let rank = |rank, cards| -> Arc<dyn Worker> {
        let worker = BasicWorkerBuilder::new(url).dp_config(rank, 4);
        Arc::new(worker.models(cards).build())
    };
    let card = |id: &str, template: &str| ModelCard::new(id).with_chat_template(template);
    let same = || vec![card("a", "a.jinja"), card("b", "a.jinja")];
    let mut data = create_worker_workflow_data(
        WorkerSpec::new(url),
        WorkerRegistrationMode::Upsert,
        Arc::clone(&context),
        WorkerJobAsker::Api,
    );
    data.worker_kind = Some(WorkerKind::Local);
    data.connection_mode = Some(ConnectionMode::Grpc);
    data.final_labels = labels_of(&[("tokenizer_path", "/engines/tok")]);
    data.actual_workers = Some(vec![
        rank(0, same()),
        rank(1, same()),
        rank(2, same()),
        rank(3, vec![card("a", "other.jinja"), card("b", "a.jinja")]),
    ]);
    SubmitTokenizerJobStep
        .execute(&mut WorkflowContext::new(WorkflowInstanceId::new(), data))
        .await
        .expect("the step runs");

    let mut queued = Vec::new();
    while let Some(job) = next() {
        let Job::AddTokenizer { config } = job else {
            panic!("expected a tokenizer load, got {}", job.job_type());
        };
        queued.push((config.name, config.chat_template_path));
    }
    let load = |id: &str, template: &str| (id.to_string(), Some(template.to_string()));
    assert_eq!(
        queued,
        [
            load("a", "a.jinja"),
            load("b", "a.jinja"),
            load("a", "other.jinja"),
        ]
    );
}

/// A worker that names its model by id only, with neither a path label
/// nor a router flag: the id is the source (a local load that fails on
/// it falls back to the worker's bundle); an empty id is no source.
#[test]
fn tokenizer_source_is_the_model_id_when_nothing_else_names_a_path() {
    let id_only = labels_of(&[("model_id", "/engines/served")]);
    assert_eq!(
        tokenizer_source(None, &id_only, None, None, None),
        Some("/engines/served")
    );
    assert_eq!(
        tokenizer_source(None, &id_only, Some(""), Some(""), None),
        Some("/engines/served")
    );
    assert_eq!(
        tokenizer_source(None, &labels_of(&[("model_id", "")]), None, None, None),
        None
    );
    assert_eq!(
        tokenizer_source(None, &labels_of(&[]), None, None, None),
        None
    );
}

/// The operator's flags and the worker's path labels keep their
/// precedence over the id: `--tokenizer-path`, then `--model-path`, win
/// over an id-only worker, and a `tokenizer_path` or `model_path` label
/// wins over the flags as before.
#[test]
fn tokenizer_source_reads_the_model_id_only_after_the_flags_and_path_labels() {
    let id_only = labels_of(&[("model_id", "/engines/served")]);
    assert_eq!(
        tokenizer_source(None, &id_only, Some("/opt/tok"), None, None),
        Some("/opt/tok")
    );
    assert_eq!(
        tokenizer_source(None, &id_only, None, Some("/opt/model"), None),
        Some("/opt/model")
    );
    assert_eq!(
        tokenizer_source(None, &id_only, Some("/opt/tok"), Some("/opt/model"), None),
        Some("/opt/tok")
    );

    let with_paths = labels_of(&[
        ("model_id", "/engines/served"),
        ("model_path", "/engines/weights"),
        ("tokenizer_path", "/engines/tok"),
    ]);
    assert_eq!(
        tokenizer_source(None, &with_paths, Some("/opt/tok"), None, None),
        Some("/engines/tok")
    );
    let with_model_path = labels_of(&[
        ("model_id", "/engines/served"),
        ("model_path", "/engines/weights"),
    ]);
    assert_eq!(
        tokenizer_source(None, &with_model_path, Some("/opt/tok"), None, None),
        Some("/engines/weights")
    );
}

#[test]
fn tokenizer_source_uses_fallback_model_id_last_and_skips_blank_or_unknown() {
    let empty = labels_of(&[]);
    assert_eq!(
        tokenizer_source(
            None,
            &empty,
            None,
            None,
            Some("Qwen/Qwen3-4B-Instruct-2507")
        ),
        Some("Qwen/Qwen3-4B-Instruct-2507")
    );
    assert_eq!(
        tokenizer_source(
            None,
            &labels_of(&[("tokenizer_path", ""), ("model_path", ""), ("model_id", "")]),
            Some(""),
            Some(""),
            Some("Qwen/Qwen3-4B-Instruct-2507"),
        ),
        Some("Qwen/Qwen3-4B-Instruct-2507")
    );
    assert_eq!(tokenizer_source(None, &empty, None, None, Some("")), None);
    assert_eq!(
        tokenizer_source(None, &empty, None, None, Some("   ")),
        None
    );
    assert_eq!(
        tokenizer_source(None, &empty, None, None, Some(UNKNOWN_MODEL_ID)),
        None
    );

    assert_eq!(
        tokenizer_source(
            None,
            &labels_of(&[("model_id", "label/repo")]),
            None,
            None,
            Some("fallback/repo"),
        ),
        Some("label/repo")
    );
    assert_eq!(
        tokenizer_source(
            None,
            &empty,
            None,
            Some("/opt/model"),
            Some("fallback/repo")
        ),
        Some("/opt/model")
    );
    assert_eq!(
        tokenizer_source(
            None,
            &empty,
            Some("/opt/tok"),
            Some("/opt/model"),
            Some("fallback/repo")
        ),
        Some("/opt/tok")
    );
    assert_eq!(
        tokenizer_source(
            None,
            &labels_of(&[("model_path", "/engines/weights")]),
            Some("/opt/tok"),
            None,
            Some("fallback/repo"),
        ),
        Some("/engines/weights")
    );
    assert_eq!(
        tokenizer_source(
            None,
            &labels_of(&[("tokenizer_path", "/engines/tok")]),
            Some("/opt/tok"),
            None,
            Some("fallback/repo"),
        ),
        Some("/engines/tok")
    );
}

/// A model card's own `tokenizer_path` wins over worker labels and router flags; an empty card
/// path falls back to them.
#[tokio::test]
async fn submit_tokenizer_job_prefers_model_card_tokenizer_path_over_labels() {
    let context = create_test_app_context();
    let (queue, mut next) = QueueTest::recording(&context);
    context.worker_job_queue.set(queue).ok();
    let url = "grpc://10.0.0.8:8000";
    let worker: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new(url)
            .models(vec![
                ModelCard::new("override-by-config").with_tokenizer_path("/worker/tok"),
                ModelCard::new("card-only").with_tokenizer_path("/card/tok"),
                ModelCard::new("empty-card").with_tokenizer_path(""),
                ModelCard::new("blank-card").with_tokenizer_path("   "),
            ])
            .build(),
    );
    let mut spec = WorkerSpec::new(url);
    spec.models = WorkerModels::Multi(vec![
        ModelCard::new("override-by-config").with_tokenizer_path("/config/tok")
    ]);
    let mut data = create_worker_workflow_data(
        spec,
        WorkerRegistrationMode::Upsert,
        Arc::clone(&context),
        WorkerJobAsker::Api,
    );
    data.worker_kind = Some(WorkerKind::Local);
    data.connection_mode = Some(ConnectionMode::Grpc);
    data.final_labels = labels_of(&[("tokenizer_path", "/labels/tok")]);
    data.actual_workers = Some(vec![worker]);
    SubmitTokenizerJobStep
        .execute(&mut WorkflowContext::new(WorkflowInstanceId::new(), data))
        .await
        .expect("the step runs");

    let mut queued = Vec::new();
    while let Some(Job::AddTokenizer { config }) = next() {
        queued.push((config.name, config.source));
    }
    assert_eq!(
        queued,
        [
            ("override-by-config".to_string(), "/config/tok".to_string()),
            ("card-only".to_string(), "/card/tok".to_string()),
            ("empty-card".to_string(), "/labels/tok".to_string()),
            ("blank-card".to_string(), "/labels/tok".to_string()),
        ]
    );
    assert_eq!(
        tokenizer_source(
            Some("/card/tok"),
            &labels_of(&[("tokenizer_path", "/labels/tok")]),
            Some("/opt/tok"),
            None,
            None
        ),
        Some("/card/tok")
    );
    for blank in ["", "   "] {
        assert_eq!(
            tokenizer_source(
                Some(blank),
                &labels_of(&[("model_path", "/labels/model")]),
                None,
                None,
                None
            ),
            Some("/labels/model")
        );
    }
}
