use std::{sync::Arc, time::Duration};

use openai_protocol::model_card::ModelCard;
use smg_worker::{
    identity::basic::{ConnectionMode, Worker},
    jobs::{queue::testing::QueueTest, WorkerJobAsker},
    registry::RemoteWorkerState,
    workflow::WorkerKind,
};
use wfaas::{StepExecutor, WorkflowContext, WorkflowInstanceId};

use super::{tokenizer_source, worker_chat_template, SubmitTokenizerJobStep};
use crate::{
    app_context::{testing::app_context_for_tests, AppContext},
    config::RouterConfig,
    routers::{common::snapshot::WorkerRegistry, grpc::backend_client::BasicWorkerBuilder},
    workflow::{
        create_worker_workflow_data, steps::local::test_support::labels_of,
        worker_events::spawn_worker_event_reactions, Job, WorkerRegistrationMode,
    },
};

/// A worker that names its model by id only, with neither a path label
/// nor a router flag: the id is the source (a local load that fails on
/// it falls back to the worker's bundle); an empty id is no source.
#[test]
fn tokenizer_source_is_the_model_id_when_nothing_else_names_a_path() {
    let id_only = labels_of(&[("model_id", "/engines/served")]);
    assert_eq!(
        tokenizer_source(&id_only, None, None),
        Some("/engines/served")
    );
    assert_eq!(
        tokenizer_source(&id_only, Some(""), Some("")),
        Some("/engines/served")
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
        Some("/opt/tok")
    );
    assert_eq!(
        tokenizer_source(&id_only, None, Some("/opt/model")),
        Some("/opt/model")
    );
    assert_eq!(
        tokenizer_source(&id_only, Some("/opt/tok"), Some("/opt/model")),
        Some("/opt/tok")
    );

    let with_paths = labels_of(&[
        ("model_id", "/engines/served"),
        ("model_path", "/engines/weights"),
        ("tokenizer_path", "/engines/tok"),
    ]);
    assert_eq!(
        tokenizer_source(&with_paths, Some("/opt/tok"), None),
        Some("/engines/tok")
    );
    let with_model_path = labels_of(&[
        ("model_id", "/engines/served"),
        ("model_path", "/engines/weights"),
    ]);
    assert_eq!(
        tokenizer_source(&with_model_path, Some("/opt/tok"), None),
        Some("/engines/weights")
    );
}

/// A local worker's card template stands whether or not its file is on this node, and the
/// router's stands in where the card names none. An imported worker's card gives way to the
/// router's where its file is not on this node.
#[tokio::test]
async fn a_workers_chat_template_follows_its_card_the_router_and_its_origin() {
    let dir = tempfile::tempdir().unwrap();
    let here = dir.path().join("here.jinja");
    std::fs::write(&here, "").unwrap();
    let here = here.to_str().unwrap().to_owned();
    let owners = "/no/such/owners.jinja".to_owned();
    let routers = "/routers.jinja".to_owned();

    for (card, router, imported, named) in [
        (None, None, false, None),
        (None, Some(&routers), false, Some(&routers)),
        (Some(&owners), Some(&routers), false, Some(&owners)),
        (Some(&owners), Some(&routers), true, Some(&routers)),
        (Some(&owners), None, true, Some(&owners)),
        (Some(&here), Some(&routers), true, Some(&here)),
    ] {
        let mut config = RouterConfig::builder()
            .round_robin_policy()
            .build_unchecked();
        config.chat_template = router.cloned();
        let context = app_context_for_tests(config, Arc::new(WorkerRegistry::new()));

        let template = worker_chat_template(&context, card.cloned(), imported).await;

        assert_eq!(
            template.as_ref(),
            named,
            "card {card:?}, router {router:?}, imported {imported}"
        );
    }
}

/// A context whose router names `/routers.jinja`, and what reads the jobs submitted to it.
fn recording() -> (Arc<AppContext>, impl FnMut() -> Option<Job>) {
    let mut config = RouterConfig::builder()
        .round_robin_policy()
        .build_unchecked();
    config.chat_template = Some("/routers.jinja".to_owned());
    let app_context = app_context_for_tests(config, Arc::new(WorkerRegistry::new()));
    let (queue, next_job) = QueueTest::recording(&app_context);
    app_context.worker_job_queue.set(queue).ok();
    (app_context, next_job)
}

/// A gRPC worker of model `m` whose card names a chat template that is not on this node.
fn worker_naming_an_absent_template(url: &str) -> Arc<dyn Worker> {
    Arc::new(
        BasicWorkerBuilder::new(url)
            .model(ModelCard::new("m").with_chat_template("/no/such/cards.jinja"))
            .label("tokenizer_path", "/models/m")
            .connection_mode(ConnectionMode::Grpc)
            .build(),
    )
}

/// A local registration's job names its card's chat template though the file is not on this
/// node: the router's stands in only where the card names none.
#[tokio::test]
async fn a_local_registrations_job_names_its_cards_template_ahead_of_the_routers() {
    let (app_context, mut next_job) = recording();
    let worker = worker_naming_an_absent_template("grpc://worker:30000");
    let mut data = create_worker_workflow_data(
        worker.metadata().spec.as_ref().clone(),
        WorkerRegistrationMode::Upsert,
        Arc::clone(&app_context),
        WorkerJobAsker::Api,
    );
    data.worker_kind = Some(WorkerKind::Local);
    data.connection_mode = Some(ConnectionMode::Grpc);
    data.final_labels = labels_of(&[("tokenizer_path", "/models/m")]);
    data.actual_workers = Some(vec![worker]);
    let mut context = WorkflowContext::new(WorkflowInstanceId::new(), data);

    SubmitTokenizerJobStep.execute(&mut context).await.unwrap();

    let Some(Job::AddTokenizer { config }) = next_job() else {
        panic!("the step submits a tokenizer job");
    };
    assert_eq!(
        config.chat_template_path.as_deref(),
        Some("/no/such/cards.jinja")
    );
}

/// An imported worker's job names the router's `--chat-template` where its card's file is
/// not on this node.
#[tokio::test]
async fn an_imported_workers_job_names_the_routers_template_where_its_cards_file_is_absent() {
    let (app_context, mut next_job) = recording();
    spawn_worker_event_reactions(&app_context);
    let worker = worker_naming_an_absent_template("grpc://peer:30000");
    app_context
        .worker_registry
        .on_remote_worker_state(&RemoteWorkerState {
            worker_id: "peer-m".to_string(),
            model_id: "m".to_string(),
            url: worker.url().to_owned(),
            health: true,
            version: 1,
            spec: serde_json::to_vec(&worker.metadata().spec).unwrap(),
        });

    let job = tokio::time::timeout(Duration::from_secs(30), async {
        loop {
            match next_job() {
                Some(job) => break job,
                None => tokio::time::sleep(Duration::from_millis(10)).await,
            }
        }
    })
    .await
    .expect("the import submits a tokenizer job");

    let Job::AddTokenizer { config } = job else {
        panic!("a tokenizer job");
    };
    assert_eq!(config.chat_template_path.as_deref(), Some("/routers.jinja"));
}
