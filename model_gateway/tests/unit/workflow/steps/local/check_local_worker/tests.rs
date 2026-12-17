use std::{
    collections::{HashMap, HashSet},
    time::Duration,
};

use openai_protocol::worker::{RuntimeType, WorkerSpec, WorkerStatus, WorkerType};
use smg_worker::{
    identity::basic::DEFAULT_BOOTSTRAP_PORT,
    jobs::WorkerJobAsker,
    test_support::{labels_of, RefusedAddress},
    workflow::{build_model_card, CreateLocalWorkerStep},
};
use wfaas::WorkflowInstanceId;

use super::*;
use crate::{
    app_context::{testing::app_context_for_tests, AppContext},
    config::RouterConfig,
    routers::grpc::backend_client::BasicWorkerBuilder,
    server::http_client,
    workflow::{data::WorkerRegistrationMode, steps::create_worker_workflow_data},
};

#[tokio::test]
async fn the_check_uses_the_created_workers_handshake_address() {
    let host = make_app_context();
    let path = "/tmp/worker-check-step.ipc";
    let mut spec = WorkerSpec::new(path);
    spec.labels.insert("model_id".into(), "m".into());
    let mut data = create_worker_workflow_data(
        spec,
        WorkerRegistrationMode::Upsert,
        Arc::clone(&host),
        WorkerJobAsker::Api,
    );
    data.worker_kind = Some(WorkerKind::Local);
    data.connection_mode = Some(ConnectionMode::Zmq);
    let mut ctx = WorkflowContext::new(WorkflowInstanceId::new(), data);

    assert_eq!(
        CreateLocalWorkerStep.execute(&mut ctx).await.unwrap(),
        StepResult::Success
    );
    assert_eq!(
        CheckLocalWorkerStep.execute(&mut ctx).await.unwrap(),
        StepResult::Success
    );
    assert!(host.worker_registry.is_empty());

    let address = zmq_handshake_address("ipc:///tmp/worker-check-step.ipc", None).unwrap();
    host.worker_registry
        .register(zmq_worker("ipc:///tmp/other-worker.ipc", Some(&address)))
        .unwrap();
    let error = CheckLocalWorkerStep.execute(&mut ctx).await.unwrap_err();
    assert_eq!(error.to_string(),
        format!("Step failed: create_worker - ZMQ worker ipc:///tmp/worker-check-step.ipc would bind handshake address {address}, already claimed by worker ipc:///tmp/other-worker.ipc: the derived port is a hash of the ipc path, so rename this worker's ipc path or set zmq_handshake_address to a free tcp:// address"));
    assert!(host
        .worker_registry
        .get_by_url("ipc:///tmp/worker-check-step.ipc")
        .is_none());
}

#[test]
fn the_media_warning_reads_each_new_workers_labels() {
    use crate::observability::logging::test_support::every_line;
    let logs = every_line();
    use smg_worker::labels::SUPPORTS_VISION_LABEL;

    let registry = WorkerRegistry::new();
    let worker = |labels: &[(&str, &str)]| -> Arc<dyn Worker> {
        Arc::new(
            BasicWorkerBuilder::new("grpc://w:9000")
                .model(ModelCard::new("m"))
                .connection_mode(ConnectionMode::Grpc)
                .runtime_type(RuntimeType::Vllm)
                .labels(labels_of(labels))
                .build(),
        )
    };
    let with_processor = [worker(&[
        (SUPPORTS_VISION_LABEL, "true"),
        ("mm_processor", "inprocess"),
    ])];
    warn_about_media_processing(&with_processor, &registry);
    assert!(!logs.contain("worker reports a vision encoder but no worker-side media processor"));

    let without_processor = [worker(&[(SUPPORTS_VISION_LABEL, "true")])];
    warn_about_media_processing(&without_processor, &registry);
    assert!(logs.contain("worker reports a vision encoder but no worker-side media processor"));
}

/// The parser-override warning skips the worker itself when it is replaced
/// at an address registered with a trailing slash: the registry's key keeps
/// the slash, the join base does not. Another address with the other
/// override is still warned about.
#[test]
fn the_parser_override_warning_skips_the_worker_replaced_at_a_slashed_address() {
    use crate::observability::logging::test_support::every_line;
    let logs = every_line();
    let mut registered = ModelCard::new("m");
    registered.tool_parser = Some("one".into());
    let registry = WorkerRegistry::new();
    registry
        .register(Arc::new(
            BasicWorkerBuilder::new("http://h:8000/")
                .model(registered)
                .build(),
        ))
        .unwrap();
    let mut replacement = ModelCard::new("m");
    replacement.tool_parser = Some("two".into());

    warn_on_conflicting_parser_overrides(&replacement, "http://h:8000/", &registry);
    assert!(!logs.contain("conflicting parser"));

    warn_on_conflicting_parser_overrides(&replacement, "http://other:8000", &registry);
    assert!(logs.contain("conflicting parser"));
}

/// A gRPC worker's registration resolves the table whose failure
/// classes are published at zero: the registry's table for an unlabeled worker of a model it
/// knows, and another table for a worker whose labels name one. An HTTP worker (the pipeline that reads with Symphony never serves it) resolve none.
#[test]
fn a_workers_registration_resolves_the_table_whose_failure_classes_are_published() {
    let known = ModelCard::new("Qwen/Qwen3-8B");
    let table = |card: &ModelCard, connection_mode| {
        symphony_table_of(card, connection_mode, &Names::default(), &[])
    };
    assert_eq!(
        table(&known, ConnectionMode::Http),
        None,
        "an HTTP worker publishes no table"
    );
    assert_eq!(table(&known, ConnectionMode::Grpc), Some("qwen3"));
    // A later worker of the model whose labels name another table brings
    // that table's series: requests count under it from then on.
    let mut labeled = known.clone();
    labeled.tool_parser = Some("kimi_k2".to_string());
    assert_eq!(table(&labeled, ConnectionMode::Zmq), Some("kimi_k2"));
}

/// A card that marks a table (`symphony::formats::table_for_card`) resolves that table at the
/// registration of a gRPC or ZMQ worker, by each of its facts alone and whatever parser its
/// labels name; an HTTP worker resolves none, as for every model.
#[test]
fn the_table_the_cards_mark_is_resolved_at_the_registration_of_a_grpc_or_zmq_worker_alone() {
    let table = |card: &ModelCard, connection_mode| {
        symphony_table_of(card, connection_mode, &Names::default(), &[])
    };
    let mut labeled = ModelCard::new("openai/gpt-oss-20b");
    labeled.tool_parser = Some("kimi_k2".to_string());
    for card in [
        ModelCard::new("served").with_architectures(vec!["GptOssForCausalLM".to_string()]),
        ModelCard::new("served").with_hf_model_type("gpt_oss"),
        ModelCard::new("openai/gpt-oss-20b"),
        labeled,
    ] {
        for connection_mode in [ConnectionMode::Grpc, ConnectionMode::Zmq] {
            assert_eq!(
                table(&card, connection_mode),
                Some("gpt_oss"),
                "{}",
                card.id
            );
        }
        assert_eq!(table(&card, ConnectionMode::Http), None, "{}", card.id);
    }
}

/// A card that marks a table is read by that table ahead of the flags and the registry, so the
/// registration of its worker says nothing of the registry's table over the flags, also under a
/// served name the registry knows.
#[test]
fn the_table_the_cards_mark_leaves_nothing_to_say_of_the_registrys_table_over_the_flags() {
    let flags = Names {
        table: None,
        tool: None,
        reasoning: Some("qwen3".to_string()),
    };
    let registry = WorkerRegistry::new();
    let known = ModelCard::new("stepfun-ai/Step-3.5-Flash");
    assert!(registry_reads_over_the_flags(&known, "grpc://a:1", &flags, &registry).is_some());
    let marked = known.with_hf_model_type("gpt_oss");
    assert_eq!(
        registry_reads_over_the_flags(&marked, "grpc://a:1", &flags, &registry),
        None
    );
}

/// A card that marks a table is read by that table ahead of every parser name, so the
/// registration of a gRPC or ZMQ worker says which names are not asked for the model: the
/// worker's own at every worker that carries them, the gateway's flags once per model. Names that
/// select the marked table, a card that marks none, an HTTP worker
/// say nothing.
#[test]
fn the_table_the_cards_mark_says_the_names_it_reads_over_at_registration() {
    let said = |card: &ModelCard, connection_mode, flags: &Names, registry: &WorkerRegistry| {
        mark_reads_over_the_names(
            card,
            "grpc://user:secret@a:1",
            connection_mode,
            flags,
            registry,
        )
    };
    let grpc = ConnectionMode::Grpc;
    let none = Names::default();
    let registry = WorkerRegistry::new();
    let marked = ModelCard::new("openai/gpt-oss-20b");
    assert_eq!(said(&marked, grpc, &none, &registry), None);

    // The marked table takes precedence over both labels on gRPC and ZMQ workers.
    for (tool, reasoning) in [
        (Some("plain"), None),
        (Some("steptml"), None),
        (Some(crate::config::TEMPLATE_PARSER), None),
        (Some("kimi_k2"), None),
        (None, Some("olmo3")),
    ] {
        let mut labeled = marked.clone();
        labeled.tool_parser = tool.map(str::to_string);
        labeled.reasoning_parser = reasoning.map(str::to_string);
        let (what, name) = match (tool, reasoning) {
            (Some(name), _) => ("the worker's tool_parser", name),
            (None, name) => (
                "the worker's reasoning_parser",
                name.expect("every row names one"),
            ),
        };
        for connection_mode in [ConnectionMode::Grpc, ConnectionMode::Zmq] {
            let message = said(&labeled, connection_mode, &none, &registry)
                .expect("a name the mark reads over is said");
            assert!(
                message.contains("the table 'gpt_oss'")
                    && message.contains("model 'openai/gpt-oss-20b'")
                    && message.contains("***@a:1")
                    && !message.contains("secret")
                    && message.contains(&format!("{what} '{name}'"))
                    && !message.contains("the gateway's"),
                "{message}"
            );
        }
        assert_eq!(
            said(&labeled, ConnectionMode::Http, &none, &registry),
            None,
            "{name}"
        );
    }

    // The gateway's flags, which every model shares: said while no worker of the model is
    // registered, both names of them.
    let flags = Names {
        table: None,
        tool: Some("json".to_string()),
        reasoning: Some("qwen3".to_string()),
    };
    let message = said(&marked, grpc, &flags, &registry).expect("the flags read over are said");
    assert!(
        message.contains("the gateway's --tool-call-parser 'json'")
            && message.contains("the gateway's --reasoning-parser 'qwen3'")
            && !message.contains("the worker's"),
        "{message}"
    );

    // The marked table's own name loses nothing, in the flags or on the card.
    let own = Names {
        table: None,
        tool: Some("gpt_oss".to_string()),
        reasoning: None,
    };
    assert_eq!(said(&marked, grpc, &own, &registry), None);
    let mut own_label = marked.clone();
    own_label.tool_parser = Some("gpt_oss".to_string());
    assert_eq!(said(&own_label, grpc, &none, &registry), None);

    // A card that marks no table says nothing, whatever names stand.
    let mut unmarked = ModelCard::new("stepfun-ai/Step-3.5-Flash");
    unmarked.tool_parser = Some("plain".to_string());
    assert_eq!(said(&unmarked, grpc, &flags, &registry), None);

    // The model's later workers: the flags are not said again, a worker's own names are.
    registry
        .register(Arc::new(
            BasicWorkerBuilder::new("grpc://a:1")
                .model(marked.clone())
                .build(),
        ))
        .expect("register");
    assert_eq!(
        said(&marked, grpc, &flags, &registry),
        None,
        "the model's second worker"
    );
    let mut labeled = marked.clone();
    labeled.tool_parser = Some("plain".to_string());
    let later =
        said(&labeled, grpc, &flags, &registry).expect("a later worker's own names are said");
    assert!(
        later.contains("the worker's tool_parser 'plain'") && !later.contains("the gateway's"),
        "{later}"
    );
}

/// The model's mark is the walk's: the card in hand or the card of a registered worker of the
/// model. A worker whose own card marks nothing is read by the table a registered worker's card
/// marks, and the registration that brings the model's first mark says the flags and the names
/// the registered workers carry.
#[test]
fn the_table_the_cards_mark_is_the_models_at_registration() {
    let said = |card: &ModelCard, flags: &Names, registry: &WorkerRegistry| {
        mark_reads_over_the_names(card, "grpc://b:1", ConnectionMode::Grpc, flags, registry)
    };
    let flags = Names {
        table: None,
        tool: Some("json".to_string()),
        reasoning: None,
    };
    let mut unmarked = ModelCard::new("served");
    unmarked.tool_parser = Some("plain".to_string());
    let marked = ModelCard::new("served").with_hf_model_type("gpt_oss");

    // An unmarked worker with a label registers first: nothing reads over its names yet.
    let registry = WorkerRegistry::new();
    assert_eq!(said(&unmarked, &flags, &registry), None);
    registry
        .register(Arc::new(
            BasicWorkerBuilder::new("grpc://a:1")
                .model(unmarked.clone())
                .build(),
        ))
        .expect("register");
    // The worker whose card brings the model's first mark says the flags and the label of the
    // worker already registered.
    let first_mark = said(&marked, &flags, &registry).expect("the first mark is said");
    assert!(
        first_mark.contains("the gateway's --tool-call-parser 'json'")
            && first_mark.contains("a registered worker's tool_parser 'plain'"),
        "{first_mark}"
    );

    // A marked worker registers first and an unmarked worker with a label joins: its own names
    // are said, the flags are not said again.
    let registry = WorkerRegistry::new();
    registry
        .register(Arc::new(
            BasicWorkerBuilder::new("grpc://a:1")
                .model(marked.clone())
                .build(),
        ))
        .expect("register");
    let later = said(&unmarked, &flags, &registry).expect("the later worker's names are said");
    assert!(
        later.contains("the worker's tool_parser 'plain'") && !later.contains("the gateway's"),
        "{later}"
    );
}

/// The table a worker's registration resolves is published by the registration step, once the
/// worker is in the registry: a gRPC worker of a model the registry
/// knows resolves the registry's table in the check step, a registration the registration
/// step refuses leaves no series behind, and an accepted one leaves the table's failure classes
/// at zero.
#[tokio::test]
async fn a_refused_registration_publishes_no_table_and_an_accepted_one_its_failure_classes() {
    use crate::workflow::steps::RegisterWorkersStep;

    let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
    let handle = recorder.handle();
    let _guard = metrics::set_default_local_recorder(&recorder);
    let symphony = || {
        app_context_with(
            RouterConfig::builder()
                .worker_startup_timeout_secs(1)
                .build_unchecked(),
        )
    };

    // The replacement of a worker the registry no longer holds is refused.
    let refused = WorkerRegistrationMode::ReplaceById {
        worker_id: "worker-gone".to_string(),
        expected_revision: 0,
    };
    let mut ctx = grpc_worker_context("Qwen/Qwen3-8B", refused, symphony());
    assert_eq!(
        CreateLocalWorkerStep.execute(&mut ctx).await.unwrap(),
        StepResult::Success
    );
    assert_eq!(
        CheckLocalWorkerStep.execute(&mut ctx).await.unwrap(),
        StepResult::Success
    );
    assert_eq!(ctx.data.host_notes.symphony_table, Some("qwen3"));
    assert!(RegisterWorkersStep.execute(&mut ctx).await.is_err());
    assert!(
        !handle.render().contains("smg_symphony_"),
        "{}",
        handle.render()
    );

    let mut ctx = grpc_worker_context("Qwen/Qwen3-8B", WorkerRegistrationMode::Upsert, symphony());
    assert_eq!(
        CreateLocalWorkerStep.execute(&mut ctx).await.unwrap(),
        StepResult::Success
    );
    assert_eq!(
        CheckLocalWorkerStep.execute(&mut ctx).await.unwrap(),
        StepResult::Success
    );
    assert_eq!(ctx.data.host_notes.symphony_table, Some("qwen3"));
    assert_eq!(
        RegisterWorkersStep.execute(&mut ctx).await.unwrap(),
        StepResult::Success
    );
    let scrape = handle.render();
    assert!(
        scrape.lines().any(|line| {
            line.starts_with("smg_symphony_outputs_total")
                && line.contains("table=\"qwen3\"")
                && line.contains("outcome=\"failed\"")
                && line.ends_with(" 0")
        }),
        "{scrape}"
    );
}

/// A registration context for a gRPC worker of `model` at a loopback URL
/// under `app_context`'s configuration.
fn grpc_worker_context(
    model: &str,
    registration_mode: WorkerRegistrationMode,
    app_context: Arc<AppContext>,
) -> WorkflowContext<WorkerWorkflowData> {
    use openai_protocol::worker::WorkerModels;
    use wfaas::WorkflowInstanceId;

    use crate::workflow::steps::create_worker_workflow_data;

    let mut spec = WorkerSpec::new("grpc://127.0.0.1:18001");
    spec.models = WorkerModels::Single(Box::new(ModelCard::new(model)));
    let mut data =
        create_worker_workflow_data(spec, registration_mode, app_context, WorkerJobAsker::Api);
    data.worker_kind = Some(WorkerKind::Local);
    data.connection_mode = Some(ConnectionMode::Grpc);
    WorkflowContext::new(WorkflowInstanceId::new(), data)
}

/// The registration of a model's first worker whose labels select
/// no reader (none, or a reasoning name no table answers to) says that the registry's table
/// reads the model, not the table a `--reasoning-parser` set alone names, naming both; the
/// model's next worker, a worker whose labels select a reader, a model the registry does not
/// know, flags that read first (a tool-call name), flags that name the registry's own table or
/// nothing, say nothing.
#[test]
fn the_registrys_table_over_the_flags_is_said_once_per_model_at_registration() {
    let flags = Names {
        table: None,
        tool: None,
        reasoning: Some("qwen3".to_string()),
    };
    let known = ModelCard::new("stepfun-ai/Step-3.5-Flash");
    let registry = WorkerRegistry::new();
    let said = |card: &ModelCard, url: &str, flags: &Names, registry: &WorkerRegistry| {
        registry_reads_over_the_flags(card, url, flags, registry)
    };

    // The worker is named through the mask: a credential in its address
    // is in no message (the helper masks, so no caller can forget).
    let first = said(&known, "grpc://user:secret@a:1", &flags, &registry)
        .expect("the model's first worker says so");
    assert!(
        first.contains("'stepfun-ai/Step-3.5-Flash'")
            && first.contains("'qwen3_tagged'")
            && first.contains("--reasoning-parser 'qwen3', set alone")
            && first.contains("the table 'qwen3'")
            && first.contains("***@a:1")
            && !first.contains("secret"),
        "{first}"
    );
    registry
        .register(Arc::new(
            BasicWorkerBuilder::new("grpc://a:1")
                .model(known.clone())
                .build(),
        ))
        .expect("register");
    assert_eq!(
        said(&known, "grpc://b:1", &flags, &registry),
        None,
        "the model's second worker"
    );

    let fresh = WorkerRegistry::new();
    let mut labeled = known.clone();
    labeled.reasoning_parser = Some("qwen3".to_string());
    assert_eq!(
        said(&labeled, "grpc://a:1", &flags, &fresh),
        None,
        "a worker whose labels select a reader"
    );
    assert_eq!(
        said(
            &ModelCard::new("acme/ministral-3-14b-instruct-w4a16"),
            "grpc://a:1",
            &flags,
            &fresh
        ),
        None,
        "a model the registry does not know"
    );
    assert_eq!(
        said(
            &ModelCard::new("Qwen/Qwen3-8B"),
            "grpc://a:1",
            &flags,
            &fresh
        ),
        None,
        "the registry's own table"
    );
    // A tool-call name puts the flags before the registry: nothing is set aside.
    let tool_named = Names {
        table: None,
        tool: Some("mistral_v13".to_string()),
        reasoning: None,
    };
    assert_eq!(
        said(&known, "grpc://a:1", &tool_named, &fresh),
        None,
        "flags that read first"
    );
    // ... and the table the registration publishes is the flags', not the registry's; for a
    // reasoning name alone, the registry's.
    assert_eq!(
        symphony_table_of(&known, ConnectionMode::Grpc, &tool_named, &[]),
        Some("mistral_v13")
    );
    assert_eq!(
        symphony_table_of(&known, ConnectionMode::Grpc, &flags, &[]),
        Some("qwen3")
    );
    // A worker reasoning selector takes precedence over the fleet setting.
    let mut labeled = known.clone();
    labeled.reasoning_parser = Some("olmo3".to_string());
    assert!(said(&labeled, "grpc://a:1", &flags, &fresh).is_none());
    assert_eq!(
        said(&known, "grpc://a:1", &Names::default(), &fresh),
        None,
        "no flags"
    );
}

/// The registration of the first gRPC worker of a model that only a
/// `--model-alias` gives a table says which alias gives which table, and a second message
/// names every other alias of the model that names another table. The model's next worker, a
/// parser flag, a parser label, an HTTP worker, a model none of whose aliases the registry
/// knows say nothing.
#[test]
fn the_alias_that_gives_a_models_table_is_said_once_per_model_at_registration() {
    use crate::routers::grpc::regular::symphony::read_by_alias;

    let by_alias = read_by_alias([
        ("said-alias/Qwen3-8B", "house-said-01"),
        ("said-alias/Llama-4-Scout-17B-16E-Instruct", "house-said-01"),
        ("said-alias/a-house-name", "house-said-01"),
        ("said-only/Qwen3-8B", "house-said-02"),
        ("said-alias/another-house-name", "house-said-03"),
    ]);
    let two = ModelCard::new("house-said-01");
    let none = Names::default();
    let registry = WorkerRegistry::new();
    let grpc = ConnectionMode::Grpc;
    let said = |card: &ModelCard, mode, flags: &Names| {
        read_by_an_alias(card, mode, flags, &by_alias, &registry)
    };

    let (read, set_aside) = said(&two, grpc, &none).expect("the model's first worker says so");
    assert!(
        read.contains("table 'llama4' reads model 'house-said-01'")
            && read.contains("--model-alias 'said-alias/Llama-4-Scout-17B-16E-Instruct'"),
        "{read}"
    );
    let set_aside = set_aside.expect("two aliases, two tables");
    assert!(
        set_aside.contains("model 'house-said-01'")
            && set_aside.contains("gives it 'llama4'")
            && set_aside.contains("'said-alias/Qwen3-8B' names 'qwen3'")
            && !set_aside.contains("a-house-name"),
        "{set_aside}"
    );
    let one = ModelCard::new("house-said-02");
    let (read, set_aside) = said(&one, grpc, &none).expect("one alias");
    assert!(
        read.contains("table 'qwen3' reads model 'house-said-02'"),
        "{read}"
    );
    assert_eq!(set_aside, None);

    let flag = Names {
        table: None,
        tool: Some("mistral_v13".to_string()),
        reasoning: None,
    };
    let mut labeled = two.clone();
    labeled.tool_parser = Some("mistral_v13".to_string());
    let unlisted = ModelCard::new("house-said-03");
    let http = ConnectionMode::Http;
    assert_eq!(said(&two, grpc, &flag), None);
    assert_eq!(said(&labeled, grpc, &none), None);
    assert_eq!(said(&two, http, &none), None);
    assert_eq!(said(&unlisted, grpc, &none), None);

    registry
        .register(Arc::new(
            BasicWorkerBuilder::new("grpc://said:1")
                .model(two.clone())
                .build(),
        ))
        .expect("register");
    assert_eq!(said(&two, grpc, &none), None, "the model's second worker");
}

fn make_app_context() -> Arc<AppContext> {
    app_context_with(
        RouterConfig::builder()
            .worker_startup_timeout_secs(1)
            .build_unchecked(),
    )
}

fn app_context_with(router_config: RouterConfig) -> Arc<AppContext> {
    app_context_for_tests(router_config, Arc::new(WorkerRegistry::new()))
}

/// A registration context for a disaggregated worker at a loopback URL.
fn worker_context(
    worker_type: WorkerType,
    bootstrap_port: Option<u16>,
    registration_mode: WorkerRegistrationMode,
) -> WorkflowContext<WorkerWorkflowData> {
    worker_context_on(
        worker_type,
        bootstrap_port,
        registration_mode,
        RuntimeType::Unspecified,
        None,
    )
}

/// A registration context for a disaggregated worker of `runtime` on
/// `kv_connector`, at a loopback URL.
fn worker_context_on(
    worker_type: WorkerType,
    bootstrap_port: Option<u16>,
    registration_mode: WorkerRegistrationMode,
    runtime: RuntimeType,
    kv_connector: Option<&str>,
) -> WorkflowContext<WorkerWorkflowData> {
    use openai_protocol::worker::WorkerModels;
    use wfaas::WorkflowInstanceId;

    use crate::workflow::steps::create_worker_workflow_data;

    let mut spec = WorkerSpec::new("http://127.0.0.1:18000");
    spec.models = WorkerModels::Single(Box::new(ModelCard::new("m")));
    spec.worker_type = worker_type;
    spec.bootstrap_port = bootstrap_port;
    spec.runtime_type = runtime;
    spec.kv_connector = kv_connector.map(str::to_string);
    let mut data = create_worker_workflow_data(
        spec,
        registration_mode,
        make_app_context(),
        WorkerJobAsker::Api,
    );
    data.worker_kind = Some(WorkerKind::Local);
    data.connection_mode = Some(ConnectionMode::Http);
    data.http_client_handle = Some(Arc::new(http_client()));
    WorkflowContext::new(WorkflowInstanceId::new(), data)
}

/// The probe's count once it lands: the probe runs off the path, within
/// its own timeout.
async fn wait_for_probe_count(handle: &metrics_exporter_prometheus::PrometheusHandle) -> String {
    let deadline = tokio::time::Instant::now() + Duration::from_secs(5);
    loop {
        let rendered = handle.render();
        if let Some(line) = rendered
            .lines()
            .find(|line| line.starts_with("smg_pd_rendezvous_failures_total{"))
        {
            return line.to_string();
        }
        assert!(
            tokio::time::Instant::now() < deadline,
            "the failed probe is counted within its timeout:\n{rendered}"
        );
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
}

/// This step builds a prefill worker with the bootstrap port and host its
/// spec carries and probes nothing: the port is probed once the worker is
/// registered (the register step), so a workflow that fails between the
/// two is not reported as a registered worker with a dead port.
#[tokio::test]
async fn a_prefill_workers_bootstrap_port_is_probed_once_the_worker_is_registered() {
    use crate::workflow::steps::RegisterWorkersStep;

    let closed = RefusedAddress::reserve();
    let closed_port = closed.port();
    let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
    let handle = recorder.handle();
    let _guard = metrics::set_default_local_recorder(&recorder);

    let mut ctx = worker_context(
        WorkerType::Prefill,
        Some(closed_port),
        WorkerRegistrationMode::Upsert,
    );
    assert_eq!(
        CreateLocalWorkerStep.execute(&mut ctx).await.unwrap(),
        StepResult::Success
    );
    let worker = Arc::clone(&ctx.data.actual_workers.as_ref().unwrap()[0]);
    assert_eq!(worker.bootstrap_port(), Some(closed_port));
    assert_eq!(worker.bootstrap_host(), "127.0.0.1");
    // Built, not registered: nothing is probed yet.
    tokio::time::sleep(Duration::from_millis(200)).await;
    assert!(
        !handle.render().contains("smg_pd_rendezvous_failures_total"),
        "{}",
        handle.render()
    );

    assert_eq!(
        RegisterWorkersStep.execute(&mut ctx).await.unwrap(),
        StepResult::Success
    );
    let counted = wait_for_probe_count(&handle).await;
    assert!(
        counted.contains(r#"leg="prefill""#)
            && counted.contains(r#"phase="probe""#)
            && counted.ends_with(" 1"),
        "{counted}"
    );
}

/// A worker whose registration the register step refuses never joined the
/// registry, so its port is not probed and no probe failure is counted
/// for it; a decode worker without a bootstrap port is not probed either,
/// since no partner is handed a port for it.
#[tokio::test]
async fn a_worker_the_registry_refuses_or_a_decode_worker_without_a_bootstrap_port_is_not_probed() {
    use crate::workflow::steps::RegisterWorkersStep;

    let closed = RefusedAddress::reserve();
    let closed_port = closed.port();
    let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
    let handle = recorder.handle();
    let _guard = metrics::set_default_local_recorder(&recorder);

    // The replacement of a worker the registry no longer holds is refused.
    let refused = WorkerRegistrationMode::ReplaceById {
        worker_id: "worker-gone".to_string(),
        expected_revision: 0,
    };
    let mut ctx = worker_context(WorkerType::Prefill, Some(closed_port), refused);
    assert_eq!(
        CreateLocalWorkerStep.execute(&mut ctx).await.unwrap(),
        StepResult::Success
    );
    assert!(RegisterWorkersStep.execute(&mut ctx).await.is_err());

    let mut ctx = worker_context(WorkerType::Decode, None, WorkerRegistrationMode::Upsert);
    assert_eq!(
        CreateLocalWorkerStep.execute(&mut ctx).await.unwrap(),
        StepResult::Success
    );
    assert_eq!(
        RegisterWorkersStep.execute(&mut ctx).await.unwrap(),
        StepResult::Success
    );

    tokio::time::sleep(Duration::from_millis(200)).await;
    assert!(
        !handle.render().contains("smg_pd_rendezvous_failures_total"),
        "{}",
        handle.render()
    );
}

/// Whether something on this host answers on the default bootstrap port:
/// the tests of a worker registered without a port cannot tell a probe that
/// found a listener there from one that never ran, so they stand down.
fn something_listens_on_the_default_bootstrap_port() -> bool {
    use std::net::{SocketAddr, TcpStream};

    let address = SocketAddr::from(([127, 0, 0, 1], DEFAULT_BOOTSTRAP_PORT));
    TcpStream::connect_timeout(&address, Duration::from_millis(500)).is_ok()
}

/// A prefill worker registered without a bootstrap port (a `POST /workers`
/// without the field, a discovered pod without the annotation) is handed
/// the default port on the request path, so the default port is what is
/// probed for it: with nothing listening there, the failed probe is
/// counted once the worker is registered, like a registered port's.
#[tokio::test]
async fn a_prefill_worker_registered_without_a_bootstrap_port_is_probed_on_the_default_port() {
    use crate::workflow::steps::RegisterWorkersStep;

    if something_listens_on_the_default_bootstrap_port() {
        return;
    }
    let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
    let handle = recorder.handle();
    let _guard = metrics::set_default_local_recorder(&recorder);

    let mut ctx = worker_context(WorkerType::Prefill, None, WorkerRegistrationMode::Upsert);
    assert_eq!(
        CreateLocalWorkerStep.execute(&mut ctx).await.unwrap(),
        StepResult::Success
    );
    let worker = Arc::clone(&ctx.data.actual_workers.as_ref().unwrap()[0]);
    assert_eq!(
        worker.bootstrap_port(),
        None,
        "the spec keeps what was registered"
    );
    assert_eq!(
        RegisterWorkersStep.execute(&mut ctx).await.unwrap(),
        StepResult::Success
    );
    let counted = wait_for_probe_count(&handle).await;
    assert!(
        counted.contains(r#"leg="prefill""#)
            && counted.contains(r#"phase="probe""#)
            && counted.ends_with(" 1"),
        "{counted}"
    );
}

/// A prefill worker on a KV store registered with the bootstrap port the
/// rendezvous recipe carries: no partner is ever handed it, so nothing is
/// probed and no probe failure is counted once the worker is registered.
#[tokio::test]
async fn a_store_prefill_workers_registered_bootstrap_port_is_not_probed() {
    use crate::workflow::steps::RegisterWorkersStep;

    let closed = RefusedAddress::reserve();
    let closed_port = closed.port();
    let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
    let handle = recorder.handle();
    let _guard = metrics::set_default_local_recorder(&recorder);

    let mut ctx = worker_context_on(
        WorkerType::Prefill,
        Some(closed_port),
        WorkerRegistrationMode::Upsert,
        RuntimeType::Vllm,
        Some("MooncakeStoreConnector"),
    );
    assert_eq!(
        CreateLocalWorkerStep.execute(&mut ctx).await.unwrap(),
        StepResult::Success
    );
    let worker = Arc::clone(&ctx.data.actual_workers.as_ref().unwrap()[0]);
    assert_eq!(
        worker.bootstrap_port(),
        Some(closed_port),
        "the spec keeps what was registered"
    );
    assert_eq!(
        worker.metadata().spec.kv_connector.as_deref(),
        Some("MooncakeStoreConnector")
    );
    assert_eq!(
        RegisterWorkersStep.execute(&mut ctx).await.unwrap(),
        StepResult::Success
    );
    // A probe of the closed loopback port is refused and counted at once;
    // wait longer than that before reading nothing.
    tokio::time::sleep(Duration::from_millis(500)).await;
    let rendered = handle.render();
    assert!(
        !rendered.contains("smg_pd_rendezvous_failures_total"),
        "{rendered}"
    );
}

/// The text the registration of a worker that reports `labels` fails
/// with.
async fn failure_of_a_worker_reporting(labels: &[(&str, &str)]) -> String {
    use wfaas::WorkflowInstanceId;

    use crate::workflow::steps::{create_worker_workflow_data, local::test_support::labels_of};

    let spec = WorkerSpec::new("http://worker:8000");
    let mut data = create_worker_workflow_data(
        spec,
        WorkerRegistrationMode::Upsert,
        make_app_context(),
        WorkerJobAsker::Api,
    );
    data.worker_kind = Some(WorkerKind::Local);
    data.connection_mode = Some(ConnectionMode::Http);
    data.http_client_handle = Some(Arc::new(http_client()));
    data.discovered_labels = labels_of(labels);
    let mut ctx = WorkflowContext::new(WorkflowInstanceId::new(), data);
    CreateLocalWorkerStep.execute(&mut ctx).await.unwrap();
    CheckLocalWorkerStep
        .execute(&mut ctx)
        .await
        .expect_err("the registration fails")
        .to_string()
}

/// A model id the worker itself reports is refused like one a request
/// carries: the registration fails with the door's sentence, which does
/// not repeat the id.
#[tokio::test]
async fn a_reported_model_id_with_a_control_character_fails_the_registration() {
    assert_eq!(
        failure_of_a_worker_reporting(&[("served_model_name", "m\nINJECTED")]).await,
        "Step failed: create_worker - models[].id must not contain control characters"
    );
}

/// A tool parser name the worker reports is refused the same way.
#[tokio::test]
async fn a_reported_tool_parser_with_a_control_character_fails_the_registration() {
    assert_eq!(
        failure_of_a_worker_reporting(&[
            ("served_model_name", "m"),
            ("tool_parser", "p\nINJECTED"),
        ])
        .await,
        "Step failed: create_worker - models[].tool_parser must not contain control characters"
    );
}

/// A reasoning parser name the worker reports is refused the same way.
#[tokio::test]
async fn a_reported_reasoning_parser_with_a_control_character_fails_the_registration() {
    assert_eq!(
        failure_of_a_worker_reporting(&[
            ("served_model_name", "m"),
            ("reasoning_parser", "p\nINJECTED"),
        ])
        .await,
        "Step failed: create_worker - models[].reasoning_parser must not contain control characters"
    );
}

/// The check refuses a replacement behind its build. The build wrote no
/// series, so each series of the worker that serves the address reads as
/// it stood: healthy, and on HTTP/2.
#[tokio::test]
async fn a_replacement_the_check_refuses_leaves_the_live_workers_series_as_they_stood() {
    let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
    let handle = recorder.handle();
    let _guard = metrics::set_default_local_recorder(&recorder);
    let url = "http://refused-by-the-check:8000";
    let series = || {
        let label = format!("worker=\"{url}\"");
        let mut lines: Vec<String> = handle
            .render()
            .lines()
            .filter(|line| line.contains(&label))
            .map(str::to_owned)
            .collect();
        lines.sort_unstable();
        lines
    };

    let app_context = make_app_context();
    let live: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new(url)
            .status(WorkerStatus::Ready)
            .http2(true)
            .build(),
    );
    app_context
        .worker_registry
        .register(live)
        .expect("a fresh URL registers");
    let stood = series();
    for gauge in ["smg_worker_health", "smg_worker_http2"] {
        assert!(
            stood.contains(&format!("{gauge}{{worker=\"{url}\"}} 1")),
            "{stood:?}"
        );
    }

    let mut data = create_worker_workflow_data(
        WorkerSpec::new(url),
        WorkerRegistrationMode::Upsert,
        app_context,
        WorkerJobAsker::Api,
    );
    data.worker_kind = Some(WorkerKind::Local);
    data.connection_mode = Some(ConnectionMode::Http);
    data.http_client_handle = Some(Arc::new(http_client()));
    data.discovered_labels =
        labels_of(&[("served_model_name", "m"), ("tool_parser", "p\nINJECTED")]);
    let mut ctx = WorkflowContext::new(WorkflowInstanceId::new(), data);
    CreateLocalWorkerStep.execute(&mut ctx).await.unwrap();
    CheckLocalWorkerStep
        .execute(&mut ctx)
        .await
        .expect_err("the check refuses the parser name");
    assert_eq!(series(), stood);
}

fn zmq_worker(url: &str, handshake_override: Option<&str>) -> Arc<dyn Worker> {
    let mut spec = WorkerSpec::new(url);
    spec.connection_mode = ConnectionMode::Zmq;
    spec.zmq_handshake_address = handshake_override.map(str::to_string);
    Arc::new(BasicWorkerBuilder::from_spec(spec).build())
}

#[test]
fn zmq_handshake_collision_is_rejected_at_registration() {
    // Two ipc paths hashing to the same derived port would leave the second
    // worker's handshake bind failing forever with a bare transport error.
    let registry = WorkerRegistry::new();
    let first = "ipc:///tmp/smg-zmq/a.ipc";
    let handshake = zmq_handshake_address(first, None).expect("derived handshake address");
    registry.register(zmq_worker(first, None)).unwrap();

    // Same derived address reached through an explicit override.
    let err = validate_zmq_handshake_address(
        &registry,
        "ipc:///tmp/smg-zmq/b.ipc",
        Some(&handshake),
        ConnectionMode::Zmq,
    )
    .expect_err("a colliding handshake address must be rejected");
    assert!(err.contains(&handshake), "message was: {err}");
    assert!(err.contains(first), "message was: {err}");

    // A distinct path derives a distinct address; re-registering the same
    // URL (update path) is not a collision with itself.
    validate_zmq_handshake_address(
        &registry,
        "ipc:///tmp/smg-zmq/b.ipc",
        None,
        ConnectionMode::Zmq,
    )
    .expect("a distinct ipc path must be accepted");
    validate_zmq_handshake_address(&registry, first, None, ConnectionMode::Zmq)
        .expect("re-registering the same worker URL must be accepted");
    validate_zmq_handshake_address(&registry, "grpc://worker:8080", None, ConnectionMode::Grpc)
        .expect("non-ZMQ workers are not affected");
}

#[test]
fn malformed_zmq_handshake_address_is_rejected_at_registration() {
    // A handshake address that can never bind must fail here, with the
    // reason named — not silently register a worker whose every connect
    // attempt dies on a bare transport error.
    let registry = WorkerRegistry::new();

    // The engine dials a TCP handshake, so an ipc:// override is unusable.
    let err = validate_zmq_handshake_address(
        &registry,
        "ipc:///tmp/smg-zmq/a.ipc",
        Some("ipc:///tmp/smg-zmq/handshake.sock"),
        ConnectionMode::Zmq,
    )
    .expect_err("a non-tcp:// handshake override must be rejected");
    assert!(err.contains("tcp://"), "message was: {err}");
    assert!(
        err.contains("ipc:///tmp/smg-zmq/handshake.sock"),
        "message was: {err}"
    );

    // A ZMQ worker whose base URL is not an ipc:// path derives nothing.
    let err =
        validate_zmq_handshake_address(&registry, "http://worker:8080", None, ConnectionMode::Zmq)
            .expect_err("a non-ipc:// ZMQ base URL must be rejected");
    assert!(err.contains("ipc://"), "message was: {err}");

    // A well-formed tcp:// override on an ipc:// base is the supported form.
    validate_zmq_handshake_address(
        &registry,
        "ipc:///tmp/smg-zmq/a.ipc",
        Some("tcp://127.0.0.1:30500"),
        ConnectionMode::Zmq,
    )
    .expect("a tcp:// override must be accepted");

    // A peer that reached the registry with an unusable address is skipped,
    // not inherited: it cannot claim a handshake address to collide with.
    registry
        .register(zmq_worker("http://peer:8080", None))
        .expect("registering the malformed peer");
    validate_zmq_handshake_address(
        &registry,
        "ipc:///tmp/smg-zmq/a.ipc",
        None,
        ConnectionMode::Zmq,
    )
    .expect("an unusable peer address must not block a valid registration");
}

#[test]
fn parser_override_labels_flow_into_card() {
    let spec = WorkerSpec::new("http://worker:8080");
    let labels = HashMap::from([
        ("tool_parser".to_string(), "json".to_string()),
        ("reasoning_parser".to_string(), "mistral".to_string()),
        ("model_type".to_string(), "llama".to_string()),
    ]);

    let card = build_model_card("m", &spec, &labels, &HashMap::new());
    assert_eq!(card.tool_parser.as_deref(), Some("json"));
    assert_eq!(card.reasoning_parser.as_deref(), Some("mistral"));

    // Empty label values are treated as unset.
    let labels = HashMap::from([("tool_parser".to_string(), String::new())]);
    let card = build_model_card("m", &spec, &labels, &HashMap::new());
    assert_eq!(card.tool_parser, None);
}

#[test]
fn explicit_card_parser_wins_over_labels() {
    // A user-provided WorkerSpec card keeps its parser fields; labels
    // only fill gaps (same precedence as tokenizer_path).
    let mut spec = WorkerSpec::new("http://worker:8080");
    spec.models = openai_protocol::worker::WorkerModels::Single(Box::new(
        ModelCard::new("m").with_tool_parser("steptml"),
    ));
    let labels = HashMap::from([
        ("tool_parser".to_string(), "json".to_string()),
        ("reasoning_parser".to_string(), "mistral".to_string()),
    ]);

    let card = build_model_card("m", &spec, &labels, &HashMap::new());
    assert_eq!(card.tool_parser.as_deref(), Some("steptml"));
    // The explicit card left reasoning unset — the label fills it.
    assert_eq!(card.reasoning_parser.as_deref(), Some("mistral"));
}

/// An engine's own reasoning parser rides in its own label
/// (`engine_reasoning_parser`), not in `reasoning_parser`, the per-model
/// parser override registration validates against the gateway's registry:
/// the engine's parser names are the engine's (`openai_gptoss`, `kimi_k2`),
/// which the gateway may not have, and a shared name must not outrank the
/// configured `--reasoning-parser`. Such a worker registers, its card
/// carries no override, and its grammar start reads as advertised.
#[test]
fn an_engines_advertised_reasoning_parser_is_not_a_parser_override() {
    use openai_protocol::worker::GrammarStart;
    use smg_grpc_client::engine_labels::ServerInfo;

    let spec = WorkerSpec::new("grpc://engine:50051");
    for name in ["openai_gptoss", "kimi_k2", "qwen3", "glm45"] {
        let info = ServerInfo::Vllm(Box::new(
            smg_grpc_client::vllm_proto::GetServerInfoResponse {
                engine_reasoning_parser: name.to_string(),
                constrained_decoding_start: "after_reasoning".to_string(),
                ..Default::default()
            },
        ));
        let labels = info.to_labels();
        assert_eq!(
            labels.get("engine_reasoning_parser").map(String::as_str),
            Some(name)
        );
        let card = build_model_card("m", &spec, &labels, &HashMap::new());
        assert_eq!(
            card.reasoning_parser, None,
            "{name}: no override from the engine's fact"
        );
        assert_eq!(card.tool_parser, None);
        validate_parser_overrides(&card, "grpc://engine:50051")
            .unwrap_or_else(|e| panic!("{name}: the worker must register: {e}"));
        assert_eq!(
            GrammarStart::from_label(labels.get(GrammarStart::LABEL).map(String::as_str)),
            GrammarStart::AfterReasoning,
            "{name}: the grammar start reads as advertised"
        );
    }
}

#[test]
fn worker_overrides_accept_a_symphony_table_for_both_channels() {
    let mut card = ModelCard::new("served-name");
    card.tool_parser = Some("ling".to_string());
    card.reasoning_parser = Some("ling".to_string());
    assert!(validate_parser_overrides(&card, "grpc://w:1").is_ok());

    card.tool_parser = Some("kimi_k3".to_string());
    card.reasoning_parser = Some("kimi_k3".to_string());
    assert!(validate_parser_overrides(&card, "grpc://w:1").is_ok());
}

#[test]
fn unknown_parser_override_fails_validation() {
    // No overrides → nothing to validate.
    let card = ModelCard::new("m");
    assert!(validate_parser_overrides(&card, "http://w:1").is_ok());

    // Known tool parser passes; unknown names fail loudly.
    let card = ModelCard::new("m").with_tool_parser("json");
    assert!(validate_parser_overrides(&card, "http://w:1").is_ok());

    for name in ["passthrough", "qwen_xml", "glm45"] {
        for card in [
            ModelCard::new("m").with_tool_parser(name),
            ModelCard::new("m").with_reasoning_parser(name),
        ] {
            let refusal = validate_parser_overrides(&card, "grpc://w:1").unwrap_err();
            assert!(refusal.contains(name), "{refusal}");
        }
    }

    // The refusal names the worker through the mask: a credential in its
    // address is in no refusal (the helper masks, so no caller can forget).
    let card = ModelCard::new("m").with_tool_parser("definitely-not-a-parser");
    let err = validate_parser_overrides(&card, "http://user:secret@w:1")
        .expect_err("unknown tool parser must fail registration");
    assert!(err.contains("definitely-not-a-parser"), "{err}");
    assert!(
        err.contains("http://***@w:1") && !err.contains("secret"),
        "{err}"
    );

    let card = ModelCard::new("m").with_reasoning_parser("definitely-not-a-parser");
    let err = validate_parser_overrides(&card, "http://user:secret@w:1")
        .expect_err("unknown reasoning parser must fail registration");
    assert!(err.contains("definitely-not-a-parser"), "{err}");
    assert!(
        err.contains("http://***@w:1") && !err.contains("secret"),
        "{err}"
    );
}

#[tokio::test]
async fn tokenspeed_discovery_bounds_each_rank_by_its_local_window() {
    use smg_grpc_client::{engine_labels::ServerInfo, tokenspeed_proto};
    use smg_worker::workflow::dp_info_from_labels;

    let host = app_context_with(RouterConfig::default());
    for (size, total, expected) in [(1, 1024, 1024), (16, 1024, 64), (16, 1031, 64)] {
        for window_key in ["max_num_seqs", "max_running_requests"] {
            let info = ServerInfo::TokenSpeed(Box::new(tokenspeed_proto::GetServerInfoResponse {
                server_args: Some(prost_types::Struct {
                    fields: [("dp_size", size), (window_key, total)]
                        .into_iter()
                        .map(|(key, value)| {
                            (
                                key.to_string(),
                                prost_types::Value {
                                    kind: Some(prost_types::value::Kind::NumberValue(value as f64)),
                                },
                            )
                        })
                        .collect(),
                }),
                ..Default::default()
            }));
            let labels = info.to_labels();
            for (overrides, window) in [
                (HashMap::new(), expected),
                (labels_of(&[("max_running_requests", "32")]), 32),
            ] {
                let mut spec = WorkerSpec::new("grpc://w:30000");
                spec.labels = overrides;
                let mut data = create_worker_workflow_data(
                    spec,
                    WorkerRegistrationMode::Upsert,
                    Arc::clone(&host),
                    WorkerJobAsker::Api,
                );
                data.worker_kind = Some(WorkerKind::Local);
                data.connection_mode = Some(ConnectionMode::Grpc);
                data.dp_info = dp_info_from_labels(&labels).unwrap();
                data.discovered_labels = labels.clone();
                let mut ctx = WorkflowContext::new(WorkflowInstanceId::new(), data);

                assert_eq!(
                    CreateLocalWorkerStep.execute(&mut ctx).await.unwrap(),
                    StepResult::Success
                );
                let workers = ctx.data.actual_workers.unwrap();
                assert_eq!(workers.len(), size as usize);
                for worker in workers {
                    assert_eq!(worker.max_running_requests(), Some(window));
                    if window == expected {
                        let window = usize::from(window);
                        assert!(worker.try_admit_pd(window, window));
                        assert!(!worker.try_admit_pd(1, window));
                    }
                }
            }
        }
    }
}

/// A DeepSeek-V4.1 card by its architecture, then by its model type, under `id`.
fn deepseek_v4_1_cards(id: &str) -> [ModelCard; 2] {
    [
        ModelCard::new(id).with_architectures(vec!["DeepseekV41ForCausalLM".to_string()]),
        ModelCard::new(id).with_hf_model_type("deepseek_v41"),
    ]
}

/// A flag that names `tool`, and no reasoning parser.
fn tool_flag(tool: &str) -> Names {
    Names {
        table: None,
        tool: Some(tool.to_string()),
        reasoning: None,
    }
}

/// A worker at `url` that serves `card` over `connection_mode`.
fn worker_of(url: &str, card: &ModelCard, connection_mode: ConnectionMode) -> Arc<dyn Worker> {
    Arc::new(
        BasicWorkerBuilder::new(url)
            .model(card.clone())
            .connection_mode(connection_mode)
            .build(),
    )
}

/// The warnings owed to a newly registered gRPC worker of `card` under `flags`.
fn plain_table_warnings(card: &ModelCard, flags: &Names) -> Vec<String> {
    plain_text_warnings(
        None,
        worker_of("grpc://b:1", card, ConnectionMode::Grpc).as_ref(),
        flags,
        &[],
        &mut HashSet::new(),
    )
}

/// `card` with a tool-parser label naming the DeepSeek-V4.1 table.
fn labeled(card: &ModelCard) -> ModelCard {
    let mut labeled = card.clone();
    labeled.tool_parser = Some("deepseek_v4.1".to_string());
    labeled
}

/// A DeepSeek-V4.1 card marks no table, so it reads with the table its name and the flags pick.
#[test]
fn a_deepseek_v4_1_card_reads_with_the_table_its_name_and_the_flags_pick() {
    let table =
        |card: &ModelCard, flags: &Names| symphony_table_of(card, ConnectionMode::Grpc, flags, &[]);
    for (unlisted, listed) in deepseek_v4_1_cards("served")
        .into_iter()
        .zip(deepseek_v4_1_cards("deepseek-ai/DeepSeek-V4.1-Flash"))
    {
        assert_eq!(table(&unlisted, &Names::default()), Some("plain"));
        assert_eq!(table(&listed, &Names::default()), Some("deepseek_v4.1"));
        assert_eq!(table(&unlisted, &tool_flag("qwen3")), Some("qwen3"));
        assert_eq!(table(&listed, &tool_flag("qwen3")), Some("qwen3"));
    }
}

/// A gRPC or ZMQ worker of a DeepSeek-V4.1 card under a name the gateway reads with the plain
/// table, unlisted or listed so, with no parser name, is warned about by name, of the calls a
/// tool_choice does not force, and told which labels to set; an HTTP worker is not.
#[test]
fn a_deepseek_v4_1_card_read_as_plain_text_is_warned_about_at_registration() {
    let cards = ["my-model", "microsoft/Phi-4-mini-instruct"]
        .into_iter()
        .flat_map(deepseek_v4_1_cards);
    for card in cards {
        for connection_mode in [ConnectionMode::Grpc, ConnectionMode::Zmq] {
            let worker = worker_of("grpc://b:1", &card, connection_mode);
            let messages = plain_text_warnings(
                None,
                worker.as_ref(),
                &Names::default(),
                &[],
                &mut HashSet::new(),
            );
            assert!(
                matches!(messages.as_slice(), [message] if message
                    .contains(&format!("'{}'", card.id))
                    && message.contains("under a name the gateway reads with the plain table")
                    && message.contains("the tool calls no tool_choice forces")
                    && message.contains("labels to 'deepseek_v4.1'")),
                "{connection_mode:?}: {messages:?}"
            );
        }
        let worker = worker_of("http://b:1", &card, ConnectionMode::Http);
        assert!(plain_text_warnings(
            None,
            worker.as_ref(),
            &Names::default(),
            &[],
            &mut HashSet::new()
        )
        .is_empty());
    }
}

/// A replacement warns of each model whose card it builds owes the warning and whose card on the
/// replaced worker did not: a refresh that first brings the DeepSeek-V4.1 card, one that clears
/// the worker's own label, and a mesh peer's that changes or adds a model.
#[test]
fn a_replacement_warns_of_each_model_whose_card_first_owes_the_warning() {
    let [a, _] = deepseek_v4_1_cards("a");
    let [b, _] = deepseek_v4_1_cards("b");
    let provisional = ModelCard::new("a");
    // The replaced worker's cards, the new worker's cards, and the models warned about.
    let rows: [(&[&ModelCard], &[&ModelCard], &[&str]); 8] = [
        (&[&provisional], &[&a], &["a"]),
        (&[&a], &[&a], &[]),
        (&[&labeled(&a)], &[&a], &["a"]),
        (&[&a], &[&labeled(&a)], &[]),
        (&[&a], &[&b], &["b"]),
        (&[&provisional], &[&a, &b], &["a", "b"]),
        (&[&a], &[&a, &b], &["b"]),
        (&[&a, &b], &[&b, &a], &[]),
    ];
    let worker = |cards: &[&ModelCard]| -> Arc<dyn Worker> {
        Arc::new(
            BasicWorkerBuilder::new("grpc://b:1")
                .models(cards.iter().map(|&card| card.clone()).collect::<Vec<_>>())
                .connection_mode(ConnectionMode::Grpc)
                .build(),
        )
    };
    for (row, (old, new, warned)) in rows.into_iter().enumerate() {
        let warnings = plain_text_warnings(
            Some(worker(old).as_ref()),
            worker(new).as_ref(),
            &Names::default(),
            &[],
            &mut HashSet::new(),
        );
        let named = |model: &&str| {
            let said = format!("model '{model}' is");
            warnings
                .iter()
                .filter(|message| message.starts_with(&said))
                .count()
                == 1
        };
        assert!(
            warnings.len() == warned.len() && warned.iter().all(named),
            "row {row}: {warnings:?}"
        );
    }
}

/// A DeepSeek-V4.1 card under a name the gateway lists reads with its own table, unwarned.
#[test]
fn a_deepseek_v4_1_card_under_a_listed_name_is_not_warned_about() {
    for card in deepseek_v4_1_cards("deepseek-ai/DeepSeek-V4.1-Flash") {
        assert!(plain_table_warnings(&card, &Names::default()).is_empty());
    }
}

/// A DeepSeek-V4.1 card under an unlisted name is warned about unless a parser name set for it,
/// by its label or the flag, names a table, the plain table included: a name no table answers
/// to, which an import may carry unchecked, names none.
#[test]
fn a_deepseek_v4_1_card_is_warned_about_by_the_parser_names_set_for_it() {
    // The label's name, the flag's name, and whether the card is warned about.
    let rows = [
        (None, None, true),
        (Some("deepseek_v41"), None, true),
        (Some("deepseek_v4.1"), None, false),
        (Some("plain"), None, false),
        (None, Some("deepseek_v4.1"), false),
        (None, Some("plain"), false),
    ];
    for card in deepseek_v4_1_cards("my-model") {
        for (row, (label, flag, warned)) in rows.into_iter().enumerate() {
            let mut card = card.clone();
            card.tool_parser = label.map(str::to_string);
            let flags = flag.map_or_else(Names::default, tool_flag);
            let warnings = plain_table_warnings(&card, &flags);
            assert_eq!(
                warnings.len(),
                usize::from(warned),
                "row {row}: {warnings:?}"
            );
        }
    }
}

/// The warning offers no gateway flag: behind a label naming no table, a flag naming the
/// DeepSeek-V4.1 table still leaves a name the registry lists as plain read with that table.
#[test]
fn a_warning_offers_no_gateway_flag_that_a_label_can_leave_unread() {
    let [mut card, _] = deepseek_v4_1_cards("microsoft/Phi-4-mini-instruct");
    card.tool_parser = Some("deepseek_v41".to_string());
    let warnings = plain_table_warnings(&card, &tool_flag(Table::DeepSeekV4_1.name()));
    assert_eq!(warnings.len(), 1, "{warnings:?}");
    assert!(
        !warnings[0].contains("--tool-call-parser"),
        "{}",
        warnings[0]
    );
}

/// One job warns of each model once: a second worker of a model it warned of adds nothing, a
/// worker of another model its own warning.
#[test]
fn one_job_warns_of_each_model_once() {
    let [a, _] = deepseek_v4_1_cards("a");
    let [b, _] = deepseek_v4_1_cards("b");
    let mut warned = HashSet::new();
    let counts = [&a, &a, &b].map(|card| {
        let worker = worker_of("grpc://b:1", card, ConnectionMode::Grpc);
        plain_text_warnings(None, worker.as_ref(), &Names::default(), &[], &mut warned).len()
    });
    assert_eq!(counts, [1, 0, 1]);
}

/// A card of another family read as plain text is not warned about.
#[test]
fn a_card_of_another_family_read_as_plain_text_is_not_warned_about() {
    for card in [
        ModelCard::new("my-model").with_architectures(vec!["DeepseekV4ForCausalLM".to_string()]),
        ModelCard::new("my-model").with_hf_model_type("deepseek_v4"),
        ModelCard::new("my-model"),
    ] {
        assert_eq!(
            symphony_table_of(&card, ConnectionMode::Grpc, &Names::default(), &[]),
            Some("plain")
        );
        assert!(plain_table_warnings(&card, &Names::default()).is_empty());
    }
}

/// A DeepSeek-V4.1 worker whose own labels name no parser is warned about at registration, also
/// beside a worker of its model that carries the labels and may leave or drop them later.
#[tokio::test]
async fn a_worker_is_warned_about_by_its_own_labels_beside_a_labeled_worker_of_its_model() {
    use openai_protocol::worker::WorkerModels;

    use crate::observability::logging::test_support::every_line;
    let logs = every_line();
    let [v4_1, _] = deepseek_v4_1_cards("my-model");
    let host = make_app_context();
    host.worker_registry
        .register(worker_of(
            "grpc://a:1",
            &labeled(&v4_1),
            ConnectionMode::Grpc,
        ))
        .expect("register");
    let mut spec = WorkerSpec::new("grpc://127.0.0.1:18001");
    spec.models = WorkerModels::Single(Box::new(v4_1));
    let mut data = create_worker_workflow_data(
        spec,
        WorkerRegistrationMode::Upsert,
        host,
        WorkerJobAsker::Api,
    );
    data.worker_kind = Some(WorkerKind::Local);
    data.connection_mode = Some(ConnectionMode::Grpc);
    let mut ctx = WorkflowContext::new(WorkflowInstanceId::new(), data);
    assert_eq!(
        CreateLocalWorkerStep.execute(&mut ctx).await.unwrap(),
        StepResult::Success
    );
    assert_eq!(
        CheckLocalWorkerStep.execute(&mut ctx).await.unwrap(),
        StepResult::Success
    );
    assert!(logs.contain("is a DeepSeek-V4.1 checkpoint"));
}

/// A mesh peer's import is warned about by the walk at the start, on its registration and on its
/// replacement, also with tokenizer autoload off.
#[tokio::test]
async fn a_deepseek_v4_1_worker_imported_from_a_mesh_peer_is_warned_about() {
    use smg_worker::registry::RemoteWorkerState;

    use crate::{
        app_context::AppContext,
        observability::logging::test_support::{every_line, EveryLine},
        workflow::worker_events::spawn_worker_event_reactions,
    };
    /// Imports a gRPC worker at `url` serving a DeepSeek-V4.1 card of `model`, as a peer's
    /// `version` of it.
    fn import(host: &AppContext, url: &str, model: &str, version: u64) {
        let [v4_1, _] = deepseek_v4_1_cards(model);
        let worker = worker_of(url, &v4_1, ConnectionMode::Grpc);
        host.worker_registry
            .on_remote_worker_state(&RemoteWorkerState {
                worker_id: format!("peer-{url}"),
                model_id: model.to_string(),
                url: url.to_string(),
                health: true,
                version,
                spec: serde_json::to_vec(&worker.metadata().spec).expect("the worker's spec"),
            });
    }
    async fn warned_of(logs: &EveryLine, model: &str) {
        let said = format!("model '{model}' is a DeepSeek-V4.1 checkpoint");
        tokio::time::timeout(Duration::from_secs(5), async {
            while !logs.contain(&said) {
                tokio::task::yield_now().await;
            }
        })
        .await
        .unwrap_or_else(|_| panic!("no warning for {model}"));
    }
    let logs = every_line();
    for tokenizer_autoload_off in [true, false] {
        let model = |name: &str| format!("{name}-{tokenizer_autoload_off}");
        let host = app_context_with(
            RouterConfig::builder()
                .disable_tokenizer_autoload(tokenizer_autoload_off)
                .build_unchecked(),
        );
        import(&host, "grpc://early:1", &model("early"), 1);
        spawn_worker_event_reactions(&host);
        warned_of(&logs, &model("early")).await;
        import(&host, "grpc://peer:1", &model("joined"), 1);
        warned_of(&logs, &model("joined")).await;
        import(&host, "grpc://peer:1", &model("moved"), 2);
        warned_of(&logs, &model("moved")).await;
    }
}
