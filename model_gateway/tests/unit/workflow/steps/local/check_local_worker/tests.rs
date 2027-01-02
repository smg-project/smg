use std::{collections::HashMap, time::Duration};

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

fn zmq_worker_context(host: Arc<AppContext>) -> WorkflowContext<WorkerWorkflowData> {
    let path = "/tmp/worker-check-step.ipc";
    let mut spec = WorkerSpec::new(path);
    spec.labels.insert("model_id".into(), "m".into());
    let mut data = create_worker_workflow_data(
        spec,
        WorkerRegistrationMode::Upsert,
        host,
        WorkerJobAsker::Api,
    );
    data.worker_kind = Some(WorkerKind::Local);
    data.connection_mode = Some(ConnectionMode::Zmq);
    WorkflowContext::new(WorkflowInstanceId::new(), data)
}

#[tokio::test]
async fn tokenspeed_checks_child_idle_timeout_before_registration() {
    const CASE: &str = "SMG_TEST_CHILD_IDLE_REGISTRATION";
    const TIMEOUT: &str = "SMG_TOKENSPEED_CHILD_IDLE_TIMEOUT_SECS";
    if let Ok(case) = std::env::var(CASE) {
        let host = make_app_context();
        let mut ctx = zmq_worker_context(Arc::clone(&host));
        ctx.data.detected_runtime_type = Some("tokenspeed".into());
        CreateLocalWorkerStep.execute(&mut ctx).await.unwrap();
        let result = CheckLocalWorkerStep.execute(&mut ctx).await;
        match case.as_str() {
            "unset" => {
                assert_eq!(result.unwrap(), StepResult::Success);
                assert_eq!(cache_session_config(), Ok(None));
            }
            "3" => {
                assert_eq!(result.unwrap(), StepResult::Success);
                assert_eq!(cache_session_config(), Ok(Some(Duration::from_secs(3))));
            }
            _ => {
                let error = result.unwrap_err();
                assert!(error.to_string().contains(TIMEOUT), "{error}");
                assert!(host.worker_registry.is_empty());

                for runtime in [RuntimeType::Vllm, RuntimeType::Sglang] {
                    let mut other = zmq_worker_context(Arc::clone(&host));
                    other.data.detected_runtime_type = Some(runtime.to_string());
                    CreateLocalWorkerStep.execute(&mut other).await.unwrap();
                    assert_eq!(
                        CheckLocalWorkerStep.execute(&mut other).await.unwrap(),
                        StepResult::Success,
                        "{runtime}"
                    );
                }
            }
        }
        return;
    }

    let thread = std::thread::current();
    for case in ["unset", "3", "0", "bad"] {
        let mut command = std::process::Command::new(std::env::current_exe().unwrap());
        command
            .args(["--exact", thread.name().unwrap(), "--nocapture"])
            .env(CASE, case)
            .env("SMG_TOKENSPEED_SESSION_CACHE", "demote")
            .env_remove("SMG_TOKENSPEED_SESSION_ID_HEADER")
            .env_remove("SMG_TOKENSPEED_PARENT_SESSION_ID_HEADER")
            .env_remove(TIMEOUT);
        if case != "unset" {
            command.env(TIMEOUT, case);
        }
        let output = command.output().unwrap();
        let stdout = String::from_utf8_lossy(&output.stdout);
        assert!(
            output.status.success() && stdout.contains("test result: ok. 1 passed;"),
            "{case}: {stdout}\n{}",
            String::from_utf8_lossy(&output.stderr)
        );
    }
}

#[tokio::test]
async fn the_check_uses_the_created_workers_handshake_address() {
    let host = make_app_context();
    let mut ctx = zmq_worker_context(Arc::clone(&host));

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
    let mut labeled = known.clone();
    labeled.tool_parser = Some("kimi_k2".to_string());
    assert_eq!(table(&labeled, ConnectionMode::Zmq), Some("kimi_k2"));
}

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

    let own = Names {
        table: None,
        tool: Some("gpt_oss".to_string()),
        reasoning: None,
    };
    assert_eq!(said(&marked, grpc, &own, &registry), None);
    let mut own_label = marked.clone();
    own_label.tool_parser = Some("gpt_oss".to_string());
    assert_eq!(said(&own_label, grpc, &none, &registry), None);

    let mut unmarked = ModelCard::new("stepfun-ai/Step-3.5-Flash");
    unmarked.tool_parser = Some("plain".to_string());
    assert_eq!(said(&unmarked, grpc, &flags, &registry), None);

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

    let registry = WorkerRegistry::new();
    assert_eq!(said(&unmarked, &flags, &registry), None);
    registry
        .register(Arc::new(
            BasicWorkerBuilder::new("grpc://a:1")
                .model(unmarked.clone())
                .build(),
        ))
        .expect("register");
    let first_mark = said(&marked, &flags, &registry).expect("the first mark is said");
    assert!(
        first_mark.contains("the gateway's --tool-call-parser 'json'")
            && first_mark.contains("a registered worker's tool_parser 'plain'"),
        "{first_mark}"
    );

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
    assert_eq!(
        symphony_table_of(&known, ConnectionMode::Grpc, &tool_named, &[]),
        Some("mistral_v13")
    );
    assert_eq!(
        symphony_table_of(&known, ConnectionMode::Grpc, &flags, &[]),
        Some("qwen3")
    );
    let mut labeled = known.clone();
    labeled.reasoning_parser = Some("olmo3".to_string());
    assert!(said(&labeled, "grpc://a:1", &flags, &fresh).is_none());
    assert_eq!(
        said(&known, "grpc://a:1", &Names::default(), &fresh),
        None,
        "no flags"
    );
}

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

#[tokio::test]
async fn a_worker_the_registry_refuses_or_a_decode_worker_without_a_bootstrap_port_is_not_probed() {
    use crate::workflow::steps::RegisterWorkersStep;

    let closed = RefusedAddress::reserve();
    let closed_port = closed.port();
    let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
    let handle = recorder.handle();
    let _guard = metrics::set_default_local_recorder(&recorder);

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

fn something_listens_on_the_default_bootstrap_port() -> bool {
    use std::net::{SocketAddr, TcpStream};

    let address = SocketAddr::from(([127, 0, 0, 1], DEFAULT_BOOTSTRAP_PORT));
    TcpStream::connect_timeout(&address, Duration::from_millis(500)).is_ok()
}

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

#[tokio::test]
async fn a_reported_model_id_with_a_control_character_fails_the_registration() {
    assert_eq!(
        failure_of_a_worker_reporting(&[("served_model_name", "m\nINJECTED")]).await,
        "Step failed: create_worker - models[].id must not contain control characters"
    );
}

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
    let registry = WorkerRegistry::new();
    let first = "ipc:///tmp/smg-zmq/a.ipc";
    let handshake = zmq_handshake_address(first, None).expect("derived handshake address");
    registry.register(zmq_worker(first, None)).unwrap();

    let err = validate_zmq_handshake_address(
        &registry,
        "ipc:///tmp/smg-zmq/b.ipc",
        Some(&handshake),
        ConnectionMode::Zmq,
    )
    .expect_err("a colliding handshake address must be rejected");
    assert!(err.contains(&handshake), "message was: {err}");
    assert!(err.contains(first), "message was: {err}");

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

    let err =
        validate_zmq_handshake_address(&registry, "http://worker:8080", None, ConnectionMode::Zmq)
            .expect_err("a non-ipc:// ZMQ base URL must be rejected");
    assert!(err.contains("ipc://"), "message was: {err}");

    validate_zmq_handshake_address(
        &registry,
        "ipc:///tmp/smg-zmq/a.ipc",
        Some("tcp://127.0.0.1:30500"),
        ConnectionMode::Zmq,
    )
    .expect("a tcp:// override must be accepted");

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

    let labels = HashMap::from([("tool_parser".to_string(), String::new())]);
    let card = build_model_card("m", &spec, &labels, &HashMap::new());
    assert_eq!(card.tool_parser, None);
}

#[test]
fn explicit_card_parser_wins_over_labels() {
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
    assert_eq!(card.reasoning_parser.as_deref(), Some("mistral"));
}

/// An engine's own reasoning parser rides in `engine_reasoning_parser`, not `reasoning_parser`: the
/// engine's names may not exist in the gateway, and a shared name must not outrank
/// `--reasoning-parser`.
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
    let card = ModelCard::new("m");
    assert!(validate_parser_overrides(&card, "http://w:1").is_ok());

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
