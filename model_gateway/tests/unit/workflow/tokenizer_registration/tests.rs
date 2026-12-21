use std::sync::atomic::{AtomicUsize, Ordering};

use openai_protocol::{
    model_card::ModelCard,
    worker::{RuntimeType, WorkerType},
};
use smg_grpc_client::{
    common_proto as common,
    tokenspeed_proto::{
        self as ts,
        token_speed_scheduler_server::{TokenSpeedScheduler, TokenSpeedSchedulerServer},
    },
};
use smg_worker::{
    registry::{RemoteWorkerState, WorkerOrigin},
    test_support::no_health_check,
};
use tokio::sync::{mpsc, Notify};
use tonic::{Request, Response, Status};
use wfaas::WorkflowInstanceId;

use super::*;
use crate::{
    app_context::testing::app_context_for_tests,
    config::RouterConfig,
    observability::logging::test_support::{test_subscriber, TestSubscriber},
    routers::grpc::{
        backend_client::{BackendConnector, BasicWorkerBuilder},
        multimodal::HubEnv,
        test_engine::serve_on_loopback,
    },
};

#[test]
fn tokenizer_sources_prefer_ready_and_skip_unhealthy_workers() {
    use WorkerStatus::{Draining, Failed, NotReady, Pending, Ready};

    let registry = WorkerRegistry::new();
    for status in [Failed, Pending, Draining, NotReady, Ready] {
        let worker = BasicWorkerBuilder::new(format!("grpc://{status}:30000"))
            .model(ModelCard::new("m"))
            .connection_mode(ConnectionMode::Grpc)
            .status(status)
            .build();
        registry.register(Arc::new(worker)).unwrap();
    }
    let workers = tokenizer_workers(&registry, "m");
    let statuses: Vec<_> = workers.iter().map(|worker| worker.status()).collect();
    assert_eq!(statuses, [Ready, Pending]);
}

/// A bundle as a worker serves it: a zip archive of `files` and its
/// SHA-256.
fn bundle_of<const N: usize>(files: [(&str, String); N]) -> StreamBundle {
    use std::io::{Cursor, Write};

    use sha2::{Digest, Sha256};
    use zip::{write::SimpleFileOptions, ZipWriter};

    let mut archive = ZipWriter::new(Cursor::new(Vec::new()));
    for (name, data) in files {
        archive
            .start_file(name, SimpleFileOptions::default())
            .unwrap();
        archive.write_all(data.as_bytes()).unwrap();
    }
    let compressed_data = archive.finish().unwrap().into_inner();
    let sha256 = Sha256::digest(&compressed_data)
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect();
    StreamBundle::from_bytes(&compressed_data, sha256).unwrap()
}

#[test]
fn worker_tokenizer_bundle_preserves_configured_template() {
    let bundle = bundle_of([
        (
            "tokenizer.json",
            serde_json::json!({
                "version":"1.0", "truncation":null, "padding":null, "added_tokens":[],
                "normalizer":null, "pre_tokenizer":{"type":"Whitespace"},
                "post_processor":null, "decoder":null,
                "model":{"type":"BPE", "vocab":{"hello":0}, "merges":[]}
            })
            .to_string(),
        ),
        (
            "tokenizer_config.json",
            serde_json::json!({"chat_template":"worker_default"}).to_string(),
        ),
    ]);
    let dir = tempfile::tempdir().unwrap();
    let template = dir.path().join("override.jinja");
    std::fs::write(&template, "router_override").unwrap();
    let messages = [serde_json::json!({"role":"user", "content":"hello"})];
    let (default, _) = load_tokenizer_from_bundle(&bundle, None, false).unwrap();
    assert_eq!(
        default
            .apply_chat_template(&messages, Default::default())
            .unwrap(),
        "worker_default"
    );
    let (overridden, _) = load_tokenizer_from_bundle(&bundle, template.to_str(), false).unwrap();
    assert_eq!(
        overridden
            .apply_chat_template(&messages, Default::default())
            .unwrap(),
        "router_override"
    );
    let missing = dir.path().join("missing.jinja");
    assert!(
        load_tokenizer_from_bundle(&bundle, missing.to_str(), false).is_err(),
        "an invalid configured override must not silently use the worker default"
    );
}

#[test]
fn worker_bundle_with_an_unselected_template_keeps_plain_encoding() {
    let dir = test_support::tokenizer_dir();
    let bundle = bundle_of([
        (
            "tokenizer.json",
            std::fs::read_to_string(dir.path().join("tokenizer.json")).unwrap(),
        ),
        (
            "tokenizer_config.json",
            serde_json::json!({"chat_template":[{"name":"rag","template":"ignored"}]}).to_string(),
        ),
    ]);
    let (tokenizer, _) = load_tokenizer_from_bundle(&bundle, None, true).unwrap();
    let original =
        factory::create_tokenizer_with_chat_template(dir.path().to_str().unwrap(), None).unwrap();
    assert_eq!(
        tokenizer.encode("hello", false).unwrap().token_ids(),
        original.encode("hello", false).unwrap().token_ids(),
    );
    let error = tokenizer
        .apply_chat_template(
            &[serde_json::json!({"role":"user","content":"hello"})],
            Default::default(),
        )
        .unwrap_err();
    assert!(error
        .to_string()
        .contains("no supported chat_template entry"));
}

#[test]
fn test_tokenizer_config_request_serialization() {
    let config = TokenizerConfigRequest {
        id: "test-uuid-1234".to_string(),
        name: "test-model".to_string(),
        source: "meta-llama/Llama-2-7b-hf".to_string(),
        chat_template_path: None,
        cache_config: None,
        fail_on_duplicate: false,
        for_worker: false,
    };

    let json = serde_json::to_string(&config).unwrap();
    let parsed: TokenizerConfigRequest = serde_json::from_str(&json).unwrap();

    assert_eq!(parsed.id, "test-uuid-1234");
    assert_eq!(parsed.name, "test-model");
    assert_eq!(parsed.source, "meta-llama/Llama-2-7b-hf");
    assert!(parsed.chat_template_path.is_none());
    assert!(parsed.cache_config.is_none());
    assert!(!parsed.fail_on_duplicate);
}

#[test]
fn test_tokenizer_config_request_fail_on_duplicate_defaults_to_false() {
    // Test that fail_on_duplicate defaults to false when not specified in JSON
    let json = r#"{
            "id": "test-uuid",
            "name": "test-model",
            "source": "/path/to/tokenizer"
        }"#;
    let parsed: TokenizerConfigRequest = serde_json::from_str(json).unwrap();
    assert!(!parsed.fail_on_duplicate);
}

#[test]
fn test_tokenizer_config_request_fail_on_duplicate_true() {
    let config = TokenizerConfigRequest {
        id: "test-uuid-1234".to_string(),
        name: "test-model".to_string(),
        source: "meta-llama/Llama-2-7b-hf".to_string(),
        chat_template_path: None,
        cache_config: None,
        fail_on_duplicate: true,
        for_worker: false,
    };

    let json = serde_json::to_string(&config).unwrap();
    let parsed: TokenizerConfigRequest = serde_json::from_str(&json).unwrap();
    assert!(parsed.fail_on_duplicate);
}

#[test]
fn test_tokenizer_config_request_with_cache() {
    let config = TokenizerConfigRequest {
        id: "test-uuid-1234".to_string(),
        name: "test-model".to_string(),
        source: "meta-llama/Llama-2-7b-hf".to_string(),
        chat_template_path: None,
        cache_config: Some(TokenizerCacheConfig {
            enable_l0: true,
            l0_max_entries: 1000,
            l0_max_memory: 256 * 1024 * 1024,
            enable_l1: false,
            l1_max_memory: 0,
        }),
        fail_on_duplicate: false,
        for_worker: false,
    };

    let json = serde_json::to_string(&config).unwrap();
    let parsed: TokenizerConfigRequest = serde_json::from_str(&json).unwrap();

    assert!(parsed.cache_config.is_some());
    let cache = parsed.cache_config.unwrap();
    assert!(cache.enable_l0);
    assert_eq!(cache.l0_max_entries, 1000);
    assert!(!cache.enable_l1);
}

#[test]
fn test_workflow_creation() {
    let mut workflow = create_tokenizer_registration_workflow();
    assert_eq!(workflow.id.to_string(), "tokenizer_registration");
    // Validate the workflow DAG
    workflow
        .validate()
        .expect("Workflow validation should pass");
}

/// A worker registry serving `model`.
fn serving(model: &str) -> WorkerRegistry {
    let workers = WorkerRegistry::new();
    workers
        .register(Arc::new(
            BasicWorkerBuilder::new("grpc://worker:30000")
                .worker_type(WorkerType::Regular)
                .connection_mode(ConnectionMode::Grpc)
                .model(ModelCard::new(model))
                .health_config(no_health_check())
                .build(),
        ))
        .expect("register worker");
    workers
}

/// A failed load is recorded once per model and entry (the log line's
/// allowance), a different reason is a new entry, and the next load,
/// accepted or succeeding, clears the record.
#[test]
fn a_load_failure_is_recorded_once_per_entry_and_cleared_by_the_next_load() {
    let failures = TokenizerLoadFailures::new();
    let registry = TokenizerRegistry::new();
    let workers = serving("m");
    let error = "Workflow failed at step load_tokenizer: boom".to_string();
    assert_eq!(failures.get("m"), None);

    failures.load_started("m");
    assert_eq!(failures.get("m"), None);
    note_tokenizer_load_outcome(&failures, &registry, &workers, "m", &Err(error.clone()));
    assert_eq!(
        failures.get("m"),
        Some(TokenizerLoadFailure::Failed(error.clone()))
    );
    assert!(!failures.record("m", TokenizerLoadFailure::Failed(error.clone())));
    assert!(failures.record("m", TokenizerLoadFailure::NoSource));
    assert_eq!(failures.get("m"), Some(TokenizerLoadFailure::NoSource));
    assert_eq!(failures.get("other"), None);

    failures.load_started("m");
    assert_eq!(failures.get("m"), None, "a load accepted: pending again");
    note_tokenizer_load_outcome(
        &failures,
        &registry,
        &workers,
        "m",
        &Ok("m completed".to_string()),
    );
    assert_eq!(failures.get("m"), None);
    assert!(!failures.clear("m"));
}

/// While another load of the model is in flight, neither a registration
/// without a path nor an earlier load's failure is recorded: the last
/// load decides.
#[test]
fn a_failure_is_not_recorded_while_another_load_of_the_model_is_in_flight() {
    let failures = TokenizerLoadFailures::new();
    let registry = TokenizerRegistry::new();
    let workers = serving("m");

    failures.load_started("m");
    assert!(!failures.record("m", TokenizerLoadFailure::NoSource));
    assert_eq!(failures.get("m"), None);

    failures.load_started("m");
    note_tokenizer_load_outcome(
        &failures,
        &registry,
        &workers,
        "m",
        &Err("first".to_string()),
    );
    assert_eq!(failures.get("m"), None, "a load is still in flight");
    note_tokenizer_load_outcome(
        &failures,
        &registry,
        &workers,
        "m",
        &Err("second".to_string()),
    );
    assert_eq!(
        failures.get("m"),
        Some(TokenizerLoadFailure::Failed("second".to_string()))
    );
}

/// A load that ended without a count (none is taken outside the queue's
/// hand-over) leaves no state behind, and the model records as before.
#[test]
fn a_load_that_ended_without_a_count_leaves_nothing_behind() {
    let failures = TokenizerLoadFailures::new();
    assert!(failures.load_ended("m"));
    assert_eq!(failures.get("m"), None);
    assert!(failures.record("m", TokenizerLoadFailure::NoSource));
    assert_eq!(failures.get("m"), Some(TokenizerLoadFailure::NoSource));
    failures.load_started("m");
    assert_eq!(
        failures.get("m"),
        None,
        "pending while the load is in flight"
    );
    assert!(failures.load_ended("m"));
    assert_eq!(
        failures.get("m"),
        None,
        "the load that ended left no record"
    );
}

/// A failed load of a name no served model carries (the start-up load,
/// named by its source; an operator's registration of another name) is
/// nobody's request: nothing is recorded.
#[test]
fn a_failed_load_of_a_name_nobody_serves_is_not_recorded() {
    let failures = TokenizerLoadFailures::new();
    let registry = TokenizerRegistry::new();
    let workers = WorkerRegistry::new();
    failures.load_started("/models/x");
    note_tokenizer_load_outcome(
        &failures,
        &registry,
        &workers,
        "/models/x",
        &Err("boom".to_string()),
    );
    assert_eq!(failures.get("/models/x"), None);
}

/// A registration that fails for a model whose tokenizer the registry
/// holds (a duplicate) takes nothing away and is not recorded.
#[tokio::test]
async fn a_failed_duplicate_registration_of_a_registered_tokenizer_is_no_failure() {
    let failures = TokenizerLoadFailures::new();
    let registry = TokenizerRegistry::new();
    let workers = serving("m");
    registry
        .load("id", "m", "mock", || async {
            factory::create_tokenizer_with_chat_template("mock", None).map_err(|e| e.to_string())
        })
        .await
        .expect("the mock tokenizer loads");
    failures.load_started("m");
    note_tokenizer_load_outcome(
        &failures,
        &registry,
        &workers,
        "m",
        &Err("Tokenizer 'm' already exists (id: id)".to_string()),
    );
    assert_eq!(failures.get("m"), None);
}

/// A tokenizer removed while its model is served is recorded, once; one
/// of a name nobody serves is not.
#[test]
fn a_removed_tokenizer_is_recorded_only_for_a_served_model() {
    let failures = TokenizerLoadFailures::new();
    let workers = serving("m");
    note_tokenizer_removed(&failures, &workers, "m");
    assert_eq!(failures.get("m"), Some(TokenizerLoadFailure::Removed));
    assert!(!failures.record("m", TokenizerLoadFailure::Removed));
    note_tokenizer_removed(&failures, &workers, "other");
    assert_eq!(failures.get("other"), None);
}

/// The application context the step runs on, its worker registry given.
fn app_context(workers: WorkerRegistry) -> Arc<AppContext> {
    app_context_for_tests(
        RouterConfig::builder()
            .round_robin_policy()
            .build_unchecked(),
        Arc::new(workers),
    )
}

/// The registration step run for the tokenizer of `source` under `id`
/// and `name`.
async fn load(app_context: &Arc<AppContext>, id: &str, name: &str, source: &str, for_worker: bool) {
    let request = TokenizerConfigRequest {
        id: id.to_string(),
        name: name.to_string(),
        source: source.to_string(),
        chat_template_path: None,
        cache_config: None,
        fail_on_duplicate: false,
        for_worker,
    };
    let mut context = WorkflowContext::new(
        WorkflowInstanceId::new(),
        create_tokenizer_workflow_data(request, Arc::clone(app_context)),
    );
    let result = LoadTokenizerStep
        .execute(&mut context)
        .await
        .expect("the step runs");
    assert_eq!(result, StepResult::Success);
}

/// The record follows a worker's fresh load alone: the entry loaded
/// afresh for a worker is recorded, one the registry already held is
/// not, and a startup or operator load records nothing and stays
/// whether or not a worker serves its model.
#[tokio::test]
async fn the_record_follows_a_workers_fresh_load_alone() {
    let dir = test_support::tokenizer_dir();
    let source = dir.path().to_str().unwrap();
    let app_context = app_context(serving("m"));
    load(&app_context, "t1", "m", source, true).await;
    assert!(app_context.worker_loaded_tokenizers.contains("t1"));

    load(&app_context, "t2", "m", source, true).await;
    assert_eq!(
        app_context.tokenizer_registry.get_by_name("m").unwrap().id,
        "t1",
        "the entry the registry held stays"
    );
    assert!(!app_context.worker_loaded_tokenizers.contains("t2"));
    assert!(app_context.worker_loaded_tokenizers.contains("t1"));

    load(&app_context, "s1", "n", source, false).await;
    assert!(
        app_context.tokenizer_registry.get_by_name("n").is_some(),
        "a startup or operator entry stays for a model no worker serves"
    );
    assert!(!app_context.worker_loaded_tokenizers.contains("s1"));
}

/// A worker's load that publishes after the model's last worker left
/// (that removal's release found no entry to take) releases its entry
/// at once, record and all.
#[tokio::test]
async fn a_workers_load_that_publishes_after_its_last_worker_left_releases_the_entry() {
    let dir = test_support::tokenizer_dir();
    let app_context = app_context(WorkerRegistry::new());
    load(&app_context, "t1", "m", dir.path().to_str().unwrap(), true).await;
    assert!(app_context.tokenizer_registry.get_by_name("m").is_none());
    assert_eq!(app_context.tokenizer_registry.len(), 0);
    assert!(!app_context.worker_loaded_tokenizers.contains("t1"));
}

/// A failed job keeps the fetch error: it names the first failure, not
/// one for every worker tried.
#[tokio::test]
async fn a_failed_fetch_names_its_first_failure_alone() {
    let workers = WorkerRegistry::new();
    // The ready worker is tried first, though it registers second.
    for (url, status) in [
        ("grpc://127.0.0.1:9", WorkerStatus::Pending),
        ("grpc://127.0.0.1:11", WorkerStatus::Ready),
    ] {
        workers
            .register(Arc::new(
                BasicWorkerBuilder::new(url)
                    .worker_type(WorkerType::Regular)
                    .connection_mode(ConnectionMode::Grpc)
                    .model(ModelCard::new("m"))
                    .health_config(no_health_check())
                    .status(status)
                    .build(),
            ))
            .expect("register worker");
    }
    let error = fetch_tokenizer_from_worker(
        &app_context(workers),
        "t",
        "m",
        None,
        false,
        tokio::time::Instant::now() + LOAD_STEP_TIMEOUT,
    )
    .await
    .err()
    .expect("no worker serves a tokenizer");
    assert!(
        error.contains("from 2 ready or pending gRPC worker(s), first failure: "),
        "{error}"
    );
    assert!(error.contains("grpc://127.0.0.1:11 (runtime"), "{error}");
    assert!(!error.contains("grpc://127.0.0.1:9 (runtime"), "{error}");
}

/// A request for the tokenizer of `source` under `name`, nothing set
/// beside it.
fn request(name: &str, source: &std::path::Path) -> TokenizerConfigRequest {
    TokenizerConfigRequest {
        id: TokenizerRegistry::generate_id(),
        name: name.to_string(),
        source: source.to_str().unwrap().to_string(),
        chat_template_path: None,
        cache_config: None,
        fail_on_duplicate: false,
        for_worker: false,
    }
}

/// The registration step run for `request`; the entry it left.
async fn registered(
    app_context: &Arc<AppContext>,
    request: TokenizerConfigRequest,
) -> llm_tokenizer::registry::TokenizerEntry {
    let name = request.name.clone();
    let mut context = WorkflowContext::new(
        WorkflowInstanceId::new(),
        create_tokenizer_workflow_data(request, Arc::clone(app_context)),
    );
    let result = LoadTokenizerStep
        .execute(&mut context)
        .await
        .expect("the step runs");
    assert_eq!(result, StepResult::Success);
    app_context.tokenizer_registry.get_by_name(&name).unwrap()
}

/// What the tokenizer of `entry` renders of one user message, `hi`.
fn rendered(entry: &llm_tokenizer::registry::TokenizerEntry) -> String {
    use llm_tokenizer::chat_template::ChatTemplateParams;

    let messages = [serde_json::json!({"role": "user", "content": "hi"})];
    entry
        .tokenizer
        .apply_chat_template(&messages, ChatTemplateParams::default())
        .unwrap()
}

/// Two names over one tokenizer directory hold one tokenizer, each
/// under its own entry and id.
#[tokio::test]
async fn two_names_over_one_tokenizer_directory_hold_one_tokenizer() {
    let dir = test_support::tokenizer_dir();
    let app_context = app_context(WorkerRegistry::new());

    let first = registered(&app_context, request("first", dir.path())).await;
    let second = registered(&app_context, request("second", dir.path())).await;

    assert!(Arc::ptr_eq(&first.tokenizer, &second.tokenizer));
    assert_ne!(first.id, second.id);
    assert_eq!(app_context.tokenizer_registry.len(), 2);
}

/// A count of the factory's log lines written on this thread from here
/// on, with the subscriber that keeps the count running: a test runs on one
/// runtime thread, and a load that parsed on it would write them there.
fn factory_lines_on_this_thread() -> (Arc<AtomicUsize>, TestSubscriber) {
    use tracing_subscriber::layer::{Context, Layer};

    struct FactoryLines(Arc<AtomicUsize>);
    impl<S: tracing::Subscriber> Layer<S> for FactoryLines {
        fn on_event(&self, event: &tracing::Event<'_>, _: Context<'_, S>) {
            if event.metadata().target().starts_with("llm_tokenizer") {
                self.0.fetch_add(1, Ordering::SeqCst);
            }
        }
    }

    let lines = Arc::new(AtomicUsize::new(0));
    let on_this_thread = test_subscriber(FactoryLines(Arc::clone(&lines)));
    (lines, on_this_thread)
}

#[tokio::test]
async fn a_load_from_files_parses_off_the_runtime_thread() {
    let dir = test_support::tokenizer_dir();
    let source = dir.path().to_str().unwrap();
    let (lines, _on_this_thread) = factory_lines_on_this_thread();

    // The factory logs as it loads a directory: the zero below is a
    // count of something.
    factory::create_tokenizer_with_chat_template(source, None).unwrap();
    assert!(lines.swap(0, Ordering::SeqCst) > 0);

    load_from_source(source, None, None).await.unwrap();
    assert_eq!(lines.load(Ordering::SeqCst), 0);
}

#[tokio::test]
async fn a_load_from_a_workers_bundle_parses_off_the_runtime_thread() {
    let dir = test_support::tokenizer_dir();
    let tokenizer = std::fs::read_to_string(dir.path().join("tokenizer.json")).unwrap();
    let bundle = bundle_of([("tokenizer.json", tokenizer)]);
    let app_context = app_context(WorkerRegistry::new());
    let (lines, _on_this_thread) = factory_lines_on_this_thread();

    // As above: the factory logs as it loads an unpacked bundle.
    load_tokenizer_from_bundle(&bundle, None, false).unwrap();
    assert!(lines.swap(0, Ordering::SeqCst) > 0);

    install_bundle(&app_context, Arc::new(bundle), None)
        .await
        .unwrap();
    assert_eq!(lines.load(Ordering::SeqCst), 0);
}

/// The architecture decides what a load renders with: a DeepSeek V4.1
/// checkpoint that ships a chat template renders with its encoder, not
/// through the template.
#[tokio::test]
async fn a_deepseek_v41_checkpoint_with_a_chat_template_loads_with_its_encoder() {
    let dir = test_support::tokenizer_dir();
    std::fs::write(
        dir.path().join("config.json"),
        r#"{"architectures": ["DeepseekV41ForCausalLM"], "model_type": "deepseek_v41"}"#,
    )
    .unwrap();
    std::fs::write(
        dir.path().join("chat_template.jinja"),
        "{%- for m in messages -%}[{{ m.role }}]{{ m.content }}{%- endfor -%}",
    )
    .unwrap();
    let tokenizer = load_from_source(dir.path().to_str().unwrap(), None, None)
        .await
        .unwrap();
    let rendered = tokenizer
        .apply_chat_template(
            &[serde_json::json!({"role": "user", "content": "q"})],
            llm_tokenizer::chat_template::ChatTemplateParams {
                add_generation_prompt: true,
                ..Default::default()
            },
        )
        .unwrap();
    assert!(
        rendered.contains("Reasoning Effort: 75"),
        "the V4.1 encoder renders the prompt: {rendered}"
    );
}

/// A load that panics on the pool unwinds the step's task, as it did when
/// it ran there: it is not turned into a failed load the step retries.
#[tokio::test]
#[should_panic(expected = "the load panicked")]
async fn a_load_that_panics_on_the_pool_unwinds_its_step() {
    on_the_pool(|| panic!("the load panicked")).await;
}

/// A path that is not on this host fails in the factory's words, as it
/// did before: the hub is not asked for it.
#[tokio::test]
async fn a_path_that_is_not_there_fails_as_it_did_on_the_runtime() {
    let error = load_from_source("/no/such/tokenizer", None, None)
        .await
        .err()
        .expect("nothing stands at the path");
    assert_eq!(error.to_string(), "File not found: /no/such/tokenizer");
}

/// A download that never ends stops with its step: the engine drops the
/// step's future when the step times out, and the request the load
/// holds at the Hub is closed with it, so nothing goes on downloading
/// behind the step. No network: the Hub is a loopback listener that
/// takes the request and never answers.
#[tokio::test]
async fn a_download_that_never_ends_stops_with_its_step() {
    use tokio::io::AsyncReadExt;

    const REPO: &str = "cell/never-answers";
    let home = tempfile::tempdir().unwrap();
    let hub = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let endpoint = format!("http://{}", hub.local_addr().unwrap());
    let _env = HubEnv::set(home.path(), &endpoint).await;

    let app_context = app_context(WorkerRegistry::new());
    let mut context = WorkflowContext::new(
        WorkflowInstanceId::new(),
        create_tokenizer_workflow_data(
            request("never-answers", std::path::Path::new(REPO)),
            Arc::clone(&app_context),
        ),
    );
    let mut step = Box::pin(LoadTokenizerStep.execute(&mut context));

    // The step runs until the Hub holds the download's request. The
    // Hub's variables are process-wide, so a request of another test may
    // come first: it is let go.
    let request_for_repo = async {
        loop {
            let (mut socket, _) = hub.accept().await.unwrap();
            let mut head = [0; 1024];
            let read = socket.read(&mut head).await.unwrap_or(0);
            if String::from_utf8_lossy(&head[..read]).contains(REPO) {
                break socket;
            }
        }
    };
    let mut asked = tokio::select! {
        socket = request_for_repo => socket,
        ended = &mut step => panic!("the step ended before the Hub was asked: {ended:?}"),
    };

    // The step times out: the engine drops its future.
    drop(step);

    let mut rest = Vec::new();
    let closed = tokio::time::timeout(Duration::from_secs(5), asked.read_to_end(&mut rest)).await;
    assert!(
        closed.is_ok(),
        "the download holds its request at the Hub behind the step that timed out"
    );
}

/// Two spellings of one directory are two sources: each name holds its
/// own tokenizer.
#[tokio::test]
async fn two_spellings_of_one_directory_hold_two_tokenizers() {
    let dir = test_support::tokenizer_dir();
    let app_context = app_context(WorkerRegistry::new());

    let first = registered(&app_context, request("first", dir.path())).await;
    let second = registered(&app_context, request("second", &dir.path().join("."))).await;

    assert!(!Arc::ptr_eq(&first.tokenizer, &second.tokenizer));
}

/// Two names registered at once over one directory end with one
/// tokenizer: the second load waits for the first and takes its
/// tokenizer.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn two_names_loading_one_directory_at_once_hold_one_tokenizer() {
    for _ in 0..8 {
        let dir = test_support::tokenizer_dir();
        let app_context = app_context(WorkerRegistry::new());
        let loads = ["first", "second", "third"].map(|name| {
            let (app_context, request) = (app_context.clone(), request(name, dir.path()));
            #[expect(
                clippy::disallowed_methods,
                reason = "the test awaits the task it spawns"
            )]
            tokio::spawn(async move { registered(&app_context, request).await })
        });

        let mut entries = Vec::new();
        for load in loads {
            entries.push(load.await.unwrap());
        }
        assert!(entries
            .iter()
            .all(|entry| Arc::ptr_eq(&entry.tokenizer, &entries[0].tokenizer)));
    }
}

/// A tokenizer file rewritten between two loads is read anew: the later
/// name gets the new vocabulary, the earlier one keeps what it loaded.
#[tokio::test]
async fn a_tokenizer_file_rewritten_between_two_loads_is_read_anew() {
    let dir = test_support::tokenizer_dir();
    let app_context = app_context(WorkerRegistry::new());
    let first = registered(&app_context, request("first", dir.path())).await;

    let file = dir.path().join("tokenizer.json");
    let rewritten = std::fs::read_to_string(&file)
        .unwrap()
        .replace(r#""<unk>": 1}"#, r#""<unk>": 1, "world": 2}"#);
    std::fs::write(&file, rewritten).unwrap();
    let second = registered(&app_context, request("second", dir.path())).await;

    assert!(!Arc::ptr_eq(&first.tokenizer, &second.tokenizer));
    assert_eq!(first.tokenizer.token_to_id("world"), None);
    assert_eq!(second.tokenizer.token_to_id("world"), Some(2));
}

/// A load reads below the tokenizer's directory too: a file one
/// directory down rewritten between two loads is read anew, and the
/// names behind it share again.
#[tokio::test]
async fn a_file_one_directory_down_rewritten_between_two_loads_is_read_anew() {
    let dir = test_support::tokenizer_dir();
    let below = dir.path().join("below");
    std::fs::create_dir(&below).unwrap();
    std::fs::write(below.join("table"), "one").unwrap();
    let app_context = app_context(WorkerRegistry::new());
    let first = registered(&app_context, request("first", dir.path())).await;

    std::fs::write(below.join("table"), "two").unwrap();
    let second = registered(&app_context, request("second", dir.path())).await;
    let third = registered(&app_context, request("third", dir.path())).await;

    assert!(!Arc::ptr_eq(&first.tokenizer, &second.tokenizer));
    assert!(Arc::ptr_eq(&second.tokenizer, &third.tokenizer));
}

/// Two links to one tokenizer file, each beside a `tokenizer_config.json`
/// of its own, are two tokenizers: a load reads beside the path it is
/// pointed at, so each name renders the template of its own directory.
#[cfg(unix)]
#[tokio::test]
async fn two_links_to_one_tokenizer_file_each_render_the_template_beside_them() {
    use std::os::unix::fs::symlink;

    let shared = test_support::tokenizer_dir();
    let linked = |template: &str| {
        let dir = tempfile::tempdir().unwrap();
        symlink(
            shared.path().join("tokenizer.json"),
            dir.path().join("tokenizer.json"),
        )
        .unwrap();
        std::fs::write(
            dir.path().join("tokenizer_config.json"),
            serde_json::json!({ "chat_template": template }).to_string(),
        )
        .unwrap();
        dir
    };
    let formal = linked("formal: {{ messages[0]['content'] }}");
    let casual = linked("casual: {{ messages[0]['content'] }}");
    let app_context = app_context(WorkerRegistry::new());

    let first = formal.path().join("tokenizer.json");
    let first = registered(&app_context, request("first", &first)).await;
    let second = casual.path().join("tokenizer.json");
    let second = registered(&app_context, request("second", &second)).await;

    assert_eq!(rendered(&first), "formal: hi");
    assert_eq!(rendered(&second), "casual: hi");
}

/// A name removed leaves the tokenizer to the name that shares it, and
/// the tokenizer goes with its last name: nothing else keeps it.
#[tokio::test]
async fn a_name_removed_leaves_the_shared_tokenizer_to_the_other_name() {
    let dir = test_support::tokenizer_dir();
    let app_context = app_context(WorkerRegistry::new());
    let registry = &app_context.tokenizer_registry;
    registered(&app_context, request("first", dir.path())).await;
    registered(&app_context, request("second", dir.path())).await;

    drop(registry.remove("first"));
    let second = registry.get("second").unwrap();
    assert_eq!(second.token_to_id("hello"), Some(0));

    let tokenizer = Arc::downgrade(&second);
    drop(second);
    drop(registry.remove("second"));
    assert!(tokenizer.upgrade().is_none());

    // A name registered after the last holder went loads afresh.
    let third = registered(&app_context, request("third", dir.path())).await;
    assert_eq!(third.tokenizer.token_to_id("hello"), Some(0));
}

/// What a name sets beside the vocabulary stays its own: a chat
/// template file makes a tokenizer of its own for the names that hand
/// it in, and a cache wraps the shared tokenizer for its name alone.
#[tokio::test]
async fn a_names_chat_template_and_cache_stay_its_own() {
    let dir = test_support::tokenizer_dir();
    let templates = tempfile::tempdir().unwrap();
    let template = |name: &str, text: &str| {
        let path = templates.path().join(name);
        std::fs::write(&path, text).unwrap();
        Some(path.to_str().unwrap().to_string())
    };
    let formal = template("formal.jinja", "formal: {{ messages[0]['content'] }}");
    let casual = template("casual.jinja", "casual: {{ messages[0]['content'] }}");
    let app_context = app_context(WorkerRegistry::new());
    let with = |name: &str, chat_template_path: &Option<String>| TokenizerConfigRequest {
        chat_template_path: chat_template_path.clone(),
        ..request(name, dir.path())
    };

    let plain = registered(&app_context, with("plain", &None)).await;
    let first = registered(&app_context, with("first", &formal)).await;
    let second = registered(&app_context, with("second", &casual)).await;
    let third = registered(&app_context, with("third", &formal)).await;

    assert_eq!(rendered(&first), "formal: hi");
    assert_eq!(rendered(&second), "casual: hi");
    assert_eq!(rendered(&third), "formal: hi");
    assert!(Arc::ptr_eq(&first.tokenizer, &third.tokenizer));
    assert!(!Arc::ptr_eq(&first.tokenizer, &second.tokenizer));
    assert!(!Arc::ptr_eq(&first.tokenizer, &plain.tokenizer));

    // A name with a cache holds its own wrapper around the tokenizer
    // the plain name holds.
    let cached = TokenizerConfigRequest {
        cache_config: Some(TokenizerCacheConfig {
            enable_l0: true,
            l0_max_entries: 16,
            l0_max_memory: 1 << 20,
            enable_l1: false,
            l1_max_memory: 0,
        }),
        ..request("cached", dir.path())
    };
    let cached = registered(&app_context, cached).await;
    let wrapper = cached
        .tokenizer
        .as_any()
        .downcast_ref::<CachedTokenizer>()
        .expect("the name asked for a cache");
    assert!(Arc::ptr_eq(wrapper.inner(), &plain.tokenizer));
    assert!(plain
        .tokenizer
        .as_any()
        .downcast_ref::<CachedTokenizer>()
        .is_none());
}

/// A local load that fails on its chat template falls through to the
/// workers, as every other local failure does, where the gateway runs
/// without remote code.
#[tokio::test]
async fn a_template_that_cannot_be_loaded_falls_through_to_the_workers() {
    let dir = test_support::tokenizer_dir();
    std::fs::write(dir.path().join("chat_template.jinja"), [0xff_u8, 0xfe]).unwrap();
    let app_context = app_context(WorkerRegistry::new());
    let mut context = WorkflowContext::new(
        WorkflowInstanceId::new(),
        create_tokenizer_workflow_data(request("unreadable", dir.path()), Arc::clone(&app_context)),
    );

    let error = LoadTokenizerStep
        .execute(&mut context)
        .await
        .expect_err("no worker serves a tokenizer")
        .to_string();

    assert!(error.contains("and remotely from worker"), "{error}");
}

/// A model with no chat template answers the error it answered before the
/// Python renderer, where the gateway runs without remote code.
#[tokio::test]
async fn a_model_with_no_template_answers_its_error_without_remote_code() {
    use llm_tokenizer::chat_template::ChatTemplateParams;

    let dir = test_support::tokenizer_dir();
    let app_context = app_context(WorkerRegistry::new());
    let entry = registered(&app_context, request("templateless", dir.path())).await;

    let messages = [serde_json::json!({"role": "user", "content": "hi"})];
    let error = entry
        .tokenizer
        .apply_chat_template(&messages, ChatTemplateParams::default())
        .unwrap_err();

    assert_eq!(
        error.to_string(),
        "The model has no chat template. One must be configured for the model; \
         a request cannot supply it."
    );
}

/// A worker bundle with no chat template answers the error it answered
/// before the Python renderer where the gateway runs without remote code;
/// with remote code it names the modules a bundle does not carry.
#[test]
fn a_templateless_worker_bundle_answers_its_error_without_remote_code() {
    use llm_tokenizer::chat_template::ChatTemplateParams;

    let dir = test_support::tokenizer_dir();
    let bundle = bundle_of([(
        "tokenizer.json",
        std::fs::read_to_string(dir.path().join("tokenizer.json")).unwrap(),
    )]);
    let messages = [serde_json::json!({"role": "user", "content": "hi"})];
    let answer = |trust_remote_code| {
        let (tokenizer, _) = load_tokenizer_from_bundle(&bundle, None, trust_remote_code).unwrap();
        tokenizer
            .apply_chat_template(&messages, ChatTemplateParams::default())
            .unwrap_err()
            .to_string()
    };

    assert_eq!(
        answer(false),
        "The model has no chat template. One must be configured for the model; \
         a request cannot supply it."
    );
    assert!(
        answer(true).contains("worker tokenizer bundles do not carry Python modules"),
        "{}",
        answer(true)
    );
}

/// A load of a gateway started without remote code and one of a gateway that
/// does not trust the source read different files: one directory loaded by
/// both holds two tokenizers.
#[tokio::test]
async fn a_released_load_and_an_untrusted_load_of_one_directory_hold_two_tokenizers() {
    let dir = test_support::tokenizer_dir();
    let source = dir.path().to_str().unwrap();

    let released = load_from_source(source, None, None).await.unwrap();
    let untrusted = load_from_source(source, None, Some(false)).await.unwrap();

    assert!(!Arc::ptr_eq(&released, &untrusted));
}

fn tiktoken_bundle_beside_a_broken_template() -> StreamBundle {
    bundle_of([
        ("tiktoken.model", "YQ== 0\nYg== 1\n".to_owned()),
        ("tokenizer_config.json", "{}".to_owned()),
        ("chat_template.json", "{ not json".to_owned()),
    ])
}

/// A worker bundle of a tiktoken model beside a template file that does not
/// load registers where the gateway runs without remote code, as before the
/// Python renderer; with remote code the load fails on it.
#[test]
fn a_tiktoken_bundle_beside_a_template_that_does_not_load_registers_without_remote_code() {
    let bundle = tiktoken_bundle_beside_a_broken_template();

    let released = load_tokenizer_from_bundle(&bundle, None, false);

    assert!(released.is_ok(), "{:?}", released.err());
    assert!(load_tokenizer_from_bundle(&bundle, None, true).is_err());
}

fn bundle_rendering(built_in: &str) -> Arc<StreamBundle> {
    let dir = test_support::tokenizer_dir();
    Arc::new(bundle_of([
        (
            "tokenizer.json",
            std::fs::read_to_string(dir.path().join("tokenizer.json")).unwrap(),
        ),
        (
            "tokenizer_config.json",
            serde_json::json!({ "chat_template": built_in }).to_string(),
        ),
    ]))
}

fn encoding_only_bundle() -> Arc<StreamBundle> {
    let dir = test_support::tokenizer_dir();
    Arc::new(bundle_of([(
        "tokenizer.json",
        std::fs::read_to_string(dir.path().join("tokenizer.json")).unwrap(),
    )]))
}

fn template(dir: &tempfile::TempDir, name: &str) -> String {
    let path = dir.path().join(format!("{name}.jinja"));
    std::fs::write(&path, name).unwrap();
    path.to_str().unwrap().to_owned()
}

async fn supplier(
    bundle: Option<Arc<StreamBundle>>,
    chat_template: Option<&str>,
) -> (Arc<dyn Worker>, Arc<AtomicUsize>) {
    let calls = Arc::new(AtomicUsize::new(0));
    let (addr, _server) = spawn_tokenizer_engine(Arc::clone(&calls), bundle, None).await;
    let mut card = ModelCard::new("m");
    if let Some(path) = chat_template {
        card = card.with_chat_template(path);
    }
    let worker = BasicWorkerBuilder::new(format!("grpc://{addr}"))
        .worker_type(WorkerType::Regular)
        .connection_mode(ConnectionMode::Grpc)
        .runtime_type(RuntimeType::TokenSpeed)
        .model(card)
        .health_config(no_health_check())
        .status(WorkerStatus::Ready)
        .build();
    (Arc::new(worker), calls)
}

fn worker_job(chat_template: Option<&str>) -> TokenizerConfigRequest {
    TokenizerConfigRequest {
        chat_template_path: chat_template.map(str::to_owned),
        for_worker: true,
        ..request("m", std::path::Path::new("/no/such/source"))
    }
}

async fn failed(app_context: &Arc<AppContext>, request: TokenizerConfigRequest) -> String {
    let mut context = WorkflowContext::new(
        WorkflowInstanceId::new(),
        create_tokenizer_workflow_data(request, Arc::clone(app_context)),
    );
    let ended = LoadTokenizerStep.execute(&mut context).await;
    ended.expect_err("the load fails").to_string()
}

#[tokio::test]
async fn a_workers_load_installs_a_peers_bundle_behind_a_template_only_the_selected_worker_names() {
    let only_selected = "/no/such/selected.jinja";
    let (selected, selected_calls) =
        supplier(Some(bundle_rendering("selected")), Some(only_selected)).await;
    let (peer, peer_calls) = supplier(Some(bundle_rendering("peer")), None).await;
    let workers = WorkerRegistry::new();
    workers.register(selected).unwrap();
    workers.register(peer).unwrap();

    let entry = registered(&app_context(workers), worker_job(Some(only_selected))).await;

    assert_eq!(rendered(&entry), "peer");
    assert_eq!(selected_calls.load(Ordering::SeqCst), 1);
    assert_eq!(peer_calls.load(Ordering::SeqCst), 1);
}

#[tokio::test]
async fn a_workers_load_installs_each_suppliers_bundle_with_its_own_template() {
    let dir = tempfile::tempdir().unwrap();
    let jobs = template(&dir, "jobs");
    for serving in ["template_a", "template_b"] {
        let workers = WorkerRegistry::new();
        for own in ["template_a", "template_b"] {
            let bundle = (own == serving).then(|| bundle_rendering("built_in"));
            let (worker, _) = supplier(bundle, Some(&template(&dir, own))).await;
            workers.register(worker).unwrap();
        }

        let entry = registered(&app_context(workers), worker_job(Some(&jobs))).await;

        assert_eq!(rendered(&entry), serving);
    }
}

#[tokio::test]
async fn a_workers_load_rejects_a_bundle_whose_suppliers_own_template_does_not_load() {
    let dir = tempfile::tempdir().unwrap();
    let (only, calls) = supplier(
        Some(bundle_rendering("built_in")),
        Some("/no/such/own.jinja"),
    )
    .await;
    let workers = WorkerRegistry::new();
    workers.register(only).unwrap();
    let app_context = app_context(workers);

    let error = failed(&app_context, worker_job(Some(&template(&dir, "jobs")))).await;

    assert!(
        error.contains("Failed to read chat template file"),
        "{error}"
    );
    assert!(error.contains("/no/such/own.jinja"), "{error}");
    assert_eq!(calls.load(Ordering::SeqCst), 1);
    assert!(app_context.tokenizer_registry.get_by_name("m").is_none());
}

#[tokio::test]
async fn a_bundle_is_installed_with_its_suppliers_template_by_the_suppliers_origin() {
    let dir = tempfile::tempdir().unwrap();
    let on_the_owners_node = "/no/such/owners.jinja";
    let (local, local_calls) =
        supplier(Some(bundle_rendering("built_in")), Some(on_the_owners_node)).await;
    let (imported, imported_calls) =
        supplier(Some(bundle_rendering("built_in")), Some(on_the_owners_node)).await;
    let workers = WorkerRegistry::new().with_engine_connector(BackendConnector::shared());
    workers.register(local).unwrap();
    workers.on_remote_worker_state(&RemoteWorkerState {
        worker_id: "peer-m".to_string(),
        model_id: "m".to_string(),
        url: imported.url().to_owned(),
        health: true,
        version: 1,
        spec: serde_json::to_vec(&imported.metadata().spec).unwrap(),
    });
    let mut config = RouterConfig::builder()
        .round_robin_policy()
        .build_unchecked();
    config.chat_template = Some(template(&dir, "routers"));
    let app_context = app_context_for_tests(config, Arc::new(workers));

    let entry = registered(&app_context, worker_job(Some(&template(&dir, "jobs")))).await;

    assert_eq!(rendered(&entry), "routers");
    assert_eq!(local_calls.load(Ordering::SeqCst), 1);
    assert_eq!(imported_calls.load(Ordering::SeqCst), 1);
}

#[tokio::test]
async fn a_local_supplier_beside_an_imported_rank_at_one_endpoint_tries_its_own_template() {
    let dir = tempfile::tempdir().unwrap();
    let valid = template(&dir, "valid");
    let calls = Arc::new(AtomicUsize::new(0));
    let (addr, _server) =
        spawn_tokenizer_engine(Arc::clone(&calls), Some(bundle_rendering("built_in")), None).await;
    let imported_rank = BasicWorkerBuilder::new(format!("grpc://{addr}"))
        .dp_config(0, 2)
        .worker_type(WorkerType::Regular)
        .connection_mode(ConnectionMode::Grpc)
        .runtime_type(RuntimeType::TokenSpeed)
        .model(ModelCard::new("m").with_chat_template("/no/such/owners.jinja"))
        .health_config(no_health_check())
        .status(WorkerStatus::Ready)
        .build();
    let local_plain = BasicWorkerBuilder::new(format!("grpc://{addr}"))
        .worker_type(WorkerType::Regular)
        .connection_mode(ConnectionMode::Grpc)
        .runtime_type(RuntimeType::TokenSpeed)
        .model(ModelCard::new("m").with_chat_template(&valid))
        .health_config(no_health_check())
        .status(WorkerStatus::Pending)
        .build();
    let workers = WorkerRegistry::new().with_engine_connector(BackendConnector::shared());
    workers.on_remote_worker_state(&RemoteWorkerState {
        worker_id: "peer-rank-0".to_string(),
        model_id: "m".to_string(),
        url: imported_rank.url().to_owned(),
        health: true,
        version: 1,
        spec: serde_json::to_vec(&imported_rank.metadata().spec).unwrap(),
    });
    workers.register(Arc::new(local_plain)).unwrap();

    let entry = registered(&app_context(workers), worker_job(Some(&valid))).await;

    assert_eq!(rendered(&entry), "valid");
    assert_eq!(calls.load(Ordering::SeqCst), 1);
}

#[tokio::test]
async fn a_workers_load_defers_an_encoding_only_peer_when_the_job_names_a_template() {
    let dir = tempfile::tempdir().unwrap();
    let valid = template(&dir, "valid");

    let (peer, peer_calls) = supplier(Some(encoding_only_bundle()), None).await;
    let (own, own_calls) = supplier(Some(encoding_only_bundle()), Some(&valid)).await;
    own.set_status(WorkerStatus::Pending);
    let workers = WorkerRegistry::new();
    workers.register(own).unwrap();
    workers.register(peer).unwrap();

    let entry = registered(&app_context(workers), worker_job(Some(&valid))).await;

    assert_eq!(rendered(&entry), "valid");
    assert_eq!(peer_calls.load(Ordering::SeqCst), 1);
    assert_eq!(own_calls.load(Ordering::SeqCst), 1);

    let (peer, peer_calls) = supplier(Some(encoding_only_bundle()), None).await;
    let (other, other_calls) = supplier(None, Some(&valid)).await;
    other.set_status(WorkerStatus::Pending);
    let workers = WorkerRegistry::new();
    workers.register(other).unwrap();
    workers.register(peer).unwrap();
    let (warnings, _sub) = registration_warnings_on_this_thread();

    let fallback = registered(&app_context(workers), worker_job(Some(&valid))).await;

    assert!(fallback.tokenizer.token_to_id("hello").is_some());
    assert_eq!(peer_calls.load(Ordering::SeqCst), 1);
    assert_eq!(other_calls.load(Ordering::SeqCst), 1);
    assert_eq!(warnings.lock().unwrap().len(), 1);
}

fn registration_warnings_on_this_thread() -> (Arc<std::sync::Mutex<Vec<String>>>, TestSubscriber) {
    use tracing::field::{Field, Visit};
    use tracing_subscriber::layer::{Context, Layer};

    struct Msg(String);
    impl Visit for Msg {
        fn record_debug(&mut self, field: &Field, value: &dyn std::fmt::Debug) {
            if field.name() == "message" {
                self.0 = format!("{value:?}");
            }
        }
    }
    struct RegWarnings(Arc<std::sync::Mutex<Vec<String>>>);
    impl<S: tracing::Subscriber> Layer<S> for RegWarnings {
        fn on_event(&self, event: &tracing::Event<'_>, _: Context<'_, S>) {
            let meta = event.metadata();
            if *meta.level() == tracing::Level::WARN
                && meta.target().ends_with("tokenizer_registration")
            {
                let mut msg = Msg(String::new());
                event.record(&mut msg);
                self.0.lock().unwrap().push(msg.0);
            }
        }
    }

    let warnings = Arc::new(std::sync::Mutex::new(Vec::new()));
    let sub = test_subscriber(RegWarnings(Arc::clone(&warnings)));
    (warnings, sub)
}

#[tokio::test]
async fn a_workers_load_defers_a_template_failure_and_keeps_an_input_refusal() {
    use llm_tokenizer::chat_template::ChatTemplateParams;

    let dir = tempfile::tempdir().unwrap();
    let broken_include = dir.path().join("include.jinja");
    std::fs::write(&broken_include, "{% include 'missing.jinja' %}").unwrap();
    let broken_include = broken_include.to_str().unwrap().to_owned();
    let valid = template(&dir, "valid");

    for job_template in [None, Some(valid.as_str())] {
        let (broken, broken_calls) =
            supplier(Some(encoding_only_bundle()), Some(&broken_include)).await;
        let (own, own_calls) = supplier(Some(encoding_only_bundle()), Some(&valid)).await;
        own.set_status(WorkerStatus::Pending);
        let workers = WorkerRegistry::new();
        workers.register(own).unwrap();
        workers.register(broken).unwrap();

        let entry = registered(&app_context(workers), worker_job(job_template)).await;

        assert_eq!(rendered(&entry), "valid");
        assert_eq!(broken_calls.load(Ordering::SeqCst), 1);
        assert_eq!(own_calls.load(Ordering::SeqCst), 1);
    }

    let empty_only_fail = dir.path().join("empty_only_fail.jinja");
    std::fs::write(
        &empty_only_fail,
        "{% if not messages %}{% include 'missing.jinja' %}{% else %}{{ messages[0].content }}{% endif %}",
    )
    .unwrap();
    let empty_only_fail = empty_only_fail.to_str().unwrap().to_owned();
    let (working, working_calls) =
        supplier(Some(encoding_only_bundle()), Some(&empty_only_fail)).await;
    let (plain, plain_calls) = supplier(Some(encoding_only_bundle()), None).await;
    plain.set_status(WorkerStatus::Pending);
    let workers = WorkerRegistry::new();
    workers.register(plain).unwrap();
    workers.register(working).unwrap();

    let entry = registered(&app_context(workers), worker_job(None)).await;

    assert_eq!(rendered(&entry), "hi");
    assert_eq!(working_calls.load(Ordering::SeqCst), 1);
    assert_eq!(plain_calls.load(Ordering::SeqCst), 0);

    let refusal = dir.path().join("refusal.jinja");
    std::fs::write(
        &refusal,
        "{% if messages[0].role != 'system' %}{{ raise_exception('need system') }}{% else %}refuses_user{% endif %}",
    )
    .unwrap();
    let refusal = refusal.to_str().unwrap().to_owned();
    let (peer, peer_calls) = supplier(Some(encoding_only_bundle()), Some(&refusal)).await;
    let (next, next_calls) = supplier(Some(bundle_rendering("next")), None).await;
    next.set_status(WorkerStatus::Pending);
    let workers = WorkerRegistry::new();
    workers.register(next).unwrap();
    workers.register(peer).unwrap();

    let entry = registered(&app_context(workers), worker_job(Some(&refusal))).await;

    let system_msg = [serde_json::json!({"role": "system", "content": "hi"})];
    assert_eq!(
        entry
            .tokenizer
            .apply_chat_template(&system_msg, ChatTemplateParams::default())
            .unwrap(),
        "refuses_user"
    );
    assert_eq!(peer_calls.load(Ordering::SeqCst), 1);
    assert_eq!(next_calls.load(Ordering::SeqCst), 0);

    let (only_broken, _) = supplier(Some(encoding_only_bundle()), Some(&broken_include)).await;
    let workers = WorkerRegistry::new();
    workers.register(only_broken).unwrap();
    let (warnings, _sub) = registration_warnings_on_this_thread();

    let _entry = registered(&app_context(workers), worker_job(None)).await;

    let joined = warnings.lock().unwrap().join("\n");
    assert!(joined.contains("template not found"), "{joined}");
    assert!(joined.contains(&broken_include), "{joined}");
}

#[test]
fn supplier_candidates_reads_origin_under_the_worker_mutation_lock() {
    let url = "grpc://127.0.0.1:31099";
    let imported = BasicWorkerBuilder::new(url)
        .worker_type(WorkerType::Regular)
        .connection_mode(ConnectionMode::Grpc)
        .runtime_type(RuntimeType::TokenSpeed)
        .model(ModelCard::new("m"))
        .health_config(no_health_check())
        .status(WorkerStatus::Ready)
        .build();
    let workers = WorkerRegistry::new().with_engine_connector(BackendConnector::shared());
    workers.on_remote_worker_state(&RemoteWorkerState {
        worker_id: "peer-m".to_string(),
        model_id: "m".to_string(),
        url: url.to_owned(),
        health: true,
        version: 1,
        spec: serde_json::to_vec(&imported.metadata().spec).unwrap(),
    });
    let app_context = app_context(workers);
    let local = Arc::new(
        BasicWorkerBuilder::new(url)
            .worker_type(WorkerType::Regular)
            .connection_mode(ConnectionMode::Grpc)
            .runtime_type(RuntimeType::TokenSpeed)
            .model(ModelCard::new("m"))
            .health_config(no_health_check())
            .status(WorkerStatus::Ready)
            .build(),
    );

    let during_replace = app_context
        .worker_registry
        .with_another_write_before_the_lock(
            |_| supplier_candidates(&app_context, "m", true),
            |registry| {
                registry.register_or_replace(Arc::clone(&local) as Arc<dyn Worker>);
            },
        );
    assert!(during_replace.is_empty());

    let after_replace = app_context
        .worker_registry
        .with_another_write_before_the_lock(
            |_| supplier_candidates(&app_context, "m", true),
            |_| {},
        );
    assert_eq!(after_replace.len(), 1);
    assert!(!after_replace[0].1);
}

#[test]
fn bundle_cache_releases_each_archive_after_its_engines_last_supplier() {
    let single: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("grpc://127.0.0.1:31101")
            .connection_mode(ConnectionMode::Grpc)
            .model(ModelCard::new("m"))
            .build(),
    );
    let shared_rank: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("grpc://127.0.0.1:31102")
            .dp_config(0, 2)
            .connection_mode(ConnectionMode::Grpc)
            .model(ModelCard::new("m"))
            .build(),
    );
    let shared_plain: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("grpc://127.0.0.1:31102")
            .connection_mode(ConnectionMode::Grpc)
            .model(ModelCard::new("m"))
            .build(),
    );
    let failing_a: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("grpc://127.0.0.1:31103")
            .dp_config(0, 2)
            .connection_mode(ConnectionMode::Grpc)
            .model(ModelCard::new("m"))
            .build(),
    );
    let failing_b: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("grpc://127.0.0.1:31103")
            .dp_config(1, 2)
            .connection_mode(ConnectionMode::Grpc)
            .model(ModelCard::new("m"))
            .build(),
    );
    let workers = vec![
        (Arc::clone(&single), false),
        (Arc::clone(&shared_rank), true),
        (Arc::clone(&shared_plain), false),
        (Arc::clone(&failing_a), false),
        (Arc::clone(&failing_b), false),
    ];
    let mut cache = BundleCache::for_workers(&workers);

    let single_key = engine_identity(single.as_ref());
    let (hit, keep_more) = cache.take(&single_key, true);
    assert!(hit.is_none() && !keep_more);
    let single_bundle = encoding_only_bundle();
    cache.record(
        single_key,
        true,
        Some(Arc::clone(&single_bundle)),
        keep_more,
    );
    assert!(cache.entries.is_empty());
    assert_eq!(Arc::strong_count(&single_bundle), 1);

    let shared_key = engine_identity(shared_rank.as_ref());
    let (hit, keep_more) = cache.take(&shared_key, true);
    assert!(hit.is_none() && keep_more);
    let shared_bundle = encoding_only_bundle();
    cache.record(
        shared_key.clone(),
        true,
        Some(Arc::clone(&shared_bundle)),
        keep_more,
    );
    assert_eq!(cache.entries.len(), 1);
    drop(shared_bundle);

    let (hit, keep_more) = cache.take(&shared_key, true);
    assert!(!keep_more);
    let reused = hit.unwrap().unwrap();
    assert!(cache.entries.is_empty());
    assert_eq!(Arc::strong_count(&reused), 1);

    let fail_key = engine_identity(failing_a.as_ref());
    let (hit, keep_more) = cache.take(&fail_key, true);
    assert!(hit.is_none() && keep_more);
    cache.record(fail_key.clone(), true, None, keep_more);
    assert_eq!(cache.entries.len(), 1);
    let (hit, keep_more) = cache.take(&fail_key, true);
    assert!(!keep_more && matches!(hit, Some(None)));
    assert!(cache.entries.is_empty());
    assert_eq!(cache.tried_engines.len(), 3);

    for tls_order in [[true, false, true], [true, true, false]] {
        let ranks: Vec<(Arc<dyn Worker>, bool)> = (0..3)
            .map(|rank| {
                let w: Arc<dyn Worker> = Arc::new(
                    BasicWorkerBuilder::new("grpc://127.0.0.1:31104")
                        .dp_config(rank, 3)
                        .connection_mode(ConnectionMode::Grpc)
                        .model(ModelCard::new("m"))
                        .build(),
                );
                (w, false)
            })
            .collect();
        let mut order_cache = BundleCache::for_workers(&ranks);
        let key = engine_identity(ranks[0].0.as_ref());
        for tls in tls_order {
            let (hit, keep) = order_cache.take(&key, tls);
            if hit.is_none() {
                order_cache.record(key.clone(), tls, None, keep);
            }
        }
        assert!(order_cache.entries.is_empty());
        assert_eq!(order_cache.tried_engines.len(), 1, "order {tls_order:?}");
    }

    let ranks: Vec<(Arc<dyn Worker>, bool)> = (0..3)
        .map(|rank| {
            let w: Arc<dyn Worker> = Arc::new(
                BasicWorkerBuilder::new("grpc://127.0.0.1:31105")
                    .dp_config(rank, 3)
                    .connection_mode(ConnectionMode::Grpc)
                    .model(ModelCard::new("m"))
                    .build(),
            );
            (w, false)
        })
        .collect();
    let mut keep_cache = BundleCache::for_workers(&ranks);
    let key = engine_identity(ranks[0].0.as_ref());
    let (hit, keep) = keep_cache.take(&key, true);
    assert!(hit.is_none() && keep);
    keep_cache.record(key.clone(), true, Some(encoding_only_bundle()), keep);
    let (hit, keep) = keep_cache.take(&key, false);
    assert!(hit.is_none() && keep);
    keep_cache.record(key.clone(), true, None, keep);
    let (hit, keep) = keep_cache.take(&key, true);
    assert!(!keep);
    assert!(
        matches!(hit, Some(Some(_))),
        "negative record must not overwrite a cached bundle"
    );
    assert!(keep_cache.entries.is_empty());
}

#[tokio::test]
async fn an_encoding_only_fallback_publishes_before_the_step_timeout_behind_silent_peers() {
    use futures::FutureExt;

    let dir = tempfile::tempdir().unwrap();
    let valid = template(&dir, "valid");
    let (asked, mut asked_in_vain) = mpsc::unbounded_channel();
    let workers = WorkerRegistry::new();
    let mut servers = Vec::new();

    let (first, _first_calls) = supplier(Some(encoding_only_bundle()), None).await;
    workers.register(first).unwrap();
    for _ in 0..11 {
        let (addr, server) = serve(CountingTokenizerEngine {
            calls: Arc::default(),
            bundle: Some(encoding_only_bundle()),
            expected_api_key: None,
            never_answers: Some(asked.clone()),
            pause: None,
            error_status: None,
        })
        .await;
        servers.push(server);
        let worker = BasicWorkerBuilder::new(format!("grpc://{addr}"))
            .worker_type(WorkerType::Regular)
            .connection_mode(ConnectionMode::Grpc)
            .runtime_type(RuntimeType::TokenSpeed)
            .model(ModelCard::new("m"))
            .health_config(no_health_check())
            .status(WorkerStatus::Ready)
            .build();
        workers.register(Arc::new(worker)).unwrap();
    }
    let app_context = app_context(workers);
    let (warnings, _sub) = registration_warnings_on_this_thread();
    let step_timeout = Duration::from_secs(300);
    let started = tokio::time::Instant::now();
    let load = tokio::time::timeout(
        step_timeout,
        registered(&app_context, worker_job(Some(&valid))),
    );
    tokio::pin!(load);

    let mut finished = None;
    for _ in 0..12 {
        tokio::select! {
            result = &mut load => {
                finished = Some(result);
                break;
            }
            Some(()) = asked_in_vain.recv() => {
                tokio::time::pause();
                for _ in 0..6 {
                    tokio::time::advance(Duration::from_secs(5)).await;
                    if let Some(result) = (&mut load).now_or_never() {
                        finished = Some(result);
                        break;
                    }
                }
                tokio::time::resume();
                if finished.is_some() {
                    break;
                }
            }
        }
    }
    let elapsed = started.elapsed();
    for server in servers {
        server.abort();
    }
    let entry = finished
        .expect("load completes within 12 peers")
        .expect("fallback published before the 300 s step timeout");
    assert!(
        elapsed < step_timeout,
        "published at {elapsed:?}, expected before {step_timeout:?}"
    );
    assert!(entry.tokenizer.token_to_id("hello").is_some());
    let joined = warnings.lock().unwrap().join("\n");
    assert!(joined.contains("step deadline"), "{joined}");
    assert!(joined.contains("unfinished"), "{joined}");
}

#[tokio::test]
async fn a_tls_policy_recovery_mid_fetch_still_deduplicates_engine_rpcs() {
    use std::collections::HashMap;

    use smg_worker::{
        connection::backend_tls::{PoolBackendTlsRegistry, PoolTlsPolicyGuard},
        inference_pool::InferencePoolKey,
    };

    let dir = tempfile::tempdir().unwrap();
    let valid = template(&dir, "valid");
    let entered = Arc::new(Notify::new());
    let release = Arc::new(Notify::new());
    let (lead_addr, lead_server) = serve(CountingTokenizerEngine {
        calls: Arc::default(),
        bundle: None,
        expected_api_key: None,
        never_answers: None,
        pause: Some((Arc::clone(&entered), Arc::clone(&release))),
        error_status: None,
    })
    .await;
    let lead = BasicWorkerBuilder::new(format!("grpc://{lead_addr}"))
        .worker_type(WorkerType::Regular)
        .connection_mode(ConnectionMode::Grpc)
        .runtime_type(RuntimeType::TokenSpeed)
        .model(ModelCard::new("m"))
        .health_config(no_health_check())
        .status(WorkerStatus::Ready)
        .build();

    let engine_calls = Arc::new(AtomicUsize::new(0));
    let (addr, server) = spawn_tokenizer_engine(
        Arc::clone(&engine_calls),
        Some(bundle_rendering("built_in")),
        None,
    )
    .await;
    let tls_registry = Arc::new(PoolBackendTlsRegistry::new());
    let pool = InferencePoolKey::new("ml", "tok").unwrap();
    let rank0 = BasicWorkerBuilder::new(format!("grpc://{addr}"))
        .dp_config(0, 2)
        .worker_type(WorkerType::Regular)
        .connection_mode(ConnectionMode::Grpc)
        .runtime_type(RuntimeType::TokenSpeed)
        .model(ModelCard::new("m").with_chat_template("/no/such/owners.jinja"))
        .http_client_policy_guard(PoolTlsPolicyGuard::plaintext(
            Arc::clone(&tls_registry),
            pool.clone(),
        ))
        .health_config(no_health_check())
        .status(WorkerStatus::Ready)
        .build();
    let plain = BasicWorkerBuilder::new(format!("grpc://{addr}"))
        .worker_type(WorkerType::Regular)
        .connection_mode(ConnectionMode::Grpc)
        .runtime_type(RuntimeType::TokenSpeed)
        .model(ModelCard::new("m").with_chat_template(&valid))
        .http_client_policy_guard(PoolTlsPolicyGuard::plaintext(
            Arc::clone(&tls_registry),
            pool.clone(),
        ))
        .health_config(no_health_check())
        .status(WorkerStatus::Pending)
        .build();

    let workers = WorkerRegistry::new();
    workers.register(Arc::new(lead)).unwrap();
    workers.register(Arc::new(rank0)).unwrap();
    workers.register(Arc::new(plain)).unwrap();
    let app_context = app_context(workers);

    let load = registered(&app_context, worker_job(Some(&valid)));
    tokio::pin!(load);
    tokio::select! {
        () = entered.notified() => {}
        entry = &mut load => panic!("load finished before lead paused: {}", entry.id),
    }

    tls_registry.replace_snapshot(HashMap::new(), HashSet::from([pool]));
    release.notify_one();

    let entry = load.await;
    lead_server.abort();
    server.abort();
    assert_eq!(rendered(&entry), "valid");
    assert_eq!(engine_calls.load(Ordering::SeqCst), 1);
}

#[tokio::test]
async fn a_stale_tls_candidate_does_not_evict_a_cached_engine_bundle() {
    use std::collections::HashMap;

    use smg_worker::{
        connection::backend_tls::{PoolBackendTlsRegistry, PoolTlsPolicyGuard},
        inference_pool::InferencePoolKey,
    };

    let dir = tempfile::tempdir().unwrap();
    let valid = template(&dir, "valid");
    let calls = Arc::new(AtomicUsize::new(0));
    let (addr, server) =
        spawn_tokenizer_engine(Arc::clone(&calls), Some(bundle_rendering("built_in")), None).await;
    let tls_registry = Arc::new(PoolBackendTlsRegistry::new());
    let pool_ok = InferencePoolKey::new("ml", "ok").unwrap();
    let pool_stale = InferencePoolKey::new("ml", "stale").unwrap();
    tls_registry.replace_snapshot(HashMap::new(), HashSet::from([pool_ok.clone()]));

    let current_first = BasicWorkerBuilder::new(format!("grpc://{addr}"))
        .dp_config(0, 3)
        .worker_type(WorkerType::Regular)
        .connection_mode(ConnectionMode::Grpc)
        .runtime_type(RuntimeType::TokenSpeed)
        .model(ModelCard::new("m").with_chat_template("/no/such/c1.jinja"))
        .http_client_policy_guard(PoolTlsPolicyGuard::plaintext(
            Arc::clone(&tls_registry),
            pool_ok.clone(),
        ))
        .health_config(no_health_check())
        .status(WorkerStatus::Ready)
        .build();
    let stale_mid = BasicWorkerBuilder::new(format!("grpc://{addr}"))
        .dp_config(1, 3)
        .worker_type(WorkerType::Regular)
        .connection_mode(ConnectionMode::Grpc)
        .runtime_type(RuntimeType::TokenSpeed)
        .model(ModelCard::new("m").with_chat_template("/no/such/c2.jinja"))
        .http_client_policy_guard(PoolTlsPolicyGuard::plaintext(
            Arc::clone(&tls_registry),
            pool_stale,
        ))
        .health_config(no_health_check())
        .status(WorkerStatus::Ready)
        .build();
    let current_last = BasicWorkerBuilder::new(format!("grpc://{addr}"))
        .worker_type(WorkerType::Regular)
        .connection_mode(ConnectionMode::Grpc)
        .runtime_type(RuntimeType::TokenSpeed)
        .model(ModelCard::new("m").with_chat_template(&valid))
        .http_client_policy_guard(PoolTlsPolicyGuard::plaintext(
            Arc::clone(&tls_registry),
            pool_ok,
        ))
        .health_config(no_health_check())
        .status(WorkerStatus::Pending)
        .build();

    let workers = WorkerRegistry::new();
    workers.register(Arc::new(current_first)).unwrap();
    workers.register(Arc::new(stale_mid)).unwrap();
    workers.register(Arc::new(current_last)).unwrap();

    let entry = registered(&app_context(workers), worker_job(Some(&valid))).await;
    server.abort();

    assert_eq!(rendered(&entry), "valid");
    assert_eq!(calls.load(Ordering::SeqCst), 1);
}

#[tokio::test]
async fn a_tls_policy_revocation_during_connect_does_not_suppress_later_suppliers() {
    use std::collections::HashMap;

    use smg_worker::{
        connection::{
            backend_tls::{PoolBackendTlsRegistry, PoolTlsPolicyGuard},
            engine::{EngineConnection, EngineConnector, ZmqLink},
        },
        inference_pool::InferencePoolKey,
    };

    #[derive(Debug)]
    struct RevokingConnector {
        tls_registry: Arc<PoolBackendTlsRegistry>,
        keep_pool: InferencePoolKey,
    }

    #[async_trait]
    impl EngineConnector for RevokingConnector {
        async fn connect_grpc(
            &self,
            base_url: &str,
            runtime: RuntimeType,
        ) -> Result<Arc<dyn EngineConnection>, String> {
            let client = BackendConnector::shared()
                .connect_grpc(base_url, runtime)
                .await?;
            self.tls_registry
                .replace_snapshot(HashMap::new(), HashSet::from([self.keep_pool.clone()]));
            Ok(client)
        }

        async fn connect_zmq(&self, link: ZmqLink) -> Result<Arc<dyn EngineConnection>, String> {
            BackendConnector::shared().connect_zmq(link).await
        }

        async fn dial_grpc(&self, base_url: &str, timeout: Duration) -> Result<(), String> {
            BackendConnector::shared()
                .dial_grpc(base_url, timeout)
                .await
        }
    }

    let dir = tempfile::tempdir().unwrap();
    let valid = template(&dir, "valid");
    let calls = Arc::new(AtomicUsize::new(0));
    let (addr, server) =
        spawn_tokenizer_engine(Arc::clone(&calls), Some(bundle_rendering("built_in")), None).await;
    let tls_registry = Arc::new(PoolBackendTlsRegistry::new());
    let pool_revoked = InferencePoolKey::new("ml", "revoked").unwrap();
    let pool_stale = InferencePoolKey::new("ml", "stale").unwrap();
    let pool_ok = InferencePoolKey::new("ml", "ok").unwrap();
    tls_registry.replace_snapshot(
        HashMap::new(),
        HashSet::from([pool_revoked.clone(), pool_ok.clone()]),
    );

    let revoked_mid_connect = BasicWorkerBuilder::new(format!("grpc://{addr}"))
        .dp_config(0, 3)
        .worker_type(WorkerType::Regular)
        .connection_mode(ConnectionMode::Grpc)
        .runtime_type(RuntimeType::TokenSpeed)
        .model(ModelCard::new("m").with_chat_template("/no/such/c1.jinja"))
        .engine_connector(Arc::new(RevokingConnector {
            tls_registry: Arc::clone(&tls_registry),
            keep_pool: pool_ok.clone(),
        }))
        .http_client_policy_guard(PoolTlsPolicyGuard::plaintext(
            Arc::clone(&tls_registry),
            pool_revoked,
        ))
        .health_config(no_health_check())
        .status(WorkerStatus::Ready)
        .build();
    let stale_mid = BasicWorkerBuilder::new(format!("grpc://{addr}"))
        .dp_config(1, 3)
        .worker_type(WorkerType::Regular)
        .connection_mode(ConnectionMode::Grpc)
        .runtime_type(RuntimeType::TokenSpeed)
        .model(ModelCard::new("m").with_chat_template("/no/such/c2.jinja"))
        .http_client_policy_guard(PoolTlsPolicyGuard::plaintext(
            Arc::clone(&tls_registry),
            pool_stale,
        ))
        .health_config(no_health_check())
        .status(WorkerStatus::Ready)
        .build();
    let current_last = BasicWorkerBuilder::new(format!("grpc://{addr}"))
        .worker_type(WorkerType::Regular)
        .connection_mode(ConnectionMode::Grpc)
        .runtime_type(RuntimeType::TokenSpeed)
        .model(ModelCard::new("m").with_chat_template(&valid))
        .http_client_policy_guard(PoolTlsPolicyGuard::plaintext(tls_registry, pool_ok))
        .health_config(no_health_check())
        .status(WorkerStatus::Pending)
        .build();

    let workers = WorkerRegistry::new();
    workers.register(Arc::new(revoked_mid_connect)).unwrap();
    workers.register(Arc::new(stale_mid)).unwrap();
    workers.register(Arc::new(current_last)).unwrap();

    let entry = registered(&app_context(workers), worker_job(Some(&valid))).await;
    server.abort();

    assert_eq!(rendered(&entry), "valid");
    assert_eq!(calls.load(Ordering::SeqCst), 1);
}

#[tokio::test]
async fn a_policy_revocation_during_streaming_still_caches_a_completed_bundle() {
    use std::collections::HashMap;

    use smg_worker::{
        connection::backend_tls::{PoolBackendTlsRegistry, PoolTlsPolicyGuard},
        inference_pool::InferencePoolKey,
    };

    let dir = tempfile::tempdir().unwrap();
    let valid = template(&dir, "valid");
    let calls = Arc::new(AtomicUsize::new(0));
    let entered = Arc::new(Notify::new());
    let release = Arc::new(Notify::new());
    let (addr, server) = serve(CountingTokenizerEngine {
        calls: Arc::clone(&calls),
        bundle: Some(encoding_only_bundle()),
        pause: Some((Arc::clone(&entered), Arc::clone(&release))),
        ..Default::default()
    })
    .await;
    let tls_registry = Arc::new(PoolBackendTlsRegistry::new());
    let pool_revoked = InferencePoolKey::new("ml", "revoked").unwrap();
    let pool_ok = InferencePoolKey::new("ml", "ok").unwrap();
    tls_registry.replace_snapshot(
        HashMap::new(),
        HashSet::from([pool_revoked.clone(), pool_ok.clone()]),
    );

    let streaming_first = BasicWorkerBuilder::new(format!("grpc://{addr}"))
        .dp_config(0, 2)
        .worker_type(WorkerType::Regular)
        .connection_mode(ConnectionMode::Grpc)
        .runtime_type(RuntimeType::TokenSpeed)
        .model(ModelCard::new("m"))
        .http_client_policy_guard(PoolTlsPolicyGuard::plaintext(
            Arc::clone(&tls_registry),
            pool_revoked,
        ))
        .health_config(no_health_check())
        .status(WorkerStatus::Ready)
        .build();
    let current_second = BasicWorkerBuilder::new(format!("grpc://{addr}"))
        .worker_type(WorkerType::Regular)
        .connection_mode(ConnectionMode::Grpc)
        .runtime_type(RuntimeType::TokenSpeed)
        .model(ModelCard::new("m").with_chat_template(&valid))
        .http_client_policy_guard(PoolTlsPolicyGuard::plaintext(
            Arc::clone(&tls_registry),
            pool_ok.clone(),
        ))
        .health_config(no_health_check())
        .status(WorkerStatus::Pending)
        .build();

    let workers = WorkerRegistry::new();
    workers.register(Arc::new(streaming_first)).unwrap();
    workers.register(Arc::new(current_second)).unwrap();
    let app_context = app_context(workers);

    let load = registered(&app_context, worker_job(Some(&valid)));
    tokio::pin!(load);
    tokio::select! {
        () = entered.notified() => {}
        entry = &mut load => panic!("load finished before GetTokenizer paused: {}", entry.id),
    }

    tls_registry.replace_snapshot(HashMap::new(), HashSet::from([pool_ok]));
    release.notify_one();

    let entry = load.await;
    server.abort();

    assert_eq!(rendered(&entry), "valid");
    assert_eq!(calls.load(Ordering::SeqCst), 1);
}

#[tokio::test]
async fn a_remote_error_mimicking_stale_tls_policy_text_still_deduplicates_rpcs() {
    let calls = Arc::new(AtomicUsize::new(0));
    let (addr, server) = serve(CountingTokenizerEngine {
        calls: Arc::clone(&calls),
        error_status: Some(Status::unavailable(STALE_POOL_TLS_POLICY)),
        ..Default::default()
    })
    .await;
    let (fallback, fallback_calls) = supplier(Some(bundle_rendering("fallback")), None).await;
    fallback.set_status(WorkerStatus::Pending);

    let workers = WorkerRegistry::new();
    for rank in 0..2 {
        let w = BasicWorkerBuilder::new(format!("grpc://{addr}"))
            .dp_config(rank, 2)
            .worker_type(WorkerType::Regular)
            .connection_mode(ConnectionMode::Grpc)
            .runtime_type(RuntimeType::TokenSpeed)
            .model(ModelCard::new("m"))
            .health_config(no_health_check())
            .status(WorkerStatus::Ready)
            .build();
        workers.register(Arc::new(w)).unwrap();
    }
    workers.register(fallback).unwrap();

    let entry = registered(&app_context(workers), worker_job(None)).await;
    server.abort();

    assert_eq!(rendered(&entry), "fallback");
    assert_eq!(calls.load(Ordering::SeqCst), 1);
    assert_eq!(fallback_calls.load(Ordering::SeqCst), 1);
}

fn tekken_json_breaking_jinja_marking() -> String {
    use base64::{engine::general_purpose::STANDARD, Engine as _};

    let vocab: Vec<serde_json::Value> = (0u8..=255)
        .enumerate()
        .map(|(rank, byte)| {
            serde_json::json!({
                "rank": rank,
                "token_bytes": STANDARD.encode([byte]),
                "token_str": String::from_utf8(vec![byte]).ok(),
            })
        })
        .collect();
    let specials = [
        (0, "<unk>"),
        (1, "<s>"),
        (2, "</s>"),
        (3, "[INST]"),
        (4, "[/INST]"),
        (5, "%}"),
    ];
    let special_tokens: Vec<serde_json::Value> = specials
        .iter()
        .map(|(rank, s)| serde_json::json!({"rank": rank, "token_str": s, "is_control": true}))
        .collect();
    serde_json::json!({
        "config": {
            "pattern": r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|\p{N}| ?[^\s\p{L}\p{N}]+|\s+",
            "num_vocab_tokens": vocab.len(),
            "default_vocab_size": 262,
            "default_num_special_tokens": 6,
            "version": "v13",
        },
        "vocab": vocab,
        "special_tokens": special_tokens,
    })
    .to_string()
}

fn tekken_bundle_breaking_jinja_marking() -> Arc<StreamBundle> {
    Arc::new(bundle_of([(
        "tekken.json",
        tekken_json_breaking_jinja_marking(),
    )]))
}

#[tokio::test]
async fn under_remote_code_a_tekken_marking_failure_falls_over_to_a_compatible_supplier() {
    let dir = tempfile::tempdir().unwrap();
    let shared = dir.path().join("shared.jinja");
    std::fs::write(&shared, "{% if true %}hello{% endif %}").unwrap();
    let shared = shared.to_str().unwrap().to_owned();

    let tekken_bundle = tekken_bundle_breaking_jinja_marking();
    assert!(load_tokenizer_from_bundle(&tekken_bundle, None, true).is_ok());

    let (tekken, tekken_calls) = supplier(Some(tekken_bundle), Some(&shared)).await;
    let (hf, hf_calls) = supplier(Some(encoding_only_bundle()), Some(&shared)).await;
    let app_context = under_remote_code([tekken, hf]);

    let entry = registered(&app_context, worker_job(Some(&shared))).await;

    assert_eq!(rendered(&entry), "hello");
    assert_eq!(tekken_calls.load(Ordering::SeqCst), 1);
    assert_eq!(hf_calls.load(Ordering::SeqCst), 1);
}

#[tokio::test]
async fn under_remote_code_a_local_tekken_marking_failure_does_not_fall_back_to_workers() {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(
        dir.path().join("tekken.json"),
        tekken_json_breaking_jinja_marking(),
    )
    .unwrap();
    std::fs::write(
        dir.path().join("chat_template.jinja"),
        "{% if true %}hello{% endif %}",
    )
    .unwrap();

    let (peer, peer_calls) = supplier(Some(encoding_only_bundle()), None).await;
    let workers = WorkerRegistry::new();
    workers.register(peer).unwrap();
    let mut config = RouterConfig::builder()
        .round_robin_policy()
        .build_unchecked();
    config.trust_remote_code = true;
    let app_context = app_context_for_tests(config, Arc::new(workers));

    let error = failed(&app_context, request("m", dir.path())).await;

    assert!(error.contains("marking control tokens"), "{error}");
    assert_eq!(peer_calls.load(Ordering::SeqCst), 0);
    assert!(app_context.tokenizer_registry.get_by_name("m").is_none());
}

#[cfg(unix)]
#[tokio::test]
async fn under_remote_code_a_transient_template_read_error_does_not_fall_over_to_a_peer() {
    use std::{fs::OpenOptions, io::Write, process::Command, sync::mpsc::channel};

    let dir = tempfile::tempdir().unwrap();
    let jobs_path = dir.path().join("jobs.jinja");
    let restored_path = dir.path().join("restored.jinja");
    std::fs::write(&jobs_path, "ok").unwrap();
    std::fs::write(&restored_path, "ok").unwrap();
    let jobs = jobs_path.to_str().unwrap().to_owned();

    let entered = Arc::new(Notify::new());
    let release = Arc::new(Notify::new());
    let (addr, server) = serve(CountingTokenizerEngine {
        calls: Arc::default(),
        bundle: Some(encoding_only_bundle()),
        expected_api_key: None,
        never_answers: None,
        pause: Some((Arc::clone(&entered), Arc::clone(&release))),
        error_status: None,
    })
    .await;
    let own: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new(format!("grpc://{addr}"))
            .worker_type(WorkerType::Regular)
            .connection_mode(ConnectionMode::Grpc)
            .runtime_type(RuntimeType::TokenSpeed)
            .model(ModelCard::new("m").with_chat_template(&jobs))
            .health_config(no_health_check())
            .status(WorkerStatus::Ready)
            .build(),
    );
    let (peer, peer_calls) = supplier(Some(encoding_only_bundle()), None).await;
    let app_context = under_remote_code([own, peer]);

    let load = failed(&app_context, worker_job(Some(&jobs)));
    tokio::pin!(load);
    tokio::select! {
        () = entered.notified() => {}
        err = &mut load => panic!("load ended before GetTokenizer paused: {err}"),
    }

    std::fs::remove_file(&jobs_path).unwrap();
    assert!(Command::new("mkfifo")
        .arg(&jobs_path)
        .status()
        .unwrap()
        .success());
    let (wrote, written) = channel();
    let writer_jobs = jobs_path.clone();
    let writer = std::thread::spawn(move || {
        let mut pipe = OpenOptions::new().write(true).open(&writer_jobs).unwrap();
        pipe.write_all(b"{% broken").unwrap();
        std::fs::rename(&restored_path, &writer_jobs).unwrap();
        drop(pipe);
        let _ = wrote.send(());
    });
    release.notify_one();

    let error = load.await;
    if written.recv_timeout(Duration::from_secs(10)).is_err() {
        let _ = OpenOptions::new().read(true).write(true).open(&jobs_path);
        let _ = writer.join();
        panic!("the load never read the swapped template file: {error}");
    }
    writer.join().unwrap();
    server.abort();

    assert!(error.contains("Failed to add template"), "{error}");
    assert!(error.contains(&jobs), "{error}");
    assert_eq!(peer_calls.load(Ordering::SeqCst), 0);
    assert!(app_context.tokenizer_registry.get_by_name("m").is_none());
}

#[tokio::test]
async fn a_local_upsert_during_a_bundle_fetch_keeps_the_imported_suppliers_own_origin() {
    let dir = tempfile::tempdir().unwrap();
    let entered = Arc::new(Notify::new());
    let release = Arc::new(Notify::new());
    let (addr, _server) = serve(CountingTokenizerEngine {
        calls: Arc::default(),
        bundle: Some(bundle_rendering("built_in")),
        expected_api_key: None,
        never_answers: None,
        pause: Some((Arc::clone(&entered), Arc::clone(&release))),
        error_status: None,
    })
    .await;
    let url = format!("grpc://{addr}");
    let spec = BasicWorkerBuilder::new(&url)
        .worker_type(WorkerType::Regular)
        .connection_mode(ConnectionMode::Grpc)
        .runtime_type(RuntimeType::TokenSpeed)
        .model(ModelCard::new("m").with_chat_template("/no/such/owners.jinja"))
        .health_config(no_health_check())
        .status(WorkerStatus::Ready)
        .build()
        .metadata()
        .spec
        .clone();
    let workers = WorkerRegistry::new().with_engine_connector(BackendConnector::shared());
    workers.on_remote_worker_state(&RemoteWorkerState {
        worker_id: "peer-m".to_string(),
        model_id: "m".to_string(),
        url: url.clone(),
        health: true,
        version: 1,
        spec: serde_json::to_vec(&spec).unwrap(),
    });
    let mut config = RouterConfig::builder()
        .round_robin_policy()
        .build_unchecked();
    config.chat_template = Some(template(&dir, "routers"));
    let app_context = app_context_for_tests(config, Arc::new(workers));

    let load = registered(&app_context, worker_job(None));
    tokio::pin!(load);
    tokio::select! {
        () = entered.notified() => {}
        entry = &mut load => panic!("load finished before GetTokenizer paused: {}", entry.id),
    }

    let local = BasicWorkerBuilder::new(&url)
        .worker_type(WorkerType::Regular)
        .connection_mode(ConnectionMode::Grpc)
        .runtime_type(RuntimeType::TokenSpeed)
        .model(ModelCard::new("m"))
        .health_config(no_health_check())
        .status(WorkerStatus::Ready)
        .build();
    let id = app_context
        .worker_registry
        .register_or_replace(Arc::new(local));
    assert_eq!(
        app_context.worker_registry.origin_of(&id),
        Some(WorkerOrigin::Local)
    );
    release.notify_one();

    let entry = load.await;
    assert_eq!(rendered(&entry), "routers");
}

#[tokio::test]
async fn a_multi_model_suppliers_bundle_is_installed_with_the_loaded_models_template() {
    let dir = tempfile::tempdir().unwrap();
    let bundle = Some(bundle_rendering("built_in"));
    let (addr, _server) = spawn_tokenizer_engine(Arc::default(), bundle, None).await;
    let worker = BasicWorkerBuilder::new(format!("grpc://{addr}"))
        .worker_type(WorkerType::Regular)
        .connection_mode(ConnectionMode::Grpc)
        .runtime_type(RuntimeType::TokenSpeed)
        .models(vec![
            ModelCard::new("first")
                .with_alias("m")
                .with_chat_template(template(&dir, "firsts")),
            ModelCard::new("m").with_chat_template(template(&dir, "ms")),
        ])
        .health_config(no_health_check())
        .status(WorkerStatus::Ready)
        .build();
    let workers = WorkerRegistry::new();
    workers.register(Arc::new(worker)).unwrap();

    let entry = registered(&app_context(workers), worker_job(None)).await;

    assert_eq!(rendered(&entry), "ms");
}

#[tokio::test]
async fn an_operators_load_installs_a_bundle_with_the_template_it_names() {
    let dir = tempfile::tempdir().unwrap();
    let suppliers = template(&dir, "suppliers");
    let (worker, _) = supplier(Some(bundle_rendering("built_in")), Some(&suppliers)).await;
    let workers = WorkerRegistry::new();
    workers.register(worker).unwrap();
    let named = TokenizerConfigRequest {
        for_worker: false,
        ..worker_job(Some(&template(&dir, "operators")))
    };

    let entry = registered(&app_context(workers), named).await;

    assert_eq!(rendered(&entry), "operators");
}

fn under_remote_code(workers: [Arc<dyn Worker>; 2]) -> Arc<AppContext> {
    let registry = WorkerRegistry::new();
    for worker in workers {
        registry.register(worker).unwrap();
    }
    let mut config = RouterConfig::builder()
        .round_robin_policy()
        .build_unchecked();
    config.trust_remote_code = true;
    app_context_for_tests(config, Arc::new(registry))
}

#[tokio::test]
async fn under_remote_code_a_peers_template_that_does_not_load_leaves_a_pending_worker_its_turn() {
    let (peer, peer_calls) = supplier(
        Some(bundle_rendering("peers")),
        Some("/no/such/peers.jinja"),
    )
    .await;
    let (own, own_calls) = supplier(Some(bundle_rendering("own")), None).await;
    own.set_status(WorkerStatus::Pending);
    let app_context = under_remote_code([own, peer]);

    let entry = registered(&app_context, worker_job(None)).await;

    assert_eq!(rendered(&entry), "own");
    assert_eq!(peer_calls.load(Ordering::SeqCst), 1);
    assert_eq!(own_calls.load(Ordering::SeqCst), 1);
}

#[tokio::test]
async fn under_remote_code_a_bundles_own_template_that_does_not_load_leaves_the_next_its_turn() {
    for for_worker in [true, false] {
        let broken = Arc::new(tiktoken_bundle_beside_a_broken_template());
        let (broken, broken_calls) = supplier(Some(broken), None).await;
        let (next, next_calls) = supplier(Some(bundle_rendering("next")), None).await;
        let app_context = under_remote_code([broken, next]);
        let job = TokenizerConfigRequest {
            for_worker,
            ..worker_job(None)
        };

        let entry = registered(&app_context, job).await;

        assert_eq!(rendered(&entry), "next", "for a worker: {for_worker}");
        assert_eq!(broken_calls.load(Ordering::SeqCst), 1);
        assert_eq!(next_calls.load(Ordering::SeqCst), 1);
    }
}

#[tokio::test]
async fn under_remote_code_a_jobs_own_template_that_does_not_load_ends_its_load() {
    let dir = tempfile::tempdir().unwrap();
    let invalid_jinja = dir.path().join("bad.jinja");
    std::fs::write(&invalid_jinja, "{% invalid").unwrap();
    let invalid_jinja = invalid_jinja.to_str().unwrap().to_owned();

    for (jobs_template, expected) in [
        ("/no/such/jobs.jinja", "Failed to read chat template file"),
        (invalid_jinja.as_str(), "Failed to add template"),
    ] {
        for next_first in [false, true] {
            let (own, own_calls) =
                supplier(Some(bundle_rendering("own")), Some(jobs_template)).await;
            let (next, next_calls) = supplier(Some(bundle_rendering("next")), None).await;
            let workers = if next_first { [next, own] } else { [own, next] };
            let app_context = under_remote_code(workers);

            let error = failed(&app_context, worker_job(Some(jobs_template))).await;

            assert!(error.contains(expected), "{error}");
            assert!(error.contains(jobs_template), "{error}");
            assert_eq!(own_calls.load(Ordering::SeqCst), 0);
            assert_eq!(next_calls.load(Ordering::SeqCst), 0);
            assert!(app_context.tokenizer_registry.get_by_name("m").is_none());
        }
    }
}

#[tokio::test]
async fn under_remote_code_a_jobs_template_removed_during_fetch_still_ends_its_load() {
    let dir = tempfile::tempdir().unwrap();
    let jobs = template(&dir, "jobs");
    let entered = Arc::new(Notify::new());
    let release = Arc::new(Notify::new());
    let (addr, _server) = serve(CountingTokenizerEngine {
        calls: Arc::default(),
        bundle: Some(bundle_rendering("own")),
        expected_api_key: None,
        never_answers: None,
        pause: Some((Arc::clone(&entered), Arc::clone(&release))),
        error_status: None,
    })
    .await;
    let own: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new(format!("grpc://{addr}"))
            .worker_type(WorkerType::Regular)
            .connection_mode(ConnectionMode::Grpc)
            .runtime_type(RuntimeType::TokenSpeed)
            .model(ModelCard::new("m").with_chat_template(&jobs))
            .health_config(no_health_check())
            .status(WorkerStatus::Ready)
            .build(),
    );
    let (next, next_calls) = supplier(Some(bundle_rendering("next")), None).await;
    let app_context = under_remote_code([own, next]);

    let load = failed(&app_context, worker_job(Some(&jobs)));
    tokio::pin!(load);
    tokio::select! {
        () = entered.notified() => {}
        err = &mut load => panic!("load ended before GetTokenizer paused: {err}"),
    }

    std::fs::remove_file(&jobs).unwrap();
    release.notify_one();

    let error = load.await;
    assert!(
        error.contains("Failed to read chat template file"),
        "{error}"
    );
    assert!(error.contains(&jobs), "{error}");
    assert_eq!(next_calls.load(Ordering::SeqCst), 0);
    assert!(app_context.tokenizer_registry.get_by_name("m").is_none());
}

type TokenizerStream<T> = std::pin::Pin<Box<dyn futures::Stream<Item = Result<T, Status>> + Send>>;

#[derive(Default)]
struct CountingTokenizerEngine {
    calls: Arc<AtomicUsize>,
    bundle: Option<Arc<StreamBundle>>,
    expected_api_key: Option<String>,
    /// Set for an engine that takes `GetTokenizer`, says so here and never answers.
    never_answers: Option<mpsc::UnboundedSender<()>>,
    pause: Option<(Arc<Notify>, Arc<Notify>)>,
    error_status: Option<Status>,
}

#[tonic::async_trait]
impl TokenSpeedScheduler for CountingTokenizerEngine {
    type GenerateStream = TokenizerStream<ts::GenerateResponse>;
    type SubscribeKvEventsStream = TokenizerStream<common::KvEventBatch>;
    type GetTokenizerStream = TokenizerStream<common::GetTokenizerChunk>;

    async fn generate(
        &self,
        _request: Request<ts::GenerateRequest>,
    ) -> Result<Response<Self::GenerateStream>, Status> {
        Err(Status::unimplemented("test engine"))
    }

    async fn health_check(
        &self,
        _request: Request<ts::HealthCheckRequest>,
    ) -> Result<Response<ts::HealthCheckResponse>, Status> {
        Ok(Response::new(ts::HealthCheckResponse {
            healthy: true,
            message: "ok".to_string(),
        }))
    }

    async fn abort(
        &self,
        _request: Request<ts::AbortRequest>,
    ) -> Result<Response<ts::AbortResponse>, Status> {
        Err(Status::unimplemented("test engine"))
    }

    async fn get_model_info(
        &self,
        _request: Request<ts::GetModelInfoRequest>,
    ) -> Result<Response<ts::GetModelInfoResponse>, Status> {
        Err(Status::unimplemented("test engine"))
    }

    async fn get_server_info(
        &self,
        _request: Request<ts::GetServerInfoRequest>,
    ) -> Result<Response<ts::GetServerInfoResponse>, Status> {
        Err(Status::unimplemented("test engine"))
    }

    async fn get_loads(
        &self,
        _request: Request<ts::GetLoadsRequest>,
    ) -> Result<Response<ts::GetLoadsResponse>, Status> {
        Err(Status::unimplemented("test engine"))
    }

    async fn subscribe_kv_events(
        &self,
        _request: Request<common::SubscribeKvEventsRequest>,
    ) -> Result<Response<Self::SubscribeKvEventsStream>, Status> {
        Err(Status::unimplemented("test engine"))
    }

    async fn flush_cache(
        &self,
        _request: Request<common::FlushCacheRequest>,
    ) -> Result<Response<common::FlushCacheResponse>, Status> {
        Err(Status::unimplemented("test engine"))
    }

    async fn start_profile(
        &self,
        _request: Request<common::StartProfileRequest>,
    ) -> Result<Response<common::ProfileResponse>, Status> {
        Err(Status::unimplemented("test engine"))
    }

    async fn stop_profile(
        &self,
        _request: Request<common::StopProfileRequest>,
    ) -> Result<Response<common::ProfileResponse>, Status> {
        Err(Status::unimplemented("test engine"))
    }

    async fn get_tokenizer(
        &self,
        request: Request<common::GetTokenizerRequest>,
    ) -> Result<Response<Self::GetTokenizerStream>, Status> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        if let Some(asked) = &self.never_answers {
            let _ = asked.send(());
            return std::future::pending().await;
        }
        if let Some((entered, release)) = &self.pause {
            entered.notify_one();
            release.notified().await;
        }
        if let Some(status) = &self.error_status {
            return Err(status.clone());
        }
        if let Some(expected) = &self.expected_api_key {
            let expected_header = format!("Bearer {expected}");
            let authorized = request
                .metadata()
                .get("authorization")
                .and_then(|v| v.to_str().ok())
                == Some(expected_header.as_str());
            if !authorized {
                return Err(Status::unauthenticated("invalid api key"));
            }
        }
        let Some(bundle) = &self.bundle else {
            return Err(Status::unimplemented("no tokenizer bundle"));
        };
        let chunk = common::GetTokenizerChunk {
            data: bundle
                .read_bytes()
                .map_err(|err| Status::internal(err.to_string()))?,
            sha256: bundle.sha256.clone(),
        };
        Ok(Response::new(Box::pin(futures::stream::once(async move {
            Ok(chunk)
        }))))
    }
}

async fn spawn_tokenizer_engine(
    calls: Arc<AtomicUsize>,
    bundle: Option<Arc<StreamBundle>>,
    expected_api_key: Option<String>,
) -> (std::net::SocketAddr, tokio::task::JoinHandle<()>) {
    serve(CountingTokenizerEngine {
        calls,
        bundle,
        expected_api_key,
        never_answers: None,
        pause: None,
        error_status: None,
    })
    .await
}

async fn serve(
    engine: CountingTokenizerEngine,
) -> (std::net::SocketAddr, tokio::task::JoinHandle<()>) {
    let service = TokenSpeedSchedulerServer::new(engine);
    let router = tonic::transport::Server::builder().add_service(service);
    serve_on_loopback(router).await
}

/// Three workers take `GetTokenizer` and never answer, ahead of one that serves its bundle. Each
/// is given up after the client's silence bound, so the fourth is asked three bounds into the
/// step; kept for its whole call, each would push the fourth past the step's timeout. The clock
/// jumps one bound at a time, and only while a worker that never answers is the one asked: no
/// answer waits on a clock that jumps.
#[tokio::test]
async fn three_workers_that_never_answer_leave_the_fourth_its_turn() {
    use WorkerStatus::{Pending, Ready};

    let dir = test_support::tokenizer_dir();
    let bundle = Arc::new(bundle_of([(
        "tokenizer.json",
        std::fs::read_to_string(dir.path().join("tokenizer.json")).unwrap(),
    )]));
    let calls = Arc::new(AtomicUsize::new(0));
    let (asked, mut asked_in_vain) = mpsc::unbounded_channel();
    let workers = WorkerRegistry::new();
    let mut servers = Vec::new();
    // The ready workers are asked before the pending one, which serves the bundle.
    for status in [Ready, Ready, Ready, Pending] {
        let (addr, server) = serve(CountingTokenizerEngine {
            calls: Arc::clone(&calls),
            bundle: Some(Arc::clone(&bundle)),
            expected_api_key: None,
            never_answers: (status == Ready).then(|| asked.clone()),
            pause: None,
            error_status: None,
        })
        .await;
        servers.push(server);
        let worker = BasicWorkerBuilder::new(format!("grpc://{addr}"))
            .worker_type(WorkerType::Regular)
            .connection_mode(ConnectionMode::Grpc)
            .runtime_type(RuntimeType::TokenSpeed)
            .model(ModelCard::new("m"))
            .health_config(no_health_check())
            .status(status)
            .build();
        workers.register(Arc::new(worker)).unwrap();
    }
    let app_context = app_context(workers);

    let bound = tokenizer_bundle::MAX_STREAM_SILENCE;
    let fetch = fetch_tokenizer_from_worker(
        &app_context,
        "t",
        "m",
        None,
        false,
        tokio::time::Instant::now() + LOAD_STEP_TIMEOUT,
    );
    tokio::pin!(fetch);
    for worker in 1..=3 {
        tokio::select! {
            Some(()) = asked_in_vain.recv() => {}
            ended = &mut fetch => panic!("the fetch ended at worker {worker}: {:?}", ended.err()),
            () = tokio::time::sleep(Duration::from_secs(5)) => {
                panic!("{:?} into the fetch, worker {worker} is not asked", bound * (worker - 1))
            }
        }
        tokio::time::pause();
        tokio::time::advance(bound).await;
        tokio::time::resume();
    }
    let tokenizer = fetch.await.expect("the fourth worker serves its tokenizer");
    for server in servers {
        server.abort();
    }

    assert_eq!(tokenizer.token_to_id("hello"), Some(0));
    assert_eq!(calls.load(Ordering::SeqCst), 4);
}

#[test]
fn dp_ranks_of_one_engine_deduplicate_to_one_tokenizer_worker_preserving_ready_priority() {
    let workers = WorkerRegistry::new();
    for rank in 0..8 {
        let status = if rank == 0 {
            WorkerStatus::Pending
        } else {
            WorkerStatus::Ready
        };
        let worker = BasicWorkerBuilder::new("grpc://127.0.0.1:31020")
            .dp_config(rank, 8)
            .worker_type(WorkerType::Regular)
            .connection_mode(ConnectionMode::Grpc)
            .model(ModelCard::new("m"))
            .health_config(no_health_check())
            .status(status)
            .build();
        workers.register(Arc::new(worker)).unwrap();
    }
    for rank in 0..2 {
        let worker = BasicWorkerBuilder::new("grpc://127.0.0.1:31021")
            .dp_config(rank, 2)
            .worker_type(WorkerType::Regular)
            .connection_mode(ConnectionMode::Grpc)
            .model(ModelCard::new("m"))
            .health_config(no_health_check())
            .status(WorkerStatus::Pending)
            .build();
        workers.register(Arc::new(worker)).unwrap();
    }

    let selected = tokenizer_workers(&workers, "m");
    let summary: Vec<_> = selected
        .iter()
        .map(|worker| (worker.base_url().to_owned(), worker.status()))
        .collect();
    assert_eq!(
        summary,
        vec![
            ("grpc://127.0.0.1:31020".to_owned(), WorkerStatus::Ready),
            ("grpc://127.0.0.1:31021".to_owned(), WorkerStatus::Pending),
        ]
    );
}

#[tokio::test]
async fn dp_ranks_of_one_failing_engine_query_get_tokenizer_once_before_failover() {
    let failing_calls = Arc::new(AtomicUsize::new(0));
    let (failing_addr, failing_server) =
        spawn_tokenizer_engine(Arc::clone(&failing_calls), None, None).await;

    let dir = test_support::tokenizer_dir();
    let bundle = bundle_of([(
        "tokenizer.json",
        std::fs::read_to_string(dir.path().join("tokenizer.json")).unwrap(),
    )]);
    let serving_calls = Arc::new(AtomicUsize::new(0));
    let (serving_addr, serving_server) =
        spawn_tokenizer_engine(Arc::clone(&serving_calls), Some(Arc::new(bundle)), None).await;

    let workers = WorkerRegistry::new();
    for rank in 0..4 {
        let worker = BasicWorkerBuilder::new(format!("grpc://{failing_addr}"))
            .dp_config(rank, 4)
            .worker_type(WorkerType::Regular)
            .connection_mode(ConnectionMode::Grpc)
            .runtime_type(RuntimeType::TokenSpeed)
            .model(ModelCard::new("m"))
            .health_config(no_health_check())
            .status(WorkerStatus::Ready)
            .build();
        workers.register(Arc::new(worker)).unwrap();
    }
    let serving_worker = BasicWorkerBuilder::new(format!("grpc://{serving_addr}"))
        .worker_type(WorkerType::Regular)
        .connection_mode(ConnectionMode::Grpc)
        .runtime_type(RuntimeType::TokenSpeed)
        .model(ModelCard::new("m"))
        .health_config(no_health_check())
        .status(WorkerStatus::Pending)
        .build();
    workers.register(Arc::new(serving_worker)).unwrap();

    let tokenizer = fetch_tokenizer_from_worker(
        &app_context(workers),
        "t",
        "m",
        None,
        false,
        tokio::time::Instant::now() + LOAD_STEP_TIMEOUT,
    )
    .await
    .expect("failover to second engine should succeed");

    failing_server.abort();
    serving_server.abort();

    assert_eq!(tokenizer.token_to_id("hello"), Some(0));
    assert_eq!(failing_calls.load(Ordering::SeqCst), 1);
    assert_eq!(serving_calls.load(Ordering::SeqCst), 1);
}

#[test]
fn dp_ranks_with_distinct_runtime_or_api_key_remain_separate_tokenizer_workers() {
    let workers = WorkerRegistry::new();
    for (rank, runtime, key) in [
        (0, RuntimeType::TokenSpeed, "stale-key"),
        (1, RuntimeType::TokenSpeed, "stale-key"),
        (2, RuntimeType::TokenSpeed, "valid-key"),
        (3, RuntimeType::Sglang, "stale-key"),
    ] {
        let worker = BasicWorkerBuilder::new("grpc://127.0.0.1:31022")
            .dp_config(rank, 4)
            .worker_type(WorkerType::Regular)
            .connection_mode(ConnectionMode::Grpc)
            .runtime_type(runtime)
            .api_key(key)
            .model(ModelCard::new("m"))
            .health_config(no_health_check())
            .status(WorkerStatus::Ready)
            .build();
        workers.register(Arc::new(worker)).unwrap();
    }

    let selected = tokenizer_workers(&workers, "m");
    let summary: Vec<_> = selected
        .iter()
        .map(|worker| {
            (
                worker.metadata().spec.runtime_type,
                worker.api_key().map(String::as_str),
            )
        })
        .collect();
    assert_eq!(
        summary,
        vec![
            (RuntimeType::TokenSpeed, Some("stale-key")),
            (RuntimeType::TokenSpeed, Some("valid-key")),
            (RuntimeType::Sglang, Some("stale-key")),
        ]
    );
}

#[tokio::test]
async fn dp_ranks_with_different_api_keys_fail_over_to_working_rank() {
    let dir = test_support::tokenizer_dir();
    let bundle = bundle_of([(
        "tokenizer.json",
        std::fs::read_to_string(dir.path().join("tokenizer.json")).unwrap(),
    )]);
    let calls = Arc::new(AtomicUsize::new(0));
    let (addr, server) = spawn_tokenizer_engine(
        Arc::clone(&calls),
        Some(Arc::new(bundle)),
        Some("valid-key".to_string()),
    )
    .await;

    let workers = WorkerRegistry::new();
    for rank in 0..4 {
        let key = if rank == 3 { "valid-key" } else { "stale-key" };
        let worker = BasicWorkerBuilder::new(format!("grpc://{addr}"))
            .dp_config(rank, 4)
            .worker_type(WorkerType::Regular)
            .connection_mode(ConnectionMode::Grpc)
            .runtime_type(RuntimeType::TokenSpeed)
            .api_key(key)
            .model(ModelCard::new("m"))
            .health_config(no_health_check())
            .status(WorkerStatus::Ready)
            .build();
        workers.register(Arc::new(worker)).unwrap();
    }

    let tokenizer = fetch_tokenizer_from_worker(
        &app_context(workers),
        "t",
        "m",
        None,
        false,
        tokio::time::Instant::now() + LOAD_STEP_TIMEOUT,
    )
    .await
    .expect("failover to rank with valid key should succeed");

    server.abort();

    assert_eq!(tokenizer.token_to_id("hello"), Some(0));
    assert_eq!(calls.load(Ordering::SeqCst), 2);
}
