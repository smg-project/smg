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
use smg_worker::test_support::no_health_check;
use tonic::{Request, Response, Status};
use wfaas::WorkflowInstanceId;

use super::*;
use crate::{
    app_context::testing::app_context_for_tests,
    config::RouterConfig,
    observability::logging::test_support::{test_subscriber, TestSubscriber},
    routers::grpc::{
        backend_client::BasicWorkerBuilder, multimodal::HubEnv, test_engine::serve_on_loopback,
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
    let workers = WorkerRegistry::new();
    workers
        .register(Arc::new(
            BasicWorkerBuilder::new("grpc://worker:30000")
                .worker_type(WorkerType::Regular)
                .connection_mode(ConnectionMode::Grpc)
                .model(ModelCard::new("m"))
                .label("tokenizer_path", source)
                .health_config(no_health_check())
                .build(),
        ))
        .expect("register worker");
    let app_context = app_context(workers);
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

/// A worker's load for a model no live worker serves loads nothing: it
/// leaves no entry and no record.
#[tokio::test]
async fn a_workers_load_for_a_model_no_live_worker_serves_publishes_nothing() {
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
    let error = fetch_tokenizer_from_worker(&app_context(workers), "t", "m", None)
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

    install_bundle(&app_context, "t", "m", bundle, None)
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

/// A worker bundle of a tiktoken model beside a template file that does not
/// load registers where the gateway runs without remote code, as before the
/// Python renderer; with remote code the load fails on it.
#[test]
fn a_tiktoken_bundle_beside_a_template_that_does_not_load_registers_without_remote_code() {
    let bundle = bundle_of([
        ("tiktoken.model", "YQ== 0\nYg== 1\n".to_owned()),
        ("tokenizer_config.json", "{}".to_owned()),
        ("chat_template.json", "{ not json".to_owned()),
    ]);

    let released = load_tokenizer_from_bundle(&bundle, None, false);

    assert!(released.is_ok(), "{:?}", released.err());
    assert!(load_tokenizer_from_bundle(&bundle, None, true).is_err());
}

type TokenizerStream<T> = std::pin::Pin<Box<dyn futures::Stream<Item = Result<T, Status>> + Send>>;

struct CountingTokenizerEngine {
    calls: Arc<AtomicUsize>,
    bundle: Option<Arc<StreamBundle>>,
    expected_api_key: Option<String>,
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
    let service = TokenSpeedSchedulerServer::new(CountingTokenizerEngine {
        calls,
        bundle,
        expected_api_key,
    });
    let router = tonic::transport::Server::builder().add_service(service);
    serve_on_loopback(router).await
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

    let tokenizer = fetch_tokenizer_from_worker(&app_context(workers), "t", "m", None)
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

    let tokenizer = fetch_tokenizer_from_worker(&app_context(workers), "t", "m", None)
        .await
        .expect("failover to rank with valid key should succeed");

    server.abort();

    assert_eq!(tokenizer.token_to_id("hello"), Some(0));
    assert_eq!(calls.load(Ordering::SeqCst), 2);
}

fn worker_request(
    name: &str,
    source: &str,
    chat_template_path: Option<String>,
) -> TokenizerConfigRequest {
    TokenizerConfigRequest {
        id: TokenizerRegistry::generate_id(),
        name: name.to_string(),
        source: source.to_string(),
        chat_template_path,
        cache_config: None,
        fail_on_duplicate: false,
        for_worker: true,
    }
}

/// #13192: when the registered worker's source fails while a live peer has a
/// working source, worker autoload loads from the peer and publishes the
/// winning source atomically under the per-name lock.
#[tokio::test]
async fn worker_autoload_falls_back_to_live_peer_source_and_records_winning_source() {
    let peer_dir = test_support::tokenizer_dir();
    let peer_source = peer_dir.path().to_str().unwrap().to_string();

    let workers = WorkerRegistry::new();
    workers
        .register(Arc::new(
            BasicWorkerBuilder::new("tcp://127.0.0.1:31030")
                .worker_type(WorkerType::Regular)
                .connection_mode(ConnectionMode::Zmq)
                .model(ModelCard::new("m"))
                .label("tokenizer_path", "/no/such/primary")
                .health_config(no_health_check())
                .status(WorkerStatus::Ready)
                .build(),
        ))
        .unwrap();
    workers
        .register(Arc::new(
            BasicWorkerBuilder::new("tcp://127.0.0.1:31031")
                .worker_type(WorkerType::Regular)
                .connection_mode(ConnectionMode::Zmq)
                .model(ModelCard::new("m"))
                .label("tokenizer_path", &peer_source)
                .health_config(no_health_check())
                .status(WorkerStatus::Ready)
                .build(),
        ))
        .unwrap();

    let app_context = app_context(workers);
    let entry = registered(&app_context, worker_request("m", "/no/such/primary", None)).await;
    assert_eq!(entry.source, peer_source);
    assert_eq!(entry.tokenizer.token_to_id("hello"), Some(0));
    assert!(app_context.worker_loaded_tokenizers.contains(&entry.id));
}

/// #13192: where the job's template rejects every bundle, the bundles are
/// asked for again with each other live worker's own chat template.
#[tokio::test]
async fn worker_autoload_tries_the_bundles_with_each_live_workers_own_chat_template() {
    let dir = test_support::tokenizer_dir();
    let bundle = Arc::new(bundle_of([
        (
            "tokenizer.json",
            std::fs::read_to_string(dir.path().join("tokenizer.json")).unwrap(),
        ),
        (
            "tokenizer_config.json",
            serde_json::json!({"chat_template": "bundle_default"}).to_string(),
        ),
    ]));

    let templates = tempfile::tempdir().unwrap();
    let peer_b_template = templates.path().join("peer_b.jinja");
    std::fs::write(&peer_b_template, "peer_b: {{ messages[0]['content'] }}").unwrap();
    let peer_b_template = peer_b_template.to_str().unwrap().to_string();

    let calls_a = Arc::new(AtomicUsize::new(0));
    let (addr_a, server_a) =
        spawn_tokenizer_engine(Arc::clone(&calls_a), Some(Arc::clone(&bundle)), None).await;
    let calls_b = Arc::new(AtomicUsize::new(0));
    let (addr_b, server_b) =
        spawn_tokenizer_engine(Arc::clone(&calls_b), Some(Arc::clone(&bundle)), None).await;

    let workers = WorkerRegistry::new();
    workers
        .register(Arc::new(
            BasicWorkerBuilder::new(format!("grpc://{addr_a}"))
                .worker_type(WorkerType::Regular)
                .connection_mode(ConnectionMode::Grpc)
                .runtime_type(RuntimeType::TokenSpeed)
                .model(ModelCard::new("m").with_chat_template("/peer-only/missing.jinja"))
                .label("tokenizer_path", "/no/such/peer-a")
                .health_config(no_health_check())
                .status(WorkerStatus::Ready)
                .build(),
        ))
        .unwrap();
    workers
        .register(Arc::new(
            BasicWorkerBuilder::new(format!("grpc://{addr_b}"))
                .worker_type(WorkerType::Regular)
                .connection_mode(ConnectionMode::Grpc)
                .runtime_type(RuntimeType::TokenSpeed)
                .model(ModelCard::new("m").with_chat_template(peer_b_template))
                .label("tokenizer_path", "/no/such/peer-b")
                .health_config(no_health_check())
                .status(WorkerStatus::Pending)
                .build(),
        ))
        .unwrap();

    let app_context = app_context(workers);
    let entry = registered(
        &app_context,
        worker_request(
            "m",
            "/no/such/peer-a",
            Some("/peer-only/missing.jinja".to_string()),
        ),
    )
    .await;

    server_a.abort();
    server_b.abort();

    assert_eq!(rendered(&entry), "peer_b: hi");
    assert_eq!(entry.source, "/no/such/peer-b");
    // Both are asked with the job's template; the first then serves the peer's.
    assert_eq!(calls_a.load(Ordering::SeqCst), 2);
    assert_eq!(calls_b.load(Ordering::SeqCst), 1);
}

/// Removing the model's live workers during an in-flight worker load cancels
/// the attempt immediately without moving to later candidates or publishing.
#[tokio::test]
async fn removing_the_last_worker_during_a_load_stops_the_attempt() {
    use tokio::io::AsyncReadExt;

    const REMOVED_REPO: &str = "cell/removed-during-load";
    let home = tempfile::tempdir().unwrap();
    let hub = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let endpoint = format!("http://{}", hub.local_addr().unwrap());
    let _env = HubEnv::set(home.path(), &endpoint).await;

    let working_dir = test_support::tokenizer_dir();
    let workers = WorkerRegistry::new();
    let id_a = workers
        .register(Arc::new(
            BasicWorkerBuilder::new("tcp://127.0.0.1:31050")
                .worker_type(WorkerType::Regular)
                .connection_mode(ConnectionMode::Zmq)
                .model(ModelCard::new("m"))
                .label("tokenizer_path", REMOVED_REPO)
                .health_config(no_health_check())
                .status(WorkerStatus::Ready)
                .build(),
        ))
        .unwrap();
    let id_b = workers
        .register(Arc::new(
            BasicWorkerBuilder::new("tcp://127.0.0.1:31051")
                .worker_type(WorkerType::Regular)
                .connection_mode(ConnectionMode::Zmq)
                .model(ModelCard::new("m"))
                .label("tokenizer_path", working_dir.path().to_str().unwrap())
                .health_config(no_health_check())
                .status(WorkerStatus::Ready)
                .build(),
        ))
        .unwrap();

    let app_context = app_context(workers);
    let mut context = WorkflowContext::new(
        WorkflowInstanceId::new(),
        create_tokenizer_workflow_data(
            worker_request("m", REMOVED_REPO, None),
            Arc::clone(&app_context),
        ),
    );
    let mut step = Box::pin(LoadTokenizerStep.execute(&mut context));

    let request_for_repo = async {
        loop {
            let (mut socket, _) = hub.accept().await.unwrap();
            let mut head = [0; 1024];
            let read = socket.read(&mut head).await.unwrap_or(0);
            if String::from_utf8_lossy(&head[..read]).contains(REMOVED_REPO) {
                break socket;
            }
        }
    };
    let mut asked = tokio::select! {
        socket = request_for_repo => socket,
        ended = &mut step => panic!("the step ended before the Hub was asked: {ended:?}"),
    };

    app_context.worker_registry.remove(&id_a);
    app_context.worker_registry.remove(&id_b);

    let outcome = tokio::time::timeout(Duration::from_secs(2), &mut step)
        .await
        .expect("removing the last worker must stop the load attempt immediately")
        .expect("unserved worker load finishes without failing");
    assert_eq!(outcome, StepResult::Success);

    let mut rest = Vec::new();
    assert!(
        tokio::time::timeout(Duration::from_secs(2), asked.read_to_end(&mut rest))
            .await
            .is_ok(),
        "stopped load must close its Hub request"
    );
    assert!(app_context.tokenizer_registry.get_by_name("m").is_none());
    assert!(app_context.worker_loaded_tokenizers.is_empty());
}

/// With `--trust-remote-code`, a `ChatTemplateLoadError` on a live source skips
/// the bundles: with no other source to load, the attempt answers that error.
#[tokio::test]
async fn worker_autoload_keeps_chat_template_load_error_terminal_with_trust_remote_code() {
    let broken_dir = test_support::tokenizer_dir();
    std::fs::write(
        broken_dir.path().join("chat_template.jinja"),
        [0xff_u8, 0xfe],
    )
    .unwrap();
    let working_dir = test_support::tokenizer_dir();

    let bundle = Arc::new(bundle_of([(
        "tokenizer.json",
        std::fs::read_to_string(working_dir.path().join("tokenizer.json")).unwrap(),
    )]));
    let calls = Arc::new(AtomicUsize::new(0));
    let (addr, server) = spawn_tokenizer_engine(Arc::clone(&calls), Some(bundle), None).await;

    let workers = WorkerRegistry::new();
    workers
        .register(Arc::new(
            BasicWorkerBuilder::new("tcp://127.0.0.1:31059")
                .worker_type(WorkerType::Regular)
                .connection_mode(ConnectionMode::Zmq)
                .model(ModelCard::new("m"))
                .label("tokenizer_path", "/no/such/first")
                .health_config(no_health_check())
                .status(WorkerStatus::Ready)
                .build(),
        ))
        .unwrap();
    workers
        .register(Arc::new(
            BasicWorkerBuilder::new("tcp://127.0.0.1:31060")
                .worker_type(WorkerType::Regular)
                .connection_mode(ConnectionMode::Zmq)
                .model(ModelCard::new("m"))
                .label("tokenizer_path", broken_dir.path().to_str().unwrap())
                .health_config(no_health_check())
                .status(WorkerStatus::Ready)
                .build(),
        ))
        .unwrap();
    workers
        .register(Arc::new(
            BasicWorkerBuilder::new(format!("grpc://{addr}"))
                .worker_type(WorkerType::Regular)
                .connection_mode(ConnectionMode::Grpc)
                .runtime_type(RuntimeType::TokenSpeed)
                .model(ModelCard::new("m"))
                .health_config(no_health_check())
                .status(WorkerStatus::Pending)
                .build(),
        ))
        .unwrap();

    let mut cfg = RouterConfig::builder()
        .round_robin_policy()
        .build_unchecked();
    cfg.trust_remote_code = true;
    let app_context = app_context_for_tests(cfg, Arc::new(workers));
    let mut context = WorkflowContext::new(
        WorkflowInstanceId::new(),
        create_tokenizer_workflow_data(
            worker_request("m", broken_dir.path().to_str().unwrap(), None),
            Arc::clone(&app_context),
        ),
    );

    let err = LoadTokenizerStep
        .execute(&mut context)
        .await
        .expect_err("broken template under --trust-remote-code must stay terminal")
        .to_string();
    server.abort();

    assert!(err.contains("chat template"), "{err}");
    assert!(!err.contains("remotely from worker"), "{err}");
    assert!(app_context.tokenizer_registry.get_by_name("m").is_none());
    assert_eq!(calls.load(Ordering::SeqCst), 0);
}

/// #13232: a queued worker autoload job resolves live workers after acquiring
/// the per-name loading lock, publishing the in-place replacement's source
/// instead of the superseded registration's snapshot.
#[tokio::test]
async fn queued_worker_autoload_uses_live_replacement_source_under_lock() {
    let old_dir = test_support::tokenizer_dir();
    let new_dir = test_support::tokenizer_dir();
    let old_source = old_dir.path().to_str().unwrap().to_string();
    let new_source = new_dir.path().to_str().unwrap().to_string();

    let workers = WorkerRegistry::new();
    let worker_id = workers
        .register(Arc::new(
            BasicWorkerBuilder::new("tcp://127.0.0.1:31070")
                .worker_type(WorkerType::Regular)
                .connection_mode(ConnectionMode::Zmq)
                .model(ModelCard::new("m"))
                .label("tokenizer_path", &old_source)
                .health_config(no_health_check())
                .status(WorkerStatus::Ready)
                .build(),
        ))
        .unwrap();

    use tokio::sync::oneshot;

    let app_context = app_context(workers);
    let (held_tx, held_rx) = oneshot::channel();
    let (release_tx, release_rx) = oneshot::channel();
    let holder = {
        let registry = Arc::clone(&app_context.tokenizer_registry);
        #[expect(
            clippy::disallowed_methods,
            reason = "the test awaits the task it spawns"
        )]
        tokio::spawn(async move {
            registry
                .load("holder", "m", "/holder", || async move {
                    held_tx.send(()).unwrap();
                    release_rx.await.unwrap();
                    Err::<Arc<dyn Tokenizer>, String>("earlier load failed".to_string())
                })
                .await
        })
    };
    held_rx.await.unwrap();

    let queued = {
        let app_context = Arc::clone(&app_context);
        let old_source = old_source.clone();
        #[expect(
            clippy::disallowed_methods,
            reason = "the test awaits the task it spawns"
        )]
        tokio::spawn(async move {
            registered(&app_context, worker_request("m", &old_source, None)).await
        })
    };
    for _ in 0..32 {
        tokio::task::yield_now().await;
    }

    assert!(app_context.worker_registry.replace(
        &worker_id,
        Arc::new(
            BasicWorkerBuilder::new("tcp://127.0.0.1:31070")
                .worker_type(WorkerType::Regular)
                .connection_mode(ConnectionMode::Zmq)
                .model(ModelCard::new("m"))
                .label("tokenizer_path", &new_source)
                .health_config(no_health_check())
                .status(WorkerStatus::Ready)
                .build(),
        ),
    ));

    release_tx.send(()).unwrap();
    assert!(holder.await.unwrap().is_err());
    let entry = queued.await.unwrap();
    assert_eq!(entry.source, new_source);
}

/// Imported workers fall back to `router_config.chat_template` when their card
/// names a peer-only path absent locally, while local workers preserve their
/// card template even when absent.
#[tokio::test]
async fn worker_autoload_respects_imported_vs_local_chat_template_precedence() {
    let dir = test_support::tokenizer_dir();
    let source = dir.path().to_str().unwrap().to_string();
    let templates = tempfile::tempdir().unwrap();
    let router_tpl = templates.path().join("router.jinja");
    std::fs::write(&router_tpl, "router: {{ messages[0]['content'] }}").unwrap();
    let router_tpl = router_tpl.to_str().unwrap().to_string();

    // Imported (mesh) worker with a peer-only missing card template falls back
    // to router_config.chat_template; one whose card template exists locally
    // keeps its card template over router_config.
    let imported_workers = WorkerRegistry::new();
    let mut spec = smg_worker::worker::WorkerSpec::new("grpc://peer-host:31080");
    spec.connection_mode = ConnectionMode::Grpc;
    spec.models = smg_worker::worker::WorkerModels::Single(Box::new(
        ModelCard::new("m").with_chat_template("/peer-only/missing.jinja"),
    ));
    spec.labels
        .insert("tokenizer_path".to_string(), source.clone());
    imported_workers.on_remote_worker_state(&smg_worker::registry::RemoteWorkerState {
        worker_id: "peer-m".to_string(),
        model_id: "m".to_string(),
        url: spec.url.clone(),
        health: true,
        version: 1,
        spec: serde_json::to_vec(&spec).unwrap(),
    });
    let mut imported_cfg = RouterConfig::builder()
        .round_robin_policy()
        .build_unchecked();
    imported_cfg.chat_template = Some(router_tpl.clone());
    let imported_ctx = app_context_for_tests(imported_cfg, Arc::new(imported_workers));
    let entry = registered(
        &imported_ctx,
        worker_request("m", &source, Some("/peer-only/missing.jinja".to_string())),
    )
    .await;
    assert_eq!(rendered(&entry), "router: hi");

    let shared_tpl = templates.path().join("shared.jinja");
    std::fs::write(&shared_tpl, "shared: {{ messages[0]['content'] }}").unwrap();
    let shared_tpl = shared_tpl.to_str().unwrap().to_string();
    let imported_existing_workers = WorkerRegistry::new();
    let mut existing_spec = smg_worker::worker::WorkerSpec::new("grpc://peer-host:31082");
    existing_spec.connection_mode = ConnectionMode::Grpc;
    existing_spec.models = smg_worker::worker::WorkerModels::Single(Box::new(
        ModelCard::new("m").with_chat_template(&shared_tpl),
    ));
    existing_spec
        .labels
        .insert("tokenizer_path".to_string(), source.clone());
    imported_existing_workers.on_remote_worker_state(&smg_worker::registry::RemoteWorkerState {
        worker_id: "peer-m-shared".to_string(),
        model_id: "m".to_string(),
        url: existing_spec.url.clone(),
        health: true,
        version: 1,
        spec: serde_json::to_vec(&existing_spec).unwrap(),
    });
    let mut existing_cfg = RouterConfig::builder()
        .round_robin_policy()
        .build_unchecked();
    existing_cfg.chat_template = Some(router_tpl.clone());
    let existing_ctx = app_context_for_tests(existing_cfg, Arc::new(imported_existing_workers));
    let entry = registered(
        &existing_ctx,
        worker_request("m", &source, Some(shared_tpl)),
    )
    .await;
    assert_eq!(rendered(&entry), "shared: hi");

    // Local worker with a missing card template does NOT silently fall back to router_config.
    let local_workers = WorkerRegistry::new();
    local_workers
        .register(Arc::new(
            BasicWorkerBuilder::new("tcp://127.0.0.1:31081")
                .worker_type(WorkerType::Regular)
                .connection_mode(ConnectionMode::Zmq)
                .model(ModelCard::new("m").with_chat_template("/local-missing.jinja"))
                .label("tokenizer_path", &source)
                .health_config(no_health_check())
                .status(WorkerStatus::Ready)
                .build(),
        ))
        .unwrap();
    let mut local_cfg = RouterConfig::builder()
        .round_robin_policy()
        .build_unchecked();
    local_cfg.chat_template = Some(router_tpl);
    let local_ctx = app_context_for_tests(local_cfg, Arc::new(local_workers));
    let mut context = WorkflowContext::new(
        WorkflowInstanceId::new(),
        create_tokenizer_workflow_data(
            worker_request("m", &source, Some("/local-missing.jinja".to_string())),
            Arc::clone(&local_ctx),
        ),
    );
    assert!(
        LoadTokenizerStep.execute(&mut context).await.is_err(),
        "local worker card template must not silently fall back to router_config"
    );
}

/// A ZMQ worker serving `card`, before its labels and status.
fn zmq_worker(port: u16, card: ModelCard) -> BasicWorkerBuilder {
    BasicWorkerBuilder::new(format!("tcp://127.0.0.1:{port}"))
        .worker_type(WorkerType::Regular)
        .connection_mode(ConnectionMode::Zmq)
        .model(card)
        .health_config(no_health_check())
}

/// A worker job's own source loads where no live worker names one. Where they
/// name others the job is superseded: its source is not tried, even if theirs fail.
#[tokio::test]
async fn worker_autoload_tries_the_jobs_own_source_unless_live_workers_name_others() {
    let dir = test_support::tokenizer_dir();
    let own_source = dir.path().to_str().unwrap();

    let unnamed = WorkerRegistry::new();
    unnamed
        .register(Arc::new(
            zmq_worker(31090, ModelCard::new("m"))
                .status(WorkerStatus::Ready)
                .build(),
        ))
        .unwrap();
    let unnamed = app_context(unnamed);
    let entry = registered(&unnamed, worker_request("m", own_source, None)).await;
    assert_eq!(entry.source, own_source);
    assert!(unnamed.worker_loaded_tokenizers.contains(&entry.id));

    let named = WorkerRegistry::new();
    named
        .register(Arc::new(
            zmq_worker(31091, ModelCard::new("m"))
                .label("tokenizer_path", "/no/such/live")
                .status(WorkerStatus::Ready)
                .build(),
        ))
        .unwrap();
    let named = app_context(named);
    let mut context = WorkflowContext::new(
        WorkflowInstanceId::new(),
        create_tokenizer_workflow_data(worker_request("m", own_source, None), Arc::clone(&named)),
    );
    let error = LoadTokenizerStep
        .execute(&mut context)
        .await
        .expect_err("the live worker's source does not load")
        .to_string();
    assert!(error.contains("/no/such/live"), "{error}");
    assert!(named.tokenizer_registry.get_by_name("m").is_none());
}

/// With `--trust-remote-code`, a ready peer whose chat template cannot be
/// read does not hold a new worker's load of its own source and template.
#[tokio::test]
async fn worker_autoload_loads_a_working_source_behind_a_peers_unreadable_chat_template() {
    let dir = test_support::tokenizer_dir();
    let source = dir.path().to_str().unwrap();

    let workers = WorkerRegistry::new();
    workers
        .register(Arc::new(
            zmq_worker(
                31092,
                ModelCard::new("m").with_chat_template("/templates/gone.jinja"),
            )
            .status(WorkerStatus::Ready)
            .build(),
        ))
        .unwrap();
    workers
        .register(Arc::new(
            zmq_worker(31093, ModelCard::new("m"))
                .status(WorkerStatus::Pending)
                .build(),
        ))
        .unwrap();

    let mut cfg = RouterConfig::builder()
        .round_robin_policy()
        .build_unchecked();
    cfg.trust_remote_code = true;
    cfg.model_path = Some(source.to_string());
    let app_context = app_context_for_tests(cfg, Arc::new(workers));

    let entry = registered(&app_context, worker_request("m", source, None)).await;
    assert_eq!(entry.source, source);
    assert_eq!(entry.tokenizer.token_to_id("hello"), Some(0));
}

/// A worker leaving during a load cancels it only when it was the model's
/// last: with another still live, the load in flight runs on and publishes.
#[tokio::test]
async fn removing_one_of_two_workers_during_a_load_still_publishes() {
    let dir = test_support::tokenizer_dir();
    let source = dir.path().to_str().unwrap();

    let workers = WorkerRegistry::new();
    workers
        .register(Arc::new(
            zmq_worker(31094, ModelCard::new("m"))
                .label("tokenizer_path", source)
                .status(WorkerStatus::Ready)
                .build(),
        ))
        .unwrap();
    let leaving = workers
        .register(Arc::new(
            zmq_worker(31095, ModelCard::new("m"))
                .status(WorkerStatus::Pending)
                .build(),
        ))
        .unwrap();

    let app_context = app_context(workers);
    let mut context = WorkflowContext::new(
        WorkflowInstanceId::new(),
        create_tokenizer_workflow_data(worker_request("m", source, None), Arc::clone(&app_context)),
    );
    let mut step = Box::pin(LoadTokenizerStep.execute(&mut context));
    assert!(
        futures::poll!(step.as_mut()).is_pending(),
        "the load is in flight"
    );
    app_context.worker_registry.remove(&leaving);

    assert_eq!(step.await.expect("the load runs on"), StepResult::Success);
    let entry = app_context
        .tokenizer_registry
        .get_by_name("m")
        .expect("the remaining worker's source publishes");
    assert_eq!(entry.source, source);
}

/// The live workers' sources are tried ready before pending and local before
/// imported, whatever order the workers registered in.
#[tokio::test]
async fn worker_autoload_tries_ready_and_local_sources_first() {
    let dirs = [(); 3].map(|()| test_support::tokenizer_dir());
    let [imported_ready, local_pending, local_ready] =
        dirs.each_ref().map(|dir| dir.path().to_str().unwrap());

    let workers = WorkerRegistry::new();
    let mut spec = smg_worker::worker::WorkerSpec::new("grpc://peer-host:31096");
    spec.connection_mode = ConnectionMode::Grpc;
    spec.models = smg_worker::worker::WorkerModels::Single(Box::new(ModelCard::new("m")));
    spec.labels
        .insert("tokenizer_path".to_string(), imported_ready.to_string());
    workers.on_remote_worker_state(&smg_worker::registry::RemoteWorkerState {
        worker_id: "peer-m".to_string(),
        model_id: "m".to_string(),
        url: spec.url.clone(),
        health: true,
        version: 1,
        spec: serde_json::to_vec(&spec).unwrap(),
    });
    for (port, source, status) in [
        (31097, local_pending, WorkerStatus::Pending),
        (31098, local_ready, WorkerStatus::Ready),
    ] {
        workers
            .register(Arc::new(
                zmq_worker(port, ModelCard::new("m"))
                    .label("tokenizer_path", source)
                    .status(status)
                    .build(),
            ))
            .unwrap();
    }

    let app_context = app_context(workers);
    let entry = registered(
        &app_context,
        worker_request("m", "/no/such/superseded", None),
    )
    .await;
    assert_eq!(entry.source, local_ready);
}

/// With `--trust-remote-code`, a worker's own source loads untrusted: only
/// the source the gateway started with may run checkpoint code.
#[tokio::test]
async fn worker_autoload_trusts_the_startup_source_alone() {
    let (startup_dir, own_dir) = (test_support::tokenizer_dir(), test_support::tokenizer_dir());
    let startup = startup_dir.path().to_str().unwrap();
    let own = own_dir.path().to_str().unwrap();

    let workers = WorkerRegistry::new();
    workers
        .register(Arc::new(
            zmq_worker(31099, ModelCard::new("names-its-own"))
                .label("tokenizer_path", own)
                .status(WorkerStatus::Ready)
                .build(),
        ))
        .unwrap();
    workers
        .register(Arc::new(
            zmq_worker(31100, ModelCard::new("names-none"))
                .status(WorkerStatus::Ready)
                .build(),
        ))
        .unwrap();
    let mut cfg = RouterConfig::builder()
        .round_robin_policy()
        .build_unchecked();
    cfg.trust_remote_code = true;
    cfg.tokenizer_path = Some(startup.to_string());
    let app_context = app_context_for_tests(cfg, Arc::new(workers));

    let entry = registered(&app_context, worker_request("names-its-own", own, None)).await;
    let untrusted = load_from_source(own, None, Some(false)).await.unwrap();
    assert!(
        Arc::ptr_eq(&entry.tokenizer, &untrusted),
        "a worker's own source loads untrusted"
    );

    let entry = registered(&app_context, worker_request("names-none", startup, None)).await;
    let trusted = load_from_source(startup, None, Some(true)).await.unwrap();
    assert!(
        Arc::ptr_eq(&entry.tokenizer, &trusted),
        "the startup source loads trusted"
    );
}

/// A worker's load wraps its tokenizer in the cache its request asks for.
#[tokio::test]
async fn worker_autoload_wraps_its_tokenizer_in_the_cache_asked_for() {
    let dir = test_support::tokenizer_dir();
    let source = dir.path().to_str().unwrap();

    let workers = WorkerRegistry::new();
    workers
        .register(Arc::new(
            zmq_worker(31101, ModelCard::new("m"))
                .label("tokenizer_path", source)
                .status(WorkerStatus::Ready)
                .build(),
        ))
        .unwrap();
    let app_context = app_context(workers);
    let cached = TokenizerConfigRequest {
        cache_config: Some(TokenizerCacheConfig {
            enable_l0: true,
            l0_max_entries: 16,
            l0_max_memory: 1 << 20,
            enable_l1: false,
            l1_max_memory: 0,
        }),
        ..worker_request("m", source, None)
    };

    let entry = registered(&app_context, cached).await;
    assert!(entry
        .tokenizer
        .as_any()
        .downcast_ref::<CachedTokenizer>()
        .is_some());
}

/// A ready peer whose source stalls does not hold a new worker's load: the
/// job's own source loads, and the peer's is never asked for.
#[tokio::test]
async fn worker_autoload_loads_its_own_source_ahead_of_a_ready_peers_stalled_one() {
    use tokio::io::AsyncReadExt;

    const PEER_REPO: &str = "cell/stalled-peer-source";
    let home = tempfile::tempdir().unwrap();
    let hub = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let endpoint = format!("http://{}", hub.local_addr().unwrap());
    let _env = HubEnv::set(home.path(), &endpoint).await;

    let dir = test_support::tokenizer_dir();
    let own_source = dir.path().to_str().unwrap();
    let workers = WorkerRegistry::new();
    workers
        .register(Arc::new(
            zmq_worker(31102, ModelCard::new("m"))
                .label("tokenizer_path", PEER_REPO)
                .status(WorkerStatus::Ready)
                .build(),
        ))
        .unwrap();
    workers
        .register(Arc::new(
            zmq_worker(31103, ModelCard::new("m"))
                .label("tokenizer_path", own_source)
                .status(WorkerStatus::Pending)
                .build(),
        ))
        .unwrap();

    let app_context = app_context(workers);
    let mut context = WorkflowContext::new(
        WorkflowInstanceId::new(),
        create_tokenizer_workflow_data(
            worker_request("m", own_source, None),
            Arc::clone(&app_context),
        ),
    );
    let asked_for_the_peers_source = async {
        loop {
            let (mut socket, _) = hub.accept().await.unwrap();
            let mut head = [0; 1024];
            let read = socket.read(&mut head).await.unwrap_or(0);
            if String::from_utf8_lossy(&head[..read]).contains(PEER_REPO) {
                break;
            }
        }
    };
    let ended = tokio::select! {
        ended = LoadTokenizerStep.execute(&mut context) => ended,
        () = asked_for_the_peers_source => {
            panic!("the peer's stalled source was asked for ahead of the job's own")
        }
    };

    assert_eq!(
        ended.expect("the job's own source loads"),
        StepResult::Success
    );
    let entry = app_context.tokenizer_registry.get_by_name("m").unwrap();
    assert_eq!(entry.source, own_source);
}

/// Where the job's own source fails, a supplier's bundle is installed with
/// the job's template, as on main, though the supplier's own cannot be read.
#[tokio::test]
async fn worker_autoload_installs_a_bundle_with_the_jobs_template_first() {
    let dir = test_support::tokenizer_dir();
    let bundle = Arc::new(bundle_of([
        (
            "tokenizer.json",
            std::fs::read_to_string(dir.path().join("tokenizer.json")).unwrap(),
        ),
        (
            "tokenizer_config.json",
            serde_json::json!({"chat_template": "bundle_default"}).to_string(),
        ),
    ]));
    let calls = Arc::new(AtomicUsize::new(0));
    let (addr, server) = spawn_tokenizer_engine(Arc::clone(&calls), Some(bundle), None).await;

    let workers = WorkerRegistry::new();
    workers
        .register(Arc::new(
            BasicWorkerBuilder::new(format!("grpc://{addr}"))
                .worker_type(WorkerType::Regular)
                .connection_mode(ConnectionMode::Grpc)
                .runtime_type(RuntimeType::TokenSpeed)
                .model(ModelCard::new("m").with_chat_template("/templates/gone.jinja"))
                .health_config(no_health_check())
                .status(WorkerStatus::Ready)
                .build(),
        ))
        .unwrap();
    workers
        .register(Arc::new(
            zmq_worker(31104, ModelCard::new("m"))
                .label("tokenizer_path", "/no/such/own")
                .status(WorkerStatus::Pending)
                .build(),
        ))
        .unwrap();

    let app_context = app_context(workers);
    let entry = registered(&app_context, worker_request("m", "/no/such/own", None)).await;
    server.abort();

    assert_eq!(rendered(&entry), "bundle_default");
    assert_eq!(entry.source, "/no/such/own");
    assert_eq!(calls.load(Ordering::SeqCst), 1);
}

/// With `--trust-remote-code`, a chat template of the job's own source that
/// does not load skips the bundles and leaves the other live sources their turn.
#[tokio::test]
async fn worker_autoload_tries_the_other_live_sources_past_an_unloadable_chat_template() {
    let broken_dir = test_support::tokenizer_dir();
    std::fs::write(
        broken_dir.path().join("chat_template.jinja"),
        [0xff_u8, 0xfe],
    )
    .unwrap();
    let working_dir = test_support::tokenizer_dir();
    let working_source = working_dir.path().to_str().unwrap();

    let bundle = Arc::new(bundle_of([(
        "tokenizer.json",
        std::fs::read_to_string(working_dir.path().join("tokenizer.json")).unwrap(),
    )]));
    let calls = Arc::new(AtomicUsize::new(0));
    let (addr, server) = spawn_tokenizer_engine(Arc::clone(&calls), Some(bundle), None).await;

    let workers = WorkerRegistry::new();
    workers
        .register(Arc::new(
            zmq_worker(31105, ModelCard::new("m"))
                .label("tokenizer_path", broken_dir.path().to_str().unwrap())
                .status(WorkerStatus::Ready)
                .build(),
        ))
        .unwrap();
    workers
        .register(Arc::new(
            BasicWorkerBuilder::new(format!("grpc://{addr}"))
                .worker_type(WorkerType::Regular)
                .connection_mode(ConnectionMode::Grpc)
                .runtime_type(RuntimeType::TokenSpeed)
                .model(ModelCard::new("m"))
                .health_config(no_health_check())
                .status(WorkerStatus::Ready)
                .build(),
        ))
        .unwrap();
    workers
        .register(Arc::new(
            zmq_worker(31106, ModelCard::new("m"))
                .label("tokenizer_path", working_source)
                .status(WorkerStatus::Pending)
                .build(),
        ))
        .unwrap();

    let mut cfg = RouterConfig::builder()
        .round_robin_policy()
        .build_unchecked();
    cfg.trust_remote_code = true;
    let app_context = app_context_for_tests(cfg, Arc::new(workers));
    let own_source = broken_dir.path().to_str().unwrap();
    let entry = registered(&app_context, worker_request("m", own_source, None)).await;
    server.abort();

    assert_eq!(entry.source, working_source);
    assert_eq!(calls.load(Ordering::SeqCst), 0);
}

/// With `--trust-remote-code`, a source that is only missing still falls back
/// to the bundles: what skips them is a chat template that does not load.
#[tokio::test]
async fn worker_autoload_falls_back_to_the_bundles_from_a_missing_source_with_trust_remote_code() {
    let dir = test_support::tokenizer_dir();
    let bundle = Arc::new(bundle_of([(
        "tokenizer.json",
        std::fs::read_to_string(dir.path().join("tokenizer.json")).unwrap(),
    )]));
    let calls = Arc::new(AtomicUsize::new(0));
    let (addr, server) = spawn_tokenizer_engine(Arc::clone(&calls), Some(bundle), None).await;

    let workers = WorkerRegistry::new();
    workers
        .register(Arc::new(
            BasicWorkerBuilder::new(format!("grpc://{addr}"))
                .worker_type(WorkerType::Regular)
                .connection_mode(ConnectionMode::Grpc)
                .runtime_type(RuntimeType::TokenSpeed)
                .model(ModelCard::new("m"))
                .label("tokenizer_path", "/no/such/own")
                .health_config(no_health_check())
                .status(WorkerStatus::Ready)
                .build(),
        ))
        .unwrap();
    let mut cfg = RouterConfig::builder()
        .round_robin_policy()
        .build_unchecked();
    cfg.trust_remote_code = true;
    let app_context = app_context_for_tests(cfg, Arc::new(workers));

    let entry = registered(&app_context, worker_request("m", "/no/such/own", None)).await;
    server.abort();

    assert_eq!(entry.tokenizer.token_to_id("hello"), Some(0));
    assert_eq!(calls.load(Ordering::SeqCst), 1);
}
