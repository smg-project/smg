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
        backend_client::BasicWorkerBuilder,
        multimodal::{HubEnv, RegistryTokenizer},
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

/// Build a minimal valid `tekken.json` vocabulary accepted by `TiktokenTokenizer`,
/// optionally carrying an `image` JSON value.
fn minimal_tekken_json(image: Option<serde_json::Value>) -> String {
    use base64::{engine::general_purpose::STANDARD, Engine as _};

    const PATTERN: &str = r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+";
    let vocab: Vec<serde_json::Value> = (0u8..=255)
        .map(|byte| {
            serde_json::json!({
                "rank": byte,
                "token_bytes": STANDARD.encode([byte]),
                "token_str": std::str::from_utf8(&[byte]).ok(),
            })
        })
        .collect();
    let mut doc = serde_json::json!({
        "config": {
            "pattern": PATTERN,
            "num_vocab_tokens": vocab.len(),
            "default_vocab_size": 270,
            "default_num_special_tokens": 14,
            "version": "v15",
        },
        "model_settings_builder": {},
        "vocab": vocab,
        "special_tokens": [
            {"rank": 0, "token_str": "<unk>", "is_control": true},
            {"rank": 1, "token_str": "<s>", "is_control": true},
            {"rank": 2, "token_str": "</s>", "is_control": true},
            {"rank": 10, "token_str": "[IMG]", "is_control": true},
            {"rank": 12, "token_str": "[IMG_BREAK]", "is_control": true},
            {"rank": 13, "token_str": "[IMG_END]", "is_control": true},
        ],
    });
    if let Some(image) = image {
        doc["image"] = image;
    }
    doc.to_string()
}

/// A worker bundle with `tekken.json` (containing an `image` block) and no
/// `config.json` preloads a Mistral3/Pixtral multimodal config, a text-only
/// `tekken.json` bundle preloads an empty config matching no media spec, and a
/// malformed `image` block returns `Err` so worker failover can try another worker.
#[test]
fn try_load_multimodal_config_derives_mistral3_from_tekken_bundle() {
    use llm_multimodal::{ModelMetadata, ModelRegistry};
    use llm_tokenizer::mock::MockTokenizer;

    let vision_dir = tempfile::tempdir().unwrap();
    std::fs::write(
        vision_dir.path().join("tekken.json"),
        r#"{
            "special_tokens": [{"rank": 10, "token_str": "[IMG]", "is_control": true}],
            "image": {"image_patch_size": 14, "max_image_size": 1540, "spatial_merge_size": 2}
        }"#,
    )
    .unwrap();
    let loaded = try_load_multimodal_config(vision_dir.path())
        .expect("valid tekken bundle must succeed")
        .expect("tekken bundle should preload");
    assert_eq!(loaded.config["model_type"], "mistral3");
    assert_eq!(loaded.config["spatial_merge_size"], 2);
    assert_eq!(loaded.config["image_token_index"], 10);
    assert_eq!(
        loaded.preprocessor_config.image_processor_type.as_deref(),
        Some("MistralCommonImageProcessor")
    );

    let text_dir = tempfile::tempdir().unwrap();
    std::fs::write(
        text_dir.path().join("tekken.json"),
        r#"{"config": {"version": "v15"}, "vocab": []}"#,
    )
    .unwrap();
    let text_cfg = try_load_multimodal_config(text_dir.path())
        .expect("text-only tekken bundle must succeed")
        .expect("text-only tekken bundle caches a no-spec config");
    let mock = MockTokenizer::new();
    let adapter = RegistryTokenizer(&mock);
    assert!(
        ModelRegistry::default()
            .lookup(&ModelMetadata {
                model_id: "mistralai/Mistral-Text-Only",
                tokenizer: &adapter,
                config: &text_cfg.config,
            })
            .is_none(),
        "text-only tekken bundle config must match no multimodal spec"
    );

    let bad_dir = tempfile::tempdir().unwrap();
    std::fs::write(
        bad_dir.path().join("tekken.json"),
        r#"{"image": {"image_patch_size": 0, "max_image_size": 1540, "spatial_merge_size": 2}}"#,
    )
    .unwrap();
    let err = try_load_multimodal_config(bad_dir.path())
        .expect_err("malformed tekken image block must propagate error");
    assert!(
        err.contains("image_patch_size"),
        "error should name the invalid image field: {err}"
    );
}

/// Because `TiktokenTokenizer` ignores `tekken.json`'s `image`/`multimodal`
/// block, a worker bundle carrying a valid Tekken vocabulary with a malformed
/// block (zero field or merged patch exceeding `max_image_size`) must still
/// fail `load_tokenizer_from_bundle` so `fetch_tokenizer_from_worker` fails
/// over to another worker instead of installing an unusable bundle. A text-only
/// `tekken.json` bundle installs a cached no-spec config so image requests do
/// not re-resolve an unreachable source.
#[tokio::test]
async fn a_tekken_bundle_with_malformed_image_block_fails_bundle_load_for_worker_failover() {
    use llm_multimodal::{ModelMetadata, ModelRegistry};

    let valid_vision = bundle_of([(
        "tekken.json",
        minimal_tekken_json(Some(serde_json::json!({
            "image_patch_size": 14,
            "max_image_size": 1540,
            "spatial_merge_size": 2,
        }))),
    )]);
    let (_, loaded_vision) = load_tokenizer_from_bundle(&valid_vision, None, false)
        .expect("valid tekken vision bundle loads");
    let cfg = loaded_vision.expect("vision tekken bundle preloads multimodal config");
    assert_eq!(cfg.config["model_type"], "mistral3");
    assert_eq!(cfg.config["vision_config"]["patch_size"], 14);

    // Text-only tekken bundle caches a no-spec config via install_bundle so
    // get_or_load never re-resolves an unreachable worker-local source.
    let text_only = bundle_of([("tekken.json", minimal_tekken_json(None))]);
    let app_context = app_context(WorkerRegistry::new());
    let installed_tok = install_bundle(
        &app_context,
        "tok-text-bundle",
        "mistralai/Mistral-Text-Only",
        text_only,
        None,
    )
    .await
    .expect("text-only tekken bundle installs");
    let cached_text = app_context
        .multimodal_config_registry
        .get_or_load("tok-text-bundle", "/nonexistent/worker-local/path")
        .await
        .expect("text-only bundle entry must hit cache without resolving source");
    let adapter = RegistryTokenizer(installed_tok.as_ref());
    assert!(
        ModelRegistry::default()
            .lookup(&ModelMetadata {
                model_id: "mistralai/Mistral-Text-Only",
                tokenizer: &adapter,
                config: &cached_text.config,
            })
            .is_none(),
        "cached text-only tekken bundle config must match no multimodal spec"
    );

    let malformed_image = bundle_of([(
        "tekken.json",
        minimal_tekken_json(Some(serde_json::json!({
            "image_patch_size": 0,
            "max_image_size": 1540,
            "spatial_merge_size": 2,
        }))),
    )]);
    let err = load_tokenizer_from_bundle(&malformed_image, None, false)
        .err()
        .expect("malformed tekken image block must fail bundle load");
    assert!(
        err.contains("image_patch_size"),
        "bundle failure must surface the derivation error: {err}"
    );

    // Legacy v11 `multimodal` block whose merged patch (14 * 111 = 1554)
    // exceeds `max_image_size` (1540) must also fail bundle load.
    let mut oversized_doc: serde_json::Value =
        serde_json::from_str(&minimal_tekken_json(None)).unwrap();
    oversized_doc["config"]["version"] = serde_json::json!("v11");
    oversized_doc
        .as_object_mut()
        .unwrap()
        .remove("model_settings_builder");
    oversized_doc["multimodal"] = serde_json::json!({
        "image_patch_size": 14,
        "max_image_size": 1540,
        "spatial_merge_size": 111,
    });
    let oversized_merge = bundle_of([("tekken.json", oversized_doc.to_string())]);
    let err = load_tokenizer_from_bundle(&oversized_merge, None, false)
        .err()
        .expect("oversized merged patch in legacy multimodal block must fail bundle load");
    assert!(
        err.contains("max_image_size"),
        "bundle failure must report merged-patch bound violation: {err}"
    );
}

/// A tekken-only checkpoint whose vocabulary loads cleanly but whose `image`
/// block fails derivation (e.g. `image_patch_size: 0`) must propagate the
/// failure into the worker fallback rather than publishing a tokenizer without
/// its pinned multimodal config.
#[tokio::test]
async fn a_tekken_snapshot_with_malformed_image_block_fails_registration_into_worker_fallback() {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(
        dir.path().join("tekken.json"),
        minimal_tekken_json(Some(serde_json::json!({
            "image_patch_size": 0,
            "max_image_size": 1540,
            "spatial_merge_size": 2,
        }))),
    )
    .unwrap();

    let app_context = app_context(WorkerRegistry::new());
    let req = request("bad-tekken-image", dir.path());
    let id = req.id.clone();
    let mut context = WorkflowContext::new(
        WorkflowInstanceId::new(),
        create_tokenizer_workflow_data(req, Arc::clone(&app_context)),
    );
    let err = LoadTokenizerStep
        .execute(&mut context)
        .await
        .expect_err("malformed tekken image block must fail tokenizer registration");
    let message = err.to_string();
    assert!(
        message.contains("image_patch_size") && message.contains("No ready or pending gRPC worker"),
        "error should report derivation failure and attempted worker fallback: {message}"
    );
    assert!(
        !app_context.tokenizer_registry.contains("bad-tekken-image"),
        "tokenizer must not be published when tekken multimodal derivation fails"
    );
    assert!(
        app_context.multimodal_config_registry.get(&id).is_none(),
        "no multimodal config entry may be cached on failed registration"
    );
}

/// Registering a Hub-sourced tekken-only checkpoint derives and caches its
/// multimodal config from the tokenizer's own pinned Hub snapshot (`info.sha`),
/// ignoring any stale `refs/main` entry and avoiding any later Hub lookup.
#[tokio::test]
async fn hub_tekken_tokenizer_registration_preloads_multimodal_config_from_pinned_snapshot() {
    use std::io::{Read, Write};

    const OLD_COMMIT: &str = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
    const NEW_COMMIT: &str = "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb";
    const REPO: &str = "mistralai/tekken-pinned";

    let stale_tekken = minimal_tekken_json(Some(serde_json::json!({
        "image_patch_size": 16,
        "max_image_size": 1024,
        "spatial_merge_size": 1,
    })));
    let fresh_tekken = minimal_tekken_json(Some(serde_json::json!({
        "image_patch_size": 14,
        "max_image_size": 1540,
        "spatial_merge_size": 2,
    })));
    let info_body =
        format!(r#"{{"sha":"{NEW_COMMIT}","siblings":[{{"rfilename":"tekken.json"}}]}}"#);
    let pinned_path = format!("/resolve/{NEW_COMMIT}/tekken.json ");

    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let endpoint = format!("http://{}", listener.local_addr().unwrap());
    let fresh_bytes = fresh_tekken.into_bytes();
    std::thread::spawn(move || {
        for mut stream in listener.incoming().flatten() {
            let mut head = Vec::new();
            let mut buf = [0u8; 1024];
            while !head.windows(4).any(|w| w == b"\r\n\r\n") {
                match stream.read(&mut buf) {
                    Ok(n) if n > 0 => head.extend_from_slice(&buf[..n]),
                    _ => break,
                }
            }
            let head = String::from_utf8_lossy(&head);
            if head.contains("/api/models/") {
                let answer = format!(
                    "HTTP/1.1 200 OK\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{}",
                    info_body.len(),
                    info_body
                );
                let _ = stream.write_all(answer.as_bytes());
            } else if head.contains(&pinned_path) && head.contains("bytes=0-0\r\n") {
                let answer = format!(
                    "HTTP/1.1 206 Partial Content\r\nx-repo-commit: {NEW_COMMIT}\r\netag: \"pinned-tekken\"\r\n\
                     content-range: bytes 0-0/{}\r\ncontent-length: 1\r\nconnection: close\r\n\r\n{{",
                    fresh_bytes.len()
                );
                let _ = stream.write_all(answer.as_bytes());
            } else if head.contains(&pinned_path) {
                let answer = format!(
                    "HTTP/1.1 200 OK\r\ncontent-length: {}\r\nconnection: close\r\n\r\n",
                    fresh_bytes.len()
                );
                let _ = stream.write_all(answer.as_bytes());
                let _ = stream.write_all(&fresh_bytes);
            } else {
                let _ = stream.write_all(
                    b"HTTP/1.1 404 Not Found\r\ncontent-length: 0\r\nconnection: close\r\n\r\n",
                );
            }
        }
    });

    let home = tempfile::tempdir().unwrap();
    let _env = HubEnv::set(home.path(), &endpoint).await;

    // Seed a stale `refs/main` pointing to OLD_COMMIT with different image settings.
    let repo_root = home.path().join("hub/models--mistralai--tekken-pinned");
    let old_snap = repo_root.join("snapshots").join(OLD_COMMIT);
    std::fs::create_dir_all(&old_snap).unwrap();
    std::fs::create_dir_all(repo_root.join("refs")).unwrap();
    std::fs::write(old_snap.join("tekken.json"), stale_tekken).unwrap();
    std::fs::write(repo_root.join("refs/main"), OLD_COMMIT).unwrap();

    let app_context = app_context(WorkerRegistry::new());
    let entry = registered(
        &app_context,
        request("nemochonk-hub", std::path::Path::new(REPO)),
    )
    .await;

    let cached = app_context
        .multimodal_config_registry
        .get(&entry.id)
        .expect("tekken-only Hub registration must preload multimodal config from pinned snapshot");
    assert_eq!(cached.config["model_type"], "mistral3");
    assert_eq!(cached.config["vision_config"]["patch_size"], 14);
    assert_eq!(cached.config["vision_config"]["image_size"], 1540);
    assert_eq!(cached.config["spatial_merge_size"], 2);
    assert_eq!(cached.config["image_token_index"], 10);
}

/// Start a loopback Hub serving `files` at both `/resolve/<commit>/<name>` and
/// `/resolve/main/<name>`, returning the endpoint URL.
fn start_stub_hub_files(commit: &'static str, files: Vec<(&'static str, Vec<u8>)>) -> String {
    use std::{
        collections::HashMap,
        io::{Read, Write},
    };

    let siblings: Vec<_> = files
        .iter()
        .map(|(name, _)| serde_json::json!({ "rfilename": name }))
        .collect();
    let listing = serde_json::json!({ "sha": commit, "siblings": siblings }).to_string();
    let mut routes: HashMap<String, (&'static str, Vec<u8>)> = HashMap::new();
    for (name, body) in files {
        routes.insert(format!("/resolve/{commit}/{name}"), (name, body.clone()));
        routes.insert(format!("/resolve/main/{name}"), (name, body));
    }
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let endpoint = format!("http://{}", listener.local_addr().unwrap());
    std::thread::spawn(move || {
        for mut stream in listener.incoming().flatten() {
            let mut head = Vec::new();
            let mut buf = [0u8; 1024];
            while !head.windows(4).any(|w| w == b"\r\n\r\n") {
                match stream.read(&mut buf) {
                    Ok(n) if n > 0 => head.extend_from_slice(&buf[..n]),
                    _ => break,
                }
            }
            let head = String::from_utf8_lossy(&head);
            let path = head
                .lines()
                .next()
                .and_then(|line| line.split_whitespace().nth(1))
                .unwrap_or("");
            if path.starts_with("/api/models/") {
                let answer = format!(
                    "HTTP/1.1 200 OK\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{listing}",
                    listing.len()
                );
                let _ = stream.write_all(answer.as_bytes());
                continue;
            }
            let matched = routes
                .iter()
                .find(|(suffix, _)| path.ends_with(suffix.as_str()))
                .map(|(_, entry)| entry);
            let Some((name, body)) = matched else {
                let _ = stream.write_all(
                    b"HTTP/1.1 404 Not Found\r\ncontent-length: 0\r\nconnection: close\r\n\r\n",
                );
                continue;
            };
            if head
                .to_ascii_lowercase()
                .contains("\r\nrange: bytes=0-0\r\n")
            {
                let etag = name.replace('/', "-");
                let answer = format!(
                    "HTTP/1.1 206 Partial Content\r\nx-repo-commit: {commit}\r\netag: \"{etag}\"\r\n\
                     content-range: bytes 0-0/{}\r\ncontent-length: 1\r\nconnection: close\r\n\r\n",
                    body.len()
                );
                let _ = stream.write_all(answer.as_bytes());
                let _ = stream.write_all(&body[..1]);
            } else {
                let answer = format!(
                    "HTTP/1.1 200 OK\r\ncontent-length: {}\r\nconnection: close\r\n\r\n",
                    body.len()
                );
                let _ = stream.write_all(answer.as_bytes());
                let _ = stream.write_all(body);
            }
        }
    });
    endpoint
}

/// A Hub checkpoint that ships only `tokenizer/tekken.json` and
/// `tokenizer/config.json` (plus optional `tokenizer/preprocessor_config.json`,
/// no root configs) registers and resolves its multimodal config via
/// `get_or_load` from the preserved pinned subdirectory rather than failing on
/// root 404s.
#[tokio::test]
async fn nested_hub_tekken_with_adjacent_config_registers_and_resolves_via_get_or_load() {
    use std::path::Path;

    const COMMIT: &str = "cccccccccccccccccccccccccccccccccccccccc";
    const REPO: &str = "mistralai/nested-adjacent";

    let tekken = minimal_tekken_json(Some(serde_json::json!({
        "image_patch_size": 14,
        "max_image_size": 1540,
        "spatial_merge_size": 2,
    })));
    let nested_config =
        br#"{"model_type":"mistral3","spatial_merge_size":2,"vision_config":{"patch_size":16,"image_size":1024}}"#;
    let nested_pp = br#"{"size":{"longest_edge":1024},"patch_size":16}"#;
    let endpoint = start_stub_hub_files(
        COMMIT,
        vec![
            ("tokenizer/tekken.json", tekken.into_bytes()),
            ("tokenizer/config.json", nested_config.to_vec()),
            ("tokenizer/preprocessor_config.json", nested_pp.to_vec()),
        ],
    );

    let home = tempfile::tempdir().unwrap();
    let _env = HubEnv::set(home.path(), &endpoint).await;

    let app_context = app_context(WorkerRegistry::new());
    let entry = registered(&app_context, request("nested-adjacent", Path::new(REPO))).await;
    assert!(
        app_context
            .multimodal_config_registry
            .get(&entry.id)
            .is_none(),
        "nested config.json takes precedence; tekken defaults must not be preloaded"
    );

    let loaded = app_context
        .multimodal_config_registry
        .get_or_load(&entry.id, &entry.source)
        .await
        .expect("get_or_load must resolve the pinned nested tokenizer/ subdirectory");
    assert_eq!(loaded.config["model_type"], "mistral3");
    assert_eq!(loaded.config["vision_config"]["patch_size"], 16);
    assert_eq!(loaded.config["vision_config"]["image_size"], 1024);
    assert_eq!(
        loaded
            .preprocessor_config
            .patch_size
            .as_ref()
            .and_then(|p| p.height),
        Some(16)
    );
    assert!(
        loaded.preprocessor_config.image_processor_type.is_none(),
        "adjacent config.json + preprocessor_config.json keep HF Pixtral precedence"
    );
    assert!(
        !home
            .path()
            .join("hub/models--mistralai--nested-adjacent/refs/main")
            .exists(),
        "pinned subdir resolution must not write refs/main"
    );
}

/// A Hub checkpoint with root `config.json` and nested `tokenizer/tekken.json`
/// (no `tokenizer/config.json`) retains root `config.json` precedence at the
/// tokenizer's pinned Hub revision rather than falling back to stale `refs/main`
/// or deriving from Tekken, and keeps adjacent `tokenizer/generation_config.json`
/// EOS ids.
#[tokio::test]
async fn nested_hub_tekken_with_root_config_falls_back_to_root_config_instead_of_tekken() {
    use std::path::Path;

    const STALE_COMMIT: &str = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
    const PINNED_COMMIT: &str = "dddddddddddddddddddddddddddddddddddddddd";
    const REPO: &str = "mistralai/nested-root-cfg";

    let tekken = minimal_tekken_json(Some(serde_json::json!({
        "image_patch_size": 12,
        "max_image_size": 1008,
        "spatial_merge_size": 2,
    })));
    let stale_root_config =
        br#"{"model_type":"mistral3","spatial_merge_size":2,"vision_config":{"patch_size":16,"image_size":1024}}"#;
    let pinned_root_config =
        br#"{"model_type":"mistral3","spatial_merge_size":2,"vision_config":{"patch_size":14,"image_size":1540}}"#;
    let pinned_root_pp = br#"{"size":{"longest_edge":1540},"patch_size":14}"#;
    let adjacent_gen_cfg = br#"{"eos_token_id":[2,13]}"#;
    let endpoint = start_stub_hub_files(
        PINNED_COMMIT,
        vec![
            ("tokenizer/tekken.json", tekken.into_bytes()),
            (
                "tokenizer/generation_config.json",
                adjacent_gen_cfg.to_vec(),
            ),
            ("config.json", pinned_root_config.to_vec()),
            ("preprocessor_config.json", pinned_root_pp.to_vec()),
        ],
    );

    let home = tempfile::tempdir().unwrap();
    let _env = HubEnv::set(home.path(), &endpoint).await;

    // Seed a stale `refs/main` pointing to STALE_COMMIT with different root
    // config geometry (patch_size 16 vs pinned revision's 14).
    let repo_root = home.path().join("hub/models--mistralai--nested-root-cfg");
    let stale_snap = repo_root.join("snapshots").join(STALE_COMMIT);
    std::fs::create_dir_all(&stale_snap).unwrap();
    std::fs::create_dir_all(repo_root.join("refs")).unwrap();
    std::fs::write(stale_snap.join("config.json"), stale_root_config).unwrap();
    std::fs::write(repo_root.join("refs/main"), STALE_COMMIT).unwrap();

    let app_context = app_context(WorkerRegistry::new());
    let entry = registered(&app_context, request("nested-root-cfg", Path::new(REPO))).await;
    assert!(
        entry.tokenizer.eos_token_ids().contains(&13),
        "adjacent tokenizer/generation_config.json EOS id must be loaded: {:?}",
        entry.tokenizer.eos_token_ids()
    );
    assert!(
        app_context
            .multimodal_config_registry
            .get(&entry.id)
            .is_none(),
        "root config.json must suppress tekken derivation during registration"
    );

    let loaded = app_context
        .multimodal_config_registry
        .get_or_load(&entry.id, &entry.source)
        .await
        .expect("get_or_load must load root config.json from the pinned revision");
    assert_eq!(loaded.config["model_type"], "mistral3");
    assert_eq!(
        loaded.config["vision_config"]["patch_size"], 14,
        "must use pinned revision's root config (14), not stale refs/main (16)"
    );
    assert_eq!(loaded.config["vision_config"]["image_size"], 1540);
    assert_eq!(
        loaded
            .preprocessor_config
            .patch_size
            .as_ref()
            .and_then(|p| p.height),
        Some(14)
    );
    assert!(
        loaded.preprocessor_config.image_processor_type.is_none(),
        "root config.json keeps HF Pixtral precedence over nested tekken.json"
    );
    assert_eq!(
        std::fs::read_to_string(repo_root.join("refs/main")).unwrap(),
        STALE_COMMIT,
        "pinned root config resolution must not rewrite refs/main"
    );
}

/// Explicitly registering a Tekken file such as `tekken_240911.json` (or a
/// non-Tekken `tokenizer.json`) derives multimodal config from that exact
/// selected file and never opens an unselected sibling `tekken.json` — neither
/// during registration nor during lazy `get_or_load`.
#[tokio::test]
async fn explicit_tekken_file_derives_from_selected_file_ignoring_malformed_sibling() {
    use crate::routers::grpc::multimodal::DeploymentFault;

    let dir = tempfile::tempdir().unwrap();
    // Unrelated malformed sibling `tekken.json` that must not be read.
    std::fs::write(
        dir.path().join("tekken.json"),
        r#"{"image": {"image_patch_size": 0, "max_image_size": 1540}}"#,
    )
    .unwrap();
    let selected = dir.path().join("tekken_240911.json");
    std::fs::write(
        &selected,
        minimal_tekken_json(Some(serde_json::json!({
            "image_patch_size": 16,
            "max_image_size": 1024,
            "spatial_merge_size": 1,
        }))),
    )
    .unwrap();

    let app_context = app_context(WorkerRegistry::new());
    let first = registered(&app_context, request("explicit-tekken-1", &selected)).await;
    // Register a second name over the same file to also cover the TokenizerShares hit path.
    let second = registered(&app_context, request("explicit-tekken-2", &selected)).await;

    for entry in [&first, &second] {
        let cached = app_context
            .multimodal_config_registry
            .get(&entry.id)
            .expect("explicit tekken file must preload from selected file");
        assert_eq!(cached.config["model_type"], "mistral3");
        assert_eq!(cached.config["vision_config"]["patch_size"], 16);
        assert_eq!(cached.config["vision_config"]["image_size"], 1024);
        assert_eq!(cached.config["spatial_merge_size"], 1);
    }

    // Explicitly selecting a non-Tekken `tokenizer.json` beside the same
    // malformed `tekken.json` succeeds AND lazy `get_or_load` takes the
    // missing-config 400 path (LocalSourceWithoutConfig, not DeploymentFault).
    let hf_src = test_support::tokenizer_dir();
    let hf_file = dir.path().join("tokenizer.json");
    std::fs::copy(hf_src.path().join("tokenizer.json"), &hf_file).unwrap();
    let hf_entry = registered(&app_context, request("explicit-hf", &hf_file)).await;
    assert!(
        app_context
            .multimodal_config_registry
            .get(&hf_entry.id)
            .is_none(),
        "explicit tokenizer.json must not derive from sibling tekken.json"
    );
    let err = app_context
        .multimodal_config_registry
        .get_or_load(&hf_entry.id, &hf_entry.source)
        .await
        .expect_err(
            "explicit tokenizer.json without config.json must not load sibling tekken.json",
        );
    assert!(
        llm_multimodal::hub::LocalSourceWithoutConfig::is(&err),
        "expected LocalSourceWithoutConfig (400), got: {err:#}"
    );
    assert!(
        !DeploymentFault::is(&err),
        "malformed unselected sibling tekken.json must not cause DeploymentFault (500): {err:#}"
    );

    // Even a valid sibling `tekken.json` with an `image` block must not be
    // derived on lazy `get_or_load` for an explicit `tokenizer.json`.
    let valid_sibling_dir = tempfile::tempdir().unwrap();
    std::fs::write(
        valid_sibling_dir.path().join("tekken.json"),
        minimal_tekken_json(Some(serde_json::json!({
            "image_patch_size": 14,
            "max_image_size": 1540,
            "spatial_merge_size": 2,
        }))),
    )
    .unwrap();
    let hf_valid_sibling = valid_sibling_dir.path().join("tokenizer.json");
    std::fs::copy(hf_src.path().join("tokenizer.json"), &hf_valid_sibling).unwrap();
    let hf_entry_2 = registered(
        &app_context,
        request("explicit-hf-valid-sibling", &hf_valid_sibling),
    )
    .await;
    let err2 = app_context
        .multimodal_config_registry
        .get_or_load(&hf_entry_2.id, &hf_entry_2.source)
        .await
        .expect_err("explicit tokenizer.json must not derive from a valid sibling tekken.json");
    assert!(
        llm_multimodal::hub::LocalSourceWithoutConfig::is(&err2),
        "expected LocalSourceWithoutConfig (400), got: {err2:#}"
    );
    assert!(!DeploymentFault::is(&err2));
}

/// When local registration rejects a Tekken file (such as a v15 checkpoint
/// carrying only the deprecated `multimodal` block) and failover installs a
/// non-Tekken worker bundle without a multimodal config, lazy `get_or_load`
/// must not reopen the rejected `tekken.json` (which would turn an image
/// request into a 500 `DeploymentFault`).
#[tokio::test]
async fn worker_bundle_failover_without_multimodal_config_does_not_reopen_rejected_tekken() {
    use crate::routers::grpc::multimodal::DeploymentFault;

    let rejected_dir = tempfile::tempdir().unwrap();
    let mut bad_v15: serde_json::Value = serde_json::from_str(&minimal_tekken_json(None)).unwrap();
    bad_v15["multimodal"] = serde_json::json!({
        "image_patch_size": 16,
        "max_image_size": 1024,
        "spatial_merge_size": 1,
    });
    std::fs::write(rejected_dir.path().join("tekken.json"), bad_v15.to_string()).unwrap();

    // Local load rejects the v15 legacy `multimodal` block, triggering worker failover.
    let local_err =
        load_from_source_with_multimodal(rejected_dir.path().to_str().unwrap(), None, None)
            .await
            .err()
            .expect("v15 tekken.json with deprecated multimodal key must fail local load");
    assert!(
        local_err.to_string().contains("multimodal"),
        "expected derivation failure on legacy multimodal key, got: {local_err:#}"
    );

    // Worker failover installs a tokenizer.json-only bundle (no config.json, no tekken.json).
    let hf_src = test_support::tokenizer_dir();
    let tokenizer_json = std::fs::read_to_string(hf_src.path().join("tokenizer.json")).unwrap();
    let worker_bundle = bundle_of([("tokenizer.json", tokenizer_json)]);

    let app_context = app_context(WorkerRegistry::new());
    install_bundle(
        &app_context,
        "tok-failover",
        "mistralai/rejected-tekken",
        worker_bundle,
        None,
    )
    .await
    .expect("non-Tekken worker bundle installs cleanly");

    // Lazy get_or_load resolves `config.json` only and never reopens the rejected tekken.json.
    let err = app_context
        .multimodal_config_registry
        .get_or_load("tok-failover", rejected_dir.path().to_str().unwrap())
        .await
        .expect_err("lazy load after non-Tekken bundle install must not reopen tekken.json");
    assert!(
        llm_multimodal::hub::LocalSourceWithoutConfig::is(&err),
        "expected LocalSourceWithoutConfig (400), got: {err:#}"
    );
    assert!(
        !DeploymentFault::is(&err),
        "rejected local tekken.json must not surface as DeploymentFault (500): {err:#}"
    );
}

/// A nested Hub `config.json` subdirectory at a revision that is not a commit
/// loads in the shared factory, which reports it, and fails registration rather
/// than dropping the subdirectory to unpinned root resolution; a flat root
/// layout keeps working.
#[tokio::test]
async fn nested_hub_config_subdir_rejects_non_hex_revision_while_flat_layout_succeeds() {
    const NON_HEX_REV: &str = "release-1";

    let tekken = minimal_tekken_json(Some(serde_json::json!({
        "image_patch_size": 14,
        "max_image_size": 1540,
        "spatial_merge_size": 2,
    })));
    let cfg = br#"{"model_type":"mistral3","spatial_merge_size":2}"#;

    let nested_endpoint = start_stub_hub_files(
        NON_HEX_REV,
        vec![
            ("tokenizer/tekken.json", tekken.clone().into_bytes()),
            ("tokenizer/config.json", cfg.to_vec()),
        ],
    );
    let home = tempfile::tempdir().unwrap();
    {
        let _env = HubEnv::set(home.path(), &nested_endpoint).await;
        // The shared factory still loads the tokenizer and reports what it found.
        let loaded = factory::create_tokenizer_async_with_chat_template_and_config_source(
            "mistralai/nested-non-hex",
            None,
        )
        .await
        .expect("the factory loads a nested layout at any revision");
        assert_eq!(
            loaded.config_source,
            factory::ModelConfigSource::PinnedHubConfig {
                revision: NON_HEX_REV.to_string(),
                subdir: "tokenizer".to_string(),
            }
        );
        // Registration, which needs a commit for the lazy media load, refuses it.
        let err = load_from_source_with_multimodal("mistralai/nested-non-hex", None, None)
            .await
            .err()
            .expect("nested config subdir with non-hex revision must fail registration");
        let msg = err.to_string();
        assert!(
            msg.contains("tokenizer") && msg.contains(NON_HEX_REV),
            "error should name selected subdir and non-hex revision: {msg}"
        );
    }

    let flat_endpoint = start_stub_hub_files(
        NON_HEX_REV,
        vec![
            ("tekken.json", tekken.into_bytes()),
            ("config.json", cfg.to_vec()),
        ],
    );
    {
        let _env = HubEnv::set(home.path(), &flat_endpoint).await;
        let loaded = factory::create_tokenizer_async_with_chat_template_and_config_source(
            "mistralai/flat-non-hex",
            None,
        )
        .await
        .expect("flat root layout with non-hex revision keeps working");
        assert_eq!(loaded.config_source, factory::ModelConfigSource::ConfigJson);
    }
}
