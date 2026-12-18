use std::sync::atomic::{AtomicUsize, Ordering};

use openai_protocol::{model_card::ModelCard, worker::WorkerType};
use smg_worker::test_support::no_health_check;
use tokio::{sync::oneshot, task::JoinHandle};
use wfaas::WorkflowInstanceId;

use super::*;
use crate::{
    app_context::testing::app_context_for_tests,
    config::RouterConfig,
    observability::logging::test_support::{test_subscriber, TestSubscriber},
    routers::grpc::{backend_client::BasicWorkerBuilder, multimodal::HubEnv},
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
    StreamBundle {
        sha256: Sha256::digest(&compressed_data)
            .iter()
            .map(|byte| format!("{byte:02x}"))
            .collect(),
        compressed_data,
    }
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

fn tiny_tokenizer_bundle() -> StreamBundle {
    bundle_of([(
        "tokenizer.json",
        serde_json::json!({
            "version": "1.0", "truncation": null, "padding": null, "added_tokens": [],
            "normalizer": null, "pre_tokenizer": {"type": "Whitespace"},
            "post_processor": null, "decoder": null,
            "model": {"type": "WordLevel", "vocab": {"hello": 0, "<unk>": 1}, "unk_token": "<unk>"}
        })
        .to_string(),
    )])
}

/// Parse a bundle inline for `start_paused = true` tests so Tokio's auto-advance clock cannot
/// jump to `deadline` while `spawn_blocking` waits on an OS thread.
fn load_bundle_sync(bundle: StreamBundle) -> Result<LoadedBundle, String> {
    load_tokenizer_from_bundle(&bundle, None, false)
}

fn test_permits() -> Arc<Semaphore> {
    Arc::new(Semaphore::new(MAX_IN_FLIGHT_WORKER_FETCHES))
}

/// Spawns a mock TokenSpeed gRPC server whose `GetTokenizer` either stalls forever (`bundle: None`)
/// or streams `bundle`, and registers a `Ready` gRPC worker for `model_id` pointing at it.
async fn spawn_mock_tokenizer_worker(
    workers: &WorkerRegistry,
    model_id: &str,
    bundle: Option<StreamBundle>,
    calls: Arc<AtomicUsize>,
) -> (oneshot::Sender<()>, JoinHandle<()>) {
    use std::pin::Pin;

    use futures::Stream;
    use openai_protocol::worker::RuntimeType;
    use smg_grpc_client::{
        common_proto as common,
        tokenspeed_proto::{
            self as ts,
            token_speed_scheduler_server::{TokenSpeedScheduler, TokenSpeedSchedulerServer},
        },
    };
    use tokio::net::TcpListener;
    use tokio_stream::wrappers::TcpListenerStream;
    use tonic::{transport::Server, Request, Response, Status};

    type BoxStream<T> = Pin<Box<dyn Stream<Item = Result<T, Status>> + Send>>;

    struct MockTokenizerEngine {
        calls: Arc<AtomicUsize>,
        bundle: Option<StreamBundle>,
    }

    #[tonic::async_trait]
    impl TokenSpeedScheduler for MockTokenizerEngine {
        type GenerateStream = BoxStream<ts::GenerateResponse>;
        type SubscribeKvEventsStream = BoxStream<common::KvEventBatch>;
        type GetTokenizerStream = BoxStream<common::GetTokenizerChunk>;

        async fn generate(
            &self,
            _: Request<ts::GenerateRequest>,
        ) -> Result<Response<Self::GenerateStream>, Status> {
            Err(Status::unimplemented("mock engine"))
        }

        async fn health_check(
            &self,
            _: Request<ts::HealthCheckRequest>,
        ) -> Result<Response<ts::HealthCheckResponse>, Status> {
            Ok(Response::new(ts::HealthCheckResponse {
                healthy: true,
                message: "ok".to_string(),
            }))
        }

        async fn abort(
            &self,
            _: Request<ts::AbortRequest>,
        ) -> Result<Response<ts::AbortResponse>, Status> {
            Err(Status::unimplemented("mock engine"))
        }

        async fn get_model_info(
            &self,
            _: Request<ts::GetModelInfoRequest>,
        ) -> Result<Response<ts::GetModelInfoResponse>, Status> {
            Err(Status::unimplemented("mock engine"))
        }

        async fn get_server_info(
            &self,
            _: Request<ts::GetServerInfoRequest>,
        ) -> Result<Response<ts::GetServerInfoResponse>, Status> {
            Err(Status::unimplemented("mock engine"))
        }

        async fn flush_cache(
            &self,
            _: Request<common::FlushCacheRequest>,
        ) -> Result<Response<common::FlushCacheResponse>, Status> {
            Err(Status::unimplemented("mock engine"))
        }

        async fn get_loads(
            &self,
            _: Request<ts::GetLoadsRequest>,
        ) -> Result<Response<ts::GetLoadsResponse>, Status> {
            Err(Status::unimplemented("mock engine"))
        }

        async fn subscribe_kv_events(
            &self,
            _: Request<common::SubscribeKvEventsRequest>,
        ) -> Result<Response<Self::SubscribeKvEventsStream>, Status> {
            Err(Status::unimplemented("mock engine"))
        }

        async fn start_profile(
            &self,
            _: Request<common::StartProfileRequest>,
        ) -> Result<Response<common::ProfileResponse>, Status> {
            Err(Status::unimplemented("mock engine"))
        }

        async fn stop_profile(
            &self,
            _: Request<common::StopProfileRequest>,
        ) -> Result<Response<common::ProfileResponse>, Status> {
            Err(Status::unimplemented("mock engine"))
        }

        async fn get_tokenizer(
            &self,
            _: Request<common::GetTokenizerRequest>,
        ) -> Result<Response<Self::GetTokenizerStream>, Status> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            match &self.bundle {
                Some(bundle) => {
                    let chunk = common::GetTokenizerChunk {
                        data: bundle.compressed_data.clone(),
                        sha256: bundle.sha256.clone(),
                    };
                    Ok(Response::new(Box::pin(futures::stream::iter([Ok(chunk)]))))
                }
                None => std::future::pending().await,
            }
        }
    }

    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let (tx, rx) = oneshot::channel::<()>();
    let engine = MockTokenizerEngine { calls, bundle };
    #[expect(
        clippy::disallowed_methods,
        reason = "the test stops and awaits the mock gRPC server"
    )]
    let handle = tokio::spawn(async move {
        let _ = Server::builder()
            .add_service(TokenSpeedSchedulerServer::new(engine))
            .serve_with_incoming_shutdown(TcpListenerStream::new(listener), async move {
                let _ = rx.await;
            })
            .await;
    });

    let worker = BasicWorkerBuilder::new(format!("grpc://{addr}"))
        .worker_type(WorkerType::Regular)
        .connection_mode(ConnectionMode::Grpc)
        .runtime_type(RuntimeType::TokenSpeed)
        .model(ModelCard::new(model_id))
        .health_config(no_health_check())
        .status(WorkerStatus::Ready)
        .build();
    workers.register(Arc::new(worker)).unwrap();
    (tx, handle)
}

/// A stalled first worker must not hide a healthy second worker registered behind it.
#[tokio::test]
async fn stalled_worker_fails_over_to_healthy_replica_within_budget() {
    let model_id = "/engines/nonexistent-failover-model";
    let workers = WorkerRegistry::new();
    let stalled_calls = Arc::new(AtomicUsize::new(0));
    let healthy_calls = Arc::new(AtomicUsize::new(0));

    let (stop1, handle1) =
        spawn_mock_tokenizer_worker(&workers, model_id, None, Arc::clone(&stalled_calls)).await;
    let (stop2, handle2) = spawn_mock_tokenizer_worker(
        &workers,
        model_id,
        Some(tiny_tokenizer_bundle()),
        Arc::clone(&healthy_calls),
    )
    .await;

    let ctx = app_context(workers);
    let outcome = tokio::time::timeout(
        Duration::from_secs(5),
        fetch_tokenizer_from_worker_with(
            &ctx,
            "t",
            model_id,
            Duration::from_secs(2),
            test_permits(),
            |worker| async move { fetch_bundle(worker.as_ref()).await },
            |bundle, permit| parse_bundle(&ctx, bundle, None, permit),
        ),
    )
    .await;

    drop(ctx);
    let _ = stop1.send(());
    let _ = stop2.send(());
    for mut handle in [handle1, handle2] {
        if tokio::time::timeout(Duration::from_secs(2), &mut handle)
            .await
            .is_err()
        {
            handle.abort();
            let _ = handle.await;
        }
    }

    assert_eq!(
        stalled_calls.load(Ordering::SeqCst),
        1,
        "the first (stalled) worker should have been tried"
    );
    assert_eq!(
        healthy_calls.load(Ordering::SeqCst),
        1,
        "the healthy second worker must be queried after the first worker's turn expires"
    );
    let tokenizer = outcome
        .expect("failover must finish within the test deadline")
        .expect("healthy second worker must serve the tokenizer after first worker stalls");
    assert_eq!(tokenizer.vocab_size(), 2);
}

/// Under controlled time, three stalled workers share one aggregate `WORKER_FETCH_BUDGET`
/// rather than taking one full budget per worker.
#[tokio::test(start_paused = true)]
async fn worker_fetch_shares_aggregate_budget_across_stalled_workers() {
    let workers = WorkerRegistry::new();
    for port in 31001..=31003 {
        let worker = BasicWorkerBuilder::new(format!("grpc://127.0.0.1:{port}"))
            .worker_type(WorkerType::Regular)
            .connection_mode(ConnectionMode::Grpc)
            .model(ModelCard::new("m"))
            .health_config(no_health_check())
            .status(WorkerStatus::Ready)
            .build();
        workers.register(Arc::new(worker)).unwrap();
    }

    let ctx = app_context(workers);
    let calls = Arc::new(AtomicUsize::new(0));
    let started = Instant::now();
    let err = fetch_tokenizer_from_worker_with(
        &ctx,
        "t",
        "m",
        WORKER_FETCH_BUDGET,
        test_permits(),
        |_| {
            let calls = Arc::clone(&calls);
            async move {
                calls.fetch_add(1, Ordering::SeqCst);
                std::future::pending().await
            }
        },
        |bundle, _permit| async move { load_bundle_sync(bundle) },
    )
    .await
    .err()
    .expect("three stalled workers must exhaust the shared budget");
    let elapsed = started.elapsed();

    assert_eq!(calls.load(Ordering::SeqCst), 3);
    assert!(
        elapsed >= WORKER_FETCH_BUDGET && elapsed < WORKER_FETCH_BUDGET + Duration::from_secs(1),
        "expected one aggregate budget ({WORKER_FETCH_BUDGET:?}), elapsed {elapsed:?}"
    );
    assert!(err.contains("exceeded"), "{err}");
}

/// A single slow-but-healthy worker whose bundle arrives in 90s (within the 120s RPC timeout)
/// still succeeds under `WORKER_FETCH_BUDGET`.
#[tokio::test(start_paused = true)]
async fn single_slow_healthy_worker_within_rpc_window_succeeds() {
    let workers = WorkerRegistry::new();
    let worker = BasicWorkerBuilder::new("grpc://127.0.0.1:31010")
        .worker_type(WorkerType::Regular)
        .connection_mode(ConnectionMode::Grpc)
        .model(ModelCard::new("m"))
        .health_config(no_health_check())
        .status(WorkerStatus::Ready)
        .build();
    workers.register(Arc::new(worker)).unwrap();

    let ctx = app_context(workers);
    let mut pending_bundle = Some(tiny_tokenizer_bundle());
    let tokenizer = fetch_tokenizer_from_worker_with(
        &ctx,
        "t",
        "m",
        WORKER_FETCH_BUDGET,
        test_permits(),
        |_| {
            let bundle = pending_bundle.take().expect("single worker fetched once");
            async move {
                tokio::time::sleep(Duration::from_secs(90)).await;
                Ok(bundle)
            }
        },
        |bundle, _permit| async move { load_bundle_sync(bundle) },
    )
    .await
    .expect("a single worker finishing in 90s must succeed within WORKER_FETCH_BUDGET");
    assert_eq!(tokenizer.vocab_size(), 2);
}

/// Two replicas whose bundle each takes 90s must succeed within `WORKER_FETCH_BUDGET`:
/// hedging starts the second replica after the first turn share without cancelling the first.
#[tokio::test(start_paused = true)]
async fn two_slow_replicas_succeed_with_hedged_fetch_within_budget() {
    let workers = WorkerRegistry::new();
    for port in [31031, 31032] {
        let worker = BasicWorkerBuilder::new(format!("grpc://127.0.0.1:{port}"))
            .worker_type(WorkerType::Regular)
            .connection_mode(ConnectionMode::Grpc)
            .model(ModelCard::new("m"))
            .health_config(no_health_check())
            .status(WorkerStatus::Ready)
            .build();
        workers.register(Arc::new(worker)).unwrap();
    }

    let ctx = app_context(workers);
    let calls = Arc::new(AtomicUsize::new(0));
    let started = Instant::now();
    let tokenizer = fetch_tokenizer_from_worker_with(
        &ctx,
        "t",
        "m",
        WORKER_FETCH_BUDGET,
        test_permits(),
        |_| {
            let calls = Arc::clone(&calls);
            async move {
                calls.fetch_add(1, Ordering::SeqCst);
                tokio::time::sleep(Duration::from_secs(90)).await;
                Ok(tiny_tokenizer_bundle())
            }
        },
        |bundle, _permit| async move { load_bundle_sync(bundle) },
    )
    .await
    .expect("first hedged replica finishing at 90s must succeed within WORKER_FETCH_BUDGET");
    let elapsed = started.elapsed();

    assert_eq!(
        calls.load(Ordering::SeqCst),
        2,
        "second replica should hedge after MAX_HEDGE_DELAY"
    );
    assert!(
        elapsed >= Duration::from_secs(90) && elapsed < Duration::from_secs(95),
        "expected completion near 90s, elapsed {elapsed:?}"
    );
    assert_eq!(tokenizer.vocab_size(), 2);
}

/// The shared `WORKER_FETCH_BUDGET` must bound bundle installation as well as fetching
/// so a stalled installation cannot overrun the step timeout.
#[tokio::test(start_paused = true)]
async fn stalled_bundle_install_is_bounded_by_shared_fetch_budget() {
    let workers = WorkerRegistry::new();
    let worker = BasicWorkerBuilder::new("grpc://127.0.0.1:31040")
        .worker_type(WorkerType::Regular)
        .connection_mode(ConnectionMode::Grpc)
        .model(ModelCard::new("m"))
        .health_config(no_health_check())
        .status(WorkerStatus::Ready)
        .build();
    workers.register(Arc::new(worker)).unwrap();

    let ctx = app_context(workers);
    let started = Instant::now();
    let outcome = tokio::time::timeout(
        Duration::from_secs(200),
        fetch_tokenizer_from_worker_with(
            &ctx,
            "t",
            "m",
            WORKER_FETCH_BUDGET,
            test_permits(),
            |_| async move { Ok(tiny_tokenizer_bundle()) },
            |_, _permit| async { std::future::pending::<Result<LoadedBundle, String>>().await },
        ),
    )
    .await
    .expect("stalled bundle install must time out at WORKER_FETCH_BUDGET, not 200s");
    let elapsed = started.elapsed();

    let err = outcome.err().expect("stalled install must return an error");
    assert!(
        elapsed >= WORKER_FETCH_BUDGET && elapsed < WORKER_FETCH_BUDGET + Duration::from_secs(1),
        "expected expiry at WORKER_FETCH_BUDGET, elapsed {elapsed:?}"
    );
    assert!(err.contains("exceeded budget"), "{err}");
}

#[tokio::test(start_paused = true)]
async fn stalled_first_worker_allows_slow_second_replica_within_rpc_window() {
    let workers = WorkerRegistry::new();
    for port in [31051, 31052] {
        let worker = BasicWorkerBuilder::new(format!("grpc://127.0.0.1:{port}"))
            .worker_type(WorkerType::Regular)
            .connection_mode(ConnectionMode::Grpc)
            .model(ModelCard::new("m"))
            .health_config(no_health_check())
            .status(WorkerStatus::Ready)
            .build();
        workers.register(Arc::new(worker)).unwrap();
    }

    let ctx = app_context(workers);
    let calls = Arc::new(AtomicUsize::new(0));
    let tokenizer = fetch_tokenizer_from_worker_with(
        &ctx,
        "t",
        "m",
        WORKER_FETCH_BUDGET,
        test_permits(),
        |_| {
            let nth = calls.fetch_add(1, Ordering::SeqCst);
            async move {
                if nth == 0 {
                    std::future::pending().await
                } else {
                    tokio::time::sleep(Duration::from_secs(90)).await;
                    Ok(tiny_tokenizer_bundle())
                }
            }
        },
        |bundle, _permit| async move { load_bundle_sync(bundle) },
    )
    .await
    .expect("90s second replica behind stalled primary must succeed within budget");
    assert_eq!(tokenizer.vocab_size(), 2);
}

#[tokio::test(start_paused = true)]
async fn single_slow_healthy_worker_keeps_full_rpc_window_plus_install_margin() {
    let workers = WorkerRegistry::new();
    let worker = BasicWorkerBuilder::new("grpc://127.0.0.1:31055")
        .worker_type(WorkerType::Regular)
        .connection_mode(ConnectionMode::Grpc)
        .model(ModelCard::new("m"))
        .health_config(no_health_check())
        .status(WorkerStatus::Ready)
        .build();
    workers.register(Arc::new(worker)).unwrap();

    let ctx = app_context(workers);
    let tokenizer = fetch_tokenizer_from_worker_with(
        &ctx,
        "t",
        "m",
        WORKER_FETCH_BUDGET,
        test_permits(),
        |_| async move {
            tokio::time::sleep(Duration::from_secs(119)).await;
            Ok(tiny_tokenizer_bundle())
        },
        |bundle, _permit| async move {
            tokio::time::sleep(Duration::from_secs(3)).await;
            load_bundle_sync(bundle)
        },
    )
    .await
    .expect("119s RPC plus 3s install must succeed within WORKER_FETCH_BUDGET");
    assert_eq!(tokenizer.vocab_size(), 2);
}

#[tokio::test(start_paused = true)]
async fn stalled_hedge_install_does_not_block_healthy_primary() {
    let workers = WorkerRegistry::new();
    for port in [31061, 31062] {
        let worker = BasicWorkerBuilder::new(format!("grpc://127.0.0.1:{port}"))
            .worker_type(WorkerType::Regular)
            .connection_mode(ConnectionMode::Grpc)
            .model(ModelCard::new("m"))
            .health_config(no_health_check())
            .status(WorkerStatus::Ready)
            .build();
        workers.register(Arc::new(worker)).unwrap();
    }

    let ctx = app_context(workers);
    let calls = Arc::new(AtomicUsize::new(0));
    let tokenizer = fetch_tokenizer_from_worker_with(
        &ctx,
        "t",
        "m",
        WORKER_FETCH_BUDGET,
        test_permits(),
        |_| {
            let nth = calls.fetch_add(1, Ordering::SeqCst);
            async move {
                if nth == 0 {
                    tokio::time::sleep(Duration::from_secs(90)).await;
                    Ok(tiny_tokenizer_bundle())
                } else {
                    tokio::time::sleep(Duration::from_secs(1)).await;
                    Ok(StreamBundle {
                        sha256: "stall-install".to_string(),
                        compressed_data: Vec::new(),
                    })
                }
            }
        },
        |bundle, _permit| async move {
            if bundle.sha256 == "stall-install" {
                std::future::pending().await
            } else {
                load_bundle_sync(bundle)
            }
        },
    )
    .await
    .expect("healthy primary finishing at 90s must succeed despite stalled hedge install");
    assert_eq!(tokenizer.vocab_size(), 2);
}

#[tokio::test(start_paused = true)]
async fn concurrent_in_flight_fetches_are_bounded_across_many_stalled_workers() {
    struct ActiveGuard(Arc<AtomicUsize>);
    impl Drop for ActiveGuard {
        fn drop(&mut self) {
            self.0.fetch_sub(1, Ordering::SeqCst);
        }
    }

    let workers = WorkerRegistry::new();
    for port in 31071..=31078 {
        let worker = BasicWorkerBuilder::new(format!("grpc://127.0.0.1:{port}"))
            .worker_type(WorkerType::Regular)
            .connection_mode(ConnectionMode::Grpc)
            .model(ModelCard::new("m"))
            .health_config(no_health_check())
            .status(WorkerStatus::Ready)
            .build();
        workers.register(Arc::new(worker)).unwrap();
    }

    let ctx = app_context(workers);
    let calls = Arc::new(AtomicUsize::new(0));
    let active = Arc::new(AtomicUsize::new(0));
    let peak = Arc::new(AtomicUsize::new(0));
    let tokenizer = fetch_tokenizer_from_worker_with(
        &ctx,
        "t",
        "m",
        WORKER_FETCH_BUDGET,
        test_permits(),
        |_| {
            let nth = calls.fetch_add(1, Ordering::SeqCst);
            let active = Arc::clone(&active);
            let peak = Arc::clone(&peak);
            async move {
                let current = active.fetch_add(1, Ordering::SeqCst) + 1;
                peak.fetch_max(current, Ordering::SeqCst);
                let _guard = ActiveGuard(active);
                match nth {
                    0..=2 => {
                        tokio::time::sleep(smg_grpc_client::GET_TOKENIZER_TIMEOUT).await;
                        Err("get_tokenizer timed out after 120s".to_string())
                    }
                    3..=6 => Err("connection refused".to_string()),
                    _ => Ok(tiny_tokenizer_bundle()),
                }
            }
        },
        |bundle, _permit| async move { load_bundle_sync(bundle) },
    )
    .await
    .expect("healthy 8th replica must succeed while bounding concurrent fetches");

    assert_eq!(tokenizer.vocab_size(), 2);
    assert_eq!(calls.load(Ordering::SeqCst), 8);
    assert!(
        peak.load(Ordering::SeqCst) <= MAX_IN_FLIGHT_WORKER_FETCHES,
        "peak concurrent fetches must stay bounded at <= {MAX_IN_FLIGHT_WORKER_FETCHES}, got {}",
        peak.load(Ordering::SeqCst)
    );
}

#[test]
fn dropped_queued_blocking_job_is_cancelled_before_running() {
    use std::sync::{atomic::AtomicBool, mpsc};

    let rt = tokio::runtime::Builder::new_current_thread()
        .max_blocking_threads(1)
        .enable_all()
        .build()
        .unwrap();

    rt.block_on(async {
        let (started_tx, started_rx) = oneshot::channel();
        let (release_tx, release_rx) = mpsc::channel();

        #[expect(
            clippy::disallowed_methods,
            reason = "test runs holder on a dedicated single-blocking-thread runtime"
        )]
        let holder = tokio::spawn(on_the_pool(move || {
            let _ = started_tx.send(());
            release_rx.recv().unwrap();
        }));
        started_rx.await.unwrap();

        let ran_queued = Arc::new(AtomicBool::new(false));
        let ran_queued_in_task = Arc::clone(&ran_queued);
        let mut queued = Box::pin(on_the_pool(move || {
            ran_queued_in_task.store(true, Ordering::SeqCst);
        }));

        // Poll once so the blocking job is queued behind `holder`, then drop it.
        let _ = tokio::time::timeout(Duration::from_millis(20), &mut queued).await;
        drop(queued);

        release_tx.send(()).unwrap();
        holder.await.unwrap();
        // Run one more blocking job to flush the single-thread blocking pool queue.
        on_the_pool(|| ()).await;

        assert!(
            !ran_queued.load(Ordering::SeqCst),
            "dropped queued blocking job must not execute after its future was dropped"
        );
    });
}

#[tokio::test(start_paused = true)]
async fn fast_fetch_failure_behind_stalled_worker_hedges_immediately() {
    let workers = WorkerRegistry::new();
    for port in 31081..=31083 {
        let worker = BasicWorkerBuilder::new(format!("grpc://127.0.0.1:{port}"))
            .worker_type(WorkerType::Regular)
            .connection_mode(ConnectionMode::Grpc)
            .model(ModelCard::new("m"))
            .health_config(no_health_check())
            .status(WorkerStatus::Ready)
            .build();
        workers.register(Arc::new(worker)).unwrap();
    }

    let ctx = app_context(workers);
    let calls = Arc::new(AtomicUsize::new(0));
    let started = Instant::now();
    let tokenizer = fetch_tokenizer_from_worker_with(
        &ctx,
        "t",
        "m",
        WORKER_FETCH_BUDGET,
        test_permits(),
        |_| {
            let nth = calls.fetch_add(1, Ordering::SeqCst);
            async move {
                match nth {
                    0 => std::future::pending().await,
                    1 => Err("connection refused".to_string()),
                    _ => Ok(tiny_tokenizer_bundle()),
                }
            }
        },
        |bundle, _permit| async move { load_bundle_sync(bundle) },
    )
    .await
    .expect("third worker must launch at once after second worker fails fast");

    assert_eq!(tokenizer.vocab_size(), 2);
    assert!(
        started.elapsed() < MAX_HEDGE_DELAY + Duration::from_secs(1),
        "expected immediate handoff after fast fetch failure at ~{MAX_HEDGE_DELAY:?}, elapsed {:?}",
        started.elapsed()
    );
}

#[tokio::test(start_paused = true)]
async fn fast_install_failure_behind_stalled_worker_hedges_immediately() {
    let workers = WorkerRegistry::new();
    for port in 31091..=31093 {
        let worker = BasicWorkerBuilder::new(format!("grpc://127.0.0.1:{port}"))
            .worker_type(WorkerType::Regular)
            .connection_mode(ConnectionMode::Grpc)
            .model(ModelCard::new("m"))
            .health_config(no_health_check())
            .status(WorkerStatus::Ready)
            .build();
        workers.register(Arc::new(worker)).unwrap();
    }

    let ctx = app_context(workers);
    let calls = Arc::new(AtomicUsize::new(0));
    let started = Instant::now();
    let tokenizer = fetch_tokenizer_from_worker_with(
        &ctx,
        "t",
        "m",
        WORKER_FETCH_BUDGET,
        test_permits(),
        |_| {
            let nth = calls.fetch_add(1, Ordering::SeqCst);
            async move {
                match nth {
                    0 => std::future::pending().await,
                    1 => Ok(StreamBundle {
                        sha256: "bad-bundle".to_string(),
                        compressed_data: Vec::new(),
                    }),
                    _ => Ok(tiny_tokenizer_bundle()),
                }
            }
        },
        |bundle, _permit| async move {
            if bundle.sha256 == "bad-bundle" {
                Err("corrupt bundle".to_string())
            } else {
                load_bundle_sync(bundle)
            }
        },
    )
    .await
    .expect("third worker must launch at once after second worker install fails fast");

    assert_eq!(tokenizer.vocab_size(), 2);
    assert!(
        started.elapsed() < MAX_HEDGE_DELAY + Duration::from_secs(1),
        "expected immediate handoff after fast install failure at ~{MAX_HEDGE_DELAY:?}, elapsed {:?}",
        started.elapsed()
    );
}

#[tokio::test]
async fn timed_out_blocking_install_holds_permit_until_work_finishes() {
    use std::sync::mpsc;

    let permits = Arc::new(Semaphore::new(1));
    let (started_tx, started_rx) = oneshot::channel();
    let (release_tx, release_rx) = mpsc::channel();

    let permit = Arc::clone(&permits).acquire_owned().await.unwrap();
    let mut first = Box::pin(run_with_permit(permit, move || {
        let _ = started_tx.send(());
        release_rx.recv().unwrap();
        Ok::<_, String>(())
    }));
    tokio::select! {
        _ = &mut first => panic!("first call must stay blocked"),
        started = started_rx => started.expect("first blocking closure must have started"),
    }
    drop(first);
    assert_eq!(
        permits.available_permits(),
        0,
        "timed-out blocking closure must keep holding its permit until it finishes"
    );
    assert!(
        Arc::clone(&permits).try_acquire_owned().is_err(),
        "no permit may be acquired while the first closure still holds it"
    );

    release_tx.send(()).unwrap();
    let next_permit =
        tokio::time::timeout(Duration::from_secs(2), Arc::clone(&permits).acquire_owned())
            .await
            .expect("permit must be returned once the blocking closure exits")
            .unwrap();
    let result = run_with_permit(next_permit, || Ok::<_, String>(42usize))
        .await
        .expect("follow-up call succeeds");
    assert_eq!(result, 42);
    assert_eq!(permits.available_permits(), 1);
}

#[tokio::test(start_paused = true)]
async fn only_winning_bundle_publishes_multimodal_config() {
    let workers = WorkerRegistry::new();
    for port in [31101, 31102] {
        let worker = BasicWorkerBuilder::new(format!("grpc://127.0.0.1:{port}"))
            .worker_type(WorkerType::Regular)
            .connection_mode(ConnectionMode::Grpc)
            .model(ModelCard::new("m"))
            .health_config(no_health_check())
            .status(WorkerStatus::Ready)
            .build();
        workers.register(Arc::new(worker)).unwrap();
    }

    let tokenizer_json = serde_json::json!({
        "version": "1.0", "truncation": null, "padding": null, "added_tokens": [],
        "normalizer": null, "pre_tokenizer": {"type": "Whitespace"},
        "post_processor": null, "decoder": null,
        "model": {"type": "WordLevel", "vocab": {"hello": 0, "<unk>": 1}, "unk_token": "<unk>"}
    })
    .to_string();
    let winning_bundle = bundle_of([
        ("tokenizer.json", tokenizer_json.clone()),
        (
            "config.json",
            r#"{"model_type": "winner_model"}"#.to_string(),
        ),
    ]);
    let losing_bundle = bundle_of([
        ("tokenizer.json", tokenizer_json),
        (
            "config.json",
            r#"{"model_type": "loser_model"}"#.to_string(),
        ),
    ]);

    let ctx = app_context(workers);
    let calls = Arc::new(AtomicUsize::new(0));
    let loser_parsed = Arc::new(AtomicBool::new(false));
    let tokenizer = fetch_tokenizer_from_worker_with(
        &ctx,
        "t-win",
        "m",
        WORKER_FETCH_BUDGET,
        test_permits(),
        |_| {
            let nth = calls.fetch_add(1, Ordering::SeqCst);
            let winning = StreamBundle {
                sha256: winning_bundle.sha256.clone(),
                compressed_data: winning_bundle.compressed_data.clone(),
            };
            let losing = StreamBundle {
                sha256: losing_bundle.sha256.clone(),
                compressed_data: losing_bundle.compressed_data.clone(),
            };
            async move {
                if nth == 0 {
                    tokio::time::sleep(Duration::from_secs(20)).await;
                    Ok(winning)
                } else {
                    tokio::time::sleep(Duration::from_secs(1)).await;
                    Ok(losing)
                }
            }
        },
        |bundle, _permit| {
            let is_loser = bundle.sha256 == losing_bundle.sha256;
            let loser_parsed = Arc::clone(&loser_parsed);
            let registry = Arc::clone(&ctx.multimodal_config_registry);
            async move {
                let parsed = load_tokenizer_from_bundle(&bundle, None, false)?;
                if is_loser {
                    assert!(
                        registry.get("t-win").is_none(),
                        "losing bundle must not publish before winning"
                    );
                    loser_parsed.store(true, Ordering::SeqCst);
                    std::future::pending::<()>().await;
                }
                Ok(parsed)
            }
        },
    )
    .await
    .expect("winning worker bundle must succeed");
    assert_eq!(tokenizer.vocab_size(), 2);
    assert!(loser_parsed.load(Ordering::SeqCst));
    let published = ctx
        .multimodal_config_registry
        .get("t-win")
        .expect("winning multimodal config must be published by the production path");
    assert_eq!(published.config["model_type"], "winner_model");
}

#[tokio::test]
async fn fetch_tokenizer_from_worker_publishes_multimodal_config_under_tokenizer_id() {
    let model_id = "/engines/nonexistent-mm-publish-model";
    let workers = WorkerRegistry::new();
    let calls = Arc::new(AtomicUsize::new(0));
    let tokenizer_json = serde_json::json!({
        "version": "1.0", "truncation": null, "padding": null, "added_tokens": [],
        "normalizer": null, "pre_tokenizer": {"type": "Whitespace"},
        "post_processor": null, "decoder": null,
        "model": {"type": "WordLevel", "vocab": {"hello": 0, "<unk>": 1}, "unk_token": "<unk>"}
    })
    .to_string();
    let bundle = bundle_of([
        ("tokenizer.json", tokenizer_json),
        ("config.json", r#"{"model_type": "prod_model"}"#.to_string()),
    ]);

    let (stop, mut handle) =
        spawn_mock_tokenizer_worker(&workers, model_id, Some(bundle), Arc::clone(&calls)).await;
    let ctx = app_context(workers);
    let tokenizer = fetch_tokenizer_from_worker(&ctx, "t-prod", model_id, None)
        .await
        .expect("healthy mock worker must register tokenizer and multimodal config");
    assert_eq!(tokenizer.vocab_size(), 2);
    let published = ctx
        .multimodal_config_registry
        .get("t-prod")
        .expect("fetch_tokenizer_from_worker must publish under tokenizer_id");
    assert_eq!(published.config["model_type"], "prod_model");
    assert!(ctx.multimodal_config_registry.get(model_id).is_none());

    drop(published);
    drop(ctx);
    let _ = stop.send(());
    if tokio::time::timeout(Duration::from_secs(2), &mut handle)
        .await
        .is_err()
    {
        handle.abort();
        let _ = handle.await;
    }
}

#[tokio::test(start_paused = true)]
async fn fourth_worker_does_not_evict_slow_healthy_second_replica() {
    let workers = WorkerRegistry::new();
    for port in 31111..=31114 {
        let worker = BasicWorkerBuilder::new(format!("grpc://127.0.0.1:{port}"))
            .worker_type(WorkerType::Regular)
            .connection_mode(ConnectionMode::Grpc)
            .model(ModelCard::new("m"))
            .health_config(no_health_check())
            .status(WorkerStatus::Ready)
            .build();
        workers.register(Arc::new(worker)).unwrap();
    }

    let ctx = app_context(workers);
    let calls = Arc::new(AtomicUsize::new(0));
    let tokenizer = fetch_tokenizer_from_worker_with(
        &ctx,
        "t",
        "m",
        WORKER_FETCH_BUDGET,
        test_permits(),
        |_| {
            let nth = calls.fetch_add(1, Ordering::SeqCst);
            async move {
                match nth {
                    0 | 2 => std::future::pending().await,
                    1 => {
                        tokio::time::sleep(Duration::from_secs(60)).await;
                        Ok(tiny_tokenizer_bundle())
                    }
                    _ => Err("connection refused".to_string()),
                }
            }
        },
        |bundle, _permit| async move { load_bundle_sync(bundle) },
    )
    .await
    .expect("healthy second replica must not be evicted when a fourth candidate exists");
    assert_eq!(tokenizer.vocab_size(), 2);
}

#[tokio::test(start_paused = true)]
async fn six_worker_fleet_with_stalled_primary_and_slow_replicas_succeeds() {
    let workers = WorkerRegistry::new();
    for port in 31121..=31126 {
        let worker = BasicWorkerBuilder::new(format!("grpc://127.0.0.1:{port}"))
            .worker_type(WorkerType::Regular)
            .connection_mode(ConnectionMode::Grpc)
            .model(ModelCard::new("m"))
            .health_config(no_health_check())
            .status(WorkerStatus::Ready)
            .build();
        workers.register(Arc::new(worker)).unwrap();
    }

    let ctx = app_context(workers);
    let calls = Arc::new(AtomicUsize::new(0));
    let tokenizer = fetch_tokenizer_from_worker_with(
        &ctx,
        "t",
        "m",
        WORKER_FETCH_BUDGET,
        test_permits(),
        |_| {
            let nth = calls.fetch_add(1, Ordering::SeqCst);
            async move {
                if nth == 0 {
                    std::future::pending().await
                } else {
                    tokio::time::sleep(Duration::from_secs(100)).await;
                    Ok(tiny_tokenizer_bundle())
                }
            }
        },
        |bundle, _permit| async move { load_bundle_sync(bundle) },
    )
    .await
    .expect("slow healthy replicas behind stalled primary must succeed in a 6-worker fleet");
    assert_eq!(tokenizer.vocab_size(), 2);
}

#[tokio::test(start_paused = true)]
async fn three_stalled_workers_fail_over_to_fourth_healthy_replica_within_budget() {
    let workers = WorkerRegistry::new();
    for port in 31127..=31130 {
        let worker = BasicWorkerBuilder::new(format!("grpc://127.0.0.1:{port}"))
            .worker_type(WorkerType::Regular)
            .connection_mode(ConnectionMode::Grpc)
            .model(ModelCard::new("m"))
            .health_config(no_health_check())
            .status(WorkerStatus::Ready)
            .build();
        workers.register(Arc::new(worker)).unwrap();
    }

    let ctx = app_context(workers);
    let calls = Arc::new(AtomicUsize::new(0));
    let tokenizer = fetch_tokenizer_from_worker_with(
        &ctx,
        "t",
        "m",
        WORKER_FETCH_BUDGET,
        test_permits(),
        |_| {
            let nth = calls.fetch_add(1, Ordering::SeqCst);
            async move {
                if nth < 3 {
                    tokio::time::sleep(smg_grpc_client::GET_TOKENIZER_TIMEOUT).await;
                    Err("get_tokenizer timed out after 120s".to_string())
                } else {
                    tokio::time::sleep(Duration::from_secs(10)).await;
                    Ok(tiny_tokenizer_bundle())
                }
            }
        },
        |bundle, _permit| async move { load_bundle_sync(bundle) },
    )
    .await
    .expect("fourth healthy replica must launch once the first stalled RPC times out");
    assert_eq!(tokenizer.vocab_size(), 2);
    assert_eq!(calls.load(Ordering::SeqCst), 4);
}

#[tokio::test(start_paused = true)]
async fn waiting_for_install_permit_suppresses_additional_hedges() {
    let workers = WorkerRegistry::new();
    for port in 31131..=31133 {
        let worker = BasicWorkerBuilder::new(format!("grpc://127.0.0.1:{port}"))
            .worker_type(WorkerType::Regular)
            .connection_mode(ConnectionMode::Grpc)
            .model(ModelCard::new("m"))
            .health_config(no_health_check())
            .status(WorkerStatus::Ready)
            .build();
        workers.register(Arc::new(worker)).unwrap();
    }

    let ctx = Arc::new(app_context(workers));
    let permits = Arc::new(Semaphore::new(1));
    let held = Arc::clone(&permits).acquire_owned().await.unwrap();
    let calls = Arc::new(AtomicUsize::new(0));

    let ctx_task = Arc::clone(&ctx);
    let calls_task = Arc::clone(&calls);
    let permits_task = Arc::clone(&permits);
    #[expect(
        clippy::disallowed_methods,
        reason = "test drives the permit release after advancing paused time"
    )]
    let task = tokio::spawn(async move {
        fetch_tokenizer_from_worker_with(
            &ctx_task,
            "t",
            "m",
            WORKER_FETCH_BUDGET,
            permits_task,
            |_| {
                let calls = Arc::clone(&calls_task);
                async move {
                    calls.fetch_add(1, Ordering::SeqCst);
                    Ok(tiny_tokenizer_bundle())
                }
            },
            |bundle, _permit| async move { load_bundle_sync(bundle) },
        )
        .await
    });

    tokio::time::sleep(MAX_HEDGE_DELAY * 3).await;
    assert_eq!(
        calls.load(Ordering::SeqCst),
        1,
        "local install-permit wait must not trigger additional hedged downloads"
    );

    drop(held);
    let tokenizer = task
        .await
        .unwrap()
        .expect("registration must succeed once the install permit is released");
    assert_eq!(tokenizer.vocab_size(), 2);
    assert_eq!(calls.load(Ordering::SeqCst), 1);
}
