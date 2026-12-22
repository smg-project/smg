use std::{
    collections::VecDeque,
    sync::atomic::{AtomicBool, AtomicUsize, Ordering},
};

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
use tokio::sync::{mpsc, oneshot, Mutex};
use tonic::{Request, Response, Status};
use tracing::Level;
use wfaas::WorkflowInstanceId;

use super::*;
use crate::{
    app_context::testing::app_context_for_tests,
    config::RouterConfig,
    observability::logging::test_support::{test_subscriber, LinesAtWarnOrAbove, TestSubscriber},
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
    let workers = tokenizer_workers(&registry, "m", 1);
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
#[expect(
    deprecated,
    reason = "the paths of release 1.17 stay until a breaking release"
)]
fn a_load_failure_is_recorded_once_per_entry_and_cleared_by_the_next_load() {
    let failures = TokenizerLoadFailures::new();
    let registry = TokenizerRegistry::new();
    let workers = serving("m");
    let error = "Workflow failed at step load_tokenizer: boom".to_string();
    assert_eq!(failures.get("m"), None);

    failures.load_started("m");
    assert_eq!(failures.get("m"), None);
    assert!(failures
        .finish_failed_load(&registry, &workers, "m", None, &error, |_| false)
        .is_none());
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
    note_tokenizer_load_outcome(&failures, &registry, &workers, "m", &Ok("ok".to_owned()));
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
    assert!(failures
        .finish_failed_load(&registry, &workers, "m", None, "first", |_| false)
        .is_none());
    assert_eq!(failures.get("m"), None, "a load is still in flight");
    assert!(failures
        .finish_failed_load(&registry, &workers, "m", None, "second", |_| false)
        .is_none());
    assert_eq!(
        failures.get("m"),
        Some(TokenizerLoadFailure::Failed("second".to_string()))
    );
}

/// A load that ended without a count (none is taken outside the queue's
/// hand-over) leaves no state behind, and the model records as before.
#[test]
#[expect(
    deprecated,
    reason = "the paths of release 1.17 stay until a breaking release"
)]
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
    assert!(failures
        .finish_failed_load(&registry, &workers, "/models/x", None, "boom", |_| false)
        .is_none());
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
    assert!(failures
        .finish_failed_load(
            &registry,
            &workers,
            "m",
            None,
            "Tokenizer 'm' already exists (id: id)",
            |_| false,
        )
        .is_none());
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
        .register(worker_with_source("grpc://worker:30000", "m", source, None))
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
    let error = fetch_tokenizer_from_worker(&app_context(workers), "m", None, 1)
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

    install_bundle(&app_context, bundle, None).await.unwrap();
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
type PauseGate = Arc<Mutex<Option<(oneshot::Sender<()>, oneshot::Receiver<()>)>>>;

struct CountingTokenizerEngine {
    calls: Arc<AtomicUsize>,
    bundles: Arc<Mutex<VecDeque<Arc<StreamBundle>>>>,
    expected_api_key: Option<String>,
    /// Set for an engine that takes `GetTokenizer`, says so here and never answers.
    never_answers: Option<mpsc::UnboundedSender<()>>,
    /// Set to pause one `GetTokenizer` call until the test releases it.
    pause: Option<PauseGate>,
    recorded_id: Option<(usize, mpsc::UnboundedSender<usize>)>,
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
        if let Some((id, tx)) = &self.recorded_id {
            let _ = tx.send(*id);
        }
        if let Some(asked) = &self.never_answers {
            let _ = asked.send(());
            return std::future::pending().await;
        }
        if let Some(pause) = &self.pause {
            let taken = pause.lock().await.take();
            if let Some((reached, resume)) = taken {
                let _ = reached.send(());
                let _ = resume.await;
            }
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
        let bundle = {
            let mut queue = self.bundles.lock().await;
            if queue.len() > 1 {
                queue.pop_front()
            } else {
                queue.front().cloned()
            }
        };
        let Some(bundle) = bundle else {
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
        bundles: Arc::new(Mutex::new(bundle.into_iter().collect())),
        expected_api_key,
        never_answers: None,
        pause: None,
        recorded_id: None,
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

/// Three workers take `GetTokenizer` and never answer, ahead of one that serves its bundle.
/// Each is given up when it has sent nothing for the client's bound, so the fourth is asked
/// three bounds into the step. Kept for its whole call, each would leave the fourth to be
/// asked past the step's timeout.
///
/// The clock jumps one bound at a time, and only while a worker that never answers is the
/// one asked: no answer waits on a clock that jumps.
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
            bundles: Arc::new(Mutex::new(VecDeque::from([Arc::clone(&bundle)]))),
            expected_api_key: None,
            never_answers: (status == Ready).then(|| asked.clone()),
            pause: None,
            recorded_id: None,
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
    let fetch = fetch_tokenizer_from_worker(&app_context, "m", None, 1);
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
    let (tokenizer, _, _) = fetch.await.expect("the fourth worker serves its tokenizer");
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

    let selected = tokenizer_workers(&workers, "m", 1);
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

    let (tokenizer, _, _) = fetch_tokenizer_from_worker(&app_context(workers), "m", None, 1)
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

    let selected = tokenizer_workers(&workers, "m", 1);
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

    let (tokenizer, _, _) = fetch_tokenizer_from_worker(&app_context(workers), "m", None, 1)
        .await
        .expect("failover to rank with valid key should succeed");

    server.abort();

    assert_eq!(tokenizer.token_to_id("hello"), Some(0));
    assert_eq!(calls.load(Ordering::SeqCst), 2);
}

fn tokenizer_dir_with_token(token: &str) -> tempfile::TempDir {
    let dir = tempfile::tempdir().unwrap();
    let json = serde_json::json!({
        "version": "1.0",
        "truncation": null,
        "padding": null,
        "added_tokens": [],
        "normalizer": null,
        "pre_tokenizer": {"type": "Whitespace"},
        "post_processor": null,
        "decoder": null,
        "model": {
            "type": "WordLevel",
            "vocab": { token: 0, "<unk>": 1 },
            "unk_token": "<unk>"
        }
    });
    std::fs::write(dir.path().join("tokenizer.json"), json.to_string()).unwrap();
    dir
}

fn worker_with_source(
    url: &str,
    model: &str,
    source: &str,
    chat_template: Option<&str>,
) -> Arc<dyn Worker> {
    let mut card = ModelCard::new(model);
    if let Some(tpl) = chat_template {
        card = card.with_chat_template(tpl);
    }
    Arc::new(
        BasicWorkerBuilder::new(url)
            .worker_type(WorkerType::Regular)
            .connection_mode(ConnectionMode::Grpc)
            .runtime_type(RuntimeType::TokenSpeed)
            .model(card)
            .label("tokenizer_path", source)
            .health_config(no_health_check())
            .status(WorkerStatus::Ready)
            .build(),
    )
}

type StepHook = Arc<
    dyn Fn(&'static str, &str) -> std::pin::Pin<Box<dyn std::future::Future<Output = ()> + Send>>
        + Send
        + Sync,
>;

tokio::task_local! {
    static STEP_HOOK: StepHook;
}

pub(super) async fn run_step_hook(phase: &'static str, detail: &str) {
    if let Ok(hook) = STEP_HOOK.try_with(Arc::clone) {
        hook(phase, detail).await;
    }
}

pub(super) async fn run_after_load_hook(res: &Result<LoadedTokenizer, String>, source: &str) {
    let phase = if res
        .as_ref()
        .is_ok_and(|(_, _, mm)| matches!(mm, PreloadedMultimodal::Config { .. }))
    {
        "after_load_mm"
    } else {
        "after_load"
    };
    run_step_hook(phase, source).await;
}

type PhaseHook = Arc<
    dyn Fn(&str, Option<&str>) -> std::pin::Pin<Box<dyn std::future::Future<Output = ()> + Send>>
        + Send
        + Sync,
>;

#[derive(Default, Clone)]
struct TestStepHooks {
    before_lock: Option<PhaseHook>,
    after_load: Option<PhaseHook>,
    before_current_worker: Option<PhaseHook>,
    after_template: Option<PhaseHook>,
    before_commit: Option<PhaseHook>,
    before_rollback_remove: Option<PhaseHook>,
}

fn pause_once_hook() -> (
    PhaseHook,
    oneshot::Receiver<()>,
    oneshot::Sender<()>,
    Arc<AtomicUsize>,
) {
    let (reached_tx, reached_rx) = oneshot::channel();
    let (resume_tx, resume_rx) = oneshot::channel();
    let gate = Arc::new(Mutex::new(Some((reached_tx, resume_rx))));
    let calls = Arc::new(AtomicUsize::new(0));
    let calls_ref = Arc::clone(&calls);
    let hook: PhaseHook = Arc::new(move |_source, _tpl| {
        let gate = Arc::clone(&gate);
        let calls = Arc::clone(&calls_ref);
        Box::pin(async move {
            calls.fetch_add(1, Ordering::SeqCst);
            let pair = gate.lock().await.take();
            if let Some((reached, resume)) = pair {
                let _ = reached.send(());
                let _ = resume.await;
            }
        })
    });
    (hook, reached_rx, resume_tx, calls)
}

async fn execute_load_step(
    context: &mut WorkflowContext<TokenizerWorkflowData>,
    hooks: TestStepHooks,
) -> WorkflowResult<StepResult> {
    let combined: StepHook = Arc::new(move |phase, detail| {
        let selected = match phase {
            "before_lock" => hooks.before_lock.clone(),
            "after_load" | "after_load_mm" => hooks.after_load.clone(),
            "before_current_worker" => hooks.before_current_worker.clone(),
            "after_template" => hooks.after_template.clone(),
            "before_commit" => hooks.before_commit.clone(),
            "before_rollback_remove" => hooks.before_rollback_remove.clone(),
            _ => None,
        };
        match selected {
            Some(hook) => hook(detail, Some(phase)),
            None => Box::pin(async {}),
        }
    });
    STEP_HOOK
        .scope(combined, LoadTokenizerStep.execute(context))
        .await
}

fn worker_request(
    id: &str,
    name: &str,
    source: &str,
    chat_template_path: Option<String>,
    for_worker: bool,
) -> TokenizerConfigRequest {
    TokenizerConfigRequest {
        id: id.to_string(),
        name: name.to_string(),
        source: source.to_string(),
        chat_template_path,
        cache_config: None,
        fail_on_duplicate: false,
        for_worker,
    }
}

#[tokio::test]
async fn replacing_a_worker_in_place_mid_load_publishes_the_replacement_source() {
    let old_dir = tokenizer_dir_with_token("old_tok");
    let new_dir = tokenizer_dir_with_token("new_tok");
    let old_source = old_dir.path().to_str().unwrap().to_string();
    let new_source = new_dir.path().to_str().unwrap().to_string();

    let workers = WorkerRegistry::new();
    let worker_id = workers
        .register(worker_with_source(
            "grpc://w1:30000",
            "m",
            &old_source,
            None,
        ))
        .expect("register worker");
    let app_context = app_context(workers);

    let (after_load, paused, resume, _calls) = pause_once_hook();
    let hooks = TestStepHooks {
        after_load: Some(after_load),
        ..Default::default()
    };
    let mut ctx = WorkflowContext::new(
        WorkflowInstanceId::new(),
        create_tokenizer_workflow_data(
            worker_request("t1", "m", &old_source, None, true),
            Arc::clone(&app_context),
        ),
    );
    #[expect(clippy::disallowed_methods, reason = "test awaits the spawned task")]
    let step = tokio::spawn(async move {
        let res = execute_load_step(&mut ctx, hooks).await;
        (res, ctx)
    });

    paused.await.expect("first load paused mid-flight");
    assert!(
        app_context.worker_registry.replace(
            &worker_id,
            worker_with_source("grpc://w1:30000", "m", &new_source, None),
        ),
        "in-place worker replacement must succeed"
    );
    resume.send(()).expect("release mid-load pause");

    let (res, _ctx) = step.await.unwrap();
    assert_eq!(res.expect("step succeeds"), StepResult::Success);

    let entry = app_context
        .tokenizer_registry
        .get_by_name("m")
        .expect("replacement tokenizer published");
    assert_eq!(
        entry.source, new_source,
        "replacement source must be published instead of the superseded source"
    );
    assert_eq!(entry.tokenizer.token_to_id("new_tok"), Some(0));
    assert_eq!(entry.tokenizer.token_to_id("old_tok"), None);
    assert!(app_context.worker_loaded_tokenizers.contains(&entry.id));
}

#[tokio::test]
async fn removing_the_sole_worker_mid_load_skips_publication() {
    let dir = tokenizer_dir_with_token("only_tok");
    let source = dir.path().to_str().unwrap().to_string();

    let workers = WorkerRegistry::new();
    let worker_id = workers
        .register(worker_with_source("grpc://w1:30000", "m", &source, None))
        .expect("register worker");
    let app_context = app_context(workers);

    let (after_load, paused, resume, _calls) = pause_once_hook();
    let hooks = TestStepHooks {
        after_load: Some(after_load),
        ..Default::default()
    };
    let mut ctx = WorkflowContext::new(
        WorkflowInstanceId::new(),
        create_tokenizer_workflow_data(
            worker_request("t1", "m", &source, None, true),
            Arc::clone(&app_context),
        ),
    );
    #[expect(clippy::disallowed_methods, reason = "test awaits the spawned task")]
    let step = tokio::spawn(async move {
        let res = execute_load_step(&mut ctx, hooks).await;
        (res, ctx)
    });

    paused.await.expect("load paused mid-flight");
    assert!(app_context.worker_registry.remove(&worker_id).is_some());
    resume.send(()).expect("release mid-load pause");

    let (res, ctx) = step.await.unwrap();
    assert_eq!(res.expect("step skips cleanly"), StepResult::Success);
    assert!(app_context.tokenizer_registry.get_by_name("m").is_none());
    assert_eq!(app_context.tokenizer_registry.len(), 0);
    assert!(!app_context.worker_loaded_tokenizers.contains("t1"));
    assert_eq!(
        ctx.data.vocab_size, None,
        "a removed sole worker's load must skip publication rather than publish and release"
    );
}

#[tokio::test]
async fn removing_a_worker_mid_load_while_a_new_worker_names_another_source_publishes_the_new_source(
) {
    let old_dir = tokenizer_dir_with_token("old_tok");
    let new_dir = tokenizer_dir_with_token("new_tok");
    let old_source = old_dir.path().to_str().unwrap().to_string();
    let new_source = new_dir.path().to_str().unwrap().to_string();

    let workers = WorkerRegistry::new();
    let worker_id = workers
        .register(worker_with_source(
            "grpc://w1:30000",
            "m",
            &old_source,
            None,
        ))
        .expect("register worker");
    let app_context = app_context(workers);

    let (after_load, paused, resume, _calls) = pause_once_hook();
    let hooks = TestStepHooks {
        after_load: Some(after_load),
        ..Default::default()
    };
    let mut ctx = WorkflowContext::new(
        WorkflowInstanceId::new(),
        create_tokenizer_workflow_data(
            worker_request("t1", "m", &old_source, None, true),
            Arc::clone(&app_context),
        ),
    );
    #[expect(clippy::disallowed_methods, reason = "test awaits the spawned task")]
    let step = tokio::spawn(async move { execute_load_step(&mut ctx, hooks).await });

    paused.await.expect("load paused mid-flight");
    assert!(app_context.worker_registry.remove(&worker_id).is_some());
    app_context
        .worker_registry
        .register(worker_with_source(
            "grpc://w2:30000",
            "m",
            &new_source,
            None,
        ))
        .expect("register replacement worker");
    resume.send(()).expect("release mid-load pause");

    assert_eq!(
        step.await.unwrap().expect("step succeeds"),
        StepResult::Success
    );
    let entry = app_context
        .tokenizer_registry
        .get_by_name("m")
        .expect("new worker's tokenizer published");
    assert_eq!(entry.source, new_source);
    assert_eq!(entry.tokenizer.token_to_id("new_tok"), Some(0));
    assert_eq!(entry.tokenizer.token_to_id("old_tok"), None);
}

#[tokio::test]
async fn a_second_worker_with_the_same_source_allows_an_inflight_load_to_publish_when_the_first_leaves(
) {
    let dir = tokenizer_dir_with_token("shared_tok");
    let source = dir.path().to_str().unwrap().to_string();

    let workers = WorkerRegistry::new();
    let w1 = workers
        .register(worker_with_source("grpc://w1:30000", "m", &source, None))
        .expect("register first worker");
    workers
        .register(worker_with_source("grpc://w2:30000", "m", &source, None))
        .expect("register second worker");
    let app_context = app_context(workers);

    let (after_load, paused, resume, calls) = pause_once_hook();
    let hooks = TestStepHooks {
        after_load: Some(after_load),
        ..Default::default()
    };
    let mut ctx = WorkflowContext::new(
        WorkflowInstanceId::new(),
        create_tokenizer_workflow_data(
            worker_request("t1", "m", &source, None, true),
            Arc::clone(&app_context),
        ),
    );
    #[expect(clippy::disallowed_methods, reason = "test awaits the spawned task")]
    let step = tokio::spawn(async move { execute_load_step(&mut ctx, hooks).await });

    paused.await.expect("load paused mid-flight");
    assert!(app_context.worker_registry.remove(&w1).is_some());
    resume.send(()).expect("release mid-load pause");

    assert_eq!(
        step.await.unwrap().expect("step succeeds"),
        StepResult::Success
    );
    let entry = app_context
        .tokenizer_registry
        .get_by_name("m")
        .expect("shared tokenizer published");
    assert_eq!(entry.id, "t1");
    assert_eq!(entry.source, source);
    assert_eq!(entry.tokenizer.token_to_id("shared_tok"), Some(0));
    assert_eq!(
        calls.load(Ordering::SeqCst),
        1,
        "load must publish directly without reloading when another live worker names the same source"
    );
    assert!(app_context.worker_loaded_tokenizers.contains("t1"));
}

#[tokio::test]
async fn replacing_a_workers_chat_template_mid_load_publishes_the_new_template() {
    let dir = tokenizer_dir_with_token("hello");
    let source = dir.path().to_str().unwrap().to_string();
    let tpl_dir = tempfile::tempdir().unwrap();
    let old_tpl_path = tpl_dir.path().join("old.jinja");
    let new_tpl_path = tpl_dir.path().join("new.jinja");
    std::fs::write(&old_tpl_path, "old: {{ messages[0]['content'] }}").unwrap();
    std::fs::write(&new_tpl_path, "new: {{ messages[0]['content'] }}").unwrap();
    let old_tpl = old_tpl_path.to_str().unwrap().to_string();
    let new_tpl = new_tpl_path.to_str().unwrap().to_string();

    let workers = WorkerRegistry::new();
    let worker_id = workers
        .register(worker_with_source(
            "grpc://w1:30000",
            "m",
            &source,
            Some(&old_tpl),
        ))
        .expect("register worker");
    let app_context = app_context(workers);

    let (after_load, paused, resume, _calls) = pause_once_hook();
    let hooks = TestStepHooks {
        after_load: Some(after_load),
        ..Default::default()
    };
    let mut ctx = WorkflowContext::new(
        WorkflowInstanceId::new(),
        create_tokenizer_workflow_data(
            worker_request("t1", "m", &source, Some(old_tpl), true),
            Arc::clone(&app_context),
        ),
    );
    #[expect(clippy::disallowed_methods, reason = "test awaits the spawned task")]
    let step = tokio::spawn(async move { execute_load_step(&mut ctx, hooks).await });

    paused.await.expect("load paused mid-flight");
    assert!(app_context.worker_registry.replace(
        &worker_id,
        worker_with_source("grpc://w1:30000", "m", &source, Some(&new_tpl)),
    ));
    resume.send(()).expect("release mid-load pause");

    assert_eq!(
        step.await.unwrap().expect("step succeeds"),
        StepResult::Success
    );
    let entry = app_context
        .tokenizer_registry
        .get_by_name("m")
        .expect("replacement template published");
    assert_eq!(rendered(&entry), "new: hi");
}

#[tokio::test]
async fn replacing_a_bundle_supplier_mid_fetch_publishes_the_replacement_and_drops_stale_multimodal_config(
) {
    let old_dir = tokenizer_dir_with_token("old_bundle_tok");
    let new_dir = tokenizer_dir_with_token("new_local_tok");
    let new_source = new_dir.path().to_str().unwrap().to_string();

    let old_bundle = Arc::new(bundle_of([
        (
            "tokenizer.json",
            std::fs::read_to_string(old_dir.path().join("tokenizer.json")).unwrap(),
        ),
        ("config.json", r#"{"model_type": "test_mm"}"#.to_string()),
    ]));
    let (reached_tx, reached_rx) = oneshot::channel();
    let (resume_tx, resume_rx) = oneshot::channel();
    let calls = Arc::new(AtomicUsize::new(0));
    let (addr, server) = serve(CountingTokenizerEngine {
        calls: Arc::clone(&calls),
        bundles: Arc::new(Mutex::new(VecDeque::from([old_bundle]))),
        expected_api_key: None,
        never_answers: None,
        pause: Some(Arc::new(Mutex::new(Some((reached_tx, resume_rx))))),
        recorded_id: None,
    })
    .await;

    let url = format!("grpc://{addr}");
    let workers = WorkerRegistry::new();
    let worker_id = workers
        .register(worker_with_source(&url, "m", "/no/such/old/source", None))
        .expect("register worker");
    let app_context = app_context(workers);

    let mut ctx = WorkflowContext::new(
        WorkflowInstanceId::new(),
        create_tokenizer_workflow_data(
            worker_request("t1", "m", "/no/such/old/source", None, true),
            Arc::clone(&app_context),
        ),
    );
    #[expect(clippy::disallowed_methods, reason = "test awaits the spawned task")]
    let step = tokio::spawn(async move { LoadTokenizerStep.execute(&mut ctx).await });

    reached_rx
        .await
        .expect("GetTokenizer RPC reached test server");
    assert!(app_context
        .worker_registry
        .replace(&worker_id, worker_with_source(&url, "m", &new_source, None),));
    resume_tx.send(()).expect("release GetTokenizer RPC");

    assert_eq!(
        step.await.unwrap().expect("step succeeds"),
        StepResult::Success
    );
    server.abort();

    let entry = app_context
        .tokenizer_registry
        .get_by_name("m")
        .expect("replacement tokenizer published");
    assert_eq!(entry.source, new_source);
    assert_eq!(entry.tokenizer.token_to_id("new_local_tok"), Some(0));
    assert_eq!(entry.tokenizer.token_to_id("old_bundle_tok"), None);
    assert!(
        app_context
            .multimodal_config_registry
            .get(&entry.id)
            .is_none(),
        "multimodal config from a discarded worker bundle must not be retained"
    );
}

#[tokio::test]
async fn a_queued_obsolete_worker_job_does_not_publish_ahead_of_its_replacement() {
    let old_dir = tokenizer_dir_with_token("old_queued_tok");
    let new_dir = tokenizer_dir_with_token("new_queued_tok");
    let old_source = old_dir.path().to_str().unwrap().to_string();
    let new_source = new_dir.path().to_str().unwrap().to_string();

    let workers = WorkerRegistry::new();
    let worker_id = workers
        .register(worker_with_source(
            "grpc://w1:30000",
            "m",
            &old_source,
            None,
        ))
        .expect("register worker");
    let app_context = app_context(workers);

    let (hold_started_tx, hold_started_rx) = oneshot::channel();
    let (hold_fail_tx, hold_fail_rx) = oneshot::channel();
    let holder_ctx = Arc::clone(&app_context);
    #[expect(clippy::disallowed_methods, reason = "test awaits the spawned task")]
    let holder = tokio::spawn(async move {
        holder_ctx
            .tokenizer_registry
            .load("hold", "m", "hold-src", || async move {
                let _ = hold_started_tx.send(());
                let _ = hold_fail_rx.await;
                Err::<Arc<dyn Tokenizer>, String>("earlier load failed".to_string())
            })
            .await
    });
    hold_started_rx.await.expect("holder took per-name lock");

    let (queued_tx, queued_rx) = oneshot::channel();
    let queued_slot = Arc::new(Mutex::new(Some(queued_tx)));
    let before_lock: PhaseHook = Arc::new(move |_source, _tpl| {
        let slot = Arc::clone(&queued_slot);
        Box::pin(async move {
            if let Some(tx) = slot.lock().await.take() {
                let _ = tx.send(());
            }
        })
    });
    let old_loaded = Arc::new(AtomicUsize::new(0));
    let old_loaded_ref = Arc::clone(&old_loaded);
    let old_source_check = old_source.clone();
    let after_load: PhaseHook = Arc::new(move |src, _tpl| {
        let count = Arc::clone(&old_loaded_ref);
        let is_old = src == old_source_check;
        Box::pin(async move {
            if is_old {
                count.fetch_add(1, Ordering::SeqCst);
            }
        })
    });
    let hooks1 = TestStepHooks {
        before_lock: Some(before_lock),
        after_load: Some(after_load),
        ..Default::default()
    };
    let mut ctx1 = WorkflowContext::new(
        WorkflowInstanceId::new(),
        create_tokenizer_workflow_data(
            worker_request("old-id", "m", &old_source, None, true),
            Arc::clone(&app_context),
        ),
    );
    #[expect(clippy::disallowed_methods, reason = "test awaits the spawned task")]
    let job1 = tokio::spawn(async move { execute_load_step(&mut ctx1, hooks1).await });

    queued_rx.await.expect("obsolete job reached loading lock");
    for _ in 0..8 {
        tokio::task::yield_now().await;
    }

    assert!(app_context.worker_registry.replace(
        &worker_id,
        worker_with_source("grpc://w1:30000", "m", &new_source, None),
    ));

    let mut ctx2 = WorkflowContext::new(
        WorkflowInstanceId::new(),
        create_tokenizer_workflow_data(
            worker_request("new-id", "m", &new_source, None, true),
            Arc::clone(&app_context),
        ),
    );
    #[expect(clippy::disallowed_methods, reason = "test awaits the spawned task")]
    let job2 = tokio::spawn(async move { LoadTokenizerStep.execute(&mut ctx2).await });
    for _ in 0..8 {
        tokio::task::yield_now().await;
    }

    hold_fail_tx.send(()).expect("fail earlier lock holder");
    assert!(holder.await.unwrap().is_err());
    assert_eq!(
        job1.await.unwrap().expect("job1 succeeds"),
        StepResult::Success
    );
    assert_eq!(
        job2.await.unwrap().expect("job2 succeeds"),
        StepResult::Success
    );

    let entry = app_context
        .tokenizer_registry
        .get_by_name("m")
        .expect("replacement tokenizer published");
    assert_eq!(entry.source, new_source);
    assert_eq!(entry.tokenizer.token_to_id("new_queued_tok"), Some(0));
    assert_eq!(entry.tokenizer.token_to_id("old_queued_tok"), None);
    assert_eq!(
        old_loaded.load(Ordering::SeqCst),
        0,
        "obsolete queued job must skip loading its superseded source"
    );
}

#[tokio::test]
async fn an_operator_load_publishes_even_when_workers_are_absent_or_name_another_source() {
    let op_dir = tokenizer_dir_with_token("op_tok");
    let worker_dir = tokenizer_dir_with_token("worker_tok");
    let op_source = op_dir.path().to_str().unwrap().to_string();
    let worker_source = worker_dir.path().to_str().unwrap().to_string();

    let workers = WorkerRegistry::new();
    let worker_id = workers
        .register(worker_with_source(
            "grpc://w1:30000",
            "m",
            &worker_source,
            None,
        ))
        .expect("register worker");
    let app_context = app_context(workers);

    let (after_load, paused, resume, _calls) = pause_once_hook();
    let hooks = TestStepHooks {
        after_load: Some(after_load),
        ..Default::default()
    };
    let mut ctx = WorkflowContext::new(
        WorkflowInstanceId::new(),
        create_tokenizer_workflow_data(
            worker_request("op-id", "m", &op_source, None, false),
            Arc::clone(&app_context),
        ),
    );
    #[expect(clippy::disallowed_methods, reason = "test awaits the spawned task")]
    let step = tokio::spawn(async move { execute_load_step(&mut ctx, hooks).await });

    paused.await.expect("operator load paused mid-flight");
    assert!(app_context.worker_registry.remove(&worker_id).is_some());
    resume.send(()).expect("release mid-load pause");

    assert_eq!(
        step.await.unwrap().expect("operator step succeeds"),
        StepResult::Success
    );
    let entry = app_context
        .tokenizer_registry
        .get_by_name("m")
        .expect("operator tokenizer published");
    assert_eq!(entry.id, "op-id");
    assert_eq!(entry.source, op_source);
    assert_eq!(entry.tokenizer.token_to_id("op_tok"), Some(0));
    assert!(!app_context.worker_loaded_tokenizers.contains("op-id"));
}

#[tokio::test]
async fn replacing_a_failing_worker_source_mid_load_recovers_with_the_replacement() {
    let new_dir = tokenizer_dir_with_token("recovered_tok");
    let new_source = new_dir.path().to_str().unwrap().to_string();

    let workers = WorkerRegistry::new();
    let worker_id = workers
        .register(worker_with_source(
            "grpc://w1:30000",
            "m",
            "/no/such/failing/source",
            None,
        ))
        .expect("register worker");
    let app_context = app_context(workers);

    let (after_load, paused, resume, _calls) = pause_once_hook();
    let hooks = TestStepHooks {
        after_load: Some(after_load),
        ..Default::default()
    };
    let mut ctx = WorkflowContext::new(
        WorkflowInstanceId::new(),
        create_tokenizer_workflow_data(
            worker_request("t1", "m", "/no/such/failing/source", None, true),
            Arc::clone(&app_context),
        ),
    );
    #[expect(clippy::disallowed_methods, reason = "test awaits the spawned task")]
    let step = tokio::spawn(async move { execute_load_step(&mut ctx, hooks).await });

    paused.await.expect("failing load reached mid-load pause");
    assert!(app_context.worker_registry.replace(
        &worker_id,
        worker_with_source("grpc://w1:30000", "m", &new_source, None),
    ));
    resume.send(()).expect("release mid-load pause");

    assert_eq!(
        step.await.unwrap().expect("step recovers"),
        StepResult::Success
    );
    let entry = app_context
        .tokenizer_registry
        .get_by_name("m")
        .expect("replacement tokenizer published");
    assert_eq!(entry.source, new_source);
    assert_eq!(entry.tokenizer.token_to_id("recovered_tok"), Some(0));
}

#[tokio::test]
async fn replacing_a_bundle_supplier_in_place_with_the_same_source_fetches_the_new_bundle() {
    let old_dir = tokenizer_dir_with_token("old_incarnation");
    let new_dir = tokenizer_dir_with_token("new_incarnation");
    let old_bundle = Arc::new(bundle_of([(
        "tokenizer.json",
        std::fs::read_to_string(old_dir.path().join("tokenizer.json")).unwrap(),
    )]));
    let new_bundle = Arc::new(bundle_of([(
        "tokenizer.json",
        std::fs::read_to_string(new_dir.path().join("tokenizer.json")).unwrap(),
    )]));

    let (reached_tx, reached_rx) = oneshot::channel();
    let (resume_tx, resume_rx) = oneshot::channel();
    let calls = Arc::new(AtomicUsize::new(0));
    let (addr, server) = serve(CountingTokenizerEngine {
        calls: Arc::clone(&calls),
        bundles: Arc::new(Mutex::new(VecDeque::from([old_bundle, new_bundle]))),
        expected_api_key: None,
        never_answers: None,
        pause: Some(Arc::new(Mutex::new(Some((reached_tx, resume_rx))))),
        recorded_id: None,
    })
    .await;

    let workers = WorkerRegistry::new();
    let url = format!("grpc://{addr}");
    let w1 = workers
        .register(worker_with_source(&url, "m", "/no/such/remote", None))
        .expect("register worker");
    let app_context = app_context(workers);

    let mut ctx = WorkflowContext::new(
        WorkflowInstanceId::new(),
        create_tokenizer_workflow_data(
            worker_request("t1", "m", "/no/such/remote", None, true),
            Arc::clone(&app_context),
        ),
    );
    #[expect(clippy::disallowed_methods, reason = "test awaits the spawned task")]
    let step = tokio::spawn(async move { LoadTokenizerStep.execute(&mut ctx).await });

    reached_rx
        .await
        .expect("GetTokenizer RPC reached test engine");
    assert!(
        app_context
            .worker_registry
            .replace(&w1, worker_with_source(&url, "m", "/no/such/remote", None),),
        "in-place same-URL replacement must succeed"
    );
    resume_tx.send(()).expect("release first GetTokenizer RPC");

    assert_eq!(
        step.await.unwrap().expect("step succeeds"),
        StepResult::Success
    );
    server.abort();

    let entry = app_context
        .tokenizer_registry
        .get_by_name("m")
        .expect("new incarnation bundle published");
    assert_eq!(entry.tokenizer.token_to_id("new_incarnation"), Some(0));
    assert_eq!(entry.tokenizer.token_to_id("old_incarnation"), None);
    assert_eq!(calls.load(Ordering::SeqCst), 2);
}

#[tokio::test]
async fn continuous_worker_source_churn_ends_at_the_revalidation_bound() {
    let dirs: Vec<tempfile::TempDir> = (0..=MAX_WORKER_REVALIDATION_ROUNDS)
        .map(|i| tokenizer_dir_with_token(&format!("tok_{i}")))
        .collect();
    let sources: Vec<String> = dirs
        .iter()
        .map(|d| d.path().to_str().unwrap().to_string())
        .collect();

    let workers = WorkerRegistry::new();
    let worker_id = workers
        .register(worker_with_source(
            "grpc://w1:30000",
            "m",
            &sources[0],
            None,
        ))
        .expect("register worker");
    let app_context = app_context(workers);

    let round = Arc::new(AtomicUsize::new(0));
    let round_ref = Arc::clone(&round);
    let registry_ref = Arc::clone(&app_context.worker_registry);
    let sources_ref = Arc::new(sources.clone());
    let after_load: PhaseHook = Arc::new(move |_src, _tpl| {
        let next_idx = round_ref.fetch_add(1, Ordering::SeqCst) + 1;
        let registry = Arc::clone(&registry_ref);
        let worker_id = worker_id.clone();
        let next_source = sources_ref[next_idx].clone();
        Box::pin(async move {
            assert!(registry.replace(
                &worker_id,
                worker_with_source("grpc://w1:30000", "m", &next_source, None),
            ));
        })
    });
    let hooks = TestStepHooks {
        after_load: Some(after_load),
        ..Default::default()
    };
    let mut ctx = WorkflowContext::new(
        WorkflowInstanceId::new(),
        create_tokenizer_workflow_data(
            worker_request("t1", "m", &sources[0], None, true),
            Arc::clone(&app_context),
        ),
    );

    let err = execute_load_step(&mut ctx, hooks)
        .await
        .expect_err("unbounded churn must hit the revalidation cap");
    assert!(
        err.to_string().contains("revalidation rounds"),
        "unexpected error: {err}"
    );
    assert_eq!(round.load(Ordering::SeqCst), MAX_WORKER_REVALIDATION_ROUNDS);
    assert!(app_context.tokenizer_registry.get_by_name("m").is_none());
}

#[tokio::test]
async fn a_departed_models_queued_load_does_not_publish_an_aliasing_models_tokenizer() {
    let dir_a = tokenizer_dir_with_token("tok_a");
    let dir_b = tokenizer_dir_with_token("tok_b");
    let source_a = dir_a.path().to_str().unwrap().to_string();
    let source_b = dir_b.path().to_str().unwrap().to_string();

    let workers = WorkerRegistry::new();
    let w_a = workers
        .register(worker_with_source(
            "grpc://wa:30000",
            "model-a",
            &source_a,
            None,
        ))
        .expect("register model-a worker");
    assert!(workers.remove(&w_a).is_some());

    let aliasing_b: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("grpc://wb:30000")
            .worker_type(WorkerType::Regular)
            .connection_mode(ConnectionMode::Grpc)
            .runtime_type(RuntimeType::TokenSpeed)
            .model(ModelCard::new("model-b").with_alias("model-a"))
            .label("tokenizer_path", &source_b)
            .health_config(no_health_check())
            .status(WorkerStatus::Ready)
            .build(),
    );
    workers
        .register(aliasing_b)
        .expect("register model-b aliasing model-a");
    let app_context = app_context(workers);

    let mut stale_ctx = WorkflowContext::new(
        WorkflowInstanceId::new(),
        create_tokenizer_workflow_data(
            worker_request("t-a-stale", "model-a", &source_a, None, true),
            Arc::clone(&app_context),
        ),
    );
    assert_eq!(
        LoadTokenizerStep
            .execute(&mut stale_ctx)
            .await
            .expect("stale load skips cleanly"),
        StepResult::Success
    );
    assert!(
        stale_ctx.data.vocab_size.is_none(),
        "stale load must skip publication rather than publishing an aliasing model's tokenizer before cleanup"
    );
    assert!(
        app_context
            .tokenizer_registry
            .get_by_name("model-a")
            .is_none(),
        "an aliasing model's tokenizer must not be published under the departed canonical model's name"
    );

    app_context
        .worker_registry
        .register(worker_with_source(
            "grpc://wa2:30000",
            "model-a",
            &source_a,
            None,
        ))
        .expect("canonical model-a returns");
    let mut fresh_ctx = WorkflowContext::new(
        WorkflowInstanceId::new(),
        create_tokenizer_workflow_data(
            worker_request("t-a-fresh", "model-a", &source_a, None, true),
            Arc::clone(&app_context),
        ),
    );
    assert_eq!(
        LoadTokenizerStep
            .execute(&mut fresh_ctx)
            .await
            .expect("fresh canonical load succeeds"),
        StepResult::Success
    );
    let entry = app_context
        .tokenizer_registry
        .get_by_name("model-a")
        .expect("canonical model-a tokenizer published");
    assert_eq!(entry.source, source_a);
    assert_eq!(entry.tokenizer.token_to_id("tok_a"), Some(0));
    assert_eq!(entry.tokenizer.token_to_id("tok_b"), None);
}

#[tokio::test]
async fn same_url_replacement_during_snapshot_is_not_mistaken_for_last_worker_leaving() {
    let dir = tokenizer_dir_with_token("kept_tok");
    let source = dir.path().to_str().unwrap().to_string();

    let workers = WorkerRegistry::new();
    let worker_id = workers
        .register(worker_with_source("grpc://w1:30000", "m", &source, None))
        .expect("register worker");
    let app_context = app_context(workers);

    let seen = Arc::new(AtomicUsize::new(0));
    let seen_ref = Arc::clone(&seen);
    let registry_ref = Arc::clone(&app_context.worker_registry);
    let source_ref = source.clone();
    let before_current_worker: PhaseHook = Arc::new(move |_url, _tpl| {
        let n = seen_ref.fetch_add(1, Ordering::SeqCst) + 1;
        let registry = Arc::clone(&registry_ref);
        let worker_id = worker_id.clone();
        let source = source_ref.clone();
        Box::pin(async move {
            if n == 2 {
                assert!(registry.replace(
                    &worker_id,
                    worker_with_source("grpc://w1:30000", "m", &source, None),
                ));
            }
        })
    });
    let hooks = TestStepHooks {
        before_current_worker: Some(before_current_worker),
        ..Default::default()
    };
    let mut ctx = WorkflowContext::new(
        WorkflowInstanceId::new(),
        create_tokenizer_workflow_data(
            worker_request("t1", "m", &source, None, true),
            Arc::clone(&app_context),
        ),
    );
    assert_eq!(
        execute_load_step(&mut ctx, hooks)
            .await
            .expect("step succeeds"),
        StepResult::Success
    );
    let entry = app_context
        .tokenizer_registry
        .get_by_name("m")
        .expect("same-URL replacement during snapshot must not skip publication");
    assert_eq!(entry.source, source);
    assert_eq!(entry.tokenizer.token_to_id("kept_tok"), Some(0));
    assert!(
        seen.load(Ordering::SeqCst) >= 2,
        "the worker must have been replaced mid-snapshot"
    );
}

#[tokio::test]
async fn same_url_replacement_during_template_resolution_retries_snapshot() {
    let dir = tokenizer_dir_with_token("hello");
    let source = dir.path().to_str().unwrap().to_string();
    let tpl_dir = tempfile::tempdir().unwrap();
    let old_tpl_path = tpl_dir.path().join("old.jinja");
    let new_tpl_path = tpl_dir.path().join("new.jinja");
    std::fs::write(&old_tpl_path, "old: {{ messages[0]['content'] }}").unwrap();
    std::fs::write(&new_tpl_path, "new: {{ messages[0]['content'] }}").unwrap();
    let old_tpl = old_tpl_path.to_str().unwrap().to_string();
    let new_tpl = new_tpl_path.to_str().unwrap().to_string();

    let workers = WorkerRegistry::new();
    let worker_id = workers
        .register(worker_with_source(
            "grpc://w1:30000",
            "m",
            &source,
            Some(&old_tpl),
        ))
        .expect("register worker");
    let app_context = app_context(workers);

    let fired = Arc::new(AtomicBool::new(false));
    let fired_ref = Arc::clone(&fired);
    let ctx_ref = Arc::clone(&app_context);
    let source_ref = source.clone();
    let new_tpl_ref = new_tpl.clone();
    let after_template: PhaseHook = Arc::new(move |_url, _tpl| {
        let ctx = Arc::clone(&ctx_ref);
        let fired = Arc::clone(&fired_ref);
        let worker_id = worker_id.clone();
        let source = source_ref.clone();
        let new_tpl = new_tpl_ref.clone();
        Box::pin(async move {
            if ctx.tokenizer_registry.contains("m") && !fired.swap(true, Ordering::SeqCst) {
                assert!(ctx.worker_registry.replace(
                    &worker_id,
                    worker_with_source("grpc://w1:30000", "m", &source, Some(&new_tpl)),
                ));
            }
        })
    });
    let hooks = TestStepHooks {
        after_template: Some(after_template),
        ..Default::default()
    };
    let mut ctx = WorkflowContext::new(
        WorkflowInstanceId::new(),
        create_tokenizer_workflow_data(
            worker_request("t1", "m", &source, Some(old_tpl), true),
            Arc::clone(&app_context),
        ),
    );
    assert_eq!(
        execute_load_step(&mut ctx, hooks)
            .await
            .expect("step succeeds"),
        StepResult::Success
    );
    assert!(fired.load(Ordering::SeqCst));
    let entry = app_context
        .tokenizer_registry
        .get_by_name("m")
        .expect("replacement template published");
    assert_eq!(rendered(&entry), "new: hi");
}

#[tokio::test]
async fn rollback_rechecks_membership_after_removal_and_loads_racing_import() {
    let old_dir = tokenizer_dir_with_token("old_tok");
    let new_dir = tokenizer_dir_with_token("new_tok");
    let old_source = old_dir.path().to_str().unwrap().to_string();
    let new_source = new_dir.path().to_str().unwrap().to_string();

    let workers = WorkerRegistry::new();
    let w1 = workers
        .register(worker_with_source(
            "grpc://w1:30000",
            "m",
            &old_source,
            None,
        ))
        .expect("register first worker");
    let app_context = app_context(workers);

    let removed_w1 = Arc::new(AtomicBool::new(false));
    let removed_w1_ref = Arc::clone(&removed_w1);
    let ctx_for_remove = Arc::clone(&app_context);
    let before_current_worker: PhaseHook = Arc::new(move |_url, _tpl| {
        let ctx = Arc::clone(&ctx_for_remove);
        let flag = Arc::clone(&removed_w1_ref);
        let w1 = w1.clone();
        Box::pin(async move {
            if ctx.tokenizer_registry.contains("m") && !flag.swap(true, Ordering::SeqCst) {
                assert!(ctx.worker_registry.remove(&w1).is_some());
            }
        })
    });

    let arrived_w2 = Arc::new(AtomicBool::new(false));
    let arrived_w2_ref = Arc::clone(&arrived_w2);
    let ctx_for_arrive = Arc::clone(&app_context);
    let new_source_ref = new_source.clone();
    let before_rollback_remove: PhaseHook = Arc::new(move |_src, _tpl| {
        let ctx = Arc::clone(&ctx_for_arrive);
        let flag = Arc::clone(&arrived_w2_ref);
        let new_source = new_source_ref.clone();
        Box::pin(async move {
            if !flag.swap(true, Ordering::SeqCst) {
                assert!(
                    ctx.tokenizer_registry.contains("m"),
                    "published entry is still visible to a racing import before rollback removal"
                );
                ctx.worker_registry
                    .register(worker_with_source(
                        "grpc://w2:30000",
                        "m",
                        &new_source,
                        None,
                    ))
                    .expect("register racing worker");
            }
        })
    });

    let hooks = TestStepHooks {
        before_current_worker: Some(before_current_worker),
        before_rollback_remove: Some(before_rollback_remove),
        ..Default::default()
    };
    let mut ctx = WorkflowContext::new(
        WorkflowInstanceId::new(),
        create_tokenizer_workflow_data(
            worker_request("t1", "m", &old_source, None, true),
            Arc::clone(&app_context),
        ),
    );
    assert_eq!(
        execute_load_step(&mut ctx, hooks)
            .await
            .expect("step succeeds"),
        StepResult::Success
    );
    assert!(removed_w1.load(Ordering::SeqCst));
    assert!(arrived_w2.load(Ordering::SeqCst));

    let entry = app_context
        .tokenizer_registry
        .get_by_name("m")
        .expect("racing worker must not be stranded without a tokenizer after rollback");
    assert_eq!(entry.source, new_source);
    assert_eq!(entry.tokenizer.token_to_id("new_tok"), Some(0));
    assert_eq!(entry.tokenizer.token_to_id("old_tok"), None);
}

#[tokio::test]
async fn cancelling_during_revalidation_does_not_leak_bundle_multimodal_config_to_retry() {
    let old_dir = tokenizer_dir_with_token("old_bundle_tok");
    let new_dir = tokenizer_dir_with_token("new_local_tok");
    let new_source = new_dir.path().to_str().unwrap().to_string();

    let old_bundle = Arc::new(bundle_of([
        (
            "tokenizer.json",
            std::fs::read_to_string(old_dir.path().join("tokenizer.json")).unwrap(),
        ),
        ("config.json", r#"{"model_type": "stale_mm"}"#.to_string()),
    ]));
    let calls = Arc::new(AtomicUsize::new(0));
    let (addr, server) = spawn_tokenizer_engine(Arc::clone(&calls), Some(old_bundle), None).await;
    let url = format!("grpc://{addr}");

    // Uncancelled control: prove the exact same bundle populates multimodal_config_registry.
    let control_workers = WorkerRegistry::new();
    control_workers
        .register(worker_with_source(&url, "m", "/no/such/old/source", None))
        .expect("register control worker");
    let control_app = app_context(control_workers);
    let mut control_ctx = WorkflowContext::new(
        WorkflowInstanceId::new(),
        create_tokenizer_workflow_data(
            worker_request("t-control", "m", "/no/such/old/source", None, true),
            Arc::clone(&control_app),
        ),
    );
    assert_eq!(
        LoadTokenizerStep
            .execute(&mut control_ctx)
            .await
            .expect("uncancelled control succeeds"),
        StepResult::Success
    );
    let control_entry = control_app
        .tokenizer_registry
        .get_by_name("m")
        .expect("control bundle published");
    assert_eq!(
        control_entry.tokenizer.token_to_id("old_bundle_tok"),
        Some(0)
    );
    let control_mm = control_app
        .multimodal_config_registry
        .get(&control_entry.id)
        .expect("same bundle must populate multimodal_config_registry when uncancelled");
    assert_eq!(control_mm.config["model_type"], "stale_mm");

    let workers = WorkerRegistry::new();
    let worker_id = workers
        .register(worker_with_source(&url, "m", "/no/such/old/source", None))
        .expect("register worker");
    let app_context = app_context(workers);

    let parsed_mm = Arc::new(AtomicBool::new(false));
    let parsed_mm_set = Arc::clone(&parsed_mm);
    let after_load: PhaseHook = Arc::new(move |_src, phase| {
        let flag = Arc::clone(&parsed_mm_set);
        let has_mm = phase == Some("after_load_mm");
        Box::pin(async move {
            if has_mm {
                flag.store(true, Ordering::SeqCst);
            }
        })
    });

    let (paused_tx, paused_rx) = oneshot::channel();
    let paused_slot = Arc::new(Mutex::new(Some(paused_tx)));
    let parsed_mm_check = Arc::clone(&parsed_mm);
    let before_current_worker: PhaseHook = Arc::new(move |_url, _tpl| {
        let parsed_mm = Arc::clone(&parsed_mm_check);
        let paused_slot = Arc::clone(&paused_slot);
        Box::pin(async move {
            if parsed_mm.load(Ordering::SeqCst) {
                if let Some(tx) = paused_slot.lock().await.take() {
                    let _ = tx.send(());
                    std::future::pending::<()>().await;
                }
            }
        })
    });
    let hooks = TestStepHooks {
        after_load: Some(after_load),
        before_current_worker: Some(before_current_worker),
        ..Default::default()
    };

    let mut ctx1 = WorkflowContext::new(
        WorkflowInstanceId::new(),
        create_tokenizer_workflow_data(
            worker_request("t1", "m", "/no/such/old/source", None, true),
            Arc::clone(&app_context),
        ),
    );
    #[expect(clippy::disallowed_methods, reason = "test aborts the spawned task")]
    let attempt1 = tokio::spawn(async move { execute_load_step(&mut ctx1, hooks).await });

    paused_rx
        .await
        .expect("attempt 1 paused during post-load revalidation");
    assert!(
        parsed_mm.load(Ordering::SeqCst),
        "pause must occur only after the bundle parsed Some(mm_config)"
    );
    assert!(
        !app_context.tokenizer_registry.contains("m"),
        "pause must occur during pre-publication revalidation before publication"
    );
    attempt1.abort();
    let _ = attempt1.await;
    server.abort();

    assert!(app_context
        .worker_registry
        .replace(&worker_id, worker_with_source(&url, "m", &new_source, None),));

    let mut ctx2 = WorkflowContext::new(
        WorkflowInstanceId::new(),
        create_tokenizer_workflow_data(
            worker_request("t1", "m", "/no/such/old/source", None, true),
            Arc::clone(&app_context),
        ),
    );
    assert_eq!(
        LoadTokenizerStep
            .execute(&mut ctx2)
            .await
            .expect("retry succeeds with replacement local source"),
        StepResult::Success
    );

    let entry = app_context
        .tokenizer_registry
        .get_by_name("m")
        .expect("replacement tokenizer published");
    assert_eq!(entry.id, "t1");
    assert_eq!(entry.source, new_source);
    assert_eq!(entry.tokenizer.token_to_id("new_local_tok"), Some(0));
    assert!(
        app_context
            .multimodal_config_registry
            .get(&entry.id)
            .is_none(),
        "cancelled bundle fetch must not leave its multimodal config attached to a retried load"
    );
}

fn worker_without_source(url: &str, model: &str) -> Arc<dyn Worker> {
    Arc::new(
        BasicWorkerBuilder::new(url)
            .worker_type(WorkerType::Regular)
            .connection_mode(ConnectionMode::Grpc)
            .runtime_type(RuntimeType::TokenSpeed)
            .model(ModelCard::new(model))
            .health_config(no_health_check())
            .status(WorkerStatus::Ready)
            .build(),
    )
}

#[tokio::test]
async fn failed_post_publish_revalidation_rolls_back_and_retry_loads_replacement() {
    let old_dir = tokenizer_dir_with_token("old_stale_tok");
    let new_dir = tokenizer_dir_with_token("new_valid_tok");
    let new_source = new_dir.path().to_str().unwrap().to_string();

    let old_bundle = Arc::new(bundle_of([
        (
            "tokenizer.json",
            std::fs::read_to_string(old_dir.path().join("tokenizer.json")).unwrap(),
        ),
        (
            "config.json",
            r#"{"model_type": "stale_post_pub"}"#.to_string(),
        ),
    ]));
    let calls = Arc::new(AtomicUsize::new(0));
    let (addr, server) = spawn_tokenizer_engine(Arc::clone(&calls), Some(old_bundle), None).await;
    let url = format!("grpc://{addr}");

    let workers = WorkerRegistry::new();
    let worker_id = workers
        .register(worker_with_source(&url, "m", "/no/such/old/source", None))
        .expect("register worker");
    let app_context = app_context(workers);

    let ctx_ref = Arc::clone(&app_context);
    let url_ref = url.clone();
    let new_source_ref = new_source.clone();
    let before_current_worker: PhaseHook = Arc::new(move |_url, _tpl| {
        let ctx = Arc::clone(&ctx_ref);
        let worker_id = worker_id.clone();
        let url = url_ref.clone();
        let new_source = new_source_ref.clone();
        Box::pin(async move {
            if ctx.tokenizer_registry.contains("m") {
                assert!(ctx
                    .worker_registry
                    .replace(&worker_id, worker_with_source(&url, "m", &new_source, None)));
            }
        })
    });
    let hooks = TestStepHooks {
        before_current_worker: Some(before_current_worker),
        ..Default::default()
    };

    let mut ctx = WorkflowContext::new(
        WorkflowInstanceId::new(),
        create_tokenizer_workflow_data(
            worker_request("t1", "m", "/no/such/old/source", None, true),
            Arc::clone(&app_context),
        ),
    );
    let err = execute_load_step(&mut ctx, hooks)
        .await
        .expect_err("exhausted post-publish snapshot retries must fail the attempt");
    server.abort();
    assert!(
        err.to_string().contains("kept changing while snapshotting"),
        "unexpected error: {err}"
    );
    assert!(
        app_context.tokenizer_registry.get_by_name("m").is_none(),
        "failed post-publish revalidation must roll back the unvalidated tokenizer entry"
    );
    assert!(
        app_context.multimodal_config_registry.get("t1").is_none(),
        "failed post-publish revalidation must remove the rolled-back multimodal config"
    );
    assert!(
        !app_context.worker_loaded_tokenizers.contains("t1"),
        "failed post-publish revalidation must remove the rolled-back ownership record"
    );
    assert_ne!(
        ctx.data.config.id, "t1",
        "rolled-back published ID must be rotated before retry"
    );

    assert_eq!(
        LoadTokenizerStep
            .execute(&mut ctx)
            .await
            .expect("retry publishes replacement tokenizer"),
        StepResult::Success
    );
    let entry = app_context
        .tokenizer_registry
        .get_by_name("m")
        .expect("replacement tokenizer published on retry");
    assert_ne!(entry.id, "t1");
    assert_eq!(entry.source, new_source);
    assert_eq!(entry.tokenizer.token_to_id("new_valid_tok"), Some(0));
    assert_eq!(entry.tokenizer.token_to_id("old_stale_tok"), None);
    assert!(app_context
        .multimodal_config_registry
        .get(&entry.id)
        .is_none());
}

#[tokio::test]
async fn cancelled_post_publish_revalidation_rolls_back_and_retry_loads_replacement() {
    let old_dir = tokenizer_dir_with_token("old_cancel_tok");
    let new_dir = tokenizer_dir_with_token("new_cancel_tok");
    let new_source = new_dir.path().to_str().unwrap().to_string();

    let old_bundle = Arc::new(bundle_of([
        (
            "tokenizer.json",
            std::fs::read_to_string(old_dir.path().join("tokenizer.json")).unwrap(),
        ),
        (
            "config.json",
            r#"{"model_type": "stale_cancel"}"#.to_string(),
        ),
    ]));
    let calls = Arc::new(AtomicUsize::new(0));
    let (addr, server) = spawn_tokenizer_engine(Arc::clone(&calls), Some(old_bundle), None).await;
    let url = format!("grpc://{addr}");

    let workers = WorkerRegistry::new();
    let worker_id = workers
        .register(worker_with_source(&url, "m", "/no/such/old/source", None))
        .expect("register worker");
    let app_context = app_context(workers);

    let (paused_tx, paused_rx) = oneshot::channel();
    let paused_slot = Arc::new(Mutex::new(Some(paused_tx)));
    let ctx_ref = Arc::clone(&app_context);
    let before_current_worker: PhaseHook = Arc::new(move |_url, _tpl| {
        let ctx = Arc::clone(&ctx_ref);
        let paused_slot = Arc::clone(&paused_slot);
        Box::pin(async move {
            if ctx.tokenizer_registry.contains("m") {
                if let Some(tx) = paused_slot.lock().await.take() {
                    let _ = tx.send(());
                    std::future::pending::<()>().await;
                }
            }
        })
    });
    let hooks = TestStepHooks {
        before_current_worker: Some(before_current_worker),
        ..Default::default()
    };

    let mut ctx = WorkflowContext::new(
        WorkflowInstanceId::new(),
        create_tokenizer_workflow_data(
            worker_request("t1", "m", "/no/such/old/source", None, true),
            Arc::clone(&app_context),
        ),
    );
    {
        let attempt = execute_load_step(&mut ctx, hooks);
        tokio::pin!(attempt);
        tokio::select! {
            res = &mut attempt => panic!("attempt should pause during post-publish revalidation, got {res:?}"),
            _ = paused_rx => {}
        }
    }
    server.abort();

    assert!(
        app_context.tokenizer_registry.get_by_name("m").is_none(),
        "cancelling during post-publish revalidation must roll back the unvalidated tokenizer entry"
    );
    assert!(
        app_context.multimodal_config_registry.get("t1").is_none(),
        "cancelling during post-publish revalidation must remove the multimodal config"
    );
    assert!(
        !app_context.worker_loaded_tokenizers.contains("t1"),
        "cancelling during post-publish revalidation must remove the ownership record"
    );
    assert_ne!(ctx.data.config.id, "t1");

    assert!(app_context
        .worker_registry
        .replace(&worker_id, worker_with_source(&url, "m", &new_source, None)));

    assert_eq!(
        LoadTokenizerStep
            .execute(&mut ctx)
            .await
            .expect("retry publishes replacement tokenizer"),
        StepResult::Success
    );
    let entry = app_context
        .tokenizer_registry
        .get_by_name("m")
        .expect("replacement tokenizer published on retry");
    assert_ne!(entry.id, "t1");
    assert_eq!(entry.source, new_source);
    assert_eq!(entry.tokenizer.token_to_id("new_cancel_tok"), Some(0));
    assert_eq!(entry.tokenizer.token_to_id("old_cancel_tok"), None);
    assert!(app_context
        .multimodal_config_registry
        .get(&entry.id)
        .is_none());
}

#[tokio::test]
async fn losing_rollback_removal_race_preserves_missing_source_failure() {
    let old_dir = tokenizer_dir_with_token("old_tok");
    let old_source = old_dir.path().to_str().unwrap().to_string();

    let workers = WorkerRegistry::new();
    let w1 = workers
        .register(worker_with_source(
            "grpc://w1:30000",
            "m",
            &old_source,
            None,
        ))
        .expect("register first worker");
    let app_context = app_context(workers);
    app_context.tokenizer_load_failures.load_started("m");

    let raced = Arc::new(AtomicBool::new(false));
    let raced_ref = Arc::clone(&raced);
    let ctx_ref = Arc::clone(&app_context);
    let before_current_worker: PhaseHook = Arc::new(move |_url, _tpl| {
        let ctx = Arc::clone(&ctx_ref);
        let raced = Arc::clone(&raced_ref);
        let w1 = w1.clone();
        Box::pin(async move {
            if ctx.tokenizer_registry.contains("m") && !raced.swap(true, Ordering::SeqCst) {
                assert!(ctx.worker_registry.remove(&w1).is_some());
                ReleaseTokenizerStep::release_if_unserved(&ctx, "m");
                assert!(
                    ctx.tokenizer_registry.contains("m"),
                    "release must leave provisional entries alone"
                );
                assert!(
                    ctx.tokenizer_registry.remove_by_id("t1").is_some(),
                    "operator removal won the removal race before rollback"
                );
                assert!(!ctx.tokenizer_registry.contains("m"));
                ctx.worker_registry
                    .register(worker_without_source("grpc://w2:30000", "m"))
                    .expect("register source-less worker");
                assert!(
                    !ctx.tokenizer_load_failures
                        .record("m", TokenizerLoadFailure::NoSource),
                    "NoSource is suppressed while the load is still in flight"
                );
            }
        })
    });
    let hooks = TestStepHooks {
        before_current_worker: Some(before_current_worker),
        ..Default::default()
    };

    let mut ctx = WorkflowContext::new(
        WorkflowInstanceId::new(),
        create_tokenizer_workflow_data(
            worker_request("t1", "m", &old_source, None, true),
            Arc::clone(&app_context),
        ),
    );
    let err = execute_load_step(&mut ctx, hooks)
        .await
        .expect_err("losing rollback removal race with a live source-less worker must fail");
    assert!(raced.load(Ordering::SeqCst));
    assert!(
        err.to_string().contains("supplies a tokenizer source"),
        "unexpected error: {err}"
    );
    note_tokenizer_load_outcome(
        &app_context.tokenizer_load_failures,
        &app_context.tokenizer_registry,
        &app_context.worker_registry,
        "m",
        &Err(err.to_string()),
    );
    assert!(
        matches!(
            app_context.tokenizer_load_failures.get("m"),
            Some(TokenizerLoadFailure::Failed(_))
        ),
        "terminal failure must be recorded instead of leaving clients on tokenizer_not_ready"
    );
    assert!(app_context.tokenizer_registry.get_by_name("m").is_none());
}

#[tokio::test]
async fn losing_rollback_removal_race_after_empty_snapshot_preserves_missing_source_failure() {
    let old_dir = tokenizer_dir_with_token("old_tok");
    let old_source = old_dir.path().to_str().unwrap().to_string();

    let workers = WorkerRegistry::new();
    let w1 = workers
        .register(worker_with_source(
            "grpc://w1:30000",
            "m",
            &old_source,
            None,
        ))
        .expect("register first worker");
    let app_context = app_context(workers);
    app_context.tokenizer_load_failures.load_started("m");

    let removed_w1 = Arc::new(AtomicBool::new(false));
    let removed_w1_ref = Arc::clone(&removed_w1);
    let ctx_for_remove = Arc::clone(&app_context);
    let before_current_worker: PhaseHook = Arc::new(move |_url, _tpl| {
        let ctx = Arc::clone(&ctx_for_remove);
        let flag = Arc::clone(&removed_w1_ref);
        let w1 = w1.clone();
        Box::pin(async move {
            if ctx.tokenizer_registry.contains("m") && !flag.swap(true, Ordering::SeqCst) {
                assert!(ctx.worker_registry.remove(&w1).is_some());
            }
        })
    });

    let released_and_arrived = Arc::new(AtomicBool::new(false));
    let released_ref = Arc::clone(&released_and_arrived);
    let ctx_for_release = Arc::clone(&app_context);
    let before_rollback_remove: PhaseHook = Arc::new(move |_src, _tpl| {
        let ctx = Arc::clone(&ctx_for_release);
        let flag = Arc::clone(&released_ref);
        Box::pin(async move {
            if !flag.swap(true, Ordering::SeqCst) {
                ReleaseTokenizerStep::release_if_unserved(&ctx, "m");
                assert!(
                    ctx.tokenizer_registry.contains("m"),
                    "release must leave provisional entries alone"
                );
                assert!(ctx.tokenizer_registry.remove_by_id("t1").is_some());
                assert!(!ctx.tokenizer_registry.contains("m"));
                ctx.worker_registry
                    .register(worker_without_source("grpc://w2:30000", "m"))
                    .expect("register source-less worker");
                assert!(!ctx
                    .tokenizer_load_failures
                    .record("m", TokenizerLoadFailure::NoSource));
            }
        })
    });

    let hooks = TestStepHooks {
        before_current_worker: Some(before_current_worker),
        before_rollback_remove: Some(before_rollback_remove),
        ..Default::default()
    };
    let mut ctx = WorkflowContext::new(
        WorkflowInstanceId::new(),
        create_tokenizer_workflow_data(
            worker_request("t1", "m", &old_source, None, true),
            Arc::clone(&app_context),
        ),
    );
    let err = execute_load_step(&mut ctx, hooks)
        .await
        .expect_err("source-less worker arriving before lost rollback removal must still fail");
    assert!(removed_w1.load(Ordering::SeqCst));
    assert!(released_and_arrived.load(Ordering::SeqCst));
    assert!(
        err.to_string().contains("supplies a tokenizer source"),
        "unexpected error: {err}"
    );
}

#[tokio::test]
async fn losing_rollback_removal_race_succeeds_when_another_tokenizer_replaced_it() {
    let old_dir = tokenizer_dir_with_token("old_tok");
    let op_dir = tokenizer_dir_with_token("op_tok");
    let old_source = old_dir.path().to_str().unwrap().to_string();
    let op_source = op_dir.path().to_str().unwrap().to_string();
    let op_tok = factory::create_tokenizer_with_chat_template_blocking(&op_source, None).unwrap();

    let workers = WorkerRegistry::new();
    let w1 = workers
        .register(worker_with_source(
            "grpc://w1:30000",
            "m",
            &old_source,
            None,
        ))
        .expect("register first worker");
    let app_context = app_context(workers);

    let raced = Arc::new(AtomicBool::new(false));
    let raced_ref = Arc::clone(&raced);
    let ctx_ref = Arc::clone(&app_context);
    let op_source_ref = op_source.clone();
    let before_current_worker: PhaseHook = Arc::new(move |_url, _tpl| {
        let ctx = Arc::clone(&ctx_ref);
        let raced = Arc::clone(&raced_ref);
        let w1 = w1.clone();
        let op_source = op_source_ref.clone();
        let op_tok = Arc::clone(&op_tok);
        Box::pin(async move {
            if ctx.tokenizer_registry.contains("m") && !raced.swap(true, Ordering::SeqCst) {
                assert!(ctx.worker_registry.remove(&w1).is_some());
                ReleaseTokenizerStep::release_if_unserved(&ctx, "m");
                assert!(
                    ctx.tokenizer_registry.contains("m"),
                    "release must leave provisional entries alone"
                );
                assert!(ctx.tokenizer_registry.remove_by_id("t1").is_some());
                ctx.worker_registry
                    .register(worker_without_source("grpc://w2:30000", "m"))
                    .expect("register source-less worker");
                assert!(matches!(
                    ctx.tokenizer_registry
                        .load("op-1", "m", &op_source, || async { Ok(op_tok) })
                        .await
                        .expect("register operator tokenizer"),
                    LoadOutcome::Loaded { .. }
                ));
            }
        })
    });
    let hooks = TestStepHooks {
        before_current_worker: Some(before_current_worker),
        ..Default::default()
    };

    let mut ctx = WorkflowContext::new(
        WorkflowInstanceId::new(),
        create_tokenizer_workflow_data(
            worker_request("t1", "m", &old_source, None, true),
            Arc::clone(&app_context),
        ),
    );
    assert_eq!(
        execute_load_step(&mut ctx, hooks)
            .await
            .expect("replacement tokenizer already installed must succeed"),
        StepResult::Success
    );
    let entry = app_context
        .tokenizer_registry
        .get_by_name("m")
        .expect("operator tokenizer stays registered");
    assert_eq!(entry.id, "op-1");
    assert_eq!(entry.tokenizer.token_to_id("op_tok"), Some(0));
}

#[tokio::test]
async fn retry_after_post_rollback_snapshot_failure_uses_fresh_id() {
    let old_dir = tokenizer_dir_with_token("old_tok");
    let new_dir = tokenizer_dir_with_token("new_tok");
    let old_source = old_dir.path().to_str().unwrap().to_string();
    let new_source = new_dir.path().to_str().unwrap().to_string();

    let workers = WorkerRegistry::new();
    let worker_id = workers
        .register(worker_with_source(
            "grpc://w1:30000",
            "m",
            &old_source,
            None,
        ))
        .expect("register worker");
    let app_context = app_context(workers);

    let replaced_once = Arc::new(AtomicBool::new(false));
    let rollback_started = Arc::new(AtomicBool::new(false));

    let replaced_ref = Arc::clone(&replaced_once);
    let rollback_ref = Arc::clone(&rollback_started);
    let ctx_ref = Arc::clone(&app_context);
    let new_source_ref = new_source.clone();
    let before_current_worker: PhaseHook = Arc::new(move |_url, _tpl| {
        let ctx = Arc::clone(&ctx_ref);
        let replaced = Arc::clone(&replaced_ref);
        let rollback_started = Arc::clone(&rollback_ref);
        let worker_id = worker_id.clone();
        let new_source = new_source_ref.clone();
        Box::pin(async move {
            if rollback_started.load(Ordering::SeqCst)
                || (ctx.tokenizer_registry.contains("m") && !replaced.swap(true, Ordering::SeqCst))
            {
                assert!(ctx.worker_registry.replace(
                    &worker_id,
                    worker_with_source("grpc://w1:30000", "m", &new_source, None),
                ));
            }
        })
    });

    let rollback_flag = Arc::clone(&rollback_started);
    let ctx_for_rollback = Arc::clone(&app_context);
    let before_rollback_remove: PhaseHook = Arc::new(move |_src, _tpl| {
        let ctx = Arc::clone(&ctx_for_rollback);
        let flag = Arc::clone(&rollback_flag);
        Box::pin(async move {
            let published = ctx
                .tokenizer_registry
                .get_by_name("m")
                .expect("entry t1 was briefly published before rollback");
            assert_eq!(published.id, "t1");
            flag.store(true, Ordering::SeqCst);
        })
    });

    let hooks = TestStepHooks {
        before_current_worker: Some(before_current_worker),
        before_rollback_remove: Some(before_rollback_remove),
        ..Default::default()
    };

    let mut ctx = WorkflowContext::new(
        WorkflowInstanceId::new(),
        create_tokenizer_workflow_data(
            worker_request("t1", "m", &old_source, None, true),
            Arc::clone(&app_context),
        ),
    );
    let err = execute_load_step(&mut ctx, hooks)
        .await
        .expect_err("post-rollback snapshot churn must fail attempt 1");
    assert!(
        err.to_string().contains("kept changing while snapshotting"),
        "unexpected error: {err}"
    );
    assert!(app_context.tokenizer_registry.get_by_name("m").is_none());
    assert_ne!(
        ctx.data.config.id, "t1",
        "context must persist a fresh tokenizer ID immediately after rollback"
    );

    assert_eq!(
        LoadTokenizerStep
            .execute(&mut ctx)
            .await
            .expect("retry publishes replacement under fresh ID"),
        StepResult::Success
    );
    let entry = app_context
        .tokenizer_registry
        .get_by_name("m")
        .expect("replacement tokenizer published");
    assert_ne!(
        entry.id, "t1",
        "retry must not reuse the rolled-back tokenizer UUID"
    );
    assert_eq!(entry.source, new_source);
    assert_eq!(entry.tokenizer.token_to_id("new_tok"), Some(0));
    assert!(
        app_context.tokenizer_registry.remove_by_id("t1").is_none(),
        "delayed DELETE for the rolled-back UUID must not remove the replacement"
    );
    assert!(app_context.tokenizer_registry.get_by_name("m").is_some());
}

#[tokio::test]
async fn retry_after_post_rollback_snapshot_cancellation_uses_fresh_id() {
    let old_dir = tokenizer_dir_with_token("old_tok");
    let new_dir = tokenizer_dir_with_token("new_tok");
    let old_source = old_dir.path().to_str().unwrap().to_string();
    let new_source = new_dir.path().to_str().unwrap().to_string();

    let workers = WorkerRegistry::new();
    let worker_id = workers
        .register(worker_with_source(
            "grpc://w1:30000",
            "m",
            &old_source,
            None,
        ))
        .expect("register worker");
    let app_context = app_context(workers);

    let replaced_once = Arc::new(AtomicBool::new(false));
    let rollback_started = Arc::new(AtomicBool::new(false));
    let (paused_tx, paused_rx) = oneshot::channel();
    let paused_slot = Arc::new(Mutex::new(Some(paused_tx)));

    let replaced_ref = Arc::clone(&replaced_once);
    let rollback_ref = Arc::clone(&rollback_started);
    let ctx_ref = Arc::clone(&app_context);
    let new_source_ref = new_source.clone();
    let before_current_worker: PhaseHook = Arc::new(move |_url, _tpl| {
        let ctx = Arc::clone(&ctx_ref);
        let replaced = Arc::clone(&replaced_ref);
        let rollback_started = Arc::clone(&rollback_ref);
        let paused_slot = Arc::clone(&paused_slot);
        let worker_id = worker_id.clone();
        let new_source = new_source_ref.clone();
        Box::pin(async move {
            if rollback_started.load(Ordering::SeqCst) {
                if let Some(tx) = paused_slot.lock().await.take() {
                    let _ = tx.send(());
                    std::future::pending::<()>().await;
                }
            } else if ctx.tokenizer_registry.contains("m") && !replaced.swap(true, Ordering::SeqCst)
            {
                assert!(ctx.worker_registry.replace(
                    &worker_id,
                    worker_with_source("grpc://w1:30000", "m", &new_source, None),
                ));
            }
        })
    });

    let rollback_flag = Arc::clone(&rollback_started);
    let before_rollback_remove: PhaseHook = Arc::new(move |_src, _tpl| {
        let flag = Arc::clone(&rollback_flag);
        Box::pin(async move {
            flag.store(true, Ordering::SeqCst);
        })
    });

    let hooks = TestStepHooks {
        before_current_worker: Some(before_current_worker),
        before_rollback_remove: Some(before_rollback_remove),
        ..Default::default()
    };

    let mut ctx = WorkflowContext::new(
        WorkflowInstanceId::new(),
        create_tokenizer_workflow_data(
            worker_request("t1", "m", &old_source, None, true),
            Arc::clone(&app_context),
        ),
    );
    {
        let attempt = execute_load_step(&mut ctx, hooks);
        tokio::pin!(attempt);
        tokio::select! {
            res = &mut attempt => panic!("attempt should pause during post-rollback snapshot, got {res:?}"),
            _ = paused_rx => {}
        }
    }

    assert!(app_context.tokenizer_registry.get_by_name("m").is_none());
    assert_ne!(
        ctx.data.config.id, "t1",
        "context must persist a fresh tokenizer ID before post-rollback snapshot awaits"
    );

    assert_eq!(
        LoadTokenizerStep
            .execute(&mut ctx)
            .await
            .expect("retry publishes replacement under fresh ID"),
        StepResult::Success
    );
    let entry = app_context
        .tokenizer_registry
        .get_by_name("m")
        .expect("replacement tokenizer published");
    assert_ne!(entry.id, "t1");
    assert_eq!(entry.source, new_source);
    assert_eq!(entry.tokenizer.token_to_id("new_tok"), Some(0));
    assert!(
        app_context.tokenizer_registry.remove_by_id("t1").is_none(),
        "delayed DELETE for the rolled-back UUID must not remove the replacement"
    );
    assert!(app_context.tokenizer_registry.get_by_name("m").is_some());
}

#[tokio::test]
async fn concurrent_worker_load_waits_for_provisional_validation_and_preserves_failure_after_timeout(
) {
    let old_dir = tokenizer_dir_with_token("old_tok");
    let old_source = old_dir.path().to_str().unwrap().to_string();

    let workers = WorkerRegistry::new();
    let worker_id = workers
        .register(worker_with_source(
            "grpc://w1:30000",
            "m",
            &old_source,
            None,
        ))
        .expect("register worker");
    let app_context = app_context(workers);
    app_context.tokenizer_load_failures.load_started("m");
    app_context.tokenizer_load_failures.load_started("m");

    let (paused_tx, paused_rx) = oneshot::channel();
    let paused_slot = Arc::new(Mutex::new(Some(paused_tx)));
    let ctx_ref = Arc::clone(&app_context);
    let before_current_worker: PhaseHook = Arc::new(move |_url, _tpl| {
        let ctx = Arc::clone(&ctx_ref);
        let paused_slot = Arc::clone(&paused_slot);
        Box::pin(async move {
            if ctx.tokenizer_registry.contains("m") {
                if let Some(tx) = paused_slot.lock().await.take() {
                    let _ = tx.send(());
                    std::future::pending::<()>().await;
                }
            }
        })
    });
    let hooks = TestStepHooks {
        before_current_worker: Some(before_current_worker),
        ..Default::default()
    };

    let mut ctx1 = WorkflowContext::new(
        WorkflowInstanceId::new(),
        create_tokenizer_workflow_data(
            worker_request("t1", "m", &old_source, None, true),
            Arc::clone(&app_context),
        ),
    );
    #[expect(clippy::disallowed_methods, reason = "test aborts the spawned task")]
    let attempt1 = tokio::spawn(async move { execute_load_step(&mut ctx1, hooks).await });

    paused_rx
        .await
        .expect("attempt 1 paused during post-publish validation");
    assert!(app_context.tokenizer_registry.contains("m"));

    assert!(app_context
        .worker_registry
        .replace(&worker_id, worker_without_source("grpc://w1:30000", "m")));

    let mut ctx2 = WorkflowContext::new(
        WorkflowInstanceId::new(),
        create_tokenizer_workflow_data(
            worker_request("t2", "m", &old_source, None, true),
            Arc::clone(&app_context),
        ),
    );
    let (dup_done_tx, mut dup_done_rx) = oneshot::channel();
    #[expect(clippy::disallowed_methods, reason = "test awaits the spawned task")]
    let dup = tokio::spawn(async move {
        let res = LoadTokenizerStep.execute(&mut ctx2).await;
        let _ = dup_done_tx.send(());
        res
    });

    for _ in 0..16 {
        tokio::task::yield_now().await;
    }
    assert!(
        dup_done_rx.try_recv().is_err(),
        "concurrent duplicate load must wait while provisional tokenizer is validating"
    );

    attempt1.abort();
    let _ = attempt1.await;
    note_tokenizer_load_outcome(
        &app_context.tokenizer_load_failures,
        &app_context.tokenizer_registry,
        &app_context.worker_registry,
        "m",
        &Err("step timed out".to_string()),
    );

    let dup_res = dup.await.expect("duplicate task finishes");
    let dup_outcome = dup_res
        .as_ref()
        .map(|_| "ok".to_string())
        .map_err(|e| e.to_string());
    note_tokenizer_load_outcome(
        &app_context.tokenizer_load_failures,
        &app_context.tokenizer_registry,
        &app_context.worker_registry,
        "m",
        &dup_outcome,
    );
    let err = dup_res.expect_err("duplicate load must recheck after rollback and fail");
    assert!(
        err.to_string().contains("supplies a tokenizer source"),
        "unexpected error: {err}"
    );
    assert!(app_context.tokenizer_registry.get_by_name("m").is_none());
    assert!(
        matches!(
            app_context.tokenizer_load_failures.get("m"),
            Some(TokenizerLoadFailure::Failed(_))
        ),
        "publisher timeout followed by duplicate recheck must preserve failure instead of leaving clients on tokenizer_not_ready"
    );
}

#[tokio::test]
async fn concurrent_worker_load_waits_for_provisional_rollback_and_loads_replacement() {
    let old_dir = tokenizer_dir_with_token("old_tok");
    let new_dir = tokenizer_dir_with_token("new_tok");
    let old_source = old_dir.path().to_str().unwrap().to_string();
    let new_source = new_dir.path().to_str().unwrap().to_string();

    let workers = WorkerRegistry::new();
    let worker_id = workers
        .register(worker_with_source(
            "grpc://w1:30000",
            "m",
            &old_source,
            None,
        ))
        .expect("register worker");
    let app_context = app_context(workers);

    let (paused_tx, paused_rx) = oneshot::channel();
    let paused_slot = Arc::new(Mutex::new(Some(paused_tx)));
    let ctx_ref = Arc::clone(&app_context);
    let before_current_worker: PhaseHook = Arc::new(move |_url, _tpl| {
        let ctx = Arc::clone(&ctx_ref);
        let paused_slot = Arc::clone(&paused_slot);
        Box::pin(async move {
            if ctx.tokenizer_registry.contains("m") {
                if let Some(tx) = paused_slot.lock().await.take() {
                    let _ = tx.send(());
                    std::future::pending::<()>().await;
                }
            }
        })
    });
    let hooks = TestStepHooks {
        before_current_worker: Some(before_current_worker),
        ..Default::default()
    };

    let mut ctx1 = WorkflowContext::new(
        WorkflowInstanceId::new(),
        create_tokenizer_workflow_data(
            worker_request("t1", "m", &old_source, None, true),
            Arc::clone(&app_context),
        ),
    );
    #[expect(clippy::disallowed_methods, reason = "test aborts the spawned task")]
    let attempt1 = tokio::spawn(async move { execute_load_step(&mut ctx1, hooks).await });

    paused_rx
        .await
        .expect("attempt 1 paused during post-publish validation");
    assert!(app_context.tokenizer_registry.contains("m"));

    assert!(app_context.worker_registry.replace(
        &worker_id,
        worker_with_source("grpc://w1:30000", "m", &new_source, None),
    ));

    let mut ctx2 = WorkflowContext::new(
        WorkflowInstanceId::new(),
        create_tokenizer_workflow_data(
            worker_request("t2", "m", &new_source, None, true),
            Arc::clone(&app_context),
        ),
    );
    let (dup_done_tx, mut dup_done_rx) = oneshot::channel();
    #[expect(clippy::disallowed_methods, reason = "test awaits the spawned task")]
    let dup = tokio::spawn(async move {
        let res = LoadTokenizerStep.execute(&mut ctx2).await;
        let _ = dup_done_tx.send(());
        res
    });

    for _ in 0..16 {
        tokio::task::yield_now().await;
    }
    assert!(
        dup_done_rx.try_recv().is_err(),
        "concurrent duplicate load must wait while provisional tokenizer is validating"
    );

    attempt1.abort();
    let _ = attempt1.await;

    assert_eq!(
        dup.await
            .expect("duplicate task finishes")
            .expect("duplicate load publishes replacement after rollback"),
        StepResult::Success
    );
    let entry = app_context
        .tokenizer_registry
        .get_by_name("m")
        .expect("duplicate load must repeat lookup and publish replacement after rollback");
    assert_eq!(entry.id, "t2");
    assert_eq!(entry.source, new_source);
    assert_eq!(entry.tokenizer.token_to_id("new_tok"), Some(0));
    assert_eq!(entry.tokenizer.token_to_id("old_tok"), None);
}

#[tokio::test]
async fn load_gate_cleans_up_entries_after_release_and_cancellation() {
    let failures = TokenizerLoadFailures::new();
    let g1 = failures.lock_name("m").await;
    assert_eq!(failures.load_gates.len(), 1);
    {
        let waiter = failures.lock_name("m");
        tokio::pin!(waiter);
        tokio::select! {
            biased;
            _ = &mut waiter => panic!("second caller must wait while gate is held"),
            () = tokio::task::yield_now() => {}
        }
    }
    assert_eq!(failures.load_gates.len(), 1);
    drop(g1);
    assert!(failures.load_gates.is_empty());
}

struct RetryTestEvents {
    retrying: mpsc::UnboundedSender<u32>,
    terminal: mpsc::UnboundedSender<()>,
}

#[async_trait]
impl wfaas::EventSubscriber for RetryTestEvents {
    async fn on_event(&self, event: &wfaas::WorkflowEvent) {
        match event {
            wfaas::WorkflowEvent::StepRetrying { attempt, .. } => {
                let _ = self.retrying.send(*attempt);
            }
            wfaas::WorkflowEvent::WorkflowCompleted { .. }
            | wfaas::WorkflowEvent::WorkflowFailed { .. }
            | wfaas::WorkflowEvent::WorkflowCancelled { .. } => {
                let _ = self.terminal.send(());
            }
            _ => {}
        }
    }
}

async fn run_retry_rotation_scenario(
    worker_specs: &[(WorkerStatus, bool)],
    healthy_index: usize,
) -> (
    wfaas::WorkflowState<TokenizerWorkflowData>,
    Arc<AppContext>,
    Vec<usize>,
) {
    let dir = test_support::tokenizer_dir();
    let bundle = Arc::new(bundle_of([(
        "tokenizer.json",
        std::fs::read_to_string(dir.path().join("tokenizer.json")).unwrap(),
    )]));
    let calls = Arc::new(AtomicUsize::new(0));
    let (asked_tx, mut asked_rx) = mpsc::unbounded_channel();
    let (stalled_tx, _stalled_rx) = mpsc::unbounded_channel();
    let workers = WorkerRegistry::new();
    let mut servers = Vec::new();
    for (idx, &(status, stalled)) in worker_specs.iter().enumerate() {
        let (addr, server) = serve(CountingTokenizerEngine {
            calls: Arc::clone(&calls),
            bundles: Arc::new(Mutex::new(
                (!stalled)
                    .then(|| Arc::clone(&bundle))
                    .into_iter()
                    .collect(),
            )),
            expected_api_key: None,
            never_answers: stalled.then(|| stalled_tx.clone()),
            pause: None,
            recorded_id: Some((idx, asked_tx.clone())),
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
    let step_timeout = bound * 3 - Duration::from_secs(5);
    let backoff = Duration::from_secs(10);
    let engine: wfaas::WorkflowEngine<TokenizerWorkflowData> = wfaas::WorkflowEngine::new();
    let (retrying_tx, mut retrying_rx) = mpsc::unbounded_channel();
    let (terminal_tx, mut terminal_rx) = mpsc::unbounded_channel();
    engine
        .event_bus()
        .subscribe(Arc::new(RetryTestEvents {
            retrying: retrying_tx,
            terminal: terminal_tx,
        }))
        .await;
    let workflow = WorkflowDefinition::new("tokenizer_retry_test", "Tokenizer Retry Test")
        .add_step(
            StepDefinition::new(
                "load_tokenizer",
                "Load Tokenizer",
                Arc::new(LoadTokenizerStep),
            )
            .with_retry(RetryPolicy {
                max_attempts: 3,
                backoff: BackoffStrategy::Fixed(backoff),
            })
            .with_timeout(step_timeout)
            .with_failure_action(FailureAction::FailWorkflow),
        );
    engine.register_workflow(workflow).unwrap();

    let req = request("m", std::path::Path::new("/no/such/tokenizer"));
    let instance_id = engine
        .start_workflow(
            wfaas::WorkflowId::new("tokenizer_retry_test"),
            create_tokenizer_workflow_data(req, Arc::clone(&app_context)),
        )
        .await
        .unwrap();

    let mut asked_order = Vec::new();
    loop {
        tokio::select! {
            biased;
            Some(()) = terminal_rx.recv() => break,
            Some(_next_attempt) = retrying_rx.recv() => {
                tokio::time::pause();
                tokio::time::advance(backoff).await;
                tokio::time::resume();
            }
            Some(idx) = asked_rx.recv() => {
                asked_order.push(idx);
                if idx != healthy_index {
                    tokio::time::pause();
                    tokio::time::advance(bound + Duration::from_millis(50)).await;
                    tokio::time::resume();
                }
            }
            () = tokio::time::sleep(Duration::from_secs(5)) => {
                panic!("workflow stalled after asking workers {asked_order:?}");
            }
        }
    }
    while let Ok(idx) = asked_rx.try_recv() {
        asked_order.push(idx);
    }

    let state = engine.get_status(instance_id).await.unwrap();
    for server in servers {
        server.abort();
    }
    (state, app_context, asked_order)
}

#[tokio::test]
async fn retry_attempts_rotate_past_stalled_workers_to_reach_healthy_worker() {
    use WorkerStatus::Ready;

    let mut specs = vec![(Ready, true); 9];
    specs.push((Ready, false));
    let (state, app_context, asked_order) = run_retry_rotation_scenario(&specs, 9).await;

    assert_eq!(
        state.status,
        wfaas::WorkflowStatus::Completed,
        "expected retry rotation to reach worker 9, asked: {asked_order:?}"
    );
    assert_eq!(asked_order, vec![0, 1, 2, 4, 5, 6, 7, 8, 9]);
    let tokenizer = app_context
        .tokenizer_registry
        .get("m")
        .expect("tokenizer registered after retry rotation");
    assert_eq!(tokenizer.token_to_id("hello"), Some(0));
}

#[tokio::test]
async fn retry_attempts_keep_ready_workers_ahead_of_pending_workers_end_to_end() {
    use WorkerStatus::{Pending, Ready};

    let specs = vec![
        (Ready, true),
        (Ready, true),
        (Pending, true),
        (Pending, false),
    ];
    let (state, app_context, asked_order) = run_retry_rotation_scenario(&specs, 3).await;

    assert_eq!(
        state.status,
        wfaas::WorkflowStatus::Completed,
        "expected retry rotation to reach pending worker 3, asked: {asked_order:?}"
    );
    assert_eq!(asked_order, vec![0, 1, 2, 1, 0, 3]);
    let tokenizer = app_context
        .tokenizer_registry
        .get("m")
        .expect("tokenizer registered from rotated pending worker");
    assert_eq!(tokenizer.token_to_id("hello"), Some(0));
}

#[test]
fn tokenizer_workers_rotates_ready_and_pending_independently_preserving_priority() {
    use WorkerStatus::{Pending, Ready};

    let workers = WorkerRegistry::new();
    for rank in 0..4 {
        let status = if rank == 0 { Pending } else { Ready };
        let worker = BasicWorkerBuilder::new("grpc://ready-0:30000")
            .dp_config(rank, 4)
            .worker_type(WorkerType::Regular)
            .connection_mode(ConnectionMode::Grpc)
            .model(ModelCard::new("m"))
            .health_config(no_health_check())
            .status(status)
            .build();
        workers.register(Arc::new(worker)).unwrap();
    }
    for i in 1..10 {
        let worker = BasicWorkerBuilder::new(format!("grpc://ready-{i}:30000"))
            .worker_type(WorkerType::Regular)
            .connection_mode(ConnectionMode::Grpc)
            .model(ModelCard::new("m"))
            .health_config(no_health_check())
            .status(Ready)
            .build();
        workers.register(Arc::new(worker)).unwrap();
    }
    for i in 0..4 {
        let worker = BasicWorkerBuilder::new(format!("grpc://pending-{i}:30000"))
            .worker_type(WorkerType::Regular)
            .connection_mode(ConnectionMode::Grpc)
            .model(ModelCard::new("m"))
            .health_config(no_health_check())
            .status(Pending)
            .build();
        workers.register(Arc::new(worker)).unwrap();
    }

    let urls = |attempt| -> Vec<String> {
        let list = tokenizer_workers(&workers, "m", attempt);
        let ready_prefix = list.iter().take_while(|w| w.status() == Ready).count();
        assert_eq!(
            ready_prefix, 10,
            "ready workers precede pending on attempt {attempt}"
        );
        assert!(list[10..].iter().all(|w| w.status() == Pending));
        list.iter().map(|w| w.base_url().to_owned()).collect()
    };

    let expected_a1: Vec<String> = (0..10)
        .map(|i| format!("grpc://ready-{i}:30000"))
        .chain((0..4).map(|i| format!("grpc://pending-{i}:30000")))
        .collect();
    assert_eq!(urls(0), expected_a1);
    assert_eq!(urls(1), expected_a1);

    let expected_a2: Vec<String> = (4..10)
        .chain(0..4)
        .map(|i| format!("grpc://ready-{i}:30000"))
        .chain(
            [2, 3, 0, 1]
                .into_iter()
                .map(|i| format!("grpc://pending-{i}:30000")),
        )
        .collect();
    assert_eq!(urls(2), expected_a2);

    let expected_a3: Vec<String> = (7..10)
        .chain(0..7)
        .map(|i| format!("grpc://ready-{i}:30000"))
        .chain(
            [3, 0, 1, 2]
                .into_iter()
                .map(|i| format!("grpc://pending-{i}:30000")),
        )
        .collect();
    assert_eq!(urls(3), expected_a3);

    assert_eq!(worker_rotation_offset(0, 2, 3), 0);
    assert_eq!(worker_rotation_offset(1, 2, 3), 0);
    assert_eq!(worker_rotation_offset(2, 1, 3), 0);
    assert_eq!(worker_rotation_offset(2, 2, 3), 1);
    assert_eq!(worker_rotation_offset(2, 3, 3), 0);
    assert_eq!(worker_rotation_offset(10, u32::MAX, 3), 7);
}

fn register_ready_grpc_worker(
    workers: &WorkerRegistry,
    url: &str,
    model: &str,
) -> (WorkerId, Arc<dyn Worker>) {
    let worker: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new(url)
            .model(ModelCard::new(model))
            .connection_mode(ConnectionMode::Grpc)
            .health_config(no_health_check())
            .status(WorkerStatus::Ready)
            .build(),
    );
    let worker_id = workers
        .register(Arc::clone(&worker))
        .expect("register worker");
    (worker_id, worker)
}

#[tokio::test]
async fn delayed_success_after_delete_preserves_removed_marker() {
    let failures = TokenizerLoadFailures::new();
    let registry = TokenizerRegistry::new();
    let workers = WorkerRegistry::new();
    let (worker_id, worker) = register_ready_grpc_worker(&workers, "grpc://del:30000", "m");
    let recovery = PendingReadyRecovery {
        worker_id,
        worker: Arc::downgrade(&worker),
        candidate: ("/src/ready".to_owned(), None),
    };

    failures.load_started_job("m", "j-a", ("/src/a".to_owned(), None));
    failures.load_started_job("m", "j-b", ("/src/b".to_owned(), None));
    registry
        .load("j-b", "m", "mock", || async {
            factory::create_tokenizer_with_chat_template("mock", None).map_err(|e| e.to_string())
        })
        .await
        .expect("load mock tokenizer");

    assert!(registry.remove_by_id("j-b").is_some());
    note_tokenizer_removed(&failures, &workers, "m");
    assert!(!registry.contains("m"));

    failures.finish_successful_load(&registry, &workers, "m", Some("j-b"));
    assert_eq!(failures.in_flight_count("m"), 1);
    assert!(
        failures.blocks_reconcile("m", "/src/other", None),
        "delayed success of deleted entry must preserve removed_during_flight"
    );
    assert!(!failures.should_submit_ready_recovery(&registry, "m", recovery.clone()));

    let retry =
        failures.finish_failed_load(&registry, &workers, "m", Some("j-a"), "a failed", |_| true);
    assert!(
        retry.is_none(),
        "Ready event after DELETE must not trigger reload when A fails"
    );
    assert_eq!(failures.get("m"), Some(TokenizerLoadFailure::Removed));
    assert!(failures.blocks_auto_reload("m"));
    assert!(!failures.should_submit_ready_recovery(&registry, "m", recovery));

    failures.load_started_job("m", "j-c", ("/src/c".to_owned(), None));
    registry
        .load("j-c", "m", "mock", || async {
            factory::create_tokenizer_with_chat_template("mock", None).map_err(|e| e.to_string())
        })
        .await
        .expect("load mock tokenizer");
    assert!(registry.remove_by_id("j-c").is_some());
    note_tokenizer_removed(&failures, &workers, "m");
    failures.finish_successful_load(&registry, &workers, "m", Some("j-c"));
    assert_eq!(failures.in_flight_count("m"), 0);
    assert_eq!(
        failures.get("m"),
        Some(TokenizerLoadFailure::Removed),
        "single-job DELETE between publication and completion must record Removed"
    );

    failures.load_started_job("m", "j-d", ("/src/d".to_owned(), None));
    registry
        .load("j-d", "m", "mock", || async {
            factory::create_tokenizer_with_chat_template("mock", None).map_err(|e| e.to_string())
        })
        .await
        .expect("load mock tokenizer");
    failures.finish_successful_load(&registry, &workers, "m", Some("j-d"));
    assert_eq!(failures.in_flight_count("m"), 0);
    assert_eq!(failures.get("m"), None);
    assert!(!failures.blocks_auto_reload("m"));
}

#[test]
fn per_job_candidates_retire_on_completion_handoff_and_overlap() {
    let failures = TokenizerLoadFailures::new();
    let registry = TokenizerRegistry::new();
    let workers = WorkerRegistry::new();
    let (worker_id, worker) = register_ready_grpc_worker(&workers, "grpc://cand:30000", "m");

    failures.load_started_job("m", "j-a", ("/src/a".to_owned(), None));
    failures.load_started_job("m", "j-b", ("/src/b".to_owned(), None));
    assert!(failures.blocks_reconcile("m", "/src/a", None));
    assert!(failures.blocks_reconcile("m", "/src/b", None));
    assert_eq!(failures.active_candidate_count("m"), 2);

    assert!(failures
        .finish_failed_load(&registry, &workers, "m", Some("j-a"), "a failed", |_| false)
        .is_none());
    assert_eq!(failures.in_flight_count("m"), 1);
    assert!(
        !failures.blocks_reconcile("m", "/src/a", None),
        "failed job A candidate must retire immediately while B still runs"
    );
    assert!(failures.blocks_reconcile("m", "/src/b", None));
    assert_eq!(failures.active_candidate_count("m"), 1);

    failures.load_started_job("m", "j-b2", ("/src/b".to_owned(), None));
    assert!(failures
        .finish_failed_load(&registry, &workers, "m", Some("j-b"), "b failed", |_| false)
        .is_none());
    assert!(failures.blocks_reconcile("m", "/src/b", None));
    assert_eq!(failures.active_candidate_count("m"), 1);
    assert!(failures
        .finish_failed_load(&registry, &workers, "m", Some("j-b2"), "b2 failed", |_| {
            false
        })
        .is_none());
    assert_eq!(failures.in_flight_count("m"), 0);
    assert_eq!(failures.active_candidate_count("m"), 0);

    failures.load_started_job("m", "j-c", ("/src/c".to_owned(), None));
    assert!(!failures.should_submit_ready_recovery(
        &registry,
        "m",
        PendingReadyRecovery {
            worker_id,
            worker: Arc::downgrade(&worker),
            candidate: ("/src/r".to_owned(), None),
        },
    ));
    let (handoff_id, handoff_cand) = failures
        .finish_failed_load(&registry, &workers, "m", Some("j-c"), "c failed", |_| true)
        .expect("handoff to recovery candidate");
    assert_eq!(handoff_cand, ("/src/r".to_owned(), None));
    assert!(
        !failures.blocks_reconcile("m", "/src/c", None),
        "handoff must retire failing job's candidate"
    );
    assert!(failures.blocks_reconcile("m", "/src/r", None));
    assert_eq!(failures.active_candidate_count("m"), 1);
    failures.load_started_job("m", &handoff_id, handoff_cand);
    assert!(failures
        .finish_failed_load(
            &registry,
            &workers,
            "m",
            Some(&handoff_id),
            "r failed",
            |_| false,
        )
        .is_none());
    assert_eq!(failures.active_candidate_count("m"), 0);

    failures.load_started_job("m", "ov-0", ("/src/ov-0".to_owned(), None));
    for i in 1..=20 {
        failures.load_started_job("m", &format!("ov-{i}"), (format!("/src/ov-{i}"), None));
        let prev = format!("ov-{}", i - 1);
        assert!(failures
            .finish_failed_load(
                &registry,
                &workers,
                "m",
                Some(&prev),
                "overlap failed",
                |_| false,
            )
            .is_none());
        assert_eq!(
            failures.active_candidate_count("m"),
            1,
            "continuous overlap must not leak completed historical sources"
        );
        assert!(!failures.blocks_reconcile("m", &format!("/src/ov-{}", i - 1), None));
        assert!(failures.blocks_reconcile("m", &format!("/src/ov-{i}"), None));
    }
    assert!(failures
        .finish_failed_load(
            &registry,
            &workers,
            "m",
            Some("ov-20"),
            "last overlap failed",
            |_| false,
        )
        .is_none());
    assert_eq!(failures.in_flight_count("m"), 0);
    assert_eq!(failures.active_candidate_count("m"), 0);
}

#[tokio::test]
async fn flapping_worker_ready_events_do_not_starve_usable_recovery_candidate() {
    let failures = TokenizerLoadFailures::new();
    let registry = TokenizerRegistry::new();
    let workers = WorkerRegistry::new();
    let (id_a, worker_a) = register_ready_grpc_worker(&workers, "grpc://a:30000", "m");
    let (id_b, worker_b) = register_ready_grpc_worker(&workers, "grpc://b:30000", "m");
    let cand_a = (
        "/src/shared".to_owned(),
        Some("/tpl/valid.jinja".to_owned()),
    );
    let cand_b = (
        "/src/shared".to_owned(),
        Some("/tpl/broken.jinja".to_owned()),
    );
    let rec_a = PendingReadyRecovery {
        worker_id: id_a.clone(),
        worker: Arc::downgrade(&worker_a),
        candidate: cand_a.clone(),
    };
    let rec_b = PendingReadyRecovery {
        worker_id: id_b.clone(),
        worker: Arc::downgrade(&worker_b),
        candidate: cand_b.clone(),
    };
    let is_standing_ready = |r: &PendingReadyRecovery| {
        r.worker.upgrade().is_some_and(|w| {
            workers
                .get(&r.worker_id)
                .is_some_and(|s| Arc::ptr_eq(&s, &w) && s.status() == WorkerStatus::Ready)
        })
    };

    failures.load_started_job("m", "j0", cand_b.clone());
    assert!(!failures.should_submit_ready_recovery(&registry, "m", rec_a.clone()));
    assert!(!failures.should_submit_ready_recovery(&registry, "m", rec_b.clone()));
    let (h0, picked0) = failures
        .finish_failed_load(
            &registry,
            &workers,
            "m",
            Some("j0"),
            "j0 failed",
            is_standing_ready,
        )
        .expect("FIFO recovery must select A first");
    assert_eq!(
        picked0, cand_a,
        "FIFO recovery must select earlier Ready worker A before newer B"
    );
    failures.load_started_job("m", &h0, picked0);
    assert!(failures
        .finish_failed_load(&registry, &workers, "m", Some(&h0), "h0 failed", |_| false)
        .is_none());

    failures.load_started_job("m", "j1", cand_b.clone());
    assert!(!failures.should_submit_ready_recovery(&registry, "m", rec_b.clone()));
    assert!(!failures.should_submit_ready_recovery(&registry, "m", rec_a.clone()));
    let (h1, picked1) = failures
        .finish_failed_load(
            &registry,
            &workers,
            "m",
            Some("j1"),
            "j1 failed",
            is_standing_ready,
        )
        .expect("FIFO recovery selects B first");
    assert_eq!(picked1, cand_b);
    failures.load_started_job("m", &h1, picked1);

    assert!(!failures.should_submit_ready_recovery(&registry, "m", rec_b.clone()));
    let (h2, picked2) = failures
        .finish_failed_load(
            &registry,
            &workers,
            "m",
            Some(&h1),
            "h1 failed",
            is_standing_ready,
        )
        .expect("flapping worker B must not starve usable worker A");
    assert_eq!(
        picked2, cand_a,
        "flapping worker B returning to Ready during retry must queue behind A"
    );
    failures.load_started_job("m", &h2, picked2);
    registry
        .load(&h2, "m", "mock", || async {
            factory::create_tokenizer_with_chat_template("mock", None).map_err(|e| e.to_string())
        })
        .await
        .expect("load mock tokenizer");
    failures.finish_successful_load(&registry, &workers, "m", Some(&h2));
    assert_eq!(failures.in_flight_count("m"), 0);
    assert_eq!(failures.get("m"), None);

    assert!(registry.remove("m").is_some());
    failures.load_started_job("m", "j2", ("/src/init".to_owned(), None));
    assert!(!failures.should_submit_ready_recovery(&registry, "m", rec_a.clone()));
    assert!(!failures.should_submit_ready_recovery(&registry, "m", rec_b.clone()));
    workers.transition_status(&id_a, WorkerStatus::NotReady);
    let (h3, picked3) = failures
        .finish_failed_load(
            &registry,
            &workers,
            "m",
            Some("j2"),
            "j2 failed",
            is_standing_ready,
        )
        .expect("FIFO skips non-Ready A and selects standing Ready B");
    assert_eq!(picked3, cand_b);
    failures.load_started_job("m", &h3, picked3);
    workers.transition_status(&id_a, WorkerStatus::Ready);
    assert!(!failures.should_submit_ready_recovery(&registry, "m", rec_a));
    note_tokenizer_removed(&failures, &workers, "m");
    assert!(failures
        .finish_failed_load(
            &registry,
            &workers,
            "m",
            Some(&h3),
            "h3 failed",
            is_standing_ready,
        )
        .is_none());
    assert_eq!(failures.get("m"), Some(TokenizerLoadFailure::Removed));
}

fn removed_warning_count(warns: &LinesAtWarnOrAbove) -> usize {
    warns
        .lines()
        .iter()
        .filter(|(level, msg)| {
            *level == Level::WARN && msg.contains("Tokenizer removed for a served model")
        })
        .count()
}

#[tokio::test]
async fn delayed_success_after_delete_and_alias_replacement_does_not_retain_removed() {
    let failures = TokenizerLoadFailures::new();
    let registry = TokenizerRegistry::new();
    let workers = WorkerRegistry::new();
    let (id_d, _) = register_ready_grpc_worker(&workers, "grpc://d1:30000", "d");

    failures.load_started_job("d", "j-d", ("/src/d".to_owned(), None));
    registry
        .load("j-d", "d", "mock", || async {
            factory::create_tokenizer_with_chat_template("mock", None).map_err(|e| e.to_string())
        })
        .await
        .expect("load mock tokenizer");

    assert!(registry.remove_by_id("j-d").is_some());
    note_tokenizer_removed(&failures, &workers, "d");

    workers.remove(&id_d);
    let alias_peer: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("grpc://alias-peer:30000")
            .worker_type(WorkerType::Regular)
            .connection_mode(ConnectionMode::Grpc)
            .model(ModelCard::new("c").with_alias("d"))
            .health_config(no_health_check())
            .status(WorkerStatus::Ready)
            .build(),
    );
    workers.register(alias_peer).expect("register alias peer");
    assert_eq!(workers.resolve_model_alias("d").as_deref(), Some("c"));
    assert!(workers.contains_model("d"));
    assert!(!workers.contains_canonical_model("d"));

    let warns = LinesAtWarnOrAbove::default();
    let _sub = test_subscriber(warns.clone());
    failures.finish_successful_load(&registry, &workers, "d", Some("j-d"));
    assert_eq!(failures.in_flight_count("d"), 0);
    assert_eq!(
        failures.get("d"),
        None,
        "delayed success after replacing canonical d with alias d->c must not retain Removed"
    );
    assert!(!failures.blocks_auto_reload("d"));
    assert!(!failures.blocks_reconcile("d", "/src/d2", None));
    assert_eq!(removed_warning_count(&warns), 0);

    let (id_d2, worker_d2) = register_ready_grpc_worker(&workers, "grpc://d2:30000", "d");
    assert!(workers.contains_canonical_model("d"));
    assert!(!failures.blocks_reconcile("d", "/src/d2", None));
    assert!(failures.should_submit_ready_recovery(
        &registry,
        "d",
        PendingReadyRecovery {
            worker_id: id_d2.clone(),
            worker: Arc::downgrade(&worker_d2),
            candidate: ("/src/d2".to_owned(), None),
        },
    ));

    failures.load_started_job("d", "j-d-fail", ("/src/d2".to_owned(), None));
    note_tokenizer_removed(&failures, &workers, "d");
    workers.remove(&id_d2);
    let alias_peer2: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("grpc://alias-peer-2:30000")
            .worker_type(WorkerType::Regular)
            .connection_mode(ConnectionMode::Grpc)
            .model(ModelCard::new("c").with_alias("d"))
            .health_config(no_health_check())
            .status(WorkerStatus::Ready)
            .build(),
    );
    workers
        .register(alias_peer2)
        .expect("register second alias peer");
    assert_eq!(workers.resolve_model_alias("d").as_deref(), Some("c"));
    assert!(workers.contains_model("d"));
    assert!(!workers.contains_canonical_model("d"));
    assert!(failures
        .finish_failed_load(&registry, &workers, "d", Some("j-d-fail"), "boom", |_| {
            false
        })
        .is_none());
    assert_eq!(failures.get("d"), None);
    assert!(!failures.blocks_auto_reload("d"));
    assert_eq!(removed_warning_count(&warns), 0);

    note_tokenizer_removed(&failures, &workers, "d");
    assert_eq!(failures.get("d"), None);
    assert_eq!(removed_warning_count(&warns), 0);
}

#[tokio::test]
async fn removal_warning_emits_once_when_last_in_flight_completion_makes_removal_terminal() {
    let warns = LinesAtWarnOrAbove::default();
    let _sub = test_subscriber(warns.clone());
    let failures = TokenizerLoadFailures::new();
    let registry = TokenizerRegistry::new();
    let workers = WorkerRegistry::new();
    let (worker_id, worker) = register_ready_grpc_worker(&workers, "grpc://warn:30000", "m");

    failures.load_started_job("m", "j-1", ("/src/1".to_owned(), None));
    registry
        .load("j-1", "m", "mock", || async {
            factory::create_tokenizer_with_chat_template("mock", None).map_err(|e| e.to_string())
        })
        .await
        .expect("load mock tokenizer");
    assert!(registry.remove_by_id("j-1").is_some());
    note_tokenizer_removed(&failures, &workers, "m");
    assert_eq!(removed_warning_count(&warns), 0);

    failures.finish_successful_load(&registry, &workers, "m", Some("j-1"));
    assert_eq!(failures.get("m"), Some(TokenizerLoadFailure::Removed));
    assert_eq!(
        removed_warning_count(&warns),
        1,
        "delayed success making removal terminal must emit the removal warning once"
    );
    note_tokenizer_removed(&failures, &workers, "m");
    assert_eq!(removed_warning_count(&warns), 1);

    failures.load_started_job("m", "j-a", ("/src/a".to_owned(), None));
    failures.load_started_job("m", "j-b", ("/src/b".to_owned(), None));
    registry
        .load("j-b", "m", "mock", || async {
            factory::create_tokenizer_with_chat_template("mock", None).map_err(|e| e.to_string())
        })
        .await
        .expect("load mock tokenizer");
    assert!(registry.remove_by_id("j-b").is_some());
    note_tokenizer_removed(&failures, &workers, "m");
    failures.finish_successful_load(&registry, &workers, "m", Some("j-b"));
    assert_eq!(removed_warning_count(&warns), 1);
    assert!(failures
        .finish_failed_load(&registry, &workers, "m", Some("j-a"), "a failed", |_| true)
        .is_none());
    assert_eq!(failures.get("m"), Some(TokenizerLoadFailure::Removed));
    assert_eq!(
        removed_warning_count(&warns),
        2,
        "last failed completion making removal terminal must emit the removal warning once"
    );

    failures.load_started_job("m", "j-c", ("/src/c".to_owned(), None));
    failures.load_started_job("m", "j-d", ("/src/d".to_owned(), None));
    registry
        .load("j-c", "m", "mock", || async {
            factory::create_tokenizer_with_chat_template("mock", None).map_err(|e| e.to_string())
        })
        .await
        .expect("load mock tokenizer");
    assert!(registry.remove_by_id("j-c").is_some());
    note_tokenizer_removed(&failures, &workers, "m");
    failures.finish_successful_load(&registry, &workers, "m", Some("j-c"));
    registry
        .load("j-d", "m", "mock", || async {
            factory::create_tokenizer_with_chat_template("mock", None).map_err(|e| e.to_string())
        })
        .await
        .expect("republish mock tokenizer");
    failures.finish_successful_load(&registry, &workers, "m", Some("j-d"));
    assert_eq!(failures.get("m"), None);
    assert_eq!(removed_warning_count(&warns), 2);
    assert!(registry.remove_by_id("j-d").is_some());

    failures.load_started_job("m", "j-e", ("/src/e".to_owned(), None));
    assert!(!failures.should_submit_ready_recovery(
        &registry,
        "m",
        PendingReadyRecovery {
            worker_id,
            worker: Arc::downgrade(&worker),
            candidate: ("/src/r".to_owned(), None),
        },
    ));
    let (handoff_id, _) = failures
        .finish_failed_load(&registry, &workers, "m", Some("j-e"), "e failed", |_| true)
        .expect("handoff reserved");
    note_tokenizer_removed(&failures, &workers, "m");
    assert_eq!(removed_warning_count(&warns), 2);
    failures.abort_handoff(&registry, &workers, "m", &handoff_id, "queue closed");
    assert_eq!(failures.get("m"), Some(TokenizerLoadFailure::Removed));
    assert_eq!(
        removed_warning_count(&warns),
        3,
        "aborted handoff making removal terminal must emit the removal warning once"
    );
}

#[test]
#[expect(
    deprecated,
    reason = "the paths of release 1.17 stay until a breaking release"
)]
fn deprecated_clear_and_load_ended_preserve_in_flight_removal_marker() {
    let warns = LinesAtWarnOrAbove::default();
    let _sub = test_subscriber(warns.clone());
    let failures = TokenizerLoadFailures::new();
    let workers = serving("m");

    failures.load_started("m");
    failures.load_started("m");
    note_tokenizer_removed(&failures, &workers, "m");
    assert_eq!(removed_warning_count(&warns), 0);

    assert!(!failures.clear("m"));
    assert!(
        failures.blocks_reconcile("m", "/src/any", None),
        "clear while loads are in flight must not erase removed_during_flight"
    );
    assert!(!failures.load_ended("m"));
    assert_eq!(removed_warning_count(&warns), 0);
    assert!(failures.load_ended("m"));
    assert_eq!(
        failures.get("m"),
        Some(TokenizerLoadFailure::Removed),
        "last load_ended must preserve Removed instead of dropping removal marker"
    );
    assert_eq!(removed_warning_count(&warns), 1);

    assert!(failures.clear("m"));
    assert_eq!(failures.get("m"), None);
}

#[tokio::test]
async fn public_note_tokenizer_load_outcome_preserves_v1_17_result_signature() {
    use crate::workflow::note_tokenizer_load_outcome as public_note_outcome;

    let note: fn(
        &TokenizerLoadFailures,
        &TokenizerRegistry,
        &WorkerRegistry,
        &str,
        &Result<String, String>,
    ) = public_note_outcome;
    let warns = LinesAtWarnOrAbove::default();
    let _sub = test_subscriber(warns.clone());
    let failures = TokenizerLoadFailures::new();
    let registry = TokenizerRegistry::new();
    let workers = serving("m");

    failures.load_started("m");
    note(
        &failures,
        &registry,
        &workers,
        "m",
        &Err("untracked boom".to_owned()),
    );
    assert_eq!(
        failures.get("m"),
        Some(TokenizerLoadFailure::Failed("untracked boom".to_owned()))
    );

    note(
        &failures,
        &registry,
        &workers,
        "unserved",
        &Err("ignored".to_owned()),
    );
    assert_eq!(failures.get("unserved"), None);

    failures.load_started("m");
    registry
        .load("pub-1", "m", "mock", || async {
            factory::create_tokenizer_with_chat_template("mock", None).map_err(|e| e.to_string())
        })
        .await
        .expect("load mock tokenizer");
    note(
        &failures,
        &registry,
        &workers,
        "m",
        &Ok("loaded".to_owned()),
    );
    assert_eq!(failures.get("m"), None);

    failures.load_started("m");
    note(
        &failures,
        &registry,
        &workers,
        "m",
        &Err("duplicate".to_owned()),
    );
    assert_eq!(failures.get("m"), None);

    assert!(registry.remove_by_id("pub-1").is_some());
    failures.load_started("m");
    registry
        .load("pub-2", "m", "mock", || async {
            factory::create_tokenizer_with_chat_template("mock", None).map_err(|e| e.to_string())
        })
        .await
        .expect("load mock tokenizer");
    assert!(registry.remove_by_id("pub-2").is_some());
    note_tokenizer_removed(&failures, &workers, "m");
    assert_eq!(removed_warning_count(&warns), 0);
    note(
        &failures,
        &registry,
        &workers,
        "m",
        &Ok("delayed ok".to_owned()),
    );
    assert_eq!(failures.get("m"), Some(TokenizerLoadFailure::Removed));
    assert_eq!(removed_warning_count(&warns), 1);
}

#[test]
fn deferred_untracked_failure_preserves_removal_overlap_and_unattached_fallback() {
    let warns = LinesAtWarnOrAbove::default();
    let _sub = test_subscriber(warns.clone());
    let failures = TokenizerLoadFailures::new();
    let registry = TokenizerRegistry::new();
    let workers = WorkerRegistry::new();
    let (worker_id, worker) = register_ready_grpc_worker(&workers, "grpc://defer:30000", "m");
    let rec = PendingReadyRecovery {
        worker_id,
        worker: Arc::downgrade(&worker),
        candidate: ("/src/defer".to_owned(), None),
    };

    let mut rx = failures.attach_deferred_recoveries();

    failures.load_started("m");
    assert!(!failures.should_submit_ready_recovery(&registry, "m", rec.clone()));
    note_tokenizer_load_outcome(&failures, &registry, &workers, "m", &Err("boom".to_owned()));
    assert_eq!(failures.in_flight_count("m"), 1);
    assert_eq!(failures.get("m"), None);
    let deferred = rx.try_recv().expect("deferred recovery queued");
    note_tokenizer_removed(&failures, &workers, "m");
    assert_eq!(removed_warning_count(&warns), 0);
    assert!(failures
        .finish_deferred_failed_load(&registry, &workers, &deferred, |_| true)
        .is_none());
    assert_eq!(failures.in_flight_count("m"), 0);
    assert_eq!(failures.get("m"), Some(TokenizerLoadFailure::Removed));
    assert_eq!(removed_warning_count(&warns), 1);

    failures.load_started("m");
    assert!(!failures.should_submit_ready_recovery(&registry, "m", rec.clone()));
    note_tokenizer_load_outcome(
        &failures,
        &registry,
        &workers,
        "m",
        &Err("overlap".to_owned()),
    );
    let deferred2 = rx.try_recv().expect("second deferred recovery queued");
    failures.load_started_job("m", "j-concurrent", ("/src/other".to_owned(), None));
    assert_eq!(failures.in_flight_count("m"), 2);
    assert!(failures
        .finish_deferred_failed_load(&registry, &workers, &deferred2, |_| true)
        .is_none());
    assert_eq!(failures.in_flight_count("m"), 1);
    let (handoff_id, cand) = failures
        .finish_failed_load(
            &registry,
            &workers,
            "m",
            Some("j-concurrent"),
            "concurrent failed",
            |_| true,
        )
        .expect("concurrent job failing must still hand off queued Ready recovery");
    assert_eq!(cand, rec.candidate);
    failures.abort_handoff(&registry, &workers, "m", &handoff_id, "cancelled");
    assert_eq!(failures.in_flight_count("m"), 0);

    drop(rx);
    failures.load_started("m");
    assert!(!failures.should_submit_ready_recovery(&registry, "m", rec));
    note_tokenizer_load_outcome(
        &failures,
        &registry,
        &workers,
        "m",
        &Err("closed".to_owned()),
    );
    assert_eq!(failures.in_flight_count("m"), 0);
    assert_eq!(
        failures.get("m"),
        Some(TokenizerLoadFailure::Failed("closed".to_owned()))
    );
}

fn no_source_warning_count(warns: &LinesAtWarnOrAbove) -> usize {
    warns
        .lines()
        .iter()
        .filter(|(level, msg)| {
            *level == Level::WARN
                && msg.contains("No tokenizer source for a served model")
                && msg.contains("503 tokenizer_load_failed")
        })
        .count()
}

#[tokio::test]
async fn delayed_success_after_delete_cleanup_and_sourceless_replacement_promotes_no_source() {
    use crate::routers::{error, grpc::utils::missing_tokenizer_response};

    let warns = LinesAtWarnOrAbove::default();
    let _sub = test_subscriber(warns.clone());
    let failures = TokenizerLoadFailures::new();
    let registry = TokenizerRegistry::new();
    let workers = WorkerRegistry::new();
    let (id_old, _) = register_ready_grpc_worker(&workers, "grpc://old:30000", "m");

    failures.load_started_job("m", "j-1", ("/src/1".to_owned(), None));
    registry
        .load("j-1", "m", "mock", || async {
            factory::create_tokenizer_with_chat_template("mock", None).map_err(|e| e.to_string())
        })
        .await
        .expect("load mock tokenizer");

    assert!(registry.remove_by_id("j-1").is_some());
    note_tokenizer_removed(&failures, &workers, "m");
    assert!(!registry.contains("m"));

    workers.remove(&id_old);
    assert!(!failures.clear_if_idle("m", || !workers.contains_canonical_model("m")));
    assert_eq!(failures.in_flight_count("m"), 1);

    let (id_rep, _) = register_ready_grpc_worker(&workers, "grpc://rep:30000", "m");
    assert!(!failures.record("m", TokenizerLoadFailure::NoSource));
    assert_eq!(failures.get("m"), None);

    failures.finish_successful_load(&registry, &workers, "m", Some("j-1"));
    assert_eq!(failures.in_flight_count("m"), 0);
    assert_eq!(
        failures.get("m"),
        Some(TokenizerLoadFailure::NoSource),
        "delayed success without a tokenizer must promote the replacement's pending NoSource"
    );
    assert_eq!(no_source_warning_count(&warns), 1);
    assert_eq!(removed_warning_count(&warns), 0);
    assert!(!failures.blocks_auto_reload("m"));

    let response = missing_tokenizer_response("test", "m", true, true, failures.get("m").as_ref());
    assert_eq!(response.status(), http::StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(
        error::extract_error_code_from_response(&response),
        "tokenizer_load_failed"
    );
    assert!(response.headers().get(http::header::RETRY_AFTER).is_none());

    failures.load_started_job("m", "j-a", ("/src/a".to_owned(), None));
    failures.load_started_job("m", "j-b", ("/src/b".to_owned(), None));
    assert!(!failures.record("m", TokenizerLoadFailure::NoSource));
    failures.finish_successful_load(&registry, &workers, "m", Some("j-a"));
    assert_eq!(failures.in_flight_count("m"), 1);
    assert_eq!(failures.get("m"), None);
    assert_eq!(no_source_warning_count(&warns), 1);
    failures.finish_successful_load(&registry, &workers, "m", Some("j-b"));
    assert_eq!(failures.in_flight_count("m"), 0);
    assert_eq!(failures.get("m"), Some(TokenizerLoadFailure::NoSource));
    assert_eq!(no_source_warning_count(&warns), 2);

    failures.load_started_job("m", "j-pub", ("/src/pub".to_owned(), None));
    assert!(!failures.record("m", TokenizerLoadFailure::NoSource));
    registry
        .load("j-pub", "m", "mock", || async {
            factory::create_tokenizer_with_chat_template("mock", None).map_err(|e| e.to_string())
        })
        .await
        .expect("load mock tokenizer");
    failures.finish_successful_load(&registry, &workers, "m", Some("j-pub"));
    assert_eq!(failures.get("m"), None);
    assert_eq!(no_source_warning_count(&warns), 2);
    assert!(registry.remove_by_id("j-pub").is_some());

    failures.load_started_job("m", "j-old", ("/src/old".to_owned(), None));
    assert!(!failures.record("m", TokenizerLoadFailure::NoSource));
    failures.load_started_job("m", "j-new", ("/src/new".to_owned(), None));
    failures.finish_successful_load(&registry, &workers, "m", Some("j-old"));
    assert_eq!(failures.get("m"), None);
    registry
        .load("j-new", "m", "mock", || async {
            factory::create_tokenizer_with_chat_template("mock", None).map_err(|e| e.to_string())
        })
        .await
        .expect("load mock tokenizer");
    failures.finish_successful_load(&registry, &workers, "m", Some("j-new"));
    assert_eq!(failures.get("m"), None);
    assert_eq!(no_source_warning_count(&warns), 2);
    assert!(registry.remove_by_id("j-new").is_some());

    failures.load_started_job("m", "j-del", ("/src/del".to_owned(), None));
    assert!(!failures.record("m", TokenizerLoadFailure::NoSource));
    note_tokenizer_removed(&failures, &workers, "m");
    failures.finish_successful_load(&registry, &workers, "m", Some("j-del"));
    assert_eq!(failures.get("m"), Some(TokenizerLoadFailure::Removed));
    assert_eq!(removed_warning_count(&warns), 1);
    assert_eq!(no_source_warning_count(&warns), 2);

    workers.remove(&id_rep);
    assert!(failures.clear_if_idle("m", || !workers.contains_canonical_model("m")));
    let (id_d, _) = register_ready_grpc_worker(&workers, "grpc://d-only:30000", "d");
    failures.load_started_job("d", "j-d1", ("/src/d1".to_owned(), None));
    assert!(!failures.record("d", TokenizerLoadFailure::NoSource));
    workers.remove(&id_d);
    let alias_peer: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("grpc://d-alias:30000")
            .worker_type(WorkerType::Regular)
            .connection_mode(ConnectionMode::Grpc)
            .model(ModelCard::new("c").with_alias("d"))
            .health_config(no_health_check())
            .status(WorkerStatus::Ready)
            .build(),
    );
    workers.register(alias_peer).expect("register alias peer");
    assert!(!workers.contains_canonical_model("d"));
    failures.finish_successful_load(&registry, &workers, "d", Some("j-d1"));
    assert_eq!(failures.get("d"), None);
    assert_eq!(no_source_warning_count(&warns), 2);

    let (id_d2, _) = register_ready_grpc_worker(&workers, "grpc://d-only2:30000", "d2");
    failures.load_started_job("d2", "j-d2", ("/src/d2".to_owned(), None));
    assert!(!failures.record("d2", TokenizerLoadFailure::NoSource));
    assert!(failures.failed_models().iter().any(|name| name == "d2"));
    workers.remove(&id_d2);
    assert!(!failures.clear_if_idle("d2", || !workers.contains_canonical_model("d2")));
    assert!(!failures.failed_models().iter().any(|name| name == "d2"));
    let _http_rep = workers
        .register(Arc::new(
            BasicWorkerBuilder::new("http://d2-http:8000")
                .worker_type(WorkerType::Regular)
                .connection_mode(ConnectionMode::Http)
                .model(ModelCard::new("d2"))
                .health_config(no_health_check())
                .status(WorkerStatus::Ready)
                .build(),
        ))
        .expect("register http worker");
    failures.finish_successful_load(&registry, &workers, "d2", Some("j-d2"));
    assert_eq!(failures.get("d2"), None);
    assert_eq!(no_source_warning_count(&warns), 2);

    let (_id_u, _) = register_ready_grpc_worker(&workers, "grpc://u-only:30000", "u");
    failures.load_started("u");
    assert!(!failures.record("u", TokenizerLoadFailure::NoSource));
    note_tokenizer_load_outcome(&failures, &registry, &workers, "u", &Ok("ok".to_owned()));
    assert_eq!(failures.get("u"), Some(TokenizerLoadFailure::NoSource));
    assert_eq!(no_source_warning_count(&warns), 3);
}

fn warn_error_fields() -> (Arc<parking_lot::Mutex<Vec<String>>>, TestSubscriber) {
    use tracing_subscriber::layer::{Context, Layer};

    struct WarnErrors(Arc<parking_lot::Mutex<Vec<String>>>);
    impl<S: tracing::Subscriber> Layer<S> for WarnErrors {
        fn on_event(&self, event: &tracing::Event<'_>, _: Context<'_, S>) {
            if *event.metadata().level() != Level::WARN {
                return;
            }
            struct ErrorField(Option<String>);
            impl tracing::field::Visit for ErrorField {
                fn record_str(&mut self, field: &tracing::field::Field, value: &str) {
                    if field.name() == "error" {
                        self.0 = Some(value.to_owned());
                    }
                }
                fn record_debug(
                    &mut self,
                    field: &tracing::field::Field,
                    value: &dyn std::fmt::Debug,
                ) {
                    if field.name() == "error" {
                        self.0 = Some(format!("{value:?}"));
                    }
                }
            }
            let mut visitor = ErrorField(None);
            event.record(&mut visitor);
            if let Some(err) = visitor.0 {
                self.0.lock().push(err);
            }
        }
    }

    let errors = Arc::new(parking_lot::Mutex::new(Vec::new()));
    let sub = test_subscriber(WarnErrors(Arc::clone(&errors)));
    (errors, sub)
}

#[test]
fn deferred_recovery_reports_latest_failure_when_later_load_fails_before_dequeue() {
    let (warn_errors, _sub) = warn_error_fields();
    let failures = TokenizerLoadFailures::new();
    let registry = TokenizerRegistry::new();
    let workers = WorkerRegistry::new();
    let (worker_id, worker) = register_ready_grpc_worker(&workers, "grpc://defer-err:30000", "m");
    let rec = PendingReadyRecovery {
        worker_id: worker_id.clone(),
        worker: Arc::downgrade(&worker),
        candidate: ("/src/defer-err".to_owned(), None),
    };
    let mut rx = failures.attach_deferred_recoveries();

    failures.load_started("m");
    assert!(!failures.should_submit_ready_recovery(&registry, "m", rec.clone()));
    note_tokenizer_load_outcome(
        &failures,
        &registry,
        &workers,
        "m",
        &Err("load A error".to_owned()),
    );
    let deferred_a = rx.try_recv().expect("deferred recovery queued for A");
    assert_eq!(failures.in_flight_count("m"), 1);

    failures.load_started_job("m", "j-b", ("/src/b".to_owned(), None));
    assert_eq!(failures.in_flight_count("m"), 2);
    assert!(failures
        .finish_failed_load(
            &registry,
            &workers,
            "m",
            Some("j-b"),
            "load B error",
            |_| true,
        )
        .is_none());
    assert_eq!(failures.in_flight_count("m"), 1);
    assert_eq!(failures.get("m"), None);

    workers.transition_status(&worker_id, WorkerStatus::NotReady);
    assert!(failures
        .finish_deferred_failed_load(&registry, &workers, &deferred_a, |_| false)
        .is_none());
    assert_eq!(failures.in_flight_count("m"), 0);
    assert_eq!(
        failures.get("m"),
        Some(TokenizerLoadFailure::Failed("load B error".to_owned())),
        "deferred fallback must record the latest failure B instead of older A"
    );
    assert_eq!(
        warn_errors.lock().as_slice(),
        ["load B error"],
        "warning log must report latest error B, not stale error A"
    );

    workers.transition_status(&worker_id, WorkerStatus::Ready);
    failures.load_started("m");
    assert!(!failures.should_submit_ready_recovery(&registry, "m", rec.clone()));
    note_tokenizer_load_outcome(
        &failures,
        &registry,
        &workers,
        "m",
        &Err("untracked first".to_owned()),
    );
    let deferred_u = rx.try_recv().expect("deferred recovery queued");
    failures.load_started_job("m", "j-mid", ("/src/mid".to_owned(), None));
    assert!(failures
        .finish_failed_load(
            &registry,
            &workers,
            "m",
            Some("j-mid"),
            "tracked middle",
            |_| true,
        )
        .is_none());
    failures.load_started("m");
    note_tokenizer_load_outcome(
        &failures,
        &registry,
        &workers,
        "m",
        &Err("untracked latest".to_owned()),
    );
    assert!(rx.try_recv().is_err());
    assert_eq!(failures.in_flight_count("m"), 1);

    workers.transition_status(&worker_id, WorkerStatus::NotReady);
    assert!(failures
        .finish_deferred_failed_load(&registry, &workers, &deferred_u, |_| false)
        .is_none());
    assert_eq!(
        failures.get("m"),
        Some(TokenizerLoadFailure::Failed("untracked latest".to_owned()))
    );
    assert_eq!(
        warn_errors.lock().as_slice(),
        ["load B error", "untracked latest"]
    );

    workers.transition_status(&worker_id, WorkerStatus::Ready);
    failures.load_started("m");
    assert!(!failures.should_submit_ready_recovery(&registry, "m", rec.clone()));
    note_tokenizer_load_outcome(
        &failures,
        &registry,
        &workers,
        "m",
        &Err("older before handoff".to_owned()),
    );
    let deferred_r = rx.try_recv().expect("deferred recovery queued");
    failures.load_started_job("m", "j-r", ("/src/r".to_owned(), None));
    assert!(failures
        .finish_failed_load(
            &registry,
            &workers,
            "m",
            Some("j-r"),
            "newer before handoff",
            |_| true,
        )
        .is_none());
    let (handoff_id, cand) = failures
        .finish_deferred_failed_load(&registry, &workers, &deferred_r, |_| true)
        .expect("standing Ready worker must still receive handoff after B failed");
    assert_eq!(cand, rec.candidate);
    failures.abort_handoff(&registry, &workers, "m", &handoff_id, "submit failed");
    assert_eq!(
        failures.get("m"),
        Some(TokenizerLoadFailure::Failed("submit failed".to_owned()))
    );

    workers.transition_status(&worker_id, WorkerStatus::Ready);
    failures.load_started("m");
    assert!(!failures.should_submit_ready_recovery(&registry, "m", rec));
    note_tokenizer_load_outcome(
        &failures,
        &registry,
        &workers,
        "m",
        &Err("stale before cleanup".to_owned()),
    );
    let deferred_c = rx.try_recv().expect("deferred recovery queued");
    workers.remove(&worker_id);
    assert!(failures.clear_if_idle("m", || !workers.contains_canonical_model("m")));
    assert_eq!(failures.in_flight_count("m"), 0);
    let (id_next, _) = register_ready_grpc_worker(&workers, "grpc://defer-next:30000", "m");
    failures.load_started_job("m", "j-after-cleanup", ("/src/next".to_owned(), None));
    assert!(failures
        .finish_failed_load(
            &registry,
            &workers,
            "m",
            Some("j-after-cleanup"),
            "fresh after cleanup",
            |_| true,
        )
        .is_none());
    workers.transition_status(&id_next, WorkerStatus::NotReady);
    assert!(failures
        .finish_deferred_failed_load(&registry, &workers, &deferred_c, |_| false)
        .is_none());
    assert_eq!(
        failures.get("m"),
        Some(TokenizerLoadFailure::Failed(
            "fresh after cleanup".to_owned()
        ))
    );
}

#[tokio::test]
async fn overlapping_load_failure_between_no_source_and_delayed_success_stays_load_failed() {
    use crate::routers::{error, grpc::utils::missing_tokenizer_response};

    let (warn_errors, _sub) = warn_error_fields();
    let failures = TokenizerLoadFailures::new();
    let registry = TokenizerRegistry::new();
    let workers = WorkerRegistry::new();
    let (id_old, _) = register_ready_grpc_worker(&workers, "grpc://ov-old:30000", "m");

    failures.load_started_job("m", "j-1", ("/src/1".to_owned(), None));
    registry
        .load("j-1", "m", "mock", || async {
            factory::create_tokenizer_with_chat_template("mock", None).map_err(|e| e.to_string())
        })
        .await
        .expect("load mock tokenizer");
    assert!(registry.remove_by_id("j-1").is_some());
    note_tokenizer_removed(&failures, &workers, "m");
    workers.remove(&id_old);
    assert!(!failures.clear_if_idle("m", || !workers.contains_canonical_model("m")));

    let (id_rep, _) = register_ready_grpc_worker(&workers, "grpc://ov-rep:30000", "m");
    assert!(!failures.record("m", TokenizerLoadFailure::NoSource));
    failures.load_started("m");
    assert_eq!(failures.in_flight_count("m"), 2);
    note_tokenizer_load_outcome(
        &failures,
        &registry,
        &workers,
        "m",
        &Err("untracked second load failed".to_owned()),
    );
    assert_eq!(failures.in_flight_count("m"), 1);
    assert_eq!(failures.get("m"), None);

    failures.finish_successful_load(&registry, &workers, "m", Some("j-1"));
    assert_eq!(failures.in_flight_count("m"), 0);
    assert_eq!(
        failures.get("m"),
        Some(TokenizerLoadFailure::Failed(
            "untracked second load failed".to_owned()
        )),
        "delayed unpublished success must promote the overlapping load failure instead of clearing state"
    );
    assert_eq!(
        warn_errors.lock().as_slice(),
        ["untracked second load failed"]
    );

    let response = missing_tokenizer_response("test", "m", true, true, failures.get("m").as_ref());
    assert_eq!(response.status(), http::StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(
        error::extract_error_code_from_response(&response),
        "tokenizer_load_failed"
    );
    assert!(response.headers().get(http::header::RETRY_AFTER).is_none());

    failures.load_started_job("m", "j-2", ("/src/2".to_owned(), None));
    assert!(!failures.record("m", TokenizerLoadFailure::NoSource));
    failures.load_started_job("m", "j-3", ("/src/3".to_owned(), None));
    assert!(failures
        .finish_failed_load(
            &registry,
            &workers,
            "m",
            Some("j-3"),
            "first overlapping failure",
            |_| false,
        )
        .is_none());
    failures.load_started_job("m", "j-4", ("/src/4".to_owned(), None));
    assert!(failures
        .finish_failed_load(
            &registry,
            &workers,
            "m",
            Some("j-4"),
            "latest overlapping failure",
            |_| false,
        )
        .is_none());
    failures.finish_successful_load(&registry, &workers, "m", Some("j-2"));
    assert_eq!(
        failures.get("m"),
        Some(TokenizerLoadFailure::Failed(
            "latest overlapping failure".to_owned()
        ))
    );
    assert_eq!(
        warn_errors.lock().as_slice(),
        ["untracked second load failed", "latest overlapping failure"]
    );

    failures.load_started_job("m", "j-5", ("/src/5".to_owned(), None));
    assert!(!failures.record("m", TokenizerLoadFailure::NoSource));
    failures.load_started_job("m", "j-6", ("/src/6".to_owned(), None));
    failures.finish_successful_load(&registry, &workers, "m", Some("j-5"));
    assert_eq!(failures.get("m"), None);
    failures.finish_successful_load(&registry, &workers, "m", Some("j-6"));
    assert_eq!(failures.get("m"), Some(TokenizerLoadFailure::NoSource));

    failures.load_started_job("m", "j-7", ("/src/7".to_owned(), None));
    assert!(!failures.record("m", TokenizerLoadFailure::NoSource));
    failures.load_started("m");
    note_tokenizer_load_outcome(
        &failures,
        &registry,
        &workers,
        "m",
        &Err("cleared by publication".to_owned()),
    );
    registry
        .load("j-7", "m", "mock", || async {
            factory::create_tokenizer_with_chat_template("mock", None).map_err(|e| e.to_string())
        })
        .await
        .expect("load mock tokenizer");
    failures.finish_successful_load(&registry, &workers, "m", Some("j-7"));
    assert_eq!(failures.get("m"), None);
    assert!(registry.remove_by_id("j-7").is_some());

    failures.load_started_job("m", "j-8", ("/src/8".to_owned(), None));
    assert!(!failures.record(
        "m",
        TokenizerLoadFailure::Failed("queue rejected during flight".to_owned())
    ));
    failures.finish_successful_load(&registry, &workers, "m", Some("j-8"));
    assert_eq!(
        failures.get("m"),
        Some(TokenizerLoadFailure::Failed(
            "queue rejected during flight".to_owned()
        ))
    );

    failures.load_started_job("m", "j-9", ("/src/9".to_owned(), None));
    failures.load_started("m");
    note_tokenizer_load_outcome(
        &failures,
        &registry,
        &workers,
        "m",
        &Err("stale before last worker cleanup".to_owned()),
    );
    assert!(failures.failed_models().iter().any(|name| name == "m"));
    workers.remove(&id_rep);
    assert!(!failures.clear_if_idle("m", || !workers.contains_canonical_model("m")));
    assert!(!failures.failed_models().iter().any(|name| name == "m"));
    let (_id_after, _) = register_ready_grpc_worker(&workers, "grpc://ov-after:30000", "m");
    failures.finish_successful_load(&registry, &workers, "m", Some("j-9"));
    assert_eq!(failures.get("m"), None);
}

#[tokio::test]
async fn last_worker_cleanup_invalidates_deferred_error_so_stale_dequeue_preserves_replacement_no_source(
) {
    let (warn_errors, _sub) = warn_error_fields();
    let failures = TokenizerLoadFailures::new();
    let registry = TokenizerRegistry::new();
    let workers = WorkerRegistry::new();
    let mut rx = failures.attach_deferred_recoveries();

    let (w1, worker1) = register_ready_grpc_worker(&workers, "grpc://defer-old:30000", "m");
    let rec1 = PendingReadyRecovery {
        worker_id: w1.clone(),
        worker: Arc::downgrade(&worker1),
        candidate: ("/src/old".to_owned(), None),
    };

    failures.load_started("m");
    assert!(!failures.should_submit_ready_recovery(&registry, "m", rec1));
    note_tokenizer_load_outcome(
        &failures,
        &registry,
        &workers,
        "m",
        &Err("stale A error".to_owned()),
    );
    let deferred_a = rx.try_recv().expect("deferred recovery for A");
    assert_eq!(failures.in_flight_count("m"), 1);
    assert!(failures.failed_models().iter().any(|name| name == "m"));

    failures.load_started_job("m", "j-b", ("/src/b".to_owned(), None));
    assert_eq!(failures.in_flight_count("m"), 2);
    registry
        .load("j-b", "m", "mock", || async {
            factory::create_tokenizer_with_chat_template("mock", None).map_err(|e| e.to_string())
        })
        .await
        .expect("concurrent load B publishes");

    workers.remove(&w1);
    assert!(registry.remove_by_id("j-b").is_some());
    assert!(!failures.clear_if_idle("m", || !workers.contains_canonical_model("m")));
    assert_eq!(
        failures.in_flight_count("m"),
        1,
        "last-worker cleanup must release deferred A's reserved count while preserving actual load B"
    );
    assert_eq!(failures.active_candidate_count("m"), 1);

    let (w2, worker2) = register_ready_grpc_worker(&workers, "grpc://defer-rep:30000", "m");
    assert!(!failures.record("m", TokenizerLoadFailure::NoSource));

    assert!(failures
        .finish_deferred_failed_load(&registry, &workers, &deferred_a, |_| false)
        .is_none());
    assert_eq!(
        failures.in_flight_count("m"),
        1,
        "dequeuing invalidated deferred A must not touch actual load B's count"
    );

    failures.finish_successful_load(&registry, &workers, "m", Some("j-b"));
    assert_eq!(failures.in_flight_count("m"), 0);
    assert_eq!(
        failures.get("m"),
        Some(TokenizerLoadFailure::NoSource),
        "replacement NoSource must survive invalidated deferred A and B's unpublished success"
    );
    assert!(
        warn_errors.lock().is_empty(),
        "obsolete deferred A error must not be logged"
    );

    let rec2 = PendingReadyRecovery {
        worker_id: w2.clone(),
        worker: Arc::downgrade(&worker2),
        candidate: ("/src/rep".to_owned(), None),
    };
    failures.load_started("m");
    assert!(!failures.should_submit_ready_recovery(&registry, "m", rec2));
    note_tokenizer_load_outcome(
        &failures,
        &registry,
        &workers,
        "m",
        &Err("stale restore-overlap error".to_owned()),
    );
    let deferred_r = rx.try_recv().expect("deferred recovery before restore");
    failures.restore_started("m");
    assert_eq!(failures.in_flight_count("m"), 1);
    assert_eq!(failures.pending_restore_count("m"), 1);

    workers.remove(&w2);
    assert!(!failures.clear_if_idle("m", || !workers.contains_canonical_model("m")));
    assert_eq!(failures.in_flight_count("m"), 0);
    assert_eq!(
        failures.pending_restore_count("m"),
        1,
        "cleanup must preserve active restore count while releasing deferred handoff count"
    );
    assert!(failures
        .finish_deferred_failed_load(&registry, &workers, &deferred_r, |_| false)
        .is_none());
    failures.finish_completion(
        &registry,
        &workers,
        "m",
        None,
        CompletionKind::RestoreSuccess,
    );
    assert_eq!(failures.pending_restore_count("m"), 0);
    assert_eq!(failures.get("m"), None);

    let (w3, worker3) = register_ready_grpc_worker(&workers, "grpc://defer-solo:30000", "m");
    let rec3 = PendingReadyRecovery {
        worker_id: w3.clone(),
        worker: Arc::downgrade(&worker3),
        candidate: ("/src/solo".to_owned(), None),
    };
    failures.load_started("m");
    assert!(!failures.should_submit_ready_recovery(&registry, "m", rec3));
    note_tokenizer_load_outcome(
        &failures,
        &registry,
        &workers,
        "m",
        &Err("stale solo error".to_owned()),
    );
    let deferred_s = rx.try_recv().expect("solo deferred recovery");
    workers.remove(&w3);
    assert!(
        failures.clear_if_idle("m", || !workers.contains_canonical_model("m")),
        "cleanup with only a deferred handoff active must remove the idle entry"
    );
    assert_eq!(failures.in_flight_count("m"), 0);

    let (_w4, _) = register_ready_grpc_worker(&workers, "grpc://defer-final:30000", "m");
    assert!(failures.record("m", TokenizerLoadFailure::NoSource));
    assert!(failures
        .finish_deferred_failed_load(&registry, &workers, &deferred_s, |_| false)
        .is_none());
    assert_eq!(failures.get("m"), Some(TokenizerLoadFailure::NoSource));
    assert!(warn_errors.lock().is_empty());
}

#[tokio::test]
async fn release_cannot_take_and_restore_provisional_tokenizer_rejected_by_validation() {
    let old_dir = tokenizer_dir_with_token("old_tok");
    let new_dir = tokenizer_dir_with_token("new_tok");
    let old_source = old_dir.path().to_str().unwrap().to_string();
    let new_source = new_dir.path().to_str().unwrap().to_string();

    let workers = WorkerRegistry::new();
    let w1 = workers
        .register(worker_with_source(
            "grpc://w1:30000",
            "m",
            &old_source,
            None,
        ))
        .expect("register initial worker");
    let app_context = app_context(workers);

    let raced = Arc::new(AtomicBool::new(false));
    let raced_ref = Arc::clone(&raced);
    let ctx_ref = Arc::clone(&app_context);
    let new_source_ref = new_source.clone();
    let before_current_worker: PhaseHook = Arc::new(move |_url, _tpl| {
        let ctx = Arc::clone(&ctx_ref);
        let raced = Arc::clone(&raced_ref);
        let w1 = w1.clone();
        let new_source = new_source_ref.clone();
        Box::pin(async move {
            if ctx.tokenizer_registry.contains("m") && !raced.swap(true, Ordering::SeqCst) {
                assert!(
                    !ctx.worker_loaded_tokenizers.contains("t1"),
                    "provisional tokenizer ID must stay out of worker_loaded_tokenizers until validation commits"
                );
                assert!(ctx.worker_registry.remove(&w1).is_some());
                ReleaseTokenizerStep::release_if_unserved(&ctx, "m");
                assert!(
                    ctx.tokenizer_registry
                        .get_by_name("m")
                        .is_some_and(|e| e.id == "t1"),
                    "release must not take a provisional tokenizer before validation commits"
                );
                ctx.worker_registry
                    .register(worker_with_source(
                        "grpc://w2:30000",
                        "m",
                        &new_source,
                        None,
                    ))
                    .expect("register replacement worker");
            }
        })
    });
    let hooks = TestStepHooks {
        before_current_worker: Some(before_current_worker),
        ..Default::default()
    };

    let mut ctx = WorkflowContext::new(
        WorkflowInstanceId::new(),
        create_tokenizer_workflow_data(
            worker_request("t1", "m", &old_source, None, true),
            Arc::clone(&app_context),
        ),
    );
    assert_eq!(
        execute_load_step(&mut ctx, hooks)
            .await
            .expect("rollback retries against replacement source"),
        StepResult::Success
    );
    assert!(raced.load(Ordering::SeqCst));

    let entry = app_context
        .tokenizer_registry
        .get_by_name("m")
        .expect("replacement tokenizer published");
    assert_ne!(entry.id, "t1");
    assert_eq!(entry.source, new_source);
    assert_eq!(entry.tokenizer.token_to_id("new_tok"), Some(0));
    assert_eq!(entry.tokenizer.token_to_id("old_tok"), None);
    assert!(
        app_context.worker_loaded_tokenizers.contains(&entry.id),
        "committed worker tokenizer ID must be recorded in worker_loaded_tokenizers"
    );

    let w2 = app_context
        .worker_registry
        .get_id_by_url("grpc://w2:30000")
        .expect("replacement worker id");
    assert!(app_context.worker_registry.remove(&w2).is_some());
    ReleaseTokenizerStep::release_if_unserved(&app_context, "m");
    assert!(app_context.tokenizer_registry.get_by_name("m").is_none());
    assert!(!app_context.worker_loaded_tokenizers.contains(&entry.id));

    // If the last worker leaves after validation passes but before commit records ownership,
    // removal's release skips the provisional entry and commit's post-commit recheck releases it.
    let w3 = app_context
        .worker_registry
        .register(worker_with_source(
            "grpc://w3:30000",
            "m-commit-race",
            &new_source,
            None,
        ))
        .expect("register worker for commit-race model");
    let ctx_commit = Arc::clone(&app_context);
    let left_before_commit = Arc::new(AtomicBool::new(false));
    let left_ref = Arc::clone(&left_before_commit);
    let before_commit: PhaseHook = Arc::new(move |_model, _tpl| {
        let ctx = Arc::clone(&ctx_commit);
        let left = Arc::clone(&left_ref);
        let w3 = w3.clone();
        Box::pin(async move {
            assert!(ctx.worker_registry.remove(&w3).is_some());
            ReleaseTokenizerStep::release_if_unserved(&ctx, "m-commit-race");
            assert!(
                ctx.tokenizer_registry
                    .get_by_name("m-commit-race")
                    .is_some_and(|e| e.id == "t-commit-race"),
                "release before commit must leave provisional entry untouched"
            );
            left.store(true, Ordering::SeqCst);
        })
    });
    let mut commit_ctx = WorkflowContext::new(
        WorkflowInstanceId::new(),
        create_tokenizer_workflow_data(
            worker_request("t-commit-race", "m-commit-race", &new_source, None, true),
            Arc::clone(&app_context),
        ),
    );
    assert_eq!(
        execute_load_step(
            &mut commit_ctx,
            TestStepHooks {
                before_commit: Some(before_commit),
                ..Default::default()
            },
        )
        .await
        .expect("commit-race load completes"),
        StepResult::Success
    );
    assert!(left_before_commit.load(Ordering::SeqCst));
    assert!(
        app_context
            .tokenizer_registry
            .get_by_name("m-commit-race")
            .is_none(),
        "post-commit membership recheck must release an entry whose last worker left before commit"
    );
    assert!(!app_context
        .worker_loaded_tokenizers
        .contains("t-commit-race"));
}

#[tokio::test]
async fn ready_recovery_during_provisional_validation_retries_on_timeout_and_discards_on_commit() {
    use smg_worker::registry::RemoteWorkerState;

    use crate::workflow::{
        worker_events::{finish_tokenizer_load, spawn_worker_event_reactions},
        JobQueue, JobQueueConfig, WorkflowEngines,
    };

    fn remote_import(url: &str, model: &str, source: &str) -> RemoteWorkerState {
        let worker = BasicWorkerBuilder::new(url)
            .model(ModelCard::new(model))
            .connection_mode(ConnectionMode::Grpc)
            .label("tokenizer_path", source)
            .health_config(no_health_check())
            .build();
        RemoteWorkerState {
            worker_id: format!("peer-{model}"),
            model_id: model.to_owned(),
            url: url.to_owned(),
            health: false,
            version: 1,
            spec: serde_json::to_vec(&worker.metadata().spec).expect("serialize worker spec"),
        }
    }

    async fn wait_events_drained(app_context: &AppContext, sentinel: &str) {
        let id = app_context
            .worker_registry
            .register(worker_without_source(
                &format!("grpc://{sentinel}:30000"),
                sentinel,
            ))
            .expect("register barrier worker");
        assert!(app_context
            .tokenizer_load_failures
            .record(sentinel, TokenizerLoadFailure::NoSource));
        assert!(app_context.worker_registry.remove(&id).is_some());
        tokio::time::timeout(Duration::from_secs(5), async {
            while app_context.tokenizer_load_failures.get(sentinel).is_some() {
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
        })
        .await
        .expect("worker event task drained barrier");
    }

    let old_dir = tokenizer_dir_with_token("old_tok");
    let ready_dir = tokenizer_dir_with_token("ready_tok");
    let old_source = old_dir.path().to_str().unwrap().to_string();
    let ready_source = ready_dir.path().to_str().unwrap().to_string();

    let app_context = app_context(WorkerRegistry::new());
    app_context
        .worker_registry
        .on_remote_worker_state(&remote_import("grpc://peer1:30000", "m", &ready_source));
    app_context
        .worker_registry
        .on_remote_worker_state(&remote_import("grpc://peer2:30000", "m2", &ready_source));
    let w2_id = app_context
        .worker_registry
        .get_id_by_url("grpc://peer1:30000")
        .expect("imported worker for m");
    let w4_id = app_context
        .worker_registry
        .get_id_by_url("grpc://peer2:30000")
        .expect("imported worker for m2");

    spawn_worker_event_reactions(&app_context);
    wait_events_drained(&app_context, "sync-init").await;

    app_context
        .worker_job_queue
        .set(JobQueue::new(
            JobQueueConfig::default(),
            Arc::downgrade(&app_context),
        ))
        .ok();
    app_context
        .workflow_engines
        .set(WorkflowEngines::new(&app_context.router_config))
        .ok();

    let w1_id = app_context
        .worker_registry
        .register(worker_with_source(
            "grpc://local1:30000",
            "m",
            &old_source,
            None,
        ))
        .expect("register local worker for m");
    app_context
        .tokenizer_load_failures
        .load_started_job("m", "j1", (old_source.clone(), None));

    let (paused_tx, paused_rx) = oneshot::channel();
    let paused_slot = Arc::new(Mutex::new(Some(paused_tx)));
    let ctx_ref = Arc::clone(&app_context);
    let before_current_worker: PhaseHook = Arc::new(move |_url, _tpl| {
        let ctx = Arc::clone(&ctx_ref);
        let paused_slot = Arc::clone(&paused_slot);
        Box::pin(async move {
            if ctx.tokenizer_registry.contains("m") {
                if let Some(tx) = paused_slot.lock().await.take() {
                    let _ = tx.send(());
                    std::future::pending::<()>().await;
                }
            }
        })
    });
    let mut ctx1 = WorkflowContext::new(
        WorkflowInstanceId::new(),
        create_tokenizer_workflow_data(
            worker_request("j1", "m", &old_source, None, true),
            Arc::clone(&app_context),
        ),
    );
    #[expect(clippy::disallowed_methods, reason = "test aborts the spawned task")]
    let attempt1 = tokio::spawn(async move {
        execute_load_step(
            &mut ctx1,
            TestStepHooks {
                before_current_worker: Some(before_current_worker),
                ..Default::default()
            },
        )
        .await
    });

    paused_rx
        .await
        .expect("attempt 1 paused during provisional validation");
    assert!(app_context.tokenizer_registry.contains("m"));

    assert!(app_context
        .worker_registry
        .transition_status(&w2_id, WorkerStatus::Ready)
        .is_some());
    wait_events_drained(&app_context, "sync-ready-m").await;
    assert_eq!(
        app_context
            .tokenizer_load_failures
            .pending_recovery_count("m"),
        1,
        "Ready transition during provisional validation must be queued instead of skipped"
    );

    assert!(app_context.worker_registry.remove(&w1_id).is_some());
    attempt1.abort();
    let _ = attempt1.await;
    assert!(app_context.tokenizer_registry.get_by_name("m").is_none());

    finish_tokenizer_load(&app_context, "m", "j1", &Err("step timed out".to_owned())).await;
    assert_eq!(
        app_context.tokenizer_load_failures.get("m"),
        None,
        "timed-out provisional load must hand off to the queued Ready worker instead of recording terminal failure"
    );

    tokio::time::timeout(Duration::from_secs(10), async {
        while !app_context.tokenizer_registry.contains("m") {
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    })
    .await
    .expect("Ready recovery handoff published tokenizer for m");
    let entry = app_context
        .tokenizer_registry
        .get_by_name("m")
        .expect("recovered tokenizer");
    assert_eq!(entry.source, ready_source);
    assert_eq!(entry.tokenizer.token_to_id("ready_tok"), Some(0));

    app_context
        .worker_registry
        .register(worker_with_source(
            "grpc://local2:30000",
            "m2",
            &old_source,
            None,
        ))
        .expect("register local worker for m2");
    app_context
        .tokenizer_load_failures
        .load_started_job("m2", "j2", (old_source.clone(), None));

    let (paused2_tx, paused2_rx) = oneshot::channel();
    let (resume2_tx, resume2_rx) = oneshot::channel();
    let gate2 = Arc::new(Mutex::new(Some((paused2_tx, resume2_rx))));
    let ctx_ref2 = Arc::clone(&app_context);
    let before_current_worker2: PhaseHook = Arc::new(move |_url, _tpl| {
        let ctx = Arc::clone(&ctx_ref2);
        let gate2 = Arc::clone(&gate2);
        Box::pin(async move {
            if ctx.tokenizer_registry.contains("m2") {
                if let Some((tx, rx)) = gate2.lock().await.take() {
                    let _ = tx.send(());
                    let _ = rx.await;
                }
            }
        })
    });
    let mut ctx2 = WorkflowContext::new(
        WorkflowInstanceId::new(),
        create_tokenizer_workflow_data(
            worker_request("j2", "m2", &old_source, None, true),
            Arc::clone(&app_context),
        ),
    );
    #[expect(clippy::disallowed_methods, reason = "test awaits the spawned task")]
    let attempt2 = tokio::spawn(async move {
        execute_load_step(
            &mut ctx2,
            TestStepHooks {
                before_current_worker: Some(before_current_worker2),
                ..Default::default()
            },
        )
        .await
    });

    paused2_rx
        .await
        .expect("attempt 2 paused during provisional validation");
    assert!(app_context
        .worker_registry
        .transition_status(&w4_id, WorkerStatus::Ready)
        .is_some());
    wait_events_drained(&app_context, "sync-ready-m2").await;
    assert_eq!(
        app_context
            .tokenizer_load_failures
            .pending_recovery_count("m2"),
        1,
        "Ready transition must stay queued while validation is still pending"
    );

    let _ = resume2_tx.send(());
    assert_eq!(
        attempt2
            .await
            .expect("attempt 2 task completes")
            .expect("attempt 2 commits"),
        StepResult::Success
    );
    assert_eq!(
        app_context
            .tokenizer_load_failures
            .pending_recovery_count("m2"),
        0,
        "Ready recoveries must be discarded once provisional validation commits"
    );
    finish_tokenizer_load(&app_context, "m2", "j2", &Ok("ok".to_owned())).await;
    let entry2 = app_context
        .tokenizer_registry
        .get_by_name("m2")
        .expect("committed tokenizer for m2");
    assert_eq!(entry2.source, old_source);
    assert_eq!(entry2.tokenizer.token_to_id("old_tok"), Some(0));
}

#[tokio::test]
async fn candidate_switches_update_active_candidates_under_original_job_id_for_reconciliation() {
    use crate::workflow::worker_events::finish_tokenizer_load;

    let dir_a = tokenizer_dir_with_token("tok_a");
    let dir_b = tokenizer_dir_with_token("tok_b");
    let dir_c = tokenizer_dir_with_token("tok_c");
    let source_a = dir_a.path().to_str().unwrap().to_string();
    let source_b = dir_b.path().to_str().unwrap().to_string();
    let source_c = dir_c.path().to_str().unwrap().to_string();
    let bad_source_b = format!("{source_b}-missing");

    // 1. Pre-lock switch (line 1252) updates tracked candidate from A to B.
    let workers1 = WorkerRegistry::new();
    workers1
        .register(worker_with_source("grpc://wb:30000", "m1", &source_b, None))
        .expect("register worker B");
    let ctx1_app = app_context(workers1);
    ctx1_app
        .tokenizer_load_failures
        .load_started_job("m1", "job-1", (source_a.clone(), None));

    let checked_prelock = Arc::new(AtomicBool::new(false));
    let checked_prelock_ref = Arc::clone(&checked_prelock);
    let ctx1_ref = Arc::clone(&ctx1_app);
    let sa1 = source_a.clone();
    let sb1 = source_b.clone();
    let before_lock1: PhaseHook = Arc::new(move |src, _tpl| {
        let ctx = Arc::clone(&ctx1_ref);
        let checked = Arc::clone(&checked_prelock_ref);
        let sa = sa1.clone();
        let sb = sb1.clone();
        let src = src.to_owned();
        Box::pin(async move {
            assert_eq!(src, sb);
            assert!(
                !ctx.tokenizer_load_failures
                    .blocks_reconcile("m1", &sa, None),
                "pre-lock switch to B must stop suppressing candidate A"
            );
            assert!(
                ctx.tokenizer_load_failures
                    .blocks_reconcile("m1", &sb, None),
                "pre-lock switch to B must suppress current candidate B"
            );
            checked.store(true, Ordering::SeqCst);
        })
    });
    let mut wf1 = WorkflowContext::new(
        WorkflowInstanceId::new(),
        create_tokenizer_workflow_data(
            worker_request("job-1", "m1", &source_a, None, true),
            Arc::clone(&ctx1_app),
        ),
    );
    assert_eq!(
        execute_load_step(
            &mut wf1,
            TestStepHooks {
                before_lock: Some(before_lock1),
                ..Default::default()
            },
        )
        .await
        .expect("load B succeeds"),
        StepResult::Success
    );
    assert!(checked_prelock.load(Ordering::SeqCst));
    finish_tokenizer_load(&ctx1_app, "m1", "job-1", &Ok("ok".to_owned())).await;
    assert_eq!(
        ctx1_app
            .tokenizer_load_failures
            .active_candidate_count("m1"),
        0
    );

    // 2. Post-rollback switch (line 1349) + retry after rotating publication ID still updates
    //    the original queue job ID so reconciliation does not suppress returning A.
    let workers2 = WorkerRegistry::new();
    let w_id = workers2
        .register(worker_with_source("grpc://w2:30000", "m2", &source_a, None))
        .expect("register worker A");
    let ctx2_app = app_context(workers2);
    ctx2_app
        .tokenizer_load_failures
        .load_started_job("m2", "job-2", (source_a.clone(), None));

    let switched = Arc::new(AtomicBool::new(false));
    let switched_ref = Arc::clone(&switched);
    let ctx2_cw = Arc::clone(&ctx2_app);
    let bad_b_cw = bad_source_b.clone();
    let w_id_cw = w_id.clone();
    let before_current_worker2: PhaseHook = Arc::new(move |_url, _tpl| {
        let ctx = Arc::clone(&ctx2_cw);
        let switched = Arc::clone(&switched_ref);
        let bad_b = bad_b_cw.clone();
        let w_id = w_id_cw.clone();
        Box::pin(async move {
            if ctx.tokenizer_registry.contains("m2") && !switched.swap(true, Ordering::SeqCst) {
                assert!(ctx.worker_registry.replace(
                    &w_id,
                    worker_with_source("grpc://w2:30000", "m2", &bad_b, None),
                ));
            }
        })
    });

    let checked_post_rollback = Arc::new(AtomicBool::new(false));
    let checked_pr_ref = Arc::clone(&checked_post_rollback);
    let ctx2_bl = Arc::clone(&ctx2_app);
    let sa2 = source_a.clone();
    let bad_b_bl = bad_source_b.clone();
    let before_lock2: PhaseHook = Arc::new(move |src, _tpl| {
        let ctx = Arc::clone(&ctx2_bl);
        let checked = Arc::clone(&checked_pr_ref);
        let sa = sa2.clone();
        let bad_b = bad_b_bl.clone();
        let src = src.to_owned();
        Box::pin(async move {
            if src == bad_b {
                assert!(
                    !ctx.tokenizer_load_failures.blocks_reconcile("m2", &sa, None),
                    "after rollback switches to B and rotates publication ID, returning A must not be suppressed"
                );
                assert!(
                    ctx.tokenizer_load_failures
                        .blocks_reconcile("m2", &bad_b, None),
                    "after rollback switches to B, B must be tracked as active under original job ID"
                );
                checked.store(true, Ordering::SeqCst);
            }
        })
    });

    let mut wf2 = WorkflowContext::new(
        WorkflowInstanceId::new(),
        create_tokenizer_workflow_data(
            worker_request("job-2", "m2", &source_a, None, true),
            Arc::clone(&ctx2_app),
        ),
    );
    assert!(
        execute_load_step(
            &mut wf2,
            TestStepHooks {
                before_lock: Some(before_lock2),
                before_current_worker: Some(before_current_worker2),
                ..Default::default()
            },
        )
        .await
        .is_err(),
        "loading missing source B fails attempt 1"
    );
    assert!(switched.load(Ordering::SeqCst));
    assert!(checked_post_rollback.load(Ordering::SeqCst));
    assert_ne!(
        wf2.data.config.id, "job-2",
        "rollback must have rotated the publication ID away from the original queue job ID"
    );

    // Retry attempt 2 (with rotated config.id) switches to C and still updates original job-2.
    assert!(ctx2_app.worker_registry.replace(
        &w_id,
        worker_with_source("grpc://w2:30000", "m2", &source_c, None),
    ));
    let checked_retry = Arc::new(AtomicBool::new(false));
    let checked_retry_ref = Arc::clone(&checked_retry);
    let ctx2_bl_retry = Arc::clone(&ctx2_app);
    let bad_b_retry = bad_source_b.clone();
    let sc_retry = source_c.clone();
    let before_lock_retry: PhaseHook = Arc::new(move |src, _tpl| {
        let ctx = Arc::clone(&ctx2_bl_retry);
        let checked = Arc::clone(&checked_retry_ref);
        let bad_b = bad_b_retry.clone();
        let sc = sc_retry.clone();
        let src = src.to_owned();
        Box::pin(async move {
            assert_eq!(src, sc);
            assert!(
                !ctx.tokenizer_load_failures
                    .blocks_reconcile("m2", &bad_b, None),
                "retry attempt switching to C must replace B under original job ID"
            );
            assert!(
                ctx.tokenizer_load_failures
                    .blocks_reconcile("m2", &sc, None),
                "retry attempt switching to C must suppress C under original job ID"
            );
            checked.store(true, Ordering::SeqCst);
        })
    });
    assert_eq!(
        execute_load_step(
            &mut wf2,
            TestStepHooks {
                before_lock: Some(before_lock_retry),
                ..Default::default()
            },
        )
        .await
        .expect("retry attempt publishes C"),
        StepResult::Success
    );
    assert!(checked_retry.load(Ordering::SeqCst));
    finish_tokenizer_load(&ctx2_app, "m2", "job-2", &Ok("ok".to_owned())).await;
    assert_eq!(
        ctx2_app
            .tokenizer_load_failures
            .active_candidate_count("m2"),
        0,
        "retiring the original queue job ID must clear the updated active candidate"
    );
}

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

/// `TiktokenTokenizer` ignores `image`/`multimodal`, so bundle load must propagate derivation
/// errors for failover while caching a no-spec config for text-only bundles.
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

    let text_only = bundle_of([("tekken.json", minimal_tekken_json(None))]);
    let app_context = app_context(WorkerRegistry::new());
    let (installed_tok, preloaded) = install_bundle(&app_context, text_only, None)
        .await
        .expect("text-only tekken bundle installs");
    cache_multimodal_config(
        preloaded,
        &app_context,
        "tok-text-bundle",
        "mistralai/Mistral-Text-Only",
    );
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

/// Nested `tokenizer/tekken.json` with root `config.json` pins the root config revision (ignoring
/// stale `refs/main`) and preserves adjacent `tokenizer/generation_config.json` EOS ids.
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

#[tokio::test]
async fn explicit_tekken_file_derives_from_selected_file_ignoring_malformed_sibling() {
    use crate::routers::grpc::multimodal::DeploymentFault;

    let dir = tempfile::tempdir().unwrap();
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
    // Second registration covers the `TokenizerShares` hit path.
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

    let local_err =
        load_from_source_with_multimodal(rejected_dir.path().to_str().unwrap(), None, None)
            .await
            .err()
            .expect("v15 tekken.json with deprecated multimodal key must fail local load");
    assert!(
        local_err.to_string().contains("multimodal"),
        "expected derivation failure on legacy multimodal key, got: {local_err:#}"
    );

    let hf_src = test_support::tokenizer_dir();
    let tokenizer_json = std::fs::read_to_string(hf_src.path().join("tokenizer.json")).unwrap();
    let worker_bundle = bundle_of([("tokenizer.json", tokenizer_json)]);

    let app_context = app_context(WorkerRegistry::new());
    let (_, preloaded) = install_bundle(&app_context, worker_bundle, None)
        .await
        .expect("non-Tekken worker bundle installs cleanly");
    cache_multimodal_config(
        preloaded,
        &app_context,
        "tok-failover",
        "mistralai/rejected-tekken",
    );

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
