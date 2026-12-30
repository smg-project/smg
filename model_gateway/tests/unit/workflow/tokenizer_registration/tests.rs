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
use tokio::sync::{mpsc, Notify};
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
    bundle_packed_in(2026, files)
}

/// [`bundle_of`], its files stamped with `year` as a servicer stamps them with each call's time.
fn bundle_packed_in<const N: usize>(year: u16, files: [(&str, String); N]) -> StreamBundle {
    use std::io::{Cursor, Write};

    use sha2::{Digest, Sha256};
    use zip::{write::SimpleFileOptions, DateTime, ZipWriter};

    let packed_at = DateTime::from_date_and_time(year, 1, 1, 0, 0, 0).unwrap();
    let options = SimpleFileOptions::default().last_modified_time(packed_at);
    let mut archive = ZipWriter::new(Cursor::new(Vec::new()));
    for (name, data) in files {
        archive.start_file(name, options).unwrap();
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

fn worker_naming(
    url: &str,
    label_key: &str,
    source: &str,
    template: Option<&str>,
) -> Arc<dyn Worker> {
    let mut card = ModelCard::new("m");
    card.chat_template = template.map(str::to_owned);
    Arc::new(
        BasicWorkerBuilder::new(url)
            .worker_type(WorkerType::Regular)
            .connection_mode(ConnectionMode::Grpc)
            .runtime_type(RuntimeType::TokenSpeed)
            .model(card)
            .label(label_key, source)
            .health_config(no_health_check())
            .status(WorkerStatus::Ready)
            .build(),
    )
}

async fn run_worker_step(
    app: &Arc<AppContext>,
    source: &str,
    template: Option<&str>,
    for_worker: bool,
) -> WorkflowResult<(String, StepResult)> {
    let mut cfg = request("m", std::path::Path::new(source));
    cfg.chat_template_path = template.map(str::to_owned);
    cfg.for_worker = for_worker;
    let id = cfg.id.clone();
    let mut ctx = WorkflowContext::new(
        WorkflowInstanceId::new(),
        create_tokenizer_workflow_data(cfg, Arc::clone(app)),
    );
    let res = LoadTokenizerStep.execute(&mut ctx).await?;
    Ok((id, res))
}

/// Replacing a worker with a new source or chat template swaps the worker-owned entry once loaded,
/// drops the old ID's side state, and keeps the old tokenizer serving if a replacement fails.
#[tokio::test]
async fn a_replaced_worker_with_a_new_source_or_template_replaces_the_registered_entry() {
    let dir = test_support::tokenizer_dir();
    let explicit_source = dir.path().to_str().unwrap();
    let [tpl_one, tpl_two] = ["one", "two"].map(|name| {
        let p = dir.path().join(format!("{name}.jinja"));
        std::fs::write(&p, name).unwrap();
        p.to_str().unwrap().to_owned()
    });
    let served = bundle_of([
        (
            "tokenizer.json",
            std::fs::read_to_string(dir.path().join("tokenizer.json")).unwrap(),
        ),
        ("config.json", r#"{"model_type": "inferred"}"#.to_owned()),
    ]);
    let (addr, server) = spawn_tokenizer_engine(Arc::default(), Some(Arc::new(served)), None).await;
    let (dead_addr, dead_server) = spawn_tokenizer_engine(Arc::default(), None, None).await;
    let (url, dead_url) = (format!("grpc://{addr}"), format!("grpc://{dead_addr}"));

    let workers = WorkerRegistry::new();
    let wid = workers
        .register(worker_naming(&url, "model_id", "/inferred/m", None))
        .unwrap();
    let app = app_context(workers);
    let (old_id, _) = run_worker_step(&app, "/inferred/m", None, true)
        .await
        .unwrap();
    assert!(app.multimodal_config_registry.get(&old_id).is_some());
    assert!(app.worker_loaded_tokenizers.contains(&old_id));

    // A failing replacement leaves the old tokenizer serving with its config intact.
    assert!(app.worker_registry.remove(&wid).is_some());
    let wid = app
        .worker_registry
        .register(worker_naming(
            &dead_url,
            "tokenizer_path",
            "/no/such/tok",
            None,
        ))
        .unwrap();
    assert!(run_worker_step(&app, "/no/such/tok", None, true)
        .await
        .is_err());
    assert_eq!(app.tokenizer_registry.get_by_name("m").unwrap().id, old_id);
    assert!(app.multimodal_config_registry.get(&old_id).is_some());

    // A valid explicit source replaces the inferred entry and cleans up the old ID.
    assert!(app.worker_registry.replace(
        &wid,
        worker_naming(&dead_url, "tokenizer_path", explicit_source, Some(&tpl_one)),
    ));
    let (id_one, _) = run_worker_step(&app, explicit_source, Some(&tpl_one), true)
        .await
        .unwrap();
    let entry = app.tokenizer_registry.get_by_name("m").unwrap();
    assert_eq!(entry.id, id_one);
    assert_eq!(entry.source, explicit_source);
    assert_eq!(rendered(&entry), "one");
    assert!(app.multimodal_config_registry.get(&old_id).is_none());
    assert!(!app.worker_loaded_tokenizers.contains(&old_id));
    assert!(app.worker_loaded_tokenizers.contains(&id_one));

    // Re-running the same source and chat template keeps `id_one` without replacing it.
    let (dup_id, _) = run_worker_step(&app, explicit_source, Some(&tpl_one), true)
        .await
        .unwrap();
    assert_eq!(app.tokenizer_registry.get_by_name("m").unwrap().id, id_one);
    assert!(!app.worker_loaded_tokenizers.contains(&dup_id));

    // A worker whose card names another `tokenizer_path` counts as naming that path, even when its
    // label still carries the old source.
    let card_dir = test_support::tokenizer_dir();
    let card_source = card_dir.path().to_str().unwrap();
    let card_worker: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new(&dead_url)
            .worker_type(WorkerType::Regular)
            .connection_mode(ConnectionMode::Grpc)
            .runtime_type(RuntimeType::TokenSpeed)
            .model(
                ModelCard::new("m")
                    .with_tokenizer_path(card_source)
                    .with_chat_template(&tpl_one),
            )
            .label("tokenizer_path", explicit_source)
            .health_config(no_health_check())
            .status(WorkerStatus::Ready)
            .build(),
    );
    assert!(app.worker_registry.replace(&wid, card_worker));
    let (id_card, _) = run_worker_step(&app, card_source, Some(&tpl_one), true)
        .await
        .unwrap();
    let entry = app.tokenizer_registry.get_by_name("m").unwrap();
    assert_eq!(entry.id, id_card);
    assert_eq!(entry.source, card_source);
    assert!(!app.worker_loaded_tokenizers.contains(&id_one));
    // Re-running with the label's old source does not replace the card's source while it is live.
    let (stale_label_id, _) = run_worker_step(&app, explicit_source, Some(&tpl_one), true)
        .await
        .unwrap();
    assert_eq!(app.tokenizer_registry.get_by_name("m").unwrap().id, id_card);
    assert!(!app.worker_loaded_tokenizers.contains(&stale_label_id));

    // A new chat template for the same source replaces the entry too.
    assert!(app.worker_registry.replace(
        &wid,
        worker_naming(&dead_url, "tokenizer_path", explicit_source, Some(&tpl_two)),
    ));
    let (id_two, _) = run_worker_step(&app, explicit_source, Some(&tpl_two), true)
        .await
        .unwrap();
    let entry = app.tokenizer_registry.get_by_name("m").unwrap();
    assert_eq!(entry.id, id_two);
    assert_eq!(rendered(&entry), "two");
    assert!(!app.worker_loaded_tokenizers.contains(&id_card));
    assert!(app.worker_loaded_tokenizers.contains(&id_two));

    server.abort();
    dead_server.abort();
}

/// Covers #13256 (worker replaced while its load runs) and #13232 (obsolete queued load racing
/// ahead of or behind its replacement): the replacement's source wins in either lock order.
#[tokio::test]
async fn a_replacement_job_replaces_a_running_or_obsolete_queued_load() {
    let dir = test_support::tokenizer_dir();
    let new_source = dir.path().to_str().unwrap();
    let served = bundle_of([
        (
            "tokenizer.json",
            std::fs::read_to_string(dir.path().join("tokenizer.json")).unwrap(),
        ),
        ("config.json", r#"{"model_type": "old"}"#.to_owned()),
    ]);
    let (asked, mut asked_rx) = mpsc::unbounded_channel();
    let gate = Arc::new(Notify::new());
    let (addr, server) = serve(CountingTokenizerEngine {
        calls: Arc::default(),
        bundle: Some(Arc::new(served)),
        expected_api_key: None,
        never_answers: None,
        recorded_id: Some((0, asked)),
        hold: Some(Arc::clone(&gate)),
    })
    .await;
    let url = format!("grpc://{addr}");

    // Order 1 (#13256 / #13232): old load holds the lock while worker is replaced; replacement runs next.
    let workers = WorkerRegistry::new();
    let wid = workers
        .register(worker_naming(&url, "tokenizer_path", "/old/src", None))
        .unwrap();
    let app = app_context(workers);
    let old_load = run_worker_step(&app, "/old/src", None, true);
    let new_load = async {
        asked_rx.recv().await.unwrap();
        assert!(app.worker_registry.replace(
            &wid,
            worker_naming(&url, "tokenizer_path", new_source, None)
        ));
        let replacement = run_worker_step(&app, new_source, None, true);
        gate.notify_one();
        replacement.await.unwrap()
    };
    let (old_res, (new_id, _)) = tokio::join!(old_load, new_load);
    let (old_id, _) = old_res.unwrap();
    let entry = app.tokenizer_registry.get_by_name("m").unwrap();
    assert_eq!(entry.id, new_id);
    assert_eq!(entry.source, new_source);
    assert!(app.multimodal_config_registry.get(&old_id).is_none());
    assert!(!app.worker_loaded_tokenizers.contains(&old_id));

    // Order 2: obsolete load runs AFTER the replacement has already published -> keeps replacement.
    let (obsolete_id, _) = run_worker_step(&app, "/old/src", None, true).await.unwrap();
    assert_eq!(app.tokenizer_registry.get_by_name("m").unwrap().id, new_id);
    assert!(!app.worker_loaded_tokenizers.contains(&obsolete_id));
    server.abort();
}

/// Coexisting workers naming different sources keep the registered one, startup/operator entries
/// are never replaced, and dropping an unpublished guard cleans up side state.
#[tokio::test]
async fn replacement_spares_operator_startup_and_coexisting_worker_entries() {
    let (dir_a, dir_b) = (test_support::tokenizer_dir(), test_support::tokenizer_dir());
    let [source_a, source_b] = [&dir_a, &dir_b].map(|d| d.path().to_str().unwrap());

    // Coexisting workers: source_a stays while worker-a still names it.
    let workers = WorkerRegistry::new();
    workers
        .register(worker_naming(
            "grpc://a:1",
            "tokenizer_path",
            source_a,
            None,
        ))
        .unwrap();
    workers
        .register(worker_naming(
            "grpc://b:1",
            "tokenizer_path",
            source_b,
            None,
        ))
        .unwrap();
    let app = app_context(workers);
    let (id_a, _) = run_worker_step(&app, source_a, None, true).await.unwrap();
    let (id_b, _) = run_worker_step(&app, source_b, None, true).await.unwrap();
    assert_eq!(app.tokenizer_registry.get_by_name("m").unwrap().id, id_a);
    assert!(!app.worker_loaded_tokenizers.contains(&id_b));

    // Operator / startup entry (`for_worker: false`): never replaced even when no worker names it.
    let workers = WorkerRegistry::new();
    workers
        .register(worker_naming(
            "grpc://b:1",
            "tokenizer_path",
            source_b,
            None,
        ))
        .unwrap();
    let app = app_context(workers);
    let (op_id, _) = run_worker_step(&app, source_a, None, false).await.unwrap();
    let (worker_id, _) = run_worker_step(&app, source_b, None, true).await.unwrap();
    assert_eq!(app.tokenizer_registry.get_by_name("m").unwrap().id, op_id);
    assert!(!app.worker_loaded_tokenizers.contains(&worker_id));

    // Imported (mesh) worker serving the model: leaves replacement out of scope (main's behavior).
    let workers = WorkerRegistry::new();
    let mut mesh_spec = openai_protocol::worker::WorkerSpec::new("grpc://mesh:1");
    mesh_spec.connection_mode = ConnectionMode::Grpc;
    mesh_spec.models = openai_protocol::worker::WorkerModels::Single(Box::new(ModelCard::new("m")));
    mesh_spec
        .labels
        .insert("tokenizer_path".to_owned(), source_b.to_owned());
    workers.on_remote_worker_state(&smg_worker::registry::RemoteWorkerState {
        worker_id: "mesh-1".to_owned(),
        model_id: "m".to_owned(),
        url: mesh_spec.url.clone(),
        health: true,
        version: 1,
        spec: serde_json::to_vec(&mesh_spec).unwrap(),
    });
    let app_mesh = app_context(workers);
    let (mesh_old, _) = run_worker_step(&app_mesh, source_a, None, true)
        .await
        .unwrap();
    let (mesh_new, _) = run_worker_step(&app_mesh, source_b, None, true)
        .await
        .unwrap();
    assert_eq!(
        app_mesh.tokenizer_registry.get_by_name("m").unwrap().id,
        mesh_old
    );
    assert!(!app_mesh.worker_loaded_tokenizers.contains(&mesh_new));

    // UnpublishedGuard cleans up an unpublished ID and spares a published one.
    let cfg = Arc::new(MultimodalModelConfig::new(
        serde_json::json!({"model_type": "test"}),
        llm_multimodal::PreProcessorConfig::default(),
        None,
    ));
    app.multimodal_config_registry
        .insert("unpub".to_owned(), Arc::clone(&cfg));
    app.worker_loaded_tokenizers.insert("unpub".to_owned());
    app.multimodal_config_registry
        .insert("putback".to_owned(), Arc::clone(&cfg));
    app.worker_loaded_tokenizers.insert("putback".to_owned());
    app.multimodal_config_registry.insert(op_id.clone(), cfg);
    drop(UnpublishedGuard(&app, "unpub", true));
    drop(UnpublishedGuard(&app, "putback", false));
    drop(UnpublishedGuard(&app, &op_id, true));
    assert!(app.multimodal_config_registry.get("unpub").is_none());
    assert!(!app.worker_loaded_tokenizers.contains("unpub"));
    assert!(app.multimodal_config_registry.get("putback").is_some());
    assert!(app.worker_loaded_tokenizers.contains("putback"));
    assert!(app.multimodal_config_registry.get(&op_id).is_some());
}

/// Replacing a sole worker that had a card path `/a` and label `/b` with one without the card
/// path keeps `/a` serving while `/b` loads, then swaps to `/b`.
#[tokio::test]
async fn removing_a_sole_workers_card_override_serves_old_until_label_source_loads() {
    let dir_a = test_support::tokenizer_dir();
    let src_a = dir_a.path().to_str().unwrap();
    let served_b = bundle_of([(
        "tokenizer.json",
        std::fs::read_to_string(dir_a.path().join("tokenizer.json")).unwrap(),
    )]);
    let (asked, mut asked_rx) = mpsc::unbounded_channel();
    let gate = Arc::new(Notify::new());
    let (addr, server) = serve(CountingTokenizerEngine {
        calls: Arc::default(),
        bundle: Some(Arc::new(served_b)),
        expected_api_key: None,
        never_answers: None,
        recorded_id: Some((0, asked)),
        hold: Some(Arc::clone(&gate)),
    })
    .await;
    let url = format!("grpc://{addr}");

    let workers = WorkerRegistry::new();
    let with_override: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new(&url)
            .worker_type(WorkerType::Regular)
            .connection_mode(ConnectionMode::Grpc)
            .runtime_type(RuntimeType::TokenSpeed)
            .model(ModelCard::new("m").with_tokenizer_path(src_a))
            .label("tokenizer_path", "/label/b")
            .health_config(no_health_check())
            .status(WorkerStatus::Ready)
            .build(),
    );
    let wid = workers.register(with_override).unwrap();
    let app = app_context(workers);
    let (id_a, _) = run_worker_step(&app, src_a, None, true).await.unwrap();
    assert_eq!(
        app.tokenizer_registry.get_by_name("m").unwrap().source,
        src_a
    );

    assert!(app.worker_registry.replace(
        &wid,
        worker_naming(&url, "tokenizer_path", "/label/b", None),
    ));
    let load_b = run_worker_step(&app, "/label/b", None, true);
    let check_during_load = async {
        asked_rx.recv().await.unwrap();
        assert_eq!(app.tokenizer_registry.get_by_name("m").unwrap().id, id_a);
        assert_eq!(
            app.tokenizer_registry.get_by_name("m").unwrap().source,
            src_a
        );
        gate.notify_one();
    };
    let (res_b, ()) = tokio::join!(load_b, check_during_load);
    let (id_b, _) = res_b.unwrap();
    let entry = app.tokenizer_registry.get_by_name("m").unwrap();
    assert_eq!(entry.id, id_b);
    assert_eq!(entry.source, "/label/b");
    assert!(!app.worker_loaded_tokenizers.contains(&id_a));
    server.abort();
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
    let error = fetch_tokenizer_from_worker(&app_context(workers), "t", "m", None, 1)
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
) -> TokenizerEntry {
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
fn rendered(entry: &TokenizerEntry) -> String {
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

/// Two names that fetch the same files hold one tokenizer, though each fetch packs them anew.
/// Other bytes, another chat template or the remote-code policy make another tokenizer.
#[tokio::test]
async fn two_names_over_one_workers_files_hold_one_tokenizer() {
    let dir = test_support::tokenizer_dir();
    let template = dir.path().join("named.jinja");
    std::fs::write(&template, "named").unwrap();
    let tokenizer = std::fs::read_to_string(dir.path().join("tokenizer.json")).unwrap();
    let mut year = 2000;
    let mut packed = |model_type: &str| {
        year += 1;
        let config = format!(r#"{{"model_type": "{model_type}"}}"#);
        let files = [
            ("tokenizer.json", tokenizer.clone()),
            ("config.json", config),
        ];
        bundle_packed_in(year, files)
    };
    assert_ne!(packed("one").sha256, packed("one").sha256);
    let app_context = app_context(WorkerRegistry::new());
    let trusting = app_context_for_tests(
        RouterConfig {
            trust_remote_code: true,
            ..RouterConfig::default()
        },
        Arc::new(WorkerRegistry::new()),
    );
    let install = async |context: &AppContext, id: &str, bundle, template| {
        install_bundle(context, id, id, bundle, template)
            .await
            .unwrap()
    };

    let first = install(&app_context, "first", packed("one"), None).await;
    let second = install(&app_context, "second", packed("one"), None).await;
    assert!(Arc::ptr_eq(&first, &second));
    for id in ["first", "second"] {
        let config = app_context.multimodal_config_registry.get(id);
        assert!(config.is_some(), "{id} has the bundle's config");
    }

    let template = template.to_str();
    for apart in [
        install(&app_context, "bytes", packed("other"), None).await,
        install(&app_context, "template", packed("one"), template).await,
        install(&trusting, "policy", packed("one"), None).await,
    ] {
        assert!(!Arc::ptr_eq(&first, &apart));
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
    let mut unreadable = request("unreadable", dir.path());
    unreadable.for_worker = true;
    let mut context = WorkflowContext::new(
        WorkflowInstanceId::new(),
        create_tokenizer_workflow_data(unreadable, Arc::clone(&app_context)),
    );

    let error = LoadTokenizerStep
        .execute(&mut context)
        .await
        .expect_err("no worker serves a tokenizer")
        .to_string();

    assert!(error.contains("and remotely from worker"), "{error}");
}

/// A source that does not load fails a startup or operator load with the source's own error: no
/// worker is asked for its bundle, though one serves the name. A worker's own load takes it.
#[tokio::test]
async fn only_a_workers_load_falls_back_to_a_workers_bundle() {
    let missing = std::path::Path::new("/no/such/tokenizer");
    let dir = test_support::tokenizer_dir();
    let tokenizer = std::fs::read_to_string(dir.path().join("tokenizer.json")).unwrap();
    let calls = Arc::new(AtomicUsize::new(0));
    let bundle = Some(Arc::new(bundle_of([("tokenizer.json", tokenizer)])));
    let (addr, server) = spawn_tokenizer_engine(Arc::clone(&calls), bundle, None).await;
    let workers = WorkerRegistry::new();
    let worker = BasicWorkerBuilder::new(format!("grpc://{addr}"))
        .worker_type(WorkerType::Regular)
        .connection_mode(ConnectionMode::Grpc)
        .runtime_type(RuntimeType::TokenSpeed)
        .model(ModelCard::new("m"))
        .health_config(no_health_check())
        .status(WorkerStatus::Ready)
        .build();
    workers.register(Arc::new(worker)).unwrap();
    let app_context = app_context(workers);

    let mut operators = WorkflowContext::new(
        WorkflowInstanceId::new(),
        create_tokenizer_workflow_data(request("m", missing), Arc::clone(&app_context)),
    );
    let ended = LoadTokenizerStep.execute(&mut operators).await;
    let error = ended.expect_err("the source is not there").to_string();
    assert!(
        error.ends_with("File not found: /no/such/tokenizer"),
        "{error}"
    );
    assert_eq!(calls.load(Ordering::SeqCst), 0);
    assert!(!app_context.tokenizer_registry.contains("m"));

    let mut workers_own = request("m", missing);
    workers_own.for_worker = true;
    registered(&app_context, workers_own).await;
    server.abort();
    assert_eq!(calls.load(Ordering::SeqCst), 1);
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
    /// Set for an engine that takes `GetTokenizer`, says so here and never answers.
    never_answers: Option<mpsc::UnboundedSender<()>>,
    recorded_id: Option<(usize, mpsc::UnboundedSender<usize>)>,
    hold: Option<Arc<Notify>>,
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
        if let Some(gate) = &self.hold {
            gate.notified().await;
        }
        if let Some(asked) = &self.never_answers {
            let _ = asked.send(());
            return std::future::pending().await;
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
        recorded_id: None,
        hold: None,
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
            bundle: Some(Arc::clone(&bundle)),
            expected_api_key: None,
            never_answers: (status == Ready).then(|| asked.clone()),
            recorded_id: None,
            hold: None,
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
    let fetch = fetch_tokenizer_from_worker(&app_context, "t", "m", None, 1);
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

    let tokenizer = fetch_tokenizer_from_worker(&app_context(workers), "t", "m", None, 1)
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

    let tokenizer = fetch_tokenizer_from_worker(&app_context(workers), "t", "m", None, 1)
        .await
        .expect("failover to rank with valid key should succeed");

    server.abort();

    assert_eq!(tokenizer.token_to_id("hello"), Some(0));
    assert_eq!(calls.load(Ordering::SeqCst), 2);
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
            bundle: (!stalled).then(|| Arc::clone(&bundle)),
            expected_api_key: None,
            never_answers: stalled.then(|| stalled_tx.clone()),
            recorded_id: Some((idx, asked_tx.clone())),
            hold: None,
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

    let mut req = request("m", std::path::Path::new("/no/such/tokenizer"));
    req.for_worker = true;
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
    assert!(!failures.should_submit_ready_recovery("m", recovery.clone()));

    let retry =
        failures.finish_failed_load(&registry, &workers, "m", Some("j-a"), "a failed", |_| true);
    assert!(
        retry.is_none(),
        "Ready event after DELETE must not trigger reload when A fails"
    );
    assert_eq!(failures.get("m"), Some(TokenizerLoadFailure::Removed));
    assert!(failures.blocks_auto_reload("m"));
    assert!(!failures.should_submit_ready_recovery("m", recovery));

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
    assert!(!failures.should_submit_ready_recovery("m", rec_a.clone()));
    assert!(!failures.should_submit_ready_recovery("m", rec_b.clone()));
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
    assert!(!failures.should_submit_ready_recovery("m", rec_b.clone()));
    assert!(!failures.should_submit_ready_recovery("m", rec_a.clone()));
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

    assert!(!failures.should_submit_ready_recovery("m", rec_b.clone()));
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
    assert!(!failures.should_submit_ready_recovery("m", rec_a.clone()));
    assert!(!failures.should_submit_ready_recovery("m", rec_b.clone()));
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
    assert!(!failures.should_submit_ready_recovery("m", rec_a));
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
    assert!(!failures.should_submit_ready_recovery("m", rec.clone()));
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
    assert!(!failures.should_submit_ready_recovery("m", rec.clone()));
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
    assert!(!failures.should_submit_ready_recovery("m", rec));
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

fn warn_error_fields() -> (Arc<Mutex<Vec<String>>>, TestSubscriber) {
    use tracing_subscriber::layer::{Context, Layer};

    struct WarnErrors(Arc<Mutex<Vec<String>>>);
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

    let errors = Arc::new(Mutex::new(Vec::new()));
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
    assert!(!failures.should_submit_ready_recovery("m", rec.clone()));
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
    assert!(!failures.should_submit_ready_recovery("m", rec.clone()));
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
    assert!(!failures.should_submit_ready_recovery("m", rec.clone()));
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
    assert!(!failures.should_submit_ready_recovery("m", rec));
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
    assert!(!failures.should_submit_ready_recovery("m", rec1));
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
    assert!(!failures.should_submit_ready_recovery("m", rec2));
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
    assert!(!failures.should_submit_ready_recovery("m", rec3));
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

#[test]
fn should_submit_ready_recovery_replaces_sibling_no_source() {
    let failures = TokenizerLoadFailures::new();
    let registry = TokenizerRegistry::new();
    let workers = WorkerRegistry::new();
    let (worker_id, worker) = register_ready_grpc_worker(&workers, "grpc://no-src:30000", "m");
    let rec = PendingReadyRecovery {
        worker_id,
        worker: Arc::downgrade(&worker),
        candidate: ("/src/m".to_owned(), None),
    };

    assert!(!failures.blocks_no_source_reconcile("m"));
    assert!(failures.record("m", TokenizerLoadFailure::NoSource));
    assert!(failures.blocks_no_source_reconcile("m"));
    assert!(
        failures.should_submit_ready_recovery("m", rec.clone()),
        "a sourced worker going Ready must replace a sibling's NoSource"
    );

    failures.load_started_job("m", "j-1", ("/src/m".to_owned(), None));
    assert!(failures.blocks_no_source_reconcile("m"));
    assert!(failures.blocks_reconcile("m", "/src/m", None));
    assert!(!failures.blocks_reconcile("m", "/src/other", None));
    assert!(
        !failures.should_submit_reconcile("m", "/src/m", None, Some(rec.clone())),
        "reconcile must not submit a duplicate while the same candidate is in flight"
    );
    assert!(
        failures.should_submit_reconcile("m", "/src/other", None, Some(rec.clone())),
        "reconcile must still submit distinct candidates while another is in flight"
    );
    let (_handoff_id, cand) = failures
        .finish_failed_load(&registry, &workers, "m", Some("j-1"), "boom", |_| true)
        .expect("reconcile on standing Ready worker must queue one retry on failure");
    assert_eq!(cand, ("/src/m".to_owned(), None));

    note_tokenizer_removed(&failures, &workers, "m");
    assert!(failures.blocks_reconcile("m", "/src/m", None));
    assert!(failures.blocks_reconcile("m", "/src/other", None));
    assert!(!failures.should_submit_reconcile("m", "/src/m", None, Some(rec.clone())));
    assert!(
        !failures.should_submit_reconcile("m", "/src/other", None, Some(rec)),
        "removal must block reconcile even for a distinct source not in active_candidates"
    );
}

#[tokio::test]
async fn should_submit_reconcile_caps_lag_rearming_at_one_per_worker_per_failure_chain() {
    let failures = TokenizerLoadFailures::new();
    let registry = TokenizerRegistry::new();
    let workers = WorkerRegistry::new();
    let (w1, worker1) = register_ready_grpc_worker(&workers, "grpc://lag-cap-1:30000", "m");
    let (w2, worker2) = register_ready_grpc_worker(&workers, "grpc://lag-cap-2:30000", "m");
    let cand = ("/src/m".to_owned(), None);
    let rec1 = PendingReadyRecovery {
        worker_id: w1,
        worker: Arc::downgrade(&worker1),
        candidate: cand.clone(),
    };
    let rec2 = PendingReadyRecovery {
        worker_id: w2,
        worker: Arc::downgrade(&worker2),
        candidate: cand.clone(),
    };

    failures.load_started_job("m", "j-1", cand.clone());
    assert!(!failures.should_submit_reconcile("m", "/src/m", None, Some(rec1.clone())));
    let (h1, h1_cand) = failures
        .finish_failed_load(&registry, &workers, "m", Some("j-1"), "fail-1", |_| true)
        .expect("first lag during initial load must arm one retry");
    assert_eq!(h1_cand, cand);

    failures.load_started_job("m", &h1, cand.clone());
    assert!(!failures.should_submit_reconcile("m", "/src/m", None, Some(rec1.clone())));
    assert!(
        failures
            .finish_failed_load(&registry, &workers, "m", Some(&h1), "fail-2", |_| true)
            .is_none(),
        "second lag during handoff retry must not arm a third attempt for the same worker"
    );
    assert_eq!(
        failures.get("m"),
        Some(TokenizerLoadFailure::Failed("fail-2".to_owned()))
    );

    failures.load_started_job("m", "j-2", cand.clone());
    assert!(!failures.should_submit_reconcile("m", "/src/m", None, Some(rec1.clone())));
    let (h2, _) = failures
        .finish_failed_load(&registry, &workers, "m", Some("j-2"), "fail-3", |_| true)
        .expect("new failure chain after clear_flight must allow w1 to arm once again");
    failures.load_started_job("m", &h2, cand.clone());
    assert!(!failures.should_submit_reconcile("m", "/src/m", None, Some(rec1.clone())));
    assert!(!failures.should_submit_reconcile("m", "/src/m", None, Some(rec2.clone())));
    let (h3, _) = failures
        .finish_failed_load(&registry, &workers, "m", Some(&h2), "fail-4", |_| true)
        .expect("unconsumed sibling w2 must still get its one lag retry");
    failures.load_started_job("m", &h3, cand.clone());
    assert!(!failures.should_submit_reconcile("m", "/src/m", None, Some(rec1.clone())));
    assert!(!failures.should_submit_reconcile("m", "/src/m", None, Some(rec2)));
    assert!(
        failures
            .finish_failed_load(&registry, &workers, "m", Some(&h3), "fail-5", |_| true)
            .is_none(),
        "once both workers are consumed in the failure chain, a third lag must not arm another retry"
    );

    let cand_b = ("/src/b".to_owned(), None);
    let rec1_b = PendingReadyRecovery {
        candidate: cand_b.clone(),
        ..rec1.clone()
    };
    failures.load_started_job("m", "j-ok", cand.clone());
    failures.load_started_job("m", "j-sib", cand_b.clone());
    assert!(!failures.should_submit_reconcile("m", "/src/m", None, Some(rec1)));
    registry
        .load("j-ok", "m", "mock", || async {
            factory::create_tokenizer_with_chat_template("mock", None).map_err(|e| e.to_string())
        })
        .await
        .expect("load mock tokenizer");
    failures.finish_successful_load(&registry, &workers, "m", Some("j-ok"));
    assert!(registry.remove_by_id("j-ok").is_some());
    assert!(!failures.should_submit_reconcile("m", "/src/b", None, Some(rec1_b)));
    assert!(
        failures
            .finish_failed_load(&registry, &workers, "m", Some("j-sib"), "fail-sib", |_| {
                true
            })
            .is_some(),
        "successful load must clear consumed reconcile workers even with a sibling job in flight"
    );
}

#[test]
fn should_submit_reconcile_refreshes_replacement_instance_without_rearming_same_instance() {
    let failures = TokenizerLoadFailures::new();
    let registry = TokenizerRegistry::new();
    let workers = WorkerRegistry::new();
    let url = "grpc://replace-rec:30000";
    let (worker_id, original) = register_ready_grpc_worker(&workers, url, "m");
    let cand = ("/src/m".to_owned(), None);
    let rec_orig = PendingReadyRecovery {
        worker_id: worker_id.clone(),
        worker: Arc::downgrade(&original),
        candidate: cand.clone(),
    };
    let is_standing_ready = |r: &PendingReadyRecovery| {
        r.worker.upgrade().is_some_and(|w| {
            workers
                .get(&r.worker_id)
                .is_some_and(|s| Arc::ptr_eq(&s, &w) && s.status() == WorkerStatus::Ready)
        })
    };

    failures.load_started_job("m", "j-1", cand.clone());
    assert!(!failures.should_submit_reconcile("m", "/src/m", None, Some(rec_orig)));

    let replacement: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new(url)
            .model(ModelCard::new("m"))
            .connection_mode(ConnectionMode::Grpc)
            .health_config(no_health_check())
            .status(WorkerStatus::Pending)
            .build(),
    );
    assert!(workers.replace(&worker_id, Arc::clone(&replacement)));
    drop(original);
    assert_eq!(
        workers.get(&worker_id).map(|w| w.status()),
        Some(WorkerStatus::Ready),
        "replace inherits Ready under the same WorkerId"
    );

    let rec_repl = PendingReadyRecovery {
        worker_id: worker_id.clone(),
        worker: Arc::downgrade(&replacement),
        candidate: cand.clone(),
    };
    assert!(!failures.should_submit_reconcile("m", "/src/m", None, Some(rec_repl.clone())));
    let (h1, h1_cand) = failures
        .finish_failed_load(
            &registry,
            &workers,
            "m",
            Some("j-1"),
            "fail-1",
            is_standing_ready,
        )
        .expect("reconcile after replacement with same WorkerId must refresh pending recovery");
    assert_eq!(h1_cand, cand);

    failures.load_started_job("m", &h1, cand.clone());
    assert!(!failures.should_submit_reconcile("m", "/src/m", None, Some(rec_repl)));
    assert!(
        failures
            .finish_failed_load(
                &registry,
                &workers,
                "m",
                Some(&h1),
                "fail-2",
                is_standing_ready,
            )
            .is_none(),
        "same replacement instance must not re-arm its consumed retry"
    );
    assert_eq!(
        failures.get("m"),
        Some(TokenizerLoadFailure::Failed("fail-2".to_owned()))
    );

    // Also verify replacement refreshes even if another worker pruned the dead Weak slot first.
    let (sib_id, sib_worker) =
        register_ready_grpc_worker(&workers, "grpc://replace-sib:30000", "m");
    let rec_before_prune = PendingReadyRecovery {
        worker_id: worker_id.clone(),
        worker: Arc::downgrade(&replacement),
        candidate: cand.clone(),
    };
    failures.load_started_job("m", "j-2", cand.clone());
    assert!(!failures.should_submit_reconcile("m", "/src/m", None, Some(rec_before_prune)));

    let replacement2: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new(url)
            .model(ModelCard::new("m"))
            .connection_mode(ConnectionMode::Grpc)
            .health_config(no_health_check())
            .status(WorkerStatus::Pending)
            .build(),
    );
    assert!(workers.replace(&worker_id, Arc::clone(&replacement2)));
    drop(replacement);
    let rec_sib = PendingReadyRecovery {
        worker_id: sib_id.clone(),
        worker: Arc::downgrade(&sib_worker),
        candidate: cand.clone(),
    };
    assert!(!failures.should_submit_ready_recovery("m", rec_sib));
    workers.remove(&sib_id);

    let rec_repl2 = PendingReadyRecovery {
        worker_id,
        worker: Arc::downgrade(&replacement2),
        candidate: cand.clone(),
    };
    assert!(!failures.should_submit_reconcile("m", "/src/m", None, Some(rec_repl2)));
    let (_h2, h2_cand) = failures
        .finish_failed_load(
            &registry,
            &workers,
            "m",
            Some("j-2"),
            "fail-3",
            is_standing_ready,
        )
        .expect("replacement must still arm after a sibling pruned the dead prior Weak");
    assert_eq!(h2_cand, cand);
}

#[test]
fn delivered_ready_handoff_blocks_lag_rearming_for_same_worker() {
    let failures = TokenizerLoadFailures::new();
    let registry = TokenizerRegistry::new();
    let workers = WorkerRegistry::new();
    let (w1, worker1) = register_ready_grpc_worker(&workers, "grpc://delivered-lag:30000", "m");
    let cand = ("/src/m".to_owned(), None);
    let rec1 = PendingReadyRecovery {
        worker_id: w1,
        worker: Arc::downgrade(&worker1),
        candidate: cand.clone(),
    };

    failures.load_started_job("m", "j-1", cand.clone());
    assert!(!failures.should_submit_ready_recovery("m", rec1.clone()));
    let (h1, h1_cand) = failures
        .finish_failed_load(&registry, &workers, "m", Some("j-1"), "fail-1", |_| true)
        .expect("delivered Ready must queue one retry");
    assert_eq!(h1_cand, cand);

    failures.load_started_job("m", &h1, cand);
    assert!(!failures.should_submit_reconcile("m", "/src/m", None, Some(rec1)));
    assert!(
        failures
            .finish_failed_load(&registry, &workers, "m", Some(&h1), "fail-2", |_| true)
            .is_none(),
        "a lag walk during the handoff a delivered Ready consumed must not arm another retry"
    );
    assert_eq!(
        failures.get("m"),
        Some(TokenizerLoadFailure::Failed("fail-2".to_owned()))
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
    let mut req = request("bad-tekken-image", dir.path());
    req.for_worker = true;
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
    install_bundle(
        &app_context,
        "tok-failover",
        "mistralai/rejected-tekken",
        worker_bundle,
        None,
    )
    .await
    .expect("non-Tekken worker bundle installs cleanly");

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
