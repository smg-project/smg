//! `POST /flush_cache` clears flushed workers from cache-aware approximate trees and hash placements.

use std::sync::OnceLock;

use axum::{body::Body, http::StatusCode};
use engine_zmq_client::{mock_engine::MockEngine, protocol::handshake::EngineCoreReadyResponse};
use llm_tokenizer::registry::TokenizerRegistry;
use metrics_exporter_prometheus::{Matcher, PrometheusBuilder};
use openai_protocol::{
    model_card::ModelCard,
    worker::{ConnectionMode, HealthCheckConfig},
};
use smg_data_connector::{
    MemoryConversationItemStorage, MemoryConversationStorage, MemoryResponseStorage,
};
use smg_worker::{
    connection::engine::EngineConnection,
    identity::basic::{Worker, WorkerType},
    worker::FlushCacheResult,
};
use tokio::sync::watch;
use tower::ServiceExt;

use super::*;
use crate::{
    app_context::AppContext,
    config::{CacheIndexKind, PolicyConfig, RouterConfig, RoutingMode},
    kv_events::{
        event_monitor::KvEventMonitor,
        index_backend::{KvIndex, WorkerBlocks},
    },
    observability::{metrics::CACHE_AWARE_MATCH_RATIO_BUCKETS, selection_tag},
    policies::{
        CacheAwareConfig, CacheAwarePolicy, LoadBalancingPolicy, PolicyRegistry, SelectWorkerInfo,
    },
    routers::{
        common::{
            pair_index::PdWire,
            placement::{
                select_pair, select_single, tests::engine_registry, PlacementInputs, Stated,
            },
            snapshot::{RoutingPool, WorkerRegistry, WorkerRegistryExt},
        },
        gateway::Gateway,
        grpc::backend_client::BasicWorkerBuilder,
    },
    server::health::ProbeState,
};

async fn spawn_flush_stub(status: StatusCode) -> String {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let app = Router::new().route("/flush_cache", post(move || async move { status }));
    #[expect(
        clippy::disallowed_methods,
        reason = "test stub server lives for the duration of the test"
    )]
    spawn(async move {
        let _ = axum::serve(listener, app).await;
    });
    format!("http://{addr}")
}

fn http_worker(url: &str, model: &str, worker_type: WorkerType) -> Arc<dyn Worker> {
    Arc::new(
        BasicWorkerBuilder::new(url)
            .model(ModelCard::new(model))
            .worker_type(worker_type)
            .connection_mode(ConnectionMode::Http)
            .health_config(HealthCheckConfig {
                disable_health_check: true,
                ..Default::default()
            })
            .build(),
    )
}

fn context_with_policy(policy_registry: Arc<PolicyRegistry>) -> Arc<AppContext> {
    context_with_policy_rl(policy_registry, false)
}

fn context_with_policy_rl(
    policy_registry: Arc<PolicyRegistry>,
    rl_enabled: bool,
) -> Arc<AppContext> {
    let mut router_config = RouterConfig::default();
    router_config.rl.enabled = rl_enabled;
    Arc::new(
        AppContext::builder()
            .client(http_client())
            .tokenizer_registry(Arc::new(TokenizerRegistry::new()))
            .worker_registry(Arc::new(WorkerRegistry::new()))
            .policy_registry(policy_registry)
            .router_config(router_config)
            .response_storage(Arc::new(MemoryResponseStorage::new()))
            .conversation_storage(Arc::new(MemoryConversationStorage::new()))
            .conversation_item_storage(Arc::new(MemoryConversationItemStorage::new()))
            .worker_monitor(None)
            .worker_job_queue(Arc::new(OnceLock::new()))
            .workflow_engines(Arc::default())
            .mcp_orchestrator(Arc::new(OnceLock::new()))
            .build()
            .expect("app context"),
    )
}

fn app_of(context: Arc<AppContext>) -> Router {
    let gateway = Gateway::new(context.worker_registry.clone());
    let state = Arc::new(AppState {
        router: Arc::new(gateway),
        probe_state: ProbeState::new(context.inflight_tracker.clone()),
        context,
        admission_queue: None,
        gateway: None,
        mesh_handler: None,
        mesh_adapters: None,
        secret_sources: Default::default(),
        secrets: None,
    });
    build_app(
        state,
        AuthConfig::new(None),
        AuthConfig::new(None),
        None,
        1 << 20,
        vec![],
        vec![],
    )
    .expect("app")
}

async fn post_flush_cache(app: Router) -> StatusCode {
    app.oneshot(
        http::Request::post("/flush_cache")
            .body(Body::empty())
            .expect("request"),
    )
    .await
    .expect("response")
    .status()
}

async fn select_observing(
    policy: &Arc<dyn LoadBalancingPolicy>,
    workers: &[Arc<dyn Worker>],
    info: SelectWorkerInfo<'_>,
) -> (String, Option<&'static str>) {
    let recorder = PrometheusBuilder::new()
        .set_buckets_for_metric(
            Matcher::Full(String::from("smg_cache_aware_match_ratio")),
            CACHE_AWARE_MATCH_RATIO_BUCKETS,
        )
        .unwrap()
        .build_recorder();
    let handle = recorder.handle();
    let outcome = selection_tag::scope(async {
        let idx =
            ::metrics::with_local_recorder(&recorder, || policy.select_worker(workers, &info))
                .expect("selected worker");
        selection_tag::class_for(workers[idx].as_ref()).map(|class| class.outcome)
    })
    .await;
    (handle.render(), outcome)
}

fn assert_branch_metric(rendered: &str, branch: &str, count: usize) {
    let line = format!(
        "smg_cache_aware_policy_branch_total{{selection=\"cache-aware-default\",branch=\"{branch}\"}} {count}"
    );
    if count == 0 {
        assert!(
            !rendered
                .lines()
                .any(|entry| entry.contains(&format!("branch=\"{branch}\""))),
            "unexpected {branch} metric in:\n{rendered}"
        );
    } else {
        assert!(
            rendered.lines().any(|entry| entry == line),
            "missing `{line}` in:\n{rendered}"
        );
    }
}

#[tokio::test]
async fn classic_flush_cache_clears_approximate_tree_and_keeps_failed_worker() {
    let ok_url = spawn_flush_stub(StatusCode::OK).await;
    let fail_url = spawn_flush_stub(StatusCode::INTERNAL_SERVER_ERROR).await;

    let policy_config = PolicyConfig::CacheAware {
        cache_threshold: 0.3,
        balance_abs_threshold: 32,
        balance_rel_threshold: 1.1,
        eviction_interval_secs: 0,
        max_tree_size: 10_000,
        block_size: 16,
        balance_token_usage_threshold: 1.0,
        overload_token_usage_threshold: 1.0,
        overlap_decay: 0.0,
        selection_temperature: 0.0,
        cache_index: CacheIndexKind::Tree,
        cache_ttl_secs: Some(300),
        cache_boundaries: Vec::new(),
        selection_policy: None,
        selection_accounting_ttl_ms: 0,
        balance_prefix_margin_tokens: 0,
        balance_uncached_credit: false,
    };
    let policy_registry = Arc::new(PolicyRegistry::new(policy_config));
    // Mirror an emptied event-driven KV index so selection falls back to the approximate tree.
    let monitor = Arc::new(KvEventMonitor::new());
    monitor
        .indexers
        .insert("llama".to_string(), Arc::new(KvIndex::chain()));
    policy_registry.set_kv_event_monitor(Some(monitor));

    let context = context_with_policy(Arc::clone(&policy_registry));
    let ok_worker = http_worker(&ok_url, "llama", WorkerType::Regular);
    let fail_worker = http_worker(&fail_url, "llama", WorkerType::Regular);
    context
        .worker_registry
        .register(Arc::clone(&ok_worker))
        .unwrap();
    context
        .worker_registry
        .register(Arc::clone(&fail_worker))
        .unwrap();

    let policy = policy_registry.get_default_policy();
    let tokens_ok: Vec<u32> = (0..32).collect();
    let tokens_fail: Vec<u32> = (1000..1032).collect();
    let text_ok = "alpha system prompt for flushed worker";
    let text_fail = "omega system prompt for failed worker";

    let ok_slice = [Arc::clone(&ok_worker)];
    let fail_slice = [Arc::clone(&fail_worker)];
    policy.select_worker(
        &ok_slice,
        &SelectWorkerInfo {
            tokens: Some(&tokens_ok),
            ..Default::default()
        },
    );
    policy.select_worker(
        &ok_slice,
        &SelectWorkerInfo {
            request_text: Some(text_ok),
            ..Default::default()
        },
    );
    policy.select_worker(
        &fail_slice,
        &SelectWorkerInfo {
            tokens: Some(&tokens_fail),
            ..Default::default()
        },
    );
    policy.select_worker(
        &fail_slice,
        &SelectWorkerInfo {
            request_text: Some(text_fail),
            ..Default::default()
        },
    );

    let (before_rendered, before_outcome) = select_observing(
        &policy,
        &ok_slice,
        SelectWorkerInfo {
            tokens: Some(&tokens_ok),
            ..Default::default()
        },
    )
    .await;
    assert_branch_metric(&before_rendered, "tree_match", 1);
    assert_eq!(before_outcome, Some(selection_tag::DEEPEST_HOLDER));

    let status = post_flush_cache(app_of(context)).await;
    assert_eq!(status, StatusCode::PARTIAL_CONTENT);

    let (ok_tok_rendered, ok_tok_outcome) = select_observing(
        &policy,
        &ok_slice,
        SelectWorkerInfo {
            tokens: Some(&tokens_ok),
            ..Default::default()
        },
    )
    .await;
    assert_branch_metric(&ok_tok_rendered, "tree_match", 0);
    assert_branch_metric(&ok_tok_rendered, "expected_wait_fallback", 1);
    assert_eq!(ok_tok_outcome, Some(selection_tag::MISS));

    let (ok_txt_rendered, ok_txt_outcome) = select_observing(
        &policy,
        &ok_slice,
        SelectWorkerInfo {
            request_text: Some(text_ok),
            ..Default::default()
        },
    )
    .await;
    assert_branch_metric(&ok_txt_rendered, "tree_match", 0);
    assert_branch_metric(&ok_txt_rendered, "expected_wait_fallback", 1);
    assert_eq!(ok_txt_outcome, Some(selection_tag::MISS));

    let (fail_tok_rendered, fail_tok_outcome) = select_observing(
        &policy,
        &fail_slice,
        SelectWorkerInfo {
            tokens: Some(&tokens_fail),
            ..Default::default()
        },
    )
    .await;
    assert_branch_metric(&fail_tok_rendered, "tree_match", 1);
    assert_eq!(fail_tok_outcome, Some(selection_tag::DEEPEST_HOLDER));

    let (fail_txt_rendered, fail_txt_outcome) = select_observing(
        &policy,
        &fail_slice,
        SelectWorkerInfo {
            request_text: Some(text_fail),
            ..Default::default()
        },
    )
    .await;
    assert_branch_metric(&fail_txt_rendered, "tree_match", 1);
    assert_eq!(fail_txt_outcome, Some(selection_tag::DEEPEST_HOLDER));
}

#[tokio::test]
async fn classic_flush_cache_clears_pd_multi_model_and_hash_policies() {
    let ok_url = spawn_flush_stub(StatusCode::OK).await;
    let fail_url = spawn_flush_stub(StatusCode::INTERNAL_SERVER_ERROR).await;

    let policy_registry = Arc::new(PolicyRegistry::new(PolicyConfig::RoundRobin));
    let model_policy = policy_registry.on_worker_added("model-tree", Some("cache_aware"));
    let prefill_policy: Arc<dyn LoadBalancingPolicy> =
        Arc::new(CacheAwarePolicy::with_config(CacheAwareConfig {
            eviction_interval_secs: 0,
            block_size: 16,
            ..Default::default()
        }));
    let decode_hash_policy: Arc<dyn LoadBalancingPolicy> =
        Arc::new(CacheAwarePolicy::with_config(CacheAwareConfig {
            eviction_interval_secs: 0,
            cache_index: CacheIndexKind::Hash,
            cache_boundaries: vec![16],
            balance_abs_threshold: 32,
            ..Default::default()
        }));
    policy_registry.set_prefill_policy(Arc::clone(&prefill_policy));
    policy_registry.set_decode_policy(Arc::clone(&decode_hash_policy));

    let context = context_with_policy(Arc::clone(&policy_registry));
    let ok_worker = http_worker(&ok_url, "model-tree", WorkerType::Regular);
    let fail_worker = http_worker(&fail_url, "model-tree", WorkerType::Regular);
    let idle_peer = http_worker(
        "http://idle-peer.invalid:8000",
        "model-tree",
        WorkerType::Regular,
    );
    context
        .worker_registry
        .register(Arc::clone(&ok_worker))
        .unwrap();
    context
        .worker_registry
        .register(Arc::clone(&fail_worker))
        .unwrap();

    let tokens_ok: Vec<u32> = (0..32).collect();
    let tokens_fail: Vec<u32> = (2000..2032).collect();
    let ok_only = [Arc::clone(&ok_worker)];
    let fail_only = [Arc::clone(&fail_worker)];

    for policy in [&model_policy, &prefill_policy, &decode_hash_policy] {
        policy.select_worker(
            &ok_only,
            &SelectWorkerInfo {
                tokens: Some(&tokens_ok),
                ..Default::default()
            },
        );
        policy.select_worker(
            &fail_only,
            &SelectWorkerInfo {
                tokens: Some(&tokens_fail),
                ..Default::default()
            },
        );
    }

    ok_worker.increment_load();
    ok_worker.increment_load();
    fail_worker.increment_load();
    fail_worker.increment_load();
    let ok_and_idle = [Arc::clone(&ok_worker), Arc::clone(&idle_peer)];
    let fail_and_idle = [Arc::clone(&fail_worker), Arc::clone(&idle_peer)];
    assert_eq!(
        decode_hash_policy.select_worker(
            &ok_and_idle,
            &SelectWorkerInfo {
                tokens: Some(&tokens_ok),
                ..Default::default()
            },
        ),
        Some(0),
        "pre-flush hash placement must stick to ok_worker"
    );

    let status = post_flush_cache(app_of(context)).await;
    assert_eq!(status, StatusCode::PARTIAL_CONTENT);

    for (label, policy) in [("per-model", &model_policy), ("prefill", &prefill_policy)] {
        let (ok_rendered, ok_outcome) = select_observing(
            policy,
            &ok_only,
            SelectWorkerInfo {
                tokens: Some(&tokens_ok),
                ..Default::default()
            },
        )
        .await;
        assert_branch_metric(&ok_rendered, "tree_match", 0);
        assert_eq!(ok_outcome, Some(selection_tag::MISS), "{label} flushed");

        let (fail_rendered, fail_outcome) = select_observing(
            policy,
            &fail_only,
            SelectWorkerInfo {
                tokens: Some(&tokens_fail),
                ..Default::default()
            },
        )
        .await;
        assert_branch_metric(&fail_rendered, "tree_match", 1);
        assert_eq!(
            fail_outcome,
            Some(selection_tag::DEEPEST_HOLDER),
            "{label} failed"
        );
    }

    assert_eq!(
        decode_hash_policy.select_worker(
            &ok_and_idle,
            &SelectWorkerInfo {
                tokens: Some(&tokens_ok),
                ..Default::default()
            },
        ),
        Some(1),
        "flushed worker must lose its hash placement"
    );
    assert_eq!(
        decode_hash_policy.select_worker(
            &fail_and_idle,
            &SelectWorkerInfo {
                tokens: Some(&tokens_fail),
                ..Default::default()
            },
        ),
        Some(0),
        "failed worker must retain its hash placement"
    );
}

#[tokio::test]
async fn flush_cache_cleanup_join_error_returns_500_preserving_worker_outcomes() {
    let ok_result = FlushCacheResult {
        successful: vec!["http://w1:8000".to_string()],
        failed: vec![],
        total_workers: 1,
        http_workers: 1,
        grpc_workers: 0,
        zmq_workers: 0,
        message: "Successfully flushed cache on all 1 workers".to_string(),
    };
    let ok_response = finish_flush_cache(
        None,
        ok_result.clone(),
        &[],
        Some(tokio::task::spawn_blocking(|| {})),
    )
    .await;
    assert_eq!(ok_response.status(), StatusCode::OK);

    let panicked = tokio::task::spawn_blocking(|| panic!("simulated cleanup panic"));
    let response = finish_flush_cache(None, ok_result, &[], Some(panicked)).await;
    assert_eq!(response.status(), StatusCode::INTERNAL_SERVER_ERROR);
    let bytes = axum::body::to_bytes(response.into_body(), 1 << 20)
        .await
        .expect("body bytes");
    let body: serde_json::Value = serde_json::from_slice(&bytes).expect("json body");
    assert_eq!(body["status"], "error");
    assert_eq!(body["workers_flushed"], 1);
    assert_eq!(body["total_http_workers"], 1);
    assert_eq!(body["total_grpc_workers"], 0);
    assert_eq!(body["total_zmq_workers_skipped"], 0);
    assert_eq!(body["total_workers"], 1);
    assert!(
        body["cache_cleanup_error"]
            .as_str()
            .is_some_and(|err| err.contains("simulated cleanup panic")),
        "expected cleanup panic detail in {body}"
    );
    assert_eq!(body["successful"], serde_json::json!(["http://w1:8000"]));
    assert_eq!(body["failed"], serde_json::json!([]));

    let partial = FlushCacheResult {
        successful: vec!["http://w1:8000".to_string()],
        failed: vec![("http://w2:8000".to_string(), "timeout".to_string())],
        total_workers: 2,
        http_workers: 2,
        grpc_workers: 0,
        zmq_workers: 0,
        message: "Cache flush: 1 succeeded, 1 failed".to_string(),
    };
    let panicked = tokio::task::spawn_blocking(|| panic!("simulated partial panic"));
    let response = finish_flush_cache(None, partial, &[], Some(panicked)).await;
    assert_eq!(response.status(), StatusCode::INTERNAL_SERVER_ERROR);
    let bytes = axum::body::to_bytes(response.into_body(), 1 << 20)
        .await
        .expect("body bytes");
    let body: serde_json::Value = serde_json::from_slice(&bytes).expect("json body");
    assert_eq!(body["status"], "error");
    assert_eq!(body["workers_flushed"], 1);
    assert_eq!(body["total_http_workers"], 2);
    assert_eq!(body["total_grpc_workers"], 0);
    assert_eq!(body["total_zmq_workers_skipped"], 0);
    assert_eq!(body["total_workers"], 2);
    assert_eq!(body["successful"], serde_json::json!(["http://w1:8000"]));
    assert_eq!(
        body["failed"],
        serde_json::json!([{"worker": "http://w2:8000", "error": "timeout"}])
    );
}

#[tokio::test]
async fn classic_flush_cache_clears_optimistic_predictions_behind_populated_kv_index() {
    let ok_url = spawn_flush_stub(StatusCode::OK).await;
    let fail_url = spawn_flush_stub(StatusCode::INTERNAL_SERVER_ERROR).await;

    let policy_config = PolicyConfig::CacheAware {
        cache_threshold: 0.3,
        balance_abs_threshold: 32,
        balance_rel_threshold: 1.1,
        eviction_interval_secs: 0,
        max_tree_size: 10_000,
        block_size: 4,
        balance_token_usage_threshold: 1.0,
        overload_token_usage_threshold: 1.0,
        overlap_decay: 0.0,
        selection_temperature: 0.0,
        cache_index: CacheIndexKind::Tree,
        cache_ttl_secs: Some(300),
        cache_boundaries: Vec::new(),
        selection_policy: None,
        selection_accounting_ttl_ms: 60_000,
        balance_prefix_margin_tokens: 0,
        balance_uncached_credit: false,
    };
    let policy_registry = Arc::new(PolicyRegistry::new(policy_config));
    let monitor = Arc::new(KvEventMonitor::new());
    let indexer = Arc::new(KvIndex::chain());
    // Keep the event index non-empty on fail_url so selection stays on the event path.
    let worker_id = indexer.intern_worker(&fail_url).unwrap();
    let mut wb = WorkerBlocks::default();
    indexer
        .apply_stored(
            worker_id,
            &[kv_index::StoredBlock {
                seq_hash: kv_index::SequenceHash(1),
                content_hash: kv_index::compute_content_hash(&[90, 91, 92, 93]),
            }],
            None,
            &mut wb,
        )
        .unwrap();
    monitor.indexers.insert("llama".to_string(), indexer);
    policy_registry.set_kv_event_monitor(Some(monitor));

    let context = context_with_policy(Arc::clone(&policy_registry));
    let ok_worker = http_worker(&ok_url, "llama", WorkerType::Regular);
    let fail_worker = http_worker(&fail_url, "llama", WorkerType::Regular);
    context
        .worker_registry
        .register(Arc::clone(&ok_worker))
        .unwrap();
    context
        .worker_registry
        .register(Arc::clone(&fail_worker))
        .unwrap();

    let policy = policy_registry.get_default_policy();
    let tokens_ok = [1, 2, 3, 4, 5, 6, 7, 8];
    let ok_only = [Arc::clone(&ok_worker)];
    let both = [Arc::clone(&ok_worker), Arc::clone(&fail_worker)];
    policy.select_worker(
        &ok_only,
        &SelectWorkerInfo {
            tokens: Some(&tokens_ok),
            ..Default::default()
        },
    );
    ok_worker.increment_load();
    ok_worker.increment_load();
    assert_eq!(
        policy.select_worker(
            &both,
            &SelectWorkerInfo {
                tokens: Some(&tokens_ok),
                ..Default::default()
            },
        ),
        Some(0),
        "pre-flush prediction must steer to loaded ok_worker"
    );

    let status = post_flush_cache(app_of(context)).await;
    assert_eq!(status, StatusCode::PARTIAL_CONTENT);

    assert_eq!(
        policy.select_worker(
            &both,
            &SelectWorkerInfo {
                tokens: Some(&tokens_ok),
                ..Default::default()
            },
        ),
        Some(1),
        "post-flush request must pick idle peer instead of flushed ok_worker"
    );
}

#[tokio::test]
async fn flush_cache_redacts_worker_urls() {
    let ok_base = spawn_flush_stub(StatusCode::OK).await;
    let fail_base = spawn_flush_stub(StatusCode::INTERNAL_SERVER_ERROR).await;
    let ok_addr = ok_base.strip_prefix("http://").unwrap();
    let fail_addr = fail_base.strip_prefix("http://").unwrap();
    let ok_url = format!("http://user:oksecret@{ok_addr}?token=qok");
    let fail_url = format!("http://admin:failsecret@{fail_addr}?token=qfail");

    let context = context_with_policy(Arc::new(engine_registry()));
    let ok_worker = http_worker(&ok_url, "llama", WorkerType::Regular);
    let fail_worker = http_worker(&fail_url, "llama", WorkerType::Regular);
    context.worker_registry.register(ok_worker).unwrap();
    context.worker_registry.register(fail_worker).unwrap();

    let response = app_of(context)
        .oneshot(
            http::Request::post("/flush_cache")
                .body(Body::empty())
                .expect("request"),
        )
        .await
        .expect("response");
    assert_eq!(response.status(), StatusCode::PARTIAL_CONTENT);
    let bytes = axum::body::to_bytes(response.into_body(), 1 << 20)
        .await
        .expect("body bytes");
    let raw_text = String::from_utf8(bytes.to_vec()).expect("utf8");
    for secret in ["oksecret", "qok", "failsecret", "qfail"] {
        assert!(
            !raw_text.contains(secret),
            "206 response leaked `{secret}`: {raw_text}"
        );
    }
    let body: serde_json::Value = serde_json::from_str(&raw_text).expect("json");
    assert_eq!(
        body["successful"],
        serde_json::json!([format!("http://***@{ok_addr}")])
    );
    assert_eq!(
        body["failed"][0]["worker"],
        serde_json::json!(format!("http://***@{fail_addr}"))
    );
}

#[tokio::test]
async fn classic_flush_cache_clears_the_tree_of_a_worker_whose_url_holds_a_secret() {
    let ok_base = spawn_flush_stub(StatusCode::OK).await;
    let ok_addr = ok_base.strip_prefix("http://").unwrap();
    let ok_url = format!("http://user:oksecret@{ok_addr}?token=qok");

    let policy = gc_cache_aware_policy(CacheIndexKind::Tree, 16, Vec::new(), 0);
    let policy_registry = Arc::new(PolicyRegistry::new(policy));
    let context = context_with_policy(Arc::clone(&policy_registry));
    let ok_worker = http_worker(&ok_url, "llama", WorkerType::Regular);
    context
        .worker_registry
        .register(Arc::clone(&ok_worker))
        .unwrap();

    let policy = policy_registry.get_default_policy();
    let tokens_ok: Vec<u32> = (0..32).collect();
    let ok_only = [Arc::clone(&ok_worker)];
    policy.select_worker(
        &ok_only,
        &SelectWorkerInfo {
            tokens: Some(&tokens_ok),
            ..Default::default()
        },
    );

    assert_eq!(post_flush_cache(app_of(context)).await, StatusCode::OK);

    let (after_rendered, after_outcome) = select_observing(
        &policy,
        &ok_only,
        SelectWorkerInfo {
            tokens: Some(&tokens_ok),
            ..Default::default()
        },
    )
    .await;
    assert_branch_metric(&after_rendered, "tree_match", 0);
    assert_eq!(after_outcome, Some(selection_tag::MISS));
}

#[tokio::test]
async fn flush_cache_500_redacts_worker_urls_and_matches_206_shape() {
    let ok_base = spawn_flush_stub(StatusCode::OK).await;
    let fail_base = spawn_flush_stub(StatusCode::INTERNAL_SERVER_ERROR).await;
    let ok_addr = ok_base.strip_prefix("http://").unwrap();
    let fail_addr = fail_base.strip_prefix("http://").unwrap();
    let digit_host_url = "http://pebble@2130706433";
    let ok_url = format!("http://user:oksecret@{ok_addr}?token=qok");
    let fail_url = format!("http://admin:failsecret@{fail_addr}?token=qfail");

    let all_ok_registry = WorkerRegistry::new();
    all_ok_registry
        .register(Arc::new(
            BasicWorkerBuilder::new(digit_host_url)
                .model(ModelCard::new("llama"))
                .worker_type(WorkerType::Regular)
                .connection_mode(ConnectionMode::Http)
                .http_request_base_url(&ok_base)
                .health_config(HealthCheckConfig {
                    disable_health_check: true,
                    ..Default::default()
                })
                .build(),
        ))
        .unwrap();
    all_ok_registry
        .register(http_worker(&ok_url, "llama", WorkerType::Regular))
        .unwrap();

    let (all_ok, raw_keys) = WorkerManager::flush_cache_all_with_keys(&all_ok_registry).await;
    assert_eq!(raw_keys.len(), 2);
    assert!(raw_keys.iter().any(|u| u == digit_host_url));
    assert!(raw_keys.iter().any(|u| u == &ok_url));

    let panicked = tokio::task::spawn_blocking(|| panic!("simulated all-ok cleanup panic"));
    let response = finish_flush_cache(None, all_ok, &[], Some(panicked)).await;
    assert_eq!(response.status(), StatusCode::INTERNAL_SERVER_ERROR);
    let bytes = axum::body::to_bytes(response.into_body(), 1 << 20)
        .await
        .expect("body bytes");
    let raw_text = String::from_utf8(bytes.to_vec()).expect("utf8");
    for secret in ["pebble", "oksecret", "qok"] {
        assert!(
            !raw_text.contains(secret),
            "all-ok 500 response leaked `{secret}`: {raw_text}"
        );
    }
    let body: serde_json::Value = serde_json::from_str(&raw_text).expect("json");
    let mut successful: Vec<String> = serde_json::from_value(body["successful"].clone()).unwrap();
    successful.sort();
    let mut expected = vec![
        "http://***@2130706433".to_string(),
        format!("http://***@{ok_addr}"),
    ];
    expected.sort();
    assert_eq!(successful, expected);
    assert_eq!(body["failed"], serde_json::json!([]));

    let partial_registry = WorkerRegistry::new();
    partial_registry
        .register(http_worker(&ok_url, "llama", WorkerType::Regular))
        .unwrap();
    partial_registry
        .register(http_worker(&fail_url, "llama", WorkerType::Regular))
        .unwrap();
    let (partial, raw_keys) = WorkerManager::flush_cache_all_with_keys(&partial_registry).await;
    assert_eq!(raw_keys, vec![ok_url]);

    let panicked = tokio::task::spawn_blocking(|| panic!("simulated cleanup panic"));
    let response = finish_flush_cache(None, partial, &[], Some(panicked)).await;
    assert_eq!(response.status(), StatusCode::INTERNAL_SERVER_ERROR);
    let bytes = axum::body::to_bytes(response.into_body(), 1 << 20)
        .await
        .expect("body bytes");
    let raw_text = String::from_utf8(bytes.to_vec()).expect("utf8");
    for secret in ["oksecret", "qok", "failsecret", "qfail"] {
        assert!(
            !raw_text.contains(secret),
            "500 response leaked `{secret}`: {raw_text}"
        );
    }
    let body: serde_json::Value = serde_json::from_str(&raw_text).expect("json");
    assert_eq!(body["total_http_workers"], 2);
    assert_eq!(body["total_grpc_workers"], 0);
    assert_eq!(body["total_zmq_workers_skipped"], 0);
    assert_eq!(body["total_workers"], 2);
    assert_eq!(
        body["successful"],
        serde_json::json!([format!("http://***@{ok_addr}")])
    );
    assert_eq!(
        body["failed"][0]["worker"],
        serde_json::json!(format!("http://***@{fail_addr}"))
    );
}

#[tokio::test]
async fn flush_cache_redacts_digit_host_worker_removed_during_fan_out() {
    let policy_registry = Arc::new(engine_registry());
    let context = context_with_policy(policy_registry);
    let digit_host_url = "http://pebble@2130706433";
    let (removed_tx, removed_rx) = watch::channel(false);

    // Wait for the peer hook to drop digit_host_url from the registry before answering.
    let digit_listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let digit_addr = digit_listener.local_addr().unwrap();
    let digit_app = Router::new().route(
        "/flush_cache",
        post(move || {
            let mut rx = removed_rx.clone();
            async move {
                let _ = rx.wait_for(|&removed| removed).await;
                StatusCode::OK
            }
        }),
    );
    #[expect(
        clippy::disallowed_methods,
        reason = "test stub server lives for the duration of the test"
    )]
    spawn(async move {
        let _ = axum::serve(digit_listener, digit_app).await;
    });
    let digit_stub = format!("http://{digit_addr}");
    context
        .worker_registry
        .register(Arc::new(
            BasicWorkerBuilder::new(digit_host_url)
                .model(ModelCard::new("llama"))
                .worker_type(WorkerType::Regular)
                .connection_mode(ConnectionMode::Http)
                .http_request_base_url(&digit_stub)
                .health_config(HealthCheckConfig {
                    disable_health_check: true,
                    ..Default::default()
                })
                .build(),
        ))
        .unwrap();

    let registry_for_hook = Arc::clone(&context.worker_registry);
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let app = Router::new().route(
        "/flush_cache",
        post(move || {
            let registry = Arc::clone(&registry_for_hook);
            let tx = removed_tx.clone();
            async move {
                assert!(
                    registry.remove_by_url(digit_host_url).is_some(),
                    "digit-host worker should still be registered when fan-out starts"
                );
                let _ = tx.send(true);
                StatusCode::INTERNAL_SERVER_ERROR
            }
        }),
    );
    #[expect(
        clippy::disallowed_methods,
        reason = "test stub server lives for the duration of the test"
    )]
    spawn(async move {
        let _ = axum::serve(listener, app).await;
    });
    let hook_url = format!("http://{addr}");
    context
        .worker_registry
        .register(http_worker(&hook_url, "llama", WorkerType::Regular))
        .unwrap();

    let response = app_of(Arc::clone(&context))
        .oneshot(
            http::Request::post("/flush_cache")
                .body(Body::empty())
                .expect("request"),
        )
        .await
        .expect("response");
    assert_eq!(response.status(), StatusCode::PARTIAL_CONTENT);
    assert!(
        context.worker_registry.get_by_url(digit_host_url).is_none(),
        "digit-host worker must be removed during fan-out"
    );
    let bytes = axum::body::to_bytes(response.into_body(), 1 << 20)
        .await
        .expect("body bytes");
    let raw_text = String::from_utf8(bytes.to_vec()).expect("utf8");
    assert!(
        !raw_text.contains("pebble"),
        "206 response leaked `pebble` after mid-fan-out removal: {raw_text}"
    );
    let body: serde_json::Value = serde_json::from_str(&raw_text).expect("json");
    assert_eq!(
        body["successful"],
        serde_json::json!(["http://***@2130706433"])
    );
    assert_eq!(body["failed"][0]["worker"], serde_json::json!(hook_url));
}

fn gc_cache_aware_policy(
    cache_index: CacheIndexKind,
    block_size: usize,
    cache_boundaries: Vec<usize>,
    selection_accounting_ttl_ms: u64,
) -> PolicyConfig {
    PolicyConfig::CacheAware {
        cache_threshold: 0.3,
        balance_abs_threshold: 32,
        balance_rel_threshold: 1.1,
        eviction_interval_secs: 0,
        max_tree_size: 10_000,
        block_size,
        balance_token_usage_threshold: 1.0,
        overload_token_usage_threshold: 1.0,
        overlap_decay: 0.0,
        selection_temperature: 0.0,
        cache_index,
        cache_ttl_secs: Some(300),
        cache_boundaries,
        selection_policy: None,
        selection_accounting_ttl_ms,
        balance_prefix_margin_tokens: 0,
        balance_uncached_credit: false,
    }
}

async fn gc_context(mode: RoutingMode, policy: PolicyConfig) -> Arc<AppContext> {
    gc_context_rl(mode, policy, false).await
}

async fn gc_context_rl(
    mode: RoutingMode,
    policy: PolicyConfig,
    rl_enabled: bool,
) -> Arc<AppContext> {
    let mut config = RouterConfig {
        mode,
        policy,
        grand_central: true,
        ..RouterConfig::default()
    };
    config.health_check.disable_health_check = true;
    config.rl.enabled = rl_enabled;
    Arc::new(
        AppContext::from_config(config, 30, None, None)
            .await
            .expect("grand central app context"),
    )
}

fn pick_single_url(context: &AppContext, model: &str, inputs: PlacementInputs<'_>) -> String {
    select_single(
        &context.worker_registry,
        &context.policy_registry,
        model,
        RoutingPool::HttpRegular,
        None,
        inputs,
        Stated::nothing,
    )
    .expect("selected worker")
    .into_worker()
    .url()
    .to_owned()
}

fn pick_pair_prefill_url(context: &AppContext, model: &str, tokens: &[u32]) -> String {
    let snapshot = context.worker_registry.get_routing_snapshot(model);
    let pairs = snapshot.pd_pairs(PdWire::Http, context.policy_registry.pd_pairing_mode());
    select_pair(
        &context.worker_registry,
        &context.policy_registry,
        model,
        &pairs,
        None,
        None,
        PlacementInputs {
            tokens: Some(tokens),
            ..Default::default()
        },
        Stated::nothing,
        None,
    )
    .expect("selected pair")
    .prefill
    .worker()
    .url()
    .to_owned()
}

async fn settle_engine_membership() {
    for _ in 0..4 {
        tokio::task::yield_now().await;
    }
}

#[tokio::test]
async fn grand_central_flush_cache_clears_lent_trees_and_keeps_failed_worker() {
    let ok_url = spawn_flush_stub(StatusCode::OK).await;
    let fail_url = spawn_flush_stub(StatusCode::INTERNAL_SERVER_ERROR).await;

    let policy = gc_cache_aware_policy(CacheIndexKind::Tree, 16, Vec::new(), 0);
    let context = gc_context(
        RoutingMode::Regular {
            worker_urls: vec![],
        },
        policy,
    )
    .await;
    context
        .kv_event_monitor
        .as_ref()
        .expect("kv monitor")
        .indexers
        .insert("llama".to_string(), Arc::new(KvIndex::chain()));

    let ok_worker = http_worker(&ok_url, "llama", WorkerType::Regular);
    let fail_worker = http_worker(&fail_url, "llama", WorkerType::Regular);
    context
        .worker_registry
        .register(Arc::clone(&ok_worker))
        .unwrap();
    context
        .worker_registry
        .register(Arc::clone(&fail_worker))
        .unwrap();
    settle_engine_membership().await;

    let tokens_ok: Vec<u32> = (0..32).collect();
    let tokens_fail: Vec<u32> = (1000..1032).collect();
    let text_ok = "alpha system prompt for flushed grand central worker";
    let text_fail = "omega system prompt for failed grand central worker";

    fail_worker.increment_load();
    fail_worker.increment_load();
    assert_eq!(
        pick_single_url(
            &context,
            "llama",
            PlacementInputs {
                tokens: Some(&tokens_ok),
                ..Default::default()
            },
        ),
        ok_url
    );
    assert_eq!(
        pick_single_url(
            &context,
            "llama",
            PlacementInputs {
                text: Some(text_ok),
                ..Default::default()
            },
        ),
        ok_url
    );
    fail_worker.decrement_load();
    fail_worker.decrement_load();

    ok_worker.increment_load();
    ok_worker.increment_load();
    assert_eq!(
        pick_single_url(
            &context,
            "llama",
            PlacementInputs {
                tokens: Some(&tokens_fail),
                ..Default::default()
            },
        ),
        fail_url
    );
    assert_eq!(
        pick_single_url(
            &context,
            "llama",
            PlacementInputs {
                text: Some(text_fail),
                ..Default::default()
            },
        ),
        fail_url
    );

    assert_eq!(
        pick_single_url(
            &context,
            "llama",
            PlacementInputs {
                tokens: Some(&tokens_ok),
                ..Default::default()
            },
        ),
        ok_url,
        "pre-flush token tree hit must steer to loaded ok_worker"
    );
    assert_eq!(
        pick_single_url(
            &context,
            "llama",
            PlacementInputs {
                text: Some(text_ok),
                ..Default::default()
            },
        ),
        ok_url,
        "pre-flush string tree hit must steer to loaded ok_worker"
    );

    let status = post_flush_cache(app_of(Arc::clone(&context))).await;
    assert_eq!(status, StatusCode::PARTIAL_CONTENT);

    let trees = context
        .policy_registry
        .lent_trees()
        .expect("lent trees initialized");
    assert!(
        !trees
            .token_tree("llama")
            .get_tenant_token_counts()
            .contains_key(&ok_url),
        "flushed worker must leave lent token tree"
    );
    assert!(
        trees
            .token_tree("llama")
            .get_tenant_token_counts()
            .contains_key(&fail_url),
        "failed worker must remain in lent token tree"
    );
    assert!(
        !trees
            .string_tree("llama")
            .get_tenant_char_count()
            .contains_key(&ok_url),
        "flushed worker must leave lent string tree"
    );
    assert!(
        trees
            .string_tree("llama")
            .get_tenant_char_count()
            .contains_key(&fail_url),
        "failed worker must remain in lent string tree"
    );

    assert_eq!(
        pick_single_url(
            &context,
            "llama",
            PlacementInputs {
                tokens: Some(&tokens_ok),
                ..Default::default()
            },
        ),
        fail_url,
        "post-flush token request must fall back to idle fail_worker"
    );
    assert_eq!(
        pick_single_url(
            &context,
            "llama",
            PlacementInputs {
                text: Some(text_ok),
                ..Default::default()
            },
        ),
        fail_url,
        "post-flush text request must fall back to idle fail_worker"
    );

    ok_worker.decrement_load();
    ok_worker.decrement_load();
    fail_worker.increment_load();
    fail_worker.increment_load();
    assert_eq!(
        pick_single_url(
            &context,
            "llama",
            PlacementInputs {
                tokens: Some(&tokens_fail),
                ..Default::default()
            },
        ),
        fail_url,
        "failed worker must retain token tree affinity"
    );
    assert_eq!(
        pick_single_url(
            &context,
            "llama",
            PlacementInputs {
                text: Some(text_fail),
                ..Default::default()
            },
        ),
        fail_url,
        "failed worker must retain string tree affinity"
    );
    assert_eq!(context.policy_registry.classic_made_or_asked(), 0);
}

async fn spawn_rl_stub(status: StatusCode) -> String {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let reply = move || async move {
        let body = serde_json::json!({"success": status.is_success()});
        (status, Json(body))
    };
    let app = Router::new()
        .route("/flush_cache", get(reply).post(reply))
        .route("/update_weights_from_disk", post(reply))
        .route("/update_weights_from_distributed", post(reply))
        .route("/release_memory_occupation", post(reply))
        .route("/sleep", post(reply))
        .route("/reset_prefix_cache", post(reply));
    #[expect(clippy::disallowed_methods, reason = "test stub server")]
    spawn(async move {
        let _ = axum::serve(listener, app).await;
    });
    format!("http://{addr}")
}

async fn post_rl(app: Router, uri: &str, body: &str) -> StatusCode {
    let req = http::Request::post(uri)
        .header("content-type", "application/json")
        .body(Body::from(body.to_owned()))
        .expect("request");
    app.oneshot(req).await.expect("response").status()
}

fn pick_tokens(context: &AppContext, tokens: &[u32]) -> String {
    let inputs = PlacementInputs {
        tokens: Some(tokens),
        ..Default::default()
    };
    pick_single_url(context, "llama", inputs)
}

async fn seed_gc_pair(a_url: &str, b_url: &str) -> (Arc<AppContext>, Vec<u32>) {
    let policy = gc_cache_aware_policy(CacheIndexKind::Tree, 16, Vec::new(), 0);
    let mode = RoutingMode::Regular {
        worker_urls: vec![],
    };
    let ctx = gc_context_rl(mode, policy, true).await;
    let (w_a, w_b) = (
        http_worker(a_url, "llama", WorkerType::Regular),
        http_worker(b_url, "llama", WorkerType::Regular),
    );
    ctx.worker_registry.register(Arc::clone(&w_a)).unwrap();
    ctx.worker_registry.register(Arc::clone(&w_b)).unwrap();
    settle_engine_membership().await;
    let (tok_a, tok_b): (Vec<u32>, Vec<u32>) = ((0..32).collect(), (1000..1032).collect());
    for _ in 0..2 {
        w_b.increment_load();
    }
    assert_eq!(pick_tokens(&ctx, &tok_a), a_url);
    for _ in 0..2 {
        w_b.decrement_load();
        w_a.increment_load();
    }
    assert_eq!(pick_tokens(&ctx, &tok_b), b_url);
    assert_eq!(pick_tokens(&ctx, &tok_a), a_url);
    (ctx, tok_a)
}

#[tokio::test]
async fn rl_fanout_flush_cache_clears_grand_central_and_keeps_failed_worker() {
    let ok_url = spawn_rl_stub(StatusCode::OK).await;
    let fail_url = spawn_rl_stub(StatusCode::INTERNAL_SERVER_ERROR).await;
    let (ctx, tok_ok) = seed_gc_pair(&ok_url, &fail_url).await;
    let tree = ctx
        .policy_registry
        .lent_trees()
        .unwrap()
        .token_tree("llama");
    let fail_before = tree.get_tenant_token_counts()[&fail_url];

    let uri = "/v1/rl/engine/flush_cache?selector=model%3Dllama";
    assert_eq!(
        post_rl(app_of(Arc::clone(&ctx)), uri, "{}").await,
        StatusCode::MULTI_STATUS
    );
    let counts = tree.get_tenant_token_counts();
    assert!(
        !counts.contains_key(&ok_url),
        "flushed worker must leave tree"
    );
    assert_eq!(
        counts.get(&fail_url),
        Some(&fail_before),
        "failed worker must retain its exact pre-flush token count"
    );
    assert_eq!(
        pick_tokens(&ctx, &tok_ok),
        fail_url,
        "RL fan-out flush_cache must drop flushed worker's Grand Central prefix affinity"
    );
}

#[tokio::test]
async fn rl_update_weights_clears_targeted_worker_unless_flush_cache_false() {
    let a_url = spawn_rl_stub(StatusCode::OK).await;
    let b_url = spawn_rl_stub(StatusCode::OK).await;
    let (gc, tok_a) = seed_gc_pair(&a_url, &b_url).await;
    let tree = gc.policy_registry.lent_trees().unwrap().token_tree("llama");
    let b_before = tree.get_tenant_token_counts()[&b_url];
    let id_a = gc.worker_registry.get_id_by_url(&a_url).unwrap();
    let uri = format!(
        "/v1/rl/workers/{}/engine/update_weights_from_disk",
        id_a.as_str()
    );

    let no_flush = r#"{"model_path":"/m","flush_cache":false}"#;
    let omitted = r#"{"model_path":"/m","weight_version":"42"}"#;
    let with_flush = r#"{"model_path":"/m","flush_cache":true}"#;
    assert_eq!(
        post_rl(app_of(Arc::clone(&gc)), &uri, no_flush).await,
        StatusCode::OK
    );
    assert_eq!(
        pick_tokens(&gc, &tok_a),
        a_url,
        "flush_cache: false must keep prefix affinity"
    );
    assert_eq!(
        post_rl(app_of(Arc::clone(&gc)), &uri, omitted).await,
        StatusCode::OK
    );
    let counts = tree.get_tenant_token_counts();
    assert!(
        !counts.contains_key(&a_url),
        "omitted flush_cache must clear targeted Grand Central worker"
    );
    assert_eq!(
        counts.get(&b_url),
        Some(&b_before),
        "untargeted worker must retain its exact pre-flush token count"
    );
    assert_eq!(
        pick_tokens(&gc, &tok_a),
        b_url,
        "omitted flush_cache must drop Grand Central prefix affinity"
    );

    let reg = Arc::new(PolicyRegistry::new(gc_cache_aware_policy(
        CacheIndexKind::Tree,
        16,
        Vec::new(),
        0,
    )));
    let classic = context_with_policy_rl(Arc::clone(&reg), true);
    let (w_a, w_b) = (
        http_worker(&a_url, "llama", WorkerType::Regular),
        http_worker(&b_url, "llama", WorkerType::Regular),
    );
    classic.worker_registry.register(Arc::clone(&w_a)).unwrap();
    classic.worker_registry.register(Arc::clone(&w_b)).unwrap();
    let policy = reg.get_default_policy();
    policy.select_worker(
        &[w_a],
        &SelectWorkerInfo {
            request_text: Some("classic a"),
            ..Default::default()
        },
    );
    policy.select_worker(
        &[w_b],
        &SelectWorkerInfo {
            request_text: Some("classic b"),
            ..Default::default()
        },
    );
    let id_c = classic.worker_registry.get_id_by_url(&a_url).unwrap();
    let c_uri = format!(
        "/v1/rl/workers/{}/engine/update_weights_from_disk",
        id_c.as_str()
    );
    assert_eq!(
        post_rl(app_of(Arc::clone(&classic)), &c_uri, with_flush).await,
        StatusCode::OK
    );
    let tree = policy
        .as_any()
        .downcast_ref::<CacheAwarePolicy>()
        .unwrap()
        .string_tree("llama")
        .unwrap();
    let counts = tree.get_tenant_char_count();
    assert!(
        !counts.contains_key(&a_url),
        "targeted classic worker must be cleared"
    );
    assert!(
        counts.contains_key(&b_url),
        "untargeted classic worker must stay cached"
    );
}

#[tokio::test]
async fn rl_release_sleep_and_reset_clear_grand_central_and_classic_caches() {
    let ok_url = spawn_rl_stub(StatusCode::OK).await;
    let peer_url = spawn_rl_stub(StatusCode::OK).await;
    let fail_url = spawn_rl_stub(StatusCode::INTERNAL_SERVER_ERROR).await;

    let (gc, tok_a) = seed_gc_pair(&ok_url, &peer_url).await;
    let tree = gc.policy_registry.lent_trees().unwrap().token_tree("llama");
    let peer_before = tree.get_tenant_token_counts()[&peer_url];
    let id_a = gc.worker_registry.get_id_by_url(&ok_url).unwrap();
    let rel_uri = format!(
        "/v1/rl/workers/{}/engine/release_memory_occupation",
        id_a.as_str()
    );
    assert_eq!(
        post_rl(app_of(Arc::clone(&gc)), &rel_uri, r#"{"tags":["weights"]}"#).await,
        StatusCode::OK
    );
    assert_eq!(
        pick_tokens(&gc, &tok_a),
        ok_url,
        "weights-only release_memory_occupation must keep prefix affinity"
    );
    assert_eq!(
        post_rl(
            app_of(Arc::clone(&gc)),
            &rel_uri,
            r#"{"tags":["kv_cache"]}"#,
        )
        .await,
        StatusCode::OK
    );
    let counts = tree.get_tenant_token_counts();
    assert!(
        !counts.contains_key(&ok_url),
        "kv_cache release_memory_occupation must clear targeted worker"
    );
    assert_eq!(
        counts.get(&peer_url),
        Some(&peer_before),
        "untargeted worker must retain its exact token count"
    );
    assert_eq!(
        pick_tokens(&gc, &tok_a),
        peer_url,
        "release_memory_occupation must drop targeted worker affinity"
    );

    let (gc_sleep, tok_sleep) = seed_gc_pair(&ok_url, &fail_url).await;
    let sleep_tree = gc_sleep
        .policy_registry
        .lent_trees()
        .unwrap()
        .token_tree("llama");
    let fail_before = sleep_tree.get_tenant_token_counts()[&fail_url];
    let id_sleep = gc_sleep.worker_registry.get_id_by_url(&ok_url).unwrap();
    assert_eq!(
        post_rl(
            app_of(Arc::clone(&gc_sleep)),
            &format!("/v1/rl/workers/{}/engine/sleep?level=0", id_sleep.as_str()),
            "",
        )
        .await,
        StatusCode::OK
    );
    assert_eq!(
        pick_tokens(&gc_sleep, &tok_sleep),
        ok_url,
        "sleep level=0 must keep prefix affinity"
    );
    assert_eq!(
        post_rl(
            app_of(Arc::clone(&gc_sleep)),
            "/v1/rl/engine/sleep?selector=model%3Dllama&level=1",
            "",
        )
        .await,
        StatusCode::MULTI_STATUS
    );
    let counts = sleep_tree.get_tenant_token_counts();
    assert!(
        !counts.contains_key(&ok_url),
        "sleep level=1 fan-out must clear succeeded worker"
    );
    assert_eq!(
        counts.get(&fail_url),
        Some(&fail_before),
        "failed worker must retain its exact token count on partial sleep fan-out"
    );
    assert_eq!(pick_tokens(&gc_sleep, &tok_sleep), fail_url);

    let (gc_reset, tok_reset) = seed_gc_pair(&ok_url, &peer_url).await;
    let reset_tree = gc_reset
        .policy_registry
        .lent_trees()
        .unwrap()
        .token_tree("llama");
    let reset_peer_before = reset_tree.get_tenant_token_counts()[&peer_url];
    let id_reset = gc_reset.worker_registry.get_id_by_url(&ok_url).unwrap();
    assert_eq!(
        post_rl(
            app_of(Arc::clone(&gc_reset)),
            &format!(
                "/v1/rl/workers/{}/engine/reset_prefix_cache",
                id_reset.as_str()
            ),
            "",
        )
        .await,
        StatusCode::OK
    );
    let counts = reset_tree.get_tenant_token_counts();
    assert!(
        !counts.contains_key(&ok_url),
        "reset_prefix_cache must clear targeted Grand Central worker"
    );
    assert_eq!(counts.get(&peer_url), Some(&reset_peer_before));
    assert_eq!(pick_tokens(&gc_reset, &tok_reset), peer_url);

    for (route, body) in [
        ("release_memory_occupation", "{}"),
        ("sleep?level=2", ""),
        ("reset_prefix_cache", ""),
    ] {
        let reg = Arc::new(PolicyRegistry::new(gc_cache_aware_policy(
            CacheIndexKind::Tree,
            16,
            Vec::new(),
            0,
        )));
        let classic = context_with_policy_rl(Arc::clone(&reg), true);
        let (w_a, w_b) = (
            http_worker(&ok_url, "llama", WorkerType::Regular),
            http_worker(&peer_url, "llama", WorkerType::Regular),
        );
        classic.worker_registry.register(Arc::clone(&w_a)).unwrap();
        classic.worker_registry.register(Arc::clone(&w_b)).unwrap();
        let policy = reg.get_default_policy();
        policy.select_worker(
            &[w_a],
            &SelectWorkerInfo {
                request_text: Some("classic a"),
                ..Default::default()
            },
        );
        policy.select_worker(
            &[w_b],
            &SelectWorkerInfo {
                request_text: Some("classic b"),
                ..Default::default()
            },
        );
        let id_c = classic.worker_registry.get_id_by_url(&ok_url).unwrap();
        let uri = format!("/v1/rl/workers/{}/engine/{route}", id_c.as_str());
        assert_eq!(
            post_rl(app_of(Arc::clone(&classic)), &uri, body).await,
            StatusCode::OK,
            "{route}"
        );
        let tree = policy
            .as_any()
            .downcast_ref::<CacheAwarePolicy>()
            .unwrap()
            .string_tree("llama")
            .unwrap();
        let counts = tree.get_tenant_char_count();
        assert!(
            !counts.contains_key(&ok_url),
            "classic worker must be cleared by {route}"
        );
        assert!(
            counts.contains_key(&peer_url),
            "untargeted classic worker must stay cached after {route}"
        );
    }
}

async fn spawn_parking_rl_stub() -> (String, Arc<tokio::sync::Notify>) {
    use std::future::pending;

    use tokio::{net::TcpListener, sync::Notify};

    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let arrived = Arc::new(Notify::new());
    let park = {
        let arrived = Arc::clone(&arrived);
        move || {
            let arrived = Arc::clone(&arrived);
            async move {
                arrived.notify_one();
                pending::<(StatusCode, Json<serde_json::Value>)>().await
            }
        }
    };
    let app = Router::new()
        .route("/flush_cache", get(park.clone()).post(park.clone()))
        .route("/update_weights_from_disk", post(park));
    #[expect(clippy::disallowed_methods, reason = "test stub server")]
    spawn(async move {
        let _ = axum::serve(listener, app).await;
    });
    (format!("http://{addr}"), arrived)
}

#[tokio::test]
async fn rl_inflight_cancel_clears_grand_central_prefix_tree_for_single_and_fanout() {
    use tokio::time::Instant as TokioInstant;

    let (a_url, a_arrived) = spawn_parking_rl_stub().await;
    let b_url = spawn_rl_stub(StatusCode::INTERNAL_SERVER_ERROR).await;
    let (gc, tok_a) = seed_gc_pair(&a_url, &b_url).await;
    let tree = gc.policy_registry.lent_trees().unwrap().token_tree("llama");
    let b_before = tree.get_tenant_token_counts()[&b_url];
    let id_a = gc.worker_registry.get_id_by_url(&a_url).unwrap();
    let single_uri = format!(
        "/v1/rl/workers/{}/engine/update_weights_from_disk",
        id_a.as_str()
    );

    let mut single_fut = Box::pin(post_rl(
        app_of(Arc::clone(&gc)),
        &single_uri,
        r#"{"model_path":"/m"}"#,
    ));
    tokio::select! {
        _ = &mut single_fut => panic!("parking refit must stay pending"),
        () = a_arrived.notified() => {}
    }
    drop(single_fut);

    let deadline = TokioInstant::now() + Duration::from_secs(5);
    while tree.get_tenant_token_counts().contains_key(&a_url) {
        assert!(
            TokioInstant::now() < deadline,
            "cancelled in-flight single-worker RL refit must clear Grand Central prefix tree"
        );
        tokio::task::yield_now().await;
    }
    assert_eq!(
        tree.get_tenant_token_counts().get(&b_url),
        Some(&b_before),
        "untargeted worker must retain its exact pre-flush token count"
    );
    assert_eq!(
        pick_tokens(&gc, &tok_a),
        b_url,
        "cancelled single-worker RL refit must drop Grand Central prefix affinity"
    );

    let (f_url, f_arrived) = spawn_parking_rl_stub().await;
    let (gc_fan, tok_f) = seed_gc_pair(&f_url, &b_url).await;
    let fan_tree = gc_fan
        .policy_registry
        .lent_trees()
        .unwrap()
        .token_tree("llama");
    let b_fan_before = fan_tree.get_tenant_token_counts()[&b_url];
    let encoded_url = f_url.replace(':', "%3A").replace('/', "%2F");
    let fan_uri = format!("/v1/rl/engine/flush_cache?selector=url%3D{encoded_url}");
    let mut fan_fut = Box::pin(post_rl(app_of(Arc::clone(&gc_fan)), &fan_uri, "{}"));
    tokio::select! {
        _ = &mut fan_fut => panic!("parking fan-out flush must stay pending"),
        () = f_arrived.notified() => {}
    }
    drop(fan_fut);

    let deadline = TokioInstant::now() + Duration::from_secs(5);
    while fan_tree.get_tenant_token_counts().contains_key(&f_url) {
        assert!(
            TokioInstant::now() < deadline,
            "cancelled in-flight fan-out RL flush must clear Grand Central prefix tree"
        );
        tokio::task::yield_now().await;
    }
    assert_eq!(
        fan_tree.get_tenant_token_counts().get(&b_url),
        Some(&b_fan_before),
        "untargeted worker in cancelled fan-out must retain its exact pre-flush token count"
    );
    assert_eq!(
        pick_tokens(&gc_fan, &tok_f),
        b_url,
        "cancelled fan-out RL flush must drop dispatched worker's Grand Central prefix affinity"
    );
}

fn tokenspeed_control_ready(dp_rank: u32) -> EngineCoreReadyResponse {
    use std::collections::BTreeMap;

    use engine_zmq_client::mock_engine::default_ready_response;

    EngineCoreReadyResponse {
        data_parallel_rank: dp_rank,
        positional_layouts: BTreeMap::from([(
            "ControlReplySlim".to_string(),
            ["call_id", "success", "message", "engine_index"]
                .iter()
                .map(ToString::to_string)
                .collect(),
        )]),
        ..default_ready_response()
    }
}

async fn connect_tokenspeed_two_rank_swapped(
    dir: &std::path::Path,
) -> (Arc<dyn EngineConnection>, Vec<MockEngine>, String) {
    use std::time::Duration;

    use engine_zmq_client::{mock_engine::connect_to_frontend, EngineId};
    use openai_protocol::worker::RuntimeType;

    use crate::routers::grpc::{
        backend_client::BackendClient,
        zmq_client::{EosTokenIds, ZmqEngineClient},
    };

    let ep = |name: &str| format!("ipc://{}", dir.join(name).display());
    let (hs, input, output) = (ep("hs.sock"), ep("in.sock"), ep("out.sock"));
    let base = ep("ts.ipc");
    let (client, engines) = tokio::join!(
        ZmqEngineClient::connect(
            &hs,
            &input,
            &output,
            2,
            "llama".to_string(),
            EosTokenIds::default(),
            RuntimeType::TokenSpeed,
            Duration::from_secs(10),
        ),
        futures::future::join_all([
            connect_to_frontend(
                &hs,
                EngineId::from_engine_index(0),
                tokenspeed_control_ready(1)
            ),
            connect_to_frontend(
                &hs,
                EngineId::from_engine_index(1),
                tokenspeed_control_ready(0)
            ),
        ]),
    );
    let conn: Arc<dyn EngineConnection> =
        Arc::new(BackendClient::Zmq(client.expect("adapter connect")));
    let engines = engines
        .into_iter()
        .map(|e| e.expect("mock engine"))
        .collect();
    (conn, engines, base)
}

fn zmq_tokenspeed_worker(
    base: &str,
    dp_rank: Option<(usize, usize)>,
    conn: &Arc<dyn EngineConnection>,
) -> Arc<dyn Worker> {
    use std::sync::atomic::Ordering;

    use openai_protocol::worker::RuntimeType;

    let mut builder = BasicWorkerBuilder::new(base)
        .model(ModelCard::new("llama"))
        .worker_type(WorkerType::Regular)
        .connection_mode(ConnectionMode::Zmq)
        .runtime_type(RuntimeType::TokenSpeed)
        .health_config(HealthCheckConfig {
            disable_health_check: true,
            ..Default::default()
        });
    if let Some((rank, size)) = dp_rank {
        builder = builder.dp_config(rank, size);
    } else {
        builder = builder.zmq_engine_group(2);
    }
    let worker = builder.build();
    worker
        .engine_connection
        .load_full()
        .set(Arc::clone(conn))
        .ok()
        .expect("connection cell empty");
    worker.zmq_connect_started.store(true, Ordering::SeqCst);
    Arc::new(worker)
}

async fn answer_tokenspeed_control_ranks(
    engines: &mut [MockEngine],
    replies: &[Option<(bool, Option<&str>)>],
) {
    use engine_zmq_client::{
        codec::{decode_msgpack, encode_msgpack, OpaqueValue},
        protocol::{control::ControlReplySlim, tokenspeed::request::TokenSpeedRequestType},
    };

    let calls: Vec<i64> = futures::future::join_all(engines.iter_mut().map(|engine| async move {
        let frames = engine.recv_request().await.expect("control frame");
        assert_eq!(
            TokenSpeedRequestType::from_frame(frames[0].as_ref()),
            Some(TokenSpeedRequestType::Control)
        );
        let (call_id, _method, _args): (i64, String, Vec<OpaqueValue>) =
            decode_msgpack(frames[1].as_ref()).expect("control payload");
        call_id
    }))
    .await;
    for (idx, ((engine, call_id), reply)) in engines
        .iter_mut()
        .zip(calls)
        .zip(replies.iter())
        .enumerate()
    {
        if let Some((success, message)) = *reply {
            let wire = ControlReplySlim {
                call_id,
                success,
                message: message.map(str::to_string),
                engine_index: idx as u32,
            };
            engine
                .send_output(vec![bytes::Bytes::from(encode_msgpack(&wire).unwrap())])
                .await
                .unwrap();
        }
    }
}

fn pick_zmq_tokens(context: &AppContext, tokens: &[u32]) -> String {
    select_single(
        &context.worker_registry,
        &context.policy_registry,
        "llama",
        RoutingPool::GrpcPipelineRegular,
        None,
        PlacementInputs {
            tokens: Some(tokens),
            ..Default::default()
        },
        Stated::nothing,
    )
    .expect("selected zmq worker")
    .into_worker()
    .url()
    .to_owned()
}

fn seed_zmq_rank_trees(
    ctx: &AppContext,
    w0: &Arc<dyn Worker>,
    w1: &Arc<dyn Worker>,
    tok0: &[u32],
    tok1: &[u32],
) {
    for _ in 0..2 {
        w1.increment_load();
    }
    assert_eq!(pick_zmq_tokens(ctx, tok0), w0.url());
    for _ in 0..2 {
        w1.decrement_load();
        w0.increment_load();
    }
    assert_eq!(pick_zmq_tokens(ctx, tok1), w1.url());
    for _ in 0..2 {
        w0.decrement_load();
    }
    assert_eq!(pick_zmq_tokens(ctx, tok0), w0.url());
    assert_eq!(pick_zmq_tokens(ctx, tok1), w1.url());
}

async fn post_json(app: Router, uri: &str, body: &str) -> (StatusCode, serde_json::Value) {
    let req = http::Request::post(uri)
        .header("content-type", "application/json")
        .body(Body::from(body.to_owned()))
        .expect("request");
    let resp = app.oneshot(req).await.expect("response");
    let status = resp.status();
    let bytes = axum::body::to_bytes(resp.into_body(), usize::MAX)
        .await
        .expect("body bytes");
    let json = serde_json::from_slice(&bytes).unwrap_or_default();
    (status, json)
}

#[tokio::test]
async fn tokenspeed_zmq_multi_rank_admin_flush_cache_clears_only_succeeded_ranks() {
    let dir = tempfile::tempdir().unwrap();
    let (conn, mut engines, base) = connect_tokenspeed_two_rank_swapped(dir.path()).await;
    let policy = gc_cache_aware_policy(CacheIndexKind::Tree, 16, Vec::new(), 0);
    let mode = RoutingMode::Regular {
        worker_urls: vec![],
    };
    let ctx = gc_context(mode.clone(), policy.clone()).await;
    let w0 = zmq_tokenspeed_worker(&base, Some((0, 2)), &conn);
    let w1 = zmq_tokenspeed_worker(&base, Some((1, 2)), &conn);
    let (url0, url1) = (w0.url().to_owned(), w1.url().to_owned());
    ctx.worker_registry.register(Arc::clone(&w0)).unwrap();
    ctx.worker_registry.register(Arc::clone(&w1)).unwrap();
    settle_engine_membership().await;
    let tree = ctx
        .policy_registry
        .lent_trees()
        .unwrap()
        .token_tree("llama");
    let (tok0, tok1): (Vec<u32>, Vec<u32>) = ((0..32).collect(), (1000..1032).collect());

    seed_zmq_rank_trees(&ctx, &w0, &w1, &tok0, &tok1);
    let ((status, body), ()) = tokio::join!(
        post_json(app_of(Arc::clone(&ctx)), "/flush_cache", ""),
        answer_tokenspeed_control_ranks(&mut engines, &[Some((true, None)), Some((true, None))]),
    );
    assert_eq!(status, StatusCode::OK);
    assert_eq!(body["workers_flushed"], 2);
    let counts = tree.get_tenant_token_counts();
    assert!(!counts.contains_key(&url0) && !counts.contains_key(&url1));

    seed_zmq_rank_trees(&ctx, &w0, &w1, &tok0, &tok1);
    let rank1_before = tree.get_tenant_token_counts()[&url1];
    let ((status, body), ()) = tokio::join!(
        post_json(app_of(Arc::clone(&ctx)), "/flush_cache", ""),
        answer_tokenspeed_control_ranks(
            &mut engines,
            &[Some((false, Some("rank 1 busy"))), Some((true, None))],
        ),
    );
    assert_eq!(status, StatusCode::PARTIAL_CONTENT);
    assert_eq!(body["workers_flushed"], 1);
    assert_eq!(body["successful"], serde_json::json!([url0]));
    assert_eq!(body["failed"].as_array().map(Vec::len), Some(1));
    assert_eq!(body["failed"][0]["worker"], url1);
    assert!(
        body["failed"][0]["error"]
            .as_str()
            .is_some_and(|e| e.contains("rank 1 busy")),
        "{body}"
    );
    let counts = tree.get_tenant_token_counts();
    assert!(
        !counts.contains_key(&url0),
        "flushed DP rank 0 must leave prefix tree"
    );
    assert_eq!(
        counts.get(&url1),
        Some(&rank1_before),
        "failed DP rank 1 must retain its prefix tree"
    );

    seed_zmq_rank_trees(&ctx, &w0, &w1, &tok0, &tok1);
    let before = tree.get_tenant_token_counts();
    let ((status, body), ()) = tokio::join!(
        post_json(app_of(Arc::clone(&ctx)), "/flush_cache", ""),
        answer_tokenspeed_control_ranks(
            &mut engines,
            &[Some((false, Some("busy 1"))), Some((false, Some("busy 0")))],
        ),
    );
    assert_eq!(status, StatusCode::PARTIAL_CONTENT);
    assert_eq!(body["workers_flushed"], 0);
    assert_eq!(
        tree.get_tenant_token_counts(),
        before,
        "all-failed flush must not clear any rank"
    );

    let unranked_dir = tempfile::tempdir().unwrap();
    let (u_conn, mut u_engines, u_base) =
        connect_tokenspeed_two_rank_swapped(unranked_dir.path()).await;
    let u_ctx = gc_context(mode, policy).await;
    let u_worker = zmq_tokenspeed_worker(&u_base, None, &u_conn);
    u_ctx
        .worker_registry
        .register(Arc::clone(&u_worker))
        .unwrap();
    settle_engine_membership().await;
    assert_eq!(pick_zmq_tokens(&u_ctx, &tok0), u_base);
    let u_tree = u_ctx
        .policy_registry
        .lent_trees()
        .unwrap()
        .token_tree("llama");
    let u_before = u_tree.get_tenant_token_counts()[&u_base];

    let ((status, body), ()) = tokio::join!(
        post_json(app_of(Arc::clone(&u_ctx)), "/flush_cache", ""),
        answer_tokenspeed_control_ranks(
            &mut u_engines,
            &[Some((false, Some("err 1"))), Some((false, Some("err 0")))],
        ),
    );
    assert_eq!(status, StatusCode::PARTIAL_CONTENT);
    assert_eq!(body["workers_flushed"], 0);
    assert_eq!(
        u_tree.get_tenant_token_counts().get(&u_base),
        Some(&u_before)
    );

    let ((status, body), ()) = tokio::join!(
        post_json(app_of(Arc::clone(&u_ctx)), "/flush_cache", ""),
        answer_tokenspeed_control_ranks(
            &mut u_engines,
            &[Some((false, Some("err 1"))), Some((true, None))],
        ),
    );
    assert_eq!(status, StatusCode::PARTIAL_CONTENT);
    assert_eq!(body["workers_flushed"], 0);
    assert!(
        !u_tree.get_tenant_token_counts().contains_key(&u_base),
        "unranked multi-rank ZMQ worker must clear prefix cache when any rank flushes"
    );
}

#[tokio::test]
async fn tokenspeed_zmq_multi_rank_rl_flush_clears_only_succeeded_ranks_preserving_errors() {
    let dir = tempfile::tempdir().unwrap();
    let (conn, mut engines, base) = connect_tokenspeed_two_rank_swapped(dir.path()).await;
    let mut config = RouterConfig {
        mode: RoutingMode::Regular {
            worker_urls: vec![],
        },
        policy: gc_cache_aware_policy(CacheIndexKind::Tree, 16, Vec::new(), 0),
        grand_central: true,
        ..RouterConfig::default()
    };
    config.health_check.disable_health_check = true;
    config.rl.enabled = true;
    config.rl.control_timeout_secs = 1;
    let ctx = Arc::new(
        AppContext::from_config(config, 30, None, None)
            .await
            .expect("app context"),
    );
    let w0 = zmq_tokenspeed_worker(&base, Some((0, 2)), &conn);
    let w1 = zmq_tokenspeed_worker(&base, Some((1, 2)), &conn);
    let (url0, url1) = (w0.url().to_owned(), w1.url().to_owned());
    let id0 = ctx.worker_registry.register(Arc::clone(&w0)).unwrap();
    let id1 = ctx.worker_registry.register(Arc::clone(&w1)).unwrap();
    settle_engine_membership().await;
    let tree = ctx
        .policy_registry
        .lent_trees()
        .unwrap()
        .token_tree("llama");
    let (tok0, tok1): (Vec<u32>, Vec<u32>) = ((0..32).collect(), (1000..1032).collect());
    let uri0 = format!("/v1/rl/workers/{}/engine/flush_cache", id0.as_str());
    let uri1 = format!("/v1/rl/workers/{}/engine/flush_cache", id1.as_str());

    seed_zmq_rank_trees(&ctx, &w0, &w1, &tok0, &tok1);
    let ((status, body), ()) = tokio::join!(
        post_json(app_of(Arc::clone(&ctx)), &uri0, "{}"),
        answer_tokenspeed_control_ranks(&mut engines, &[Some((true, None)), Some((true, None))]),
    );
    assert_eq!(status, StatusCode::OK);
    assert_eq!(body["body"]["success"], true);
    let counts = tree.get_tenant_token_counts();
    assert!(!counts.contains_key(&url0) && !counts.contains_key(&url1));

    seed_zmq_rank_trees(&ctx, &w0, &w1, &tok0, &tok1);
    let rank1_before = tree.get_tenant_token_counts()[&url1];
    let ((status, body), ()) = tokio::join!(
        post_json(app_of(Arc::clone(&ctx)), &uri1, "{}"),
        answer_tokenspeed_control_ranks(
            &mut engines,
            &[Some((false, Some("refused"))), Some((true, None))],
        ),
    );
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert_eq!(
        body["body"],
        serde_json::json!({"success": false, "message": "refused"})
    );
    let counts = tree.get_tenant_token_counts();
    assert!(
        !counts.contains_key(&url0),
        "partial RL proxy flush must clear succeeded DP rank 0"
    );
    assert_eq!(
        counts.get(&url1),
        Some(&rank1_before),
        "partial RL proxy flush targeting rank 1 must keep failed DP rank 1"
    );

    seed_zmq_rank_trees(&ctx, &w0, &w1, &tok0, &tok1);
    let rank1_before = tree.get_tenant_token_counts()[&url1];
    let ((status, body), ()) = tokio::join!(
        post_json(
            app_of(Arc::clone(&ctx)),
            "/v1/rl/engine/update_weights_from_disk?selector=model%3Dllama",
            r#"{"model_path":"/m"}"#,
        ),
        answer_tokenspeed_control_ranks(
            &mut engines,
            &[Some((false, Some("refit failed"))), Some((true, None))],
        ),
    );
    assert_eq!(status, StatusCode::MULTI_STATUS);
    assert_eq!(body["succeeded"], 0);
    assert_eq!(body["failed"].as_array().map(Vec::len), Some(1));
    let counts = tree.get_tenant_token_counts();
    assert!(
        !counts.contains_key(&url0),
        "partial RL fan-out refit must clear succeeded DP rank 0"
    );
    assert_eq!(counts.get(&url1), Some(&rank1_before));

    seed_zmq_rank_trees(&ctx, &w0, &w1, &tok0, &tok1);
    let ((status, body), ()) = tokio::join!(
        post_json(app_of(Arc::clone(&ctx)), &uri0, "{}"),
        answer_tokenspeed_control_ranks(&mut engines, &[None, Some((true, None))]),
    );
    assert_eq!(status, StatusCode::GATEWAY_TIMEOUT);
    assert_eq!(body["error"], "upstream_timeout");
    let counts = tree.get_tenant_token_counts();
    assert!(
        !counts.contains_key(&url0),
        "partial RL timeout must clear succeeded DP rank 0"
    );
    assert!(
        !counts.contains_key(&url1),
        "in-flight RL timeout conservatively clears timed-out DP rank 1"
    );

    seed_zmq_rank_trees(&ctx, &w0, &w1, &tok0, &tok1);
    let before = tree.get_tenant_token_counts();
    let ((status, _), ()) = tokio::join!(
        post_json(app_of(Arc::clone(&ctx)), &uri0, "{}"),
        answer_tokenspeed_control_ranks(
            &mut engines,
            &[Some((false, Some("e1"))), Some((false, Some("e0")))],
        ),
    );
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert_eq!(tree.get_tenant_token_counts(), before);

    let no_flush_uri = format!(
        "/v1/rl/workers/{}/engine/update_weights_from_disk",
        id0.as_str()
    );
    let ((status, _), ()) = tokio::join!(
        post_json(
            app_of(Arc::clone(&ctx)),
            &no_flush_uri,
            r#"{"model_path":"/m","flush_cache":false}"#,
        ),
        answer_tokenspeed_control_ranks(
            &mut engines,
            &[Some((false, Some("e1"))), Some((true, None))],
        ),
    );
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert_eq!(
        tree.get_tenant_token_counts(),
        before,
        "flush_cache: false must not clear even succeeded ranks"
    );
}

#[tokio::test]
async fn grand_central_flush_cache_clears_lent_placement_maps_and_keeps_failed_worker() {
    let ok_url = spawn_flush_stub(StatusCode::OK).await;
    let fail_url = spawn_flush_stub(StatusCode::INTERNAL_SERVER_ERROR).await;

    let policy = gc_cache_aware_policy(CacheIndexKind::Hash, 16, vec![16], 0);
    let context = gc_context(
        RoutingMode::Regular {
            worker_urls: vec![],
        },
        policy,
    )
    .await;

    let ok_worker = http_worker(&ok_url, "llama", WorkerType::Regular);
    let fail_worker = http_worker(&fail_url, "llama", WorkerType::Regular);
    context
        .worker_registry
        .register(Arc::clone(&ok_worker))
        .unwrap();
    context
        .worker_registry
        .register(Arc::clone(&fail_worker))
        .unwrap();
    settle_engine_membership().await;

    let tokens_ok: Vec<u32> = (0..32).collect();
    let tokens_fail: Vec<u32> = (2000..2032).collect();

    fail_worker.increment_load();
    fail_worker.increment_load();
    assert_eq!(
        pick_single_url(
            &context,
            "llama",
            PlacementInputs {
                tokens: Some(&tokens_ok),
                ..Default::default()
            },
        ),
        ok_url
    );
    fail_worker.decrement_load();
    fail_worker.decrement_load();

    ok_worker.increment_load();
    ok_worker.increment_load();
    assert_eq!(
        pick_single_url(
            &context,
            "llama",
            PlacementInputs {
                tokens: Some(&tokens_fail),
                ..Default::default()
            },
        ),
        fail_url
    );
    assert_eq!(
        pick_single_url(
            &context,
            "llama",
            PlacementInputs {
                tokens: Some(&tokens_ok),
                ..Default::default()
            },
        ),
        ok_url,
        "pre-flush placement map hit must steer to loaded ok_worker"
    );

    let status = post_flush_cache(app_of(Arc::clone(&context))).await;
    assert_eq!(status, StatusCode::PARTIAL_CONTENT);

    assert_eq!(
        pick_single_url(
            &context,
            "llama",
            PlacementInputs {
                tokens: Some(&tokens_ok),
                ..Default::default()
            },
        ),
        fail_url,
        "flushed worker must lose lent placement map affinity"
    );

    ok_worker.decrement_load();
    ok_worker.decrement_load();
    fail_worker.increment_load();
    fail_worker.increment_load();
    assert_eq!(
        pick_single_url(
            &context,
            "llama",
            PlacementInputs {
                tokens: Some(&tokens_fail),
                ..Default::default()
            },
        ),
        fail_url,
        "failed worker must retain lent placement map affinity"
    );
    assert_eq!(context.policy_registry.classic_made_or_asked(), 0);
}

#[tokio::test]
async fn grand_central_flush_cache_clears_timed_prefix_records_and_keeps_failed_worker() {
    let ok_url = spawn_flush_stub(StatusCode::OK).await;
    let fail_url = spawn_flush_stub(StatusCode::INTERNAL_SERVER_ERROR).await;

    let timed_policy = gc_cache_aware_policy(CacheIndexKind::Tree, 4, Vec::new(), 60_000);
    let timed_ctx = gc_context(
        RoutingMode::Regular {
            worker_urls: vec![],
        },
        timed_policy,
    )
    .await;
    let indexer = Arc::new(KvIndex::chain());
    let fail_slot = indexer.intern_worker(&fail_url).unwrap();
    let mut wb = WorkerBlocks::default();
    indexer
        .apply_stored(
            fail_slot,
            &[kv_index::StoredBlock {
                seq_hash: kv_index::SequenceHash(1),
                content_hash: kv_index::compute_content_hash(&[90, 91, 92, 93]),
            }],
            None,
            &mut wb,
        )
        .unwrap();
    timed_ctx
        .kv_event_monitor
        .as_ref()
        .expect("kv monitor")
        .indexers
        .insert("llama".to_string(), indexer);

    let ok_worker = http_worker(&ok_url, "llama", WorkerType::Regular);
    let fail_worker = http_worker(&fail_url, "llama", WorkerType::Regular);
    timed_ctx
        .worker_registry
        .register(Arc::clone(&ok_worker))
        .unwrap();
    timed_ctx
        .worker_registry
        .register(Arc::clone(&fail_worker))
        .unwrap();
    settle_engine_membership().await;

    let tokens_ok = [1, 2, 3, 4, 5, 6, 7, 8];
    let tokens_fail = [101, 102, 103, 104, 105, 106, 107, 108];

    fail_worker.increment_load();
    fail_worker.increment_load();
    assert_eq!(
        pick_single_url(
            &timed_ctx,
            "llama",
            PlacementInputs {
                tokens: Some(&tokens_ok),
                ..Default::default()
            },
        ),
        ok_url
    );
    fail_worker.decrement_load();
    fail_worker.decrement_load();

    ok_worker.increment_load();
    ok_worker.increment_load();
    assert_eq!(
        pick_single_url(
            &timed_ctx,
            "llama",
            PlacementInputs {
                tokens: Some(&tokens_fail),
                ..Default::default()
            },
        ),
        fail_url
    );
    assert_eq!(
        pick_single_url(
            &timed_ctx,
            "llama",
            PlacementInputs {
                tokens: Some(&tokens_ok),
                ..Default::default()
            },
        ),
        ok_url,
        "pre-flush accounting_ttl_ms prediction must steer to loaded ok_worker"
    );

    let status = post_flush_cache(app_of(Arc::clone(&timed_ctx))).await;
    assert_eq!(status, StatusCode::PARTIAL_CONTENT);

    assert_eq!(
        pick_single_url(
            &timed_ctx,
            "llama",
            PlacementInputs {
                tokens: Some(&tokens_ok),
                ..Default::default()
            },
        ),
        fail_url,
        "flushed worker must lose timed PrefixRecord prediction"
    );

    ok_worker.decrement_load();
    ok_worker.decrement_load();
    fail_worker.increment_load();
    fail_worker.increment_load();
    assert_eq!(
        pick_single_url(
            &timed_ctx,
            "llama",
            PlacementInputs {
                tokens: Some(&tokens_fail),
                ..Default::default()
            },
        ),
        fail_url,
        "failed worker must retain timed PrefixRecord prediction"
    );
}

#[tokio::test]
async fn grand_central_flush_cache_clears_pd_side_trees_and_hash_records() {
    let ok_url = spawn_flush_stub(StatusCode::OK).await;
    let fail_url = spawn_flush_stub(StatusCode::INTERNAL_SERVER_ERROR).await;
    let pd_mode = RoutingMode::PrefillDecode {
        prefill_urls: vec![],
        decode_urls: vec![],
        prefill_policy: None,
        decode_policy: None,
    };
    for policy in [
        gc_cache_aware_policy(CacheIndexKind::Tree, 16, Vec::new(), 0),
        gc_cache_aware_policy(CacheIndexKind::Hash, 16, vec![16], 0),
    ] {
        let decode_url = spawn_flush_stub(StatusCode::OK).await;
        let pd_ctx = gc_context(pd_mode.clone(), policy).await;
        let ok_prefill = http_worker(&ok_url, "llama", WorkerType::Prefill);
        let fail_prefill = http_worker(&fail_url, "llama", WorkerType::Prefill);
        let decode = http_worker(&decode_url, "llama", WorkerType::Decode);
        pd_ctx
            .worker_registry
            .register(Arc::clone(&ok_prefill))
            .unwrap();
        pd_ctx
            .worker_registry
            .register(Arc::clone(&fail_prefill))
            .unwrap();
        pd_ctx.worker_registry.register(decode).unwrap();
        settle_engine_membership().await;

        let p_ok: Vec<u32> = (0..32).collect();
        let p_fail: Vec<u32> = (3000..3032).collect();
        fail_prefill.increment_load();
        fail_prefill.increment_load();
        assert_eq!(pick_pair_prefill_url(&pd_ctx, "llama", &p_ok), ok_url);
        fail_prefill.decrement_load();
        fail_prefill.decrement_load();

        ok_prefill.increment_load();
        ok_prefill.increment_load();
        assert_eq!(pick_pair_prefill_url(&pd_ctx, "llama", &p_fail), fail_url);
        assert_eq!(
            pick_pair_prefill_url(&pd_ctx, "llama", &p_ok),
            ok_url,
            "pre-flush PD prefill must stick to loaded ok_prefill"
        );

        let status = post_flush_cache(app_of(Arc::clone(&pd_ctx))).await;
        assert_eq!(status, StatusCode::PARTIAL_CONTENT);

        assert_eq!(
            pick_pair_prefill_url(&pd_ctx, "llama", &p_ok),
            fail_url,
            "flushed PD prefill must lose side tree or hash record affinity"
        );

        ok_prefill.decrement_load();
        ok_prefill.decrement_load();
        fail_prefill.increment_load();
        fail_prefill.increment_load();
        assert_eq!(
            pick_pair_prefill_url(&pd_ctx, "llama", &p_fail),
            fail_url,
            "failed PD prefill must retain affinity"
        );
    }
}

mod remote_controller_flush {
    use std::{
        pin::Pin,
        sync::{Arc, Mutex},
        time::Duration,
    };

    use axum::{body::Body, http::StatusCode};
    use futures::{Stream, StreamExt as _};
    use smg_grand_central::{
        service::{
            proto::{
                self,
                grand_central_server::{GrandCentral, GrandCentralServer},
            },
            worker_follower::{LinkKeeper, WorkerFollowerSettings},
        },
        store::MemoryStore,
        worker_host::Objects,
    };
    use smg_worker::identity::basic::WorkerType;
    use tokio::net::TcpListener;
    use tonic::{
        transport::{server::TcpIncoming, Server},
        Code, Request, Response, Status, Streaming,
    };

    use super::*;

    type BoxStream<T> = Pin<Box<dyn Stream<Item = Result<T, Status>> + Send + 'static>>;

    #[derive(Clone)]
    enum FlushOutcome {
        Ok,
        Error(Code, &'static str),
    }

    struct StubController {
        addr: String,
        recorded: Arc<Mutex<Vec<proto::FlushWorkerCacheRequest>>>,
        flushed: Arc<tokio::sync::Notify>,
        outcome: FlushOutcome,
    }

    #[tonic::async_trait]
    impl GrandCentral for StubController {
        type SessionStream = BoxStream<proto::ControllerFrame>;
        type DecideStream = BoxStream<proto::DecideAnswer>;
        type WatchWorkersStream = BoxStream<proto::WorkerEvent>;
        type WatchRegimeStream = BoxStream<proto::Regime>;
        type ReplicateStream = BoxStream<proto::ReplicationBatch>;

        async fn session(
            &self,
            request: Request<Streaming<proto::GatewayFrame>>,
        ) -> Result<Response<Self::SessionStream>, Status> {
            let mut incoming = request.into_inner();
            #[expect(
                clippy::disallowed_methods,
                reason = "test stub stream drainer exits when client drops"
            )]
            spawn(async move { while let Ok(Some(_)) = incoming.message().await {} });
            let mut principal = proto::Principal::default();
            principal.subject = "gateway".to_owned();
            principal.scope = proto::principal::Scope::Gateway.into();
            let mut body = proto::Welcome::default();
            body.protocol = 3;
            body.generation = 1;
            body.controller_id = "stub".to_owned();
            body.principal = Some(principal);
            body.decide_window = 16;
            body.max_decide_streams = 1;
            body.dispatch_ttl_ms = 5_000;
            body.grace_period_ms = 10_000;
            body.leader_poll_ms = 1_000;
            let mut welcome = proto::ControllerFrame::default();
            welcome.seq = 1;
            welcome.term = 1;
            welcome.gateways = Some(1);
            welcome.frame = Some(proto::controller_frame::Frame::Welcome(body));
            let stream =
                futures::stream::once(async move { Ok(welcome) }).chain(futures::stream::pending());
            Ok(Response::new(Box::pin(stream)))
        }

        async fn decide(
            &self,
            request: Request<Streaming<proto::DecideRequest>>,
        ) -> Result<Response<Self::DecideStream>, Status> {
            let mut incoming = request.into_inner();
            #[expect(
                clippy::disallowed_methods,
                reason = "test stub stream drainer exits when client drops"
            )]
            spawn(async move { while let Ok(Some(_)) = incoming.message().await {} });
            Ok(Response::new(Box::pin(futures::stream::pending())))
        }

        async fn watch_workers(
            &self,
            _request: Request<proto::WatchWorkersRequest>,
        ) -> Result<Response<Self::WatchWorkersStream>, Status> {
            Ok(Response::new(Box::pin(futures::stream::pending())))
        }

        async fn register_worker(
            &self,
            _request: Request<proto::RegisterWorkerRequest>,
        ) -> Result<Response<proto::WorkerEvent>, Status> {
            Err(Status::unimplemented(""))
        }

        async fn patch_worker(
            &self,
            _request: Request<proto::PatchWorkerRequest>,
        ) -> Result<Response<proto::WorkerEvent>, Status> {
            Err(Status::unimplemented(""))
        }

        async fn deregister_worker(
            &self,
            _request: Request<proto::DeregisterWorkerRequest>,
        ) -> Result<Response<proto::WorkerEvent>, Status> {
            Err(Status::unimplemented(""))
        }

        async fn flush_worker_cache(
            &self,
            request: Request<proto::FlushWorkerCacheRequest>,
        ) -> Result<Response<proto::FlushWorkerCacheResponse>, Status> {
            let body = request.into_inner();
            let count = u32::try_from(body.worker_urls.len()).unwrap_or(u32::MAX);
            self.recorded.lock().expect("recorded lock").push(body);
            self.flushed.notify_one();
            match self.outcome {
                FlushOutcome::Ok => {
                    let mut reply = proto::FlushWorkerCacheResponse::default();
                    reply.workers_flushed = count;
                    Ok(Response::new(reply))
                }
                FlushOutcome::Error(code, msg) => Err(Status::new(code, msg)),
            }
        }

        async fn get_snapshot(
            &self,
            _request: Request<proto::SnapshotRequest>,
        ) -> Result<Response<proto::Snapshot>, Status> {
            Err(Status::unimplemented(""))
        }

        async fn explain(
            &self,
            _request: Request<proto::ExplainRequest>,
        ) -> Result<Response<proto::DecisionRecord>, Status> {
            Err(Status::unimplemented(""))
        }

        async fn apply_policy_spec(
            &self,
            _request: Request<proto::ApplyRequest>,
        ) -> Result<Response<proto::ApplyResult>, Status> {
            Err(Status::unimplemented(""))
        }

        async fn get_policy_spec(
            &self,
            _request: Request<proto::GetPolicySpecRequest>,
        ) -> Result<Response<proto::PolicySpecDocument>, Status> {
            Err(Status::unimplemented(""))
        }

        async fn rollback_policy_spec(
            &self,
            _request: Request<proto::RollbackRequest>,
        ) -> Result<Response<proto::ApplyResult>, Status> {
            Err(Status::unimplemented(""))
        }

        async fn leader(
            &self,
            _request: Request<proto::LeaderRequest>,
        ) -> Result<Response<proto::LeaderInfo>, Status> {
            let mut info = proto::LeaderInfo::default();
            info.controller_id = "stub".to_owned();
            info.address = self.addr.clone();
            info.term = 1;
            info.is_leader = true;
            info.protocol_min = 2;
            info.protocol_max = 3;
            Ok(Response::new(info))
        }

        async fn step_down(
            &self,
            _request: Request<proto::StepDownRequest>,
        ) -> Result<Response<proto::Ack>, Status> {
            Err(Status::unimplemented(""))
        }

        async fn watch_regime(
            &self,
            _request: Request<proto::RegimeRequest>,
        ) -> Result<Response<Self::WatchRegimeStream>, Status> {
            Err(Status::unimplemented(""))
        }

        async fn replicate(
            &self,
            _request: Request<Streaming<proto::ReplicaFrame>>,
        ) -> Result<Response<Self::ReplicateStream>, Status> {
            Err(Status::unimplemented(""))
        }
    }

    type RecordedControllerFlushes = Arc<Mutex<Vec<proto::FlushWorkerCacheRequest>>>;

    async fn spawn_stub_controller_notifying(
        outcome: FlushOutcome,
    ) -> (
        String,
        RecordedControllerFlushes,
        Arc<tokio::sync::Notify>,
        tokio::task::JoinHandle<()>,
    ) {
        use tokio::sync::Notify;

        let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
        let addr = listener.local_addr().expect("addr").to_string();
        let recorded = Arc::new(Mutex::new(Vec::new()));
        let flushed = Arc::new(Notify::new());
        let svc = StubController {
            addr: addr.clone(),
            recorded: Arc::clone(&recorded),
            flushed: Arc::clone(&flushed),
            outcome,
        };
        #[expect(
            clippy::disallowed_methods,
            reason = "test stub gRPC server aborted at test end"
        )]
        let handle = spawn(async move {
            let _ = Server::builder()
                .add_service(GrandCentralServer::new(svc))
                .serve_with_incoming(TcpIncoming::from(listener))
                .await;
        });
        (addr, recorded, flushed, handle)
    }

    async fn spawn_stub_controller(
        outcome: FlushOutcome,
    ) -> (
        String,
        Arc<Mutex<Vec<proto::FlushWorkerCacheRequest>>>,
        tokio::task::JoinHandle<()>,
    ) {
        let (addr, recorded, _flushed, handle) = spawn_stub_controller_notifying(outcome).await;
        (addr, recorded, handle)
    }

    async fn post_flush_cache_json(app: Router) -> (StatusCode, serde_json::Value) {
        let response = app
            .oneshot(
                http::Request::post("/flush_cache")
                    .body(Body::empty())
                    .expect("request"),
            )
            .await
            .expect("response");
        let status = response.status();
        let bytes = axum::body::to_bytes(response.into_body(), 1 << 20)
            .await
            .expect("body");
        let json = serde_json::from_slice(&bytes).expect("json body");
        (status, json)
    }

    async fn context_under_controller(addr: &str) -> (Arc<AppContext>, LinkKeeper) {
        context_under_controller_rl(addr, false).await
    }

    async fn context_under_controller_rl(
        addr: &str,
        rl_enabled: bool,
    ) -> (Arc<AppContext>, LinkKeeper) {
        let router_config = RouterConfig {
            grand_central: true,
            grand_central_address: Some(addr.to_owned()),
            rl: smg_rl::RlConfig {
                enabled: rl_enabled,
                ..Default::default()
            },
            ..RouterConfig::default()
        };
        let policy_registry = Arc::new(engine_registry());
        let worker_registry = Arc::new(WorkerRegistry::new());
        let settings = WorkerFollowerSettings::of(addr.to_owned(), None, "gateway".to_owned());
        let objects = Arc::new(Objects::new(Arc::clone(&worker_registry)));
        let store = Arc::new(MemoryStore::new());
        let mut keeper = LinkKeeper::start(settings, store, Arc::clone(&objects), || {});
        policy_registry.set_controller(keeper.under_controller(objects));
        let deadline = tokio::time::Instant::now() + Duration::from_secs(5);
        while !keeper.link().stands() {
            assert!(
                tokio::time::Instant::now() < deadline,
                "link keeper failed to establish session with stub controller"
            );
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
        let context = Arc::new(
            AppContext::builder()
                .client(http_client())
                .tokenizer_registry(Arc::new(TokenizerRegistry::new()))
                .worker_registry(worker_registry)
                .policy_registry(policy_registry)
                .router_config(router_config)
                .response_storage(Arc::new(MemoryResponseStorage::new()))
                .conversation_storage(Arc::new(MemoryConversationStorage::new()))
                .conversation_item_storage(Arc::new(MemoryConversationItemStorage::new()))
                .worker_monitor(None)
                .worker_job_queue(Arc::new(OnceLock::new()))
                .workflow_engines(Arc::default())
                .mcp_orchestrator(Arc::new(OnceLock::new()))
                .build()
                .expect("app context"),
        );
        (context, keeper)
    }

    #[tokio::test]
    async fn flush_cache_propagates_flushed_urls_to_remote_controller() {
        let ok_url = spawn_flush_stub(StatusCode::OK).await;
        let fail_url = spawn_flush_stub(StatusCode::INTERNAL_SERVER_ERROR).await;
        let (addr, recorded, server) = spawn_stub_controller(FlushOutcome::Ok).await;
        let (context, keeper) = context_under_controller(&addr).await;
        context
            .worker_registry
            .register(http_worker(&ok_url, "llama", WorkerType::Regular))
            .unwrap();
        context
            .worker_registry
            .register(http_worker(&fail_url, "llama", WorkerType::Regular))
            .unwrap();

        let status = post_flush_cache(app_of(Arc::clone(&context))).await;
        assert_eq!(status, StatusCode::PARTIAL_CONTENT);

        let calls = recorded.lock().expect("recorded").clone();
        assert_eq!(calls.len(), 1, "controller must receive FlushWorkerCache");
        assert_eq!(calls[0].worker_urls, vec![ok_url]);
        assert!(calls[0].model.is_empty());

        keeper.stop().await;
        server.abort();
    }

    #[tokio::test]
    async fn rl_fanout_update_weights_propagates_flushed_urls_to_remote_controller() {
        let ok_url = spawn_rl_stub(StatusCode::OK).await;
        let fail_url = spawn_rl_stub(StatusCode::INTERNAL_SERVER_ERROR).await;
        let (addr, recorded, server) = spawn_stub_controller(FlushOutcome::Ok).await;
        let (context, keeper) = context_under_controller_rl(&addr, true).await;
        context
            .worker_registry
            .register(http_worker(&ok_url, "llama", WorkerType::Regular))
            .unwrap();
        context
            .worker_registry
            .register(http_worker(&fail_url, "llama", WorkerType::Regular))
            .unwrap();

        let status = post_rl(
            app_of(Arc::clone(&context)),
            "/v1/rl/engine/update_weights_from_distributed?selector=model%3Dllama",
            r#"{"flush_cache":true}"#,
        )
        .await;
        assert_eq!(status, StatusCode::MULTI_STATUS);

        let calls = recorded.lock().expect("recorded").clone();
        assert_eq!(
            calls.len(),
            1,
            "controller must receive FlushWorkerCache after RL refit flush"
        );
        assert_eq!(calls[0].worker_urls, vec![ok_url]);
        assert!(calls[0].model.is_empty());

        keeper.stop().await;
        server.abort();
    }

    #[tokio::test]
    async fn rl_inflight_cancel_propagates_flushed_urls_to_remote_controller() {
        use tokio::time::{timeout_at, Instant as TokioInstant};

        let (park_url, arrived) = spawn_parking_rl_stub().await;
        let (addr, recorded, flushed, server) =
            spawn_stub_controller_notifying(FlushOutcome::Ok).await;
        let (context, keeper) = context_under_controller_rl(&addr, true).await;
        context
            .worker_registry
            .register(http_worker(&park_url, "llama", WorkerType::Regular))
            .unwrap();
        let id = context.worker_registry.get_id_by_url(&park_url).unwrap();
        let uri = format!("/v1/rl/workers/{}/engine/flush_cache", id.as_str());

        let mut fut = Box::pin(post_rl(app_of(Arc::clone(&context)), &uri, "{}"));
        tokio::select! {
            _ = &mut fut => panic!("parking flush must stay pending"),
            () = arrived.notified() => {}
        }
        drop(fut);

        let deadline = TokioInstant::now() + Duration::from_secs(5);
        while recorded.lock().expect("recorded").is_empty() {
            let notified = flushed.notified();
            if !recorded.lock().expect("recorded").is_empty() {
                break;
            }
            timeout_at(deadline, notified)
                .await
                .expect("cancelled in-flight RL flush must notify remote controller");
        }
        let calls = recorded.lock().expect("recorded").clone();
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].worker_urls, vec![park_url]);
        assert!(calls[0].model.is_empty());

        keeper.stop().await;
        server.abort();
    }

    #[tokio::test]
    async fn tokenspeed_zmq_multi_rank_partial_flush_notifies_remote_controller_for_succeeded_rank_only(
    ) {
        let dir = tempfile::tempdir().unwrap();
        let (conn, mut engines, base) = connect_tokenspeed_two_rank_swapped(dir.path()).await;
        let (addr, recorded, server) = spawn_stub_controller(FlushOutcome::Ok).await;
        let (context, keeper) = context_under_controller_rl(&addr, true).await;
        let w0 = zmq_tokenspeed_worker(&base, Some((0, 2)), &conn);
        let w1 = zmq_tokenspeed_worker(&base, Some((1, 2)), &conn);
        let url0 = w0.url().to_owned();
        let id0 = context.worker_registry.register(Arc::clone(&w0)).unwrap();
        context.worker_registry.register(Arc::clone(&w1)).unwrap();

        let ((status, _), ()) = tokio::join!(
            post_json(app_of(Arc::clone(&context)), "/flush_cache", ""),
            answer_tokenspeed_control_ranks(
                &mut engines,
                &[Some((false, Some("busy"))), Some((true, None))],
            ),
        );
        assert_eq!(status, StatusCode::PARTIAL_CONTENT);
        let calls = std::mem::take(&mut *recorded.lock().expect("recorded"));
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].worker_urls, vec![url0.clone()]);

        let rl_uri = format!("/v1/rl/workers/{}/engine/flush_cache", id0.as_str());
        let ((status, _), ()) = tokio::join!(
            post_json(app_of(Arc::clone(&context)), &rl_uri, "{}"),
            answer_tokenspeed_control_ranks(
                &mut engines,
                &[Some((false, Some("busy"))), Some((true, None))],
            ),
        );
        assert_eq!(status, StatusCode::BAD_REQUEST);
        let calls = std::mem::take(&mut *recorded.lock().expect("recorded"));
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].worker_urls, vec![url0]);

        let ((status, _), ()) = tokio::join!(
            post_json(app_of(Arc::clone(&context)), "/flush_cache", ""),
            answer_tokenspeed_control_ranks(
                &mut engines,
                &[Some((false, Some("e1"))), Some((false, Some("e0")))],
            ),
        );
        assert_eq!(status, StatusCode::PARTIAL_CONTENT);
        assert!(
            recorded.lock().expect("recorded").is_empty(),
            "all-failed flush must not notify remote controller"
        );

        let ((status, _), ()) = tokio::join!(
            post_json(app_of(Arc::clone(&context)), &rl_uri, "{}"),
            answer_tokenspeed_control_ranks(
                &mut engines,
                &[Some((false, Some("e1"))), Some((false, Some("e0")))],
            ),
        );
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert!(
            recorded.lock().expect("recorded").is_empty(),
            "all-refused RL flush must not notify remote controller"
        );

        keeper.stop().await;
        server.abort();
    }

    #[test]
    fn rl_remote_controller_failure_and_link_down_keep_engine_status_and_count_failure() {
        let recorder = PrometheusBuilder::new().build_recorder();
        let handle = recorder.handle();
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .expect("current_thread runtime");
        let failure_count = || -> u64 {
            handle
                .render()
                .lines()
                .find_map(|line| {
                    line.strip_prefix("smg_rl_cache_cleanup_failures_total ")
                        .and_then(|v| v.trim().parse().ok())
                })
                .unwrap_or(0)
        };
        ::metrics::with_local_recorder(&recorder, || {
            rt.block_on(async {
                let ok_url = spawn_rl_stub(StatusCode::OK).await;
                let (addr, _recorded, server) = spawn_stub_controller(FlushOutcome::Error(
                    Code::FailedPrecondition,
                    "not leader",
                ))
                .await;
                let (context, keeper) = context_under_controller_rl(&addr, true).await;
                context
                    .worker_registry
                    .register(http_worker(&ok_url, "llama", WorkerType::Regular))
                    .unwrap();
                let id = context.worker_registry.get_id_by_url(&ok_url).unwrap();
                let uri = format!("/v1/rl/workers/{}/engine/flush_cache", id.as_str());

                assert_eq!(
                    post_rl(app_of(Arc::clone(&context)), &uri, "{}").await,
                    StatusCode::OK
                );
                assert_eq!(
                    failure_count(),
                    1,
                    "refused controller RPC must increment cleanup failure counter"
                );

                keeper.stop().await;
                server.abort();

                assert_eq!(
                    post_rl(app_of(Arc::clone(&context)), &uri, "{}").await,
                    StatusCode::OK
                );
                assert_eq!(
                    failure_count(),
                    2,
                    "disconnected controller link must increment cleanup failure counter"
                );

                let (old_addr, _old_rec, old_server) = spawn_stub_controller(FlushOutcome::Error(
                    Code::Unimplemented,
                    "older controller",
                ))
                .await;
                let (old_ctx, old_keeper) = context_under_controller_rl(&old_addr, true).await;
                old_ctx
                    .worker_registry
                    .register(http_worker(&ok_url, "llama", WorkerType::Regular))
                    .unwrap();
                let old_id = old_ctx.worker_registry.get_id_by_url(&ok_url).unwrap();
                let old_uri = format!("/v1/rl/workers/{}/engine/flush_cache", old_id.as_str());
                assert_eq!(
                    post_rl(app_of(Arc::clone(&old_ctx)), &old_uri, "{}").await,
                    StatusCode::OK
                );
                assert_eq!(
                    failure_count(),
                    2,
                    "older controller Unimplemented must remain nonfatal"
                );

                old_keeper.stop().await;
                old_server.abort();
            });
        });
    }

    #[tokio::test]
    async fn flush_cache_ignores_unimplemented_from_older_controller() {
        let ok_url = spawn_flush_stub(StatusCode::OK).await;
        let fail_url = spawn_flush_stub(StatusCode::INTERNAL_SERVER_ERROR).await;
        let (addr, recorded, server) =
            spawn_stub_controller(FlushOutcome::Error(Code::Unimplemented, "older controller"))
                .await;
        let (context, keeper) = context_under_controller(&addr).await;
        context
            .worker_registry
            .register(http_worker(&ok_url, "llama", WorkerType::Regular))
            .unwrap();

        let (status, body) = post_flush_cache_json(app_of(Arc::clone(&context))).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(body["status"], "success");
        assert_eq!(body["controller_cache"], "unsupported", "{body}");
        assert_eq!(recorded.lock().expect("recorded").len(), 1);

        context
            .worker_registry
            .register(http_worker(&fail_url, "llama", WorkerType::Regular))
            .unwrap();
        let (status, body) = post_flush_cache_json(app_of(Arc::clone(&context))).await;
        assert_eq!(status, StatusCode::PARTIAL_CONTENT);
        assert_eq!(body["status"], "partial_success");
        assert_eq!(body["controller_cache"], "unsupported", "{body}");
        assert_eq!(recorded.lock().expect("recorded").len(), 2);

        keeper.stop().await;
        server.abort();
    }

    #[tokio::test]
    async fn flush_cache_splits_large_url_batches_under_transport_limit() {
        use prost::Message as _;

        let (addr, recorded, server) = spawn_stub_controller(FlushOutcome::Ok).await;
        let (context, keeper) = context_under_controller(&addr).await;
        let gateway = Gateway::new(context.worker_registry.clone());
        let state = AppState {
            router: Arc::new(gateway),
            probe_state: ProbeState::new(context.inflight_tracker.clone()),
            context: Arc::clone(&context),
            admission_queue: None,
            gateway: None,
            mesh_handler: None,
            mesh_adapters: None,
            secret_sources: Default::default(),
            secrets: None,
        };
        let urls: Vec<String> = (0..2_048)
            .map(|i| {
                let prefix = format!("http://w{i:04}.example.invalid:8000/");
                format!("{prefix}{}", "x".repeat(2_048 - prefix.len()))
            })
            .collect();
        assert!(urls.iter().all(|u| u.len() == 2_048));

        let outcome = flush_controller_cache(
            &state.context.policy_registry,
            state.context.router_config.grand_central_address.is_some(),
            &urls,
        )
        .await;
        assert_eq!(
            outcome,
            Ok(false),
            "expected chunked flush to succeed: {outcome:?}"
        );
        let calls = recorded.lock().expect("recorded").clone();
        assert!(
            calls.len() > 1,
            "expected multiple batches, got {}",
            calls.len()
        );
        let mut received = Vec::with_capacity(urls.len());
        for call in &calls {
            assert!(
                call.encoded_len() <= 2 * 1024 * 1024,
                "batch encoded to {} bytes (> 2 MiB)",
                call.encoded_len()
            );
            received.extend(call.worker_urls.iter().cloned());
        }
        assert_eq!(received, urls);

        keeper.stop().await;
        server.abort();
    }

    #[tokio::test]
    async fn flush_cache_surfaces_remote_controller_error_and_disconnected_link() {
        let ok_url = spawn_flush_stub(StatusCode::OK).await;
        let (addr, _recorded, server) = spawn_stub_controller(FlushOutcome::Error(
            Code::FailedPrecondition,
            "this replica does not lead",
        ))
        .await;
        let (context, keeper) = context_under_controller(&addr).await;
        context
            .worker_registry
            .register(http_worker(&ok_url, "llama", WorkerType::Regular))
            .unwrap();

        let (status, body) = post_flush_cache_json(app_of(Arc::clone(&context))).await;
        assert_eq!(status, StatusCode::INTERNAL_SERVER_ERROR);
        assert_eq!(body["status"], "error");
        let err = body["cache_cleanup_error"].as_str().unwrap_or("");
        assert!(err.contains("controller cache flush failed"), "{body}");

        keeper.stop().await;
        server.abort();

        let (status, body) = post_flush_cache_json(app_of(Arc::clone(&context))).await;
        assert_eq!(status, StatusCode::INTERNAL_SERVER_ERROR);
        assert_eq!(body["status"], "error");
        let err = body["cache_cleanup_error"].as_str().unwrap_or("");
        assert!(err.contains("controller link is unavailable"), "{body}");
    }

    #[tokio::test]
    async fn flush_cache_runs_controller_purge_even_when_local_cleanup_panics() {
        let (addr, recorded, server) =
            spawn_stub_controller(FlushOutcome::Error(Code::Unavailable, "controller down")).await;
        let (context, keeper) = context_under_controller(&addr).await;
        let gateway = Gateway::new(context.worker_registry.clone());
        let state = AppState {
            router: Arc::new(gateway),
            probe_state: ProbeState::new(context.inflight_tracker.clone()),
            context: Arc::clone(&context),
            admission_queue: None,
            gateway: None,
            mesh_handler: None,
            mesh_adapters: None,
            secret_sources: Default::default(),
            secrets: None,
        };
        let flushed = vec!["http://w1:8000".to_owned()];
        let result = FlushCacheResult {
            successful: flushed.clone(),
            failed: vec![],
            total_workers: 1,
            http_workers: 1,
            grpc_workers: 0,
            zmq_workers: 0,
            message: "Successfully flushed cache on all 1 workers".to_owned(),
        };
        let panicked = tokio::task::spawn_blocking(|| panic!("simulated local cleanup panic"));
        let response = finish_flush_cache(Some(&state), result, &flushed, Some(panicked)).await;
        assert_eq!(response.status(), StatusCode::INTERNAL_SERVER_ERROR);
        let calls = recorded.lock().expect("recorded").clone();
        assert_eq!(
            calls.len(),
            1,
            "controller purge must still run when local cleanup fails to join"
        );
        let bytes = axum::body::to_bytes(response.into_body(), 1 << 20)
            .await
            .expect("body");
        let body: serde_json::Value = serde_json::from_slice(&bytes).expect("json");
        let err = body["cache_cleanup_error"].as_str().unwrap_or("");
        assert!(
            err.contains("simulated local cleanup panic")
                && err.contains("controller cache flush failed"),
            "expected both local and controller errors joined, got {body}"
        );

        keeper.stop().await;
        server.abort();
    }
}
