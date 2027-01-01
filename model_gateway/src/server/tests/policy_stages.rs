use std::{sync::Arc, time::Duration};

use axum::http::{HeaderMap, HeaderValue};
use openai_protocol::{model_card::ModelCard, worker::HealthCheckConfig};
use smg_grand_central::{
    document::{Admission, PolicySpec},
    engine::{fingerprint, Candidate, Constraints, Filter, RequestFacts, WorkerId},
    stages::StageRegistry,
};
use smg_grpc_client::common_proto::{
    kv_cache_event::Data, KvBlock, KvBlocksStored, KvCacheEvent, KvEventBatch,
};
use smg_worker::identity::basic::{ConnectionMode, WorkerType};
use tempfile::tempdir;

use super::super::{build_app_context, Extensions, ServerConfig};
use crate::{
    app_context::AppContext,
    config::RouterConfig,
    kv_events::{event_monitor::bench_support::IndexFeed, index_backend::KvIndex},
    middleware::scheduler::PRIORITY_HEADER,
    routers::{
        common::{
            place_request::PROFILE_HEADER,
            placement::{select_single, PlacementInputs, SingleMiss, Stated, Unnamed},
            snapshot::RoutingPool,
        },
        grpc::backend_client::BasicWorkerBuilder,
    },
    tenant::{RouteRequestMeta, TenantKey},
};

const MODEL: &str = "sample-model";
const WORKERS: [&str; 3] = [
    "http://worker-1.invalid:8000",
    "http://worker-2.invalid:8000",
    "http://worker-3.invalid:8000",
];
const KEPT: &str = WORKERS[1];
const STAGE: &str = "keeps-one";

#[derive(Debug)]
struct KeepsOne;

impl Filter for KeepsOne {
    fn name(&self) -> &'static str {
        STAGE
    }

    fn keep(&self, _: &RequestFacts<'_>, candidate: &Candidate, _: &Constraints<'_>) -> bool {
        candidate.id == WorkerId::from_address(KEPT)
    }
}

fn host_stages() -> StageRegistry {
    let mut stages = StageRegistry::builtin();
    stages
        .filter(STAGE, || Box::new(KeepsOne))
        .expect("a free name");
    stages
}

fn configuration() -> RouterConfig {
    let document: PolicySpec = serde_json::from_value(serde_json::json!({
        "apiVersion": "smg.policy/v1",
        "generation": 1,
        "profiles": { "default": { "filter": [STAGE], "pick": "random" } },
    }))
    .expect("a policy document");
    RouterConfig {
        grand_central: true,
        policy_spec: Some(document),
        ..RouterConfig::default()
    }
}

async fn refusal(config: RouterConfig, host: Extensions) -> String {
    build_app_context(&ServerConfig::minimal(config), host)
        .await
        .expect_err("the start is refused")
}

fn register_workers(app: &AppContext) {
    for url in WORKERS {
        let worker = BasicWorkerBuilder::new(url)
            .model(ModelCard::new(MODEL))
            .worker_type(WorkerType::Regular)
            .connection_mode(ConnectionMode::Http)
            .health_config(HealthCheckConfig {
                disable_health_check: true,
                ..Default::default()
            })
            .build();
        app.worker_registry
            .register(Arc::new(worker))
            .expect("the worker registers");
    }
}

#[tokio::test]
async fn a_hosts_stage_named_by_its_document_places_the_gateways_requests() {
    let host = Extensions::new().policy_stages(host_stages());
    let app = build_app_context(&ServerConfig::minimal(configuration()), host)
        .await
        .expect("the host's table holds the stage");
    assert!(app.policy_registry.engine().is_some());
    register_workers(&app);
    for _ in 0..32 {
        let placed = select_single(
            &app.worker_registry,
            &app.policy_registry,
            MODEL,
            RoutingPool::HttpRegular,
            None,
            PlacementInputs::default(),
            Stated::nothing,
        )
        .expect("the stage keeps one worker");
        assert_eq!(placed.worker().url(), KEPT);
    }
}

#[tokio::test]
async fn the_stock_table_refuses_a_document_that_names_a_hosts_stage() {
    let config = configuration();
    let document = config.policy_spec.clone().expect("the supplied document");
    let refused = config
        .hosted_policy(&document, &StageRegistry::builtin())
        .expect_err("the stock table holds no such stage");
    let ended = refusal(config, Extensions::new()).await;
    assert_eq!(ended, format!("Grand Central: {refused}"));
    assert!(ended.contains(&format!("{STAGE:?}")), "{ended}");
}

#[tokio::test]
async fn the_rank_option_beside_a_supplied_document_is_refused_by_name() {
    let config = RouterConfig {
        prefill_dp_aware: false,
        dp_minimum_tokens_scheduler: true,
        ..configuration()
    };
    let host = Extensions::new().policy_stages(host_stages());
    let ended = refusal(config, host).await;
    assert!(
        ended.starts_with("Grand Central: dp_minimum_tokens_scheduler = true: ")
            && !ended.contains("--grand-central off"),
        "{ended}"
    );
}

#[tokio::test]
async fn a_refused_document_ends_the_start_ahead_of_the_stores() {
    let dir = tempdir().expect("a temporary directory");
    let hook = dir.path().join("missing.wasm");
    let config = RouterConfig {
        storage_hook_wasm_path: Some(hook.to_str().expect("a UTF-8 path").to_owned()),
        ..configuration()
    };
    let host = Extensions::new().policy_stages(host_stages());
    let at_the_hook = refusal(config.clone(), host).await;
    assert!(
        at_the_hook.starts_with("failed to read WASM storage hook at "),
        "{at_the_hook}"
    );
    let ended = refusal(config, Extensions::new()).await;
    assert!(ended.starts_with("Grand Central: "), "{ended}");
}

const TENANT: &str = "auth:acme";

fn matching(matcher: serde_json::Value, scheduler: bool) -> RouterConfig {
    let mut document: PolicySpec = serde_json::from_value(serde_json::json!({
        "apiVersion": "smg.policy/v1",
        "generation": 1,
        "profiles": { "default": { "pick": "random" } },
        "bindings": [
            { "match": matcher, "profile": "default" },
            { "match": { "model": "*" }, "profile": "default" },
        ],
    }))
    .expect("a policy spec");
    if let Some(tenant) = &document.bindings[0].matcher.tenant {
        document.tenants.entry(tenant.clone()).or_default();
    }
    RouterConfig {
        grand_central: true,
        policy_spec: Some(document),
        priority_scheduler_enabled: scheduler,
        ..RouterConfig::default()
    }
}

fn tables() -> [Extensions; 2] {
    [
        Extensions::new(),
        Extensions::new().policy_stages(host_stages()),
    ]
}

fn stated_by(app: &AppContext) -> Stated {
    let meta = RouteRequestMeta::new(TenantKey::new(TENANT));
    let callers = app.policy_registry.callers();
    callers.states(Stated::nothing(), Some(&meta))
}

#[tokio::test]
async fn the_start_takes_a_spec_that_matches_by_a_tenant() {
    for host in tables() {
        let config = matching(serde_json::json!({ "tenant": TENANT }), false);
        let app = build_app_context(&ServerConfig::minimal(config), host)
            .await
            .expect("the gateway states a tenant");
        let stated = stated_by(&app);
        assert_eq!(stated.tenant, fingerprint(TENANT.as_bytes()));
        assert_eq!(stated.priority, 0);
    }
}

#[tokio::test]
async fn the_start_takes_a_routing_key_and_a_shadow_beside_a_match() {
    const KEY: &str = "x-smg-routing-key";
    let keyed = |sources: serde_json::Value, default: serde_json::Value| {
        let document: PolicySpec = serde_json::from_value(serde_json::json!({
            "apiVersion": "smg.policy/v1",
            "generation": 1,
            "view": { "routing_key": { "sources": sources } },
            "profiles": {
                "default": default,
                "twin": { "pick": "round-robin" },
            },
            "sessions": { "sticky": { "ttl_s": 600 } },
            "bindings": [
                {
                    "match": { "model": "*", "prompt_tokens": { "min": 8 } },
                    "profile": "default",
                    "sessions": "sticky",
                    "compare": "twin",
                },
                { "match": { "model": "*" }, "profile": "default" },
            ],
        }))
        .expect("a policy spec");
        RouterConfig {
            grand_central: true,
            policy_spec: Some(document),
            ..RouterConfig::default()
        }
    };
    for host in tables() {
        let random = serde_json::json!({ "pick": "random" });
        let config = keyed(serde_json::json!([{ "header": KEY }]), random);
        let app = build_app_context(&ServerConfig::minimal(config), host)
            .await
            .expect("the gateway accepts the view's key beside the shadow");
        let engine = app.policy_registry.engine().expect("the engine started");
        register_workers(&app);
        let shadowed = || {
            let mut counted = 0;
            let _ = engine.shadow_counts(|count| {
                if count.binding == 0 {
                    counted += count.count;
                }
            });
            counted
        };
        let mut headers = HeaderMap::new();
        headers.insert(KEY, HeaderValue::from_static("conversation-1"));
        let tokens = [7_u32; 8];
        for (prompt, counted) in [(&tokens[..], 1), (&tokens[..7], 1), (&tokens[..], 2)] {
            let inputs = PlacementInputs {
                tokens: Some(prompt),
                headers: Some(&headers),
                ..PlacementInputs::default()
            };
            let placed = select_single(
                &app.worker_registry,
                &app.policy_registry,
                MODEL,
                RoutingPool::HttpRegular,
                None,
                inputs,
                Stated::nothing,
            );
            assert!(placed.is_ok(), "{} tokens", prompt.len());
            assert_eq!(shadowed(), counted, "{} tokens", prompt.len());
        }
    }
    let named = serde_json::json!([
        { "header": KEY },
        { "header": "x-smg-target-worker", "target": true },
    ]);
    for host in tables() {
        let ring = serde_json::json!({ "score": ["consistent-hash"], "pick": "best" });
        let config = keyed(named.clone(), ring);
        let app = build_app_context(&ServerConfig::minimal(config), host)
            .await
            .expect("the gateway reads the view's target source");
        register_workers(&app);
        let tokens = [7_u32; 8];
        let placed = |prompt: &[u32], number: &'static str| {
            let mut headers = HeaderMap::new();
            headers.insert("x-smg-target-worker", HeaderValue::from_static(number));
            let inputs = PlacementInputs {
                tokens: Some(prompt),
                headers: Some(&headers),
                ..PlacementInputs::default()
            };
            let placed = select_single(
                &app.worker_registry,
                &app.policy_registry,
                MODEL,
                RoutingPool::HttpRegular,
                None,
                inputs,
                Stated::nothing,
            );
            placed.ok().map(|placed| placed.worker().url().to_owned())
        };
        let mut reached = std::collections::BTreeSet::new();
        for number in ["0", "1", "2"] {
            let first = placed(&tokens, number).expect("a worker at the number");
            for _ in 0..8 {
                assert_eq!(placed(&tokens, number).as_ref(), Some(&first), "{number}");
            }
            assert_eq!(
                placed(&tokens[..7], number).as_ref(),
                Some(&first),
                "{number}"
            );
            reached.insert(first);
        }
        assert_eq!(reached.len(), WORKERS.len(), "each number its own worker");
        assert_eq!(placed(&tokens, "3"), None, "a number past the workers");
    }
}

#[tokio::test]
async fn the_start_takes_one_ring_profile_beside_a_match() {
    let ringed = |rings: &[&str]| {
        let mut profiles = serde_json::json!({ "default": { "pick": "random" } });
        for name in rings {
            profiles[*name] = serde_json::json!({
                "score": [{ "consistent-hash": { "prefix_tokens": 256 } }],
                "pick": "best",
            });
        }
        let document: PolicySpec = serde_json::from_value(serde_json::json!({
            "apiVersion": "smg.policy/v1",
            "generation": 1,
            "profiles": profiles,
            "bindings": [
                { "match": { "model": "*", "prompt_tokens": { "min": 256 } }, "profile": "ring" },
                { "match": { "model": "*" }, "profile": "default" },
            ],
        }))
        .expect("a policy spec");
        RouterConfig {
            grand_central: true,
            policy_spec: Some(document),
            ..RouterConfig::default()
        }
    };
    for host in tables() {
        let app = build_app_context(&ServerConfig::minimal(ringed(&["ring"])), host)
            .await
            .expect("the gateway lends its ring");
        register_workers(&app);
        // The ring is filled once after a registration; until then a head reaches no worker.
        let filled = async {
            while !app
                .policy_registry
                .hash_rings_are_current(&app.worker_registry)
            {
                tokio::time::sleep(Duration::from_millis(1)).await;
            }
        };
        let filled = tokio::time::timeout(Duration::from_secs(10), filled).await;
        assert!(filled.is_ok(), "the rings follow the registration");
        let placed = |prompt: &[u32]| {
            let inputs = PlacementInputs {
                tokens: Some(prompt),
                ..PlacementInputs::default()
            };
            let placed = select_single(
                &app.worker_registry,
                &app.policy_registry,
                MODEL,
                RoutingPool::HttpRegular,
                None,
                inputs,
                Stated::nothing,
            )
            .expect("a worker takes the request");
            placed.worker().url().to_owned()
        };
        let long = [7_u32; 256];
        let kept = placed(&long);
        assert!((0..32).all(|_| placed(&long) == kept), "a long prompt");
        let short = &long[..255];
        assert!(
            (0..64).any(|_| placed(short) != placed(short)),
            "a short one"
        );
    }
    for host in tables() {
        let ended = refusal(ringed(&["ring", "spare"]), host).await;
        assert_eq!(
            ended,
            "Grand Central: profiles.spare: a second profile that reads a hash ring in a \
             document that matches by a fact of the request is not in this build"
        );
    }
}

#[tokio::test]
async fn the_start_takes_a_canary_profile_with_a_ring_place_of_its_own() {
    const BY: &str = "x-canary";
    let document: PolicySpec = serde_json::from_value(serde_json::json!({
        "apiVersion": "smg.policy/v1",
        "generation": 1,
        "view": { "headers": [BY] },
        "profiles": {
            "default": { "pick": "random" },
            "ring": {
                "score": [{ "consistent-hash": { "prefix_tokens": 256 } }],
                "pick": "best",
            },
        },
        "bindings": [{
            "match": { "model": "*" },
            "profile": "default",
            "canary": { "profile": "ring", "header": { "name": BY, "values": ["on"] } },
        }],
    }))
    .expect("a policy spec");
    for host in tables() {
        let config = RouterConfig {
            grand_central: true,
            policy_spec: Some(document.clone()),
            ..RouterConfig::default()
        };
        let app = build_app_context(&ServerConfig::minimal(config), host)
            .await
            .expect("the gateway's requests state a canary profile's places");
        register_workers(&app);
        let filled = async {
            while !app
                .policy_registry
                .hash_rings_are_current(&app.worker_registry)
            {
                tokio::time::sleep(Duration::from_millis(1)).await;
            }
        };
        let filled = tokio::time::timeout(Duration::from_secs(10), filled).await;
        assert!(filled.is_ok(), "the rings follow the registration");
        let mut taken = HeaderMap::new();
        taken.insert(BY, HeaderValue::from_static("on"));
        let left = HeaderMap::new();
        let long = [7_u32; 256];
        let placed = |headers: &HeaderMap| {
            let inputs = PlacementInputs {
                tokens: Some(&long),
                headers: Some(headers),
                ..PlacementInputs::default()
            };
            let placed = select_single(
                &app.worker_registry,
                &app.policy_registry,
                MODEL,
                RoutingPool::HttpRegular,
                None,
                inputs,
                Stated::nothing,
            )
            .expect("a worker takes the request");
            placed.worker().url().to_owned()
        };
        let kept = placed(&taken);
        assert!((0..32).all(|_| placed(&taken) == kept), "the canary's");
        assert!(
            (0..64).any(|_| placed(&left) != placed(&left)),
            "the binding's own"
        );
    }
}

#[tokio::test]
async fn the_start_takes_two_ring_rules_for_one_model_beside_a_match() {
    let document: PolicySpec = serde_json::from_value(serde_json::json!({
        "apiVersion": "smg.policy/v1",
        "generation": 1,
        "profiles": {
            "near": {
                "score": [{ "consistent-hash": { "prefix_tokens": 16 } }],
                "pick": "best",
            },
            "ring": {
                "score": [{ "consistent-hash": { "prefix_tokens": 256 } }],
                "pick": "best",
            },
        },
        "bindings": [
            { "match": { "model": "*", "prompt_tokens": { "min": 256 } }, "profile": "ring" },
            { "match": { "model": "*" }, "profile": "near" },
        ],
    }))
    .expect("a policy spec");
    for host in tables() {
        let config = RouterConfig {
            grand_central: true,
            policy_spec: Some(document.clone()),
            ..RouterConfig::default()
        };
        let app = build_app_context(&ServerConfig::minimal(config), host)
            .await
            .expect("the gateway's requests state the deciding profile's places");
        register_workers(&app);
        let filled = async {
            while !app
                .policy_registry
                .hash_rings_are_current(&app.worker_registry)
            {
                tokio::time::sleep(Duration::from_millis(1)).await;
            }
        };
        let filled = tokio::time::timeout(Duration::from_secs(10), filled).await;
        assert!(filled.is_ok(), "the rings follow the registration");
        let placed = |tail: u32, len: usize| {
            let mut prompt = vec![7_u32; 16];
            prompt.resize(len, tail);
            let inputs = PlacementInputs {
                tokens: Some(&prompt),
                ..PlacementInputs::default()
            };
            let placed = select_single(
                &app.worker_registry,
                &app.policy_registry,
                MODEL,
                RoutingPool::HttpRegular,
                None,
                inputs,
                Stated::nothing,
            )
            .expect("a worker takes the request");
            placed.worker().url().to_owned()
        };
        let kept = placed(0, 255);
        assert!(
            (1..64).all(|tail| placed(tail, 255) == kept),
            "short prompts: one head of sixteen"
        );
        let first = placed(0, 256);
        assert!(
            (1..64).any(|tail| placed(tail, 256) != first),
            "long prompts: a head of 256 each"
        );
    }
}

#[tokio::test]
async fn the_start_takes_a_match_by_a_requests_estimated_uncached_tokens() {
    const BLOCK: usize = 16;
    const BOUND: usize = 2 * BLOCK;
    let estimating = |named: bool| {
        let mut last = serde_json::json!({ "match": { "model": "*" }, "profile": "default" });
        if named {
            last["override"] = serde_json::json!("allowed");
        }
        let document: PolicySpec = serde_json::from_value(serde_json::json!({
            "apiVersion": "smg.policy/v1",
            "generation": 1,
            "profiles": {
                "default": { "pick": "random" },
                "twin": { "pick": "round-robin" },
                "turns": { "pick": "round-robin" },
            },
            "bindings": [
                {
                    "match": { "model": "*", "uncached_tokens": { "min": BOUND } },
                    "profile": "default",
                    "compare": "twin",
                },
                last,
            ],
        }))
        .expect("a policy spec");
        RouterConfig {
            grand_central: true,
            policy_spec: Some(document),
            ..RouterConfig::default()
        }
    };
    let tokens: Vec<u32> = (0..48).collect();
    for host in tables() {
        let app = build_app_context(&ServerConfig::minimal(estimating(false)), host)
            .await
            .expect("the engine estimates a gateway's request");
        let engine = app.policy_registry.engine().expect("the engine started");
        let monitor = app
            .kv_event_monitor
            .as_ref()
            .expect("the cache-event monitor");
        let index = Arc::new(KvIndex::chain());
        monitor.set_index(MODEL, Arc::clone(&index));
        monitor.set_block_size(MODEL, BLOCK);
        register_workers(&app);
        let shadowed = |prompt: &[u32]| {
            let inputs = PlacementInputs {
                tokens: Some(prompt),
                ..PlacementInputs::default()
            };
            let placed = select_single(
                &app.worker_registry,
                &app.policy_registry,
                MODEL,
                RoutingPool::HttpRegular,
                None,
                inputs,
                Stated::nothing,
            );
            assert!(placed.is_ok(), "{} tokens", prompt.len());
            let mut counted = 0;
            let _ = engine.shadow_counts(|count| {
                if count.binding == 0 {
                    counted += count.count;
                }
            });
            counted
        };
        assert_eq!(shadowed(&tokens[..BOUND]), 1);
        assert_eq!(shadowed(&tokens[..BOUND - 1]), 1);
        let held = KvBlock {
            block_hash: 1,
            token_ids: tokens[..BLOCK].to_vec(),
            block_size: i32::try_from(BLOCK).expect("a block's size"),
            ..Default::default()
        };
        let stored = KvCacheEvent {
            event_id: 1,
            data: Some(Data::Stored(KvBlocksStored {
                blocks: vec![held],
                ..Default::default()
            })),
        };
        let batch = KvEventBatch {
            events: vec![stored],
            ..Default::default()
        };
        let mut feed = IndexFeed::new(&index, WORKERS[1]).expect("a free worker number");
        feed.apply(&index, &batch);
        assert_eq!(shadowed(&tokens[..BOUND]), 1);
        assert_eq!(shadowed(&tokens), 2);
        assert_eq!(shadowed(&tokens[..BOUND + BLOCK - 1]), 2);
    }
    let mut named = HeaderMap::new();
    named.insert(PROFILE_HEADER.clone(), HeaderValue::from_static("turns"));
    for host in tables() {
        let app = build_app_context(&ServerConfig::minimal(estimating(true)), host)
            .await
            .expect("the field stands beside a binding that takes a name");
        let engine = app.policy_registry.engine().expect("the engine started");
        register_workers(&app);
        for prompt in [&tokens[..BOUND], &tokens[..BOUND - 1]] {
            let inputs = PlacementInputs {
                tokens: Some(prompt),
                headers: Some(&named),
                ..PlacementInputs::default()
            };
            let placed = select_single(
                &app.worker_registry,
                &app.policy_registry,
                MODEL,
                RoutingPool::HttpRegular,
                None,
                inputs,
                Stated::nothing,
            );
            assert!(placed.is_ok(), "{} tokens", prompt.len());
            let mut counted = 0;
            let _ = engine.shadow_counts(|count| {
                if count.binding == 0 {
                    counted += count.count;
                }
            });
            assert_eq!(counted, 1, "{} tokens", prompt.len());
        }
    }
}

#[tokio::test]
async fn the_start_takes_a_band_match_with_the_scheduler_on_or_off() {
    let mut system = HeaderMap::new();
    system.insert(PRIORITY_HEADER, HeaderValue::from_static("system"));
    for scheduler in [false, true] {
        for host in tables() {
            let mut config = matching(serde_json::json!({ "priority": { "min": 1 } }), scheduler);
            let spec = config.policy_spec.as_mut().expect("the supplied spec");
            spec.bindings.truncate(1);
            spec.tenants.entry("*".to_owned()).or_default().max_priority = Some(200);
            let app = build_app_context(&ServerConfig::minimal(config), host)
                .await
                .expect("the start takes the priority match");
            register_workers(&app);
            let stated = stated_by(&app);
            assert_eq!(stated, Stated::nothing());
            let place = |headers| {
                let inputs = PlacementInputs {
                    headers,
                    ..PlacementInputs::default()
                };
                select_single(
                    &app.worker_registry,
                    &app.policy_registry,
                    MODEL,
                    RoutingPool::HttpRegular,
                    None,
                    inputs,
                    || stated,
                )
            };
            assert!(place(Some(&system)).is_ok(), "{scheduler}");
            assert_eq!(
                place(None).err(),
                Some(SingleMiss::Unnamed(Some(Box::new(Unnamed::Unbound))))
            );
        }
    }
}

const ADMISSION: &str = "low";

fn admission() -> Admission {
    let admission = serde_json::json!({
        "load_limits": { "single": [{ "limit": 4, "metrics": [{ "name": "sent.requests" }] }] },
        "scheduler": {
            "retry_after_s": { "min": 1, "max": 2 },
            "queues": [{ "priority": -1, "size": 8, "timeout_ms": 1000 }],
        },
    });
    serde_json::from_value(admission).expect("an admission")
}

fn admitting(named: bool, matcher: serde_json::Value, file: &str) -> RouterConfig {
    let mut config = matching(matcher, false);
    let document = config.policy_spec.as_mut().expect("a supplied spec");
    document
        .admissions
        .insert(ADMISSION.to_owned(), admission());
    if named {
        document.bindings[0].admission = Some(ADMISSION.to_owned());
    }
    config.priority_scheduler_config = Some(file.to_owned());
    config
}

#[tokio::test]
async fn the_start_takes_admissions_that_are_off_and_decides_as_without_them() {
    let landed = |config: RouterConfig| async move {
        let host = Extensions::new().policy_stages(host_stages());
        let app = build_app_context(&ServerConfig::minimal(config), host)
            .await
            .expect("the start takes the spec");
        register_workers(&app);
        let land = |_| {
            let (pool, inputs) = (RoutingPool::HttpRegular, PlacementInputs::default());
            let (workers, policies) = (&app.worker_registry, &app.policy_registry);
            let placed = select_single(
                workers,
                policies,
                MODEL,
                pool,
                None,
                inputs,
                Stated::nothing,
            );
            let placed = placed.expect("the stage keeps one worker");
            placed.worker().url().to_owned()
        };
        (0..32).map(land).collect::<Vec<_>>()
    };
    let mut listing = configuration();
    let document = listing.policy_spec.as_mut().expect("a supplied spec");
    let bindings = serde_json::json!([
        { "match": { "model": MODEL }, "profile": "default" },
        { "match": { "model": "other-*" }, "profile": "default" },
    ]);
    document.bindings = serde_json::from_value(bindings).expect("two bindings");
    for name in [ADMISSION, "batch"] {
        document.admissions.insert(name.to_owned(), admission());
    }
    let without = landed(configuration()).await;
    assert_eq!(without, [KEPT; 32]);
    assert_eq!(landed(listing).await, without);
}

#[tokio::test]
async fn the_start_takes_a_supplied_priority_match_or_admission_without_the_schedulers_file() {
    let folder = tempdir().expect("a folder");
    let file = folder.path().join("classes.yaml");
    let file = file.to_str().expect("a path in UTF-8");
    for (named, matcher) in [
        (false, serde_json::json!({ "priority": { "min": 1 } })),
        (true, serde_json::json!({ "model": "other-*" })),
        (false, serde_json::json!({ "model": "other-*" })),
    ] {
        let config = admitting(named, matcher, file);
        let spec = config.policy_spec.as_ref().expect("the supplied spec");
        let digest = spec.digest().expect("the spec's digest");
        let app = build_app_context(&ServerConfig::minimal(config), Extensions::new())
            .await
            .expect("the start takes the spec");
        let engine = app.policy_registry.engine().expect("the engine runs");
        assert_eq!(engine.spec().digest(), Some(digest));
        assert_eq!(stated_by(&app).priority, 0);
    }
}

#[tokio::test]
async fn the_start_takes_a_supplied_rate_limit_without_the_schedulers_file() {
    let folder = tempdir().expect("a folder");
    let file = folder.path().join("classes.yaml");
    let file = file.to_str().expect("a path in UTF-8");
    let mut config = admitting(true, serde_json::json!({ "model": "other-*" }), file);
    let limit = serde_json::json!({ "requests_per_minute": 600 });
    let limits = serde_json::json!({ "rate_limits": [limit] });
    let limits: Admission = serde_json::from_value(limits).expect("an admission");
    let document = config.policy_spec.as_mut().expect("a supplied spec");
    document.admissions.insert(ADMISSION.to_owned(), limits);
    let digest = document.digest().expect("the spec's digest");
    let app = build_app_context(&ServerConfig::minimal(config), Extensions::new())
        .await
        .expect("a gateway counts a rate limit of an admission that is on");
    let engine = app.policy_registry.engine().expect("the engine runs");
    assert_eq!(engine.spec().digest(), Some(digest));
    assert_eq!(stated_by(&app).priority, 0);
}
