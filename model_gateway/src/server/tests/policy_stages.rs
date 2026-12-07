//! A host's own policy stages through the context built at startup.

use std::{sync::Arc, time::Duration};

use axum::http::{HeaderMap, HeaderValue};
use openai_protocol::{model_card::ModelCard, worker::HealthCheckConfig};
use smg_grand_central::{
    document::{Admission, BindingAdmission, PolicySpec},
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
    middleware::scheduler::PRIORITY_HEADER,
    policies::kv_index::{event_monitor::bench_support::IndexFeed, index_backend::KvIndex},
    routers::{
        common::{
            place_request::PROFILE_HEADER,
            placement::{select_single, PlacementInputs, Stated},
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
/// The one worker the host's stage keeps.
const KEPT: &str = WORKERS[1];
/// The host's stage, as its table and its document name it.
const STAGE: &str = "keeps-one";

/// A host's own stage: of a request's candidates it keeps the worker at
/// [`KEPT`] alone.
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

/// The table of a host: the stock stages and its own.
fn host_stages() -> StageRegistry {
    let mut stages = StageRegistry::builtin();
    stages
        .filter(STAGE, || Box::new(KeepsOne))
        .expect("a free name");
    stages
}

/// A gateway that runs Grand Central under a supplied document. Its
/// one profile filters by the host's stage and picks at random among the
/// workers the stage kept.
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

/// The start of a gateway of `config` over what `host` added, where the
/// start is refused: the words it ends with.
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

/// A host registers a stage of its own and its document names it. The
/// gateway starts, and the engine it started runs the host's stage: every
/// request lands on the one worker that stage keeps, where a random pick
/// over the three workers would spread them.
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

/// The same document on a gateway whose host added no table. The stock
/// table does not hold the stage, and the start ends by the stage's name in
/// the validator's own words.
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

/// The rank option of the classic policies has no place in a document.
/// Beside a supplied document the start refuses it by its name.
#[tokio::test]
async fn the_rank_option_beside_a_supplied_document_is_refused_by_name() {
    let config = RouterConfig {
        dp_minimum_tokens_scheduler: true,
        ..configuration()
    };
    let host = Extensions::new().policy_stages(host_stages());
    let ended = refusal(config, host).await;
    assert!(
        ended.starts_with("Grand Central: dp_minimum_tokens_scheduler = true: "),
        "{ended}"
    );
}

/// A refused document ends the start before the gateway reads its storage
/// hook or opens a store. The hook's file is missing here too, and the
/// start ends in the document's words.
#[tokio::test]
async fn a_refused_document_ends_the_start_ahead_of_the_stores() {
    let dir = tempdir().expect("a temporary directory");
    let hook = dir.path().join("missing.wasm");
    let config = RouterConfig {
        storage_hook_wasm_path: Some(hook.to_str().expect("a UTF-8 path").to_owned()),
        ..configuration()
    };
    // The same configuration under the host's table reaches the hook.
    let host = Extensions::new().policy_stages(host_stages());
    let at_the_hook = refusal(config.clone(), host).await;
    assert!(
        at_the_hook.starts_with("failed to read WASM storage hook at "),
        "{at_the_hook}"
    );
    let ended = refusal(config, Extensions::new()).await;
    assert!(ended.starts_with("Grand Central: "), "{ended}");
}

/// The tenant a spec of these cases matches by, and a request's meta of it.
const TENANT: &str = "auth:acme";

/// A gateway that runs Grand Central under a supplied spec whose first
/// binding matches by `matcher`, with its priority scheduler on or off.
/// By the scheduler's settings every tenant's highest class is `system`.
fn matching(matcher: serde_json::Value, scheduler: bool) -> RouterConfig {
    let document: PolicySpec = serde_json::from_value(serde_json::json!({
        "apiVersion": "smg.policy/v1",
        "generation": 1,
        "profiles": { "default": { "pick": "random" } },
        "bindings": [
            { "match": matcher, "profile": "default" },
            { "match": { "model": "*" }, "profile": "default" },
        ],
    }))
    .expect("a policy spec");
    RouterConfig {
        grand_central: true,
        policy_spec: Some(document),
        priority_scheduler_enabled: scheduler,
        priority_scheduler_default_max_class: "system".to_owned(),
        ..RouterConfig::default()
    }
}

/// The two tables a gateway starts over: the stock one, and a host's own.
fn tables() -> [Extensions; 2] {
    [
        Extensions::new(),
        Extensions::new().policy_stages(host_stages()),
    ]
}

/// What the registry of a started gateway states of a request of
/// [`TENANT`] that asks for the `system` class.
fn stated_by(app: &AppContext) -> Stated {
    let meta = RouteRequestMeta::new(TenantKey::new(TENANT));
    let mut headers = HeaderMap::new();
    headers.insert(PRIORITY_HEADER, HeaderValue::from_static("system"));
    let callers = app.policy_registry.callers();
    callers.states(Stated::nothing(), Some(&headers), Some(&meta))
}

/// The gateway's catalog says it states a request's tenant. The start
/// takes a spec that matches by one, over the stock table and over a
/// host's own, and the engine it starts is told the tenant of a request
/// and no band.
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

/// The gateway's catalog says the sum of the placing calls, which read a
/// request's key off the binding that takes the request. So the start
/// takes a spec that names a routing key, a sessions rule and a shadow
/// beside a match on the request, over the stock table and over a host's
/// own. A request is placed by the binding its prompt's size names: the
/// first binding's shadow is counted once for each long prompt, and never
/// for a short one. The start takes a target source beside such a match
/// too. A long prompt goes to the worker its number counts, each time, and
/// a number past the workers places it nowhere. A short prompt's binding
/// names no target source: its number is not read.
#[tokio::test]
async fn the_start_takes_a_routing_key_and_a_shadow_beside_a_match() {
    const KEY: &str = "x-smg-routing-key";
    let keyed = |sources: serde_json::Value| {
        let document: PolicySpec = serde_json::from_value(serde_json::json!({
            "apiVersion": "smg.policy/v1",
            "generation": 1,
            "profiles": {
                "default": { "pick": "random" },
                "twin": { "pick": "round-robin" },
            },
            "bindings": [
                {
                    "match": { "model": "*", "prompt_tokens": { "min": 8 } },
                    "profile": "default",
                    "routing_key": { "sources": sources },
                    "sessions": { "ttl_s": 600 },
                    "shadow": "twin",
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
        let config = keyed(serde_json::json!([{ "header": KEY }]));
        let app = build_app_context(&ServerConfig::minimal(config), host)
            .await
            .expect("the gateway keys a request by its binding");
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
        let config = keyed(named.clone());
        let app = build_app_context(&ServerConfig::minimal(config), host)
            .await
            .expect("the gateway reads a number off the request's binding");
        register_workers(&app);
        let tokens = [7_u32; 8];
        // The worker a prompt that names `number` goes to, by its address.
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
            reached.insert(first);
        }
        assert_eq!(reached.len(), WORKERS.len(), "each number its own worker");
        assert_eq!(placed(&tokens, "3"), None, "a number past the workers");
        let short = (0..32).map(|_| placed(&tokens[..7], "0"));
        let short: std::collections::BTreeSet<_> = short.collect();
        assert!(short.len() > 1, "a short prompt names no worker");
    }
}

/// The gateway lends the engine its hash ring, and the start takes a spec
/// that holds a profile that reads the ring by a prompt's heads beside a
/// match on the request, over the stock table and over a host's own. A
/// long prompt is the ring's binding's: on the model's filled ring it
/// keeps one worker, placed again and again. A short prompt is the other
/// binding's, whose random pick spreads it over the workers. A second
/// profile that reads a ring stands where a request can reach it: the
/// case of two rules, below, holds one on each of two bindings. One that
/// no binding of the spec names, where no binding lets a request name its
/// profile, ends the start by that profile's path, in the validator's
/// words.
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
        // A model's ring follows a registration by one fill of the task
        // that keeps the rings: until then a head reaches no worker.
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

/// The gateway lends the engine its hash ring and says the sum of the
/// placing calls, whose requests state a canary profile's own places. So
/// the start takes a canary profile that reads the ring behind a binding's
/// own profile that reads none, over the stock table and over a host's
/// own. The canary takes the requests that carry a header, and places a
/// prompt by its heads: on the model's filled ring such a request keeps
/// one worker, placed again and again. A request without the header is
/// the binding's own profile's, whose random pick spreads it over the
/// workers.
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
        // A model's ring follows a registration by one fill of the task
        // that keeps the rings: until then a head reaches no worker.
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

/// The gateway lends the engine its hash ring and says the sum of the
/// placing calls, whose requests state the places of the profile that
/// decides them. So the start takes two profiles that read the ring by two
/// rules for one model's requests beside a match on the request, over the
/// stock table and over a host's own. A long prompt is `ring`'s, which
/// cuts it at 256 tokens, and a short one is `near`'s, which cuts it at
/// 16. On the model's filled ring each is placed by its own profile's
/// head. Short prompts that share their first sixteen tokens keep one
/// worker, whatever follows those. Long prompts that share no more than
/// those sixteen spread over the workers.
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
        // A model's ring follows a registration by one fill of the task
        // that keeps the rings: until then a head reaches no worker.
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
        // Where a prompt of `len` tokens goes: its first sixteen are the
        // same in every prompt, and `tail` fills the rest.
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

/// The gateway says the sum of the placing calls, which take the estimate
/// of each request's uncached tokens themselves. So the start takes a spec
/// whose binding matches by that estimate, over the stock table and over a
/// host's own, and the engine it starts reads the estimate off the monitor
/// of the workers' cache events. While no worker holds a block a prompt is
/// estimated whole: the first binding's shadow is counted once for a
/// prompt at its bound, and never for a shorter one. Once a worker's
/// events store a prompt's first block, the estimate is what lies past
/// that block. The start takes the field beside a binding that lets a
/// request name its profile too, and a request that names one is placed
/// under the binding its estimate names: a prompt at the bound is the
/// first binding's, whose shadow counts it, and a shorter one is the last
/// binding's, which takes its name.
#[tokio::test]
async fn the_start_takes_a_match_by_a_requests_estimated_uncached_tokens() {
    /// The index's block size in tokens, and the first binding's bound.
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
                    "shadow": "twin",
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
    // Three blocks of tokens.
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
        // The count of the first binding's shadow behind a placement of
        // `prompt`.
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
        // No worker holds a block: a prompt is estimated whole.
        assert_eq!(shadowed(&tokens[..BOUND]), 1);
        assert_eq!(shadowed(&tokens[..BOUND - 1]), 1);
        // A worker's events store the prompt's first block: a prompt is
        // estimated at what lies past that block.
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
    // The last binding lets a request name its profile. No worker holds a
    // block, so a prompt is estimated whole: one at the bound is the first
    // binding's, and a shorter one names its profile under the last. The
    // name is of a profile that no binding shadows: a shadow decides no
    // live request.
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

/// The catalog says the gateway states a band with its priority scheduler
/// on or off. The start takes a spec that matches by a band either way,
/// over either table, and the engine is told a request's band under the
/// scheduler's classes.
#[tokio::test]
async fn the_start_takes_a_band_match_with_the_scheduler_on_or_off() {
    let by_band = |scheduler| matching(serde_json::json!({ "priority": { "min": 1 } }), scheduler);
    for scheduler in [false, true] {
        for host in tables() {
            let app = build_app_context(&ServerConfig::minimal(by_band(scheduler)), host)
                .await
                .expect("the gateway states a band");
            let stated = stated_by(&app);
            assert_eq!((stated.tenant, stated.priority), (0, 200), "{scheduler}");
        }
    }
}

/// The name of the one admission of these cases' specs.
const ADMISSION: &str = "low";

/// An admission, on or off: under `count-only`, with one load limit of four sends
/// a worker. It holds the bands under zero.
fn admission(enabled: bool) -> Admission {
    let admission = serde_json::json!({
        "enabled": enabled,
        "load_limits": [{ "used": { "sent.requests": 1 }, "capacity": 4 }],
        "queue_timeout_ms": 1000,
        "queue_size": 8,
        "retry_after_s": { "min": 1, "max": 2 },
    });
    serde_json::from_value(admission).expect("an admission")
}

/// A gateway under a supplied spec whose first binding matches by
/// `matcher` and which lists one admission, on or off. Its priority
/// scheduler is off, and its settings name `file`, which does not exist:
/// the gateway reads no class for a band.
fn admitting(enabled: bool, matcher: serde_json::Value, file: &str) -> RouterConfig {
    let mut config = matching(matcher, false);
    let document = config.policy_spec.as_mut().expect("a supplied spec");
    document
        .admissions
        .insert(ADMISSION.to_owned(), admission(enabled));
    config.priority_scheduler_config = Some(file.to_owned());
    config
}

/// An admission that is on judges every request of its bindings by its
/// band, so its spec reads the band though no binding matches by one. The
/// start takes such a spec with the scheduler off, and a request that
/// asks for the `system` class states its band. The same spec with the
/// admission off reads nothing of a caller: the request states no band.
#[tokio::test]
async fn the_start_states_a_band_to_an_admission_that_is_on() {
    for (enabled, band) in [(true, 200), (false, 0)] {
        let mut config = matching(serde_json::json!({ "model": "*" }), false);
        let document = config.policy_spec.as_mut().expect("a supplied spec");
        document.bindings.truncate(1);
        document.bindings[0].admission = Some(BindingAdmission::Named(ADMISSION.to_owned()));
        document
            .admissions
            .insert(ADMISSION.to_owned(), admission(enabled));
        let app = build_app_context(&ServerConfig::minimal(config), Extensions::new())
            .await
            .expect("the gateway reads a band");
        assert_eq!(stated_by(&app).priority, band, "{enabled}");
    }
}

/// A spec may list admissions that are off, with bindings that name them.
/// The start takes it, and the engine decides as under the same spec with
/// no such section: every request lands on the one worker the host's
/// stage keeps, under both.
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
        { "match": { "model": MODEL }, "profile": "default", "admission": ADMISSION },
        { "match": { "model": "other-*" }, "profile": "default", "admission": "batch" },
    ]);
    document.bindings = serde_json::from_value(bindings).expect("two bindings");
    for name in [ADMISSION, "batch"] {
        document
            .admissions
            .insert(name.to_owned(), admission(false));
    }
    let without = landed(configuration()).await;
    assert_eq!(without, [KEPT; 32]);
    assert_eq!(landed(listing).await, without);
}

/// A spec reads a request's band where an admission of it is on and
/// states a load limit, under count-only too, or where a binding matches by a
/// priority, and the gateway reads a band's class by the priority
/// scheduler's settings. Where they are not read the start ends ahead of
/// the spec's own check: by the admission's name, or with none such by
/// the binding's field, and then by the settings' field, the file and the
/// reason.
#[tokio::test]
async fn the_start_refuses_a_spec_that_reads_a_band_where_it_reads_none() {
    let folder = tempdir().expect("a folder");
    let file = folder.path().join("classes.yaml");
    let file = file.to_str().expect("a path in UTF-8");
    let by_band = || serde_json::json!({ "priority": { "min": 1 } });
    let on = format!("admissions.{ADMISSION}.enabled = true");
    for (enabled, field) in [(true, on.as_str()), (false, "bindings[0].match.priority")] {
        let ended = refusal(admitting(enabled, by_band(), file), Extensions::new()).await;
        let named = format!(
            "Grand Central: {field} needs a request's priority band, and this gateway reads none: priority_scheduler_config `{file}`: reading {file}: "
        );
        assert!(ended.starts_with(&named), "{ended}");
    }
}

/// Under a spec that reads no band the same settings end no start. The
/// spec's one admission is off and its bindings match by a model: the
/// gateway runs, and the policy registry's warning says that every
/// request is in band 0.
#[tokio::test]
async fn the_start_runs_under_a_spec_that_reads_no_band_where_it_reads_none() {
    let folder = tempdir().expect("a folder");
    let file = folder.path().join("classes.yaml");
    let file = file.to_str().expect("a path in UTF-8");
    let config = admitting(false, serde_json::json!({ "model": "other-*" }), file);
    let app = build_app_context(&ServerConfig::minimal(config), Extensions::new())
        .await
        .expect("the spec reads no band");
    assert_eq!(stated_by(&app).priority, 0);
}

/// An admission of limits alone holds no request, so it reads no band:
/// one that is on ends no start for the band where the scheduler's
/// settings are not read. The spec's own check ends none either: a
/// gateway counts the admission's limits. So the gateway runs, and every
/// request is in band 0.
#[tokio::test]
async fn the_start_asks_no_band_of_an_admission_of_limits_alone() {
    let folder = tempdir().expect("a folder");
    let file = folder.path().join("classes.yaml");
    let file = file.to_str().expect("a path in UTF-8");
    let mut config = admitting(false, serde_json::json!({ "model": "other-*" }), file);
    let limit = serde_json::json!({ "requests_per_minute": 600 });
    let limits = serde_json::json!({ "enabled": true, "rate_limits": [limit] });
    let limits: Admission = serde_json::from_value(limits).expect("an admission");
    let document = config.policy_spec.as_mut().expect("a supplied spec");
    document.admissions.insert(ADMISSION.to_owned(), limits);
    let app = build_app_context(&ServerConfig::minimal(config), Extensions::new())
        .await
        .expect("a gateway counts a rate limit of an admission that is on");
    assert_eq!(stated_by(&app).priority, 0);
}

/// A gateway spec using `prefer-labels` routes requests to preferred workers
/// until they reach `cap.under`, then spills over to the general pool and
/// returns to preferred workers once the in-flight guards drop.
#[tokio::test]
async fn prefer_labels_routes_and_spills_over_when_preferred_hits_cap() {
    use std::collections::HashMap;

    const PREFERRED: &str = "http://preferred-1.invalid:8000";
    const GENERAL: &str = "http://general-1.invalid:8000";

    let document: PolicySpec = serde_json::from_value(serde_json::json!({
        "apiVersion": "smg.policy/v1",
        "generation": 1,
        "view": { "labels": ["tier=high"] },
        "profiles": {
            "default": {
                "filter": [
                    "healthy",
                    {
                        "prefer-labels": {
                            "labels": ["tier=high"],
                            "cap": {
                                "used": { "candidate.in_flight": 1 },
                                "under": 2
                            }
                        }
                    }
                ],
                "pick": "passthrough"
            }
        }
    }))
    .expect("a policy spec");

    let config = RouterConfig {
        grand_central: true,
        policy_spec: Some(document),
        ..RouterConfig::default()
    };
    let app = build_app_context(&ServerConfig::minimal(config), Extensions::new())
        .await
        .expect("the gateway starts with prefer-labels");

    let register = |url: &str, labels: HashMap<String, String>| {
        let worker = BasicWorkerBuilder::new(url)
            .model(ModelCard::new(MODEL))
            .worker_type(WorkerType::Regular)
            .connection_mode(ConnectionMode::Http)
            .health_config(HealthCheckConfig {
                disable_health_check: true,
                ..Default::default()
            })
            .labels(labels)
            .build();
        app.worker_registry
            .register(Arc::new(worker))
            .expect("the worker registers");
    };
    register(GENERAL, HashMap::new());
    register(
        PREFERRED,
        HashMap::from([("tier".to_owned(), "high".to_owned())]),
    );

    let place = || {
        select_single(
            &app.worker_registry,
            &app.policy_registry,
            MODEL,
            RoutingPool::HttpRegular,
            None,
            PlacementInputs::default(),
            Stated::nothing,
        )
        .expect("a worker is picked")
    };

    let held_1 = place();
    assert_eq!(held_1.worker().url(), PREFERRED);
    held_1.worker().increment_load();
    let held_2 = place();
    assert_eq!(held_2.worker().url(), PREFERRED);
    held_2.worker().increment_load();

    // Both slots under `cap.under: 2` are held -> spills over to `GENERAL`.
    let spilled = place();
    assert_eq!(spilled.worker().url(), GENERAL);

    held_1.worker().decrement_load();
    held_2.worker().decrement_load();
    drop(held_1);
    drop(held_2);
    drop(spilled);

    let recovered = place();
    assert_eq!(recovered.worker().url(), PREFERRED);
}

/// Dual bindings (`prefill-heavy` with `cap` and `prefill-normal` with
/// `borrow`, selected by `match.uncached_tokens`) route heavy cold prompts to
/// `pp_size=8`, spill over to `pp_size=4`, keep normal prompts isolated on
/// `pp_size=4` while uncontested, and borrow idle `pp_size=8` once `pp_size=4`
/// saturates.
#[tokio::test]
async fn prefer_labels_dual_bindings_route_spill_and_borrow_idle_workers() {
    use std::collections::HashMap;

    const BLOCK: usize = 16;
    const BOUND: usize = 32;
    const HEAVY: &str = "http://pp8-1.invalid:8000";
    const NORMAL_1: &str = "http://pp4-1.invalid:8000";
    const NORMAL_2: &str = "http://pp4-2.invalid:8000";

    let document: PolicySpec = serde_json::from_value(serde_json::json!({
        "apiVersion": "smg.policy/v1",
        "generation": 1,
        "view": { "labels": ["pp_size=8"] },
        "profiles": {
            "prefill-heavy": {
                "filter": [
                    "healthy",
                    {
                        "prefer-labels": {
                            "labels": ["pp_size=8"],
                            "cap": {
                                "used": { "candidate.in_flight": 1 },
                                "under": 2
                            }
                        }
                    }
                ],
                "score": ["least-requests"],
                "pick": "best"
            },
            "prefill-normal": {
                "filter": [
                    "healthy",
                    {
                        "prefer-labels": {
                            "without": ["pp_size=8"],
                            "borrow": {
                                "used": { "candidate.in_flight": 1 },
                                "at_least": 2,
                                "under": 1
                            }
                        }
                    }
                ],
                "score": ["least-requests"],
                "pick": "best"
            }
        },
        "bindings": [
            {
                "match": { "model": "*", "uncached_tokens": { "min": BOUND } },
                "profile": "prefill-heavy"
            },
            {
                "match": { "model": "*" },
                "profile": "prefill-normal"
            }
        ]
    }))
    .expect("a dual-binding policy spec");

    let config = RouterConfig {
        grand_central: true,
        policy_spec: Some(document),
        ..RouterConfig::default()
    };
    let app = build_app_context(&ServerConfig::minimal(config), Extensions::new())
        .await
        .expect("the gateway starts with cap + borrow dual bindings");

    let monitor = app
        .kv_event_monitor
        .as_ref()
        .expect("the cache-event monitor");
    let index = Arc::new(KvIndex::chain());
    monitor.set_index(MODEL, index);
    monitor.set_block_size(MODEL, BLOCK);

    let register = |url: &str, labels: HashMap<String, String>| {
        let worker = BasicWorkerBuilder::new(url)
            .model(ModelCard::new(MODEL))
            .worker_type(WorkerType::Regular)
            .connection_mode(ConnectionMode::Http)
            .health_config(HealthCheckConfig {
                disable_health_check: true,
                ..Default::default()
            })
            .labels(labels)
            .build();
        app.worker_registry
            .register(Arc::new(worker))
            .expect("the worker registers");
    };
    register(NORMAL_1, HashMap::new());
    register(NORMAL_2, HashMap::new());
    register(
        HEAVY,
        HashMap::from([("pp_size".to_owned(), "8".to_owned())]),
    );

    let place = |tokens: &[u32]| {
        let inputs = PlacementInputs {
            tokens: Some(tokens),
            ..PlacementInputs::default()
        };
        select_single(
            &app.worker_registry,
            &app.policy_registry,
            MODEL,
            RoutingPool::HttpRegular,
            None,
            inputs,
            Stated::nothing,
        )
        .expect("a worker is picked")
    };

    let heavy_prompt: Vec<u32> = (0..BOUND as u32).collect();
    let short_prompt: Vec<u32> = (0..16).collect();

    // Cold heavy prompt fills `HEAVY` up to `cap.under: 2`, then spills to `NORMAL_*`.
    let h1 = place(&heavy_prompt);
    assert_eq!(h1.worker().url(), HEAVY);
    h1.worker().increment_load();
    let h2 = place(&heavy_prompt);
    assert_eq!(h2.worker().url(), HEAVY);
    h2.worker().increment_load();
    let spilled = place(&heavy_prompt);
    assert_ne!(spilled.worker().url(), HEAVY);

    h1.worker().decrement_load();
    h2.worker().decrement_load();
    drop(h1);
    drop(h2);
    drop(spilled);

    // Normal prompts stay on `NORMAL_1`/`NORMAL_2` while either has `in_flight < 2`.
    let mut guards = Vec::new();
    for _ in 0..3 {
        let p = place(&short_prompt);
        assert_ne!(p.worker().url(), HEAVY);
        p.worker().increment_load();
        guards.push(p);
    }
    // Fourth normal prompt saturates both `NORMAL_*` (`in_flight == 2`).
    let p4 = place(&short_prompt);
    assert_ne!(p4.worker().url(), HEAVY);
    p4.worker().increment_load();
    guards.push(p4);

    // Both `NORMAL_*` are at `2 >= at_least: 2` and `HEAVY` is at `0 < under: 1` -> borrows `HEAVY`.
    let borrowed = place(&short_prompt);
    assert_eq!(borrowed.worker().url(), HEAVY);
    borrowed.worker().increment_load();
    guards.push(borrowed);

    // Once `HEAVY` is at `1 >= under: 1`, borrowing stops and routes back to `NORMAL_*`.
    let capped_out = place(&short_prompt);
    assert_ne!(capped_out.worker().url(), HEAVY);

    for guard in guards {
        guard.worker().decrement_load();
    }
}
