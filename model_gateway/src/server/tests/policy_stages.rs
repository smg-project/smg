//! A host's own policy stages through the context built at startup.

use std::sync::Arc;

use axum::http::{HeaderMap, HeaderValue};
use openai_protocol::{model_card::ModelCard, worker::HealthCheckConfig};
use smg_grand_central::{
    document::PolicySpec,
    engine::{fingerprint, Candidate, Constraints, Filter, RequestFacts, WorkerId},
    stages::StageRegistry,
};
use smg_worker::identity::basic::{ConnectionMode, WorkerType};
use tempfile::tempdir;

use super::super::{build_app_context, Extensions, ServerConfig};
use crate::{
    app_context::AppContext,
    config::RouterConfig,
    middleware::scheduler::PRIORITY_HEADER,
    routers::{
        common::{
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
/// Under the scheduler every tenant's highest class is `system`.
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

/// The catalog says the gateway states a band under its priority
/// scheduler alone. With the scheduler off, a spec that matches by a band
/// ends the start in the gateway's own reason, over either table. With it
/// on, the start takes the spec, and the engine is told a request's band
/// under the scheduler's classes.
#[tokio::test]
async fn the_start_takes_a_band_match_under_the_scheduler_alone() {
    let by_band = |scheduler| matching(serde_json::json!({ "priority": { "min": 1 } }), scheduler);
    let reason = "Grand Central: bindings[0].match.priority = {\"min\":1} is not a band any \
                  request is in while priority_scheduler_enabled is off";
    for host in tables() {
        let ended = refusal(by_band(false), host).await;
        assert!(ended.starts_with(reason), "{ended}");
    }
    for host in tables() {
        let app = build_app_context(&ServerConfig::minimal(by_band(true)), host)
            .await
            .expect("the scheduler is on");
        let stated = stated_by(&app);
        assert_eq!((stated.tenant, stated.priority), (0, 200));
    }
}
