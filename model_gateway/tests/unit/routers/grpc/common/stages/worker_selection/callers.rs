//! The cases of a request's caller stated to Grand Central by the regular
//! selection: a first selection off the request's input, and a retry off
//! the meta and the headers the build kept. The spec in force gives one
//! tenant a profile of its own, and the bands over `default` another.
//!
//! Three cases behind them hold shapes a binding of one profile takes: a
//! hash ring by the routing key beside a match, two ring profiles of one
//! rule beside a match, and a limit beside the binding's labels. Each spec
//! is checked by the gateway's own check over its own table, and requests
//! are placed under it.
//!
//! The last case holds what the stage states of a request of no tenant
//! under a limit of tokens: no size, so the limit takes its tokens at its
//! end.

use axum::http::StatusCode;
use openai_protocol::model_card::ModelCard;
use smg_grand_central::document::PolicySpec;
use smg_worker::{identity::basic::ConnectionMode, test_support::no_health_check};

use super::{
    tests::{prepared_ctx, regular_stage, retained_plan},
    *,
};
use crate::{
    config::{types::PolicyConfig, RouterConfig},
    middleware::TenantRequestMeta,
    routers::{
        common::{
            place_request::callers::{
                asking, callers_engine_on, callers_spec_behind, leasing_callers_engine_on,
                unmatched_engine_on, Said, OWN_TENANT,
            },
            placement::{hold::limited_spec, tests::engine_on, RequestEnd, POLICY_RATE_LIMIT_CODE},
            rate_limit_cell::RateLimitCell,
        },
        grpc::backend_client::BasicWorkerBuilder,
    },
    tenant::TenantKey,
};

const MODEL: &str = "test-model";

/// A regular stage over two workers of [`MODEL`], with the registry a
/// request's context is made over.
fn workers_stage() -> (WorkerSelectionStage, Arc<WorkerRegistry>) {
    let registry = Arc::new(WorkerRegistry::new());
    for url in ["grpc://127.0.0.1:8841", "grpc://127.0.0.1:8842"] {
        let worker = BasicWorkerBuilder::new(url)
            .model(ModelCard::new(MODEL))
            .worker_type(WorkerType::Regular)
            .connection_mode(ConnectionMode::Grpc)
            .runtime_type(RuntimeType::Vllm)
            .health_config(no_health_check())
            .build();
        registry.register(Arc::new(worker)).unwrap();
    }
    (regular_stage(Arc::clone(&registry)), registry)
}

/// [`workers_stage`] whose requests Grand Central decides under the spec
/// of [`callers_engine_on`], or of [`leasing_callers_engine_on`] where
/// `leased`. With it, what the spec's profiles said.
fn stage(leased: bool) -> (WorkerSelectionStage, Arc<WorkerRegistry>, Said) {
    let (stage, registry) = workers_stage();
    let said = if leased {
        leasing_callers_engine_on(&stage.policy_registry)
    } else {
        callers_engine_on(&stage.policy_registry)
    };
    (stage, registry, said)
}

fn caller(tenant: &str) -> TenantRequestMeta {
    TenantRequestMeta::new(TenantKey::new(tenant))
}

/// What the profiles said since the last read.
fn said_since(said: &Said) -> Vec<&'static str> {
    std::mem::take(&mut *said.lock().expect("the profiles said"))
}

/// A first selection states the request's caller off its input: the
/// tenant's own profile takes the requests of its tenant and no other's,
/// and the bands' profile another tenant's request in a band over
/// `default`. A request whose input holds no meta states no caller.
#[tokio::test]
async fn a_first_selection_is_decided_by_the_binding_its_caller_names() {
    let (stage, registry, said) = stage(false);
    for (tenant, class, profile) in [
        (Some(OWN_TENANT), None, "own"),
        (Some(OWN_TENANT), Some("interactive"), "own"),
        (Some("auth:other"), None, "rest"),
        (Some("auth:other"), Some("interactive"), "high"),
        (None, Some("interactive"), "rest"),
    ] {
        let mut ctx = prepared_ctx(Arc::clone(&registry), None);
        ctx.input.tenant_request_meta = tenant.map(caller);
        ctx.input.headers = class.map(asking);
        stage.execute(&mut ctx).await.expect("a selection");
        assert_eq!(said_since(&said), [profile], "{tenant:?} {class:?}");
    }
}

/// One request of each binding, selected and then retried twice, under a
/// spec whose stages take a lease's words where `leased`. A retry holds
/// the request no more. It states the caller again off the meta and the
/// headers the build kept, so the binding its caller names decides each
/// retry as it decided the first attempt. The first answer keeps the
/// engine's side where `leased`, and none where not.
async fn each_retry_is_decided_by_the_binding_its_caller_names(leased: bool) {
    let (stage, registry, said) = stage(leased);
    let plan = retained_plan(&[1, 2, 3]);
    for (tenant, class, profile) in [
        (OWN_TENANT, None, "own"),
        ("auth:other", Some("interactive"), "high"),
        ("auth:other", None, "rest"),
    ] {
        let mut first = prepared_ctx(Arc::clone(&registry), None);
        first.input.tenant_request_meta = Some(caller(tenant));
        first.input.headers = class.map(asking);
        stage.execute(&mut first).await.expect("a selection");
        let Some(WorkerSelection::Single { worker }) = first.state.workers.as_ref() else {
            panic!("a single selection");
        };
        assert_eq!(worker.keeps_side(), leased, "{tenant} {class:?}");

        let mut retry = Box::new(first).into_dispatch().expect("the build");
        for _ in 0..2 {
            stage.reselect(&mut retry, &plan).await.expect("a retry");
        }
        assert_eq!(said_since(&said), [profile; 3], "{tenant} {class:?}");
    }
}

/// A retry is decided by the binding its caller names, where the engine
/// is owed nothing of the request.
#[tokio::test]
async fn a_retry_is_decided_by_the_binding_its_caller_names() {
    each_retry_is_decided_by_the_binding_its_caller_names(false).await;
}

/// The same where the engine is owed the request's events and the answer
/// keeps the engine's side of the request.
#[tokio::test]
async fn a_leased_retry_is_decided_by_the_binding_its_caller_names() {
    each_retry_is_decided_by_the_binding_its_caller_names(true).await;
}

/// A spec pushed between a request's two attempts decides the retry by
/// the request's caller. The spec before it matched by no caller, so the
/// first attempt stated none and read none. The retry states the caller
/// under the spec then in force: the tenant's own profile takes its
/// request, and the bands' profile another tenant's in a band over
/// `default`.
#[tokio::test]
async fn a_retry_behind_a_pushed_spec_is_decided_by_the_binding_its_caller_names() {
    let (stage, registry) = workers_stage();
    let policies = &stage.policy_registry;
    let said = unmatched_engine_on(policies);
    let plan = retained_plan(&[1, 2, 3]);
    let callers = [
        (OWN_TENANT, None, "own"),
        ("auth:other", Some("interactive"), "high"),
        ("auth:other", None, "rest"),
    ];
    let mut retries = Vec::new();
    for (tenant, class, _) in callers {
        let mut first = prepared_ctx(Arc::clone(&registry), None);
        first.input.tenant_request_meta = Some(caller(tenant));
        first.input.headers = class.map(asking);
        stage.execute(&mut first).await.expect("a selection");
        retries.push(Box::new(first).into_dispatch().expect("the build"));
    }
    assert_eq!(said_since(&said), ["rest"; 3], "no caller is stated yet");

    let (document, spec) = callers_spec_behind(&said);
    let engine = policies.engine().expect("the engine of the spec before");
    let put = policies.put_pushed(engine, &registry, document, spec);
    assert!(put.is_ok(), "the engine's next number");

    for ((tenant, class, profile), mut retry) in callers.into_iter().zip(retries) {
        stage.reselect(&mut retry, &plan).await.expect("a retry");
        assert_eq!(said_since(&said), [profile], "{tenant} {class:?}");
    }
}

/// [`workers_stage`] under a spec whose long prompts are placed on a hash
/// ring by the routing key. A prompt of eight token ids or more goes by the
/// profile `ring`, keyed by the header `x-talk`. Every other request takes
/// the workers in turn, keyed by `x-chat`. The spec is checked as a gateway
/// checks the one it hosts (`RouterConfig::hosted_policy`), over the
/// gateway's own table: the check takes a ring by the routing key beside a
/// match, and a key for each binding.
fn ring_stage() -> (WorkerSelectionStage, Arc<WorkerRegistry>) {
    hosting(
        r#"{"apiVersion":"smg.policy/v1","generation":1,
        "view":{"headers":["x-talk","x-chat"]},
        "profiles":{
            "ring":{"filter":["healthy"],"score":["consistent-hash"],"pick":"best"},
            "turns":{"filter":["healthy"],"pick":"round-robin"}},
        "bindings":[
            {"match":{"model":"*","prompt_tokens":{"min":8}},"profile":"ring",
             "routing_key":{"sources":[{"header":"x-talk"}]}},
            {"match":{"model":"*"},"profile":"turns",
             "routing_key":{"sources":[{"header":"x-chat"}]}}]}"#,
    )
}

/// [`workers_stage`] under the spec of `text`, checked as a gateway checks
/// the one it hosts, over the gateway's own table.
fn hosting(text: &str) -> (WorkerSelectionStage, Arc<WorkerRegistry>) {
    let (stage, registry) = workers_stage();
    let document: PolicySpec = serde_json::from_str(text).expect("a policy spec");
    let config = RouterConfig {
        policy: PolicyConfig::RoundRobin,
        connection_mode: ConnectionMode::Grpc,
        ..RouterConfig::default()
    };
    let table = config.stage_table(None);
    let spec = config
        .hosted_policy(&document, &table)
        .unwrap_or_else(|refused| panic!("the gateway's own check takes the spec: {refused}"));
    engine_on(&stage.policy_registry, spec);
    (stage, registry)
}

/// The worker one request of `tokens` token ids is placed on, where it
/// carries `key` under the header `name`.
async fn placed_on(
    (stage, registry): &(WorkerSelectionStage, Arc<WorkerRegistry>),
    tokens: usize,
    name: &'static str,
    key: &str,
) -> String {
    let mut ctx = prepared_ctx(Arc::clone(registry), None);
    ctx.state.preparation = Some(PreparationOutput::Generate {
        original_text: None,
        token_ids: vec![7; tokens],
    });
    let mut headers = HeaderMap::new();
    headers.insert(name, key.parse().expect("a header value"));
    ctx.input.headers = Some(headers);
    stage.execute(&mut ctx).await.expect("a selection");
    match ctx.state.workers.as_ref().expect("a selection") {
        WorkerSelection::Single { worker } => worker.url().to_string(),
        WorkerSelection::Disaggregated { .. } => panic!("a single request"),
    }
}

/// A long prompt's routing key keeps one worker on the ring the gateway
/// lends: each turn of one key is placed on the worker its first turn took,
/// and eight keys go to both workers. A short prompt takes the workers in
/// turn, whatever its key says.
#[tokio::test]
async fn a_long_prompts_key_keeps_one_worker_on_the_lent_ring() {
    let ring = ring_stage();
    let mut owners = Vec::new();
    for key in ["a", "b", "c", "d", "e", "f", "g", "h"] {
        let first = placed_on(&ring, 8, "x-talk", key).await;
        for turn in 1..=3 {
            let again = placed_on(&ring, 8, "x-talk", key).await;
            assert_eq!(again, first, "the key {key}, turn {turn}");
        }
        owners.push(first);
    }
    owners.sort_unstable();
    owners.dedup();
    assert_eq!(owners.len(), 2, "eight keys go to both workers");

    let first = placed_on(&ring, 7, "x-chat", "a").await;
    let second = placed_on(&ring, 7, "x-chat", "a").await;
    assert_ne!(first, second, "a short prompt takes the workers in turn");
}

/// [`hosting`] a spec that names two hash ring profiles of one rule for the
/// model's requests. A prompt of eight token ids or more goes by `long`,
/// and every other request by `short`. Both read the ring by the routing
/// key, and both bindings key a request by the header `x-talk`. The check
/// takes a second ring profile beside a match where one model's requests
/// read the ring alike.
fn two_rings_stage() -> (WorkerSelectionStage, Arc<WorkerRegistry>) {
    hosting(
        r#"{"apiVersion":"smg.policy/v1","generation":1,
        "view":{"headers":["x-talk"]},
        "profiles":{
            "long":{"filter":["healthy"],"score":["consistent-hash"],"pick":"best"},
            "short":{"filter":["healthy"],"score":["consistent-hash"],"pick":"best"}},
        "bindings":[
            {"match":{"model":"*","prompt_tokens":{"min":8}},"profile":"long",
             "routing_key":{"sources":[{"header":"x-talk"}]}},
            {"match":{"model":"*"},"profile":"short",
             "routing_key":{"sources":[{"header":"x-talk"}]}}]}"#,
    )
}

/// Two ring profiles of one rule place one model's requests alike on the
/// ring the gateway lends. A key's long prompt and its short prompt are
/// decided by two profiles, and each goes to the worker the key's first
/// turn took. Eight keys go to both workers.
#[tokio::test]
async fn a_keys_long_and_short_prompts_keep_one_worker_under_two_ring_profiles() {
    let rings = two_rings_stage();
    let mut owners = Vec::new();
    for key in ["a", "b", "c", "d", "e", "f", "g", "h"] {
        let first = placed_on(&rings, 8, "x-talk", key).await;
        for tokens in [7, 8, 7] {
            let again = placed_on(&rings, tokens, "x-talk", key).await;
            assert_eq!(again, first, "the key {key}, {tokens} token ids");
        }
        owners.push(first);
    }
    owners.sort_unstable();
    owners.dedup();
    assert_eq!(owners.len(), 2, "eight keys go to both workers");
}

/// The worker of [`workers_stage`] that carries the label `tier=gold` in
/// the case below.
const GOLD: &str = "grpc://127.0.0.1:8842";

/// [`hosting`] a spec whose one binding lists the label `tier=gold` and
/// stands under a rate limit. Its admission passes two requests a minute
/// and states no load limit. The worker at [`GOLD`] carries the
/// label, and the profile takes its workers in turn.
fn gold_limited_stage() -> (WorkerSelectionStage, Arc<WorkerRegistry>) {
    let text = r#"{"apiVersion":"smg.policy/v1","generation":1,
        "view":{"labels":["tier=gold"]},
        "profiles":{"turns":{"filter":["healthy"],"pick":"round-robin"}},
        "bindings":[{"match":{"model":"*"},"labels":["tier=gold"],"profile":"turns"}]}"#;
    let document: PolicySpec = serde_json::from_str(text).expect("a policy spec");
    let limits = serde_json::json!([{ "requests_per_minute": 2 }]);
    let limited = serde_json::to_string(&limited_spec(document, limits));
    let (stage, registry) = hosting(&limited.expect("the spec's text"));
    let plain = registry.get_by_url(GOLD).expect("the second worker");
    let gold = BasicWorkerBuilder::carrying(&plain).label("tier", "gold");
    registry.register_or_replace(Arc::new(gold.build()));
    (stage, registry)
}

/// A limit stands beside a binding's labels, through the stage. The
/// binding holds its requests to the worker that carries the label, and
/// its admission passes two requests a minute. Two requests are each
/// placed on the labelled worker, though the other is as free. A third is
/// over the budget: the stage answers it the limit's 429 with a
/// `Retry-After`, and no worker.
#[tokio::test]
async fn a_labelled_places_requests_take_its_worker_until_the_limit_refuses_one() {
    let limited = gold_limited_stage();
    for turn in 0..2 {
        let placed = placed_on(&limited, 3, "x-talk", "a").await;
        assert_eq!(placed, GOLD, "turn {turn}");
    }
    let (stage, registry) = &limited;
    let mut late = prepared_ctx(Arc::clone(registry), None);
    let Err(refused) = stage.execute(&mut late).await else {
        panic!("a third request is over the budget");
    };
    assert_eq!(refused.status(), StatusCode::TOO_MANY_REQUESTS);
    let code = error::extract_error_code_from_response(&refused);
    assert_eq!(code, POLICY_RATE_LIMIT_CODE);
    assert!(refused.headers().contains_key(RETRY_AFTER));
    assert!(late.state.workers.is_none());
}

/// [`hosting`] the stock single spec under one limit of its one admission:
/// `budget` tokens a minute.
fn tokens_limited_stage(budget: u32) -> (WorkerSelectionStage, Arc<WorkerRegistry>) {
    let document = PolicySpec::preset("round_robin").expect("a stock preset");
    let limits = serde_json::json!([{ "tokens_per_minute": budget }]);
    let limited = serde_json::to_string(&limited_spec(document, limits));
    hosting(&limited.expect("the spec's text"))
}

/// What the stage makes of one request of no tenant whose prompt is twelve
/// token ids: its placement, or the stage's refusal. Its route handed the
/// tenant rate limiter a cell, so the missing tenant alone keeps the size
/// from the ask.
async fn asked_by_no_tenant(
    (stage, registry): &(WorkerSelectionStage, Arc<WorkerRegistry>),
) -> Result<Placed, Box<Response>> {
    let mut ctx = prepared_ctx(Arc::clone(registry), None);
    ctx.input.rate_limit_cell = Some(Arc::new(RateLimitCell::new()));
    ctx.input.tenant_request_meta = None;
    ctx.state.preparation = Some(PreparationOutput::Generate {
        original_text: None,
        token_ids: vec![7; 12],
    });
    stage.execute(&mut ctx).await.map_err(Box::new)?;
    match ctx.state.workers.take().expect("a selection") {
        WorkerSelection::Single { worker } => Ok(worker),
        WorkerSelection::Disaggregated { .. } => panic!("a single request"),
    }
}

/// A request of no tenant under a limit of tokens is charged its tokens at
/// its end. The stage states a body's size beside a tenant alone, so the
/// ask of such a request states none. Under eight tokens a minute a prompt
/// of twelve token ids is placed all the same: it is charged one request
/// and no token, and a second passes behind it. The first one's answer
/// took four tokens and gave six. Its end states both counts, and the
/// limit takes the ten: a third request is answered the limit's 429 with a
/// `Retry-After`.
#[tokio::test]
async fn a_request_of_no_tenant_is_charged_its_tokens_at_its_end() {
    let limited = tokens_limited_stage(8);
    let Ok(first) = asked_by_no_tenant(&limited).await else {
        panic!("an ask that states no size is charged no token");
    };
    let second = asked_by_no_tenant(&limited).await;
    assert!(second.is_ok(), "no token is spent at an ask");
    assert!(first.tells_end(), "a limit of tokens takes the end");
    let guard = first.guard(None);
    let end = RequestEnd::of(&guard);
    end.add_tokens(4, 6);
    end.report(200, || true);
    drop((end, guard));
    let Err(refused) = asked_by_no_tenant(&limited).await else {
        panic!("ten of eight are spent");
    };
    assert_eq!(refused.status(), StatusCode::TOO_MANY_REQUESTS);
    let code = error::extract_error_code_from_response(&refused);
    assert_eq!(code, POLICY_RATE_LIMIT_CODE);
    assert!(refused.headers().contains_key(RETRY_AFTER));
}
