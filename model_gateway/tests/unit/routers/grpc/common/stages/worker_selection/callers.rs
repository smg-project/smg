//! When a binding matches by caller, regular selection uses the request's input. After the
//! build drops the body, retries use the retained tenant and headers under the current spec.

use axum::http::StatusCode;
use openai_protocol::model_card::ModelCard;
use smg_grand_central::document::PolicySpec;
use smg_grpc_client::vllm_proto as vllm;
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
            placement::{hold::limited_spec, tests::engine_on, POLICY_RATE_LIMIT_CODE},
            rate_limit_cell::RateLimitCell,
        },
        grpc::{
            backend_client::BasicWorkerBuilder,
            context::{DispatchContext, ExecutionPlanKind, LoadGuards},
            proto_wrapper::{ProtoEmbedRequest, ProtoGenerateRequest},
        },
    },
    tenant::TenantKey,
};

const MODEL: &str = "test-model";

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

/// Only the leased spec requires events for each request it decides. In that case the first
/// answer keeps the engine's side.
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

fn said_since(said: &Said) -> Vec<&'static str> {
    std::mem::take(&mut *said.lock().expect("the profiles said"))
}

/// The tenant match wins. Other requests above `default` match `high` even without tenant metadata.
#[tokio::test]
async fn a_first_selection_is_decided_by_the_binding_its_caller_names() {
    let (stage, registry, said) = stage(false);
    for (tenant, class, profile) in [
        (Some(OWN_TENANT), None, "own"),
        (Some(OWN_TENANT), Some("interactive"), "own"),
        (Some("auth:other"), None, "rest"),
        (Some("auth:other"), Some("interactive"), "high"),
        (None, Some("interactive"), "high"),
        (None, None, "rest"),
    ] {
        let mut ctx = prepared_ctx(Arc::clone(&registry), None);
        ctx.input.tenant_request_meta = tenant.map(caller);
        ctx.input.headers = class.map(asking);
        stage.execute(&mut ctx).await.expect("a selection");
        assert_eq!(said_since(&said), [profile], "{tenant:?} {class:?}");
    }
}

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

#[tokio::test]
async fn a_retry_is_decided_by_the_binding_its_caller_names() {
    each_retry_is_decided_by_the_binding_its_caller_names(false).await;
}

#[tokio::test]
async fn a_leased_retry_is_decided_by_the_binding_its_caller_names() {
    each_retry_is_decided_by_the_binding_its_caller_names(true).await;
}

/// The first attempt neither reads nor states the caller. The pushed spec needs it on retry.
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

/// The ring reads `x-talk` before `x-chat`. Below eight tokens, placement ignores the key.
fn ring_stage() -> (WorkerSelectionStage, Arc<WorkerRegistry>) {
    hosting(
        r#"{"apiVersion":"smg.policy/v1","generation":1,
        "view":{"headers":["x-talk","x-chat"],
                "routing_key":{"sources":[{"header":"x-talk"},{"header":"x-chat"}]}},
        "profiles":{
            "ring":{"filter":["healthy"],"score":["consistent-hash"],"pick":"best"},
            "turns":{"filter":["healthy"],"pick":"round-robin"}},
        "bindings":[
            {"match":{"model":"*","prompt_tokens":{"min":8}},"profile":"ring"},
            {"match":{"model":"*"},"profile":"turns"}]}"#,
    )
}

/// Validate against the gateway's own stage table, as at startup.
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

/// The gateway accepts two ring profiles here when both use the same rule for this model.
fn two_rings_stage() -> (WorkerSelectionStage, Arc<WorkerRegistry>) {
    hosting(
        r#"{"apiVersion":"smg.policy/v1","generation":1,
        "view":{"headers":["x-talk"],"routing_key":{"sources":[{"header":"x-talk"}]}},
        "profiles":{
            "long":{"filter":["healthy"],"score":["consistent-hash"],"pick":"best"},
            "short":{"filter":["healthy"],"score":["consistent-hash"],"pick":"best"}},
        "bindings":[
            {"match":{"model":"*","prompt_tokens":{"min":8}},"profile":"long"},
            {"match":{"model":"*"},"profile":"short"}]}"#,
    )
}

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

const GOLD: &str = "grpc://127.0.0.1:8842";

/// The labelled binding has a rate limit but no load limit.
fn gold_limited_stage() -> (WorkerSelectionStage, Arc<WorkerRegistry>) {
    let text = r#"{"apiVersion":"smg.policy/v1","generation":1,
        "view":{"labels":["tier=gold"]},
        "profiles":{"turns":{"filter":["healthy"],"pick":"round-robin"}},
        "bindings":[{"match":{"model":"*"},"labels":["tier=gold"],"profile":"turns"}]}"#;
    let document: PolicySpec = serde_json::from_str(text).expect("a policy spec");
    let limits = serde_json::json!([
        { "by": "admission", "requests_per_minute": 2, "mode": "enforce" }
    ]);
    let limited = serde_json::to_string(&limited_spec(document, limits));
    let (stage, registry) = hosting(&limited.expect("the spec's text"));
    let plain = registry.get_by_url(GOLD).expect("the second worker");
    let gold = BasicWorkerBuilder::carrying(&plain).label("tier", "gold");
    registry.register_or_replace(Arc::new(gold.build()));
    (stage, registry)
}

/// Both workers are free, so only the label restricts placement to `GOLD`.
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

fn token_limit_document(generation: u64, budget: Option<u32>) -> PolicySpec {
    let text = format!(
        r#"{{"apiVersion":"smg.policy/v1","generation":{generation},
        "profiles":{{"turns":{{"filter":["healthy"],"pick":"round-robin"}}}},
        "bindings":[{{"match":{{"model":"*"}},"profile":"turns"}}]}}"#
    );
    let document: PolicySpec = serde_json::from_str(&text).expect("a policy spec");
    match budget {
        Some(tokens) => limited_spec(
            document,
            serde_json::json!([
                { "by": "admission", "tokens_per_minute": tokens, "mode": "enforce" }
            ]),
        ),
        None => document,
    }
}

fn token_limited_stage(budget: u32) -> (WorkerSelectionStage, Arc<WorkerRegistry>) {
    let text = serde_json::to_string(&token_limit_document(1, Some(budget))).expect("spec json");
    hosting(&text)
}

fn assert_rate_limited(refused: &Response) {
    assert_eq!(refused.status(), StatusCode::TOO_MANY_REQUESTS);
    assert_eq!(
        error::extract_error_code_from_response(refused),
        POLICY_RATE_LIMIT_CODE
    );
}

fn retained_generate(ids: &[u32]) -> ProtoGenerateRequest {
    ProtoGenerateRequest::Vllm(Box::new(vllm::GenerateRequest {
        request_id: "retained".to_string(),
        input: Some(vllm::generate_request::Input::Tokenized(
            vllm::TokenizedInput {
                original_text: String::new(),
                input_ids: ids.to_vec(),
            },
        )),
        ..Default::default()
    }))
}

fn retained_embed(ids: &[u32]) -> ProtoEmbedRequest {
    ProtoEmbedRequest::Vllm(Box::new(vllm::EmbedRequest {
        request_id: "retained".to_string(),
        tokenized: Some(vllm::TokenizedInput {
            original_text: String::new(),
            input_ids: ids.to_vec(),
        }),
    }))
}

fn note_failed_attempt(retry: &mut DispatchContext) {
    for engine in retry.workers.iter().flat_map(WorkerSelection::engines) {
        placement::note_tried(&mut retry.tried, engine);
    }
}

fn settle(workers: WorkerSelection, tokens_in: u32, tokens_out: u32) {
    let guards = LoadGuards::new(&workers, None);
    let end = workers.end(Some(&guards));
    end.add_tokens(tokens_in, tokens_out);
    end.report(200, || true);
    drop((end, guards, workers));
}

fn chargeable_ctx(registry: Arc<WorkerRegistry>, ids: &[u32]) -> RequestContext {
    let mut ctx = prepared_ctx(registry, None);
    ctx.input.tenant_request_meta = Some(caller(OWN_TENANT));
    ctx.input.rate_limit_cell = Some(Arc::new(RateLimitCell::new()));
    ctx.state.preparation = Some(PreparationOutput::Generate {
        original_text: None,
        token_ids: ids.to_vec(),
    });
    ctx
}

/// Regular retries with `tried` populated (as the pipeline records failed engines)
/// skip a second admission charge and state the retained plan's total input tokens
/// so lease settlement charges prompt usage beyond the stated size.
#[tokio::test]
async fn a_retry_states_its_bodys_tokens_under_a_token_limit() {
    // Single plan: budget 5, first attempt spends 3 (2 left). Retry with `tried`
    // populated is admitted past the budget (charge-once), then reporting 6 prompt
    // tokens debits the excess (6 - 3 = 3) so a fresh 2-token request is refused.
    let (stage, registry) = token_limited_stage(5);
    let mut first = chargeable_ctx(Arc::clone(&registry), &[1, 2, 3]);
    stage
        .execute(&mut first)
        .await
        .expect("first attempt (3/5)");

    let mut retry = Box::new(first).into_dispatch().expect("the build");
    note_failed_attempt(&mut retry);
    let plan = retained_plan(&[1, 2, 3]);
    stage
        .reselect(&mut retry, &plan)
        .await
        .expect("retry with tried engine is not charged again");
    settle(retry.workers.take().expect("retry worker"), 6, 0);

    let mut fresh = chargeable_ctx(Arc::clone(&registry), &[1, 2]);
    let Err(refused) = stage.execute(&mut fresh).await else {
        panic!("fresh request must be refused after retry excess debit (6/5)");
    };
    assert_rate_limited(&refused);
    assert!(refused.headers().contains_key(RETRY_AFTER));

    // Batched completion/decisions plans sum every prompt (2 + 3 = 5):
    // budget 8, first attempt spends 5 (3 left), retry settles with 7 prompt tokens
    // (delta = 7 - 5 = 2 -> total 7/8, leaving 1 token).
    let (stage, registry) = token_limited_stage(8);
    let mut first = chargeable_ctx(Arc::clone(&registry), &[1, 2, 3, 4, 5]);
    stage
        .execute(&mut first)
        .await
        .expect("first attempt (5/8)");
    let mut retry = Box::new(first).into_dispatch().expect("the build");
    note_failed_attempt(&mut retry);
    let batch = ExecutionPlan::Batch {
        kind: ExecutionPlanKind::Single,
        shared_request_id: "batch".to_string(),
        requests: vec![retained_generate(&[1, 2]), retained_generate(&[3, 4, 5])],
    };
    stage
        .reselect(&mut retry, &batch)
        .await
        .expect("batched retry is not charged again");
    settle(retry.workers.take().expect("retry worker"), 7, 0);

    let mut fits = chargeable_ctx(Arc::clone(&registry), &[1]);
    stage
        .execute(&mut fits)
        .await
        .expect("1 token left proves batch stated all 5 tokens, not first prompt alone");
    let mut over = chargeable_ctx(Arc::clone(&registry), &[1]);
    let Err(refused) = stage.execute(&mut over).await else {
        panic!("budget exhausted proves batch stated 5, not 0 or a doubled count");
    };
    assert_rate_limited(&refused);

    // Batched embedding plans sum every input (2 + 3 = 5) the same way.
    let (stage, registry) = token_limited_stage(8);
    let mut first = chargeable_ctx(Arc::clone(&registry), &[1, 2, 3, 4, 5]);
    stage
        .execute(&mut first)
        .await
        .expect("first attempt (5/8)");
    let mut retry = Box::new(first).into_dispatch().expect("the build");
    note_failed_attempt(&mut retry);
    let embed_batch = ExecutionPlan::EmbedBatch {
        shared_request_id: "embed-batch".to_string(),
        requests: vec![retained_embed(&[1, 2]), retained_embed(&[3, 4, 5])],
    };
    stage
        .reselect(&mut retry, &embed_batch)
        .await
        .expect("embed-batch retry is not charged again");
    settle(retry.workers.take().expect("retry worker"), 7, 0);

    let mut fits = chargeable_ctx(Arc::clone(&registry), &[1]);
    stage
        .execute(&mut fits)
        .await
        .expect("1 token left proves embed batch stated all 5 tokens");
    let mut over = chargeable_ctx(Arc::clone(&registry), &[1]);
    let Err(refused) = stage.execute(&mut over).await else {
        panic!("budget exhausted proves embed batch stated 5, not 0 or a doubled count");
    };
    assert_rate_limited(&refused);

    // Uncharged routes (no rate_limit_cell or no caller) state 0 tokens (`Again::Unsized`),
    // so reported prompt usage on retry does not debit the admission budget.
    for (has_cell, has_caller) in [(false, true), (true, false)] {
        let (stage, registry) = token_limited_stage(5);
        let mut first = prepared_ctx(Arc::clone(&registry), None);
        first.input.tenant_request_meta = has_caller.then(|| caller(OWN_TENANT));
        first.input.rate_limit_cell = has_cell.then(|| Arc::new(RateLimitCell::new()));
        first.state.preparation = Some(PreparationOutput::Generate {
            original_text: None,
            token_ids: vec![1, 2, 3, 4, 5],
        });
        stage.execute(&mut first).await.expect("uncharged first");
        let mut retry = Box::new(first).into_dispatch().expect("the build");
        note_failed_attempt(&mut retry);
        stage
            .reselect(&mut retry, &retained_plan(&[1, 2, 3, 4, 5]))
            .await
            .expect("uncharged retry");
        settle(retry.workers.take().expect("retry worker"), 12, 0);

        let mut fresh = chargeable_ctx(Arc::clone(&registry), &[1, 2, 3, 4, 5]);
        stage
            .execute(&mut fresh)
            .await
            .expect("uncharged retry stated 0 so prompt excess did not spend the budget");
    }
}

/// First attempt runs under a spec without a token limit; retry with `tried` populated
/// runs behind a pushed token limit and settles excess prompt usage against it.
#[tokio::test]
async fn a_retry_behind_a_pushed_token_limit_spec_states_its_bodys_tokens() {
    let text = serde_json::to_string(&token_limit_document(1, None)).expect("spec json");
    let (stage, registry) = hosting(&text);
    let mut first = chargeable_ctx(Arc::clone(&registry), &[1, 2, 3]);
    stage.execute(&mut first).await.expect("first attempt");
    let mut retry = Box::new(first).into_dispatch().expect("the build");
    note_failed_attempt(&mut retry);

    let document = token_limit_document(2, Some(4));
    let config = RouterConfig {
        policy: PolicyConfig::RoundRobin,
        connection_mode: ConnectionMode::Grpc,
        ..RouterConfig::default()
    };
    let table = config.stage_table(None);
    let spec = config
        .hosted_policy(&document, &table)
        .expect("hosted policy");
    let engine = stage.policy_registry.engine().expect("engine");
    stage
        .policy_registry
        .put_pushed(engine, &registry, document, spec)
        .expect("push token-limited spec");

    let plan = retained_plan(&[1, 2, 3]);
    stage
        .reselect(&mut retry, &plan)
        .await
        .expect("retry behind pushed spec is not charged at admission");
    settle(retry.workers.take().expect("retry worker"), 7, 0);

    let mut fresh = chargeable_ctx(Arc::clone(&registry), &[1, 2]);
    let Err(refused) = stage.execute(&mut fresh).await else {
        panic!("fresh request must be refused after pushed-spec retry debited excess (4/4)");
    };
    assert_rate_limited(&refused);
}
