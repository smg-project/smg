//! Like a served gateway, the harness starts Grand Central with the active policy document and
//! the supplied stage registry when enabled. Otherwise the classic policy handles the request.
//! `SMG_TEST_GRAND_CENTRAL=on` overrides the configuration in these tests.

use std::{
    sync::{Arc, Mutex},
    time::Duration,
};

use axum::{
    body::Body,
    extract::Request,
    http::{header::CONTENT_TYPE, StatusCode},
};
use openai_protocol::completion::CompletionRequest;
use serde_json::json;
use smg::{config::RouterConfig, middleware::TenantRequestMeta, tenant::TenantKey};
use smg_grand_central::{
    document::PolicySpec,
    engine::{Candidate, RequestFacts, Scorer, Target, TieBand},
    stages::{Lifecycle, StageRegistry},
    tracking::{EventSet, Lease, Outcome, ReleaseReason, Side},
};
use smg_test_harness::{
    self as common,
    grpc_harness::{
        build_grpc_router, grpc_router_config, grpc_workers, serve_canned_worker, Canned,
    },
    mock_worker::MockWorkerConfig,
    AppTestContext, TestRouterConfig, TestWorkerConfig,
};
use smg_worker::identity::basic::{RuntimeType, WorkerType};
use tower::ServiceExt;

const MODEL: &str = "harness-policy-stages-model";
const STAGE: &str = "hears";

type Heard = Arc<Mutex<Vec<&'static str>>>;

#[expect(clippy::expect_used, reason = "test helper: failures should panic")]
fn note(heard: &Heard, word: &'static str) {
    heard.lock().expect("the stage heard").push(word);
}

/// Subscribing to all lease events makes the engine lease each request placed with this scorer.
#[derive(Debug)]
struct Hears(Heard);

impl Lifecycle for Hears {
    fn hears(&self) -> EventSet {
        EventSet::LEASE
    }

    fn on_dispatched(&self, _: &Lease, _: &Target, _: Side, _: u32) {
        note(&self.0, "dispatched");
    }

    fn on_completed(&self, _: &Lease, _: &Outcome) {
        note(&self.0, "ended");
    }

    fn on_released(&self, _: &Lease, _: ReleaseReason) {
        note(&self.0, "released");
    }
}

impl Scorer for Hears {
    fn name(&self) -> &'static str {
        STAGE
    }

    fn score(&self, _: &RequestFacts<'_>, _: &[Candidate], _: &[u32], out: &mut [f32]) -> TieBand {
        note(&self.0, "scored");
        out.fill(0.0);
        TieBand::NORMALIZED
    }
}

async fn engine() -> u16 {
    serve_canned_worker(Canned {
        model: MODEL,
        gen_delay: Duration::ZERO,
        output_tokens: 2,
    })
    .await
}

#[expect(clippy::expect_used, reason = "test helper: failures should panic")]
fn completion() -> CompletionRequest {
    serde_json::from_value(json!({
        "model": MODEL,
        "prompt": "Hello Hello Hello",
        "max_tokens": 2,
        "stream": false,
    }))
    .expect("a completion request")
}

/// Records stage events in order from gateway startup. `released` means the host gave up the
/// lease before completion.
#[expect(clippy::expect_used, reason = "test helper: failures should panic")]
async fn one_request(grand_central: bool) -> Vec<&'static str> {
    let heard = Heard::default();
    let kept = Arc::clone(&heard);
    let mut stages = StageRegistry::builtin();
    stages
        .scorer(STAGE, move || {
            note(&kept, "built");
            Box::new(Hears(Arc::clone(&kept)))
        })
        .expect("a free name");
    // Registration builds the scorer once to read its name. Exclude that build.
    heard.lock().expect("the stage heard").clear();
    let document: PolicySpec = serde_json::from_value(json!({
        "apiVersion": "smg.policy/v1",
        "generation": 1,
        "profiles": { "default": { "score": [STAGE], "pick": "best" } },
    }))
    .expect("a policy document");
    let mut config = grpc_router_config()
        .regular_mode(vec![])
        .random_policy()
        .grand_central(grand_central)
        .build_unchecked();
    config.policy_spec = Some(document);
    let ports = [engine().await, engine().await];
    let workers = grpc_workers(
        &ports.map(|port| (port, WorkerType::Regular)),
        RuntimeType::TokenSpeed,
        MODEL,
    );

    let status = common::with_policy_stages(stages, async {
        let router = build_grpc_router(config, MODEL, workers).await;
        let tenant = TenantRequestMeta::new(TenantKey::new("harness-policy-stages-tenant"));
        router
            .route_completion(None, &tenant, completion(), MODEL)
            .await
            .status()
    })
    .await;
    let said = heard.lock().expect("the stage heard").clone();
    assert_eq!(status, StatusCode::OK, "{said:?}");
    said
}

const PLACED: [&str; 4] = ["built", "scored", "dispatched", "ended"];

#[tokio::test]
async fn a_scorer_the_test_lent_places_a_grpc_request_and_hears_its_dispatch_and_end() {
    assert_eq!(one_request(true).await, PLACED);
}

#[tokio::test]
async fn a_configuration_that_leaves_grand_central_off_starts_no_engine() {
    let heard = one_request(false).await;
    if common::grand_central_forced() {
        assert_eq!(heard, PLACED);
    } else {
        assert!(heard.is_empty(), "{heard:?}");
    }
}

/// Count classic policies created from startup through registration and one request, plus
/// calls to the classic policy's stand-in for placement under Grand Central.
#[expect(clippy::expect_used, reason = "test helper: failures should panic")]
async fn made_by_a_gateway(config: RouterConfig, workers: Vec<MockWorkerConfig>) -> usize {
    let gateway = AppTestContext::new_with_config(config, workers).await;
    let request = Request::builder()
        .method("POST")
        .uri("/generate")
        .header(CONTENT_TYPE, "application/json")
        .body(Body::from(
            json!({"text": "one request", "stream": false}).to_string(),
        ))
        .expect("a request");
    let answer = gateway.create_app().oneshot(request).await;
    let status = answer.expect("an answer").status();
    assert_eq!(status, StatusCode::OK, "the request is served");
    let made = gateway.app_context.policy_registry.classic_made_or_asked();
    gateway.shutdown().await;
    made
}

async fn counted_by_two_gateways(grand_central: bool, [prefill, decode]: [u16; 2]) -> [usize; 2] {
    let mut single = TestRouterConfig::round_robin(0);
    single.grand_central = grand_central;
    // A gateway's start and its one request make a large future: each is boxed.
    let single = Box::pin(made_by_a_gateway(
        single,
        vec![TestWorkerConfig::healthy(0)],
    ))
    .await;

    let url = |port: u16| format!("http://127.0.0.1:{port}");
    let mut pair = RouterConfig::builder()
        .prefill_decode_mode(vec![(url(prefill), None)], vec![url(decode)])
        .round_robin_policy()
        .host("127.0.0.1")
        .port(0)
        .worker_startup_timeout_secs(5)
        .worker_startup_check_interval_secs(1)
        .build_unchecked();
    pair.health_check.disable_health_check = true;
    pair.grand_central = grand_central;
    let workers = vec![
        TestWorkerConfig::prefill(prefill),
        TestWorkerConfig::decode(decode),
    ];
    [single, Box::pin(made_by_a_gateway(pair, workers)).await]
}

#[tokio::test]
async fn a_gateway_that_runs_grand_central_makes_and_asks_no_classic_policy() {
    assert_eq!(
        counted_by_two_gateways(true, [19_960, 19_961]).await,
        [0, 0]
    );
}

/// With Grand Central off, each gateway creates a default policy and a pair adds one per side.
#[tokio::test]
async fn a_gateway_that_leaves_grand_central_off_makes_its_classic_policies() {
    let made = if common::grand_central_forced() {
        [0, 0]
    } else {
        [1, 3]
    };
    assert_eq!(counted_by_two_gateways(false, [19_962, 19_963]).await, made);
}
