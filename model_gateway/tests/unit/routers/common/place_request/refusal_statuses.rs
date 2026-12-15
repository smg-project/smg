//! What a route answers a request that Grand Central refuses for the
//! spec's sake: a request no binding takes is answered 501
//! `no_policy_plan_for_model`, and one that names a profile its binding
//! cannot take 400 `unknown_policy_profile`. Neither reaches a worker or
//! carries a `Retry-After`.

use std::sync::atomic::{AtomicUsize, Ordering};

use axum::{
    http::{header::RETRY_AFTER, HeaderValue, StatusCode},
    response::Response,
};
use openai_protocol::chat::ChatCompletionRequest;
use smg_grand_central::document::{AppliedSpec, PolicySpec};

use super::*;
use crate::{
    app_context::testing::app_context_for_tests,
    config::types::{PolicyConfig, RouterConfig},
    routers::{
        common::{
            placement::{
                select_single, single_failure,
                tests::{engine_on, http_registry, MODEL},
                PlacementFailure, NO_PLAN_BOUND_CODE, UNKNOWN_PROFILE_CODE,
            },
            retry::is_retryable_response,
            snapshot::RoutingPool,
        },
        error,
        router::Router,
        RouterTrait,
    },
    tenant::TenantKey,
};

/// A spec of one profile under the one binding `binding` states.
fn bound_by(binding: serde_json::Value) -> AppliedSpec {
    let document: PolicySpec = serde_json::from_value(serde_json::json!({
        "apiVersion": "smg.policy/v1",
        "generation": 1,
        "profiles": {"p": {"filter": ["healthy"], "pick": "round-robin"}},
        "bindings": [binding],
    }))
    .expect("a policy spec");
    let config = RouterConfig::default();
    let spec = config.hosted_policy(&document, &config.stage_table(None));
    spec.expect("the gateway's check takes the spec")
}

/// Reads `answer` as a refusal of the spec: its status, the code the client
/// reads in `X-SMG-Error-Code` and the metric label, no hint and no retry by
/// the gateway.
fn refused_for_good(answer: &Response, status: StatusCode, code: &str) {
    assert_eq!(answer.status(), status);
    assert_eq!(answer.headers()[error::HEADER_X_SMG_ERROR_CODE], code);
    assert_eq!(error::extract_error_code_from_response(answer), code);
    assert!(answer.headers().get(RETRY_AFTER).is_none(), "no hint");
    assert!(!is_retryable_response(answer), "no retry");
}

/// A single request of a model the spec binds no plan for is answered 501,
/// and the answer names the cause, not the pool.
#[test]
fn a_single_request_no_binding_takes_is_answered_501_with_no_hint() {
    let registry = http_registry(&["http://h:1"]);
    let policies = PolicyRegistry::new(PolicyConfig::RoundRobin);
    engine_on(
        &policies,
        bound_by(serde_json::json!({"match": {"model": "other"}, "profile": "p"})),
    );
    let pool = RoutingPool::HttpRegular;
    let inputs = PlacementInputs::default();
    let miss = select_single(
        &registry,
        &policies,
        MODEL,
        pool,
        None,
        inputs,
        Stated::nothing,
    )
    .expect_err("no binding takes the model");
    assert!(miss.is_unbound(), "{miss:?}");
    match single_failure(&registry, MODEL, pool, None, miss) {
        PlacementFailure::NoPlanBound(answer) => {
            refused_for_good(&answer, StatusCode::NOT_IMPLEMENTED, NO_PLAN_BOUND_CODE);
        }
        other => panic!("{other:?}"),
    }
}

/// A loopback worker that answers every request 200 and counts the
/// requests it saw.
#[expect(
    clippy::disallowed_methods,
    reason = "the stub serves for the rest of the test process"
)]
async fn counting_worker() -> (String, Arc<AtomicUsize>) {
    let hits = Arc::new(AtomicUsize::new(0));
    let seen = Arc::clone(&hits);
    let app = axum::Router::new().fallback(move || {
        seen.fetch_add(1, Ordering::SeqCst);
        async { "{}" }
    });
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("a loopback port");
    let address = listener.local_addr().expect("the port's address");
    tokio::spawn(async move { axum::serve(listener, app).await });
    (format!("http://{address}"), hits)
}

/// What the HTTP route answers one chat of [`MODEL`] that names
/// `profile`, under `binding`, and the requests its one worker saw.
async fn routed(binding: serde_json::Value, profile: Option<&str>) -> (Response, usize) {
    let (url, hits) = counting_worker().await;
    let config = RouterConfig {
        policy: PolicyConfig::RoundRobin,
        ..RouterConfig::default()
    };
    let app = app_context_for_tests(config, Arc::new(http_registry(&[url.as_str()])));
    engine_on(&app.policy_registry, bound_by(binding));
    let router = Router::new(&app).await.expect("the router");
    let mut headers = HeaderMap::new();
    if let Some(profile) = profile {
        headers.insert(
            PROFILE_HEADER.clone(),
            HeaderValue::from_str(profile).expect("a name"),
        );
    }
    let chat: ChatCompletionRequest = serde_json::from_value(serde_json::json!({
        "model": MODEL,
        "messages": [{"role": "user", "content": "hi"}],
    }))
    .expect("a chat request");
    let caller = RouteRequestMeta::new(TenantKey::new("anonymous"));
    let answer = router
        .route_chat(Some(&headers), &caller, Arc::new(chat), MODEL)
        .await;
    (answer, hits.load(Ordering::SeqCst))
}

/// The `error.code` of `answer`'s JSON body.
async fn body_code(answer: Response) -> String {
    let bytes = axum::body::to_bytes(answer.into_body(), 100_000)
        .await
        .expect("the body");
    let body: serde_json::Value = serde_json::from_slice(&bytes).expect("a JSON body");
    body["error"]["code"]
        .as_str()
        .unwrap_or_default()
        .to_owned()
}

/// A chat of a model the spec binds no plan for is answered 501 at the
/// route, and no worker sees it.
#[tokio::test]
async fn a_routed_request_no_binding_takes_reaches_no_worker() {
    let binding = serde_json::json!({"match": {"model": "other"}, "profile": "p"});
    let (answer, hits) = routed(binding, None).await;
    refused_for_good(&answer, StatusCode::NOT_IMPLEMENTED, NO_PLAN_BOUND_CODE);
    assert_eq!(body_code(answer).await, NO_PLAN_BOUND_CODE);
    assert_eq!(hits, 0, "no worker saw the request");
}

/// A chat that names a profile its binding cannot take is answered 400 at
/// the route, and no worker sees it.
#[tokio::test]
async fn a_routed_request_naming_an_unknown_profile_reaches_no_worker() {
    let binding = serde_json::json!({"profile": "p", "override": "allowed"});
    let (answer, hits) = routed(binding, Some("nobody")).await;
    refused_for_good(&answer, StatusCode::BAD_REQUEST, UNKNOWN_PROFILE_CODE);
    assert_eq!(body_code(answer).await, UNKNOWN_PROFILE_CODE);
    assert_eq!(hits, 0, "no worker saw the request");
}
