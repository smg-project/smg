//! A retry under Grand Central: each attempt states the workers its
//! request already tried, `not-tried` steps them aside while another
//! remains, and a rate limit judges the first attempt alone. The HTTP
//! route's own retry states them too.

use std::sync::atomic::{AtomicUsize, Ordering};

use axum::http::{header::CONTENT_TYPE, StatusCode};
use openai_protocol::chat::ChatCompletionRequest;
use smg_grand_central::document::{AppliedSpec, PolicySpec};

use super::{
    hold::limited_spec,
    tests::{engine_on, http_registry, pd_registry, MODEL},
    *,
};
use crate::{
    app_context::testing::app_context_for_tests,
    config::types::{PolicyConfig, RouterConfig},
    routers::{common::test_support::fast_retry_config, router::Router, RouterTrait},
    tenant::{RouteRequestMeta, TenantKey},
};

const URLS: [&str; 2] = ["http://w:1", "http://w:2"];

/// A gateway of two workers whose engine draws at random among the workers
/// that `healthy` and `not-tried` keep, under `limits` where some are given.
fn drawing(limits: Option<serde_json::Value>) -> (WorkerRegistry, PolicyRegistry) {
    let registry = pd_registry(&URLS.map(|url| (url, WorkerType::Regular, None)));
    let policies = PolicyRegistry::new(PolicyConfig::RoundRobin);
    let document: PolicySpec = serde_json::from_value(serde_json::json!({
        "apiVersion": "smg.policy/v1",
        "generation": 1,
        "profiles": {"p": {"filter": ["healthy", "not-tried"], "pick": "random"}},
        "bindings": [{"profile": "p"}],
    }))
    .expect("a policy spec");
    let spec = match limits {
        Some(limits) => {
            let config = RouterConfig::default();
            let limited = limited_spec(document, limits);
            let spec = config.hosted_policy(&limited, &config.stage_table(None));
            spec.expect("the gateway accepts the limits")
        }
        None => AppliedSpec::validate(&document).expect("a valid document"),
    };
    engine_on(&policies, spec);
    (registry, policies)
}

/// The worker one attempt of a request that tried `tried` is placed on,
/// or what the route answers.
fn attempt(
    gateway: &(WorkerRegistry, PolicyRegistry),
    tried: &[&str],
) -> Result<String, Box<PlacementFailure>> {
    let (registry, policies) = gateway;
    let tried: Vec<String> = tried.iter().map(|url| (*url).to_owned()).collect();
    let pool = RoutingPool::GrpcPipelineRegular;
    let inputs = PlacementInputs {
        tried: &tried,
        ..Default::default()
    };
    select_single(
        registry,
        policies,
        MODEL,
        pool,
        None,
        inputs,
        Stated::nothing,
    )
    .map(|placed| placed.worker().url().to_owned())
    .map_err(|miss| Box::new(single_failure(registry, MODEL, pool, None, miss)))
}

/// A retry goes to the worker its request has not tried, whatever the draw.
#[test]
fn a_retry_steps_aside_from_the_worker_it_tried() {
    let gateway = drawing(None);
    for _ in 0..32 {
        for (tried, other) in [(URLS[0], URLS[1]), (URLS[1], URLS[0])] {
            let placed = attempt(&gateway, &[tried]).expect("the untried worker is open");
            assert_eq!(placed, other, "after {tried}");
        }
    }
}

/// `not-tried` is soft: a retry that tried every worker is still placed.
#[test]
fn a_retry_that_tried_every_worker_is_placed_on_one_of_them() {
    let gateway = drawing(None);
    let placed = attempt(&gateway, &URLS).expect("the pool is used whole");
    assert!(URLS.contains(&placed.as_str()), "{placed}");
}

/// One request a minute passes: the next request is answered the limit's
/// 429, and the first one's retry, asked behind that refusal, is placed
/// all the same, unjudged by the limit.
#[test]
fn a_retry_is_not_refused_by_the_limit_its_first_attempt_passed() {
    let limits = serde_json::json!([
        { "by": "admission", "requests_per_minute": 1, "mode": "enforce" }
    ]);
    let gateway = drawing(Some(limits));
    let first = attempt(&gateway, &[]).expect("the first request passes the limit");
    let next = attempt(&gateway, &[]).expect_err("the next request is over the limit");
    match *next {
        PlacementFailure::Refused(answer) => {
            assert_eq!(answer.status(), StatusCode::TOO_MANY_REQUESTS);
        }
        other => panic!("{other:?}"),
    }
    attempt(&gateway, &[first.as_str()]).expect("its retry is not judged by the limit");
}

/// A loopback worker that answers its first request 503 and every later
/// one 200, and counts the requests it saw.
#[expect(
    clippy::disallowed_methods,
    reason = "the stub serves for the rest of the test process"
)]
async fn failing_once() -> (String, Arc<AtomicUsize>) {
    let hits = Arc::new(AtomicUsize::new(0));
    let seen = Arc::clone(&hits);
    let app = axum::Router::new().fallback(move || {
        let status = match seen.fetch_add(1, Ordering::SeqCst) {
            0 => StatusCode::SERVICE_UNAVAILABLE,
            _ => StatusCode::OK,
        };
        async move { (status, [(CONTENT_TYPE, "application/json")], "{}") }
    });
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("a loopback port");
    let address = listener.local_addr().expect("the port's address");
    tokio::spawn(async move { axum::serve(listener, app).await });
    (format!("http://{address}"), hits)
}

/// Over three workers that each fail their first request, the route's
/// attempts go to each worker once before any again, and the fourth, every
/// worker tried, is placed all the same. A route that kept only the last
/// worker tried would send its third attempt back to the first.
#[tokio::test]
async fn the_routes_retry_tries_each_worker_before_any_again() {
    let (first, first_hits) = failing_once().await;
    let (second, second_hits) = failing_once().await;
    let (third, third_hits) = failing_once().await;
    let config = RouterConfig {
        policy: PolicyConfig::RoundRobin,
        retry: fast_retry_config(4),
        ..RouterConfig::default()
    };
    let registry = http_registry(&[first.as_str(), second.as_str(), third.as_str()]);
    let app = app_context_for_tests(config, Arc::new(registry));
    let document: PolicySpec = serde_json::from_value(serde_json::json!({
        "apiVersion": "smg.policy/v1",
        "generation": 1,
        "profiles": {"p": {"filter": ["healthy", "not-tried"], "pick": "passthrough"}},
        "bindings": [{"profile": "p"}],
    }))
    .expect("a policy spec");
    let spec = AppliedSpec::validate(&document).expect("a valid document");
    engine_on(&app.policy_registry, spec);
    let router = Router::new(&app).await.expect("the router");
    let chat: ChatCompletionRequest = serde_json::from_value(serde_json::json!({
        "model": MODEL,
        "messages": [{"role": "user", "content": "hi"}],
    }))
    .expect("a chat request");
    let caller = RouteRequestMeta::new(TenantKey::new("anonymous"));
    let answer = router
        .route_chat(None, &caller, Arc::new(chat), MODEL)
        .await;
    assert_eq!(answer.status(), StatusCode::OK);
    let mut hits = [first_hits, second_hits, third_hits].map(|hits| hits.load(Ordering::SeqCst));
    hits.sort_unstable();
    assert_eq!(hits, [1, 1, 2], "each worker tried before either again");
}
