//! The cases of a body's own size on this router's routes, under a limit
//! of tokens: what a route states of a body it holds ([`stated_of_body`]),
//! that the typed route's call sizes the body where Grand Central decides,
//! once a request however often it is placed, that a request under the
//! tenant rate limiter states the limiter's estimate and is not walked
//! again, that a route which charges no tenant states no size, and that
//! the streamed relay hands back a request whose body it would not read,
//! or whose fleet names no model, saying why.
//! A spec sets the callers' word by an admission that is on and states
//! such a limit; each case sets it by hand ([`limiting_tokens_on`]).

use std::sync::{
    atomic::{AtomicUsize, Ordering},
    Arc,
};

use axum::http::HeaderValue;
use openai_protocol::{
    chat::ChatCompletionRequest, completion::CompletionRequest, generate::GenerateRequest,
    model_card::ModelCard,
};
use serde_json::json;
use smg_worker::test_support::no_health_check;

use super::{
    tests::{
        fixed_status_upstream, plain_worker, spawn_capture_stub, streamed_request, streaming_router,
    },
    *,
};
use crate::{
    config::types::{PolicyConfig, RouterConfig},
    routers::{
        common::{
            place_request::callers::{callers_engine_on, limiting_tokens_on},
            test_support::fast_retry_config,
        },
        grpc::backend_client::BasicWorkerBuilder,
    },
    tenant::TenantKey,
};

const MODEL: &str = "m";

/// A typed request that counts each walk of its body: each call of the
/// tenant rate limiter's estimate, the one walk the gateway has. A route's
/// case reads the count to see whether the route's call sized the body:
/// the engine reads the stated size nowhere yet, so no stage can tell. Its
/// estimate is a token a word.
#[derive(serde::Serialize)]
pub(crate) struct WalkedRequest {
    text: String,
    #[serde(skip)]
    walks: Arc<AtomicUsize>,
}

impl WalkedRequest {
    /// A request of `text`, and the count of its body's walks.
    pub(crate) fn of(text: &str) -> (Self, Arc<AtomicUsize>) {
        let walks = Arc::new(AtomicUsize::new(0));
        let request = Self {
            text: text.to_owned(),
            walks: Arc::clone(&walks),
        };
        (request, walks)
    }
}

impl GenerationRequest for WalkedRequest {
    fn is_stream(&self) -> bool {
        false
    }

    fn get_model(&self) -> Option<&str> {
        None
    }

    fn extract_text_for_routing(&self) -> String {
        self.text.clone()
    }
}

impl TenantCharge for WalkedRequest {
    fn estimated_input_tokens(&self, _routing_text: Option<&str>) -> u32 {
        self.walks.fetch_add(1, Ordering::SeqCst);
        u32::try_from(self.text.split_whitespace().count()).unwrap_or(u32::MAX)
    }
}

/// The tenant a case's request comes from.
fn a_caller() -> TenantRequestMeta {
    TenantRequestMeta::new(TenantKey::new("test-tenant"))
}

/// A tenant rate limiter over the in-memory backend, with room for every
/// request of a case. Made inside a runtime: the limiter starts its sweep
/// of idle buckets there.
pub(crate) fn a_limiter() -> Arc<RateLimitManager> {
    let dir = tempfile::tempdir().expect("a folder");
    let path = dir.path().join("rate_limit.yaml");
    let budgets = "default_policy:\n  tokens_per_minute: 1000000\n  requests_per_minute: 1000\n";
    std::fs::write(&path, budgets).expect("the budgets, written");
    let config = RouterConfig::builder()
        .tenant_rate_limit_enabled(true)
        .tenant_rate_limit_config(Some(path.to_string_lossy().into_owned()))
        .build_unchecked();
    let limiter = RateLimitManager::from_config(&config).expect("budgets that validate");
    limiter.expect("a limiter that is on")
}

/// A router over one worker a URL of `upstreams`, each serving [`MODEL`],
/// each request tried `tries` times.
fn router_over(upstreams: &[&str], tries: u32) -> Router {
    let worker = |url: &&str| {
        BasicWorkerBuilder::new(*url)
            .model(ModelCard::new(MODEL))
            .worker_type(WorkerType::Regular)
            .health_config(no_health_check())
            .build()
    };
    let workers = upstreams.iter().map(worker).collect();
    let mut router = streaming_router(PolicyConfig::RoundRobin, 1024 * 1024, workers);
    router.retry_config = fast_retry_config(tries);
    router
}

/// A router over one worker that serves [`MODEL`] behind an upstream that
/// answers 200 on `/generate`, each request tried once.
async fn router_over_one_worker() -> Router {
    let (url, _hits) = fixed_status_upstream(&["/generate"], StatusCode::OK).await;
    router_over(&[&url], 1)
}

/// The walks of a body the typed route places, and its answer's status.
/// The route states `caller` and hands the tenant rate limiter `tenant`:
/// the caller on most routes, nobody on those that reserve nothing.
async fn walks_of_one_request(
    router: &Router,
    tenant: Option<&TenantRequestMeta>,
    caller: &TenantRequestMeta,
) -> (usize, StatusCode) {
    let (request, walks) = WalkedRequest::of("one two three");
    let answer =
        router.route_typed_request_of(None, tenant, Some(caller), request, "/generate", MODEL);
    let status = answer.await.status();
    (walks.load(Ordering::SeqCst), status)
}

/// The size a route holds for `request` under `limiter`: the limiter's
/// estimate, made with the routing `text` where routing extracted one.
fn charged_size<T: TenantCharge>(
    limiter: &RateLimitManager,
    tenant: &TenantRequestMeta,
    request: &T,
    text: Option<&str>,
) -> BodyTokens {
    let estimate = tenant_rate_limit::estimate(Some(limiter), Some(tenant), request, text);
    BodyTokens::of(estimate.as_ref())
}

/// What a request's first placement states of its body on a route that
/// charges a tenant, with no limiter: nobody sized the body yet.
fn stated_first<T: TenantCharge>(callers: &Callers, request: &T) -> placement::Stated {
    stated_of_body(callers, request, Some(&BodyTokens::of(None)), None)
}

/// What a route states of a body it holds: its output limit, and under a
/// limit of tokens its own size too, by the tenant rate limiter's own
/// estimate of it: every token id of every sequence, else 1.3 tokens a
/// word, rounded up.
/// With no such limit no body is walked. Under one a request's cell is
/// filled once, and a route that holds no cell states no size.
#[test]
fn a_route_states_the_limiters_estimate_of_its_body_under_a_limit_of_tokens_alone() {
    let policies = PolicyRegistry::new(PolicyConfig::RoundRobin);
    let callers = policies.callers();
    let (walked, walks) = WalkedRequest::of("one two three");
    let generate = |body| serde_json::from_value::<GenerateRequest>(body).expect("a body");
    let batch = generate(json!({
        "model": MODEL, "input_ids": [[1, 2, 3], [4, 5]],
        "sampling_params": {"max_new_tokens": 64},
    }));
    let text = generate(json!({"model": MODEL, "text": "one two three four"}));
    let limit = placement::Stated::of_limit(Some(64));
    assert_eq!(stated_first(callers, &batch), limit);
    let unsized_walked = stated_first(callers, &walked);
    assert_eq!(unsized_walked, placement::Stated::nothing());
    assert_eq!(walks.load(Ordering::SeqCst), 0, "no body is walked");

    limiting_tokens_on(&policies);
    assert_eq!(batch.estimated_input_tokens(None), 5);
    assert_eq!(stated_first(callers, &batch), limit.sized(5));
    // Four words at 1.3 tokens a word, rounded up.
    assert_eq!(text.estimated_input_tokens(None), 6);
    assert_eq!(stated_first(callers, &text).body_tokens, 6);
    // A request's cell is filled by its first placement and read by the rest.
    let sized = BodyTokens::of(None);
    for _placement in 0..2 {
        let stated = stated_of_body(callers, &walked, Some(&sized), None);
        assert_eq!(stated.body_tokens, 3);
    }
    assert_eq!(walks.load(Ordering::SeqCst), 1, "sized once a request");
    // A route that charges no tenant holds no cell: it states the limit alone.
    assert_eq!(stated_of_body(callers, &batch, None, None), limit);
    let of_no_tenant = stated_of_body(callers, &walked, None, None);
    assert_eq!(of_no_tenant, placement::Stated::nothing());
    assert_eq!(walks.load(Ordering::SeqCst), 1, "no body is walked");
}

/// The typed route sizes a request's body where Grand Central decides
/// under a limit of tokens, once for the placement, and under no other
/// spec. A classic placement never makes the route's call: it walks no
/// body, whatever the callers' word says. These routers run no tenant
/// rate limiter, whose reserve would walk the body once more.
#[tokio::test]
async fn the_typed_route_sizes_a_body_under_a_limit_of_tokens_alone() {
    let caller = a_caller();
    let charged = Some(&caller);
    let classic = router_over_one_worker().await;
    limiting_tokens_on(&classic.policy_registry);
    let walked = walks_of_one_request(&classic, charged, &caller).await;
    assert_eq!(walked, (0, StatusCode::OK), "classic");

    let router = router_over_one_worker().await;
    let _said = callers_engine_on(&router.policy_registry);
    let walked = walks_of_one_request(&router, charged, &caller).await;
    assert_eq!(walked, (0, StatusCode::OK), "no limit of tokens");
    limiting_tokens_on(&router.policy_registry);
    let walked = walks_of_one_request(&router, charged, &caller).await;
    assert_eq!(walked, (1, StatusCode::OK), "a limit of tokens");
}

/// A request under the tenant rate limiter states the limiter's own
/// estimate of its body, and the route walks the body no second time. The
/// limiter's estimate is the body's own, whether routing handed it the
/// routing text or not: a chat whose part is no text is counted from its
/// body, and a prompt of ids at its own count.
#[tokio::test]
async fn a_request_the_limiter_charged_states_the_limiters_estimate() {
    let policies = PolicyRegistry::new(PolicyConfig::RoundRobin);
    let callers = policies.callers();
    limiting_tokens_on(&policies);
    let (limiter, tenant) = (a_limiter(), a_caller());

    let (walked, walks) = WalkedRequest::of("one two three");
    let sized = charged_size(&limiter, &tenant, &walked, None);
    assert_eq!(walks.load(Ordering::SeqCst), 1, "the limiter's walk");
    for _placement in 0..2 {
        let stated = stated_of_body(callers, &walked, Some(&sized), None);
        assert_eq!(stated.body_tokens, 3);
    }
    assert_eq!(walks.load(Ordering::SeqCst), 1, "no second walk");

    let chat: ChatCompletionRequest = serde_json::from_value(json!({
        "model": MODEL,
        "messages": [{"role": "user", "content": [
            {"type": "text", "text": "what is in this picture"},
            {"type": "image_url", "image_url": {"url": "https://example.com/a.png"}},
        ]}],
    }))
    .expect("a chat body");
    for text in [None, Some(chat.routing_text())] {
        let sized = charged_size(&limiter, &tenant, &chat, text.as_deref());
        assert_eq!(sized.of_body(&chat), chat.estimated_input_tokens(None));
    }
    let ids: CompletionRequest =
        serde_json::from_value(json!({"model": MODEL, "prompt": [1, 2, 3, 4]})).expect("a body");
    for text in [None, Some(ids.routing_text())] {
        let sized = charged_size(&limiter, &tenant, &ids, text.as_deref());
        assert_eq!(sized.of_body(&ids), 4);
    }
}

/// A request under the tenant rate limiter and under a limit of tokens is
/// walked once: the limiter's estimate, made before any dispatch, is the
/// size its placement states. Under a spec with no such limit the
/// limiter's walk is its only one too.
#[tokio::test]
async fn a_request_under_the_limiter_is_walked_once_under_a_limit_of_tokens() {
    let caller = a_caller();
    let mut router = router_over_one_worker().await;
    router.rate_limit_manager = Some(a_limiter());
    let _said = callers_engine_on(&router.policy_registry);
    let walked = walks_of_one_request(&router, Some(&caller), &caller).await;
    assert_eq!(walked, (1, StatusCode::OK), "no limit of tokens");
    limiting_tokens_on(&router.policy_registry);
    let walked = walks_of_one_request(&router, Some(&caller), &caller).await;
    assert_eq!(walked, (1, StatusCode::OK), "a limit of tokens");
}

/// A route that hands the tenant rate limiter no tenant states no size
/// under a limit of tokens: its request is placed with its caller stated
/// and its body unwalked, as a rerank's or a token count's is.
#[tokio::test]
async fn a_route_that_charges_no_tenant_walks_no_body_under_a_limit_of_tokens() {
    let router = router_over_one_worker().await;
    let _said = callers_engine_on(&router.policy_registry);
    limiting_tokens_on(&router.policy_registry);
    let walked = walks_of_one_request(&router, None, &a_caller()).await;
    assert_eq!(walked, (0, StatusCode::OK));
}

/// A request the route tries twice is placed twice and sized once under a
/// limit of tokens: the retry's placement reads the size that the first
/// attempt's left in the request's cell.
#[tokio::test]
async fn a_retried_request_is_sized_once_under_a_limit_of_tokens() {
    let refusing = StatusCode::SERVICE_UNAVAILABLE;
    let (first, first_hits) = fixed_status_upstream(&["/generate"], refusing).await;
    let (second, second_hits) = fixed_status_upstream(&["/generate"], refusing).await;
    let router = router_over(&[&first, &second], 2);
    let _said = callers_engine_on(&router.policy_registry);
    limiting_tokens_on(&router.policy_registry);
    let caller = a_caller();

    let walked = walks_of_one_request(&router, Some(&caller), &caller).await;

    let attempts = first_hits.load(Ordering::SeqCst) + second_hits.load(Ordering::SeqCst);
    assert_eq!(attempts, 2, "the request is tried twice");
    assert_eq!(walked, (1, refusing), "and sized once");
}

/// Under a limit of tokens the streamed relay sends no body on unread: the
/// request is handed back for the buffered path, with a valid tokens hint
/// or with none, since the limit charges the body's own size. With no such
/// limit both requests stream.
#[tokio::test]
async fn a_streamed_request_is_handed_back_under_a_limit_of_tokens() {
    let (url, _captured) = spawn_capture_stub("application/json", "{}").await;
    let router = streaming_router(
        PolicyConfig::RoundRobin,
        1024 * 1024,
        vec![plain_worker(&url)],
    );
    let _said = callers_engine_on(&router.policy_registry);
    let request = |hinted: bool| {
        let mut request = streamed_request(&[b"{\"text\":\"a\"}"]);
        if hinted {
            let ids = HeaderValue::from_static("7,8,9");
            request.headers_mut().insert("x-smg-routing-tokens", ids);
        }
        request
    };
    for hinted in [false, true] {
        let streamed = router.route_streaming_request(request(hinted), "/generate", false);
        drop(streamed.await.expect("a streamed request"));
    }

    limiting_tokens_on(&router.policy_registry);
    for hinted in [false, true] {
        let handed_back = router.route_streaming_request(request(hinted), "/generate", false);
        let body = handed_back.await.expect_err("a request to be read");
        let hint = body.headers().get("x-smg-routing-tokens");
        assert_eq!(hint.is_some(), hinted, "the request as it came");
    }
}

/// Why a fleet names no model for a streamed body: several models, or no
/// HTTP worker. Workers of one model name it.
#[test]
fn a_fleet_that_names_no_model_says_why() {
    let serving = |url: &str, model: &str| {
        BasicWorkerBuilder::new(url)
            .model(ModelCard::new(model))
            .worker_type(WorkerType::Regular)
            .health_config(no_health_check())
            .build()
    };
    let cases = [
        ("no worker", vec![], Err(REASON_NO_AVAILABLE_WORKER)),
        (
            "two models",
            vec![serving("http://a:8000", "a"), serving("http://b:8000", "b")],
            Err(REASON_MODEL_AMBIGUOUS),
        ),
        (
            "an untagged worker beside a model",
            vec![serving("http://a:8000", "a"), plain_worker("http://u:8000")],
            Err(REASON_MODEL_AMBIGUOUS),
        ),
        (
            "two workers of one model",
            vec![serving("http://a:8000", "a"), serving("http://c:8000", "a")],
            Ok("a"),
        ),
    ];
    for (case, workers, expected) in cases {
        let router = streaming_router(PolicyConfig::RoundRobin, 1024 * 1024, workers);
        let named = router.worker_of_the_served_model();
        let found = named.as_deref().map(|worker| worker.model_id());
        assert_eq!(found.map_err(|&reason| reason), expected, "{case}");
    }
}
