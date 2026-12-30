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
        fixed_status_upstream, plain_worker, spawn_capture_stub, streamed_request,
        streaming_router, streaming_router_with_registry,
    },
    *,
};
use crate::{
    config::types::{PolicyConfig, RouterConfig},
    routers::{
        common::{
            place_request::callers::{callers_engine_on, limiting_tokens_on},
            placement::tests::engine_registry,
            test_support::fast_retry_config,
        },
        grpc::backend_client::BasicWorkerBuilder,
    },
    tenant::TenantKey,
};

const MODEL: &str = "m";

#[derive(serde::Serialize)]
pub(crate) struct WalkedRequest {
    text: String,
    #[serde(skip)]
    walks: Arc<AtomicUsize>,
}

impl WalkedRequest {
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

fn a_caller() -> TenantRequestMeta {
    TenantRequestMeta::new(TenantKey::new("test-tenant"))
}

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

fn router_over(policies: PolicyRegistry, upstreams: &[&str], tries: u32) -> Router {
    let worker = |url: &&str| {
        BasicWorkerBuilder::new(*url)
            .model(ModelCard::new(MODEL))
            .worker_type(WorkerType::Regular)
            .health_config(no_health_check())
            .build()
    };
    let workers = upstreams.iter().map(worker).collect();
    let mut router = streaming_router_with_registry(Arc::new(policies), 1024 * 1024, workers);
    router.retry_config = fast_retry_config(tries);
    router
}

async fn router_over_one_worker(policies: PolicyRegistry) -> Router {
    let (url, _hits) = fixed_status_upstream(&["/generate"], StatusCode::OK).await;
    router_over(policies, &[&url], 1)
}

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

fn charged_size<T: TenantCharge>(
    limiter: &RateLimitManager,
    tenant: &TenantRequestMeta,
    request: &T,
    text: Option<&str>,
) -> BodyTokens {
    let estimate = tenant_rate_limit::estimate(Some(limiter), Some(tenant), request, text);
    BodyTokens::of(estimate.as_ref())
}

fn stated_first<T: TenantCharge>(callers: &Callers, request: &T) -> placement::Stated {
    stated_of_body(callers, request, Some(&BodyTokens::of(None)), None)
}

#[test]
fn a_route_states_the_limiters_estimate_of_its_body_under_a_limit_of_tokens_alone() {
    let policies = engine_registry();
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
    assert_eq!(text.estimated_input_tokens(None), 6);
    assert_eq!(stated_first(callers, &text).body_tokens, 6);
    let sized = BodyTokens::of(None);
    for _placement in 0..2 {
        let stated = stated_of_body(callers, &walked, Some(&sized), None);
        assert_eq!(stated.body_tokens, 3);
    }
    assert_eq!(walks.load(Ordering::SeqCst), 1, "sized once a request");
    assert_eq!(stated_of_body(callers, &batch, None, None), limit);
    let of_no_tenant = stated_of_body(callers, &walked, None, None);
    assert_eq!(of_no_tenant, placement::Stated::nothing());
    assert_eq!(walks.load(Ordering::SeqCst), 1, "no body is walked");
}

#[tokio::test]
async fn classic_the_typed_route_walks_no_body_under_a_limit_of_tokens() {
    let caller = a_caller();
    let policies = PolicyRegistry::new(PolicyConfig::RoundRobin);
    let router = router_over_one_worker(policies).await;
    limiting_tokens_on(&router.policy_registry);
    let walked = walks_of_one_request(&router, Some(&caller), &caller).await;
    assert_eq!(walked, (0, StatusCode::OK));
}

#[tokio::test]
async fn the_typed_route_sizes_a_body_under_a_limit_of_tokens_alone() {
    let caller = a_caller();
    let charged = Some(&caller);
    let router = router_over_one_worker(engine_registry()).await;
    let _said = callers_engine_on(&router.policy_registry);
    let walked = walks_of_one_request(&router, charged, &caller).await;
    assert_eq!(walked, (0, StatusCode::OK), "no limit of tokens");
    limiting_tokens_on(&router.policy_registry);
    let walked = walks_of_one_request(&router, charged, &caller).await;
    assert_eq!(walked, (1, StatusCode::OK), "a limit of tokens");
}

#[tokio::test]
async fn a_request_the_limiter_charged_states_the_limiters_estimate() {
    let policies = engine_registry();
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

#[tokio::test]
async fn a_request_under_the_limiter_is_walked_once_under_a_limit_of_tokens() {
    let caller = a_caller();
    let mut router = router_over_one_worker(engine_registry()).await;
    router.rate_limit_manager = Some(a_limiter());
    let _said = callers_engine_on(&router.policy_registry);
    let walked = walks_of_one_request(&router, Some(&caller), &caller).await;
    assert_eq!(walked, (1, StatusCode::OK), "no limit of tokens");
    limiting_tokens_on(&router.policy_registry);
    let walked = walks_of_one_request(&router, Some(&caller), &caller).await;
    assert_eq!(walked, (1, StatusCode::OK), "a limit of tokens");
}

#[tokio::test]
async fn a_route_that_charges_no_tenant_walks_no_body_under_a_limit_of_tokens() {
    let router = router_over_one_worker(engine_registry()).await;
    let _said = callers_engine_on(&router.policy_registry);
    limiting_tokens_on(&router.policy_registry);
    let walked = walks_of_one_request(&router, None, &a_caller()).await;
    assert_eq!(walked, (0, StatusCode::OK));
}

#[tokio::test]
async fn a_retried_request_is_sized_once_under_a_limit_of_tokens() {
    let refusing = StatusCode::SERVICE_UNAVAILABLE;
    let (first, first_hits) = fixed_status_upstream(&["/generate"], refusing).await;
    let (second, second_hits) = fixed_status_upstream(&["/generate"], refusing).await;
    let router = router_over(engine_registry(), &[&first, &second], 2);
    let _said = callers_engine_on(&router.policy_registry);
    limiting_tokens_on(&router.policy_registry);
    let caller = a_caller();

    let walked = walks_of_one_request(&router, Some(&caller), &caller).await;

    let attempts = first_hits.load(Ordering::SeqCst) + second_hits.load(Ordering::SeqCst);
    assert_eq!(attempts, 2, "the request is tried twice");
    assert_eq!(walked, (1, refusing), "and sized once");
}

#[tokio::test]
async fn a_streamed_request_is_handed_back_under_a_limit_of_tokens() {
    let (url, _captured) = spawn_capture_stub("application/json", "{}").await;
    let router = streaming_router_with_registry(
        Arc::new(engine_registry()),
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
