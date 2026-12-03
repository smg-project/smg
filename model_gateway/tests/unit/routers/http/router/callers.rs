//! The cases of a request's caller stated to Grand Central by this
//! router's routes: the typed selection, the routes that charge no tenant,
//! the transcription's selection and the streamed relay's. The spec in
//! force gives one tenant a profile of its own, and the bands over
//! `default` another.

use openai_protocol::model_card::ModelCard;
use serde_json::json;
use smg_worker::test_support::no_health_check;

use super::{
    tests::{
        fixed_status_upstream, plain_worker, spawn_capture_stub, streamed_request, streaming_router,
    },
    *,
};
use crate::{
    config::types::PolicyConfig,
    routers::{
        common::{
            place_request::callers::{asking, callers_engine_on, Said, OWN_TENANT},
            test_support::fast_retry_config,
        },
        grpc::backend_client::BasicWorkerBuilder,
    },
    tenant::TenantKey,
};

const MODEL: &str = "m";

/// A router over one worker that serves [`MODEL`] behind an upstream that
/// answers 200 on `paths`, each request tried once. Grand Central decides
/// its requests under the spec of [`callers_engine_on`]. With it, what the
/// spec's profiles said.
async fn router_over(paths: &[&str]) -> (Router, Said) {
    let (url, _hits) = fixed_status_upstream(paths, StatusCode::OK).await;
    let worker = BasicWorkerBuilder::new(&url)
        .model(ModelCard::new(MODEL))
        .worker_type(WorkerType::Regular)
        .health_config(no_health_check())
        .build();
    let mut router = streaming_router(PolicyConfig::RoundRobin, 1024 * 1024, vec![worker]);
    router.retry_config = fast_retry_config(1);
    let said = callers_engine_on(&router.policy_registry);
    (router, said)
}

fn caller(tenant: &str) -> TenantRequestMeta {
    TenantRequestMeta::new(TenantKey::new(tenant))
}

/// What the profiles said since the last read.
fn said_since(said: &Said) -> Vec<&'static str> {
    std::mem::take(&mut *said.lock().expect("the profiles said"))
}

/// A typed request is decided by the binding its caller names. The
/// tenant's own profile takes the requests of its tenant and no other's,
/// and the bands' profile another tenant's request in a band over
/// `default`.
#[tokio::test]
async fn a_typed_request_is_decided_by_the_binding_its_caller_names() {
    let (router, said) = router_over(&["/v1/chat/completions"]).await;
    let chat = || {
        let request: ChatCompletionRequest = serde_json::from_value(json!({
            "model": MODEL,
            "messages": [{"role": "user", "content": "hello"}],
        }))
        .unwrap();
        Arc::new(request)
    };
    let interactive = asking("interactive");
    for (tenant, headers, profile) in [
        (OWN_TENANT, None, "own"),
        ("auth:other", None, "rest"),
        ("anonymous", None, "rest"),
        (OWN_TENANT, Some(&interactive), "own"),
        ("auth:other", Some(&interactive), "high"),
    ] {
        let meta = caller(tenant);
        drop(router.route_chat(headers, &meta, chat(), MODEL).await);
        assert_eq!(said_since(&said), [profile], "{tenant}");
    }
}

/// A route that charges no tenant states its request's caller all the
/// same: each of the four hands the caller apart from the charge.
#[tokio::test]
async fn a_route_that_charges_no_tenant_states_its_caller() {
    let paths = [
        "/v1/messages/count_tokens",
        "/v1/decisions",
        "/v1/systemone",
        "/v1/rerank",
    ];
    let (router, said) = router_over(&paths).await;
    for (tenant, profile) in [(OWN_TENANT, "own"), ("auth:other", "rest")] {
        let meta = caller(tenant);
        let count: CountMessageTokensRequest = serde_json::from_value(json!({
            "model": MODEL,
            "messages": [{"role": "user", "content": "hello"}],
        }))
        .unwrap();
        let counted = router.route_messages_count_tokens(None, &meta, count, MODEL);
        drop(counted.await);
        let decisions: DecisionsRequest = serde_json::from_value(json!({
            "model": MODEL,
            "input": "The sky is blue.",
            "questions": [{"type": "predicate", "instructions": "Is the sky blue?"}],
        }))
        .unwrap();
        drop(router.route_decisions(None, &meta, decisions, MODEL).await);
        let systemone: SystemOneRequest = serde_json::from_value(json!({
            "model": MODEL,
            "state": "The sky is blue.",
            "questions": {"sky": {"type": "noul"}},
        }))
        .unwrap();
        drop(router.route_systemone(None, &meta, systemone, MODEL).await);
        let rerank: RerankRequest = serde_json::from_value(json!({
            "model": MODEL,
            "query": "q",
            "documents": ["d"],
        }))
        .unwrap();
        drop(router.route_rerank(None, &meta, rerank, MODEL).await);
        assert_eq!(said_since(&said), [profile; 4], "{tenant}");
    }
}

/// A transcription's selection states its request's caller, and one whose
/// route holds no meta states none.
#[tokio::test]
async fn a_transcription_is_decided_by_the_binding_its_caller_names() {
    let (router, said) = router_over(&[]).await;
    let own = caller(OWN_TENANT);
    for (meta, profile) in [(Some(&own), "own"), (None, "rest")] {
        let placer = placement::OwnPlacer(router.policy_registry.engine());
        let inputs = PlacementInputs::default();
        let placed = router.select_transcription_worker(placer, meta, MODEL, inputs);
        drop(placed.expect("a worker"));
        assert_eq!(said_since(&said), [profile]);
    }
}

/// A streamed relay parses no body: it states the caller its tenant
/// resolution left on the request, and a request that carries no meta
/// states none. Each request here is streamed, not handed back.
#[tokio::test]
async fn a_streamed_request_states_the_caller_its_tenant_resolution_left() {
    let (url, _captured) = spawn_capture_stub("application/json", "{}").await;
    let router = streaming_router(
        PolicyConfig::RoundRobin,
        1024 * 1024,
        vec![plain_worker(&url)],
    );
    let said = callers_engine_on(&router.policy_registry);
    for (tenant, profile) in [
        (Some(OWN_TENANT), "own"),
        (Some("auth:other"), "rest"),
        (None, "rest"),
    ] {
        let mut request = streamed_request(&[b"{\"text\":\"a\"}"]);
        if let Some(tenant) = tenant {
            request.extensions_mut().insert(caller(tenant));
        }
        let response = router.route_streaming_request(request, "/generate", false);
        drop(response.await.expect("a streamed request"));
        assert_eq!(said_since(&said), [profile], "{tenant:?}");
    }
}
