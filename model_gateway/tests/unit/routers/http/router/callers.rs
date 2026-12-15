//! `callers_engine_on` gives one tenant its own profile. For other callers, bands above
//! `default` select `high`. The routes here pass caller identity separately from charging.
//! Without tenant metadata, transcription, streamed relay and realtime setup state no caller.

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
    middleware::tenant_resolution::TakenRouteRequestMeta,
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

/// Try each request once so the profile record reflects one attempt.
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

fn said_since(said: &Said) -> Vec<&'static str> {
    std::mem::take(&mut *said.lock().expect("the profiles said"))
}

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

#[tokio::test]
async fn a_transcription_is_decided_by_the_binding_its_caller_names() {
    let (router, said) = router_over(&[]).await;
    let own = caller(OWN_TENANT);
    for (meta, profile) in [(Some(&own), "own"), (None, "rest")] {
        let placer = placement::OwnPlacer(router.policy_registry.engine());
        let inputs = PlacementInputs::default();
        let placed = router.select_transcription_worker(placer, meta, MODEL, inputs, None);
        drop(placed.expect("a worker"));
        assert_eq!(said_since(&said), [profile]);
    }
}

/// Streamed requests rely on tenant resolution because the relay parses no body.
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

async fn realtime_router() -> (Router, Said) {
    let (url, _hits) = fixed_status_upstream(&["/v1/realtime/sessions"], StatusCode::OK).await;
    let worker = BasicWorkerBuilder::new(&url)
        .model(ModelCard::new(MODEL))
        .worker_type(WorkerType::Regular)
        .label("realtime", "true")
        .health_config(no_health_check())
        .build();
    let router = streaming_router(PolicyConfig::RoundRobin, 1024 * 1024, vec![worker]);
    let said = callers_engine_on(&router.policy_registry);
    (router, said)
}

/// Selection looks up metadata at decision time and reads priority even when metadata is absent.
#[tokio::test]
async fn a_realtime_set_up_is_decided_by_the_binding_its_caller_names() {
    let (router, said) = realtime_router().await;
    let interactive = asking("interactive");
    for (tenant, headers, profile) in [
        (Some(OWN_TENANT), None, "own"),
        (Some("auth:other"), None, "rest"),
        (None, None, "rest"),
        (Some("auth:other"), Some(&interactive), "high"),
        (None, Some(&interactive), "high"),
    ] {
        let meta = tenant.map(caller);
        let handle = router.select_realtime_worker(MODEL, headers, || meta.as_ref());
        drop(handle.await.expect("a realtime worker"));
        assert_eq!(said_since(&said), [profile], "{tenant:?}");
    }
}

#[tokio::test]
async fn a_rest_set_up_states_the_caller_its_handler_lent() {
    let (router, said) = realtime_router().await;
    let own = caller(OWN_TENANT);
    let session: RealtimeSessionCreateRequest =
        serde_json::from_value(json!({"type": "realtime", "model": MODEL})).unwrap();
    let secret = RealtimeClientSecretCreateRequest {
        session: session.clone(),
    };
    let transcription: RealtimeTranscriptionSessionCreateRequest =
        serde_json::from_value(json!({"type": "transcription", "model": MODEL})).unwrap();
    for (meta, profile) in [(Some(&own), "own"), (None, "rest")] {
        drop(router.route_realtime_session(None, meta, &session).await);
        assert_eq!(said_since(&said), [profile], "a session's set-up");
        let set_up = router.route_realtime_client_secret(None, meta, &secret);
        drop(set_up.await);
        assert_eq!(said_since(&said), [profile], "a client secret's");
        let set_up = router.route_realtime_transcription_session(None, meta, &transcription);
        drop(set_up.await);
        assert_eq!(said_since(&said), [profile], "a transcription session's");
    }
}

/// The SDP check accepts a session and SHA-256 fingerprint without media.
const OFFER: &str = concat!(
    "v=0\r\no=- 1 0 IN IP4 0.0.0.0\r\ns=-\r\nt=0 0\r\n",
    "a=fingerprint:sha-256 ",
    "00:01:02:03:04:05:06:07:08:09:0A:0B:0C:0D:0E:0F:",
    "10:11:12:13:14:15:16:17:18:19:1A:1B:1C:1D:1E:1F\r\n",
);

/// Match the request extensions left by tenant resolution.
fn set_up_request(tenant: Option<&str>, body: &'static str) -> Request<Body> {
    let offer = Request::builder().header("content-type", "application/sdp");
    let mut request = offer.body(Body::from(body)).unwrap();
    if let Some(tenant) = tenant {
        request.extensions_mut().insert(caller(tenant));
    }
    request
}

/// Here the WebSocket setup lacks credentials, so it fails after worker selection.
#[tokio::test]
async fn a_set_up_on_a_socket_states_the_caller_its_request_holds() {
    let (router, said) = realtime_router().await;
    for (tenant, profile) in [(Some(OWN_TENANT), "own"), (None, "rest")] {
        let set_up = router.route_realtime_ws(set_up_request(tenant, ""), MODEL);
        drop(set_up.await);
        assert_eq!(said_since(&said), [profile], "{tenant:?}");
    }
}

/// WebRTC validates the offer before looking up the caller.
#[tokio::test]
async fn a_set_up_by_an_offer_states_the_caller_its_request_holds() {
    let (router, said) = realtime_router().await;
    for (tenant, profile) in [(Some(OWN_TENANT), "own"), (None, "rest")] {
        let set_up = router.route_realtime_webrtc(set_up_request(tenant, OFFER), MODEL);
        drop(set_up.await);
        assert_eq!(said_since(&said), [profile], "{tenant:?}");
    }
}

#[tokio::test]
async fn a_handlers_taken_meta_leaves_the_request() {
    async fn handler(
        TakenRouteRequestMeta(taken): TakenRouteRequestMeta,
        request: Request<Body>,
    ) -> String {
        let left = request.extensions().get::<TenantRequestMeta>().is_some();
        let key = taken.map_or_else(|| "none".to_string(), |meta| meta.tenant_key().to_string());
        format!("{key} left={left}")
    }
    for (tenant, answer) in [
        (Some(OWN_TENANT), "auth:acme left=false"),
        (None, "none left=false"),
    ] {
        let mut request = Request::builder().uri("/").body(Body::empty()).unwrap();
        if let Some(tenant) = tenant {
            request.extensions_mut().insert(caller(tenant));
        }
        let app = axum::Router::new().route("/", axum::routing::get(handler));
        let response = tower::ServiceExt::oneshot(app, request).await.unwrap();
        let body = to_bytes(response.into_body(), usize::MAX).await.unwrap();
        assert_eq!(&body[..], answer.as_bytes(), "{tenant:?}");
    }
}

/// Only Linux and macOS build the controller.
#[cfg(any(target_os = "linux", target_os = "macos"))]
mod under_controller {
    use std::collections::BTreeSet;

    use serde_json::Value;
    use smg_grand_central::document::PolicySpec;

    use super::{
        super::realtime_under_controller::{gateway, tell, under_a_controller, Served},
        *,
    };
    use crate::{
        app_context::worker_follower_tests::{link, until, MODEL},
        observability::cache_trace,
    };

    /// Allow extra time for a controller placement on busy machines.
    const WITHIN: Duration = Duration::from_secs(20);

    /// `x-tier: talk` keys the ring by `x-talk`. Other chats use `x-chat`.
    const KEYED: &str = r#"{"apiVersion":"smg.policy/v1","generation":1,
        "view":{"headers":["x-tier","x-talk","x-chat"]},
        "profiles":{"ring":{"filter":["healthy"],"score":["consistent-hash"],"pick":"best"}},
        "sessions":{"talk":{"sticky_header":"x-talk","inflight_cap":65535},
                    "chat":{"sticky_header":"x-chat","inflight_cap":65535}},
        "bindings":[
            {"match":{"model":"*","header":{"name":"x-tier","values":["talk"]}},
             "profile":"ring","sessions":"talk"},
            {"match":{"model":"*"},"profile":"ring","sessions":"chat"}]}"#;

    fn stating(
        tier: Option<&'static str>,
        kept: &'static str,
        varied: &'static str,
        n: usize,
    ) -> HeaderMap {
        let mut stated = HeaderMap::new();
        if let Some(tier) = tier {
            stated.insert("x-tier", HeaderValue::from_static(tier));
        }
        stated.insert(kept, HeaderValue::from_static("one"));
        let own = format!("{varied}-{n}");
        stated.insert(varied, own.parse().expect("a header value"));
        stated
    }

    /// For a placed chat, the selection row names the worker and `policy` identifies the placer.
    async fn traced_chat(router: &Router, headers: Option<&HeaderMap>) -> (StatusCode, Vec<Value>) {
        let written = json!({
            "model": MODEL,
            "messages": [{"role": "user", "content": "hello"}],
        });
        let request: ChatCompletionRequest =
            serde_json::from_value(written).expect("a chat request");
        let meta = caller("auth:other");
        let chat = router.route_chat(headers, &meta, Arc::new(request), MODEL);
        let traced = async { (chat.await.status(), cache_trace::captured_selections()) };
        cache_trace::scope(true, traced).await
    }

    async fn keyed_chat(router: &Router, stated: &HeaderMap) -> (String, bool) {
        let (_, rows) = traced_chat(router, Some(stated)).await;
        let [row] = rows.as_slice() else {
            panic!("a chat is placed once: {rows:?}");
        };
        let worker = row["worker"].as_str().expect("the worker placed");
        (worker.to_owned(), row["policy"] == "controller")
    }

    /// `chat` must return one chat's result and whether the controller placed it. A late
    /// answer leaves placement to the local engine, so try another chat.
    async fn the_controller_places<T, F>(chat: impl Fn() -> F) -> T
    where
        T: std::fmt::Debug,
        F: Future<Output = (T, bool)>,
    {
        let mut last = None;
        let asked = async {
            loop {
                match chat().await {
                    (said, true) => break said,
                    other => last = Some(other),
                }
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
        };
        let placed = tokio::time::timeout(WITHIN, asked).await;
        placed.unwrap_or_else(|_| {
            panic!("timed out waiting for a chat of the controller's: last {last:?}")
        })
    }

    /// The gateway must supply the matching binding's key. The controller derives none.
    #[tokio::test]
    async fn a_controller_places_a_chat_by_the_key_of_its_own_binding() {
        let spec: PolicySpec = serde_json::from_str(KEYED).expect("a policy spec");
        let pushed = spec.digest().expect("the spec's digest");
        let spec = serde_json::to_string(&spec).expect("the spec's text");
        let case = |served: Served| async move {
            for _ in 0..3 {
                let chats = ["/v1/chat/completions"];
                let (url, _hits) = fixed_status_upstream(&chats, StatusCode::OK).await;
                tell(&served, &url, false);
            }
            let (app, router) = gateway(served.address, 3).await;
            let engine = app.policy_registry.engine().expect("the engine runs");
            let in_force = || engine.spec().digest() == Some(pushed);
            until("the controller's spec in force", in_force).await;

            let rows = [
                (Some("talk"), "x-talk", "x-chat"),
                (None, "x-chat", "x-talk"),
            ];
            for (tier, own, other) in rows {
                for (kept, varied) in [(own, other), (other, own)] {
                    let mut keyed = BTreeSet::new();
                    for n in 0..16 {
                        let stated = stating(tier, kept, varied, n);
                        let chat = || keyed_chat(&router, &stated);
                        keyed.insert(the_controller_places(chat).await);
                    }
                    let row = format!("x-tier: {tier:?}, one value of {kept}");
                    assert_eq!(keyed.len() == 1, kept == own, "{row}: {keyed:?}");
                }
            }
            assert!(link(&app).stands(), "the session stood throughout");
        };
        under_a_controller(&spec, case).await;
    }

    /// Only priorities above `default` have a binding.
    const BANDS: &str = r#"{"apiVersion":"smg.policy/v1","generation":1,
        "tenants":{"*":{"max_priority":200}},
        "profiles":{"p":{"filter":["healthy"],"pick":"round-robin"}},
        "bindings":[{"match":{"model":"*","priority":{"min":1}},"profile":"p"}]}"#;

    /// The flag is absent without a worker and true for controller placement.
    async fn banded_chat(
        router: &Router,
        class: Option<&'static str>,
    ) -> (StatusCode, Option<bool>) {
        let headers = class.map(asking);
        let (status, rows) = traced_chat(router, headers.as_ref()).await;
        let placed = rows.last().filter(|row| row["worker"].is_string());
        (status, placed.map(|row| row["policy"] == "controller"))
    }

    /// The gateway sends the band from the priority header. Both engines use `BANDS`, so even
    /// on fallback a chat without a matching plan gets 501.
    #[tokio::test]
    async fn a_chat_under_a_controller_is_taken_by_the_binding_its_band_names() {
        let spec: PolicySpec = serde_json::from_str(BANDS).expect("a policy spec");
        let pushed = spec.digest().expect("the spec's digest");
        let spec = serde_json::to_string(&spec).expect("the spec's text");
        let case = |served: Served| async move {
            let chats = ["/v1/chat/completions"];
            let (url, _hits) = fixed_status_upstream(&chats, StatusCode::OK).await;
            tell(&served, &url, false);
            let (app, router) = gateway(served.address, 1).await;
            let engine = app.policy_registry.engine().expect("the engine runs");
            let in_force = || engine.spec().digest() == Some(pushed);
            until("the controller's spec in force", in_force).await;

            let theirs = || async {
                let said = banded_chat(&router, Some("interactive")).await;
                (said, said.1 == Some(true))
            };
            the_controller_places(theirs).await;
            for class in ["interactive", "system"] {
                let (status, placed) = banded_chat(&router, Some(class)).await;
                assert!(placed.is_some(), "under {class}: {status}");
            }
            for class in [None, Some("bulk")] {
                let unbound = banded_chat(&router, class).await;
                let nothing = (StatusCode::NOT_IMPLEMENTED, None);
                assert_eq!(unbound, nothing, "under {class:?}");
            }
            assert!(link(&app).stands(), "the session stood throughout");
        };
        under_a_controller(&spec, case).await;
    }
}
