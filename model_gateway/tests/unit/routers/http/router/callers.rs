//! The cases of a request's caller stated to Grand Central by this
//! router's routes: the typed selection, the routes that charge no tenant,
//! the transcription's selection and the streamed relay's. The spec in
//! force gives one tenant a profile of its own, and the bands over
//! `default` another.
//!
//! The cases of the module `under_controller` state a typed request's
//! headers to a served controller. Under a spec whose two bindings state a
//! routing key each, the controller places a chat by the key of the binding
//! that takes it. Under a spec that binds the bands over `default` alone,
//! it places a chat in such a band, and a chat of another band is bound to
//! nothing.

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

/// A router over one worker that advertises the `realtime` label, behind an
/// upstream that answers a REST set-up. Grand Central decides its set-ups
/// under the spec of [`callers_engine_on`]. With it, what the spec's
/// profiles said.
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

/// A realtime session's set-up states its caller. The selection is handed
/// the look-up of the caller's meta and makes it where the engine decides:
/// the tenant's own profile takes its set-ups, the bands' profile another
/// tenant's in a band over `default`, and a set-up that holds no meta states
/// none.
#[tokio::test]
async fn a_realtime_set_up_is_decided_by_the_binding_its_caller_names() {
    let (router, said) = realtime_router().await;
    let interactive = asking("interactive");
    for (tenant, headers, profile) in [
        (Some(OWN_TENANT), None, "own"),
        (Some("auth:other"), None, "rest"),
        (None, None, "rest"),
        (Some("auth:other"), Some(&interactive), "high"),
    ] {
        let meta = tenant.map(caller);
        let handle = router.select_realtime_worker(MODEL, headers, || meta.as_ref());
        drop(handle.await.expect("a realtime worker"));
        assert_eq!(said_since(&said), [profile], "{tenant:?}");
    }
}

/// A set-up by a REST route hands on the meta its handler lent it, and one
/// that was lent none states none: a session's set-up, a client secret's and
/// a transcription session's alike.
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

/// A WebRTC offer the SDP check takes: a session's four lines and its
/// `sha-256` fingerprint, no media.
const OFFER: &str = concat!(
    "v=0\r\no=- 1 0 IN IP4 0.0.0.0\r\ns=-\r\nt=0 0\r\n",
    "a=fingerprint:sha-256 ",
    "00:01:02:03:04:05:06:07:08:09:0A:0B:0C:0D:0E:0F:",
    "10:11:12:13:14:15:16:17:18:19:1A:1B:1C:1D:1E:1F\r\n",
);

/// A set-up's request as the tenant's layer leaves it: `tenant`'s meta on it
/// where there is one, and `body` as an SDP offer.
fn set_up_request(tenant: Option<&str>, body: &'static str) -> Request<Body> {
    let offer = Request::builder().header("content-type", "application/sdp");
    let mut request = offer.body(Body::from(body)).unwrap();
    if let Some(tenant) = tenant {
        request.extensions_mut().insert(caller(tenant));
    }
    request
}

/// A set-up over a WebSocket looks its caller up on the request it came in,
/// where the tenant's layer left the meta. It goes no further than its
/// selection here: a set-up with no credentials is refused behind it.
#[tokio::test]
async fn a_set_up_on_a_socket_states_the_caller_its_request_holds() {
    let (router, said) = realtime_router().await;
    for (tenant, profile) in [(Some(OWN_TENANT), "own"), (None, "rest")] {
        let set_up = router.route_realtime_ws(set_up_request(tenant, ""), MODEL);
        drop(set_up.await);
        assert_eq!(said_since(&said), [profile], "{tenant:?}");
    }
}

/// A set-up by a WebRTC offer looks its caller up the same way, behind the
/// check of its offer.
#[tokio::test]
async fn a_set_up_by_an_offer_states_the_caller_its_request_holds() {
    let (router, said) = realtime_router().await;
    for (tenant, profile) in [(Some(OWN_TENANT), "own"), (None, "rest")] {
        let set_up = router.route_realtime_webrtc(set_up_request(tenant, OFFER), MODEL);
        drop(set_up.await);
        assert_eq!(said_since(&said), [profile], "{tenant:?}");
    }
}

/// A REST set-up's handler takes its caller's meta off the request to lend
/// it on. The meta is the request's own, moved out: the request holds none
/// behind it, and a request that carries none gives none.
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

/// The cases of a typed request whose headers its route states to a served
/// controller. They stand on the two targets that build the controller's
/// client.
#[cfg(any(target_os = "linux", target_os = "macos"))]
mod under_controller {
    use std::collections::BTreeSet;

    use serde_json::Value;
    use smg_grand_central::document::PolicySpec;

    use super::{
        super::realtime_under_controller::{gateway, gateway_of, tell, under_a_controller, Served},
        *,
    };
    use crate::{
        app_context::worker_follower_tests::{link, until, MODEL},
        config::types::RouterConfig,
        observability::cache_trace,
    };

    /// How long the wait for a controller's own answer may take: far more
    /// than a busy machine needs.
    const WITHIN: Duration = Duration::from_secs(20);

    /// A spec whose two `single` bindings state a routing key each, told
    /// apart by a header of the request. A chat under `x-tier: talk` is
    /// keyed by the header `x-talk`, and every other chat by `x-chat`. Each
    /// binding places by the hash ring over its key.
    const KEYED: &str = r#"{"apiVersion":"smg.policy/v1","generation":1,
        "view":{"headers":["x-tier","x-talk","x-chat"]},
        "profiles":{"ring":{"filter":["healthy"],"score":["consistent-hash"],"pick":"best"}},
        "bindings":[
            {"match":{"model":"*","header":{"name":"x-tier","values":["talk"]}},
             "profile":"ring","routing_key":{"sources":[{"header":"x-talk"}]}},
            {"match":{"model":"*"},
             "profile":"ring","routing_key":{"sources":[{"header":"x-chat"}]}}]}"#;

    /// The headers of the chat `n` of a row: the row's value of `x-tier`
    /// where it has one, one value under the header `kept`, the same for
    /// the whole row, and a value of the chat's own under `varied`.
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

    /// One chat of [`MODEL`] under `headers`, through the route: its
    /// status, and the rows of its decision record. A row names the worker
    /// a selection placed, and the policy `controller` for a controller's
    /// placement.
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

    /// One chat under `stated` ([`traced_chat`]): the worker that took it,
    /// and whether its controller's answer placed it. The chat's one row
    /// says both.
    async fn keyed_chat(router: &Router, stated: &HeaderMap) -> (String, bool) {
        let (_, rows) = traced_chat(router, Some(stated)).await;
        let [row] = rows.as_slice() else {
            panic!("a chat is placed once: {rows:?}");
        };
        let worker = row["worker"].as_str().expect("the worker placed");
        (worker.to_owned(), row["policy"] == "controller")
    }

    /// Asks chats ([`keyed_chat`]) until the controller's answer places
    /// one, [`WITHIN`] at most, and answers that chat's worker. An answer
    /// that comes behind the wait leaves its chat to the gateway's own
    /// engine, which is no fault: the case asks again. A wait that runs out
    /// says the last chat's answer.
    async fn the_controller_places(router: &Router, stated: &HeaderMap) -> String {
        let mut last = None;
        let asked = async {
            loop {
                match keyed_chat(router, stated).await {
                    (worker, true) => break worker,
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

    /// Under a controller whose spec states a routing key on each of two
    /// `single` bindings, beside a match on a header of the request, the
    /// controller places a chat of the regular route by the key of the
    /// chat's own binding. The gateway's ask states that key, read under
    /// the binding's own header: the controller derives none. Every chat
    /// carries a value under both key headers. Sixteen chats of one key
    /// keep one worker, whatever the other header says, and sixteen keys
    /// take more than one. Each counted chat is placed by the controller's
    /// answer.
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
                        keyed.insert(the_controller_places(&router, &stated).await);
                    }
                    let row = format!("x-tier: {tier:?}, one value of {kept}");
                    assert_eq!(keyed.len() == 1, kept == own, "{row}: {keyed:?}");
                }
            }
            assert!(link(&app).stands(), "the session stood throughout");
        };
        under_a_controller(&spec, case).await;
    }

    /// A spec whose one binding takes the chats of a band over `default`:
    /// a chat of any other band is bound to nothing.
    const BANDS: &str = r#"{"apiVersion":"smg.policy/v1","generation":1,
        "profiles":{"p":{"filter":["healthy"],"pick":"round-robin"}},
        "bindings":[{"match":{"model":"*","priority":{"min":1}},"profile":"p"}]}"#;

    /// One chat under the priority header `class`, or under none
    /// ([`traced_chat`]): its status, and where a selection placed it,
    /// whether its controller's answer did.
    async fn banded_chat(
        router: &Router,
        class: Option<&'static str>,
    ) -> (StatusCode, Option<bool>) {
        let headers = class.map(asking);
        let (status, rows) = traced_chat(router, headers.as_ref()).await;
        let placed = rows.last().filter(|row| row["worker"].is_string());
        (status, placed.map(|row| row["policy"] == "controller"))
    }

    /// A chat under a controller is taken by the binding its caller's band
    /// names. The controller's spec binds the bands over `default` alone
    /// ([`BANDS`]), and the gateway takes that spec. Every tenant's highest
    /// class is `system` at this gateway, so a chat under the priority
    /// header `interactive` or `system` is in such a band. The route states
    /// the band with its ask and the controller finds the binding by it:
    /// the controller's own answer places such a chat.
    ///
    /// A chat under no priority header or under `bulk` is bound to nothing.
    /// The route answers it the 501 of a model with no plan bound, and no
    /// selection places it.
    ///
    /// An answer that comes behind the route's wait leaves its chat to the
    /// gateway's own engine, which runs the same spec. So the case asks
    /// until the controller's own answer places a chat, and a wait that
    /// runs out says the last answer. What is bound holds whoever decides.
    #[tokio::test]
    async fn a_chat_under_a_controller_is_taken_by_the_binding_its_band_names() {
        let spec: PolicySpec = serde_json::from_str(BANDS).expect("a policy spec");
        let pushed = spec.digest().expect("the spec's digest");
        let spec = serde_json::to_string(&spec).expect("the spec's text");
        let case = |served: Served| async move {
            let chats = ["/v1/chat/completions"];
            let (url, _hits) = fixed_status_upstream(&chats, StatusCode::OK).await;
            tell(&served, &url, false);
            let config = RouterConfig {
                priority_scheduler_default_max_class: "system".to_owned(),
                ..RouterConfig::default()
            };
            let (app, router) = Box::pin(gateway_of(config, served.address, 1)).await;
            let engine = app.policy_registry.engine().expect("the engine runs");
            let in_force = || engine.spec().digest() == Some(pushed);
            until("the controller's spec in force", in_force).await;

            let mut last = None;
            let theirs = async {
                loop {
                    let placed = banded_chat(&router, Some("interactive")).await;
                    if placed.1 == Some(true) {
                        break;
                    }
                    last = Some(placed);
                    tokio::time::sleep(Duration::from_millis(5)).await;
                }
            };
            let theirs = tokio::time::timeout(WITHIN, theirs).await;
            assert!(
                theirs.is_ok(),
                "its controller places the band: last {last:?}"
            );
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
