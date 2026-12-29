//! Typed chat through the HTTP edge. One response window consumed means the gateway
//! polled DATA, not merely that the stub handed it to its socket.

use std::future::poll_fn;

use axum::Extension;
use futures_util::poll;
use metrics_exporter_prometheus::PrometheusBuilder;
use openai_protocol::model_card::ModelCard;
use smg_grpc_client::h2::{self, server::SendResponse, RecvStream, SendStream};
use smg_worker::{
    health::circuit_breaker::CircuitBreakerConfig,
    http_dispatch::{
        HttpDispatchGate,
        HttpDrainState::{Drained, Stopped},
    },
    test_support::{no_health_check, tracked_http_gate, BasicWorkerBuilder, RefusedAddress},
};
use tokio::{net::TcpListener, time::timeout};
use tower::ServiceExt;

use super::*;
use crate::{
    middleware::{request_id::OWN_REQUEST_ID, HttpMetricsLayer},
    observability::inflight_tracker::InFlightRequestTracker,
    routers::common::placement::tests::{hearing_engine_on, hearing_session_engine},
    server::worker_client_builder,
    tenant::TenantKey,
};

#[path = "bodyless.rs"]
mod bodyless;

const LIMIT: Duration = Duration::from_secs(10);
const CHAT: &str = "/v1/chat/completions";
const WINDOW: usize = 1024;
const FIRST: &str = "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"first\"}}]}\n\n";
const NEXT: &str = "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"next\"}}]}\n\n";
const DONE: &str = "data: [DONE]\n\n";

struct Peer {
    url: String,
    model: &'static str,
    arrivals: Arc<AtomicUsize>,
    requests: mpsc::UnboundedReceiver<(http::Request<RecvStream>, SendResponse<Bytes>)>,
}

impl Peer {
    #[expect(
        clippy::disallowed_methods,
        reason = "the test owns the loopback worker runtime"
    )]
    async fn listen(model: &'static str) -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        let arrivals = Arc::new(AtomicUsize::new(0));
        let seen = Arc::clone(&arrivals);
        let (tx, requests) = mpsc::unbounded_channel();
        tokio::spawn(async move {
            loop {
                let (socket, _) = listener.accept().await.unwrap();
                let tx = tx.clone();
                let seen = Arc::clone(&seen);
                tokio::spawn(async move {
                    let mut conn = h2::server::handshake(socket).await.unwrap();
                    while let Some(Ok(request)) = conn.accept().await {
                        seen.fetch_add(1, Ordering::SeqCst);
                        if tx.send(request).is_err() {
                            break;
                        }
                    }
                });
            }
        });
        Self {
            url,
            model,
            arrivals,
            requests,
        }
    }

    fn worker(&self) -> BasicWorker {
        self.builder().build()
    }

    fn builder(&self) -> BasicWorkerBuilder {
        let client = worker_client_builder()
            .no_proxy()
            .http2_prior_knowledge()
            .http2_initial_stream_window_size(WINDOW as u32)
            .build()
            .unwrap();
        BasicWorkerBuilder::new(&self.url)
            .worker_type(WorkerType::Regular)
            .model(ModelCard::new(self.model))
            .health_config(no_health_check())
            .http_client(Arc::new(client))
    }

    fn gate(&self, router: &Router) -> Arc<HttpDispatchGate> {
        let worker = router.worker_registry.get_by_url(&self.url).unwrap();
        let snapshot = router.worker_registry.get_routing_snapshot(self.model);
        Arc::clone(tracked_http_gate(snapshot.routing(), &worker))
    }

    async fn begin(
        &mut self,
        app: &axum::Router,
        streamed: bool,
    ) -> (SendResponse<Bytes>, BoxFuture<'static, Response>) {
        let service = app.clone().oneshot(request(self.model, streamed));
        let mut response: BoxFuture<'static, Response> =
            Box::pin(async move { service.await.unwrap() });
        let reply = self.receive(&mut response, streamed).await;
        (reply, response)
    }

    async fn receive_head(
        &mut self,
        response: &mut (impl Future<Output = Response> + Unpin),
        method: Method,
        path: &str,
    ) -> (http::Request<RecvStream>, SendResponse<Bytes>) {
        let (head, reply) = tokio::select! {
            received = self.requests.recv() => received.unwrap(),
            early = response => panic!("{path} returned {} before dispatch", early.status()),
        };
        assert_eq!(head.uri().path(), path);
        assert_eq!(head.method(), method);
        (head, reply)
    }

    async fn receive(
        &mut self,
        response: &mut BoxFuture<'static, Response>,
        streamed: bool,
    ) -> SendResponse<Bytes> {
        let (head, reply) = self.receive_head(response, Method::POST, CHAT).await;
        let mut upload = head.into_body();
        let mut bytes = Vec::new();
        while let Some(chunk) = upload.data().await {
            let chunk = chunk.unwrap();
            upload.flow_control().release_capacity(chunk.len()).unwrap();
            bytes.extend_from_slice(&chunk);
        }
        let body: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(body["model"], self.model);
        assert_eq!(body["stream"], streamed);
        reply
    }

    async fn open_sse(&mut self, app: &axum::Router) -> (SendStream<Bytes>, Body) {
        let (mut reply, response) = self.begin(app, true).await;
        let head = http::Response::builder()
            .header(CONTENT_TYPE, "text/event-stream")
            .body(())
            .unwrap();
        let mut upstream = reply.send_response(head, false).unwrap();
        upstream
            .send_data(Bytes::from_static(FIRST.as_bytes()), false)
            .unwrap();
        let response = response.await;
        assert_eq!(response.status(), StatusCode::OK);
        let mut body = response.into_body();
        read_event(&mut body, FIRST).await;
        (upstream, body)
    }
}

fn answer_ok(mut reply: SendResponse<Bytes>, bytes: &'static [u8]) {
    reply
        .send_response(http::Response::new(()), false)
        .unwrap()
        .send_data(Bytes::from_static(bytes), true)
        .unwrap();
}

fn trips_on_first_failure(builder: BasicWorkerBuilder) -> BasicWorker {
    builder
        .circuit_breaker_config(CircuitBreakerConfig {
            failure_threshold: 1,
            ..Default::default()
        })
        .build()
}

fn edge(router: &Arc<Router>, tracker: &Arc<InFlightRequestTracker>) -> axum::Router {
    let router = Arc::clone(router);
    // Install only the typed endpoint, not the middleware that may forward an unread body.
    axum::Router::new()
        .route(
            CHAT,
            post(
                move |headers: HeaderMap,
                      Extension(caller): Extension<TenantRequestMeta>,
                      Json(chat): Json<ChatCompletionRequest>| {
                    let router = Arc::clone(&router);
                    async move {
                        let model = chat.model.clone();
                        router
                            .route_chat(Some(&headers), &caller, Arc::new(chat), &model)
                            .await
                    }
                },
            ),
        )
        .layer(HttpMetricsLayer::new(Arc::clone(tracker)))
}

fn request(model: &str, streamed: bool) -> Request {
    let mut chat = holds::asking("hello", streamed);
    chat.model = model.to_owned();
    Request::post(CHAT)
        .header(CONTENT_TYPE, "application/json")
        .header(&OWN_REQUEST_ID, "req-typed")
        .extension(TenantRequestMeta::new(TenantKey::new("tenant")))
        .body(Body::from(serde_json::to_vec(&chat).unwrap()))
        .unwrap()
}

async fn read_event(body: &mut Body, expected: &str) {
    let mut event = Vec::new();
    while !event.ends_with(b"\n\n") {
        let frame = body.frame().await.unwrap().unwrap().into_data().unwrap();
        event.extend_from_slice(&frame);
    }
    assert_eq!(event, expected.as_bytes());
}

#[derive(Debug, Clone, Copy)]
enum End {
    Complete,
    Cancel,
    ReadError,
}

// Hyper returns credit only when the gateway polls the partial response body.
async fn read_window(
    upstream: &mut SendStream<Bytes>,
    response: &mut (impl Future<Output = Response> + Unpin),
) {
    let mut prefix = vec![b' '; WINDOW];
    prefix[0] = b'{';
    upstream.send_data(Bytes::from(prefix), false).unwrap();
    upstream.reserve_capacity(1);
    tokio::select! {
        capacity = poll_fn(|cx| upstream.poll_capacity(cx)) => assert!(capacity.unwrap().unwrap() > 0),
        early = &mut *response => panic!("partial body returned {}", early.status()),
    }
    assert!(poll!(&mut *response).is_pending());
}

async fn buffered(
    a: &mut Peer,
    app: &axum::Router,
    router: &Router,
    gate: &HttpDispatchGate,
    end: End,
) {
    let (mut reply, mut response) = a.begin(app, false).await;
    router.worker_registry.remove_by_url(&a.url).unwrap();
    assert_eq!(gate.state(), Stopped, "waiting for headers");
    let head = http::Response::builder()
        .header(CONTENT_TYPE, "application/json")
        .body(())
        .unwrap();
    let mut upstream = reply.send_response(head, false).unwrap();
    read_window(&mut upstream, &mut response).await;
    assert_eq!(gate.state(), Stopped, "reading a partial worker response");
    match end {
        End::Cancel => {
            drop(response);
            assert_eq!(gate.state(), Drained);
            assert_eq!(
                poll_fn(|cx| upstream.poll_reset(cx)).await.unwrap(),
                h2::Reason::CANCEL
            );
            return;
        }
        End::ReadError => upstream.send_reset(h2::Reason::INTERNAL_ERROR),
        End::Complete => upstream.send_data(Bytes::from_static(b"}"), true).unwrap(),
    }
    let response = response.await;
    assert_eq!(gate.state(), Stopped, "the gateway still owns the answer");
    let failed = matches!(end, End::ReadError);
    if failed {
        assert_eq!(response.status(), StatusCode::BAD_GATEWAY);
        assert_eq!(
            extract_error_code_from_response(&response),
            "read_response_body_failed"
        );
    } else {
        assert_eq!(response.status(), StatusCode::OK);
    }
    let mut body = response.into_body();
    let frame = body.frame().await.unwrap().unwrap().into_data().unwrap();
    assert_eq!(
        gate.state(),
        Drained,
        "a final frame need not be followed by another poll"
    );
    if !failed {
        assert_eq!(frame.len(), WINDOW + 1);
        assert_eq!(frame.last(), Some(&b'}'));
    }
}

async fn sse(
    a: &mut Peer,
    app: &axum::Router,
    router: &Router,
    gate: &HttpDispatchGate,
    tracker: &InFlightRequestTracker,
    end: End,
) {
    let recorder = PrometheusBuilder::new().build_recorder();
    let metrics = recorder.handle();
    let _scope = metrics::set_default_local_recorder(&recorder);
    let (mut upstream, body) = a.open_sse(app).await;
    router.worker_registry.remove_by_url(&a.url).unwrap();
    assert_eq!(gate.state(), Stopped);
    let outcome = |kind: &str| {
        metrics.render().lines().any(|line| {
            line.starts_with(BREAKER)
                && line.contains(&a.url)
                && line.contains(kind)
                && line.ends_with(" 1")
        })
    };
    assert!(!outcome("success"));
    if matches!(end, End::Cancel) {
        // This runtime is single-threaded. The relay cannot notice the closed receiver
        // between the synchronous edge drop and the state read.
        drop(body);
        assert_eq!(tracker.len(), 1);
        assert_eq!(gate.state(), Stopped, "the relay still owns the upstream");
        assert_eq!(
            poll_fn(|cx| upstream.poll_reset(cx)).await.unwrap(),
            h2::Reason::CANCEL
        );
        assert_eq!(gate.state(), Drained);
        return;
    }
    let failed = matches!(end, End::ReadError);
    if failed {
        upstream.send_reset(h2::Reason::INTERNAL_ERROR);
    } else {
        upstream
            .send_data(Bytes::from_static(DONE.as_bytes()), true)
            .unwrap();
    }
    // The closed-breaker sample is written by the gateway relay itself at EOF/cut.
    // No downstream polling is allowed while waiting for that independent terminal event.
    while !outcome(if failed { "failure" } else { "success" }) {
        tokio::task::yield_now().await;
    }
    assert_eq!(tracker.len(), 2);
    assert_eq!(gate.state(), Stopped, "the answer is queued at the edge");
    let tail = body.collect().await.unwrap().to_bytes();
    let text = std::str::from_utf8(&tail).unwrap();
    assert!(text.ends_with(DONE), "{text}");
    assert_eq!(text.contains("\"error\""), failed, "{text}");
    assert_eq!(gate.state(), Drained);
}

async fn two_workers(streamed: bool, end: End) {
    let mut a = Peer::listen("model-a").await;
    let mut b = Peer::listen("model-b").await;
    let mut router = streaming_router(
        PolicyConfig::RoundRobin,
        1 << 20,
        vec![a.worker(), b.worker()],
    );
    router.retry_config.max_retries = 1;
    let router = Arc::new(router);
    let tracker = InFlightRequestTracker::new();
    let app = edge(&router, &tracker);
    let gate = a.gate(&router);
    let (mut other, mut reader) = b.open_sse(&app).await;
    if streamed {
        sse(&mut a, &app, &router, &gate, &tracker, end).await;
    } else {
        buffered(&mut a, &app, &router, &gate, end).await;
    }
    assert_eq!(gate.state(), Drained);
    assert_eq!(tracker.len(), 1, "B is still active");
    other
        .send_data(Bytes::from_static(NEXT.as_bytes()), false)
        .unwrap();
    read_event(&mut reader, NEXT).await;
    assert_eq!(a.arrivals.load(Ordering::SeqCst), 1);
    assert_eq!(b.arrivals.load(Ordering::SeqCst), 1);
    other
        .send_data(Bytes::from_static(DONE.as_bytes()), true)
        .unwrap();
    assert_eq!(reader.collect().await.unwrap().to_bytes(), DONE);
    assert_eq!(tracker.len(), 0);
}

fn stale_handback(
    router: &Router,
    peer: &Peer,
) -> (Request, Arc<dyn Worker>, Arc<HttpDispatchGate>, String) {
    let mut req = request("m", false);
    let winner = router
        .select_worker_for_model(
            placement::OwnPlacer(router.policy_registry.engine()),
            None,
            "m",
            PlacementInputs {
                headers: Some(req.headers()),
                ..Default::default()
            },
            None,
            placement::Stated::nothing,
        )
        .unwrap();
    assert_eq!(winner.target().issued_session_header(), Some("x-talk"));
    let session = winner.target().issued_session().unwrap().to_owned();
    let old = Arc::clone(selection::gate(&winner));
    let worker = Arc::clone(winner.target().worker());
    HandedBack::carry(&mut req, "m", HandedBackOutcome::Placed(winner), None);
    let registry = &router.worker_registry;
    registry.remove_by_url(&peer.url).unwrap();
    worker.set_status(WorkerStatus::Ready);
    registry.register_or_replace(Arc::clone(&worker));
    let fresh = peer.gate(router);
    assert!(!Arc::ptr_eq(&old, &fresh));
    assert_eq!(old.state(), Drained);
    (req, worker, old, session)
}

#[tokio::test]
async fn fenced_handback_retries_on_b_and_counts_only_its_real_answer() {
    for (tries, status, payload, completed) in [
        (1, StatusCode::OK, "{}", "completed Ok 200"),
        (2, StatusCode::OK, "{}", "completed Ok 200"),
        (
            2,
            StatusCode::SERVICE_UNAVAILABLE,
            r#"{"error":{"code":"worker_draining"}}"#,
            "completed ServerError 503",
        ),
    ] {
        timeout(LIMIT, async {
            let mut a = Peer::listen("m").await;
            let mut b = Peer::listen("m").await;
            let mut router = streaming_router(PolicyConfig::RoundRobin, 1 << 20, vec![a.worker()]);
            router.retry_config = fast_retry_config(tries);
            let (policies, heard) = hearing_session_engine();
            router.policy_registry = Arc::new(policies);
            let router = Arc::new(router);
            let (req, worker, old, session) = stale_handback(&router, &a);
            router
                .worker_registry
                .register(Arc::new(b.worker()))
                .unwrap();
            let gate = b.gate(&router);
            let app = edge(&router, &InFlightRequestTracker::new());
            let (answer, rows) = holds::with_rows("smg_", async {
                let mut response: BoxFuture<'static, Response> =
                    Box::pin(async move { app.oneshot(req).await.unwrap() });
                let mut reply = tokio::select! {
                    _ = a.requests.recv() => panic!("the stale handback must not target A"),
                    reply = b.receive(&mut response, false) => reply,
                };
                assert_eq!(
                    *heard.lock().unwrap(),
                    [
                        "issued",
                        "released Abandoned",
                        "issued",
                        "dispatched Single"
                    ]
                );
                router.worker_registry.remove_by_url(&b.url).unwrap();
                assert_eq!(gate.state(), Stopped);
                let head = http::Response::builder()
                    .status(status)
                    .header(CONTENT_TYPE, "application/json")
                    .body(())
                    .unwrap();
                let mut send = reply.send_response(head, false).unwrap();
                send.send_data(Bytes::from_static(payload.as_bytes()), true)
                    .unwrap();
                response.await
            })
            .await;
            assert_eq!(answer.status(), status);
            assert_eq!(answer.headers()["x-talk"], session);
            assert_eq!(
                answer.headers()[&header_utils::HEADER_ROUTED_WORKER_ID],
                b.url
            );
            assert_eq!(a.arrivals.load(Ordering::SeqCst), 0);
            assert_eq!(b.arrivals.load(Ordering::SeqCst), 1);
            assert_eq!(worker.load(), 0);
            assert_eq!(old.state(), Drained);
            assert_one(&rows, WORKER_REQUESTS, &b.url);
            assert_one(&rows, BREAKER, &b.url);
            assert_one(&rows, UPSTREAM, status.as_str());
            if tries == 1 {
                assert!(holds::rows_of(&rows, RETRIES).is_empty());
            } else {
                assert_one(&rows, RETRIES, "regular");
            }
            assert!(holds::rows_of(&rows, RESENDS).is_empty());
            if status.is_success() {
                assert!(holds::rows_of(&rows, WORKER_ERRORS).is_empty());
                assert!(holds::rows_of(&rows, EXHAUSTED).is_empty());
            } else {
                assert_one(&rows, WORKER_ERRORS, "regular");
                assert_one(&rows, EXHAUSTED, "regular");
            }
            assert_eq!(
                *heard.lock().unwrap(),
                [
                    "issued",
                    "released Abandoned",
                    "issued",
                    "dispatched Single",
                    completed
                ]
            );
            assert_eq!(gate.state(), Stopped);
            assert_eq!(
                answer.into_body().collect().await.unwrap().to_bytes(),
                payload
            );
            assert_eq!(gate.state(), Drained);
        })
        .await
        .unwrap();
    }
}

#[tokio::test]
async fn typed_fenced_booking_is_released_without_a_worker_verdict() {
    timeout(LIMIT, async {
        let mut peer = Peer::listen("m").await;
        let candidate = trips_on_first_failure(peer.builder());
        let mut router = streaming_router(PolicyConfig::RoundRobin, 1 << 20, vec![candidate]);
        router.retry_config.max_retries = 1;
        let (policies, heard) = hearing_session_engine();
        router.policy_registry = Arc::new(policies);
        let router = Arc::new(router);
        let tracker = InFlightRequestTracker::new();
        let app = edge(&router, &tracker);
        let (req, worker, old, _) = stale_handback(&router, &peer);
        let registry = &router.worker_registry;
        let fresh = peer.gate(&router);

        let (response, rows) = holds::with_rows("smg_", app.clone().oneshot(req)).await;
        let response = response.unwrap();
        assert_terminal_fence(&response, &rows, metrics_labels::ENDPOINT_CHAT, false);
        assert_eq!(peer.arrivals.load(Ordering::SeqCst), 0);
        assert_eq!(worker.load(), 0);
        assert_eq!(*heard.lock().unwrap(), ["issued", "released Abandoned"]);
        assert!(worker.circuit_breaker_can_execute());
        drop(response);
        let (response, rows) = holds::with_rows("smg_", async {
            let (reply, response) = peer.begin(&app, false).await;
            registry.remove_by_url(&peer.url).unwrap();
            assert_eq!(fresh.state(), Stopped);
            assert_eq!(old.state(), Drained);
            answer_ok(reply, b"{}");
            response.await
        })
        .await;
        assert_eq!(response.status(), StatusCode::OK);
        assert!(response.headers().contains_key("x-talk"));
        assert_eq!(peer.arrivals.load(Ordering::SeqCst), 1);
        assert_one(&rows, WORKER_REQUESTS, &peer.url);
        assert_one(&rows, BREAKER, "success");
        assert_one(&rows, UPSTREAM, "200");
        assert_eq!(fresh.state(), Stopped);
        drop(response);
        assert_eq!(fresh.state(), Drained);
        assert_eq!(tracker.len(), 0);
    })
    .await
    .expect("typed handback and fresh selection");
}

#[tokio::test]
async fn last_attempt_stops_after_one_local_reselection() {
    // Chat and retained audio spend one outer retry on A. On the last attempt
    // (the only attempt for raw), fence both the pick and its local replacement.
    for (route, endpoint, retried) in [
        (CHAT, metrics_labels::ENDPOINT_CHAT, true),
        (AUDIO, "transcriptions", true),
        ("/generate", "generate", false),
    ] {
        let (mut url, first) = counting_worker(route, StatusCode::OK).await;
        let mut router = streaming_router(
            PolicyConfig::RoundRobin,
            1024,
            vec![holds::worker_of(&url, "m")],
        );
        router.retry_config = fast_retry_config(2);
        if route == AUDIO {
            router.max_buffered_request_bytes = CLIP.len() as u64;
        }
        let (policies, heard) = hearing_session_engine();
        router.policy_registry = Arc::new(policies);
        let router = Arc::new(router);
        let registry = Arc::clone(&router.worker_registry);
        let picks = 2 + usize::from(retried);
        let mut arrivals = Vec::with_capacity(picks + 1);
        arrivals.push(first);
        let mut alternatives = Vec::with_capacity(picks);
        for _ in 0..picks {
            let (next, hits) = counting_worker(route, StatusCode::OK).await;
            arrivals.push(hits);
            alternatives.push(next);
        }
        // Leave a healthy, untried alternative even at the final refusal.
        let mut alternatives = alternatives.into_iter();
        let fence = move || {
            let next = alternatives.next().expect("extra local pick");
            rejoin(&registry, &url);
            registry
                .register(Arc::new(holds::worker_of(&next, "m")))
                .unwrap();
            url = next;
        };
        let polls = Arc::new(AtomicUsize::new(0));
        let (answer, rows, sent) = observe_picks(fence, async {
            match route {
                CHAT => edge(&router, &InFlightRequestTracker::new())
                    .oneshot(request("m", false))
                    .await
                    .unwrap(),
                AUDIO => transcribe(&router).await,
                _ => router
                    .route_streaming_request(raw_request(&polls), route, false)
                    .await
                    .unwrap_or_else(|_| panic!("unexpected buffering")),
            }
        })
        .await;
        assert_terminal_fence(&answer, &rows, endpoint, retried);
        assert_refused(answer).await;
        assert_eq!(
            *heard.lock().unwrap(),
            ["issued", "released Abandoned"].repeat(picks)
        );
        assert_eq!(sent, 0);
        assert_eq!(polls.load(Ordering::SeqCst), 0);
        for hits in arrivals {
            assert_eq!(hits.load(Ordering::SeqCst), 0, "{route}");
        }
    }
}

#[tokio::test]
async fn typed_refused_stream_cannot_bypass_a_fence_on_either_attempt() {
    for fence_at in [1, 2] {
        timeout(LIMIT, async {
            let mut peer = Peer::listen("m").await;
            let mut router =
                streaming_router(PolicyConfig::RoundRobin, 1 << 20, vec![peer.worker()]);
            router.retry_config.max_retries = 1;
            let router = Arc::new(router);
            let gate = peer.gate(&router);
            let app = edge(&router, &InFlightRequestTracker::new());
            let (answer, rows) = holds::with_rows("smg_", async {
                let (mut reply, mut response) = peer.begin(&app, false).await;
                if fence_at == 2 {
                    reply.send_reset(h2::Reason::REFUSED_STREAM);
                    reply = peer.receive(&mut response, false).await;
                }
                router.worker_registry.remove_by_url(&peer.url).unwrap();
                assert_eq!(gate.state(), Stopped);
                reply.send_reset(h2::Reason::REFUSED_STREAM);
                tokio::select! {
                    biased;
                    _ = peer.requests.recv() => panic!("fenced POST was replayed"),
                    answer = response => answer,
                }
            })
            .await;
            assert_eq!(answer.status(), StatusCode::BAD_GATEWAY);
            assert_eq!(peer.arrivals.load(Ordering::SeqCst), fence_at);
            if fence_at == 1 {
                assert!(holds::rows_of(&rows, RESENDS).is_empty());
            } else {
                assert_one(&rows, RESENDS, "http");
            }
            assert_eq!(gate.state(), Drained);
        })
        .await
        .unwrap();
    }
}

#[tokio::test]
async fn typed_resend_keeps_the_original_validated_client() {
    use smg_worker::{
        connection::backend_tls::{
            BackendTlsPolicyConfig, PoolBackendTlsRegistry, PoolTlsPolicyGuard,
        },
        inference_pool::InferencePoolKey,
    };

    #[derive(Debug, Clone, Copy)]
    enum Change {
        Unchanged,
        Rotate,
        Remove,
        RequireTls,
    }

    for change in [
        Change::Unchanged,
        Change::Rotate,
        Change::Remove,
        Change::RequireTls,
    ] {
        timeout(LIMIT, async {
            let mut peer = Peer::listen("m").await;
            let policies = Arc::new(PoolBackendTlsRegistry::new());
            let key = InferencePoolKey::new("ns", "pool").unwrap();
            let policy = |ca: &[u8]| {
                Arc::new(BackendTlsPolicyConfig {
                    ca_certificates: vec![ca.to_vec()],
                    ..Default::default()
                })
            };
            // Only the freshness guard changes. The test client uses h2c so the peer
            // controls exactly when a fully read POST fails without a response head.
            let guard = if matches!(change, Change::RequireTls) {
                policies.replace_snapshot(Default::default(), [key.clone()].into());
                PoolTlsPolicyGuard::plaintext(Arc::clone(&policies), key.clone())
            } else {
                let current = policy(b"ca-1");
                let digest = current.digest();
                policies.replace([(key.clone(), current)].into());
                PoolTlsPolicyGuard::new(Arc::clone(&policies), key.clone(), digest)
            };
            let worker = peer.builder().http_client_policy_guard(guard).build();
            let mut router = streaming_router(PolicyConfig::RoundRobin, 1 << 20, vec![worker]);
            router.retry_config.max_retries = 1;
            let router = Arc::new(router);
            let gate = peer.gate(&router);
            let app = edge(&router, &InFlightRequestTracker::new());
            let (answer, rows) = holds::with_rows("smg_", async {
                let (mut first, mut response) = peer.begin(&app, false).await;
                match change {
                    Change::Unchanged => {}
                    Change::Remove => policies.replace(Default::default()),
                    Change::Rotate | Change::RequireTls => {
                        policies.replace([(key, policy(b"ca-2"))].into())
                    }
                }
                first.send_reset(h2::Reason::INTERNAL_ERROR);
                let retry = peer.receive(&mut response, false).await;
                answer_ok(retry, b"{}");
                tokio::select! {
                    biased;
                    _ = peer.requests.recv() => panic!("unexpected resend: {change:?}"),
                    answer = response => answer,
                }
            })
            .await;
            assert_one(&rows, WORKER_REQUESTS, &peer.url);
            assert_one(&rows, RESENDS, "http");
            assert_eq!(answer.status(), StatusCode::OK);
            assert_eq!(peer.arrivals.load(Ordering::SeqCst), 2);
            router.worker_registry.remove_by_url(&peer.url).unwrap();
            assert_eq!(gate.state(), Stopped);
            drop(answer);
            assert_eq!(gate.state(), Drained);
        })
        .await
        .unwrap_or_else(|_| panic!("policy change {change:?}"));
    }
}

#[tokio::test]
async fn typed_connection_failure_counts_one_dispatch_and_no_response_owner() {
    let refused = RefusedAddress::reserve();
    let url = format!("http://{}", refused.addr());
    let worker = trips_on_first_failure(
        BasicWorkerBuilder::new(&url)
            .worker_type(WorkerType::Regular)
            .model(ModelCard::new("m"))
            .health_config(no_health_check()),
    );
    let mut router = streaming_router(PolicyConfig::RoundRobin, 1 << 20, vec![worker]);
    router.retry_config.max_retries = 1;
    let heard = hearing_engine_on(&router.policy_registry);
    let selected = router.select_first_worker(None).unwrap();
    let gate = selection::gate(&selected);
    let tracker = InFlightRequestTracker::new();
    let router = Arc::new(router);
    let app = edge(&router, &tracker);
    let (response, rows) = timeout(
        LIMIT,
        holds::with_rows("smg_", app.oneshot(request("m", false))),
    )
    .await
    .unwrap();
    let answer = response.unwrap();
    assert_eq!(answer.status(), StatusCode::BAD_GATEWAY);
    assert_eq!(
        extract_error_code_from_response(&answer),
        "call_upstream_connection_failed"
    );
    assert_one(&rows, WORKER_REQUESTS, &url);
    assert_one(&rows, BREAKER, "failure");
    assert_one(&rows, WORKER_ERRORS, "regular");
    assert_one(&rows, UPSTREAM, "502");
    assert_one(&rows, RESENDS, "http");
    assert_eq!(
        *heard.lock().unwrap(),
        ["issued", "dispatched Single", "completed ConnectFailed 502"]
    );
    assert!(!selected.target().circuit_breaker_can_execute());
    router.worker_registry.remove_by_url(&url).unwrap();
    assert_eq!(tracker.len(), 1, "the local error is still at the edge");
    assert_eq!(
        gate.state(),
        Drained,
        "there was no worker response to retain"
    );
    drop(answer);
    assert_eq!(tracker.len(), 0);
}

#[tokio::test]
async fn typed_retry_preserves_the_original_builder_error_accounting() {
    const BAD: &str = "http://bad-worker:8000";
    let bad = BasicWorkerBuilder::new(BAD)
        .worker_type(WorkerType::Regular)
        .health_config(no_health_check())
        .model(ModelCard::new("m"))
        .http_request_base_url("http://[invalid")
        .build();
    let mut good = Peer::listen("m").await;
    let mut router = streaming_router(
        PolicyConfig::ConsistentHashing,
        1 << 20,
        vec![bad, good.worker()],
    );
    router.retry_config.max_retries = 2;
    router.retry_config.initial_backoff_ms = 1;
    let router = Arc::new(router);
    let app = edge(&router, &InFlightRequestTracker::new());
    // Find a key that deterministically returns to BAD unless the attempted worker
    // is excluded. Registration order is not guaranteed.
    let mut req = request("m", false);
    let pinned = (0..256).any(|n| {
        req.headers_mut()
            .insert("x-smg-routing-key", format!("session-{n}").parse().unwrap());
        let winner = router
            .select_worker_for_model(
                placement::OwnPlacer(None),
                None,
                "m",
                PlacementInputs {
                    headers: Some(req.headers()),
                    ..Default::default()
                },
                None,
                placement::Stated::nothing,
            )
            .unwrap();
        winner.target().url() == BAD
    });
    assert!(pinned, "no key belongs to the invalid worker");

    let (answer, rows) = timeout(
        LIMIT,
        holds::with_rows("smg_", async {
            let mut response: BoxFuture<'static, Response> =
                Box::pin(async move { app.oneshot(req).await.unwrap() });
            let reply = good.receive(&mut response, false).await;
            answer_ok(reply, b"{}");
            response.await
        }),
    )
    .await
    .unwrap();
    assert_eq!(answer.status(), StatusCode::OK);
    assert_eq!(good.arrivals.load(Ordering::SeqCst), 1);
    assert_one(&rows, RETRIES, "regular");
    for family in [WORKER_REQUESTS, BREAKER] {
        let samples = holds::rows_of(&rows, family);
        for url in [BAD, &good.url] {
            assert!(
                samples
                    .iter()
                    .any(|row| row.contains(url) && row.ends_with(" 1")),
                "{samples:?}"
            );
        }
    }
    let upstream = holds::rows_of(&rows, UPSTREAM);
    assert!(
        upstream
            .iter()
            .any(|row| row.contains("500") && row.ends_with(" 1")),
        "{upstream:?}"
    );
    assert!(
        upstream
            .iter()
            .any(|row| row.contains("200") && row.ends_with(" 1")),
        "{upstream:?}"
    );
    assert_one(&rows, WORKER_ERRORS, "regular");
    assert!(holds::rows_of(&rows, RESENDS).is_empty());
}

#[tokio::test]
async fn typed_discarded_response_drains_before_outer_retry_backoff_ends() {
    for streamed in [false, true] {
        timeout(LIMIT, retry_after_discard(streamed)).await.unwrap();
    }
}

async fn retry_after_discard(streamed: bool) {
    const BACKOFF_MS: u64 = 5_000;
    let mut a = Peer::listen("m").await;
    let mut b = Peer::listen("m").await;
    let mut router = streaming_router(PolicyConfig::RoundRobin, 1 << 20, vec![a.worker()]);
    router.retry_config = RetryConfig {
        max_retries: 2,
        initial_backoff_ms: BACKOFF_MS,
        max_backoff_ms: BACKOFF_MS,
        jitter_factor: 0.0,
        ..Default::default()
    };
    let router = Arc::new(router);
    let tracker = InFlightRequestTracker::new();
    let app = edge(&router, &tracker);
    let gate = a.gate(&router);
    let (mut reply, mut response) = a.begin(&app, streamed).await;
    router
        .worker_registry
        .register(Arc::new(b.worker()))
        .unwrap();
    let head = http::Response::builder()
        .status(StatusCode::SERVICE_UNAVAILABLE)
        .header(
            CONTENT_TYPE,
            if streamed {
                "text/event-stream"
            } else {
                "application/json"
            },
        )
        .body(())
        .unwrap();
    let mut loser = reply.send_response(head, false).unwrap();
    // A real worker 503 is not a local refusal, even with the same error code.
    loser
        .send_data(
            Bytes::from_static(br#"{"error":{"code":"worker_draining"}}"#),
            !streamed,
        )
        .unwrap();
    let recorder = PrometheusBuilder::new().build_recorder();
    let metrics = recorder.handle();
    let _scope = metrics::set_default_local_recorder(&recorder);
    // Stop polling at the first pending sleep. The timer cannot drive a second attempt.
    poll_fn(|cx| {
        assert!(response.as_mut().poll(cx).is_pending());
        if metrics
            .render()
            .lines()
            .any(|line| line.starts_with(RETRIES) && line.ends_with(" 1"))
        {
            Poll::Ready(())
        } else {
            Poll::Pending
        }
    })
    .await;
    let rows: Vec<_> = metrics.render().lines().map(str::to_owned).collect();
    assert_one(&rows, UPSTREAM, "503");
    assert_one(&rows, WORKER_ERRORS, "regular");
    router.worker_registry.remove_by_url(&a.url).unwrap();
    if streamed {
        assert_eq!(
            poll_fn(|cx| loser.poll_reset(cx)).await.unwrap(),
            h2::Reason::CANCEL
        );
    }
    assert_eq!(
        gate.state(),
        Drained,
        "backoff must not own A's response or relay"
    );
    assert_eq!(b.arrivals.load(Ordering::SeqCst), 0);
    tokio::time::pause();
    tokio::time::advance(Duration::from_millis(BACKOFF_MS)).await;
    tokio::time::resume();
    let retry = b.receive(&mut response, streamed).await;
    let gate_b = b.gate(&router);
    router.worker_registry.remove_by_url(&b.url).unwrap();
    assert_eq!(gate_b.state(), Stopped);
    assert_eq!(gate.state(), Drained);
    let bytes = if streamed { DONE } else { "{}" };
    answer_ok(retry, bytes.as_bytes());
    let answer = response.await;
    assert_eq!(answer.status(), StatusCode::OK);
    assert_eq!(
        answer.into_body().collect().await.unwrap().to_bytes(),
        bytes
    );
    assert_eq!(gate_b.state(), Drained);
    assert_eq!(b.arrivals.load(Ordering::SeqCst), 1);
}

#[tokio::test]
async fn typed_buffered_edge_is_registration_local() {
    for end in [End::Complete, End::Cancel, End::ReadError] {
        timeout(LIMIT, two_workers(false, end))
            .await
            .unwrap_or_else(|_| panic!("buffered {end:?}"));
    }
}

#[tokio::test]
#[expect(
    clippy::print_stderr,
    reason = "report loopback teardown time, not a latency gate"
)]
async fn http_drain_disconnect_burst_spares_the_successor() {
    const STREAMS: usize = 8;
    timeout(LIMIT, async {
        let mut a = Peer::listen("model-a").await;
        let mut b = Peer::listen("model-b").await;
        let mut router = streaming_router(
            PolicyConfig::RoundRobin,
            1 << 20,
            vec![a.worker(), b.worker()],
        );
        router.retry_config.max_retries = 1;
        let router = Arc::new(router);
        let tracker = InFlightRequestTracker::new();
        let app = edge(&router, &tracker);
        let other = b.open_sse(&app).await;
        let old = a.gate(&router);
        let mut streams = Vec::with_capacity(STREAMS);
        for _ in 0..STREAMS {
            streams.push(a.open_sse(&app).await);
        }
        let (mut slow, mut reader) = streams.pop().unwrap();
        router.worker_registry.remove_by_url(&a.url).unwrap();
        assert_eq!(old.state(), Stopped);
        slow.send_data(Bytes::from_static(NEXT.as_bytes()), false)
            .unwrap();

        router
            .worker_registry
            .register(Arc::new(a.worker()))
            .unwrap();
        let fresh = a.gate(&router);
        assert!(!Arc::ptr_eq(&old, &fresh));
        assert_ne!(old.registration_revision(), fresh.registration_revision());
        let successor = a.open_sse(&app).await;
        assert_eq!(tracker.len(), STREAMS + 2);

        // No await between disconnects: all old readers except the slow one
        // leave before the first relay can observe its closed receiver.
        let (cancelled, bodies): (Vec<_>, Vec<_>) = streams.into_iter().unzip();
        let start = Instant::now();
        drop(bodies);
        for mut upstream in cancelled {
            assert_eq!(
                poll_fn(|cx| upstream.poll_reset(cx)).await.unwrap(),
                h2::Reason::CANCEL
            );
        }
        let elapsed = start.elapsed();
        assert_eq!(tracker.len(), 3);
        assert_eq!(old.state(), Stopped);
        read_event(&mut reader, NEXT).await;
        slow.send_data(Bytes::from_static(DONE.as_bytes()), true)
            .unwrap();
        assert_eq!(reader.collect().await.unwrap().to_bytes(), DONE);
        while old.state() != Drained {
            tokio::task::yield_now().await;
        }
        assert_eq!(tracker.len(), 2);
        for (mut upstream, mut body) in [other, successor] {
            upstream
                .send_data(Bytes::from_static(NEXT.as_bytes()), false)
                .unwrap();
            read_event(&mut body, NEXT).await;
            upstream
                .send_data(Bytes::from_static(DONE.as_bytes()), true)
                .unwrap();
            assert_eq!(body.collect().await.unwrap().to_bytes(), DONE);
        }
        assert_eq!(a.arrivals.load(Ordering::SeqCst), STREAMS + 1);
        assert_eq!(b.arrivals.load(Ordering::SeqCst), 1);
        assert_eq!(tracker.len(), 0);
        eprintln!(
            "HTTP/2 disconnect burst: {} resets in {elapsed:?}, {STREAMS} old streams",
            STREAMS - 1
        );
    })
    .await
    .expect("old streams reset or finish while the successor and B stay live");
}

#[tokio::test]
async fn typed_sse_edge_and_relay_end_independently() {
    for end in [End::Complete, End::Cancel, End::ReadError] {
        timeout(LIMIT, two_workers(true, end))
            .await
            .unwrap_or_else(|_| panic!("SSE {end:?}"));
    }
}
