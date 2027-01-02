//! Typed chat through the HTTP edge. One response window consumed means the gateway
//! polled DATA, not merely that the stub handed it to its socket.

use std::future::poll_fn;

use axum::Extension;
use futures_util::poll;
use metrics_exporter_prometheus::PrometheusBuilder;
use openai_protocol::model_card::ModelCard;
use smg_grpc_client::h2::{self, server::SendResponse, RecvStream, SendStream};
use smg_worker::{
    dispatch::{
        DispatchGate,
        DrainState::{Drained, Stopped},
    },
    health::circuit_breaker::CircuitBreakerConfig,
    test_support::{no_health_check, tracked_http_gate, BasicWorkerBuilder, RefusedAddress},
};
use tokio::{net::TcpListener, time::timeout};
use tower::ServiceExt;

use super::*;
use crate::{
    middleware::HttpMetricsLayer,
    observability::inflight_tracker::InFlightRequestTracker,
    routers::common::placement::tests::{engine_registry, hearing_engine_on},
    server::worker_client_builder,
};

#[path = "bodyless.rs"]
mod bodyless;

const CHAT: &str = "/v1/chat/completions";
const TARGET: &str = "x-smg-target-worker";
const WINDOW: usize = 1024;
const FIRST: &str = "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"first\"}}]}\n\n";
const DONE: &str = "data: [DONE]\n\n";

fn worker_at(url: &str) -> BasicWorkerBuilder {
    BasicWorkerBuilder::new(url)
        .worker_type(WorkerType::Regular)
        .health_config(no_health_check())
}

fn single_attempt(workers: Vec<BasicWorker>) -> Arc<Router> {
    let mut router = streaming_router(PolicyConfig::RoundRobin, 1 << 20, workers);
    router.retry_config.max_retries = 1;
    Arc::new(router)
}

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
        worker_at(&self.url)
            .model(ModelCard::new(self.model))
            .http_client(Arc::new(client))
    }

    fn gate(&self, router: &Router) -> Arc<DispatchGate> {
        let worker = router.worker_registry.get_by_url(&self.url).unwrap();
        let snapshot = router.worker_registry.get_routing_snapshot(self.model);
        Arc::clone(tracked_http_gate(snapshot.routing(), &worker))
    }

    fn assert_arrivals(&self, expected: usize) {
        assert_eq!(
            self.arrivals.load(Ordering::SeqCst),
            expected,
            "{}",
            self.url
        );
    }

    fn remove_while_active(&self, router: &Router, gate: &DispatchGate) {
        fence_http(&router.worker_registry, &self.url);
        router.worker_registry.remove_by_url(&self.url).unwrap();
        assert_eq!(gate.state(), Stopped, "{}", self.url);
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

    async fn receive_post(
        &mut self,
        response: &mut (impl Future<Output = Response> + Unpin),
        path: &str,
        mut capture: Option<&mut Vec<u8>>,
    ) -> SendResponse<Bytes> {
        let (head, reply) = self.receive_head(response, Method::POST, path).await;
        let mut upload = head.into_body();
        while let Some(chunk) = upload.data().await {
            let chunk = chunk.unwrap();
            upload.flow_control().release_capacity(chunk.len()).unwrap();
            if let Some(bytes) = &mut capture {
                bytes.extend_from_slice(&chunk);
            }
        }
        reply
    }

    async fn receive(
        &mut self,
        response: &mut BoxFuture<'static, Response>,
        streamed: bool,
    ) -> SendResponse<Bytes> {
        let mut bytes = Vec::new();
        let reply = self.receive_post(response, CHAT, Some(&mut bytes)).await;
        let body: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(body["model"], self.model);
        assert_eq!(body["stream"], streamed);
        reply
    }

    async fn open_sse(&mut self, app: &axum::Router) -> (SendStream<Bytes>, Body) {
        let (reply, response) = self.begin(app, true).await;
        let mut upstream = start_reply(reply, StatusCode::OK, "text/event-stream");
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

fn start_reply(
    mut reply: SendResponse<Bytes>,
    status: StatusCode,
    mime: &str,
) -> SendStream<Bytes> {
    let head = http::Response::builder()
        .status(status)
        .header(CONTENT_TYPE, mime)
        .body(())
        .unwrap();
    reply.send_response(head, false).unwrap()
}

async fn assert_cancelled(stream: &mut SendStream<Bytes>) {
    assert_eq!(
        poll_fn(|cx| stream.poll_reset(cx)).await.unwrap(),
        h2::Reason::CANCEL
    );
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

async fn replay(
    router: &Arc<Router>,
    route: &'static str,
    polls: &Arc<AtomicUsize>,
    numbered: bool,
) -> Response {
    let target = |headers: &mut HeaderMap| {
        if numbered {
            headers.insert(TARGET, HeaderValue::from_static("0"));
        }
    };
    match route {
        CHAT => {
            let mut req = request("m", false);
            target(req.headers_mut());
            edge(router, &InFlightRequestTracker::new())
                .oneshot(req)
                .await
                .unwrap()
        }
        AUDIO => {
            let mut headers = audio_headers();
            target(&mut headers);
            transcribe(router, &headers, "m").await
        }
        GENERATE => {
            let mut req = raw_request(polls);
            target(req.headers_mut());
            router
                .route_streaming_request(req, route, false)
                .await
                .expect("the raw request stays unread until admitted")
        }
        _ => panic!("unsupported replay route: {route}"),
    }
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
    gate: &DispatchGate,
    end: End,
) {
    let (reply, mut response) = a.begin(app, false).await;
    a.remove_while_active(router, gate);
    let mut upstream = start_reply(reply, StatusCode::OK, "application/json");
    read_window(&mut upstream, &mut response).await;
    assert_eq!(gate.state(), Stopped, "reading a partial worker response");
    match end {
        End::Cancel => {
            drop(response);
            assert_eq!(gate.state(), Drained);
            assert_cancelled(&mut upstream).await;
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
    gate: &DispatchGate,
    tracker: &InFlightRequestTracker,
    end: End,
) {
    let recorder = PrometheusBuilder::new().build_recorder();
    let metrics = recorder.handle();
    let _scope = metrics::set_default_local_recorder(&recorder);
    let (mut upstream, body) = a.open_sse(app).await;
    a.remove_while_active(router, gate);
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
        // Keep a same-URL successor active through disconnect of the old reader.
        router
            .worker_registry
            .register(Arc::new(a.worker()))
            .unwrap();
        let fresh = a.gate(router);
        assert_ne!(fresh.registration_revision(), gate.registration_revision());
        let (mut successor, reader) = a.open_sse(app).await;
        // No yield between dropping the edge and checking the independent relay.
        drop(body);
        assert_eq!(tracker.len(), 1);
        assert_eq!(gate.state(), Stopped, "the relay still owns the upstream");
        assert_cancelled(&mut upstream).await;
        assert_eq!(gate.state(), Drained);
        successor
            .send_data(Bytes::from_static(DONE.as_bytes()), true)
            .unwrap();
        assert_eq!(reader.collect().await.unwrap().to_bytes(), DONE);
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
    assert_eq!(tracker.len(), 1);
    assert_eq!(gate.state(), Stopped, "the answer is queued at the edge");
    let tail = body.collect().await.unwrap().to_bytes();
    let text = std::str::from_utf8(&tail).unwrap();
    assert!(text.ends_with(DONE), "{text}");
    assert_eq!(text.contains("\"error\""), failed, "{text}");
    assert_eq!(gate.state(), Drained);
}

async fn edge_lifetime(streamed: bool, end: End) {
    let mut peer = Peer::listen("m").await;
    let router = single_attempt(vec![peer.worker()]);
    let tracker = InFlightRequestTracker::new();
    let app = edge(&router, &tracker);
    let gate = peer.gate(&router);
    if streamed {
        sse(&mut peer, &app, &router, &gate, &tracker, end).await;
    } else {
        buffered(&mut peer, &app, &router, &gate, end).await;
    }
    assert_eq!(gate.state(), Drained);
    assert_eq!(tracker.len(), 0);
}

fn select_chat(router: &Router, req: &Request) -> HttpSelection<placement::Placed> {
    selection::select(
        router,
        "m",
        PlacementInputs {
            headers: Some(req.headers()),
            ..Default::default()
        },
    )
}

#[tokio::test]
async fn typed_fenced_handback_is_released_without_a_worker_verdict() {
    timeout(LIMIT, async {
        let mut peer = Peer::listen("m").await;
        let candidate = trips_on_first_failure(peer.builder());
        let (mut router, heard) = session_router(candidate, 1 << 20);
        router.retry_config = fast_retry_config(3);
        let router = Arc::new(router);
        let tracker = InFlightRequestTracker::new();
        let app = edge(&router, &tracker);
        let mut req = request("m", false);
        let winner = select_chat(&router, &req);
        assert_eq!(winner.target().issued_session_header(), Some("x-talk"));
        let old = Arc::clone(selection::gate(&winner));
        let worker = Arc::clone(winner.target().worker());
        HandedBack::carry_placed(&mut req, "m", winner);
        rejoin(&router.worker_registry, &peer.url);
        let fresh = peer.gate(&router);
        assert!(!Arc::ptr_eq(&old, &fresh));
        let b = Peer::listen("m").await;
        router
            .worker_registry
            .register(Arc::new(b.worker()))
            .unwrap();

        let (response, rows) = holds::with_rows("smg_", app.clone().oneshot(req)).await;
        let response = response.unwrap();
        assert_terminal_fence(&response, &rows, metrics_labels::ENDPOINT_CHAT);
        b.assert_arrivals(0);
        router.worker_registry.remove_by_url(&b.url).unwrap();
        peer.assert_arrivals(0);
        assert_eq!(worker.load(), 0);
        assert_eq!(*heard.lock().unwrap(), ["issued", "released Abandoned"]);
        assert!(worker.circuit_breaker_can_execute());
        drop(response);
        let (response, rows) = holds::with_rows("smg_", async {
            let (reply, response) = peer.begin(&app, false).await;
            peer.remove_while_active(&router, &fresh);
            assert_eq!(old.state(), Drained);
            answer_ok(reply, b"{}");
            response.await
        })
        .await;
        assert_eq!(response.status(), StatusCode::OK);
        assert!(response.headers().contains_key("x-talk"));
        peer.assert_arrivals(1);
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
async fn strict_veto_is_terminal_before_dispatch_even_with_a_ready_alternate() {
    for (route, endpoint) in [
        (CHAT, metrics_labels::ENDPOINT_CHAT),
        (AUDIO, "transcriptions"),
        (GENERATE, "generate"),
    ] {
        let (a, first) = tests::fixed_status_upstream(&[route], StatusCode::OK).await;
        let (b, second) = tests::fixed_status_upstream(&[route], StatusCode::OK).await;
        let (mut router, heard) = session_router(holds::worker_of(&a, "m"), 1024);
        router.retry_config = fast_retry_config(3);
        if route == AUDIO {
            router.max_buffered_request_bytes = CLIP.len() as u64;
        }
        let router = Arc::new(router);
        let registry = Arc::clone(&router.worker_registry);
        let worker = registry.get_by_url(&a).unwrap();
        let polls = Arc::new(AtomicUsize::new(0));
        let sent = SentEvents::default();
        let _subscriber = test_subscriber(sent.clone());
        let (answer, rows) = dispatch_rows(binding::before_reserve(
            move || {
                rejoin(&registry, &a);
                registry
                    .register(Arc::new(holds::worker_of(&b, "m")))
                    .unwrap();
            },
            Box::pin(replay(&router, route, &polls, false)),
        ))
        .await;
        assert_terminal_fence(&answer, &rows, endpoint);
        assert_refused(answer).await;
        assert_eq!(*heard.lock().unwrap(), ["issued", "released Abandoned"]);
        assert_eq!(worker.load(), 0);
        for counter in [sent.0, polls, first, second] {
            assert_eq!(counter.load(Ordering::SeqCst), 0, "{route}");
        }
    }
}

#[tokio::test]
async fn only_a_new_request_can_renumber_target_zero() {
    let a = Peer::listen("m").await;
    let (b, hits) = tests::fixed_status_upstream(&[CHAT], StatusCode::OK).await;
    let mut router = streaming_router(PolicyConfig::ConsistentHashing, 1024, vec![a.worker()]);
    router.retry_config = fast_retry_config(3);
    let router = Arc::new(router);
    let registry = Arc::clone(&router.worker_registry);
    let url = a.url.clone();
    let polls = Arc::new(AtomicUsize::new(0));
    let send = || Box::pin(replay(&router, CHAT, &polls, true));
    let (answer, rows) = dispatch_rows(binding::before_reserve(
        move || {
            fence_http(&registry, &url);
            registry.remove_by_url(&url).unwrap();
            registry
                .register(Arc::new(holds::worker_of(&b, "m")))
                .unwrap();
        },
        send(),
    ))
    .await;
    assert_terminal_fence(&answer, &rows, metrics_labels::ENDPOINT_CHAT);
    a.assert_arrivals(0);
    assert_eq!(hits.load(Ordering::SeqCst), 0);
    assert_eq!(
        timeout(LIMIT, send()).await.unwrap().status(),
        StatusCode::OK
    );
    assert_eq!(hits.load(Ordering::SeqCst), 1);
}

#[tokio::test]
async fn strict_veto_does_not_forward_local_credentials_to_a_joining_provider() {
    let a = Peer::listen("m").await;
    let (url, hits) = tests::fixed_status_upstream(&[CHAT], StatusCode::OK).await;
    let mut router = streaming_router(PolicyConfig::RoundRobin, 1024, vec![a.worker()]);
    router.retry_config = fast_retry_config(3);
    let registry = Arc::clone(&router.worker_registry);
    let provider = worker_at(&url)
        .runtime_type(RuntimeType::External)
        .model(ModelCard::new("m"))
        .build();
    let caller = test_tenant();
    let mut chat = holds::asking("hello", false);
    chat.model = "m".to_owned();
    let chat = Arc::new(chat);
    let mut headers = HeaderMap::new();
    headers.insert("authorization", HeaderValue::from_static("Bearer local"));
    let (answer, rows) = dispatch_rows(binding::before_reserve(
        move || {
            fence_http(&registry, &a.url);
            registry.remove_by_url(&a.url).unwrap();
            registry.register(Arc::new(provider)).unwrap();
        },
        router.route_chat(Some(&headers), &caller, Arc::clone(&chat), "m"),
    ))
    .await;
    assert_terminal_fence(&answer, &rows, metrics_labels::ENDPOINT_CHAT);
    assert_eq!(hits.load(Ordering::SeqCst), 0);
    headers.insert("authorization", HeaderValue::from_static("Bearer provider"));
    let answer = timeout(LIMIT, router.route_chat(Some(&headers), &caller, chat, "m"))
        .await
        .unwrap();
    assert_eq!(answer.status(), StatusCode::OK);
    assert_eq!(hits.load(Ordering::SeqCst), 1);
}

#[tokio::test]
async fn a_blocked_resend_keeps_the_first_transport_error_and_stops_outer_retry() {
    for (route, numbered) in [(CHAT, false), (AUDIO, true)] {
        let mut a = Peer::listen("m").await;
        let (b, hits) = tests::fixed_status_upstream(&[route], StatusCode::OK).await;
        let mut router =
            streaming_router(PolicyConfig::ConsistentHashing, 1 << 20, vec![a.worker()]);
        router.retry_config = fast_retry_config(3);
        router.max_buffered_request_bytes = 1 << 20;
        let router = Arc::new(router);
        let gate = a.gate(&router);
        let polls = Arc::new(AtomicUsize::new(0));
        let (answer, rows) = dispatch_rows(async {
            let mut work = Box::pin(replay(&router, route, &polls, numbered));
            let mut reply = a.receive_post(&mut work, route, None).await;
            a.remove_while_active(&router, &gate);
            router
                .worker_registry
                .register(Arc::new(holds::worker_of(&b, "m")))
                .unwrap();
            reply.send_reset(h2::Reason::REFUSED_STREAM);
            work.await
        })
        .await;
        assert_eq!(hits.load(Ordering::SeqCst), 0);
        assert_eq!(answer.status(), StatusCode::BAD_GATEWAY);
        assert!(!is_retryable_response(&answer));
        a.assert_arrivals(1);
        assert_eq!(gate.state(), Drained);
        assert_one(&rows, UPSTREAM, "502");
        assert_absent(&rows, &[RETRIES, EXHAUSTED, RESENDS]);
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
            let router = single_attempt(vec![worker]);
            let gate = peer.gate(&router);
            let app = edge(&router, &InFlightRequestTracker::new());
            let (answer, rows) = holds::with_rows("smg_", async {
                let (mut first, mut response) = peer.begin(&app, false).await;
                match change {
                    Change::Unchanged => {}
                    Change::Remove => policies.replace(Default::default()),
                    Change::Rotate | Change::RequireTls => {
                        policies.replace([(key, policy(b"ca-2"))].into());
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
            peer.assert_arrivals(2);
            peer.remove_while_active(&router, &gate);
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
    let worker = trips_on_first_failure(worker_at(&url).model(ModelCard::new("m")));
    let mut router =
        streaming_router_with_registry(Arc::new(engine_registry()), 1 << 20, vec![worker]);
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
    fence_http(&router.worker_registry, &url);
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
    let bad = worker_at(BAD)
        .model(ModelCard::new("m"))
        .http_request_base_url("http://[invalid")
        .build();
    let mut good = Peer::listen("m").await;
    let mut router = streaming_router_with_registry(
        Arc::new(PolicyRegistry::new(PolicyConfig::ConsistentHashing)),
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
        select_chat(&router, &req).target().url() == BAD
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
    good.assert_arrivals(1);
    assert_one(&rows, RETRIES, "regular");
    for (family, labels) in [
        (WORKER_REQUESTS, [BAD, good.url.as_str()]),
        (BREAKER, [BAD, &good.url]),
        (UPSTREAM, ["500", "200"]),
    ] {
        let samples = holds::rows_of(&rows, family);
        for label in labels {
            assert!(
                samples
                    .iter()
                    .any(|row| row.contains(label) && row.ends_with(" 1")),
                "{samples:?}"
            );
        }
    }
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
    let (reply, mut response) = a.begin(&app, streamed).await;
    router
        .worker_registry
        .register(Arc::new(b.worker()))
        .unwrap();
    let mime = if streamed {
        "text/event-stream"
    } else {
        "application/json"
    };
    let mut loser = start_reply(reply, StatusCode::SERVICE_UNAVAILABLE, mime);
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
    fence_http(&router.worker_registry, &a.url);
    router.worker_registry.remove_by_url(&a.url).unwrap();
    if streamed {
        assert_cancelled(&mut loser).await;
    }
    assert_eq!(
        gate.state(),
        Drained,
        "backoff must not own A's response or relay"
    );
    b.assert_arrivals(0);
    tokio::time::pause();
    tokio::time::advance(Duration::from_millis(BACKOFF_MS)).await;
    tokio::time::resume();
    let retry = b.receive(&mut response, streamed).await;
    let gate_b = b.gate(&router);
    b.remove_while_active(&router, &gate_b);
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
    b.assert_arrivals(1);
}

#[tokio::test]
async fn typed_edge_and_relay_end_independently() {
    for streamed in [false, true] {
        for end in [End::Complete, End::Cancel, End::ReadError] {
            timeout(LIMIT, edge_lifetime(streamed, end))
                .await
                .unwrap_or_else(|_| panic!("streamed={streamed} {end:?}"));
        }
    }
}
