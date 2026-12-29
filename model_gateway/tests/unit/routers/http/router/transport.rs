use std::{cell::Cell, future::pending, io, sync::Arc, task::Poll, time::Duration};

use axum::body::Body;
use futures_util::{poll, stream};
use http_body::{Body as HttpBody, Frame};
use http_body_util::{BodyExt, Full, StreamBody};
use smg_worker::{
    http_dispatch::{
        HttpDispatchGate,
        HttpDrainState::{self, Drained, Pending, Stopped},
    },
    identity::basic::Worker,
    test_support::{no_health_check, BasicWorkerBuilder},
    worker::{RuntimeType, WorkerStatus, WorkerType},
};
use tokio::{
    io::{AsyncReadExt, AsyncWriteExt},
    net::{TcpListener, TcpStream},
    sync::{mpsc, oneshot},
    time::timeout,
};
use tokio_stream::wrappers::ReceiverStream;

use super::{
    super::{
        build_transcription_form,
        holds::{rows_of, with_rows},
        is_pre_response_transport_error,
        selection::gate,
        tests::{plain_worker, streaming_router},
        AttemptLedger, AudioFile, Instant, PlacementInputs, Router, TranscriptionRequest,
        UNKNOWN_MODEL_ID,
    },
    *,
};
use crate::{
    config::PolicyConfig,
    middleware::edge_body::at_the_edge,
    routers::{common::attach_sized_body, http::request_stream::StreamProgress},
    server::http_client_builder,
};

#[path = "transport/h2_upload.rs"]
mod h2_upload;

const LIMIT: Duration = Duration::from_secs(10);
const LOCAL: &str = "http://127.0.0.1:1";

fn client() -> reqwest::Client {
    http_client_builder()
        .no_proxy()
        .http1_only()
        .redirect(reqwest::redirect::Policy::none())
        .retry(reqwest::retry::never())
        .build()
        .unwrap()
}

type TestSelection = HttpSelection<Arc<dyn Worker>>;

fn selected(url: &str) -> (Router, TestSelection, Arc<HttpDispatchGate>) {
    let router = streaming_router(PolicyConfig::RoundRobin, 1024, vec![plain_worker(url)]);
    let winner = router.select_first_worker(None).unwrap();
    let gate = Arc::clone(gate(&winner));
    (router, winner, gate)
}

fn router_with_client(url: &str, client: reqwest::Client) -> Router {
    let worker = BasicWorkerBuilder::new(url)
        .worker_type(WorkerType::Regular)
        .health_config(no_health_check())
        .http_client(Arc::new(client))
        .build();
    streaming_router(PolicyConfig::RoundRobin, 1024, vec![worker])
}

struct Wire {
    listener: TcpListener,
    url: String,
    requests: Cell<usize>,
}

struct Received {
    socket: TcpStream,
    head: String,
    body: Vec<u8>,
}

impl Received {
    fn header(&self, name: &str) -> Option<&str> {
        self.head.lines().find_map(|line| {
            let (key, value) = line.split_once(':')?;
            key.eq_ignore_ascii_case(name).then(|| value.trim())
        })
    }

    async fn reply(mut self, status: u16) {
        let head =
            format!("HTTP/1.1 {status} Test\r\nContent-Length: 2\r\nConnection: close\r\n\r\nok");
        self.socket.write_all(head.as_bytes()).await.unwrap();
    }
}

impl Wire {
    async fn bind() -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        Self {
            listener,
            url,
            requests: Cell::new(0),
        }
    }

    async fn read(&self) -> Received {
        let (mut socket, _) = self.listener.accept().await.unwrap();
        let mut data = Vec::with_capacity(1024);
        let end = loop {
            let n = socket.read_buf(&mut data).await.unwrap();
            assert_ne!(n, 0, "connection closed before request headers");
            if let Some(at) = data.windows(4).position(|w| w == b"\r\n\r\n") {
                break at + 4;
            }
        };
        let body = data.split_off(end);
        let mut received = Received {
            socket,
            head: String::from_utf8(data).unwrap(),
            body,
        };
        if let Some(length) = received.header("content-length") {
            let length = length.parse::<usize>().unwrap();
            assert!(received.header("transfer-encoding").is_none());
            let already = received.body.len();
            assert!(already <= length);
            received.body.resize(length, 0);
            received
                .socket
                .read_exact(&mut received.body[already..])
                .await
                .unwrap();
        } else if received.header("transfer-encoding") == Some("chunked") {
            while !received.body.ends_with(b"0\r\n\r\n") {
                let n = received.socket.read_buf(&mut received.body).await.unwrap();
                assert_ne!(n, 0, "incomplete chunked request");
            }
        } else {
            assert!(received.head.starts_with("GET "));
            assert!(received.body.is_empty());
        }
        self.requests.set(self.requests.get() + 1);
        received
    }

    // Keep listening after the last expected request: another send must not hide behind a
    // successful assertion on an accept counter or an already closed listener.
    async fn drive<T>(&self, send: impl Future<Output = T>, server: impl Future<Output = ()>) -> T {
        timeout(LIMIT, async {
            let mut send = pin!(send);
            tokio::select! {
                biased;
                () = server => (),
                _ = &mut send => panic!("send finished before the expected requests arrived"),
            }
            tokio::select! {
                biased;
                _ = self.listener.accept() => panic!("unexpected additional connection"),
                result = send => result,
            }
        })
        .await
        .expect("loopback exchange timed out")
    }
}

const RESENDS: &str = "smg_router_upstream_send_retries_total";

fn assert_resends(rows: &[String], expected: usize) {
    if expected == 0 {
        assert!(rows.is_empty(), "{rows:?}");
    } else {
        assert_eq!(
            rows,
            [format!("{RESENDS}{{router_type=\"http\"}} {expected}")]
        );
    }
}

fn form() -> Form {
    let body = TranscriptionRequest {
        model: "m".to_owned(),
        ..Default::default()
    };
    let clip = AudioFile {
        bytes: Bytes::from_static(b"RIFF-clip"),
        file_name: "clip.wav".to_owned(),
        content_type: Some("audio/wav".to_owned()),
    };
    build_transcription_form(&body, &clip, None).unwrap()
}

fn assert_form(request: &Received) {
    assert_form_body(
        request.header("content-type").unwrap(),
        request.header("content-length").unwrap(),
        &request.body,
    );
}

fn assert_form_body(content_type: &str, length: &str, bytes: &[u8]) {
    let boundary = content_type
        .strip_prefix("multipart/form-data; boundary=")
        .unwrap();
    let body = std::str::from_utf8(bytes).unwrap();
    assert_eq!(length.parse::<usize>().unwrap(), body.len());
    assert!(body.starts_with(&format!("--{boundary}\r\n")));
    assert!(body.contains("name=\"file\"; filename=\"clip.wav\""));
    assert!(body.contains(&format!("\r\n\r\nRIFF-clip\r\n--{boundary}\r\n")));
    assert!(body.contains("name=\"model\""));
    assert!(body.ends_with(&format!("\r\n\r\nm\r\n--{boundary}--\r\n")));
}

#[derive(Clone, Copy, Debug)]
enum Retry {
    Success,
    SecondClose,
    Fenced,
}

fn typed_selection(router: &Router) -> HttpSelection<placement::Placed> {
    router
        .select_worker_for_model(
            placement::OwnPlacer(None),
            None,
            UNKNOWN_MODEL_ID,
            PlacementInputs::default(),
            None,
            placement::Stated::nothing,
        )
        .unwrap()
}

async fn replay(multipart: bool, retry: Retry) {
    let wire = Wire::bind().await;
    let (router, _, gate) = selected(&wire.url);
    let starts = Cell::new(0);
    let start = || starts.set(starts.get() + 1);
    let mut forwarded = HeaderMap::new();
    forwarded.insert("authorization", HeaderValue::from_static("Bearer caller"));
    forwarded.insert("x-request-id", HeaderValue::from_static("request-42"));
    let send = async {
        let winner = typed_selection(&router);
        let post = winner
            .admit()
            .unwrap()
            .bind(&router, "/generate", Some(&forwarded), None)
            .unwrap();
        if multipart {
            post.send_form(form(), start, || Some(form())).await
        } else {
            post.send(b"abc".to_vec(), start).await
        }
    };
    let check = |incoming: &Received| {
        if multipart {
            assert_form(incoming);
        } else {
            assert_eq!(incoming.body, b"abc");
            assert_eq!(incoming.header("authorization"), Some("Bearer caller"));
            assert_eq!(incoming.header("x-request-id"), Some("request-42"));
            assert_eq!(incoming.header("content-length"), Some("3"));
            assert!(incoming.head.starts_with("POST /generate "));
        }
    };
    let server = async {
        let first = wire.read().await;
        check(&first);
        if matches!(retry, Retry::Fenced) {
            router.worker_registry.remove_by_url(&wire.url).unwrap();
            assert_eq!(gate.state(), Stopped);
            return;
        }
        drop(first);
        let second = wire.read().await;
        check(&second);
        router.worker_registry.remove_by_url(&wire.url).unwrap();
        assert_eq!(gate.state(), Stopped, "the resend owns a new admission");
        if matches!(retry, Retry::Success) {
            second.reply(200).await;
        }
    };
    let (result, rows) = with_rows(RESENDS, wire.drive(pin!(send), server)).await;
    let retries = usize::from(!matches!(retry, Retry::Fenced));
    assert_eq!(wire.requests.get(), 1 + retries);
    assert_eq!(starts.get(), 1);
    assert_resends(&rows, retries);
    if matches!(retry, Retry::Success) {
        let upstream = result.unwrap();
        assert_eq!(upstream.response.status(), 200);
        assert_eq!(gate.state(), Stopped);
        drop(upstream);
    } else {
        let error = result.unwrap_err();
        assert!(is_pre_response_transport_error(&error));
    }
    assert_eq!(gate.state(), Drained);
}

#[tokio::test]
async fn issue_9777_transport_inline_retry_requires_fresh_admission() {
    for retry in [Retry::Success, Retry::SecondClose, Retry::Fenced] {
        replay(false, retry).await;
    }
}

#[tokio::test]
async fn issue_9777_transport_rebuilt_form_requires_fresh_admission() {
    for retry in [Retry::Success, Retry::SecondClose, Retry::Fenced] {
        replay(true, retry).await;
    }
}

#[tokio::test]
async fn issue_9777_transport_failure_before_rebuilt_send_keeps_first_error() {
    enum Failure {
        InvalidHead,
        Fence,
    }
    for failure in [Failure::InvalidHead, Failure::Fence] {
        let wire = Wire::bind().await;
        let (router, dispatch, gate) = selected(&wire.url);
        let client = client();
        let rebuilt = Cell::new(false);
        let builder = || client.post(&wire.url).multipart(form());
        let mut first = reserve_head(builder(), &dispatch).unwrap();
        attach_opaque(&mut first);
        let send = execute_retryable(first, || {
            rebuilt.set(true);
            match failure {
                Failure::InvalidHead => {
                    reserve_head(builder().header("x-invalid", "a\nb"), &dispatch)
                }
                Failure::Fence => {
                    router.worker_registry.remove_by_url(&wire.url).unwrap();
                    assert_eq!(gate.state(), Drained, "old attempt released before rebuild");
                    reserve_head(builder(), &dispatch)
                }
            }
        });
        let (result, rows) = with_rows(
            RESENDS,
            wire.drive(pin!(send), async {
                assert_form(&wire.read().await);
            }),
        )
        .await;
        assert!(rebuilt.get());
        assert_resends(&rows, 0);
        assert_eq!(wire.requests.get(), 1);
        let error = result.unwrap_err();
        assert!(is_pre_response_transport_error(&error));
        assert!(!error.is_builder());
    }
}

#[tokio::test]
async fn issue_9777_transport_does_not_replay_a_deferred_or_unretained_upload() {
    for payload in [Payload::OneShot, Payload::Capped, Payload::Opaque] {
        let wire = Wire::bind().await;
        let router = router_with_client(&wire.url, client());
        let winner = typed_selection(&router);
        let gate = gate(&winner);
        let post = winner
            .admit()
            .unwrap()
            .bind(&router, "/generate", None, None)
            .unwrap();
        let starts = Cell::new(0);
        let rebuilt = Cell::new(false);
        let start = || starts.set(starts.get() + 1);
        let send = async {
            match payload {
                Payload::Opaque => {
                    post.send_form(form(), start, || {
                        rebuilt.set(true);
                        None
                    })
                    .await
                }
                Payload::Capped => {
                    post.send_streamed(
                        Body::from("abc"),
                        router.max_payload_size,
                        Arc::new(StreamProgress::new()),
                        CountAtSend::default(),
                    )
                    .await
                }
                Payload::OneShot => post.send(vec![42; STREAM_UPSTREAM_BODY_OVER], start).await,
                Payload::Inline => unreachable!("inline bytes are replayable"),
            }
        };
        let server = async {
            let incoming = wire.read().await;
            if matches!(payload, Payload::Capped) {
                assert_eq!(incoming.header("transfer-encoding"), Some("chunked"));
                assert_eq!(incoming.body, b"3\r\nabc\r\n0\r\n\r\n");
            } else if matches!(payload, Payload::OneShot) {
                assert_eq!(incoming.body.len(), STREAM_UPSTREAM_BODY_OVER);
            } else {
                assert_form(&incoming);
            }
        };
        let (result, rows) = with_rows("smg_", wire.drive(pin!(send), server)).await;
        let error = result.unwrap_err();
        assert!(
            is_pre_response_transport_error(&error),
            "{payload:?}: {error}"
        );
        assert!(!error.is_builder());
        assert_eq!(rebuilt.get(), matches!(payload, Payload::Opaque));
        assert_eq!(wire.requests.get(), 1);
        if matches!(payload, Payload::Capped) {
            // send_streamed records the logical start itself, not via a callback.
            let requests = rows_of(&rows, "smg_worker_requests_total{");
            assert_eq!(requests.len(), 1, "{rows:?}");
            assert!(
                requests[0].contains(&wire.url) && requests[0].ends_with(" 1"),
                "{rows:?}"
            );
        } else {
            assert_eq!(starts.get(), 1);
        }
        assert_resends(&rows_of(&rows, RESENDS), 0);
        router.worker_registry.remove_by_url(&wire.url).unwrap();
        assert_eq!(gate.state(), Drained);
    }
}

#[tokio::test]
async fn issue_9777_transport_worker_status_and_timeout_do_not_trigger_retry() {
    for timed_out in [false, true] {
        let wire = Wire::bind().await;
        let client = http_client_builder()
            .no_proxy()
            .http1_only()
            .timeout(Duration::from_secs(3))
            .retry(reqwest::retry::never())
            .build()
            .unwrap();
        let router = router_with_client(&wire.url, client);
        let starts = Cell::new(0);
        let winner = typed_selection(&router);
        let gate = Arc::clone(gate(&winner));
        let post = winner
            .admit()
            .unwrap()
            .bind(&router, "/generate", None, None)
            .unwrap();
        let send = post.send(b"abc".to_vec(), || starts.set(starts.get() + 1));
        let work = async {
            if timed_out {
                let mut send = pin!(send);
                let held = tokio::select! {
                    incoming = timeout(LIMIT, wire.read()) => incoming.unwrap(),
                    _ = &mut send => panic!("send completed before request arrived"),
                };
                tokio::time::pause();
                tokio::time::advance(Duration::from_secs(4)).await;
                let result = wire.drive(send, async {}).await;
                drop(held);
                result
            } else {
                wire.drive(pin!(send), async { wire.read().await.reply(500).await })
                    .await
            }
        };
        let (result, rows) = with_rows(RESENDS, pin!(work)).await;
        if timed_out {
            assert!(matches!(result, Err(e) if e.is_timeout()));
        } else {
            assert_eq!(result.unwrap().response.status(), 500);
        }
        assert_eq!(wire.requests.get(), 1);
        assert_eq!(starts.get(), 1);
        assert_resends(&rows, 0);
        router.worker_registry.remove_by_url(&wire.url).unwrap();
        assert_eq!(gate.state(), Drained);
    }
}

#[tokio::test]
async fn issue_9777_transport_unpolled_or_invalid_requests_never_execute_on_the_wire() {
    let wire = Wire::bind().await;
    let (router, dispatch, gate) = selected(&wire.url);
    let client = client();
    let starts = Cell::new(0);
    let start = || starts.set(starts.get() + 1);
    let winner = typed_selection(&router);
    let post = winner
        .admit()
        .unwrap()
        .bind(&router, "/generate", None, None)
        .unwrap();
    let send = post.send(b"abc".to_vec(), start);
    let invalid = dispatch.reserve().unwrap();
    router.worker_registry.remove_by_url(&wire.url).unwrap();
    assert_eq!(gate.state(), Pending);
    drop(send);
    assert_eq!(gate.state(), Pending, "builder has not yet failed");
    // This callback observes transport execution, not the logical attempt counted before build.
    let bad = client.get(&wire.url).header("x-bad", "a\nb");
    let err = wire
        .drive(
            async { execute_reserved(Reserved::build(bad, invalid)?, start).await },
            async {},
        )
        .await
        .unwrap_err();
    assert!(err.is_builder());
    assert_eq!(gate.state(), Drained);
    assert!(winner.admit().is_err());
    assert_eq!(starts.get(), 0);
    assert_eq!(wire.requests.get(), 0);
}

#[tokio::test]
async fn issue_9777_transport_external_head_has_no_permit() {
    let wire = Wire::bind().await;
    let external = BasicWorkerBuilder::new(&wire.url)
        .runtime_type(RuntimeType::External)
        .build();
    external.set_status(WorkerStatus::Ready);
    let router = streaming_router(PolicyConfig::RoundRobin, 1024, vec![external]);
    let selection = router.select_first_worker(None).unwrap();
    let reserved = reserve_head(client().get(&wire.url), &selection).unwrap();
    assert!(reserved.handoff.is_none());
    let starts = Cell::new(0);
    let send = execute_reserved(reserved, || starts.set(starts.get() + 1));
    let head = wire
        .drive(send, async { wire.read().await.reply(200).await })
        .await
        .unwrap();
    assert!(head.drain.is_none());
    assert_eq!(head.status(), StatusCode::OK);
    assert_eq!(starts.get(), 1);
    assert_eq!(wire.requests.get(), 1);
}

#[tokio::test]
async fn issue_9777_transport_reservation_survives_fence_until_poll_or_abandonment() {
    for abandon in [true, false] {
        let wire = Wire::bind().await;
        let (router, dispatch, gate) = selected(&wire.url);
        let reserved = reserve_head(client().get(&wire.url), &dispatch).unwrap();
        router.worker_registry.remove_by_url(&wire.url).unwrap();
        assert_eq!(gate.state(), Pending);
        let starts = Cell::new(0);
        let send = execute_reserved(reserved, || {
            assert_eq!(gate.state(), Pending);
            starts.set(starts.get() + 1);
        });
        if abandon {
            drop(send);
            assert_eq!(starts.get(), 0);
            wire.drive(async {}, async {}).await;
        } else {
            let mut send = pin!(send);
            assert!(poll!(&mut send).is_pending());
            assert_eq!(gate.state(), Stopped);
            let upstream = wire
                .drive(send, async { wire.read().await.reply(200).await })
                .await
                .unwrap();
            assert_eq!(upstream.response.status(), 200);
            assert_eq!(gate.state(), Stopped);
            assert_eq!(starts.get(), 1);
            assert_eq!(wire.requests.get(), 1);
            drop(upstream);
        }
        assert_eq!(gate.state(), Drained);
    }
}

struct Witness {
    bytes: Bytes,
    gate: Arc<HttpDispatchGate>,
    seen: Option<oneshot::Sender<HttpDrainState>>,
}

impl Witness {
    fn new(gate: &Arc<HttpDispatchGate>) -> (Self, oneshot::Receiver<HttpDrainState>) {
        let (seen, rx) = oneshot::channel();
        (
            Self {
                bytes: Bytes::from_static(b"live"),
                gate: Arc::clone(gate),
                seen: Some(seen),
            },
            rx,
        )
    }
}

impl AsRef<[u8]> for Witness {
    fn as_ref(&self) -> &[u8] {
        &self.bytes
    }
}

impl Drop for Witness {
    fn drop(&mut self) {
        let _ = self.seen.take().unwrap().send(self.gate.state());
    }
}

async fn streaming_transcription(
    upstream: RegularUpstream,
    router: &Router,
    placed: &placement::Placed,
    guard: WorkerLoadGuard,
) -> Response {
    let body = TranscriptionRequest {
        model: "m".into(),
        stream: Some(true),
        ..Default::default()
    };
    let route = "/v1/audio/transcriptions";
    let attempt = TranscriptionAttempt {
        headers: None,
        caller: None,
        body: &body,
        route,
        model_id: UNKNOWN_MODEL_ID,
        canonical_model: None,
        routing: &router.routing_derivatives(None, &body),
        is_stream: true,
        outcome: &router.begin_route(route, UNKNOWN_MODEL_ID, true),
        start: Instant::now(),
        ledger: &AttemptLedger::default(),
        tried: &parking_lot::Mutex::new(Vec::new()),
        scope: None,
    };
    upstream
        .transcription(&attempt, placed, guard, router.max_payload_size)
        .await
}

#[test]
fn issue_9777_relay_abort_releases_only_the_reader() {
    for transcription in [false, true] {
        for drop_edge_first in [false, true] {
            let runtime = tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
                .unwrap();
            let (sender, mut seen, body, gate) = runtime.block_on(async {
                let (router, _, gate) = selected(LOCAL);
                let winner = typed_selection(&router);
                let (sender, rx) = mpsc::channel::<Result<Bytes, io::Error>>(1);
                let (witness, seen) = Witness::new(&gate);
                let source = GuardedStream::new(ReceiverStream::new(rx), witness);
                let head = http::Response::builder()
                    .header(CONTENT_TYPE, "text/event-stream")
                    .body(reqwest::Body::wrap_stream(source))
                    .unwrap();
                let upstream = poll_regular(
                    std::future::ready(Ok(reqwest::Response::from(head))),
                    winner.reserve().unwrap(),
                    || {},
                )
                .await
                .unwrap();
                let guard = winner.target().guard_keeping_end(None);
                let answer = if transcription {
                    streaming_transcription(upstream, &router, winner.target(), guard).await
                } else {
                    let mode = StreamRelayMode {
                        is_stream: true,
                        chat_wire: None,
                        usage: None,
                        samples: None,
                        keeps_frame: false,
                    };
                    let source = winner.relay_source(UNKNOWN_MODEL_ID, "/generate");
                    upstream.forward(&router, mode, source, guard).await
                };
                let mut body = at_the_edge(answer).into_body();
                router.worker_registry.remove_by_url(LOCAL).unwrap();
                sender
                    .try_send(Ok(Bytes::from_static(b"data: a\n\n")))
                    .unwrap();
                let frame = timeout(LIMIT, body.frame())
                    .await
                    .unwrap()
                    .unwrap()
                    .unwrap();
                assert_eq!(frame.into_data().unwrap(), "data: a\n\n");
                assert_eq!(gate.state(), Stopped);
                assert!(!sender.is_closed());
                (sender, seen, body, gate)
            });

            // No task can observe the downstream close outside block_on on this runtime.
            let mut edge = Some(body);
            if drop_edge_first {
                drop(edge.take());
                assert_eq!(gate.state(), Stopped);
            }
            drop(runtime);
            assert_eq!(seen.try_recv().unwrap(), Stopped);
            assert!(sender.is_closed());
            if !drop_edge_first {
                assert_eq!(gate.state(), Stopped);
                drop(edge);
            }
            assert_eq!(gate.state(), Drained);
        }
    }
}

#[tokio::test]
async fn issue_9777_transport_first_poll_and_cancellation_preserve_drop_order() {
    for (pending_first, cancel) in [(false, false), (true, false), (true, true)] {
        let (router, dispatch, gate) = selected(LOCAL);
        let reserved = reserve_head(client().get(LOCAL), &dispatch).unwrap();
        let (transport_drop, mut transport_seen) = Witness::new(&gate);
        let (response_drop, mut response_seen) = Witness::new(&gate);
        let mut body = Some(Bytes::from_owner(response_drop));
        let starts = Cell::new(0);
        let polls = Cell::new(0);
        let transport = poll_fn(|_| {
            assert_eq!(starts.get(), 1);
            let first = polls.get() == 0;
            polls.set(polls.get() + 1);
            assert_eq!(gate.state(), if first { Pending } else { Stopped });
            if first && pending_first {
                return Poll::Pending;
            }
            Poll::Ready(Ok(reqwest::Response::from(http::Response::new(
                body.take().unwrap(),
            ))))
        });
        let transport = async move {
            let _witness = transport_drop;
            transport.await
        };
        let mut send = Box::pin(poll_regular(transport, reserved.handoff, || {
            starts.set(starts.get() + 1);
            router.worker_registry.remove_by_url(LOCAL).unwrap();
        }));
        if pending_first {
            assert!(poll!(&mut send).is_pending());
            assert_eq!(polls.get(), 1);
            assert_eq!(gate.state(), Stopped);
        }
        if cancel {
            drop(send);
            assert_eq!(transport_seen.try_recv().unwrap(), Stopped);
        } else {
            let Poll::Ready(Ok(upstream)) = poll!(&mut send) else {
                panic!("expected a response head")
            };
            assert_eq!(polls.get(), if pending_first { 2 } else { 1 });
            assert_eq!(gate.state(), Stopped);
            drop(upstream);
            assert_eq!(response_seen.try_recv().unwrap(), Stopped);
        }
        assert_eq!(gate.state(), Drained);
    }
}

#[derive(Clone, Copy, Debug)]
enum Payload {
    Inline,
    OneShot,
    Capped,
    Opaque,
}

impl Payload {
    fn reserve(self, builder: RequestBuilder, bytes: Bytes, dispatch: &TestSelection) -> Reserved {
        match self {
            Self::Inline | Self::OneShot => {
                let mut reserved =
                    reserve_head(builder.header(CONTENT_LENGTH, bytes.len()), dispatch).unwrap();
                drop(reserved.attach_typed(bytes));
                reserved
            }
            Self::Capped => {
                let mut reserved = reserve_head(builder, dispatch).unwrap();
                attach_capped(
                    &mut reserved,
                    Body::from(bytes),
                    usize::MAX,
                    Arc::new(StreamProgress::new()),
                );
                reserved
            }
            Self::Opaque => {
                let mut reserved = reserve_head(
                    builder.body(reqwest::Body::wrap(Full::new(bytes))),
                    dispatch,
                )
                .unwrap();
                attach_opaque(&mut reserved);
                reserved
            }
        }
    }
}

#[tokio::test]
async fn issue_9777_transport_upload_and_response_end_independently() {
    let client = client();
    for payload in [
        Payload::Inline,
        Payload::OneShot,
        Payload::Capped,
        Payload::Opaque,
    ] {
        for (upload_first, cancel) in [(true, false), (false, false), (false, true)] {
            let (router, dispatch, gate) = selected(LOCAL);
            let (mut owner, mut dropped) = Witness::new(&gate);
            if matches!(payload, Payload::OneShot) {
                owner.bytes = Bytes::from(vec![7; STREAM_UPSTREAM_BODY_OVER]);
            }
            let mut reserved =
                payload.reserve(client.post(LOCAL), Bytes::from_owner(owner), &dispatch);
            let upload = reserved.request.body_mut().take().unwrap();
            router.worker_registry.remove_by_url(LOCAL).unwrap();
            let transport = async {
                if cancel {
                    pending::<()>().await;
                }
                Ok(reqwest::Response::from(http::Response::new(
                    reqwest::Body::default(),
                )))
            };
            let mut send = Box::pin(poll_regular(transport, reserved.handoff, || {}));
            let head = if cancel {
                assert!(poll!(&mut send).is_pending());
                drop(send);
                None
            } else {
                Some(send.await.unwrap())
            };
            if upload_first {
                drop(upload);
                assert_eq!(dropped.try_recv().unwrap(), Stopped, "{payload:?}");
                assert_eq!(gate.state(), Stopped);
                drop(head);
            } else {
                drop(head);
                assert_eq!(gate.state(), Stopped, "{payload:?}, cancel={cancel}");
                drop(upload);
                assert_eq!(dropped.try_recv().unwrap(), Stopped, "{payload:?}");
            }
            assert_eq!(gate.state(), Drained);
        }
    }
}

#[tokio::test]
async fn issue_9777_transport_opaque_body_preserves_hints_trailers_and_errors() {
    let (router, dispatch, gate) = selected(LOCAL);
    let client = client();
    let mut full =
        Payload::Opaque.reserve(client.post(LOCAL), Bytes::from_static(b"abc"), &dispatch);
    let body = full.request.body_mut().as_mut().unwrap();
    assert_eq!(body.size_hint().exact(), Some(3));
    assert!(!body.is_end_stream());
    assert_eq!(
        body.frame().await.unwrap().unwrap().into_data().unwrap(),
        "abc"
    );
    assert_eq!(body.size_hint().exact(), Some(0));
    assert!(body.is_end_stream());
    drop(full);

    let mut trailers = HeaderMap::new();
    trailers.insert("x-end", HeaderValue::from_static("done"));
    let frames = stream::iter([
        Ok(Frame::data(Bytes::from_static(b"bytes"))),
        Ok(Frame::trailers(trailers.clone())),
        Err(io::Error::other("upload failed")),
    ]);
    let opaque = reqwest::Body::wrap(StreamBody::new(frames));
    let mut reserved = reserve_head(client.post(LOCAL).body(opaque), &dispatch).unwrap();
    attach_opaque(&mut reserved);
    let mut upload = reserved.request.body_mut().take().unwrap();
    router.worker_registry.remove_by_url(LOCAL).unwrap();
    drop(reserved);
    assert_eq!(
        upload.frame().await.unwrap().unwrap().into_data().unwrap(),
        "bytes"
    );
    assert_eq!(
        upload
            .frame()
            .await
            .unwrap()
            .unwrap()
            .into_trailers()
            .unwrap(),
        trailers
    );
    assert!(upload.frame().await.unwrap().unwrap_err().is_body());
    assert!(upload.frame().await.is_none());
    assert_eq!(
        gate.state(),
        Stopped,
        "EOF alone does not destroy the upload"
    );
    drop(upload);
    assert_eq!(gate.state(), Drained);
}

#[tokio::test]
async fn issue_9777_transport_capped_upload_reports_limit_and_client_abort_separately() {
    for (limit, abort) in [(8, false), (7, false), (8, true)] {
        let (router, dispatch, gate) = selected(LOCAL);
        let progress = Arc::new(StreamProgress::new());
        let last = if abort {
            Err(io::Error::other("reset"))
        } else {
            Ok(Bytes::from_static(b"defgh"))
        };
        let incoming = Body::from_stream(stream::iter([Ok(Bytes::from_static(b"abc")), last]));
        let mut reserved = reserve_head(client().post(LOCAL), &dispatch).unwrap();
        attach_capped(&mut reserved, incoming, limit, Arc::clone(&progress));
        let body = reserved.request.body_mut().take().unwrap();
        router.worker_registry.remove_by_url(LOCAL).unwrap();
        drop(reserved);
        let collected = body.collect().await;
        if abort || limit < 8 {
            assert!(collected.unwrap_err().is_body());
        } else {
            assert_eq!(collected.unwrap().to_bytes(), "abcdefgh");
        }
        assert_eq!(progress.limit_exceeded(), limit < 8);
        assert_eq!(progress.inbound_error(), abort);
        assert_eq!(gate.state(), Drained);
    }
}

#[tokio::test(start_paused = true)]
async fn issue_9777_transport_stall_only_arms_on_client_wait_and_releases_upload_last() {
    let (router, dispatch, gate) = selected(LOCAL);
    let progress = Arc::new(StreamProgress::new());
    let incoming = Body::from_stream(stream::pending::<io::Result<Bytes>>());
    let mut reserved = reserve_head(client().post(LOCAL), &dispatch).unwrap();
    attach_capped(&mut reserved, incoming, 8, Arc::clone(&progress));
    let mut upload = reserved.request.body_mut().take().unwrap();
    router.worker_registry.remove_by_url(LOCAL).unwrap();
    let mut send = Box::pin(poll_regular(pending(), reserved.handoff, || {}));
    assert!(poll!(&mut send).is_pending());
    let idle = Duration::from_secs(5);
    let mut watchdog = pin!(progress.stalled(Some(idle)));
    assert!(poll!(&mut watchdog).is_pending());
    tokio::time::advance(idle * 2).await;
    assert!(
        poll!(&mut watchdog).is_pending(),
        "unpolled worker backpressure"
    );
    assert!(poll!(upload.frame()).is_pending());
    assert!(poll!(&mut watchdog).is_pending());
    tokio::time::advance(idle).await;
    assert!(poll!(&mut watchdog).is_ready());
    drop(send);
    assert_eq!(gate.state(), Stopped);
    drop(upload);
    assert_eq!(gate.state(), Drained);
}

const SIZES: [usize; 3] = [
    STREAM_UPSTREAM_BODY_OVER - 1,
    STREAM_UPSTREAM_BODY_OVER,
    STREAM_UPSTREAM_BODY_OVER + 1,
];

#[tokio::test]
async fn issue_9777_transport_sized_body_preserves_framing_and_original_bytes() {
    let client = client();
    let regular_sizes = [0, 4, SIZES[0], SIZES[1], SIZES[2]];
    for (regular, sizes) in [(true, &regular_sizes[..]), (false, &SIZES[..])] {
        for &len in sizes {
            let bytes = vec![42; len];
            let original = bytes.as_ptr();
            let (router, _, gate) = selected(LOCAL);
            let builder = client.post(LOCAL);
            let (mut reserved, replay) = if regular {
                let winner = typed_selection(&router);
                let mut reserved =
                    reserve_head(builder.header(CONTENT_LENGTH, len), &winner).unwrap();
                let replay = reserved.attach_typed(bytes);
                assert_eq!(replay.is_some(), len < STREAM_UPSTREAM_BODY_OVER);
                (reserved, replay)
            } else {
                // PD still attaches the body immediately.
                let builder = attach_sized_body(builder, bytes.into());
                (Reserved::build(builder, None).unwrap(), None)
            };
            let request = &mut reserved.request;
            assert_eq!(request.headers().get_all(CONTENT_LENGTH).iter().count(), 1);
            assert_eq!(request.headers()[CONTENT_LENGTH], len.to_string());
            assert_eq!(
                request.try_clone().is_some(),
                len < STREAM_UPSTREAM_BODY_OVER
            );
            let mut body = request.body_mut().take().unwrap();
            let permit = reserved.handoff.map(HttpDispatchHandoff::first_polled);
            router.worker_registry.remove_by_url(LOCAL).unwrap();
            drop(permit);
            if len == 0 {
                assert_eq!(gate.state(), Drained);
                assert!(body.frame().await.is_none());
                continue;
            }
            let data = body.frame().await.unwrap().unwrap().into_data().unwrap();
            assert_eq!(data.as_ptr(), original);
            assert_eq!(data.len(), len);
            assert!(body.frame().await.is_none());
            drop(body);
            let queued = if regular { Stopped } else { Drained };
            assert_eq!(gate.state(), queued, "queued DATA outlives its body");
            let tail = data.slice(1..);
            drop(data);
            assert_eq!(gate.state(), queued, "a slice still owns the attempt");
            drop(tail);
            assert_eq!(gate.state(), Drained);
            if let Some(bytes) = replay {
                assert_eq!(bytes.as_ptr(), original);
                assert_eq!(bytes.len(), len);
                assert!(gate.try_reserve().is_none());
            }
        }
    }
}

#[tokio::test]
async fn issue_9777_transport_large_bytes_released_before_headers() {
    for len in SIZES {
        let wire = Wire::bind().await;
        let (router, dispatch, gate) = selected(&wire.url);
        let (mut owner, released) = Witness::new(&gate);
        owner.bytes = Bytes::from(vec![42; len]);
        let mut reserved = reserve_head(
            client().post(&wire.url).header(CONTENT_LENGTH, len),
            &dispatch,
        )
        .unwrap();
        let replay = reserved.attach_typed(Bytes::from_owner(owner));
        assert_eq!(replay.is_some(), len < STREAM_UPSTREAM_BODY_OVER);
        let send = execute_reserved(reserved, || {});
        let response = wire
            .drive(pin!(send), async {
                let incoming = wire.read().await;
                assert_eq!(incoming.body.len(), len);
                assert!(incoming.body.iter().all(|&b| b == 42));
                assert!(incoming.header("transfer-encoding").is_none());
                if len >= STREAM_UPSTREAM_BODY_OVER {
                    released
                        .await
                        .expect("last payload owner dropped before headers");
                }
                router.worker_registry.remove_by_url(&wire.url).unwrap();
                assert_eq!(gate.state(), Stopped);
                incoming.reply(200).await;
            })
            .await
            .unwrap();
        assert_eq!(response.response.status(), 200);
        drop(response);
        assert_eq!(gate.state(), Drained);
    }
}

#[cfg(all(
    feature = "jemalloc-stats",
    not(target_env = "msvc"),
    not(target_env = "musl")
))]
#[test]
#[expect(clippy::print_stderr, reason = "report ownership metadata cost")]
fn issue_9777_transport_chunk_ownership_cost_is_independent_of_payload_size() {
    use std::hint::black_box;

    use crate::routers::grpc::testing::bytes_allocated_during;
    let (_router, _, gate) = selected(LOCAL);
    let handoff = Arc::clone(&gate).try_reserve().unwrap();
    let measure_owner = |len| {
        let bytes = Bytes::from(vec![42; len]);
        bytes_allocated_during(|| drop(black_box(protected(bytes, Some(&handoff)))))
    };
    black_box(measure_owner(4));
    assert_eq!(measure_owner(0), 0);
    let small = measure_owner(4);
    for len in [1024, SIZES[0], SIZES[1], SIZES[2]] {
        assert_eq!(measure_owner(len), small, "payload size {len}");
    }

    let permit = Arc::new(handoff.fork_upload());
    let measure = |size: usize, count: usize| {
        let src = Bytes::from(vec![42; size]);
        // Promote the source to shared storage outside the measured region.
        let _source = src.clone();
        bytes_allocated_during(|| {
            for _ in 0..count {
                let guarded = protect_chunk(src.clone(), &permit);
                assert_eq!(guarded.as_ptr(), src.as_ptr());
                drop(black_box(guarded));
            }
        })
    };
    assert_eq!(measure(0, 64), 0);
    let one = measure(1, 1);
    let many = measure(16 * 1024, 64);
    assert_eq!(many, 64 * one);
    assert_eq!(measure(1024 * 1024, 1), one);
    eprintln!("Upload owner bytes: typed={small} one_chunk={one} 64_chunks={many}");
}

#[cfg(all(
    feature = "jemalloc-stats",
    not(target_env = "msvc"),
    not(target_env = "musl")
))]
#[test]
#[expect(
    clippy::print_stderr,
    reason = "report transport attachment costs by body shape"
)]
fn issue_9777_transport_attachment_bytes_at_the_replay_threshold() {
    use crate::routers::grpc::testing::bytes_allocated_during;

    let client = client();
    let (_router, _, gate) = selected(LOCAL);
    for tracked in [false, true] {
        let reserve = || tracked.then(|| Arc::clone(&gate).try_reserve().unwrap());
        let mut multipart =
            Reserved::build(client.post(LOCAL).multipart(form()), reserve()).unwrap();
        let opaque = bytes_allocated_during(|| attach_opaque(&mut multipart));
        drop(multipart);
        let typed = SIZES.map(|len| {
            let mut request =
                Reserved::build(client.post(LOCAL).header(CONTENT_LENGTH, len), reserve()).unwrap();
            let bytes = vec![42; len];
            let mut replay = None;
            let allocated = bytes_allocated_during(|| replay = request.attach_typed(bytes));
            assert_eq!(replay.is_some(), len < STREAM_UPSTREAM_BODY_OVER);
            drop((request, replay));
            allocated
        });
        eprintln!("Attachment bytes: tracked={tracked} multipart={opaque} sizes={SIZES:?} typed={typed:?}");
    }
}

#[cfg(all(
    feature = "jemalloc-stats",
    not(target_env = "msvc"),
    not(target_env = "musl")
))]
#[test]
#[expect(
    clippy::print_stderr,
    reason = "distinguish discarded-head cost from construction"
)]
fn issue_9777_transport_discarded_head_releases_its_owner() {
    use crate::routers::grpc::testing::bytes_allocated_during;

    let discard = |tracked: bool| {
        let (router, _, gate) = selected(LOCAL);
        let bytes = Bytes::from_static(b"unread response");
        let head = RegularUpstream {
            response: reqwest::Response::from(http::Response::new(bytes)),
            drain: tracked.then(|| Arc::clone(&gate).try_reserve().unwrap().first_polled()),
        };
        router.worker_registry.remove_by_url(LOCAL).unwrap();
        assert_eq!(gate.state(), if tracked { Stopped } else { Drained });
        let allocated = bytes_allocated_during(|| drop(head));
        assert_eq!(gate.state(), Drained);
        allocated
    };
    let (control, tracked) = (discard(false), discard(true));
    eprintln!("Discarded head bytes: control={control} tracked={tracked}");
}

#[cfg(all(
    feature = "jemalloc-stats",
    not(target_env = "msvc"),
    not(target_env = "musl")
))]
#[test]
fn issue_9777_transport_untracked_attachments_do_not_allocate() {
    use crate::routers::grpc::testing::bytes_allocated_during;

    let client = client();
    let mut inline = Reserved::build(client.post(LOCAL).header(CONTENT_LENGTH, 4), None).unwrap();
    let mut multipart = Reserved::build(client.post(LOCAL).multipart(form()), None).unwrap();
    let bytes = Bytes::from_static(b"data");
    assert_eq!(
        bytes_allocated_during(|| drop(inline.attach_typed(bytes))),
        0
    );
    assert_eq!(bytes_allocated_during(|| attach_opaque(&mut multipart)), 0);
}
