use std::{cell::Cell, future::pending, io, sync::Arc, task::Poll, time::Duration};

use axum::body::Body;
use futures_util::{poll, stream};
use http_body::{Body as HttpBody, Frame};
use http_body_util::{BodyExt, Full, StreamBody};
use smg_worker::{
    dispatch::{
        DispatchGate,
        DrainState::{self, Drained, Pending, Stopped},
    },
    identity::basic::Worker,
    test_support::{fence_http, no_health_check, BasicWorkerBuilder},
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
        is_pre_response_transport_error, is_retryable_response,
        selection::{self, gate},
        send_with_stale_conn_retry_if,
        tests::{plain_worker, streaming_router},
        AttemptLedger, AudioFile, Instant, PlacementInputs, Router, TranscriptionRequest,
        UNKNOWN_MODEL_ID,
    },
    *,
};
use crate::{
    config::PolicyConfig, middleware::edge_body::at_the_edge,
    routers::http::request_stream::StreamProgress, server::http_client_builder,
};

#[path = "transport/h2_upload.rs"]
mod h2_upload;

const LIMIT: Duration = Duration::from_secs(10);
const LOCAL: &str = "http://127.0.0.1:1";

fn http1() -> reqwest::ClientBuilder {
    http_client_builder()
        .no_proxy()
        .http1_only()
        .retry(reqwest::retry::never())
}

fn client() -> reqwest::Client {
    http1()
        .redirect(reqwest::redirect::Policy::none())
        .build()
        .unwrap()
}

type TestSelection = HttpSelection<Arc<dyn Worker>>;

fn selected(url: &str) -> (Router, TestSelection, Arc<DispatchGate>) {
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

    // Advance only once the request is on the wire. Keep the connection open
    // through the timeout so EOF cannot masquerade as the error under test.
    async fn time_out<T>(&self, send: impl Future<Output = T>) -> T {
        let mut send = pin!(send);
        let held = tokio::select! {
            incoming = timeout(LIMIT, self.read()) => incoming.unwrap(),
            _ = &mut send => panic!("send completed before request arrived"),
        };
        tokio::time::pause();
        tokio::time::advance(Duration::from_secs(4)).await;
        let result = self.drive(send, async {}).await;
        tokio::time::resume();
        drop(held);
        result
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
    selection::select(router, UNKNOWN_MODEL_ID, PlacementInputs::default())
}

fn bound_post<'a>(
    router: &Router,
    winner: &'a HttpSelection<placement::Placed>,
    headers: Option<&'a HeaderMap>,
) -> BoundPost<'a> {
    winner
        .admit()
        .unwrap()
        .bind(router, "/generate", headers, None)
        .unwrap()
}

fn stop(router: &Router, url: &str, gate: &DispatchGate) {
    fence_http(&router.worker_registry, url);
    assert_eq!(gate.state(), Stopped);
}

fn assert_replay(
    retry: Retry,
    winner: &HttpSelection<placement::Placed>,
    result: Result<RegularUpstream, reqwest::Error>,
    rows: &[String],
) {
    let gate = gate(winner);
    assert_resends(rows, usize::from(!matches!(retry, Retry::Fenced)));
    if matches!(retry, Retry::Success) {
        let upstream = result.unwrap();
        assert_eq!(upstream.response.status(), 200);
        assert_eq!(gate.state(), Stopped);
        drop(upstream);
    } else {
        let error = result.unwrap_err();
        assert!(is_pre_response_transport_error(&error));
        let response = winner.post_error(error);
        assert_eq!(response.status(), StatusCode::BAD_GATEWAY);
        // A fence after the resend began must not veto a subsequent outer retry.
        assert_eq!(
            is_retryable_response(&response),
            matches!(retry, Retry::SecondClose)
        );
    }
    assert_eq!(gate.state(), Drained);
}

async fn replay(payload: Payload, retry: Retry) {
    let wire = Wire::bind().await;
    let (router, _, gate) = selected(&wire.url);
    let starts = Cell::new(0);
    let start = || starts.set(starts.get() + 1);
    let mut forwarded = HeaderMap::new();
    forwarded.insert("authorization", HeaderValue::from_static("Bearer caller"));
    forwarded.insert("x-request-id", HeaderValue::from_static("request-42"));
    let winner = typed_selection(&router);
    let post = bound_post(&router, &winner, Some(&forwarded));
    let send = payload.send(post, &router, start, || Some(form()));
    let check = |incoming: &Received| {
        if matches!(payload, Payload::Opaque) {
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
            stop(&router, &wire.url, &gate);
            return;
        }
        drop(first);
        let second = wire.read().await;
        check(&second);
        stop(&router, &wire.url, &gate);
        if matches!(retry, Retry::Success) {
            second.reply(200).await;
        }
    };
    let (result, rows) = with_rows(RESENDS, wire.drive(pin!(send), server)).await;
    let retries = usize::from(!matches!(retry, Retry::Fenced));
    assert_eq!(wire.requests.get(), 1 + retries);
    assert_eq!(starts.get(), 1);
    assert_replay(retry, &winner, result, &rows);
}

#[tokio::test]
async fn transport_inline_retry_requires_fresh_admission() {
    for retry in [Retry::Success, Retry::SecondClose, Retry::Fenced] {
        replay(Payload::Inline, retry).await;
    }
}

#[tokio::test]
async fn transport_rebuilt_form_requires_fresh_admission() {
    for retry in [Retry::Success, Retry::Fenced] {
        replay(Payload::Opaque, retry).await;
    }
}

#[tokio::test]
async fn stale_conn_retry_consults_the_veto_only_for_a_replayable_transport_failure() {
    for replayable in [false, true] {
        let wire = Wire::bind().await;
        let body = Bytes::from_static(b"abc");
        let builder = client().post(&wire.url).header(CONTENT_LENGTH, body.len());
        let builder = if replayable {
            builder.body(body)
        } else {
            builder.body(reqwest::Body::wrap(Full::new(body)))
        };
        let consulted = Cell::new(false);
        let send = send_with_stale_conn_retry_if(builder, || {
            assert_eq!(wire.requests.get(), 1);
            consulted.set(true);
            false
        });
        let (result, rows) = with_rows(
            RESENDS,
            wire.drive(send, async {
                assert_eq!(wire.read().await.body, b"abc");
            }),
        )
        .await;
        assert_eq!(consulted.get(), replayable);
        assert_resends(&rows, 0);
        assert!(is_pre_response_transport_error(&result.unwrap_err()));
    }
}

#[tokio::test]
async fn transport_failure_before_rebuilt_send_keeps_first_error() {
    let wire = Wire::bind().await;
    let (router, dispatch, gate) = selected(&wire.url);
    let client = client();
    let builder = || client.post(&wire.url).multipart(form());
    let first = reserve_opaque(builder(), &dispatch);
    let send = execute_retryable(first, || {
        fence_http(&router.worker_registry, &wire.url);
        assert_eq!(gate.state(), Drained, "old attempt released before rebuild");
        reserve_head(builder().header("x-invalid", "a\nb"), &dispatch)
    });
    let (result, rows) = with_rows(
        RESENDS,
        wire.drive(pin!(send), async {
            assert_form(&wire.read().await);
        }),
    )
    .await;
    assert_resends(&rows, 0);
    let error = result.unwrap_err();
    assert!(is_pre_response_transport_error(&error));
    assert_eq!(error.url().unwrap().as_str(), format!("{}/", wire.url));
    assert_eq!(gate.state(), Drained);
    assert!(is_retryable_response(&dispatch.post_error(error)));
}

#[tokio::test]
async fn transport_does_not_replay_a_deferred_or_unretained_upload() {
    for payload in [Payload::OneShot, Payload::Capped, Payload::Opaque] {
        let wire = Wire::bind().await;
        let router = router_with_client(&wire.url, client());
        let winner = typed_selection(&router);
        let gate = gate(&winner);
        let post = bound_post(&router, &winner, None);
        let starts = Cell::new(0);
        let rebuilt = Cell::new(false);
        let start = || starts.set(starts.get() + 1);
        let send = payload.send(post, &router, start, || {
            rebuilt.set(true);
            None
        });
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
        fence_http(&router.worker_registry, &wire.url);
        assert_eq!(gate.state(), Drained);
    }
}

#[tokio::test]
async fn transport_worker_status_and_timeout_do_not_trigger_retry() {
    for timed_out in [false, true] {
        let wire = Wire::bind().await;
        let client = http1().timeout(Duration::from_secs(3)).build().unwrap();
        let router = router_with_client(&wire.url, client);
        let starts = Cell::new(0);
        let winner = typed_selection(&router);
        let gate = Arc::clone(gate(&winner));
        let post = bound_post(&router, &winner, None);
        let send = post.send(b"abc".to_vec(), || starts.set(starts.get() + 1));
        let work = async {
            if timed_out {
                wire.time_out(send).await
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
        fence_http(&router.worker_registry, &wire.url);
        assert_eq!(gate.state(), Drained);
    }
}

#[tokio::test]
async fn transport_unpolled_or_invalid_requests_never_execute_on_the_wire() {
    let wire = Wire::bind().await;
    let (router, dispatch, gate) = selected(&wire.url);
    let client = client();
    let starts = Cell::new(0);
    let start = || starts.set(starts.get() + 1);
    let winner = typed_selection(&router);
    let post = bound_post(&router, &winner, None);
    let send = post.send(b"abc".to_vec(), start);
    let invalid = dispatch.reserve().unwrap();
    fence_http(&router.worker_registry, &wire.url);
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
async fn transport_external_head_has_no_permit() {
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
async fn transport_reservation_survives_fence_until_poll() {
    let wire = Wire::bind().await;
    let (router, dispatch, gate) = selected(&wire.url);
    let reserved = reserve_head(client().get(&wire.url), &dispatch).unwrap();
    fence_http(&router.worker_registry, &wire.url);
    assert_eq!(gate.state(), Pending);
    let mut send = pin!(execute_reserved(reserved, || assert_eq!(
        gate.state(),
        Pending
    )));
    assert!(poll!(&mut send).is_pending());
    assert_eq!(gate.state(), Stopped);
    let upstream = wire
        .drive(send, async { wire.read().await.reply(200).await })
        .await
        .unwrap();
    assert_eq!(upstream.response.status(), 200);
    assert_eq!(gate.state(), Stopped);
    drop(upstream);
    assert_eq!(gate.state(), Drained);
}

struct Witness {
    bytes: Bytes,
    gate: Arc<DispatchGate>,
    seen: Option<oneshot::Sender<DrainState>>,
}

impl Witness {
    fn new(gate: &Arc<DispatchGate>) -> (Self, oneshot::Receiver<DrainState>) {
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
        .transcription(&attempt, placed, (guard, None), router.max_payload_size)
        .await
}

#[test]
fn relay_abort_releases_only_the_reader() {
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
                        hides_first_token: false,
                    };
                    let source = winner.relay_source(UNKNOWN_MODEL_ID, "/generate");
                    upstream
                        .forward(&router, mode, source, &mut Some(guard))
                        .await
                };
                let mut body = at_the_edge(answer).into_body();
                fence_http(&router.worker_registry, LOCAL);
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
async fn transport_first_poll_and_cancellation_preserve_drop_order() {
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
            fence_http(&router.worker_registry, LOCAL);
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

fn reserve_opaque(builder: RequestBuilder, dispatch: &TestSelection) -> Reserved {
    let mut reserved = reserve_head(builder, dispatch).unwrap();
    attach_opaque(&mut reserved);
    reserved
}

impl Payload {
    async fn send(
        self,
        post: BoundPost<'_>,
        router: &Router,
        start: impl FnOnce(),
        rebuild: impl FnOnce() -> Option<Form>,
    ) -> Result<RegularUpstream, reqwest::Error> {
        match self {
            Self::Inline => post.send(b"abc".to_vec(), start).await,
            Self::OneShot => post.send(vec![42; STREAM_UPSTREAM_BODY_OVER], start).await,
            Self::Opaque => post.send_form(form(), start, rebuild).await,
            Self::Capped => {
                post.send_streamed(
                    Body::from("abc"),
                    router.max_payload_size,
                    Arc::new(StreamProgress::new()),
                    CountAtSend::default(),
                )
                .await
            }
        }
    }
}

#[tokio::test]
async fn transport_opaque_body_preserves_hints_trailers_and_errors() {
    let (router, dispatch, gate) = selected(LOCAL);
    let client = client();
    let mut full = reserve_opaque(client.post(LOCAL).body("abc"), &dispatch);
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
    let mut reserved = reserve_opaque(client.post(LOCAL).body(opaque), &dispatch);
    let mut upload = reserved.request.body_mut().take().unwrap();
    fence_http(&router.worker_registry, LOCAL);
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
async fn transport_capped_upload_reports_limit_and_client_abort_separately() {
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
        fence_http(&router.worker_registry, LOCAL);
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
async fn transport_stall_only_arms_on_client_wait_and_releases_upload_last() {
    let (router, dispatch, gate) = selected(LOCAL);
    let progress = Arc::new(StreamProgress::new());
    let incoming = Body::from_stream(stream::pending::<io::Result<Bytes>>());
    let mut reserved = reserve_head(client().post(LOCAL), &dispatch).unwrap();
    attach_capped(&mut reserved, incoming, 8, Arc::clone(&progress));
    let mut upload = reserved.request.body_mut().take().unwrap();
    fence_http(&router.worker_registry, LOCAL);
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

#[tokio::test]
async fn transport_sized_body_preserves_framing_and_original_bytes() {
    let client = client();
    for len in [0, 4, STREAM_UPSTREAM_BODY_OVER] {
        let bytes = vec![42; len];
        let original = bytes.as_ptr();
        let (router, selection, gate) = selected(LOCAL);
        let builder = client.post(LOCAL).header(CONTENT_LENGTH, len);
        let mut reserved = reserve_head(builder, &selection).unwrap();
        let replay = reserved.attach_typed(bytes);
        assert_eq!(replay.is_some(), len < STREAM_UPSTREAM_BODY_OVER);
        let mut body = reserved.request.body_mut().take().unwrap();
        fence_http(&router.worker_registry, LOCAL);
        drop(reserved);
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
        let tail = data.slice(1..);
        drop(data);
        assert_eq!(gate.state(), Stopped, "a DATA slice still owns the attempt");
        drop(tail);
        assert_eq!(gate.state(), Drained);
        if let Some(bytes) = replay {
            assert_eq!(bytes.as_ptr(), original);
            assert_eq!(bytes.len(), len);
        }
    }
}

#[tokio::test]
async fn transport_large_bytes_released_before_headers() {
    let wire = Wire::bind().await;
    let (router, _, gate) = selected(&wire.url);
    let winner = typed_selection(&router);
    let (mut owner, released) = Witness::new(&gate);
    owner.bytes = Bytes::from(vec![42; STREAM_UPSTREAM_BODY_OVER]);
    let send = bound_post(&router, &winner, None).send(Bytes::from_owner(owner), || {});
    let response = wire
        .drive(pin!(send), async {
            let incoming = wire.read().await;
            assert_eq!(incoming.body.len(), STREAM_UPSTREAM_BODY_OVER);
            assert!(incoming.body.iter().all(|&b| b == 42));
            assert!(incoming.header("transfer-encoding").is_none());
            released
                .await
                .expect("last payload owner dropped before headers");
            stop(&router, &wire.url, &gate);
            incoming.reply(200).await;
        })
        .await
        .unwrap();
    assert_eq!(response.response.status(), 200);
    drop(response);
    assert_eq!(gate.state(), Drained);
}

#[cfg(all(
    feature = "jemalloc-stats",
    not(target_env = "msvc"),
    not(target_env = "musl")
))]
#[test]
fn transport_untracked_attachments_do_not_allocate() {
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
