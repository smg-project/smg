use std::{
    future::Future,
    sync::{
        atomic::{AtomicUsize, Ordering},
        Arc,
    },
    time::Duration,
};

use axum::{
    body::Body,
    http::{header::CONTENT_LENGTH, HeaderMap, StatusCode},
    response::Response,
};
use bytes::Bytes;
use futures_util::{stream, Stream, StreamExt};
use http_body_util::BodyExt;
use smg_worker::{
    health::circuit_breaker::{CircuitBreakerConfig, CircuitState},
    identity::basic::{Worker, WorkerLoadGuard},
    test_support::RefusedAddress,
};
use tokio::sync::{mpsc, oneshot};
use tokio_stream::wrappers::ReceiverStream;

use super::{
    relay_streaming_body, ChunkHook, ChunkMode, ChunkStep, Relay, RequestEnd, StreamUsageObserver,
};
use crate::{
    observability::metrics::test_support::render_with_recorder,
    policies::PolicyRegistry,
    routers::{
        common::{
            place_request::callers::limiting_tokens_on,
            placement::tests::{engine_registry, heard_request, placing, Heard},
            sse::SSE_CHANNEL_BUFFER,
            sse_rechunk::{FlushTiming, RechunkPolicy, SseRechunker},
        },
        grpc::{backend_client::BasicWorkerBuilder, wire::Wire},
        http::{
            answer_times::AnswerTimes,
            stream_failure::RelaySource,
            usage::{CachedPart, TenantUsageTarget},
        },
    },
    server::http_client_builder,
};

fn relay_of<S>(upstream: S, mode: ChunkMode) -> Response
where
    S: Stream<Item = Result<Bytes, reqwest::Error>> + Send + 'static,
{
    let worker: Arc<dyn Worker> = Arc::new(BasicWorkerBuilder::new("http://127.0.0.1:1").build());
    relay_streaming_body(
        upstream,
        Relay {
            status: StatusCode::OK,
            upstream_sse: true,
            source: RelaySource::new("m", "/v1/chat/completions", Arc::clone(&worker)),
            guard: WorkerLoadGuard::with_key(worker, None),
            end: RequestEnd::default(),
            headers: HeaderMap::new(),
            mode,
            usage: None,
        },
    )
}

async fn frames_through(chunks: Vec<&'static [u8]>, mode: ChunkMode) -> Vec<Bytes> {
    let upstream = stream::iter(
        chunks
            .into_iter()
            .map(|chunk| Ok::<_, reqwest::Error>(Bytes::from_static(chunk))),
    );
    frames_of(relay_of(upstream, mode).into_body()).await
}

#[tokio::test]
async fn an_empty_upstream_chunk_is_no_frame_toward_the_client() {
    let chunks: Vec<&'static [u8]> = vec![b"data: a\n\n", b"", b"data: [DONE]\n\n"];
    let plain = frames_through(chunks.clone(), ChunkMode::Plain).await;
    assert_eq!(
        plain,
        [
            Bytes::from_static(b"data: a\n\n"),
            Bytes::from_static(b"data: [DONE]\n\n")
        ]
    );

    let hook = Box::new(|bytes: Bytes| ChunkStep {
        last: bytes.as_ref() == b"data: [DONE]\n\n",
        rest: Vec::new(),
        bytes,
    });
    let hooked = frames_through(chunks, ChunkMode::Hook(hook)).await;
    assert_eq!(hooked, plain);
}

#[tokio::test]
async fn the_hooks_last_chunk_ends_the_relay() {
    let hook = Box::new(|bytes: Bytes| ChunkStep {
        last: bytes.as_ref() == b"data: [DONE]\n\n",
        rest: Vec::new(),
        bytes,
    });
    let frames = frames_through(
        vec![b"data: a\n\n", b"data: [DONE]\n\n", b"data: after\n\n"],
        ChunkMode::Hook(hook),
    )
    .await;
    assert_eq!(
        frames,
        [
            Bytes::from_static(b"data: a\n\n"),
            Bytes::from_static(b"data: [DONE]\n\n")
        ]
    );
}

#[tokio::test]
async fn a_steps_rest_follows_its_bytes_in_order() {
    let hook = Box::new(|bytes: Bytes| ChunkStep {
        last: false,
        rest: vec![
            Bytes::from_static(b"b"),
            Bytes::new(),
            Bytes::from_static(b"c\n\n"),
        ],
        bytes,
    });
    let frames = frames_through(vec![b"data: a", b"data: d"], ChunkMode::Hook(hook)).await;
    assert_eq!(
        frames,
        [
            Bytes::from_static(b"data: a"),
            Bytes::from_static(b"b"),
            Bytes::from_static(b"c\n\n"),
            Bytes::from_static(b"data: d"),
            Bytes::from_static(b"b"),
            Bytes::from_static(b"c\n\n")
        ]
    );
}

struct HoldsOne(Option<Bytes>);

impl ChunkHook for HoldsOne {
    fn step(&mut self, chunk: Bytes) -> ChunkStep {
        ChunkStep {
            bytes: self.0.replace(chunk).unwrap_or_default(),
            rest: Vec::new(),
            last: false,
        }
    }

    fn finish(&mut self) -> Bytes {
        self.0.take().unwrap_or_default()
    }
}

#[tokio::test]
async fn the_hooks_held_tail_leaves_at_a_clean_upstream_end() {
    let frames = frames_through(
        vec![b"data: a\n\n", b"data: b\n\n"],
        ChunkMode::Hook(Box::new(HoldsOne(None))),
    )
    .await;
    assert_eq!(
        frames,
        [
            Bytes::from_static(b"data: a\n\n"),
            Bytes::from_static(b"data: b\n\n")
        ]
    );
}

#[tokio::test]
async fn the_hooks_held_tail_leaves_before_a_cuts_error_event() {
    let error = upstream_error().await;
    let upstream = stream::iter(vec![
        Ok(Bytes::from_static(b"data: a\n\n")),
        Ok(Bytes::from_static(b"data: b\n\n")),
        Err(error),
    ]);
    let events = events_of(
        &frames_of(relay_of(upstream, ChunkMode::Hook(Box::new(HoldsOne(None)))).into_body()).await,
    );
    let [first, second, error_event, done] = events.as_slice() else {
        panic!("{events:?}");
    };
    assert_eq!((first.as_str(), second.as_str()), ("data: a", "data: b"));
    assert!(
        error_event.starts_with("data: {\"error\":"),
        "{error_event}"
    );
    assert_eq!(done, "data: [DONE]");
}

#[tokio::test(start_paused = true)]
async fn a_client_that_stops_reading_bounds_the_upstream_read_at_the_relays_buffer() {
    let pulled = Arc::new(AtomicUsize::new(0));
    let counted = Arc::clone(&pulled);
    // Cap the ready stream so an unbounded relay fails the count instead of spinning.
    let upstream = stream::repeat_with(move || {
        counted.fetch_add(1, Ordering::SeqCst);
        Ok::<_, reqwest::Error>(Bytes::from_static(b"data: x\n\n"))
    })
    .take(4 * SSE_CHANNEL_BUFFER)
    .chain(stream::pending());
    let mut body = relay_of(upstream, ChunkMode::Plain).into_body();

    tokio::time::sleep(Duration::from_millis(100)).await;
    let unread = pulled.load(Ordering::SeqCst);
    assert!(
        (SSE_CHANNEL_BUFFER..=SSE_CHANNEL_BUFFER + 1).contains(&unread),
        "the relay pulled {unread} chunks for a client that read none"
    );

    body.frame()
        .await
        .expect("a frame")
        .expect("a relayed frame");
    tokio::time::sleep(Duration::from_millis(100)).await;
    let after_one = pulled.load(Ordering::SeqCst);
    assert!(
        (unread + 1..=unread + 2).contains(&after_one),
        "the relay pulled {after_one} chunks after one frame was read, {unread} before"
    );
}

fn rechunking() -> ChunkMode {
    let policy = Wire::Minimax
        .rechunk_policy()
        .expect("MiniMax's streams are re-sliced");
    ChunkMode::Rechunk(Box::new(SseRechunker::new(policy)))
}

fn delta(text: &str) -> Bytes {
    Bytes::from(format!(
        "data: {{\"id\":\"x\",\"object\":\"chat.completion.chunk\",\"choices\":[{{\"index\":0,\"delta\":{{\"content\":{}}}}}]}}\n\n",
        serde_json::to_string(text).unwrap()
    ))
}

async fn frames_of(mut body: Body) -> Vec<Bytes> {
    let mut frames = Vec::new();
    while let Some(frame) = body.frame().await {
        if let Ok(data) = frame.expect("a relayed frame").into_data() {
            frames.push(data);
        }
    }
    frames
}

fn events_of(frames: &[Bytes]) -> Vec<String> {
    let text = String::from_utf8(frames.concat()).expect("UTF-8 SSE");
    let (events, rest) = text.rsplit_once("\n\n").unwrap_or(("", text.as_str()));
    assert!(rest.is_empty(), "an unterminated event: {rest:?}");
    events
        .split("\n\n")
        .filter(|event| !event.is_empty())
        .map(str::to_owned)
        .collect()
}

fn contents(events: &[String]) -> Vec<String> {
    events
        .iter()
        .filter_map(|event| event.strip_prefix("data: "))
        .filter_map(|data| serde_json::from_str::<serde_json::Value>(data).ok())
        .filter_map(|json| {
            json["choices"][0]["delta"]["content"]
                .as_str()
                .map(str::to_owned)
        })
        .collect()
}

/// Bypass environment proxies so the connection refusal comes from the loopback socket.
async fn upstream_error() -> reqwest::Error {
    let refused = RefusedAddress::reserve();
    http_client_builder()
        .no_proxy()
        .build()
        .unwrap()
        .get(format!("http://{}/v1/chat/completions", refused.addr()))
        .send()
        .await
        .unwrap_err()
}

#[tokio::test]
async fn the_held_text_of_a_re_sliced_stream_leaves_at_a_clean_upstream_end() {
    let upstream =
        stream::iter(["Hel", "lo, ", "world"].map(|text| Ok::<_, reqwest::Error>(delta(text))));
    let events = events_of(&frames_of(relay_of(upstream, rechunking()).into_body()).await);
    assert_eq!(contents(&events).concat(), "Hello, world", "{events:?}");
}

#[tokio::test]
async fn the_held_text_of_a_re_sliced_stream_leaves_before_a_cuts_error_event() {
    let error = upstream_error().await;
    let upstream = stream::iter(vec![Ok(delta("Hel")), Ok(delta("lo")), Err(error)]);
    let events = events_of(&frames_of(relay_of(upstream, rechunking()).into_body()).await);
    assert_eq!(contents(&events), ["Hello"], "{events:?}");
    let [.., error_event, done] = events.as_slice() else {
        panic!("{events:?}");
    };
    let error: serde_json::Value =
        serde_json::from_str(error_event.strip_prefix("data: ").unwrap())
            .expect("the error event is JSON");
    assert_eq!(error["error"]["type"], "stream_error", "{error_event}");
    assert!(
        error["error"]["message"]
            .as_str()
            .is_some_and(|message| message.starts_with("Stream error: ")),
        "{error_event}"
    );
    assert_eq!(done, "data: [DONE]");
}

fn worker_with(breaker: CircuitBreakerConfig) -> Arc<dyn Worker> {
    Arc::new(
        BasicWorkerBuilder::new("http://127.0.0.1:1")
            .circuit_breaker_config(breaker)
            .build(),
    )
}

fn worker_opening_at_two() -> Arc<dyn Worker> {
    worker_with(CircuitBreakerConfig {
        failure_threshold: 2,
        ..Default::default()
    })
}

fn a_running_stream(
    worker: &Arc<dyn Worker>,
) -> (mpsc::Sender<Result<Bytes, reqwest::Error>>, Response) {
    let (worker_side, upstream) = mpsc::channel(1);
    let response = relay_from(worker, ReceiverStream::new(upstream));
    (worker_side, response)
}

fn relay_from<S>(worker: &Arc<dyn Worker>, upstream: S) -> Response
where
    S: Stream<Item = Result<Bytes, reqwest::Error>> + Send + 'static,
{
    relay_streaming_body(
        upstream,
        Relay {
            status: StatusCode::OK,
            upstream_sse: true,
            source: RelaySource::new("m", "/v1/chat/completions", Arc::clone(worker)),
            guard: WorkerLoadGuard::with_key(Arc::clone(worker), None),
            end: RequestEnd::default(),
            headers: HeaderMap::new(),
            mode: ChunkMode::Plain,
            usage: None,
        },
    )
}

async fn a_cut_stream(worker: &Arc<dyn Worker>) {
    let error = upstream_error().await;
    let upstream = stream::iter(vec![Ok(delta("Hel")), Err(error)]);
    let events = events_of(&frames_of(relay_from(worker, upstream).into_body()).await);
    assert_eq!(
        events.last().map(String::as_str),
        Some("data: [DONE]"),
        "{events:?}"
    );
}

#[tokio::test]
async fn a_worker_that_cuts_every_stream_behind_a_good_head_opens_its_breaker() {
    let worker = worker_opening_at_two();
    a_cut_stream(&worker).await;
    a_cut_stream(&worker).await;
    assert_eq!(worker.circuit_breaker_state(), CircuitState::Open);
}

/// After a good head, a breaker closed at both ends counts a clean end or client departure
/// as one success at relay end. Counting the head would reset the streak before a worker cut.
#[tokio::test]
async fn a_clean_stream_between_two_cut_ones_starts_the_failure_streak_anew() {
    let worker = worker_opening_at_two();
    a_cut_stream(&worker).await;
    let upstream = stream::iter([Ok::<_, reqwest::Error>(delta("Hello"))]);
    let events = events_of(&frames_of(relay_from(&worker, upstream).into_body()).await);
    assert_eq!(contents(&events), ["Hello"], "{events:?}");
    a_cut_stream(&worker).await;
    assert_eq!(worker.circuit_breaker_state(), CircuitState::Closed);
}

#[tokio::test]
async fn a_stream_its_client_leaves_between_two_cut_ones_starts_the_failure_streak_anew() {
    let worker = worker_opening_at_two();
    a_cut_stream(&worker).await;
    let (worker_side, response) = a_running_stream(&worker);
    drop(response);
    worker_side.closed().await;
    a_cut_stream(&worker).await;
    assert_eq!(worker.circuit_breaker_state(), CircuitState::Closed);
}

/// After the timeout, the relay's state read can start the half-open trial just as
/// selection can. Leave the state unread until the good head arrives.
#[tokio::test]
async fn a_good_head_on_an_open_breaker_past_its_timeout_starts_its_trial_with_a_success() {
    let worker = worker_with(CircuitBreakerConfig {
        failure_threshold: 1,
        success_threshold: 1,
        timeout_duration: Duration::ZERO,
        ..Default::default()
    });
    worker.record_circuit_breaker_outcome(false);
    let upstream = stream::iter([Ok::<_, reqwest::Error>(delta("Hello"))]);
    let response = relay_from(&worker, upstream);
    assert_eq!(worker.circuit_breaker_state(), CircuitState::Closed);
    let events = events_of(&frames_of(response.into_body()).await);
    assert_eq!(contents(&events), ["Hello"], "{events:?}");
    assert_eq!(worker.circuit_breaker_state(), CircuitState::Closed);
}

#[tokio::test]
async fn a_good_head_on_an_open_breaker_past_its_timeout_counts_toward_the_trials_close() {
    let worker = worker_with(CircuitBreakerConfig {
        failure_threshold: 1,
        success_threshold: 2,
        timeout_duration: Duration::ZERO,
        ..Default::default()
    });
    worker.record_circuit_breaker_outcome(false);
    let _first = a_running_stream(&worker);
    assert_eq!(worker.circuit_breaker_state(), CircuitState::HalfOpen);
    let _second = a_running_stream(&worker);
    assert_eq!(worker.circuit_breaker_state(), CircuitState::Closed);
}

#[tokio::test]
async fn a_running_streams_head_leaves_a_failure_streak_unbroken() {
    let worker = worker_opening_at_two();
    worker.record_outcome(503);
    let _running = a_running_stream(&worker);
    worker.record_outcome(503);
    assert_eq!(worker.circuit_breaker_state(), CircuitState::Open);
}

#[tokio::test]
async fn a_streams_success_lands_at_its_end_between_two_failed_requests() {
    let worker = worker_opening_at_two();
    let (worker_side, response) = a_running_stream(&worker);
    worker.record_outcome(503);
    drop(worker_side);
    let _frames = frames_of(response.into_body()).await;
    worker.record_outcome(503);
    assert_eq!(worker.circuit_breaker_state(), CircuitState::Closed);
}

#[tokio::test]
async fn a_streams_end_on_a_breaker_that_tripped_meanwhile_is_no_trial_success() {
    let worker = worker_with(CircuitBreakerConfig {
        failure_threshold: 2,
        success_threshold: 1,
        timeout_duration: Duration::ZERO,
        ..Default::default()
    });
    let (worker_side, response) = a_running_stream(&worker);
    worker.record_outcome(503);
    worker.record_outcome(503);
    // This read starts the trial, so a success at the stream's end would close it.
    assert_eq!(worker.circuit_breaker_state(), CircuitState::HalfOpen);
    drop(worker_side);
    let _frames = frames_of(response.into_body()).await;
    assert_eq!(worker.circuit_breaker_state(), CircuitState::HalfOpen);
}

#[tokio::test(start_paused = true)]
async fn the_idle_flush_of_a_re_sliced_stream_waits_for_silence_since_the_last_chunk() {
    let FlushTiming::Idle(idle_flush) = Wire::Minimax
        .rechunk_policy()
        .expect("MiniMax's streams are re-sliced")
        .flush
    else {
        panic!("MiniMax's held text leaves on silence");
    };
    let (tx, rx) = mpsc::channel::<Result<Bytes, reqwest::Error>>(4);
    let mut body = relay_of(ReceiverStream::new(rx), rechunking()).into_body();
    tx.send(Ok(delta("abc"))).await.unwrap();
    tokio::time::sleep(idle_flush * 4 / 5).await;
    tx.send(Ok(delta("def"))).await.unwrap();

    let early = tokio::time::timeout(idle_flush - Duration::from_millis(10), body.frame()).await;
    assert!(
        early.is_err(),
        "a flush before the window since the last chunk had passed: {early:?}"
    );
    let frame = tokio::time::timeout(Duration::from_millis(20), body.frame())
        .await
        .expect("the idle flush")
        .expect("a frame")
        .expect("a relayed frame");
    let events = events_of(&[frame.into_data().expect("a data frame")]);
    assert_eq!(contents(&events), ["abcdef"], "{events:?}");
    drop(tx);
}

#[tokio::test(start_paused = true)]
async fn the_deadline_of_a_re_sliced_streams_held_text_counts_from_when_it_was_held() {
    let after = Duration::from_millis(200);
    let policy = RechunkPolicy {
        flush: FlushTiming::Deadline {
            after,
            tiny_after: Duration::from_millis(600),
        },
        ..Wire::Minimax
            .rechunk_policy()
            .expect("MiniMax's streams are re-sliced")
    };
    let mode = ChunkMode::Rechunk(Box::new(SseRechunker::new(policy)));
    let (tx, rx) = mpsc::channel::<Result<Bytes, reqwest::Error>>(4);
    let mut body = relay_of(ReceiverStream::new(rx), mode).into_body();
    let start = tokio::time::Instant::now();
    tx.send(Ok(delta("abc"))).await.unwrap();
    tokio::time::sleep(after * 4 / 5).await;
    tx.send(Ok(delta("def"))).await.unwrap();

    let frame = body
        .frame()
        .await
        .expect("a frame")
        .expect("a relayed frame");
    assert_eq!(start.elapsed(), after);
    let events = events_of(&[frame.into_data().expect("a data frame")]);
    assert_eq!(contents(&events), ["abcdef"], "{events:?}");
    drop(tx);
}

#[tokio::test]
async fn a_sized_sse_bodys_content_length_leaves_with_the_relay_and_another_bodys_stays() {
    for (upstream_sse, kept) in [(true, false), (false, true)] {
        let worker: Arc<dyn Worker> =
            Arc::new(BasicWorkerBuilder::new("http://127.0.0.1:1").build());
        let mut headers = HeaderMap::new();
        headers.insert(CONTENT_LENGTH, "9".parse().unwrap());
        let upstream = stream::iter(vec![Ok::<_, reqwest::Error>(Bytes::from_static(
            b"data: x\n\n",
        ))]);
        let response = relay_streaming_body(
            upstream,
            Relay {
                status: StatusCode::OK,
                upstream_sse,
                source: RelaySource::new("m", "/v1/chat/completions", Arc::clone(&worker)),
                guard: WorkerLoadGuard::with_key(worker, None),
                end: RequestEnd::default(),
                headers,
                mode: ChunkMode::Plain,
                usage: None,
            },
        );
        assert_eq!(
            response.headers().contains_key(CONTENT_LENGTH),
            kept,
            "upstream_sse {upstream_sse}: the upstream's Content-Length"
        );
    }
}

const USAGE_STREAM: [&[u8]; 3] = [
    b"data: {\"choices\":[{\"delta\":{\"content\":\"a\"}}]}\n\n",
    b"data: {\"choices\":[],\"usage\":{\"prompt_tokens\":7,\"completion_tokens\":9}}\n\n",
    b"data: [DONE]\n\n",
];

const HIT_STREAM: [&[u8]; 3] = [
    USAGE_STREAM[0],
    b"data: {\"choices\":[],\"usage\":{\"prompt_tokens\":7,\"completion_tokens\":9,\"prompt_tokens_details\":{\"cached_tokens\":4}}}\n\n",
    USAGE_STREAM[2],
];

fn upstream_of(
    chunks: &[&'static [u8]],
) -> impl Stream<Item = Result<Bytes, reqwest::Error>> + Send + 'static {
    let chunks: Vec<_> = chunks
        .iter()
        .map(|chunk| Ok(Bytes::from_static(chunk)))
        .collect();
    stream::iter(chunks)
}

fn policies_of(limited: bool) -> PolicyRegistry {
    if !limited {
        return placing("round_robin");
    }
    let policies = engine_registry();
    limiting_tokens_on(&policies);
    policies
}

fn heard_relay<S>(
    upstream: S,
    route: &'static str,
    mode: ChunkMode,
    target: Option<TenantUsageTarget>,
    limited: bool,
) -> (Heard, Response)
where
    S: Stream<Item = Result<Bytes, reqwest::Error>> + Send + 'static,
{
    relay_heard(upstream, route, mode, target, limited, false)
}

fn relay_heard<S>(
    upstream: S,
    route: &'static str,
    mode: ChunkMode,
    target: Option<TenantUsageTarget>,
    limited: bool,
    asked: bool,
) -> (Heard, Response)
where
    S: Stream<Item = Result<Bytes, reqwest::Error>> + Send + 'static,
{
    let (heard, guard, end) = heard_request();
    let policies = policies_of(limited);
    let (callers, cached) = (policies.callers(), CachedPart::Stated);
    let usage = StreamUsageObserver::for_stream(target, route, &end, callers, cached, asked);
    let worker: Arc<dyn Worker> = Arc::new(BasicWorkerBuilder::new("http://127.0.0.1:1").build());
    let response = relay_streaming_body(
        upstream,
        Relay {
            status: StatusCode::OK,
            upstream_sse: true,
            source: RelaySource::new("m", route, worker),
            guard,
            end,
            headers: HeaderMap::new(),
            mode,
            usage,
        },
    );
    (heard, response)
}

async fn end_heard(heard: &Heard) -> String {
    let third = async {
        loop {
            if let Some(word) = heard.lock().expect("the stage heard").get(2) {
                return word.clone();
            }
            tokio::task::yield_now().await;
        }
    };
    tokio::time::timeout(Duration::from_secs(5), third)
        .await
        .unwrap_or_default()
}

fn rendered_by<F: Future<Output = ()>>(run: F) -> String {
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    render_with_recorder(|| runtime.block_on(run))
}

fn assert_has_line(rendered: &str, expected: &str) {
    assert!(
        rendered.lines().any(|line| line == expected),
        "missing `{expected}` in:\n{rendered}"
    );
}

#[tokio::test]
async fn a_stream_states_its_tokens_ahead_of_its_good_ends_report() {
    let no_usage: [&'static [u8]; 2] = [USAGE_STREAM[0], USAGE_STREAM[2]];
    let stated = "completed Ok 200 in 7 out 9";
    let hit = "completed Ok 200 in 7 out 9 cached 4";
    let cases: [(&'static str, &[&'static [u8]], bool, &str); 8] = [
        ("/v1/chat/completions", &USAGE_STREAM, true, stated),
        ("/v1/completions", &USAGE_STREAM, true, stated),
        ("/v1/chat/completions", &HIT_STREAM, true, hit),
        ("/v1/completions", &HIT_STREAM, true, hit),
        ("/v1/chat/completions", &no_usage, true, "completed Ok 200"),
        ("/generate", &USAGE_STREAM, true, "completed Ok 200"),
        (
            "/v1/chat/completions",
            &USAGE_STREAM,
            false,
            "completed Ok 200",
        ),
        (
            "/v1/chat/completions",
            &HIT_STREAM,
            false,
            "completed Ok 200",
        ),
    ];
    for (route, chunks, limited, word) in cases {
        let (heard, response) =
            heard_relay(upstream_of(chunks), route, ChunkMode::Plain, None, limited);
        let frames = frames_of(response.into_body()).await;
        assert_eq!(
            frames.len(),
            chunks.len(),
            "{route} limited={limited}: each frame as it came"
        );
        assert_eq!(end_heard(&heard).await, word, "{route} limited={limited}");
    }
}

#[tokio::test]
async fn a_hooks_last_chunk_states_the_tokens_read_ahead_of_it() {
    let hook = Box::new(|bytes: Bytes| ChunkStep {
        last: bytes.as_ref() == b"data: [DONE]\n\n",
        rest: Vec::new(),
        bytes,
    });
    let upstream = upstream_of(&USAGE_STREAM).chain(stream::pending());
    let (heard, response) = heard_relay(
        upstream,
        "/v1/chat/completions",
        ChunkMode::Hook(hook),
        None,
        true,
    );
    drop(frames_of(response.into_body()).await);
    assert_eq!(end_heard(&heard).await, "completed Ok 200 in 7 out 9");
}

#[tokio::test]
async fn a_cut_stream_states_no_tokens() {
    let chunks = vec![
        Ok(Bytes::from_static(USAGE_STREAM[0])),
        Ok(Bytes::from_static(USAGE_STREAM[1])),
        Err(upstream_error().await),
    ];
    let (heard, response) = heard_relay(
        stream::iter(chunks),
        "/v1/chat/completions",
        ChunkMode::Plain,
        None,
        true,
    );
    drop(frames_of(response.into_body()).await);
    let word = end_heard(&heard).await;
    assert!(
        word.starts_with("completed ") && !word.contains(" in "),
        "a cut stream's end: {word}"
    );
}

#[test]
fn a_classic_streams_tenant_reading_is_recorded_as_before() {
    let rendered = rendered_by(async {
        for (tenant, cut) in [("team-clean", false), ("team-cut", true)] {
            let mut chunks: Vec<Result<Bytes, reqwest::Error>> = USAGE_STREAM[..2]
                .iter()
                .map(|chunk| Ok(Bytes::from_static(chunk)))
                .collect();
            if cut {
                chunks.push(Err(upstream_error().await));
            }
            let route = "/v1/chat/completions";
            let target = TenantUsageTarget::new(Arc::from(tenant), "m", route, "chat");
            let end = RequestEnd::default();
            let policies = policies_of(true);
            let (callers, cached) = (policies.callers(), CachedPart::Stated);
            let usage =
                StreamUsageObserver::for_readers(Some(target), route, &end, callers, cached);
            let worker: Arc<dyn Worker> =
                Arc::new(BasicWorkerBuilder::new("http://127.0.0.1:1").build());
            let response = relay_streaming_body(
                stream::iter(chunks),
                Relay {
                    status: StatusCode::OK,
                    upstream_sse: true,
                    source: RelaySource::new("m", route, Arc::clone(&worker)),
                    guard: WorkerLoadGuard::with_key(worker, None),
                    end,
                    headers: HeaderMap::new(),
                    mode: ChunkMode::Plain,
                    usage,
                },
            );
            drop(frames_of(response.into_body()).await);
        }
    });

    for expected in [
        "smg_tenant_tokens_total{tenant=\"team-clean\",model=\"m\",endpoint=\"chat\",token_type=\"input\"} 7",
        "smg_tenant_tokens_total{tenant=\"team-clean\",model=\"m\",endpoint=\"chat\",token_type=\"output\"} 9",
        "smg_tenant_token_usage_outcomes_total{tenant=\"team-clean\",model=\"m\",endpoint=\"chat\",outcome=\"reported\"} 1",
        "smg_tenant_token_usage_outcomes_total{tenant=\"team-cut\",model=\"m\",endpoint=\"chat\",outcome=\"interrupted\"} 1",
    ] {
        assert_has_line(&rendered, expected);
    }
    assert!(
        !rendered.contains("tenant=\"team-cut\",model=\"m\",endpoint=\"chat\",token_type="),
        "a cut stream mints no tokens:\n{rendered}"
    );
    let router_errors: Vec<&str> = rendered
        .lines()
        .filter(|line| line.starts_with("smg_router_request_errors_total{"))
        .collect();
    assert_eq!(
        router_errors.len(),
        1,
        "unwatched cut stream must record its router error directly:\n{rendered}"
    );
    assert!(
        router_errors[0].contains(r#"error_type="backend_error""#),
        "{router_errors:?}"
    );
    assert!(
        router_errors[0].contains(r#"reason="transport_disconnect""#),
        "{router_errors:?}"
    );
    assert!(router_errors[0].ends_with(" 1"), "{router_errors:?}");
}

#[test]
fn one_scan_of_a_stream_feeds_its_tenant_and_its_end() {
    let mut word = String::new();
    let rendered = rendered_by(async {
        let target =
            TenantUsageTarget::new(Arc::from("team-a"), "m", "/v1/chat/completions", "chat");
        let (heard, response) = heard_relay(
            upstream_of(&USAGE_STREAM),
            "/v1/chat/completions",
            ChunkMode::Plain,
            Some(target),
            true,
        );
        drop(frames_of(response.into_body()).await);
        word = end_heard(&heard).await;
    });

    assert_eq!(word, "completed Ok 200 in 7 out 9");
    for expected in [
        "smg_tenant_tokens_total{tenant=\"team-a\",model=\"m\",endpoint=\"chat\",token_type=\"input\"} 7",
        "smg_tenant_tokens_total{tenant=\"team-a\",model=\"m\",endpoint=\"chat\",token_type=\"output\"} 9",
        "smg_tenant_token_usage_outcomes_total{tenant=\"team-a\",model=\"m\",endpoint=\"chat\",outcome=\"reported\"} 1",
    ] {
        assert_has_line(&rendered, expected);
    }
}

fn telling_hook(seen: &Arc<std::sync::Mutex<Vec<Bytes>>>) -> ChunkMode {
    let seen = Arc::clone(seen);
    ChunkMode::Hook(Box::new(move |bytes: Bytes| {
        seen.lock().expect("the hook's chunks").push(bytes.clone());
        ChunkStep {
            last: bytes.as_ref() == b"data: [DONE]\n\n",
            rest: Vec::new(),
            bytes,
        }
    }))
}

#[test]
fn an_asked_usage_frame_is_kept_from_the_client_and_read_for_its_readers() {
    let route = "/v1/chat/completions";
    let wanted = [
        Bytes::from_static(USAGE_STREAM[0]),
        Bytes::from_static(USAGE_STREAM[2]),
    ];
    let rendered = rendered_by(async {
        let target = TenantUsageTarget::new(Arc::from("team-asked"), "m", route, "chat");
        let plain = upstream_of(&USAGE_STREAM);
        let (heard, response) =
            relay_heard(plain, route, ChunkMode::Plain, Some(target), true, true);
        assert_eq!(frames_of(response.into_body()).await, wanted);
        assert_eq!(end_heard(&heard).await, "completed Ok 200 in 7 out 9");

        let seen = Arc::new(std::sync::Mutex::new(Vec::new()));
        let hooked = upstream_of(&USAGE_STREAM).chain(stream::pending());
        let (heard, response) = relay_heard(hooked, route, telling_hook(&seen), None, true, true);
        assert_eq!(frames_of(response.into_body()).await, wanted);
        assert_eq!(*seen.lock().expect("the hook's chunks"), wanted);
        assert_eq!(end_heard(&heard).await, "completed Ok 200 in 7 out 9");
    });
    for expected in [
        "smg_tenant_tokens_total{tenant=\"team-asked\",model=\"m\",endpoint=\"chat\",token_type=\"input\"} 7",
        "smg_tenant_tokens_total{tenant=\"team-asked\",model=\"m\",endpoint=\"chat\",token_type=\"output\"} 9",
        "smg_tenant_token_usage_outcomes_total{tenant=\"team-asked\",model=\"m\",endpoint=\"chat\",outcome=\"reported\"} 1",
    ] {
        assert_has_line(&rendered, expected);
    }
}

#[tokio::test]
async fn an_asked_usage_frame_is_kept_from_a_re_sliced_stream() {
    let chunks = vec![
        Ok(delta("a")),
        Ok(Bytes::from_static(USAGE_STREAM[1])),
        Ok(Bytes::from_static(USAGE_STREAM[2])),
    ];
    let route = "/v1/chat/completions";
    let (heard, response) =
        relay_heard(stream::iter(chunks), route, rechunking(), None, true, true);
    let events = events_of(&frames_of(response.into_body()).await);
    assert_eq!(contents(&events).concat(), "a");
    assert!(
        events.iter().all(|event| !event.contains("usage")),
        "{events:?}"
    );
    assert_eq!(events.last().map(String::as_str), Some("data: [DONE]"));
    assert_eq!(end_heard(&heard).await, "completed Ok 200 in 7 out 9");
}

#[tokio::test]
async fn an_event_an_asked_stream_left_open_goes_on_at_its_end() {
    let route = "/v1/chat/completions";
    let first = Bytes::from_static(USAGE_STREAM[0]);
    let open: &'static [u8] = b"data: [DONE]\n";
    let clean = upstream_of(&[USAGE_STREAM[0], open]);
    let (_heard, response) = relay_heard(clean, route, ChunkMode::Plain, None, true, true);
    assert_eq!(
        frames_of(response.into_body()).await,
        [first.clone(), Bytes::from_static(open)]
    );

    let part: &'static [u8] = b"data: {\"cho";
    let cut = vec![
        Ok(first.clone()),
        Ok(Bytes::from_static(part)),
        Err(upstream_error().await),
    ];
    let (_heard, response) =
        relay_heard(stream::iter(cut), route, ChunkMode::Plain, None, true, true);
    let frames = frames_of(response.into_body()).await;
    let [whole, tail, error_event] = frames.as_slice() else {
        panic!("{frames:?}");
    };
    assert_eq!((whole, tail), (&first, &Bytes::from_static(part)));
    assert!(
        error_event.starts_with(b"\n\ndata: {\"error\":"),
        "{error_event:?}"
    );
}

#[derive(Clone, Copy, PartialEq)]
enum Ends {
    Well,
    Cut,
    HookLast,
    ClientLeaves,
}

/// Of the first token, of the time per token and of the whole time.
type Counts = [Option<u64>; 3];
type Case<'a> = (StatusCode, &'a [&'static [u8]], Ends, Counts);

fn times_recorded(status: StatusCode, chunks: &[&'static [u8]], ends: Ends) -> Counts {
    let route = "/v1/chat/completions";
    let rendered = rendered_by(async {
        let mut sent: Vec<Result<Bytes, reqwest::Error>> = chunks
            .iter()
            .map(|chunk| Ok(Bytes::from_static(chunk)))
            .collect();
        if ends == Ends::Cut {
            sent.push(Err(upstream_error().await));
        }
        let never = stream::pending().take(usize::from(ends != Ends::Well && ends != Ends::Cut));
        let mode = if ends == Ends::HookLast {
            ChunkMode::Hook(Box::new(|bytes: Bytes| ChunkStep {
                last: bytes.as_ref() == b"data: [DONE]\n\n",
                rest: Vec::new(),
                bytes,
            }))
        } else {
            ChunkMode::Plain
        };
        let target = TenantUsageTarget::new(Arc::from("team"), "m", route, "chat");
        let worker: Arc<dyn Worker> =
            Arc::new(BasicWorkerBuilder::new("http://127.0.0.1:1").build());
        let (gone, relay_ended) = oneshot::channel::<()>();
        let upstream = stream::iter(sent).chain(never).map(move |chunk| {
            let _held_by_the_relay = &gone;
            chunk
        });
        let mut source = RelaySource::new("m", route, Arc::clone(&worker));
        source.times = AnswerTimes::sent_now(route, false);
        let response = relay_streaming_body(
            upstream,
            Relay {
                status,
                upstream_sse: true,
                source,
                guard: WorkerLoadGuard::with_key(worker, None),
                end: RequestEnd::default(),
                headers: HeaderMap::new(),
                mode,
                usage: Some(StreamUsageObserver::new(target)),
            },
        );
        let mut body = response.into_body();
        if ends == Ends::ClientLeaves {
            body.frame().await.expect("a frame").expect("the text");
            drop(body);
        } else {
            drop(frames_of(body).await);
        }
        drop(relay_ended.await);
    });
    assert!(!rendered.contains("smg_router_tokens_total"), "{rendered}");
    let labels = r#"{router_type="http",backend_type="regular",model="m",endpoint="chat"} "#;
    ["ttft", "tpot", "generation_duration"].map(|series| {
        let line = format!("smg_router_{series}_seconds_count{labels}");
        let count = rendered.lines().find_map(|read| read.strip_prefix(&line))?;
        Some(count.parse().expect("a count"))
    })
}

#[test]
fn an_answer_that_ended_well_has_its_times_recorded_and_no_other() {
    const ROLE: &[u8] = b"data: {\"choices\":[{\"delta\":{\"role\":\"assistant\"}}]}\n\n";
    const ERROR: &[u8] = b"data: {\"error\":{\"message\":\"out of memory\"}}\n\n";
    const TOO_MANY: &[u8] = b"data: {\"choices\":[],\"usage\":{\"prompt_tokens\":7,\
        \"completion_tokens\":4294967297}}\n\n";
    let [text, usage, done] = USAGE_STREAM;
    let (one, none) = (Some(1), None);
    let ok = StatusCode::OK;
    let cases: [Case<'_>; 9] = [
        (ok, &[ROLE, text, usage, done], Ends::Well, [one, one, one]),
        (ok, &[ROLE, text, done], Ends::Well, [one, none, one]),
        (
            ok,
            &[ROLE, text, TOO_MANY, done],
            Ends::Well,
            [one, none, one],
        ),
        (ok, &[ROLE, usage, done], Ends::Well, [none, none, one]),
        (ok, &[text, usage, done], Ends::HookLast, [one, one, one]),
        (ok, &[text, usage], Ends::Cut, [none; 3]),
        (ok, &[text], Ends::ClientLeaves, [none; 3]),
        (ok, &[ROLE, ERROR, done], Ends::Well, [none; 3]),
        (
            StatusCode::BAD_REQUEST,
            &[text, done],
            Ends::Well,
            [none; 3],
        ),
    ];
    for (at, (status, chunks, ends, expected)) in cases.into_iter().enumerate() {
        assert_eq!(times_recorded(status, chunks, ends), expected, "case {at}");
    }
}

#[test]
fn evicted_stream_relay_drops_without_charging_breaker_or_errors_or_interrupted_usage() {
    use smg_grand_central::document::PolicySpec;

    use crate::{
        observability::metrics::{metrics_labels, Metrics},
        routers::common::{
            placement::{
                self,
                hold::{engine_under, until},
                PlacementInputs,
            },
            snapshot::{RoutingPool, WorkerRegistry},
        },
    };

    let spec: PolicySpec = serde_json::from_value(serde_json::json!({
        "apiVersion": "smg.policy/v1",
        "generation": 1,
        "tenants": { "*": { "max_priority": 100 } },
        "profiles": { "p": { "filter": ["healthy"], "pick": "round-robin" } },
        "admissions": {
            "gate": {
                "load_limits": {
                    "single": [{ "limit": 1, "metrics": [{ "name": "sent.requests" }] }]
                },
                "scheduler": {
                    "retry_after_s": { "min": 1, "max": 1 },
                    "queues": [
                        { "priority": 0, "size": 4, "timeout_ms": 30_000, "preemptible": "before_first_byte" },
                        { "size": 4, "timeout_ms": 30_000, "can_preempt": true }
                    ]
                }
            }
        },
        "bindings": [{ "match": { "model": "*" }, "profile": "p", "admission": "gate" }]
    }))
    .expect("valid preemption spec");

    let rendered = rendered_by(async move {
        use openai_protocol::model_card::ModelCard;
        use smg_worker::test_support::no_health_check;

        let registry = Arc::new(WorkerRegistry::new());
        let worker: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("http://127.0.0.1:9")
                .health_config(no_health_check())
                .models(vec![ModelCard::new("m")])
                .build(),
        );
        registry.register(Arc::clone(&worker)).expect("register");
        let relay_worker: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new("http://127.0.0.1:10")
                .health_config(no_health_check())
                .models(vec![ModelCard::new("m")])
                .circuit_breaker_config(CircuitBreakerConfig {
                    failure_threshold: 2,
                    ..CircuitBreakerConfig::DEFAULT
                })
                .build(),
        );
        relay_worker.record_circuit_breaker_outcome(false);
        assert_eq!(relay_worker.circuit_breaker_state(), CircuitState::Closed);

        let policies = engine_registry();
        policies.set_engine(engine_under(&registry, &spec));
        tokio::task::yield_now().await;

        let route = "/v1/chat/completions";
        let (tx, rx) = mpsc::channel::<Result<Bytes, reqwest::Error>>(4);
        let relay_worker_inner = Arc::clone(&relay_worker);
        let policies_inner = policies.clone();
        let registry_inner = Arc::clone(&registry);

        let _ = placement::watched(&policies, async move {
            Metrics::record_router_request(
                metrics_labels::ROUTER_HTTP,
                metrics_labels::BACKEND_REGULAR,
                metrics_labels::CONNECTION_HTTP,
                "m",
                "chat",
                "true",
            );
            let hold = placement::RequestHold::default();
            let inputs = PlacementInputs {
                hold: Some(&hold),
                ..PlacementInputs::default()
            };
            let placed = placement::select_single(
                &registry_inner,
                &policies_inner,
                "m",
                RoutingPool::HttpRegular,
                None,
                inputs,
                || placement::Stated::nothing().of_caller(0, 0),
            )
            .expect("victim placed");
            let wait = placement::take_preemptible();
            let guard = placed.guard_keeping_end(None);
            let end = RequestEnd::of(&guard);
            let target = TenantUsageTarget::new(Arc::from("team-evict"), "m", route, "chat");
            let usage = StreamUsageObserver::for_readers(
                Some(target),
                route,
                &end,
                policies_inner.callers(),
                CachedPart::Stated,
            );
            let response = relay_streaming_body(
                ReceiverStream::new(rx),
                Relay {
                    status: StatusCode::OK,
                    upstream_sse: true,
                    source: RelaySource::new("m", route, Arc::clone(&relay_worker_inner)),
                    guard,
                    end,
                    headers: HeaderMap::new(),
                    mode: ChunkMode::Plain,
                    usage,
                },
            );
            let high_hold = placement::RequestHold::default();
            let high_inputs = PlacementInputs {
                hold: Some(&high_hold),
                ..PlacementInputs::default()
            };
            let _ = placement::select_single(
                &registry_inner,
                &policies_inner,
                "m",
                RoutingPool::HttpRegular,
                None,
                high_inputs,
                || placement::Stated::nothing().of_caller(0, 100),
            );
            let _high_turn = placement::turn(high_hold, &policies_inner);
            let work = std::pin::pin!(async move { Ok(Some(response)) });
            let turning = placement::watch_attempt(
                &policies_inner,
                "m",
                RoutingPool::HttpRegular,
                wait,
                work,
            )
            .await
            .expect_err("evicted before first byte");
            drop((turning, placed));
            Response::new(Body::empty())
        })
        .await;

        let _ = tx.send(Err(upstream_error().await)).await;
        drop(tx);
        until("relay task exits after eviction", || {
            Arc::strong_count(&relay_worker) == 1
        })
        .await;
        assert_eq!(relay_worker.circuit_breaker_state(), CircuitState::Closed);
        relay_worker.record_circuit_breaker_outcome(false);
        assert_eq!(
            relay_worker.circuit_breaker_state(),
            CircuitState::Open,
            "evicted relay must neither trip the breaker nor reset an existing failure streak"
        );
    });

    assert!(
        !rendered.contains("smg_worker_errors_total{"),
        "evicted stream relay must not charge worker errors:\n{rendered}"
    );
    assert!(
        !rendered.contains(r#"outcome="interrupted""#),
        "evicted stream relay must not record interrupted tenant usage:\n{rendered}"
    );
}

#[test]
fn relay_finishing_before_watcher_polls_discards_usage_on_eviction_and_publishes_on_commit() {
    use std::task::{Context, Poll, Waker};

    use metrics_exporter_prometheus::PrometheusBuilder;
    use openai_protocol::model_card::ModelCard;
    use smg_grand_central::document::PolicySpec;
    use smg_worker::test_support::no_health_check;

    use crate::{
        observability::metrics::{metrics_labels, Metrics},
        routers::common::{
            placement::{
                self,
                hold::{engine_under, until},
                PlacementInputs,
            },
            snapshot::{RoutingPool, WorkerRegistry},
        },
    };

    let spec: PolicySpec = serde_json::from_value(serde_json::json!({
        "apiVersion": "smg.policy/v1",
        "generation": 1,
        "tenants": { "*": { "max_priority": 100 } },
        "profiles": { "p": { "filter": ["healthy"], "pick": "round-robin" } },
        "admissions": {
            "gate": {
                "load_limits": {
                    "single": [{ "limit": 1, "metrics": [{ "name": "sent.requests" }] }]
                },
                "scheduler": {
                    "retry_after_s": { "min": 1, "max": 1 },
                    "queues": [
                        { "priority": 0, "size": 4, "timeout_ms": 30_000, "preemptible": "before_first_byte" },
                        { "size": 4, "timeout_ms": 30_000, "can_preempt": true }
                    ]
                }
            }
        },
        "bindings": [{ "match": { "model": "*" }, "profile": "p", "admission": "gate" }]
    }))
    .expect("valid preemption spec");

    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("runtime");

    for (evict_victim, tenant) in [(true, "team-evict-first"), (false, "team-commit-first")] {
        let recorder = PrometheusBuilder::new().build_recorder();
        let handle = recorder.handle();
        ::metrics::with_local_recorder(&recorder, || {
            runtime.block_on(async {
                let registry = Arc::new(WorkerRegistry::new());
                let worker: Arc<dyn Worker> = Arc::new(
                    BasicWorkerBuilder::new("http://127.0.0.1:19")
                        .health_config(no_health_check())
                        .models(vec![ModelCard::new("m")])
                        .build(),
                );
                registry.register(Arc::clone(&worker)).expect("register");
                let relay_worker: Arc<dyn Worker> = Arc::new(
                    BasicWorkerBuilder::new("http://127.0.0.1:20")
                        .health_config(no_health_check())
                        .models(vec![ModelCard::new("m")])
                        .circuit_breaker_config(CircuitBreakerConfig {
                            failure_threshold: 2,
                            ..CircuitBreakerConfig::DEFAULT
                        })
                        .build(),
                );
                relay_worker.record_circuit_breaker_outcome(false);
                assert_eq!(relay_worker.circuit_breaker_state(), CircuitState::Closed);

                let policies = engine_registry();
                policies.set_engine(engine_under(&registry, &spec));
                tokio::task::yield_now().await;

                let route = "/v1/chat/completions";
                let (tx, rx) = mpsc::channel::<Result<Bytes, reqwest::Error>>(8);
                let (done_tx, done_rx) = oneshot::channel::<()>();
                let upstream = ReceiverStream::new(rx).chain(stream::once(async move {
                    let _ = done_tx.send(());
                    Ok(Bytes::new())
                }));
                let relay_worker_inner = Arc::clone(&relay_worker);
                let policies_inner = policies.clone();
                let registry_inner = Arc::clone(&registry);
                let handle_inner = handle.clone();

                let _ = placement::watched(&policies, async move {
                    Metrics::record_router_request(
                        metrics_labels::ROUTER_HTTP,
                        metrics_labels::BACKEND_REGULAR,
                        metrics_labels::CONNECTION_HTTP,
                        "m",
                        "chat",
                        "true",
                    );
                    let hold = placement::RequestHold::default();
                    let inputs = PlacementInputs {
                        hold: Some(&hold),
                        ..PlacementInputs::default()
                    };
                    let placed = placement::select_single(
                        &registry_inner,
                        &policies_inner,
                        "m",
                        RoutingPool::HttpRegular,
                        None,
                        inputs,
                        || placement::Stated::nothing().of_caller(0, 0),
                    )
                    .expect("victim placed");
                    let wait = placement::take_preemptible();
                    let guard = placed.guard_keeping_end(None);
                    let end = RequestEnd::of(&guard);
                    let target = TenantUsageTarget::new(Arc::from(tenant), "m", route, "chat");
                    let usage = StreamUsageObserver::for_readers(
                        Some(target),
                        route,
                        &end,
                        policies_inner.callers(),
                        CachedPart::Stated,
                    );
                    let response = relay_streaming_body(
                        upstream,
                        Relay {
                            status: StatusCode::OK,
                            upstream_sse: true,
                            source: RelaySource::new("m", route, Arc::clone(&relay_worker_inner)),
                            guard,
                            end,
                            headers: HeaderMap::new(),
                            mode: ChunkMode::Plain,
                            usage,
                        },
                    );
                    let work = std::pin::pin!(async move { Ok(Some(response)) });
                    let mut watched_attempt = std::pin::pin!(placement::watch_attempt(
                        &policies_inner,
                        "m",
                        RoutingPool::HttpRegular,
                        wait,
                        work,
                    ));
                    let mut noop = Context::from_waker(Waker::noop());
                    assert!(
                        watched_attempt.as_mut().poll(&mut noop).is_pending(),
                        "watcher must park in PendingFirstFrame before any frame arrives"
                    );

                    let _high_turn = if evict_victim {
                        let high_hold = placement::RequestHold::default();
                        let high_inputs = PlacementInputs {
                            hold: Some(&high_hold),
                            ..PlacementInputs::default()
                        };
                        let _ = placement::select_single(
                            &registry_inner,
                            &policies_inner,
                            "m",
                            RoutingPool::HttpRegular,
                            None,
                            high_inputs,
                            || placement::Stated::nothing().of_caller(0, 100),
                        );
                        placement::turn(high_hold, &policies_inner)
                    } else {
                        None
                    };

                    // Let the relay consume the entire short stream and exit before the watcher polls again.
                    for chunk in USAGE_STREAM {
                        tx.send(Ok(Bytes::from_static(chunk)))
                            .await
                            .expect("send chunk");
                    }
                    drop(tx);
                    let _ = done_rx.await;
                    for _ in 0..8 {
                        tokio::task::yield_now().await;
                    }

                    let before_poll = handle_inner.render();
                    assert!(
                        !before_poll.contains("smg_tenant_token_usage_outcomes_total{"),
                        "tenant usage must stay deferred while watcher has not polled (evict={evict_victim}):\n{before_poll}"
                    );

                    let polled = watched_attempt.as_mut().poll(&mut noop);
                    if evict_victim {
                        let Poll::Ready(Err(turning)) = polled else {
                            panic!("eviction must win when PendingFirstFrame polls after notification");
                        };
                        drop((turning, placed));
                    } else {
                        let Poll::Ready(Ok(Ok(Some(committed)))) = polled else {
                            panic!("watcher must commit when not evicted");
                        };
                        drop((committed, placed));
                    }
                    Response::new(Body::empty())
                })
                .await;

                until("relay drops worker reference", || {
                    Arc::strong_count(&relay_worker) == 1
                })
                .await;

                let page = handle.render();
                if evict_victim {
                    assert!(
                        !page.contains("smg_tenant_token_usage_outcomes_total{"),
                        "evicted relay must discard deferred tenant usage:\n{page}"
                    );
                    assert!(
                        !page.contains("smg_tenant_tokens_total{"),
                        "evicted relay must discard deferred tenant tokens:\n{page}"
                    );
                    relay_worker.record_circuit_breaker_outcome(false);
                    assert_eq!(
                        relay_worker.circuit_breaker_state(),
                        CircuitState::Open,
                        "evicted clean relay must not reset worker failure streak"
                    );
                } else {
                    assert_has_line(
                        &page,
                        "smg_tenant_tokens_total{tenant=\"team-commit-first\",model=\"m\",endpoint=\"chat\",token_type=\"input\"} 7",
                    );
                    assert_has_line(
                        &page,
                        "smg_tenant_tokens_total{tenant=\"team-commit-first\",model=\"m\",endpoint=\"chat\",token_type=\"output\"} 9",
                    );
                    assert_has_line(
                        &page,
                        "smg_tenant_token_usage_outcomes_total{tenant=\"team-commit-first\",model=\"m\",endpoint=\"chat\",outcome=\"reported\"} 1",
                    );
                }
            });
        });
    }
}

#[test]
fn discarded_retry_relay_finishing_late_does_not_overwrite_winning_relay_commit_callback() {
    use std::sync::atomic::AtomicBool;

    use metrics_exporter_prometheus::PrometheusBuilder;
    use openai_protocol::model_card::ModelCard;
    use smg_grand_central::document::PolicySpec;
    use smg_worker::test_support::no_health_check;

    use crate::{
        observability::metrics::{metrics_labels, Metrics},
        routers::common::{
            placement::{
                self,
                hold::{engine_under, until},
                PlacementInputs,
            },
            snapshot::{RoutingPool, WorkerRegistry},
        },
    };

    let spec: PolicySpec = serde_json::from_value(serde_json::json!({
        "apiVersion": "smg.policy/v1",
        "generation": 1,
        "tenants": { "*": { "max_priority": 100 } },
        "profiles": { "p": { "filter": ["healthy"], "pick": "round-robin" } },
        "admissions": {
            "gate": {
                "load_limits": {
                    "single": [{ "limit": 1, "metrics": [{ "name": "sent.requests" }] }]
                },
                "scheduler": {
                    "retry_after_s": { "min": 1, "max": 1 },
                    "queues": [
                        { "priority": 0, "size": 4, "timeout_ms": 30_000, "preemptible": "before_first_byte" },
                        { "size": 4, "timeout_ms": 30_000, "can_preempt": true }
                    ]
                }
            }
        },
        "bindings": [{ "match": { "model": "*" }, "profile": "p", "admission": "gate" }]
    }))
    .expect("valid preemption spec");

    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("current_thread runtime");

    let recorder = PrometheusBuilder::new().build_recorder();
    let handle = recorder.handle();
    ::metrics::with_local_recorder(&recorder, || {
        runtime.block_on(async {
            let registry = Arc::new(WorkerRegistry::new());
            let worker: Arc<dyn Worker> = Arc::new(
                BasicWorkerBuilder::new("http://127.0.0.1:21")
                    .health_config(no_health_check())
                    .models(vec![ModelCard::new("m")])
                    .build(),
            );
            registry.register(Arc::clone(&worker)).expect("register");
            let winning_worker: Arc<dyn Worker> = Arc::new(
                BasicWorkerBuilder::new("http://127.0.0.1:22")
                    .health_config(no_health_check())
                    .models(vec![ModelCard::new("m")])
                    .circuit_breaker_config(CircuitBreakerConfig {
                        failure_threshold: 2,
                        ..CircuitBreakerConfig::DEFAULT
                    })
                    .build(),
            );
            winning_worker.record_circuit_breaker_outcome(false);
            let failing_worker: Arc<dyn Worker> = Arc::new(
                BasicWorkerBuilder::new("http://127.0.0.1:23")
                    .health_config(no_health_check())
                    .models(vec![ModelCard::new("m")])
                    .build(),
            );

            let policies = engine_registry();
            policies.set_engine(engine_under(&registry, &spec));
            tokio::task::yield_now().await;

            let route = "/v1/chat/completions";
            let (tx1, rx1) = mpsc::channel::<Result<Bytes, reqwest::Error>>(4);
            let (done1_tx, done1_rx) = oneshot::channel::<()>();
            let stream1 = ReceiverStream::new(rx1).chain(stream::once(async move {
                let _ = done1_tx.send(());
                Ok(Bytes::new())
            }));
            let (tx2, rx2) = mpsc::channel::<Result<Bytes, reqwest::Error>>(8);
            let (done2_tx, done2_rx) = oneshot::channel::<()>();
            let stream2 = ReceiverStream::new(rx2).chain(stream::once(async move {
                let _ = done2_tx.send(());
                Ok(Bytes::new())
            }));

            let winning_inner = Arc::clone(&winning_worker);
            let policies_inner = policies.clone();
            let registry_inner = Arc::clone(&registry);

            let response = placement::watched(&policies, async move {
                Metrics::record_router_request(
                    metrics_labels::ROUTER_HTTP,
                    metrics_labels::BACKEND_REGULAR,
                    metrics_labels::CONNECTION_HTTP,
                    "m",
                    "chat",
                    "true",
                );
                let hold = placement::RequestHold::default();
                let placed = placement::select_single(
                    &registry_inner,
                    &policies_inner,
                    "m",
                    RoutingPool::HttpRegular,
                    None,
                    PlacementInputs {
                        hold: Some(&hold),
                        ..PlacementInputs::default()
                    },
                    || placement::Stated::nothing().of_caller(0, 0),
                )
                .expect("placed");

                // Attempt 1: 503 stream relay whose response stays open until attempt 2 finishes.
                let resp_503 = relay_streaming_body(
                    stream1,
                    Relay {
                        status: StatusCode::SERVICE_UNAVAILABLE,
                        upstream_sse: false,
                        source: RelaySource::new("m", route, Arc::clone(&failing_worker)),
                        guard: WorkerLoadGuard::with_key(Arc::clone(&failing_worker), None),
                        end: RequestEnd::default(),
                        headers: HeaderMap::new(),
                        mode: ChunkMode::Plain,
                        usage: None,
                    },
                );

                // Attempt 2: 200 stream relay that completes before attempt 1's relay exits.
                let guard = placed.guard_keeping_end(None);
                let end = RequestEnd::of(&guard);
                let target = TenantUsageTarget::new(Arc::from("team-retry"), "m", route, "chat");
                let usage = StreamUsageObserver::for_readers(
                    Some(target),
                    route,
                    &end,
                    policies_inner.callers(),
                    CachedPart::Stated,
                );
                let resp_200 = relay_streaming_body(
                    stream2,
                    Relay {
                        status: StatusCode::OK,
                        upstream_sse: true,
                        source: RelaySource::new("m", route, Arc::clone(&winning_inner)),
                        guard,
                        end,
                        headers: HeaderMap::new(),
                        mode: ChunkMode::Plain,
                        usage,
                    },
                );

                for chunk in USAGE_STREAM {
                    tx2.send(Ok(Bytes::from_static(chunk)))
                        .await
                        .expect("send 200 chunk");
                }
                drop(tx2);
                let _ = done2_rx.await;
                for _ in 0..8 {
                    tokio::task::yield_now().await;
                }

                // Now let the discarded 503 relay exit after the 200 relay registered its callback.
                drop((resp_503, tx1));
                let _ = done1_rx.await;
                for _ in 0..8 {
                    tokio::task::yield_now().await;
                }
                resp_200
            })
            .await;
            drop(response);

            until("winning relay drops worker reference", || {
                Arc::strong_count(&winning_worker) == 1
            })
            .await;

            let page = handle.render();
            assert_has_line(
                &page,
                "smg_tenant_token_usage_outcomes_total{tenant=\"team-retry\",model=\"m\",endpoint=\"chat\",outcome=\"reported\"} 1",
            );
            assert_has_line(
                &page,
                "smg_tenant_tokens_total{tenant=\"team-retry\",model=\"m\",endpoint=\"chat\",token_type=\"input\"} 7",
            );
            assert_has_line(
                &page,
                "smg_tenant_tokens_total{tenant=\"team-retry\",model=\"m\",endpoint=\"chat\",token_type=\"output\"} 9",
            );
            winning_worker.record_circuit_breaker_outcome(false);
            assert_eq!(
                winning_worker.circuit_breaker_state(),
                CircuitState::Closed,
                "late discarded 503 relay must not erase winning 200 relay's breaker credit"
            );

            // Also verify scope_relay_outcome itself isolates callbacks across sequential attempts.
            tokio::task::yield_now().await;
            let old_ran = Arc::new(AtomicBool::new(false));
            let new_ran = Arc::new(AtomicBool::new(false));
            let (go_old_tx, go_old_rx) = oneshot::channel::<()>();
            let (done_old_tx, done_old_rx) = oneshot::channel::<()>();
            let old_flag = Arc::clone(&old_ran);
            let new_flag = Arc::clone(&new_ran);
            let policies_iso = policies.clone();
            let registry_iso = Arc::clone(&registry);
            let _ = placement::watched(&policies, async move {
                Metrics::record_router_request(
                    metrics_labels::ROUTER_HTTP,
                    metrics_labels::BACKEND_REGULAR,
                    metrics_labels::CONNECTION_HTTP,
                    "m",
                    "chat",
                    "true",
                );
                let hold = placement::RequestHold::default();
                let placed = placement::select_single(
                    &registry_iso,
                    &policies_iso,
                    "m",
                    RoutingPool::HttpRegular,
                    None,
                    PlacementInputs {
                        hold: Some(&hold),
                        ..PlacementInputs::default()
                    },
                    || placement::Stated::nothing().of_caller(0, 0),
                )
                .expect("placed");
                #[expect(
                    clippy::disallowed_methods,
                    reason = "test spawns isolated scoped relay"
                )]
                tokio::spawn(placement::scope_relay_outcome(async move {
                    let _ = go_old_rx.await;
                    placement::on_relay_commit(move || {
                        old_flag.store(true, Ordering::SeqCst);
                    });
                    let _ = done_old_tx.send(());
                }));
                let (done_new_tx, done_new_rx) = oneshot::channel::<()>();
                #[expect(
                    clippy::disallowed_methods,
                    reason = "test spawns isolated scoped relay"
                )]
                tokio::spawn(placement::scope_relay_outcome(async move {
                    placement::on_relay_commit(move || {
                        new_flag.store(true, Ordering::SeqCst);
                    });
                    let _ = done_new_tx.send(());
                }));
                let _ = done_new_rx.await;
                let _ = go_old_tx.send(());
                let _ = done_old_rx.await;
                let _guard = placed.guard(None);
                Response::new(Body::from("ok"))
            })
            .await;
            assert!(
                new_ran.load(Ordering::SeqCst),
                "winning attempt's on_relay_commit callback must run on commit"
            );
            assert!(
                !old_ran.load(Ordering::SeqCst),
                "discarded attempt's on_relay_commit callback must not run on commit"
            );
        });
    });
}

#[test]
fn deferred_stream_timing_excludes_watcher_commit_delay() {
    use std::{
        cell::Cell,
        rc::Rc,
        task::{Context, Poll, Waker},
        time::Instant,
    };

    use metrics_exporter_prometheus::PrometheusBuilder;
    use openai_protocol::model_card::ModelCard;
    use smg_grand_central::document::PolicySpec;
    use smg_worker::test_support::no_health_check;

    use crate::{
        observability::metrics::{metrics_labels, Metrics},
        routers::common::{
            placement::{self, hold::engine_under, PlacementInputs},
            snapshot::{RoutingPool, WorkerRegistry},
        },
    };

    let spec: PolicySpec = serde_json::from_value(serde_json::json!({
        "apiVersion": "smg.policy/v1",
        "generation": 1,
        "tenants": { "*": { "max_priority": 100 } },
        "profiles": { "p": { "filter": ["healthy"], "pick": "round-robin" } },
        "admissions": {
            "gate": {
                "load_limits": {
                    "single": [{ "limit": 1, "metrics": [{ "name": "sent.requests" }] }]
                },
                "scheduler": {
                    "retry_after_s": { "min": 1, "max": 1 },
                    "queues": [
                        { "priority": 0, "size": 4, "timeout_ms": 30_000, "preemptible": "before_first_byte" },
                        { "size": 4, "timeout_ms": 30_000, "can_preempt": true }
                    ]
                }
            }
        },
        "bindings": [{ "match": { "model": "*" }, "profile": "p", "admission": "gate" }]
    }))
    .expect("valid preemption spec");

    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("current_thread runtime");

    let recorder = PrometheusBuilder::new().build_recorder();
    let handle = recorder.handle();
    ::metrics::with_local_recorder(&recorder, || {
        runtime.block_on(async {
            let registry = Arc::new(WorkerRegistry::new());
            let worker: Arc<dyn Worker> = Arc::new(
                BasicWorkerBuilder::new("http://127.0.0.1:24")
                    .health_config(no_health_check())
                    .models(vec![ModelCard::new("m")])
                    .build(),
            );
            registry.register(Arc::clone(&worker)).expect("register");

            let policies = engine_registry();
            policies.set_engine(engine_under(&registry, &spec));
            tokio::task::yield_now().await;

            let route = "/v1/chat/completions";
            let (tx, rx) = mpsc::channel::<Result<Bytes, reqwest::Error>>(8);
            let (done_tx, done_rx) = oneshot::channel::<()>();
            let upstream = ReceiverStream::new(rx).chain(stream::once(async move {
                let _ = done_tx.send(());
                Ok(Bytes::new())
            }));

            let policies_inner = policies.clone();
            let registry_inner = Arc::clone(&registry);
            let handle_inner = handle.clone();
            let before_sleep = Rc::new(Cell::new(Duration::ZERO));
            let before_sleep_inner = Rc::clone(&before_sleep);

            let _ = placement::watched(&policies, async move {
                Metrics::record_router_request(
                    metrics_labels::ROUTER_HTTP,
                    metrics_labels::BACKEND_REGULAR,
                    metrics_labels::CONNECTION_HTTP,
                    "m",
                    "chat",
                    "true",
                );
                let hold = placement::RequestHold::default();
                let placed = placement::select_single(
                    &registry_inner,
                    &policies_inner,
                    "m",
                    RoutingPool::HttpRegular,
                    None,
                    PlacementInputs {
                        hold: Some(&hold),
                        ..PlacementInputs::default()
                    },
                    || placement::Stated::nothing().of_caller(0, 0),
                )
                .expect("placed");
                let wait = placement::take_preemptible();
                let guard = placed.guard_keeping_end(None);
                let end = RequestEnd::of(&guard);
                let mut source = RelaySource::new("m", route, Arc::clone(placed.worker()));
                let started = Instant::now();
                source.times = AnswerTimes::sent_now(route, false);
                let target = TenantUsageTarget::new(Arc::from("team-timing"), "m", route, "chat");
                let usage = StreamUsageObserver::for_readers(
                    Some(target),
                    route,
                    &end,
                    policies_inner.callers(),
                    CachedPart::Stated,
                );
                let response = relay_streaming_body(
                    upstream,
                    Relay {
                        status: StatusCode::OK,
                        upstream_sse: true,
                        source,
                        guard,
                        end,
                        headers: HeaderMap::new(),
                        mode: ChunkMode::Plain,
                        usage,
                    },
                );
                let work = std::pin::pin!(async move { Ok(Some(response)) });
                let mut watched_attempt = std::pin::pin!(placement::watch_attempt(
                    &policies_inner,
                    "m",
                    RoutingPool::HttpRegular,
                    wait,
                    work,
                ));
                let mut noop = Context::from_waker(Waker::noop());
                assert!(watched_attempt.as_mut().poll(&mut noop).is_pending());

                for chunk in USAGE_STREAM {
                    tx.send(Ok(Bytes::from_static(chunk)))
                        .await
                        .expect("send chunk");
                }
                drop(tx);
                let _ = done_rx.await;
                for _ in 0..8 {
                    tokio::task::yield_now().await;
                }
                assert!(
                    !handle_inner
                        .render()
                        .contains("smg_router_generation_duration_seconds_count{"),
                    "generation duration must remain deferred until commit"
                );

                // Hold the watcher past relay completion before committing.
                before_sleep_inner.set(started.elapsed());
                tokio::time::sleep(Duration::from_millis(120)).await;

                let Poll::Ready(Ok(Ok(Some(committed)))) = watched_attempt.as_mut().poll(&mut noop)
                else {
                    panic!("watcher must commit short stream");
                };
                drop((committed, placed));
                Response::new(Body::empty())
            })
            .await;

            let page = handle.render();
            let labels = r#"{router_type="http",backend_type="regular",model="m",endpoint="chat"} "#;
            let sum_prefix = format!("smg_router_generation_duration_seconds_sum{labels}");
            let gen_secs: f64 = page
                .lines()
                .find_map(|line| line.strip_prefix(&sum_prefix))
                .unwrap_or_else(|| panic!("missing generation_duration sum in:\n{page}"))
                .parse()
                .expect("generation duration float");
            let max_secs = before_sleep.get().as_secs_f64();
            assert!(
                gen_secs <= max_secs,
                "generation duration ({gen_secs:.4}s) must capture relay end (<= {max_secs:.4}s), not 120ms watcher delay"
            );
        });
    });
}
