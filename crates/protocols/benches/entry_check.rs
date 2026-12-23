//! Entry-check (`ValidatedJson`) benches: 14 types (18 bodies), `posted`, and `scaling` (1t vs Nt + 8 MiB offload).
//!
//! `tests/entry_check_bench_bodies.rs` checks every `bench_family` body in `tests/allocation_pins.rs`.
//! Not covered: `V1RerankReqInput`, `CountMessageTokensRequest`, `RealtimeClientSecretCreateRequest`,
//! `RealtimeTranscriptionSessionCreateRequest`, `DetokenizeRequest`.
//!
//! Run: `cargo bench -p openai-protocol --features axum --bench entry_check [-- scaling]`;
//! set `SMG_SCALING_THREADS` to override parallel threads (default `min(available_parallelism, 64)`).

#![expect(
    clippy::expect_used,
    reason = "benchmark setup and recorded valid bodies have no caller to answer on failure"
)]

use std::{
    any::Any,
    hint::black_box,
    num::NonZero,
    panic::{catch_unwind, AssertUnwindSafe},
    sync::{Arc, Condvar, Mutex, PoisonError},
    time::{Duration, Instant},
};

use axum::{
    body::{to_bytes, Body, Bytes},
    extract::{DefaultBodyLimit, FromRequest},
    http::Request,
    response::Response,
};
use criterion::{
    criterion_group, criterion_main, measurement::WallTime, BenchmarkGroup, BenchmarkId, Criterion,
    Throughput,
};
use openai_protocol::{
    chat::ChatCompletionRequest,
    classify::ClassifyRequest,
    completion::CompletionRequest,
    decisions::DecisionsRequest,
    embedding::EmbeddingRequest,
    generate::GenerateRequest,
    interactions::InteractionsRequest,
    messages::CreateMessageRequest,
    realtime_session::RealtimeSessionCreateRequest,
    rerank::RerankRequest,
    responses::ResponsesRequest,
    systemone::SystemOneRequest,
    tokenize::TokenizeRequest,
    validated::{Normalizable, ValidatedJson, ValueBody},
};
use serde::de::DeserializeOwned;
use tokio::runtime::{Builder, Runtime};
use validator::Validate;

// Use jemalloc on supported targets, matching the gateway binary's allocator
// crate and default `stats` feature, without setting the gateway's
// `_rjem_malloc_conf` options.
#[cfg(all(not(target_env = "msvc"), not(target_env = "musl")))]
#[global_allocator]
static GLOBAL_ALLOCATOR: tikv_jemallocator::Jemalloc = tikv_jemallocator::Jemalloc;

const CHAT_BODY: &str = r#"{"model":"m","messages":[{"role":"system","content":"You are a helpful assistant."},{"role":"user","content":"Hello!"}]}"#;
const CHAT_TOOLS_BODY: &str = r#"{"model":"m","messages":[{"role":"user","content":"What is the weather like in Boston today?"}],"tools":[{"type":"function","function":{"name":"get_current_weather","description":"Get the current weather in a given location","parameters":{"type":"object","properties":{"location":{"type":"string","description":"The city and state, e.g. San Francisco, CA"},"unit":{"type":"string","enum":["celsius","fahrenheit"]}},"required":["location"]}}}],"tool_choice":"auto"}"#;
const COMPLETION_BODY: &str =
    r#"{"model":"m","prompt":"Say this is a test","max_tokens":7,"temperature":0}"#;
const GENERATE_BODY: &str = r#"{"model":"m","text":"The capital of France is","sampling_params":{"max_new_tokens":16,"temperature":0}}"#;
const RESPONSES_BODY: &str =
    r#"{"model":"m","input":"Tell me a three sentence bedtime story about a unicorn."}"#;
const MESSAGES_BODY: &str =
    r#"{"model":"m","max_tokens":1024,"messages":[{"role":"user","content":"Hello, world"}]}"#;
const EMBEDDINGS_BODY: &str = r#"{"model":"m","input":"The food was delicious and the waiter was friendly.","encoding_format":"float"}"#;
const RERANK_BODY: &str = r#"{"model":"m","query":"What is the capital of France?","documents":["Paris is the capital of France.","Berlin is the capital of Germany."]}"#;
const TOKENIZE_BODY: &str = r#"{"model":"m","prompt":"Hello, world"}"#;
const CLASSIFY_BODY: &str = r#"{"model":"m","input":"I loved this film."}"#;
const INTERACTIONS_BODY: &str = r#"{"model":"m","input":"Tell me a short joke."}"#;
const DECISIONS_BODY: &str = r#"{"model":"m","input":"The food was delicious and the waiter was friendly.","questions":[{"type":"predicate","instructions":"Is this review positive?"}]}"#;
const SYSTEMONE_BODY: &str = r#"{"model":"m","state":"The connection failed again after the update.","questions":{"urgent":{"type":"noul","instructions":"Is it urgent?"}}}"#;
const REALTIME_SESSION_BODY: &str = r#"{"type":"realtime","model":"m"}"#;
const CONVERSATIONS_EMPTY_BODY: &str = "{}";

const CHAT_STRUCTURED_BODY: &str = r#"{"model":"m","messages":[{"role":"user","content":[{"type":"text","text":"What city is in this photo, and what is the weather there?"},{"type":"image_url","image_url":{"url":"https://example.com/boston.jpg","detail":"auto"}}]},{"role":"assistant","content":null,"tool_calls":[{"id":"call_1","type":"function","function":{"name":"get_weather","arguments":"{\"location\":\"Boston, MA\"}"}}]},{"role":"tool","tool_call_id":"call_1","content":"{\"temp_c\":18,\"condition\":\"sunny\"}"},{"role":"user","content":"Should I bring a jacket?"}]}"#;
const MESSAGES_STRUCTURED_BODY: &str = r#"{"model":"m","max_tokens":1024,"messages":[{"role":"user","content":[{"type":"text","text":"Check the weather in Boston and suggest what to wear."}]},{"role":"assistant","content":[{"type":"text","text":"I will check the current weather in Boston."},{"type":"tool_use","id":"toolu_01","name":"get_weather","input":{"location":"Boston, MA","unit":"celsius"}}]},{"role":"user","content":[{"type":"tool_result","tool_use_id":"toolu_01","content":"18 C and sunny"}]},{"role":"assistant","content":[{"type":"text","text":"It is 18 C and sunny in Boston, so a light layer is enough."}]},{"role":"user","content":[{"type":"text","text":"What about tonight?"}]}]}"#;
const RESPONSES_STRUCTURED_BODY: &str = r#"{"model":"m","input":[{"type":"message","role":"user","content":[{"type":"input_text","text":"What city is in this photo, and what is the weather there?"},{"type":"input_image","image_url":"https://example.com/boston.jpg","detail":"auto"}]},{"type":"reasoning","id":"rs_01","summary":[{"type":"summary_text","text":"Identify Boston from the skyline and look up the forecast."}],"status":"completed"},{"type":"function_call","id":"fc_01","call_id":"call_1","name":"get_weather","arguments":"{\"location\":\"Boston, MA\"}","status":"completed"},{"type":"function_call_output","call_id":"call_1","output":"{\"temp_c\":18,\"condition\":\"sunny\"}"},{"type":"message","id":"msg_01","role":"assistant","status":"completed","content":[{"type":"output_text","text":"That is Boston, where it is currently 18 C and sunny.","annotations":[]}]},{"type":"message","role":"user","content":[{"type":"input_text","text":"Should I bring a jacket?"}]}]}"#;

fn current_thread_runtime() -> Runtime {
    Builder::new_current_thread()
        .build()
        .expect("current-thread runtime")
}

fn post_json(body: &'static str) -> Request<Body> {
    Request::builder()
        .method("POST")
        .header("content-type", "application/json")
        .body(Body::from(body))
        .expect("valid JSON request")
}

#[cold]
#[inline(never)]
#[expect(
    clippy::panic,
    reason = "recorded benchmark bodies must be accepted; panic prints the refusal status and body"
)]
fn panic_on_refusal(runtime: &Runtime, family: &str, refused: Response) -> ! {
    let status = refused.status();
    let answer = runtime
        .block_on(to_bytes(refused.into_body(), usize::MAX))
        .map_or_else(
            |err| err.to_string(),
            |bytes| String::from_utf8_lossy(&bytes).into_owned(),
        );
    panic!("recorded {family} body must be accepted: {status}: {answer}");
}

/// Builds a JSON POST request with `CHAT_BODY`, moves it into and out of a
/// current-thread Tokio runtime, and lets Criterion drop the unread
/// `Request<Body>` inside the timed loop.
fn bench_posted(c: &mut Criterion) {
    c.bench_function("posted", |b| {
        let runtime = current_thread_runtime();
        let _ = runtime.block_on(async { post_json(CHAT_BODY) });
        b.iter(|| {
            let request = post_json(black_box(CHAT_BODY));
            runtime.block_on(async move { black_box(request) })
        });
    });
}

/// Builds a JSON POST request for `body`, extracts `ValidatedJson::<T>` on a
/// current-thread Tokio runtime, moves the typed request out of the runtime,
/// and lets Criterion drop it inside the timed loop.
///
/// Extraction reads the body, deserializes `T`, and calls
/// `Normalizable::normalize` and `Validate::validate`. Of the types benchmarked
/// here, only `ChatCompletionRequest` and `ResponsesRequest` override
/// `normalize`, and `TokenizeRequest` and `ValueBody` declare no validation
/// rules.
fn bench_family<T>(group: &mut BenchmarkGroup<'_, WallTime>, family: &str, body: &'static str)
where
    T: DeserializeOwned + Validate + Normalizable + Send + 'static,
{
    group.bench_function(family, |b| {
        let runtime = current_thread_runtime();
        let warm = runtime.block_on(ValidatedJson::<T>::from_request(post_json(body), &()));
        if let Err(refused) = warm {
            panic_on_refusal(&runtime, family, refused);
        }
        b.iter(|| {
            let request = post_json(black_box(body));
            runtime
                .block_on(ValidatedJson::<T>::from_request(request, &()))
                .expect("recorded body accepted")
                .0
        });
    });
}

fn bench_read(c: &mut Criterion) {
    let mut group = c.benchmark_group("read");

    bench_family::<ChatCompletionRequest>(&mut group, "chat", CHAT_BODY);
    bench_family::<ChatCompletionRequest>(&mut group, "chat-tools", CHAT_TOOLS_BODY);
    bench_family::<CompletionRequest>(&mut group, "completion", COMPLETION_BODY);
    bench_family::<GenerateRequest>(&mut group, "generate", GENERATE_BODY);
    bench_family::<ResponsesRequest>(&mut group, "responses", RESPONSES_BODY);
    bench_family::<CreateMessageRequest>(&mut group, "messages", MESSAGES_BODY);
    bench_family::<EmbeddingRequest>(&mut group, "embeddings", EMBEDDINGS_BODY);
    bench_family::<RerankRequest>(&mut group, "rerank", RERANK_BODY);
    bench_family::<TokenizeRequest>(&mut group, "tokenize", TOKENIZE_BODY);
    bench_family::<ClassifyRequest>(&mut group, "classify", CLASSIFY_BODY);
    bench_family::<InteractionsRequest>(&mut group, "interactions", INTERACTIONS_BODY);
    bench_family::<DecisionsRequest>(&mut group, "decisions", DECISIONS_BODY);
    bench_family::<SystemOneRequest>(&mut group, "systemone", SYSTEMONE_BODY);
    bench_family::<RealtimeSessionCreateRequest>(
        &mut group,
        "realtime-session",
        REALTIME_SESSION_BODY,
    );
    bench_family::<ValueBody>(&mut group, "conversations-empty", CONVERSATIONS_EMPTY_BODY);

    bench_family::<ChatCompletionRequest>(&mut group, "chat-structured", CHAT_STRUCTURED_BODY);
    bench_family::<CreateMessageRequest>(
        &mut group,
        "messages-structured",
        MESSAGES_STRUCTURED_BODY,
    );
    bench_family::<ResponsesRequest>(
        &mut group,
        "responses-structured",
        RESPONSES_STRUCTURED_BODY,
    );

    group.finish();
}

const DEFAULT_SCALING_THREADS: usize = 64;
// Must match validated::PARSE_OFFLOAD_MIN_BYTES (checked by tests/entry_check_bench_bodies.rs).
const OFFLOAD_BODY_BYTES: usize = 8 * 1024 * 1024;

#[expect(
    clippy::panic,
    reason = "invalid SMG_SCALING_THREADS override must fail loudly instead of silently using the default"
)]
fn scaling_threads() -> usize {
    match std::env::var("SMG_SCALING_THREADS") {
        Err(std::env::VarError::NotPresent) => std::thread::available_parallelism()
            .map_or(DEFAULT_SCALING_THREADS, NonZero::get)
            .min(DEFAULT_SCALING_THREADS),
        Err(std::env::VarError::NotUnicode(raw)) => {
            panic!("invalid SMG_SCALING_THREADS={raw:?}: expected a positive integer (>= 1)")
        }
        Ok(value) => match value.parse::<NonZero<usize>>() {
            Ok(parsed) => parsed.get(),
            Err(_) => {
                panic!("invalid SMG_SCALING_THREADS={value:?}: expected a positive integer (>= 1)")
            }
        },
    }
}

fn build_offload_chat_body() -> Bytes {
    let prefix = r#"{"model":"m","messages":[{"role":"user","content":""#;
    let suffix = r#""}]}"#;
    let pad_len = OFFLOAD_BODY_BYTES - prefix.len() - suffix.len();
    let mut buf = Vec::with_capacity(OFFLOAD_BODY_BYTES);
    buf.extend_from_slice(prefix.as_bytes());
    buf.resize(prefix.len() + pad_len, b'a');
    buf.extend_from_slice(suffix.as_bytes());
    debug_assert_eq!(buf.len(), OFFLOAD_BODY_BYTES);
    Bytes::from(buf)
}

fn post_offload_json(body: Bytes) -> Request<Body> {
    let mut request = post_json("");
    *request.body_mut() = Body::from(body);
    DefaultBodyLimit::disable().apply(&mut request);
    request
}

fn panic_message(payload: Box<dyn Any + Send>) -> String {
    if let Some(msg) = payload.downcast_ref::<&str>() {
        (*msg).to_string()
    } else if let Some(msg) = payload.downcast_ref::<String>() {
        msg.clone()
    } else {
        "worker panicked".to_string()
    }
}

struct PoolState {
    round: u64,
    iters: u64,
    parked: usize,
    stop: bool,
    failed: Option<String>,
}

struct PoolShared {
    threads: usize,
    state: Mutex<PoolState>,
    worker_cv: Condvar,
    coord_cv: Condvar,
}

/// Pre-spawned worker pool for concurrent `ValidatedJson` throughput.
///
/// Each worker owns a `Builder::new_current_thread` runtime and warms once before timing.
/// Workers wait on a failure-aware `Condvar` gate so the sample clock starts before release,
/// panics abort the round instead of deadlocking, and one pool is reused across a row's samples.
struct ScalingPool {
    shared: Arc<PoolShared>,
    workers: Vec<std::thread::JoinHandle<()>>,
}

impl ScalingPool {
    fn new<T, F>(threads: usize, family: &str, make_request: F) -> Self
    where
        T: DeserializeOwned + Validate + Normalizable + Send + 'static,
        F: Fn() -> Request<Body> + Send + Sync + 'static,
    {
        // Confirm the body is accepted before spawning worker threads.
        let check_runtime = current_thread_runtime();
        if let Err(refused) =
            check_runtime.block_on(ValidatedJson::<T>::from_request(make_request(), &()))
        {
            panic_on_refusal(&check_runtime, family, refused);
        }
        drop(check_runtime);

        let shared = Arc::new(PoolShared {
            threads,
            state: Mutex::new(PoolState {
                round: 0,
                iters: 0,
                parked: 0,
                stop: false,
                failed: None,
            }),
            worker_cv: Condvar::new(),
            coord_cv: Condvar::new(),
        });
        let make_request = Arc::new(make_request);
        let mut pool = Self {
            shared: Arc::clone(&shared),
            workers: Vec::with_capacity(threads),
        };

        for _ in 0..threads {
            let shared = Arc::clone(&shared);
            let make_request = Arc::clone(&make_request);
            pool.workers.push(std::thread::spawn(move || {
                let outcome = catch_unwind(AssertUnwindSafe(|| {
                    let runtime = current_thread_runtime();
                    let warm = runtime
                        .block_on(ValidatedJson::<T>::from_request(make_request(), &()))
                        .expect("recorded body accepted");
                    black_box(warm.0);

                    let mut state = shared.state.lock().unwrap_or_else(PoisonError::into_inner);
                    let mut seen_round = 0;
                    loop {
                        state.parked += 1;
                        if state.parked == shared.threads {
                            shared.coord_cv.notify_one();
                        }
                        while !state.stop && state.round == seen_round {
                            state = shared
                                .worker_cv
                                .wait(state)
                                .unwrap_or_else(PoisonError::into_inner);
                        }
                        if state.stop {
                            break;
                        }
                        let count = state.iters;
                        seen_round = state.round;
                        drop(state);

                        for _ in 0..count {
                            let request = make_request();
                            let parsed = runtime
                                .block_on(ValidatedJson::<T>::from_request(request, &()))
                                .expect("recorded body accepted");
                            black_box(parsed.0);
                        }

                        state = shared.state.lock().unwrap_or_else(PoisonError::into_inner);
                    }
                }));

                if let Err(payload) = outcome {
                    let mut state = shared.state.lock().unwrap_or_else(PoisonError::into_inner);
                    state.failed.get_or_insert_with(|| panic_message(payload));
                    state.stop = true;
                    shared.worker_cv.notify_all();
                    shared.coord_cv.notify_one();
                }
            }));
        }

        let failed = {
            let mut state = pool
                .shared
                .state
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            while state.parked < threads && state.failed.is_none() {
                state = pool
                    .shared
                    .coord_cv
                    .wait(state)
                    .unwrap_or_else(PoisonError::into_inner);
            }
            state.failed.is_some()
        };
        if failed {
            pool.propagate_failure();
        }
        pool
    }

    fn run(&mut self, count: u64) -> Duration {
        if count == 0 {
            return Duration::ZERO;
        }
        let mut state = self
            .shared
            .state
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        if state.failed.is_some() {
            drop(state);
            self.propagate_failure();
        }
        state.parked = 0;
        state.iters = count;
        state.round += 1;
        // Record start before releasing the lock so no worker can execute before the clock starts.
        let started = Instant::now();
        self.shared.worker_cv.notify_all();
        while state.parked < self.shared.threads && state.failed.is_none() {
            state = self
                .shared
                .coord_cv
                .wait(state)
                .unwrap_or_else(PoisonError::into_inner);
        }
        let elapsed = started.elapsed();
        let failed = state.failed.is_some();
        drop(state);
        if failed {
            self.propagate_failure();
        }
        elapsed
    }

    fn stop_and_join(&mut self) -> Option<String> {
        let mut state = self
            .shared
            .state
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        state.stop = true;
        let mut failed = state.failed.clone();
        self.shared.worker_cv.notify_all();
        drop(state);
        for worker in self.workers.drain(..) {
            if worker.join().is_err() && failed.is_none() {
                failed = Some("scaling worker panicked".to_string());
            }
        }
        failed
    }

    #[cold]
    #[inline(never)]
    #[expect(
        clippy::panic,
        reason = "a worker panic must fail the benchmark instead of leaving the coordinator stalled"
    )]
    fn propagate_failure(&mut self) -> ! {
        let reason = self
            .stop_and_join()
            .unwrap_or_else(|| "scaling worker panicked".to_string());
        panic!("scaling worker failed: {reason}");
    }
}

impl Drop for ScalingPool {
    #[expect(
        clippy::panic,
        reason = "surface any late worker failure during normal pool teardown"
    )]
    fn drop(&mut self) {
        let failed = self.stop_and_join();
        if !std::thread::panicking() {
            if let Some(reason) = failed {
                panic!("scaling worker failed: {reason}");
            }
        }
    }
}

fn bench_scaling_with<T, S, F>(
    group: &mut BenchmarkGroup<'_, WallTime>,
    family: &str,
    threads: usize,
    setup: S,
) where
    T: DeserializeOwned + Validate + Normalizable + Send + 'static,
    S: Fn() -> F,
    F: Fn() -> Request<Body> + Send + Sync + 'static,
{
    let counts: &[usize] = if threads > 1 { &[1, threads] } else { &[1] };
    for &count in counts {
        group.throughput(Throughput::Elements(count as u64));
        let label = format!("{count}t");
        let mut pool: Option<ScalingPool> = None;
        group.bench_function(BenchmarkId::new(family, label), |b| {
            let pool = pool.get_or_insert_with(|| ScalingPool::new::<T, _>(count, family, setup()));
            b.iter_custom(|iters| pool.run(iters));
        });
    }
}

fn bench_scaling_family<T>(
    group: &mut BenchmarkGroup<'_, WallTime>,
    family: &str,
    threads: usize,
    body: &'static str,
) where
    T: DeserializeOwned + Validate + Normalizable + Send + 'static,
{
    bench_scaling_with::<T, _, _>(group, family, threads, move || {
        move || post_json(black_box(body))
    });
}

fn bench_scaling(c: &mut Criterion) {
    let threads = scaling_threads();
    let mut group = c.benchmark_group("scaling");

    bench_scaling_family::<ChatCompletionRequest>(&mut group, "chat", threads, CHAT_BODY);
    bench_scaling_family::<ChatCompletionRequest>(
        &mut group,
        "chat-tools",
        threads,
        CHAT_TOOLS_BODY,
    );
    bench_scaling_family::<CompletionRequest>(&mut group, "completion", threads, COMPLETION_BODY);
    bench_scaling_family::<GenerateRequest>(&mut group, "generate", threads, GENERATE_BODY);
    bench_scaling_family::<ResponsesRequest>(&mut group, "responses", threads, RESPONSES_BODY);
    bench_scaling_family::<CreateMessageRequest>(&mut group, "messages", threads, MESSAGES_BODY);
    bench_scaling_family::<EmbeddingRequest>(&mut group, "embeddings", threads, EMBEDDINGS_BODY);
    bench_scaling_family::<RerankRequest>(&mut group, "rerank", threads, RERANK_BODY);
    bench_scaling_family::<TokenizeRequest>(&mut group, "tokenize", threads, TOKENIZE_BODY);
    bench_scaling_family::<ClassifyRequest>(&mut group, "classify", threads, CLASSIFY_BODY);
    bench_scaling_family::<InteractionsRequest>(
        &mut group,
        "interactions",
        threads,
        INTERACTIONS_BODY,
    );
    bench_scaling_family::<DecisionsRequest>(&mut group, "decisions", threads, DECISIONS_BODY);
    bench_scaling_family::<SystemOneRequest>(&mut group, "systemone", threads, SYSTEMONE_BODY);
    bench_scaling_family::<RealtimeSessionCreateRequest>(
        &mut group,
        "realtime-session",
        threads,
        REALTIME_SESSION_BODY,
    );
    bench_scaling_family::<ValueBody>(
        &mut group,
        "conversations-empty",
        threads,
        CONVERSATIONS_EMPTY_BODY,
    );

    bench_scaling_family::<ChatCompletionRequest>(
        &mut group,
        "chat-structured",
        threads,
        CHAT_STRUCTURED_BODY,
    );
    bench_scaling_family::<CreateMessageRequest>(
        &mut group,
        "messages-structured",
        threads,
        MESSAGES_STRUCTURED_BODY,
    );
    bench_scaling_family::<ResponsesRequest>(
        &mut group,
        "responses-structured",
        threads,
        RESPONSES_STRUCTURED_BODY,
    );

    bench_scaling_with::<ChatCompletionRequest, _, _>(
        &mut group,
        "chat-offload-8mib",
        threads,
        || {
            let offload_body = build_offload_chat_body();
            move || post_offload_json(black_box(offload_body.clone()))
        },
    );

    group.finish();
}

criterion_group!(benches, bench_posted, bench_read, bench_scaling);
criterion_main!(benches);
