//! Entry-check (`ValidatedJson`) benchmarks for 14 request types (18 bodies)
//! plus a `posted` harness row.
//!
//! `tests/entry_check_bench_bodies.rs` checks that the body of every
//! `bench_family` row appears byte for byte in `tests/allocation_pins.rs`.
//! Not covered here: `V1RerankReqInput`, `CountMessageTokensRequest`,
//! `RealtimeClientSecretCreateRequest`,
//! `RealtimeTranscriptionSessionCreateRequest`, and `DetokenizeRequest`.
//!
//! Build: `cargo bench -p openai-protocol --features axum --bench entry_check --no-run`
//! Run: `cargo bench -p openai-protocol --features axum --bench entry_check`

#![expect(
    clippy::expect_used,
    reason = "benchmark setup and recorded valid bodies have no caller to answer on failure"
)]

use std::hint::black_box;

use axum::{
    body::{to_bytes, Body},
    extract::FromRequest,
    http::Request,
    response::Response,
};
use criterion::{
    criterion_group, criterion_main, measurement::WallTime, BenchmarkGroup, Criterion,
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

criterion_group!(benches, bench_posted, bench_read);
criterion_main!(benches);
