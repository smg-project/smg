//! Answer-serialization (`serde_json::to_writer`) benchmarks for 21 unary and
//! stream-chunk response shapes across `openai-protocol` families.
//! Each fixture is deserialized once outside `b.iter` and serialized into one
//! pre-warmed `Vec<u8>`, as the gateway's `json_response` writes unary answers.
//! Stream rows time whole chunks except `write/responses-output-item`, which
//! times only the protocol item without the gateway's event wrapper.
//! Build/run: `cargo bench -p openai-protocol --bench answer_write [--no-run]`.

#![expect(
    clippy::expect_used,
    reason = "benchmark setup and recorded response fixtures have no caller to answer on failure"
)]

use std::hint::black_box;

use criterion::{
    criterion_group, criterion_main, measurement::WallTime, BenchmarkGroup, Criterion,
};
use openai_protocol::{
    chat::{ChatCompletionResponse, ChatCompletionStreamResponse},
    classify::ClassifyResponse,
    common::ErrorResponse,
    completion::{CompletionResponse, CompletionStreamResponse},
    decisions::DecisionResponse,
    embedding::EmbeddingResponse,
    generate::GenerateResponse,
    interactions::InteractionStreamEvent,
    messages::{Message, MessageStreamEvent},
    realtime_session::RealtimeSessionCreateResponse,
    rerank::RerankResponse,
    responses::{ResponseOutputItem, ResponsesResponse},
    systemone::SystemOneResponse,
    tokenize::TokenizeResponse,
};
use serde::{de::DeserializeOwned, Serialize};

// Use jemalloc on supported targets, matching the gateway binary's allocator
// crate and default `stats` feature, without setting the gateway's
// `_rjem_malloc_conf` options.
#[cfg(all(not(target_env = "msvc"), not(target_env = "musl")))]
#[global_allocator]
static GLOBAL_ALLOCATOR: tikv_jemallocator::Jemalloc = tikv_jemallocator::Jemalloc;

const CHAT_FIXTURE: &str = r#"{"id":"chatcmpl-recorded-1","object":"chat.completion","created":1700000000,"model":"m","choices":[{"index":0,"message":{"role":"assistant","content":"Hello! How can I help you today?","refusal":null,"annotations":[]},"logprobs":null,"finish_reason":"stop"}],"usage":{"prompt_tokens":18,"completion_tokens":9,"total_tokens":27,"prompt_tokens_details":{"cached_tokens":0,"audio_tokens":0},"completion_tokens_details":{"reasoning_tokens":0,"audio_tokens":0,"accepted_prediction_tokens":0,"rejected_prediction_tokens":0}},"service_tier":"default"}"#;
const CHAT_TOOLS_FIXTURE: &str = r#"{"id":"chatcmpl-recorded-2","object":"chat.completion","created":1700000000,"model":"m","choices":[{"index":0,"message":{"role":"assistant","content":null,"refusal":null,"annotations":[],"tool_calls":[{"id":"call_1","type":"function","function":{"name":"get_weather","arguments":"{\"location\":\"Boston, MA\",\"unit\":\"celsius\"}"}}],"reasoning_content":"Check the Boston forecast first."},"logprobs":null,"finish_reason":"tool_calls"}],"usage":{"prompt_tokens":64,"completion_tokens":24,"total_tokens":88,"prompt_tokens_details":{"cached_tokens":0,"audio_tokens":0},"completion_tokens_details":{"reasoning_tokens":8,"audio_tokens":0,"accepted_prediction_tokens":0,"rejected_prediction_tokens":0}},"service_tier":"default"}"#;
const COMPLETION_FIXTURE: &str = r#"{"id":"cmpl-1","object":"text_completion","created":1700000000,"model":"m","choices":[{"text":"This is a test completion.","index":0,"logprobs":null,"finish_reason":"stop"}],"usage":{"prompt_tokens":5,"completion_tokens":6,"total_tokens":11}}"#;
const MESSAGES_FIXTURE: &str = r#"{"id":"msg_01","type":"message","role":"assistant","content":[{"type":"text","text":"Hello! How can I help you today?"}],"model":"m","stop_reason":"end_turn","stop_sequence":null,"stop_details":null,"usage":{"input_tokens":12,"output_tokens":9,"cache_creation_input_tokens":0,"cache_read_input_tokens":0,"cache_creation":{"ephemeral_5m_input_tokens":0,"ephemeral_1h_input_tokens":0},"service_tier":"standard","inference_geo":"not_available"},"container":null}"#;
const MESSAGES_TOOLS_FIXTURE: &str = r#"{"id":"msg_02","type":"message","role":"assistant","content":[{"type":"thinking","thinking":"Need weather in Boston.","signature":"sig_1"},{"type":"text","text":"I will check the weather."},{"type":"tool_use","id":"toolu_01","name":"get_weather","input":{"location":"Boston, MA","unit":"celsius"},"caller":{"type":"direct"}}],"model":"m","stop_reason":"tool_use","stop_sequence":null,"stop_details":null,"usage":{"input_tokens":48,"output_tokens":31,"cache_creation_input_tokens":0,"cache_read_input_tokens":0,"cache_creation":{"ephemeral_5m_input_tokens":0,"ephemeral_1h_input_tokens":0},"service_tier":"standard","inference_geo":"not_available","output_tokens_details":{"thinking_tokens":8}},"container":null}"#;
const RESPONSES_FIXTURE: &str = r#"{"id":"resp_01","object":"response","created_at":1700000000,"completed_at":1700000001,"background":false,"status":"completed","error":null,"incomplete_details":null,"instructions":null,"max_output_tokens":null,"max_tool_calls":null,"model":"m","output":[{"type":"message","id":"msg_01","role":"assistant","status":"completed","content":[{"type":"output_text","text":"Hello! How can I help you today?","annotations":[]}]}],"parallel_tool_calls":true,"previous_response_id":null,"prompt_cache_key":null,"prompt_cache_retention":null,"reasoning":{"effort":null,"summary":null},"service_tier":"default","store":true,"temperature":1.0,"text":{"format":{"type":"text"},"verbosity":"medium"},"tool_choice":"auto","tools":[],"top_logprobs":0,"top_p":1.0,"truncation":"disabled","usage":{"input_tokens":18,"output_tokens":9,"total_tokens":27},"user":null,"safety_identifier":null,"frequency_penalty":0.0,"presence_penalty":0.0,"metadata":{}}"#;
const RESPONSES_TOOLS_FIXTURE: &str = r#"{"id":"resp_02","object":"response","created_at":1700000000,"completed_at":1700000001,"background":false,"status":"completed","error":null,"incomplete_details":null,"instructions":null,"max_output_tokens":null,"max_tool_calls":null,"model":"m","output":[{"type":"reasoning","id":"rs_01","summary":[{"type":"summary_text","text":"Look up Boston weather."}],"status":"completed"},{"type":"function_call","id":"fc_01","call_id":"call_1","name":"get_weather","arguments":"{\"location\":\"Boston, MA\"}","status":"completed"}],"parallel_tool_calls":true,"previous_response_id":null,"prompt_cache_key":null,"prompt_cache_retention":null,"reasoning":{"effort":null,"summary":null},"service_tier":"default","store":true,"temperature":1.0,"text":{"format":{"type":"text"},"verbosity":"medium"},"tool_choice":"auto","tools":[{"type":"function","name":"get_weather","description":"Get weather","parameters":{"type":"object","properties":{"location":{"type":"string"}}},"strict":true}],"top_logprobs":0,"top_p":1.0,"truncation":"disabled","usage":{"input_tokens":64,"output_tokens":24,"total_tokens":88},"user":null,"safety_identifier":null,"frequency_penalty":0.0,"presence_penalty":0.0,"metadata":{}}"#;
const EMBEDDINGS_FIXTURE: &str = r#"{"object":"list","data":[{"object":"embedding","embedding":[0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,-0.1,-0.2,-0.3,-0.4,-0.5,-0.6,-0.7,-0.8],"index":0},{"object":"embedding","embedding":[0.8,0.7,0.6,0.5,0.4,0.3,0.2,0.1,-0.8,-0.7,-0.6,-0.5,-0.4,-0.3,-0.2,-0.1],"index":1}],"model":"m","usage":{"prompt_tokens":16,"total_tokens":16}}"#;
const RERANK_FIXTURE: &str = r#"{"results":[{"score":0.95,"document":"Paris is the capital of France.","index":0},{"score":0.12,"document":"Berlin is the capital of Germany.","index":1}],"model":"m","usage":{"prompt_tokens":24,"total_tokens":24},"object":"rerank","id":"rerank-1","created":1700000000}"#;
const GENERATE_FIXTURE: &str = r#"{"text":"Paris.","output_ids":[3681,13],"meta_info":{"id":"gen-1","finish_reason":{"type":"stop"},"prompt_tokens":6,"weight_version":"default","completion_tokens":2,"cached_tokens":0,"e2e_latency":0.015}}"#;
const CLASSIFY_FIXTURE: &str = r#"{"id":"classify-1","object":"list","created":1700000000,"model":"m","data":[{"index":0,"label":"POSITIVE","probs":[0.03,0.97],"num_classes":2}],"usage":{"prompt_tokens":5,"total_tokens":5}}"#;
const TOKENIZE_FIXTURE: &str = r#"{"tokens":[9906,11,1917],"count":3,"char_count":12}"#;
const DECISIONS_FIXTURE: &str = r#"{"model":"m","answers":[{"type":"predicate","name":"positive","probability":0.97}],"usage":{"input_tokens":12,"output_tokens":1,"total_tokens":13,"input_tokens_details":{"cached_tokens":0,"cache_write_tokens":0},"output_tokens_details":{"reasoning_tokens":0}}}"#;
const SYSTEMONE_FIXTURE: &str = r#"{"model":"m","answers":{"urgent":{"type":"noul","noul":0.85}},"usage":{"input_tokens":14,"output_tokens":1}}"#;
const REALTIME_SESSION_FIXTURE: &str = r#"{"client_secret":{"value":"ek_test_1","expires_at":1700000060},"type":"realtime","model":"m","output_modalities":["audio","text"]}"#;
const ERROR_FIXTURE: &str = r#"{"error":{"message":"Missing required parameter: model","type":"invalid_request_error","param":"model","code":"missing_required_parameter"}}"#;
const CHAT_CHUNK_FIXTURE: &str = r#"{"id":"chatcmpl-stream-1","object":"chat.completion.chunk","created":1700000000,"model":"m","choices":[{"index":0,"delta":{"content":"Hello"},"logprobs":null,"finish_reason":null}]}"#;
const COMPLETION_CHUNK_FIXTURE: &str = r#"{"id":"cmpl-stream-1","object":"text_completion","created":1700000000,"choices":[{"text":"Hello","index":0,"logprobs":null,"finish_reason":null}],"model":"m"}"#;
const MESSAGES_DELTA_FIXTURE: &str =
    r#"{"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"Hello"}}"#;
const RESPONSES_OUTPUT_ITEM_FIXTURE: &str = r#"{"type":"message","id":"msg_01","role":"assistant","status":"completed","content":[{"type":"output_text","text":"Hello! How can I help you today?","annotations":[]}]}"#;
const INTERACTIONS_DELTA_FIXTURE: &str =
    r#"{"event_type":"content.delta","index":0,"delta":{"type":"text","text":"Hello"}}"#;

/// Deserializes `json` into `T` once outside the timed loop, warms a single
/// reusable `Vec<u8>` buffer, and times `serde_json::to_writer` per call.
fn bench_write<T>(group: &mut BenchmarkGroup<'_, WallTime>, family: &str, json: &str)
where
    T: DeserializeOwned + Serialize,
{
    let value: T = serde_json::from_str(json)
        .map_err(|err| format!("write/{family}: {err}"))
        .expect("recorded response fixture deserializes");
    group.bench_function(family, |b| {
        let mut buf = Vec::with_capacity(4096);
        serde_json::to_writer(&mut buf, &value).expect("warm response serialization succeeds");
        assert!(!buf.is_empty(), "serialized response must be non-empty");
        b.iter(|| {
            buf.clear();
            serde_json::to_writer(&mut buf, black_box(&value))
                .expect("recorded response serializes");
            black_box(buf.len())
        });
    });
}

fn bench_write_all(c: &mut Criterion) {
    let mut group = c.benchmark_group("write");

    bench_write::<ChatCompletionResponse>(&mut group, "chat", CHAT_FIXTURE);
    bench_write::<ChatCompletionResponse>(&mut group, "chat-tools", CHAT_TOOLS_FIXTURE);
    bench_write::<CompletionResponse>(&mut group, "completion", COMPLETION_FIXTURE);
    bench_write::<Message>(&mut group, "messages", MESSAGES_FIXTURE);
    bench_write::<Message>(&mut group, "messages-tools", MESSAGES_TOOLS_FIXTURE);
    bench_write::<ResponsesResponse>(&mut group, "responses", RESPONSES_FIXTURE);
    bench_write::<ResponsesResponse>(&mut group, "responses-tools", RESPONSES_TOOLS_FIXTURE);
    bench_write::<EmbeddingResponse>(&mut group, "embeddings", EMBEDDINGS_FIXTURE);
    bench_write::<RerankResponse>(&mut group, "rerank", RERANK_FIXTURE);
    bench_write::<GenerateResponse>(&mut group, "generate", GENERATE_FIXTURE);
    bench_write::<ClassifyResponse>(&mut group, "classify", CLASSIFY_FIXTURE);
    bench_write::<TokenizeResponse>(&mut group, "tokenize", TOKENIZE_FIXTURE);
    bench_write::<DecisionResponse>(&mut group, "decisions", DECISIONS_FIXTURE);
    bench_write::<SystemOneResponse>(&mut group, "systemone", SYSTEMONE_FIXTURE);
    bench_write::<RealtimeSessionCreateResponse>(
        &mut group,
        "realtime-session",
        REALTIME_SESSION_FIXTURE,
    );
    bench_write::<ErrorResponse>(&mut group, "error", ERROR_FIXTURE);

    bench_write::<ChatCompletionStreamResponse>(&mut group, "chat-chunk", CHAT_CHUNK_FIXTURE);
    bench_write::<CompletionStreamResponse>(
        &mut group,
        "completion-chunk",
        COMPLETION_CHUNK_FIXTURE,
    );
    bench_write::<MessageStreamEvent>(&mut group, "messages-delta", MESSAGES_DELTA_FIXTURE);
    bench_write::<ResponseOutputItem>(
        &mut group,
        "responses-output-item",
        RESPONSES_OUTPUT_ITEM_FIXTURE,
    );
    bench_write::<InteractionStreamEvent>(
        &mut group,
        "interactions-delta",
        INTERACTIONS_DELTA_FIXTURE,
    );

    group.finish();
}

criterion_group!(benches, bench_write_all);
criterion_main!(benches);
