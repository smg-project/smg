//! Through a prefill/decode pair the stream task starts only after the decode side exists, so a
//! clock the task starts itself reads the prefill time away; routes anchor time to first token and
//! generation duration at the prefill dispatch.
use std::{future::Future, time::Duration};

use openai_protocol::{
    chat::ChatCompletionRequest, completion::CompletionRequest, generate::GenerateRequest,
};
use smg_grpc_client::vllm_engine::proto;
use tokio::task::JoinHandle;

use super::{
    super::*,
    eof::{
        chunk, complete, messages_spec, processor, response_processor, runtime, scripted_stream,
        CharacterTokenizer,
    },
};
use crate::{
    middleware::RequestStarted,
    observability::metrics::{
        test_support::render_with_recorder, DISPATCH_WAIT_AFTER_BODY_SECONDS, DISPATCH_WAIT_SECONDS,
    },
    routers::grpc::context::ExecutionResult,
};

const MODEL: &str = "pd-anchor-test";
const PREFILL_OFFSET: Duration = Duration::from_millis(300);
const DECODE_OFFSET: Duration = Duration::from_millis(100);
const DISPATCH_WAIT: Duration = Duration::from_millis(40);

fn dispatched_at(result: &ExecutionResult) -> Instant {
    match result {
        ExecutionResult::Single { dispatch_start, .. } => *dispatch_start,
        ExecutionResult::PrefillDecode { pd_timing, .. } => pd_timing.prefill_start,
        ExecutionResult::Batch { .. } | ExecutionResult::Embedding { .. } => {
            panic!("a case stamps one dispatch or one pair")
        }
    }
}

fn entered_before(dispatched: Instant) -> RequestStarted {
    let entered = dispatched
        .checked_sub(DISPATCH_WAIT)
        .expect("the process is older than the wait");
    RequestStarted::at(entered)
}

trait Entered: Future + Sized {
    fn entered(self, at: RequestStarted) -> impl Future<Output = Self::Output> {
        at.scope(self)
    }
}

impl<F: Future> Entered for F {}

fn dispatch() -> context::DispatchMetadata {
    context::DispatchMetadata {
        request_id: "pd-anchor".to_string(),
        model: MODEL.to_string(),
        created: 1,
        weight_version: None,
        selection: None,
        span: Span::none(),
    }
}

fn pd_timing(prefill_offset: Duration) -> context::PdTiming {
    let now = Instant::now();
    let before = |offset: Duration| {
        now.checked_sub(offset)
            .expect("the process is older than the offset")
    };
    context::PdTiming {
        prefill_start: before(prefill_offset),
        decode_sent: before(DECODE_OFFSET),
        runtime: "test",
    }
}

async fn pd_result(
    decode_frames: Vec<proto::GenerateResponse>,
    prefill_offset: Duration,
) -> (ExecutionResult, Vec<JoinHandle<()>>) {
    let (prefill, prefill_server) = scripted_stream(vec![complete(0, "stop")], "0").await;
    let (decode, decode_server) = scripted_stream(decode_frames, "0").await;
    let result = ExecutionResult::PrefillDecode {
        prefill,
        decode: Box::new(decode),
        prefill_guards: vec![None],
        pd_timing: pd_timing(prefill_offset),
        prefill_input_logprobs: None,
    };
    (result, vec![prefill_server, decode_server])
}

fn text_frames() -> Vec<proto::GenerateResponse> {
    vec![chunk(0, "hi"), complete(0, "stop")]
}

fn chat_request() -> ChatCompletionRequest {
    serde_json::from_value(json!({"model": MODEL, "messages": [], "stream": true}))
        .expect("chat request")
}

fn completion_spec(prompt: Value) -> CompletionResponseSpec {
    let request: CompletionRequest =
        serde_json::from_value(json!({"model": MODEL, "prompt": prompt, "stream": true}))
            .expect("completion request");
    CompletionResponseSpec::new(&request, Vec::new())
}

fn generate_spec() -> GenerateResponseSpec {
    let request: GenerateRequest =
        serde_json::from_value(json!({"model": MODEL, "text": "test", "stream": true}))
            .expect("generate request");
    GenerateResponseSpec::from(&request)
}

fn source(endpoint: &'static str) -> utils::StreamSource {
    utils::StreamSource::new(None, &dispatch(), endpoint)
}

async fn read_to_end(response: Response) {
    let status = response.status();
    let body = axum::body::to_bytes(response.into_body(), 1 << 20)
        .await
        .expect("the stream's body");
    let body = String::from_utf8(body.to_vec()).expect("UTF-8 SSE");
    assert_eq!(status, http::StatusCode::OK, "{body}");
    assert!(
        !body.contains("\"error\""),
        "the stream completes without an error event: {body}"
    );
}

fn render_after<F, Fut>(case: F) -> String
where
    F: FnOnce() -> Fut,
    Fut: Future<Output = Vec<JoinHandle<()>>>,
{
    let rt = runtime();
    render_with_recorder(|| {
        for server in rt.block_on(case()) {
            server.abort();
        }
    })
}

#[expect(
    clippy::print_stderr,
    reason = "the measured anchors are the evidence this suite produces"
)]
fn report(route: &str, readings: &str) {
    eprintln!("pd anchor ({route}): {readings}");
}

fn sample(rendered: &str, family: &str, field: &str, label: &str) -> Option<f64> {
    let prefix = format!("{family}_{field}{{");
    rendered
        .lines()
        .find(|line| line.starts_with(&prefix) && line.contains(label))
        .and_then(|line| line.rsplit(' ').next())
        .and_then(|value| value.parse().ok())
}

fn count_labels<'a>(rendered: &'a str, family: &str, label: &str) -> Option<&'a str> {
    let prefix = format!("{family}_count{{");
    rendered
        .lines()
        .find(|line| line.starts_with(&prefix) && line.contains(label))
        .and_then(|line| line.strip_prefix(&prefix))
        .and_then(|rest| rest.split('}').next())
}

fn assert_stream_anchor(rendered: &str, route: &str, endpoint: &'static str) {
    let label = format!("endpoint=\"{endpoint}\"");
    let count = sample(rendered, "smg_router_ttft_seconds", "count", &label);
    let ttft = sample(rendered, "smg_router_ttft_seconds", "sum", &label);
    let generation = sample(
        rendered,
        "smg_router_generation_duration_seconds",
        "sum",
        &label,
    );
    let (Some(count), Some(ttft), Some(generation)) = (count, ttft, generation) else {
        panic!("{endpoint}: the stream metrics are missing:\n{rendered}");
    };
    report(
        route,
        &format!("router ttft={ttft} s generation={generation} s records={count}"),
    );
    assert_eq!(count, 1.0, "{endpoint}: one TTFT record:\n{rendered}");
    let floor = PREFILL_OFFSET.as_secs_f64();
    assert!(
        ttft >= floor,
        "{endpoint}: TTFT {ttft} s anchors after dispatch ({floor} s before)"
    );
    assert!(
        generation >= ttft,
        "{endpoint}: generation duration {generation} s shares the TTFT's base ({ttft} s)"
    );
    let waits = sample(rendered, DISPATCH_WAIT_SECONDS, "count", &label);
    let wait = sample(rendered, DISPATCH_WAIT_SECONDS, "sum", &label);
    report(
        route,
        &format!("dispatch wait={wait:?} s records={waits:?}"),
    );
    assert_eq!(
        waits,
        Some(1.0),
        "{endpoint}: one dispatch wait, as there is one TTFT:\n{rendered}"
    );
    assert_eq!(
        count_labels(rendered, DISPATCH_WAIT_SECONDS, &label),
        count_labels(rendered, "smg_router_ttft_seconds", &label),
        "{endpoint}: the dispatch wait carries the TTFT's labels:\n{rendered}"
    );
    let wait = wait.expect("the dispatch wait");
    assert!(
        (wait - DISPATCH_WAIT.as_secs_f64()).abs() < 1e-9,
        "{endpoint}: dispatch wait {wait} s is the time from the entry stamp to the dispatch ({DISPATCH_WAIT:?})"
    );
}

fn assert_pd_pair(rendered: &str, route: &str, records: f64, prefill_offsets: Duration) {
    let label = "runtime=\"test\"";
    let count = |family: &str| sample(rendered, family, "count", label);
    let sum = |family: &str| sample(rendered, family, "sum", label);
    report(
        route,
        &format!(
            "pd ttft={:?} s decode ttft={:?} s records={:?}",
            sum("smg_pd_ttft_seconds"),
            sum("smg_pd_decode_ttft_seconds"),
            count("smg_pd_ttft_seconds")
        ),
    );
    assert_eq!(
        count("smg_pd_ttft_seconds"),
        Some(records),
        "the PD TTFT records:\n{rendered}"
    );
    assert_eq!(
        count("smg_pd_decode_ttft_seconds"),
        Some(records),
        "the PD decode TTFT records:\n{rendered}"
    );
    let ttft = sum("smg_pd_ttft_seconds").expect("the PD TTFT");
    let decode = sum("smg_pd_decode_ttft_seconds").expect("the PD decode TTFT");
    assert!(
        ttft >= prefill_offsets.as_secs_f64(),
        "PD TTFT {ttft} s over {records} records, prefill offsets {prefill_offsets:?}"
    );
    assert!(
        decode >= records * DECODE_OFFSET.as_secs_f64(),
        "PD decode TTFT {decode} s over {records} records, decode offset {DECODE_OFFSET:?}"
    );
    assert!(
        ttft > decode,
        "the end-to-end PD TTFT {ttft} s exceeds the decode phase {decode} s"
    );
}

#[test]
fn a_pd_chat_stream_anchors_at_the_prefill_dispatch() {
    let rendered = render_after(|| async {
        let (result, servers) = pd_result(text_frames(), PREFILL_OFFSET).await;
        let entered = entered_before(dispatched_at(&result));
        let response = Arc::new(processor())
            .process_streaming_response(
                result,
                ChatResponseSpec::from(&chat_request()),
                dispatch(),
                Arc::new(CharacterTokenizer::default()),
                false,
                None,
                None,
                source(metrics_labels::ENDPOINT_CHAT),
            )
            .entered(entered)
            .await;
        read_to_end(response).await;
        servers
    });
    assert_stream_anchor(&rendered, "chat", metrics_labels::ENDPOINT_CHAT);
    assert_pd_pair(&rendered, "chat", 1.0, PREFILL_OFFSET);
}

#[test]
fn a_pd_messages_stream_anchors_at_the_prefill_dispatch() {
    let rendered = render_after(|| async {
        let (result, servers) = pd_result(text_frames(), PREFILL_OFFSET).await;
        let entered = entered_before(dispatched_at(&result));
        let response = Arc::new(processor())
            .process_messages_streaming_response(
                result,
                messages_spec(false),
                dispatch(),
                Arc::new(CharacterTokenizer::default()),
                false,
                None,
                None,
                source(metrics_labels::ENDPOINT_MESSAGES),
            )
            .entered(entered)
            .await;
        read_to_end(response).await;
        servers
    });
    assert_stream_anchor(&rendered, "messages", metrics_labels::ENDPOINT_MESSAGES);
    assert_pd_pair(&rendered, "messages", 1.0, PREFILL_OFFSET);
}

#[test]
fn a_pd_completion_stream_anchors_at_the_prefill_dispatch() {
    let rendered = render_after(|| async {
        let (result, servers) = pd_result(text_frames(), PREFILL_OFFSET).await;
        let entered = entered_before(dispatched_at(&result));
        let response = Arc::new(processor())
            .process_completion_streaming_response(
                result,
                completion_spec(json!("test")),
                dispatch(),
                Arc::new(CharacterTokenizer::default()),
                None,
                None,
                source(metrics_labels::ENDPOINT_COMPLETIONS),
            )
            .entered(entered)
            .await;
        read_to_end(response).await;
        servers
    });
    assert_stream_anchor(
        &rendered,
        "completions",
        metrics_labels::ENDPOINT_COMPLETIONS,
    );
    assert_pd_pair(&rendered, "completions", 1.0, PREFILL_OFFSET);
}

#[test]
fn a_batched_pd_completion_stream_anchors_at_its_earliest_prefill_dispatch() {
    let later = PREFILL_OFFSET - Duration::from_millis(100);
    let rendered = render_after(|| async {
        let (first, mut servers) = pd_result(text_frames(), PREFILL_OFFSET).await;
        let (second, more) = pd_result(text_frames(), later).await;
        servers.extend(more);
        // The first pair's prefill is the earliest of the batch.
        let entered = entered_before(dispatched_at(&first));
        let response = Arc::new(processor())
            .process_completion_streaming_response(
                ExecutionResult::Batch {
                    results: vec![first, second],
                },
                completion_spec(json!(["one", "two"])),
                dispatch(),
                Arc::new(CharacterTokenizer::default()),
                None,
                None,
                source(metrics_labels::ENDPOINT_COMPLETIONS),
            )
            .entered(entered)
            .await;
        read_to_end(response).await;
        servers
    });
    assert_stream_anchor(
        &rendered,
        "batched completions",
        metrics_labels::ENDPOINT_COMPLETIONS,
    );
    assert_pd_pair(
        &rendered,
        "batched completions",
        2.0,
        PREFILL_OFFSET + later,
    );
}

#[test]
fn a_pd_generate_stream_anchors_at_the_prefill_dispatch() {
    let rendered = render_after(|| async {
        let (result, servers) = pd_result(text_frames(), PREFILL_OFFSET).await;
        let entered = entered_before(dispatched_at(&result));
        let response = Arc::new(processor())
            .process_streaming_generate(
                result,
                generate_spec(),
                dispatch(),
                Arc::new(CharacterTokenizer::default()),
                None,
                None,
                source(metrics_labels::ENDPOINT_GENERATE),
            )
            .entered(entered)
            .await;
        read_to_end(response).await;
        servers
    });
    assert_stream_anchor(&rendered, "generate", metrics_labels::ENDPOINT_GENERATE);
    assert_pd_pair(&rendered, "generate", 1.0, PREFILL_OFFSET);
}

#[test]
fn a_batched_single_completion_stream_anchors_at_its_earliest_dispatch() {
    let rendered = render_after(|| async {
        let (first, first_server) = scripted_stream(text_frames(), "0").await;
        let (second, second_server) = scripted_stream(text_frames(), "0").await;
        let timing = pd_timing(PREFILL_OFFSET);
        let entered = entered_before(timing.prefill_start);
        let response = Arc::new(processor())
            .process_completion_streaming_response(
                ExecutionResult::Batch {
                    results: vec![
                        ExecutionResult::Single {
                            stream: first,
                            dispatch_start: timing.decode_sent,
                        },
                        ExecutionResult::Single {
                            stream: second,
                            dispatch_start: timing.prefill_start,
                        },
                    ],
                },
                completion_spec(json!(["one", "two"])),
                dispatch(),
                Arc::new(CharacterTokenizer::default()),
                None,
                None,
                source(metrics_labels::ENDPOINT_COMPLETIONS),
            )
            .entered(entered)
            .await;
        read_to_end(response).await;
        vec![first_server, second_server]
    });
    assert_stream_anchor(
        &rendered,
        "batched single completions",
        metrics_labels::ENDPOINT_COMPLETIONS,
    );
}

async fn single_result(
    frames: Vec<proto::GenerateResponse>,
) -> (ExecutionResult, Vec<JoinHandle<()>>) {
    let (stream, server) = scripted_stream(frames, "0").await;
    let result = ExecutionResult::Single {
        stream,
        dispatch_start: pd_timing(PREFILL_OFFSET).prefill_start,
    };
    (result, vec![server])
}

#[test]
fn a_single_chat_stream_records_its_dispatch_wait_with_its_ttft() {
    let rendered = render_after(|| async {
        let (result, servers) = single_result(text_frames()).await;
        let entered = entered_before(dispatched_at(&result));
        let response = Arc::new(processor())
            .process_streaming_response(
                result,
                ChatResponseSpec::from(&chat_request()),
                dispatch(),
                Arc::new(CharacterTokenizer::default()),
                false,
                None,
                None,
                source(metrics_labels::ENDPOINT_CHAT),
            )
            .entered(entered)
            .await;
        read_to_end(response).await;
        servers
    });
    assert_stream_anchor(&rendered, "single chat", metrics_labels::ENDPOINT_CHAT);
}

#[test]
fn a_single_messages_stream_records_its_dispatch_wait_with_its_ttft() {
    let rendered = render_after(|| async {
        let (result, servers) = single_result(text_frames()).await;
        let entered = entered_before(dispatched_at(&result));
        let response = Arc::new(processor())
            .process_messages_streaming_response(
                result,
                messages_spec(false),
                dispatch(),
                Arc::new(CharacterTokenizer::default()),
                false,
                None,
                None,
                source(metrics_labels::ENDPOINT_MESSAGES),
            )
            .entered(entered)
            .await;
        read_to_end(response).await;
        servers
    });
    assert_stream_anchor(
        &rendered,
        "single messages",
        metrics_labels::ENDPOINT_MESSAGES,
    );
}

#[test]
fn a_single_generate_stream_records_its_dispatch_wait_with_its_ttft() {
    let rendered = render_after(|| async {
        let (result, servers) = single_result(text_frames()).await;
        let entered = entered_before(dispatched_at(&result));
        let response = Arc::new(processor())
            .process_streaming_generate(
                result,
                generate_spec(),
                dispatch(),
                Arc::new(CharacterTokenizer::default()),
                None,
                None,
                source(metrics_labels::ENDPOINT_GENERATE),
            )
            .entered(entered)
            .await;
        read_to_end(response).await;
        servers
    });
    assert_stream_anchor(
        &rendered,
        "single generate",
        metrics_labels::ENDPOINT_GENERATE,
    );
}

#[test]
fn a_stream_outside_an_entry_stamp_records_its_ttft_and_no_dispatch_wait() {
    let rendered = render_after(|| async {
        let (result, servers) = single_result(text_frames()).await;
        let response = Arc::new(processor())
            .process_streaming_response(
                result,
                ChatResponseSpec::from(&chat_request()),
                dispatch(),
                Arc::new(CharacterTokenizer::default()),
                false,
                None,
                None,
                source(metrics_labels::ENDPOINT_CHAT),
            )
            .await;
        read_to_end(response).await;
        servers
    });
    let label = format!("endpoint=\"{}\"", metrics_labels::ENDPOINT_CHAT);
    assert_eq!(
        sample(&rendered, "smg_router_ttft_seconds", "count", &label),
        Some(1.0),
        "{rendered}"
    );
    assert_eq!(
        sample(&rendered, DISPATCH_WAIT_SECONDS, "count", &label),
        None,
        "{rendered}"
    );
}

#[test]
fn the_dispatch_wait_is_read_at_the_stream_s_entry_not_where_it_is_recorded() {
    let rendered = render_after(|| async {
        let (result, servers) = single_result(text_frames()).await;
        let entered = entered_before(dispatched_at(&result));
        let response = Arc::new(processor())
            .process_streaming_response(
                result,
                ChatResponseSpec::from(&chat_request()),
                dispatch(),
                Arc::new(CharacterTokenizer::default()),
                false,
                None,
                None,
                source(metrics_labels::ENDPOINT_CHAT),
            )
            .entered(entered)
            .await;
        read_to_end(response).entered(RequestStarted::now()).await;
        servers
    });
    assert_stream_anchor(&rendered, "single chat", metrics_labels::ENDPOINT_CHAT);
}

async fn collected_chat(result: ExecutionResult) {
    let tokenizer: Arc<dyn Tokenizer> = Arc::new(CharacterTokenizer::default());
    let mut decoder = utils::create_stop_decoder(&tokenizer, None, None, false, false, false);
    response_processor()
        .process_non_streaming_chat_response(
            result,
            ChatResponseSpec::from(&chat_request()),
            dispatch(),
            tokenizer,
            &mut decoder,
            false,
        )
        .await
        .unwrap_or_else(|response| panic!("{}", response.status()));
}

fn assert_collected_anchor(rendered: &str, route: &str) {
    let label = format!("endpoint=\"{}\"", metrics_labels::ENDPOINT_CHAT);
    let generation_family = "smg_router_generation_duration_seconds";
    let generation = sample(rendered, generation_family, "sum", &label);
    let waits = sample(rendered, DISPATCH_WAIT_SECONDS, "count", &label);
    let wait = sample(rendered, DISPATCH_WAIT_SECONDS, "sum", &label);
    report(
        route,
        &format!("generation={generation:?} s dispatch wait={wait:?} s records={waits:?}"),
    );
    assert_eq!(
        sample(rendered, generation_family, "count", &label),
        Some(1.0),
        "one generation record:\n{rendered}"
    );
    let generation = generation.expect("the generation duration");
    let floor = PREFILL_OFFSET.as_secs_f64();
    assert!(
        generation >= floor,
        "generation duration {generation} s anchors at the dispatch ({floor} s before)"
    );
    assert_eq!(
        sample(rendered, "smg_router_ttft_seconds", "count", &label),
        None,
        "a collected answer shows no first token:\n{rendered}"
    );
    assert_eq!(waits, Some(1.0), "one dispatch wait:\n{rendered}");
    assert_eq!(
        count_labels(rendered, DISPATCH_WAIT_SECONDS, &label),
        count_labels(rendered, generation_family, &label),
        "the dispatch wait carries the generation record's labels:\n{rendered}"
    );
    let wait = wait.expect("the dispatch wait");
    assert!(
        (wait - DISPATCH_WAIT.as_secs_f64()).abs() < 1e-9,
        "dispatch wait {wait} s is the time from the entry stamp to the dispatch ({DISPATCH_WAIT:?})"
    );
}

#[test]
fn a_collected_chat_answer_records_its_dispatch_wait_and_no_ttft() {
    let rendered = render_after(|| async {
        let (result, servers) = single_result(text_frames()).await;
        let entered = entered_before(dispatched_at(&result));
        collected_chat(result).entered(entered).await;
        servers
    });
    assert_collected_anchor(&rendered, "single collected chat");
}

#[test]
fn a_pd_collected_chat_answer_records_its_wait_ahead_of_the_prefill_dispatch() {
    let rendered = render_after(|| async {
        let (result, servers) = pd_result(text_frames(), PREFILL_OFFSET).await;
        let entered = entered_before(dispatched_at(&result));
        collected_chat(result).entered(entered).await;
        servers
    });
    assert_collected_anchor(&rendered, "collected chat");
}

#[test]
fn a_collected_answer_outside_an_entry_stamp_records_no_dispatch_wait() {
    let rendered = render_after(|| async {
        let (result, servers) = single_result(text_frames()).await;
        collected_chat(result).await;
        servers
    });
    let label = format!("endpoint=\"{}\"", metrics_labels::ENDPOINT_CHAT);
    assert_eq!(
        sample(
            &rendered,
            "smg_router_generation_duration_seconds",
            "count",
            &label
        ),
        Some(1.0),
        "{rendered}"
    );
    assert_eq!(
        sample(&rendered, DISPATCH_WAIT_SECONDS, "count", &label),
        None,
        "{rendered}"
    );
}

const WAIT_AFTER_BODY: Duration = Duration::from_millis(15);

fn entered_and_read_before(dispatched: Instant) -> RequestStarted {
    entered_before(dispatched).with_upload_wait(DISPATCH_WAIT - WAIT_AFTER_BODY)
}

fn assert_both_waits(rendered: &str, route: &str, after_body: Duration) {
    let label = format!("endpoint=\"{}\"", metrics_labels::ENDPOINT_CHAT);
    for (family, expected) in [
        (DISPATCH_WAIT_SECONDS, DISPATCH_WAIT),
        (DISPATCH_WAIT_AFTER_BODY_SECONDS, after_body),
    ] {
        assert_eq!(
            sample(rendered, family, "count", &label),
            Some(1.0),
            "{route}: one record of {family}; rendered:\n{rendered}"
        );
        let wait = sample(rendered, family, "sum", &label).unwrap_or(f64::NAN);
        assert!(
            (wait - expected.as_secs_f64()).abs() < 1e-9,
            "{route}: {family} reads {wait} s, not {expected:?}"
        );
    }
    assert_eq!(
        count_labels(rendered, DISPATCH_WAIT_AFTER_BODY_SECONDS, &label),
        count_labels(rendered, DISPATCH_WAIT_SECONDS, &label),
        "{route}: the two families carry one label set"
    );
}

async fn streamed_chat(result: ExecutionResult, entered: RequestStarted) {
    let response = Arc::new(processor())
        .process_streaming_response(
            result,
            ChatResponseSpec::from(&chat_request()),
            dispatch(),
            Arc::new(CharacterTokenizer::default()),
            false,
            None,
            None,
            source(metrics_labels::ENDPOINT_CHAT),
        )
        .entered(entered)
        .await;
    read_to_end(response).await;
}

#[test]
fn a_stream_records_its_wait_after_the_body_beside_its_dispatch_wait() {
    let rendered = render_after(|| async {
        let (result, servers) = single_result(text_frames()).await;
        let entered = entered_and_read_before(dispatched_at(&result));
        streamed_chat(result, entered).await;
        servers
    });
    assert_both_waits(&rendered, "single chat", WAIT_AFTER_BODY);
}

#[test]
fn a_collected_answer_records_its_wait_after_the_body_beside_its_dispatch_wait() {
    let rendered = render_after(|| async {
        let (result, servers) = single_result(text_frames()).await;
        let entered = entered_and_read_before(dispatched_at(&result));
        collected_chat(result).entered(entered).await;
        servers
    });
    assert_both_waits(&rendered, "single collected chat", WAIT_AFTER_BODY);
}

#[test]
fn a_stamp_with_no_upload_wait_reads_the_same_in_both_waits() {
    let rendered = render_after(|| async {
        let (result, servers) = single_result(text_frames()).await;
        let entered = entered_before(dispatched_at(&result));
        streamed_chat(result, entered).await;
        servers
    });
    assert_both_waits(&rendered, "single chat, no body end", DISPATCH_WAIT);
}
