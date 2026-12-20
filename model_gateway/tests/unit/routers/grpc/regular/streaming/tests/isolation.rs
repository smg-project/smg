use std::{
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc,
    },
    time::Duration,
};

use axum::{
    body::{to_bytes, Body},
    http::StatusCode,
};
use llm_tokenizer::StopSequenceConfig;
use serde_json::Value;
use smg_grpc_client::vllm_engine::proto;
use symphony::{formats::qwen3, CallSyntax};

use super::{
    super::*,
    completion_failure::CountsDecodedTokens,
    eof::{chat_spec, chunk, complete, dispatch, processor, scripted_stream, CharacterTokenizer},
    symphony_chat::{assigned, assigned_message, scraped, series_line},
};
use crate::routers::{
    common::retry::is_retryable_response,
    grpc::{
        regular::processor::ResponseProcessor,
        utils::isolation::{arm_test_trap, READER_PANICKED_CODE},
    },
};

const MARKER: &str = "TRAP-7f3a-READER";
const PROMPT: &str = "<|im_start|>assistant\n";

fn output() -> String {
    format!("Hello {MARKER} world")
}

fn whole(text: &str) -> proto::GenerateResponse {
    let mut frame = complete(0, "stop");
    if let Some(proto::generate_response::Response::Complete(complete)) = &mut frame.response {
        complete.output_ids = text.chars().map(u32::from).collect();
        complete.completion_tokens = complete.output_ids.len() as u32;
    }
    frame
}

async fn sse_payloads(body: Body) -> Vec<String> {
    let bytes = tokio::time::timeout(Duration::from_secs(5), to_bytes(body, 1 << 20))
        .await
        .expect("the body ends in time")
        .expect("the body");
    let text = String::from_utf8(bytes.to_vec()).expect("text");
    text.split("\n\n")
        .filter_map(|event| {
            event
                .lines()
                .find_map(|line| line.strip_prefix("data: "))
                .map(str::to_string)
        })
        .collect()
}

async fn reader_panicked_body(response: Response) -> Value {
    assert_eq!(response.status(), StatusCode::INTERNAL_SERVER_ERROR);
    assert!(
        !is_retryable_response(&response),
        "a panic is never retried"
    );
    let bytes = to_bytes(response.into_body(), 65536)
        .await
        .expect("the body");
    let body: Value = serde_json::from_slice(&bytes).expect("a JSON body");
    assert_eq!(body["error"]["code"], READER_PANICKED_CODE, "{body}");
    assert_eq!(
        body["error"]["message"], "the gateway's reader of the response panicked",
        "{body}"
    );
    body
}

fn whole_reader() -> ResponseProcessor {
    ResponseProcessor::new()
}

fn assert_counted_once(scrape: &str) {
    let outputs = series_line(
        scrape,
        "smg_symphony_outputs_total",
        &["table=\"qwen3\"", "outcome=\"panicked\""],
    )
    .unwrap_or_else(|| panic!("the panicked outcome:\n{scrape}"));
    assert!(outputs.ends_with(" 1"), "{outputs}");
}

#[tokio::test]
async fn a_reader_panic_ends_the_chat_stream_with_an_error_event_and_done() {
    use crate::observability::logging::test_support::every_line;
    let logs = every_line();
    arm_test_trap(MARKER);
    let (stream, server) =
        scripted_stream(vec![chunk(0, &output()), complete(0, "stop")], "0").await;
    let dispatch = dispatch();
    let source = utils::StreamSource::new(None, &dispatch, metrics_labels::ENDPOINT_CHAT);
    let (payloads, scrape) = scraped(async {
        let response = Arc::new(processor())
            .process_streaming_response(
                context::ExecutionResult::Single {
                    stream,
                    dispatch_start: Instant::now(),
                },
                assigned(chat_spec(true), qwen3(CallSyntax::Json), PROMPT),
                dispatch,
                Arc::new(CharacterTokenizer::default()),
                false,
                None,
                None,
                source,
            )
            .await;
        assert_eq!(response.status(), StatusCode::OK);
        sse_payloads(response.into_body()).await
    })
    .await;
    server.abort();
    let [.., error, done] = payloads.as_slice() else {
        panic!("two terminal frames: {payloads:?}");
    };
    assert_eq!(done.trim(), "[DONE]");
    let error: Value = serde_json::from_str(error).expect("the error event");
    assert_eq!(error["error"]["type"], "internal_error", "{error}");
    assert_eq!(error["error"]["code"], READER_PANICKED_CODE, "{error}");
    assert_eq!(
        error["error"]["message"], "the gateway's reader of the response panicked",
        "{error}"
    );
    assert_counted_once(&scrape);
    assert!(logs.contain("The response's reader panicked; the request ends with an error"));
    assert!(logs.contain("request_id=\"chatcmpl-eof\""));
    assert!(logs.contain("table=\"qwen3\""));
    assert!(logs.contain("panic.message="));
    // The marker is quoted in the trap's own message, and quoted spans are
    // elided from the line.
    assert!(!logs.contain(MARKER));
}

#[tokio::test]
async fn a_reader_panic_answers_the_whole_chat_with_a_500_under_its_code() {
    use crate::observability::logging::test_support::every_line;
    let logs = every_line();
    arm_test_trap(MARKER);
    let (stream, server) = scripted_stream(vec![whole(&output())], "0").await;
    let tokenizer: Arc<dyn Tokenizer> = Arc::new(CharacterTokenizer::default());
    let mut decoder =
        StopSequenceDecoder::new(tokenizer.clone(), StopSequenceConfig::default(), false);
    let (result, scrape) = scraped(whole_reader().process_non_streaming_chat_response(
        context::ExecutionResult::Single {
            stream,
            dispatch_start: Instant::now(),
        },
        assigned(chat_spec(true), qwen3(CallSyntax::Json), PROMPT),
        dispatch(),
        tokenizer,
        &mut decoder,
        false,
    ))
    .await;
    server.abort();
    let response = match result {
        Ok((response, _)) => panic!("an answer: {response:?}"),
        Err(response) => response,
    };
    reader_panicked_body(response).await;
    assert_counted_once(&scrape);
    assert!(logs.contain("The response's reader panicked; the request ends with an error"));
    assert!(logs.contain("request_id=\"chatcmpl-eof\""));
    assert!(!logs.contain(MARKER));
}

#[tokio::test]
async fn a_reader_panic_ends_the_messages_stream_with_its_error_event() {
    use crate::observability::logging::test_support::every_line;
    let logs = every_line();
    arm_test_trap(MARKER);
    let (stream, server) =
        scripted_stream(vec![chunk(0, &output()), complete(0, "stop")], "0").await;
    let dispatch = dispatch();
    let source = utils::StreamSource::new(None, &dispatch, metrics_labels::ENDPOINT_MESSAGES);
    let (payloads, scrape) = scraped(async {
        let response = Arc::new(processor())
            .process_messages_streaming_response(
                context::ExecutionResult::Single {
                    stream,
                    dispatch_start: Instant::now(),
                },
                assigned_message(qwen3(CallSyntax::Json), PROMPT, false),
                dispatch,
                Arc::new(CharacterTokenizer::default()),
                false,
                None,
                None,
                source,
            )
            .await;
        assert_eq!(response.status(), StatusCode::OK);
        sse_payloads(response.into_body()).await
    })
    .await;
    server.abort();
    let last: Value =
        serde_json::from_str(payloads.last().expect("an event")).expect("the error event");
    assert_eq!(last["type"], "error", "{last}");
    assert_eq!(last["error"]["type"], "api_error", "{last}");
    assert_eq!(
        last["error"]["message"], "the gateway's reader of the response panicked",
        "{last}"
    );
    assert_counted_once(&scrape);
    assert!(logs.contain("panic.message="));
    assert!(!logs.contain(MARKER));
}

#[tokio::test]
async fn a_reader_panic_answers_the_whole_message_with_a_500_under_its_code() {
    arm_test_trap(MARKER);
    let (stream, server) = scripted_stream(vec![whole(&output())], "0").await;
    let tokenizer: Arc<dyn Tokenizer> = Arc::new(CharacterTokenizer::default());
    let mut decoder = utils::create_stop_decoder(&tokenizer, None, None, false, false, true);
    let (result, scrape) = scraped(whole_reader().process_non_streaming_messages_response(
        context::ExecutionResult::Single {
            stream,
            dispatch_start: Instant::now(),
        },
        assigned_message(qwen3(CallSyntax::Json), PROMPT, false),
        dispatch(),
        &mut decoder,
    ))
    .await;
    server.abort();
    let response = match result {
        Ok((message, _)) => panic!("a message with {:?}", message.content),
        Err(response) => response,
    };
    reader_panicked_body(response).await;
    assert_counted_once(&scrape);
}

#[tokio::test]
async fn a_reading_that_does_not_panic_is_untouched_by_the_isolation() {
    arm_test_trap(MARKER);
    let (stream, server) =
        scripted_stream(vec![chunk(0, "Hello world"), complete(0, "stop")], "0").await;
    let dispatch = dispatch();
    let source = utils::StreamSource::new(None, &dispatch, metrics_labels::ENDPOINT_CHAT);
    let response = Arc::new(processor())
        .process_streaming_response(
            context::ExecutionResult::Single {
                stream,
                dispatch_start: Instant::now(),
            },
            assigned(chat_spec(true), qwen3(CallSyntax::Json), PROMPT),
            dispatch,
            Arc::new(CharacterTokenizer::default()),
            false,
            None,
            None,
            source,
        )
        .await;
    let payloads = sse_payloads(response.into_body()).await;
    server.abort();
    assert_eq!(payloads.last().map(|s| s.trim()), Some("[DONE]"));
    let content: String = payloads
        .iter()
        .filter_map(|payload| serde_json::from_str::<Value>(payload).ok())
        .filter_map(|chunk| {
            chunk["choices"][0]["delta"]["content"]
                .as_str()
                .map(str::to_string)
        })
        .collect();
    assert_eq!(content, "Hello world");
    assert!(
        payloads
            .iter()
            .all(|payload| !payload.contains("\"error\"")),
        "{payloads:?}"
    );
}

#[tokio::test(flavor = "current_thread")]
async fn another_task_runs_while_a_long_whole_chat_answer_is_read() {
    const TOKENS: usize = 2_000;
    let counting = Arc::new(CountsDecodedTokens::default());
    let watched = Arc::clone(&counting);
    let partly = Arc::new(AtomicBool::new(false));
    let saw = Arc::clone(&partly);
    #[expect(
        clippy::disallowed_methods,
        reason = "the test aborts the task before it ends"
    )]
    let other = tokio::spawn(async move {
        loop {
            if (1..TOKENS).contains(&watched.decoded.load(Ordering::Relaxed)) {
                saw.store(true, Ordering::Relaxed);
            }
            tokio::task::yield_now().await;
        }
    });
    let (stream, server) = scripted_stream(vec![whole(&"a".repeat(TOKENS))], "0").await;
    let tokenizer: Arc<dyn Tokenizer> = counting;
    let mut decoder =
        StopSequenceDecoder::new(tokenizer.clone(), StopSequenceConfig::default(), false);
    let result = whole_reader()
        .process_non_streaming_chat_response(
            context::ExecutionResult::Single {
                stream,
                dispatch_start: Instant::now(),
            },
            assigned(chat_spec(true), qwen3(CallSyntax::Json), PROMPT),
            dispatch(),
            tokenizer,
            &mut decoder,
            false,
        )
        .await;
    other.abort();
    server.abort();
    let (response, _) = result.unwrap_or_else(|response| panic!("{}", response.status()));
    let answer = serde_json::to_value(&response).expect("an answer");
    assert_eq!(
        answer["choices"][0]["message"]["content"]
            .as_str()
            .map(str::len),
        Some(TOKENS)
    );
    assert!(
        partly.load(Ordering::Relaxed),
        "the read of a long answer held the thread to its end"
    );
}

#[tokio::test]
async fn a_whole_byte_fallback_answer_counts_thinking_without_replaying_its_tokens() {
    const THOUGHT: usize = 1_000;
    for character in ['a', '😀'] {
        let output = format!(
            "<think>\u{FFFD}{}</think>{}",
            character.to_string().repeat(THOUGHT - 1),
            "b".repeat(1_000)
        );
        let counting = Arc::new(CountsDecodedTokens::with_byte_fallback());
        let (stream, server) = scripted_stream(vec![whole(&output)], "0").await;
        let tokenizer: Arc<dyn Tokenizer> = counting.clone();
        let mut decoder =
            StopSequenceDecoder::new(tokenizer.clone(), StopSequenceConfig::default(), false);
        let result = ResponseProcessor::new()
            .process_non_streaming_chat_response(
                context::ExecutionResult::Single {
                    stream,
                    dispatch_start: Instant::now(),
                },
                chat_spec(false),
                dispatch(),
                tokenizer,
                &mut decoder,
                false,
            )
            .await;
        server.abort();
        let (response, _) = result.unwrap_or_else(|response| panic!("{}", response.status()));
        let answer = serde_json::to_value(&response).expect("an answer");
        assert_eq!(
            counting.eager.load(Ordering::Relaxed),
            0,
            "the reader already has the spans of the original tokens"
        );
        assert_eq!(
            answer["usage"]["completion_tokens_details"]["reasoning_tokens"], THOUGHT,
            "{answer}"
        );
    }
}

#[tokio::test(flavor = "current_thread")]
async fn another_task_runs_while_a_long_whole_message_is_read() {
    const TOKENS: usize = 2_000;
    let counting = Arc::new(CountsDecodedTokens::default());
    let watched = Arc::clone(&counting);
    let partly = Arc::new(AtomicBool::new(false));
    let saw = Arc::clone(&partly);
    #[expect(
        clippy::disallowed_methods,
        reason = "the test aborts the task before it ends"
    )]
    let other = tokio::spawn(async move {
        loop {
            if (1..TOKENS).contains(&watched.decoded.load(Ordering::Relaxed)) {
                saw.store(true, Ordering::Relaxed);
            }
            tokio::task::yield_now().await;
        }
    });
    let (stream, server) = scripted_stream(vec![whole(&"a".repeat(TOKENS))], "0").await;
    let tokenizer: Arc<dyn Tokenizer> = counting;
    let mut decoder =
        StopSequenceDecoder::new(tokenizer.clone(), StopSequenceConfig::default(), false);
    let result = whole_reader()
        .process_non_streaming_messages_response(
            context::ExecutionResult::Single {
                stream,
                dispatch_start: Instant::now(),
            },
            assigned_message(qwen3(CallSyntax::Json), PROMPT, false),
            dispatch(),
            &mut decoder,
        )
        .await;
    other.abort();
    server.abort();
    let (message, _) = result.unwrap_or_else(|response| panic!("{}", response.status()));
    let answer = serde_json::to_value(&message).expect("a message");
    assert_eq!(
        answer["content"][0]["text"].as_str().map(str::len),
        Some(TOKENS)
    );
    assert!(
        partly.load(Ordering::Relaxed),
        "the read of a long message held the thread to its end"
    );
}
