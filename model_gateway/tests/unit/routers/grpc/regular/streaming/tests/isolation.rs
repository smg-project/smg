//! A panic in the reading of a response is that request's failure, on every
//! path: the chat stream ends with the error event under `reader_panicked`
//! and `[DONE]`, the Messages stream with its error event, the whole
//! responses are a 500 under the same code, the output is counted under the
//! table that read it and one line names the request; nothing of the task or
//! the process is touched (`utils::isolation`). The panic is the test trap's,
//! sprung by a marker in the output ([`arm_test_trap`]).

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
    common::{retry::is_retryable_response, snapshot::WorkerRegistry},
    grpc::{
        regular::processor::ResponseProcessor,
        utils::isolation::{arm_test_trap, READER_PANICKED_CODE},
    },
};

/// The text that springs the trap: no other test's output carries it.
const MARKER: &str = "TRAP-7f3a-READER";
const PROMPT: &str = "<|im_start|>assistant\n";

fn output() -> String {
    format!("Hello {MARKER} world")
}

/// A `Complete` frame whose output is `text`, one token per character.
fn whole(text: &str) -> proto::GenerateResponse {
    let mut frame = complete(0, "stop");
    if let Some(proto::generate_response::Response::Complete(complete)) = &mut frame.response {
        complete.output_ids = text.chars().map(u32::from).collect();
        complete.completion_tokens = complete.output_ids.len() as u32;
    }
    frame
}

/// The `data:` payloads of the SSE `body`, read to its end within five
/// seconds, in order.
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

/// The JSON body of a 500 under `reader_panicked`, the failure named and
/// nothing of the panic's message in it; the answer is final (the pipeline
/// retries it on no worker).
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
    ResponseProcessor::new(
        ToolParserFactory::new(),
        ReasoningParserFactory::new(),
        utils::ParserResolver::disabled(),
    )
}

/// The one `panicked` output of the qwen3 table in `scrape`.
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
        let response = Arc::new(processor(true))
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
    // The terminal frames: the error event under its code, then `[DONE]`.
    let [.., error, done] = payloads.as_slice() else {
        panic!("two terminal frames: {payloads:?}");
    };
    assert_eq!(done.trim(), "[DONE]");
    let error: Value = serde_json::from_str(error).expect("the error event");
    assert_eq!(error["error"]["type"], "internal_error", "{error}");
    assert_eq!(error["error"]["code"], READER_PANICKED_CODE, "{error}");
    // The event names the failure; the panic's message is the log line's.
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
        let response = Arc::new(processor(true))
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
    // The Messages API's terminal event for a failure on the server's side.
    let last: Value =
        serde_json::from_str(payloads.last().expect("an event")).expect("the error event");
    assert_eq!(last["type"], "error", "{last}");
    assert_eq!(last["error"]["type"], "api_error", "{last}");
    // The event names the failure; the panic's message is the log line's.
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
        tokenizer,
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

/// An output without the marker reads as before with the trap armed: the
/// trap is one branch per step, and a request whose reading does not panic
/// is untouched by the isolation.
#[tokio::test]
async fn a_reading_that_does_not_panic_is_untouched_by_the_isolation() {
    arm_test_trap(MARKER);
    let (stream, server) =
        scripted_stream(vec![chunk(0, "Hello world"), complete(0, "stop")], "0").await;
    let dispatch = dispatch();
    let source = utils::StreamSource::new(None, &dispatch, metrics_labels::ENDPOINT_CHAT);
    let response = Arc::new(processor(true))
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

/// A long whole answer is read a chunk of tokens at a time under the
/// isolation: on the test's one thread another task finds the output partly
/// decoded, which it cannot while the read holds the thread to its end.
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

/// The second pass over a long whole answer, which replays its tokens for
/// the reasoning spans where the vocabulary falls back to bytes and the
/// decoder held a token, runs a chunk of tokens at a time as well: on the
/// test's one thread another task finds the replay partly done, which it
/// cannot while the replay holds the thread to its end. The reasoning tokens
/// count as they did.
#[tokio::test(flavor = "current_thread")]
async fn another_task_runs_while_the_tokens_of_a_long_whole_chat_answer_are_replayed() {
    const THOUGHT: usize = 1_000;
    let output = format!(
        "<think>\u{FFFD}{}</think>{}",
        "a".repeat(THOUGHT - 1),
        "b".repeat(1_000)
    );
    let tokens = output.chars().count();
    let counting = Arc::new(CountsDecodedTokens::with_byte_fallback());
    let watched = Arc::clone(&counting);
    let partly = Arc::new(AtomicBool::new(false));
    let saw = Arc::clone(&partly);
    #[expect(
        clippy::disallowed_methods,
        reason = "the test aborts the task before it ends"
    )]
    let other = tokio::spawn(async move {
        loop {
            if (1..tokens).contains(&watched.eager.load(Ordering::Relaxed)) {
                saw.store(true, Ordering::Relaxed);
            }
            tokio::task::yield_now().await;
        }
    });
    let (stream, server) = scripted_stream(vec![whole(&output)], "0").await;
    let tokenizer: Arc<dyn Tokenizer> = counting.clone();
    let mut decoder =
        StopSequenceDecoder::new(tokenizer.clone(), StopSequenceConfig::default(), false);
    let older_reader = ResponseProcessor::new(
        ToolParserFactory::new(),
        ReasoningParserFactory::new(),
        utils::ParserResolver::with_flags(
            Arc::new(WorkerRegistry::new()),
            None,
            Some("qwen3".to_string()),
        ),
    );
    let result = older_reader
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
    other.abort();
    server.abort();
    let (response, _) = result.unwrap_or_else(|response| panic!("{}", response.status()));
    let answer = serde_json::to_value(&response).expect("an answer");
    assert_eq!(
        counting.eager.load(Ordering::Relaxed),
        tokens,
        "every token was replayed once"
    );
    assert_eq!(
        answer["usage"]["completion_tokens_details"]["reasoning_tokens"], THOUGHT,
        "{answer}"
    );
    assert!(
        partly.load(Ordering::Relaxed),
        "the replay of a long answer held the thread to its end"
    );
}

/// The replay keeps no second copy of the answer's text: what it allocates
/// follows the answer's tokens alone. Two answers of the same tokens, the
/// one thought in characters of one byte and the other in characters of four,
/// cost the replay the same, though the second is the longer by three bytes
/// a character of its thought. The reasoning tokens count as they did.
#[cfg(all(
    feature = "jemalloc-stats",
    not(target_env = "msvc"),
    not(target_env = "musl")
))]
#[test]
fn the_replay_of_a_whole_chat_answer_allocates_by_its_tokens_not_its_bytes() {
    use crate::routers::grpc::testing::bytes_allocated_during;

    const THOUGHT: usize = 1_000;
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("a runtime");
    // The bytes the thread allocates to read `output` whole, and the answer;
    // the vocabulary of `counting` decides whether the tokens are replayed.
    let read = |output: &str, counting: Arc<CountsDecodedTokens>| {
        let (stream, server) = runtime.block_on(scripted_stream(vec![whole(output)], "0"));
        let tokenizer: Arc<dyn Tokenizer> = counting;
        let mut decoder =
            StopSequenceDecoder::new(tokenizer.clone(), StopSequenceConfig::default(), false);
        let reader = ResponseProcessor::new(
            ToolParserFactory::new(),
            ReasoningParserFactory::new(),
            utils::ParserResolver::with_flags(
                Arc::new(WorkerRegistry::new()),
                None,
                Some("qwen3".to_string()),
            ),
        );
        let mut result = None;
        let bytes = bytes_allocated_during(|| {
            result = Some(runtime.block_on(reader.process_non_streaming_chat_response(
                context::ExecutionResult::Single {
                    stream,
                    dispatch_start: Instant::now(),
                },
                chat_spec(false),
                dispatch(),
                tokenizer,
                &mut decoder,
                false,
            )));
        });
        server.abort();
        let (response, _) = result
            .expect("a read")
            .unwrap_or_else(|response| panic!("{}", response.status()));
        (bytes, serde_json::to_value(&response).expect("an answer"))
    };
    // The bytes the replay adds to the read of `output`.
    let replay = |output: &str| {
        let counting = Arc::new(CountsDecodedTokens::with_byte_fallback());
        let (replayed, answer) = read(output, Arc::clone(&counting));
        assert_eq!(
            counting.eager.load(Ordering::Relaxed),
            output.chars().count(),
            "every token was replayed once"
        );
        assert_eq!(
            answer["usage"]["completion_tokens_details"]["reasoning_tokens"], THOUGHT,
            "{answer}"
        );
        let (plain, _) = read(output, Arc::new(CountsDecodedTokens::default()));
        replayed
            .checked_sub(plain)
            .expect("the replay adds to the read")
    };
    let output = |character: char| {
        format!(
            "<think>\u{FFFD}{}</think>b",
            character.to_string().repeat(THOUGHT - 1)
        )
    };
    let (narrow, wide) = (output('a'), output('\u{1F600}'));
    let longer = wide.len() - narrow.len();

    // The first read pays for what is built once.
    replay(&narrow);
    let (narrow_bytes, wide_bytes) = (replay(&narrow), replay(&wide));
    assert!(
        wide_bytes.abs_diff(narrow_bytes) < longer as u64,
        "the replay allocated {narrow_bytes} B for an answer of {} B and {wide_bytes} B \
         for one of the same tokens {longer} B longer",
        narrow.len()
    );
}

/// A long whole message is read a chunk of tokens at a time under the
/// isolation, as a long whole chat answer is: on the test's one thread
/// another task finds the output partly decoded, which it cannot while the
/// read holds the thread to its end.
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
            tokenizer,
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
