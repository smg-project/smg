//! Here the body guards the reservation, unlike the bare channel in `usage`. Once the engine's
//! terminal frame is on its way, reading to the end settles its counts and records token series.
//! Leaving with the stream's terminal frames unsent closes the reservation as reserved-only
//! and records no router series.
//!
//! For `SharedReservationHandle`, the first settlement, close or body guard drop wins.
//! The current-thread runtime ensures the body drops before the detached reader polls again.

use std::time::Duration;

use futures::StreamExt as _;
use openai_protocol::chat::ChatCompletionRequest;
use smg_grpc_client::vllm_engine::{proto, proto::generate_response::Response as GenerationEvent};
use symphony::{formats::qwen3, CallSyntax};
use tokio::{sync::oneshot, time::timeout};

use super::{
    super::*,
    eof::{chunk, dispatch, gated_stream, messages_spec, processor, CharacterTokenizer},
    symphony_chat::{assigned_message, scraped, series_line},
};
use crate::rate_limit::{test_support::RecordingBackend, UsageSettlement};

const PROMPT_TOKENS: u32 = 10;
const CACHED_TOKENS: u32 = 4;

/// Exceed `frames::CHUNK_FLUSH_BYTES` so the delta leaves in its own frame mid-read.
const FULL_DELTA: usize = 40_000;

/// How long a case waits for a frame, or for the reading's end.
const WAIT: Duration = Duration::from_secs(10);

#[derive(Clone, Copy, Debug, PartialEq)]
enum Shape {
    Chat,
    Messages,
    /// Messages whose output a Symphony table reads.
    TableMessages,
}

const SHAPES: [Shape; 3] = [Shape::Chat, Shape::Messages, Shape::TableMessages];

impl Shape {
    fn delta(self, text: &str) -> String {
        match self {
            Shape::Chat => format!(r#""content":"{text}""#),
            Shape::Messages | Shape::TableMessages => format!(r#""text":"{text}""#),
        }
    }

    /// What the first of the stream's own terminal frames carries.
    fn terminal(self) -> &'static str {
        match self {
            Shape::Chat => r#""finish_reason":"stop""#,
            Shape::Messages | Shape::TableMessages => "message_delta",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Client {
    Stays,
    /// The last read succeeds with a small delta and the engine's terminal frame. The client
    /// leaves after the delta, while the stream's terminal frames wait behind it.
    LeavesBeforeTheTerminalFrames,
    /// The last read includes a full delta, a small delta and the engine's terminal frame.
    /// The client leaves after the full delta, before the read's final write.
    LeavesInsideTheLastRead,
}

struct Outcome {
    settlements: Vec<UsageSettlement>,
    closes: usize,
    /// Only frames taken after the engine's last frames were released.
    frames: Vec<String>,
    scrape: String,
}

fn engine_frames(texts: &[&str]) -> Vec<proto::GenerateResponse> {
    let output_ids: Vec<u32> = texts.concat().chars().map(u32::from).collect();
    let mut frames: Vec<_> = texts.iter().map(|text| chunk(0, text)).collect();
    frames.push(proto::GenerateResponse {
        response: Some(GenerationEvent::Complete(proto::GenerateComplete {
            index: 0,
            finish_reason: "stop".to_string(),
            prompt_tokens: PROMPT_TOKENS,
            completion_tokens: output_ids.len() as u32,
            cached_tokens: CACHED_TOKENS,
            output_ids,
            ..Default::default()
        })),
    });
    frames
}

async fn respond(
    shape: Shape,
    stream: ProtoStream,
    reservation: Arc<SharedReservationHandle>,
) -> Response {
    let execution = context::ExecutionResult::Single {
        stream,
        dispatch_start: Instant::now(),
    };
    let dispatch = dispatch();
    let processor = Arc::new(processor());
    let tokenizer = Arc::new(CharacterTokenizer::default());
    match shape {
        Shape::Chat => {
            let request: ChatCompletionRequest = serde_json::from_value(json!({
                "model": "eof-test", "messages": [], "stream": true,
                "stream_options": {"include_usage": true},
            }))
            .expect("chat request");
            let source = utils::StreamSource::new(None, &dispatch, metrics_labels::ENDPOINT_CHAT);
            processor
                .process_streaming_response(
                    execution,
                    ChatResponseSpec::from(&request),
                    dispatch,
                    tokenizer,
                    false,
                    Some(reservation),
                    None,
                    source,
                )
                .await
        }
        Shape::Messages | Shape::TableMessages => {
            let spec = if shape == Shape::Messages {
                messages_spec(false)
            } else {
                assigned_message(qwen3(CallSyntax::Json), "<|im_start|>assistant\n", false)
            };
            let source =
                utils::StreamSource::new(None, &dispatch, metrics_labels::ENDPOINT_MESSAGES);
            processor
                .process_messages_streaming_response(
                    execution,
                    spec,
                    dispatch,
                    tokenizer,
                    false,
                    Some(reservation),
                    None,
                    source,
                )
                .await
        }
    }
}

async fn next_frame<S, E>(body: &mut S) -> Option<String>
where
    S: futures::Stream<Item = Result<Bytes, E>> + Unpin,
    E: std::fmt::Debug,
{
    let frame = timeout(WAIT, body.next())
        .await
        .expect("a frame or the end of the body")?
        .expect("an SSE frame");
    Some(String::from_utf8(frame.to_vec()).expect("UTF-8"))
}

/// Release the remaining engine frames together only after the client gets the first delta.
async fn read_through(shape: Shape, client: Client) -> Outcome {
    let full = "a".repeat(FULL_DELTA);
    let texts = match client {
        Client::Stays | Client::LeavesBeforeTheTerminalFrames => vec!["hi", "b"],
        Client::LeavesInsideTheLastRead => vec!["hi", full.as_str(), "b"],
    };
    let mut first = engine_frames(&texts);
    let rest = first.split_off(1);
    let (release, gate) = oneshot::channel();
    let (stream, server) = gated_stream(first, gate, rest, "0").await;
    let (handle, backend) = RecordingBackend::reservation();
    let held = Arc::clone(&handle);
    let (frames, scrape) = scraped(async {
        let response = respond(shape, stream, handle).await;
        let mut body = response.into_body().into_data_stream();
        let first_delta = shape.delta("hi");
        loop {
            let frame = next_frame(&mut body)
                .await
                .unwrap_or_else(|| panic!("{shape:?}: the body ended before {first_delta}"));
            if frame.contains(&first_delta) {
                break;
            }
        }
        release
            .send(())
            .expect("the engine's stream waits on its gate");
        let mut frames = Vec::new();
        while let Some(frame) = next_frame(&mut body).await {
            frames.push(frame);
            if client != Client::Stays {
                break;
            }
        }
        drop(body);
        // Wait for the guard and the reader (detached on departure) to release their handles.
        timeout(WAIT, async {
            while Arc::strong_count(&held) > 1 {
                tokio::task::yield_now().await;
            }
        })
        .await
        .expect("the reading ends once its body is gone");
        // What the guard's drop queued has run too.
        tokio::task::yield_now().await;
        frames
    })
    .await;
    server.abort();
    Outcome {
        settlements: backend.settlements(),
        closes: backend.closes(),
        frames,
        scrape,
    }
}

fn taken_frame(shape: Shape, outcome: &Outcome) -> &str {
    let [frame] = outcome.frames.as_slice() else {
        panic!("{shape:?}: one frame taken: {:?}", outcome.frames);
    };
    frame
}

fn assert_closed_unsettled(shape: Shape, outcome: &Outcome) {
    assert!(
        outcome.settlements.is_empty(),
        "{shape:?}: {:?}",
        outcome.settlements
    );
    assert_eq!(outcome.closes, 1, "{shape:?}");
    let recorded: Vec<&str> = outcome
        .scrape
        .lines()
        .filter(|line| line.starts_with("smg_router_"))
        .collect();
    assert!(recorded.is_empty(), "{shape:?}: {recorded:?}");
}

#[tokio::test]
async fn a_client_that_reads_to_the_end_settles_the_engines_counts_through_every_entry_point() {
    for shape in SHAPES {
        let outcome = read_through(shape, Client::Stays).await;
        assert!(
            outcome.frames.concat().contains(shape.terminal()),
            "{shape:?}: the terminal frames reach the client: {:?}",
            outcome.frames
        );
        assert_eq!(
            outcome.settlements,
            vec![UsageSettlement {
                actual_input_tokens: PROMPT_TOKENS,
                completion_tokens: 3,
                cached_input_tokens: CACHED_TOKENS,
                reasoning_tokens: 0,
            }],
            "{shape:?}"
        );
        assert_eq!(outcome.closes, 0, "{shape:?}");
        for (token_type, count) in [
            ("input", PROMPT_TOKENS),
            ("output", 3),
            ("cached", CACHED_TOKENS),
        ] {
            let label = format!("token_type=\"{token_type}\"");
            let line = series_line(&outcome.scrape, "smg_router_tokens_total", &[&label])
                .unwrap_or_else(|| {
                    panic!("{shape:?}: the {token_type} tokens in:\n{}", outcome.scrape)
                });
            assert!(line.ends_with(&format!(" {count}")), "{shape:?}: {line}");
        }
    }
}

#[tokio::test]
async fn a_client_that_leaves_before_the_terminal_frames_closes_the_reservation_unsettled() {
    for shape in SHAPES {
        let outcome = read_through(shape, Client::LeavesBeforeTheTerminalFrames).await;
        let frame = taken_frame(shape, &outcome);
        assert!(
            frame.contains(&shape.delta("b")) && !frame.contains(shape.terminal()),
            "{shape:?}: the last delta with no terminal frame: {frame}"
        );
        assert_closed_unsettled(shape, &outcome);
    }
}

#[tokio::test]
async fn a_client_that_leaves_inside_the_last_read_closes_the_reservation_unsettled() {
    for shape in SHAPES {
        let outcome = read_through(shape, Client::LeavesInsideTheLastRead).await;
        let frame = taken_frame(shape, &outcome);
        assert!(
            frame.len() > FULL_DELTA && !frame.contains(&shape.delta("b")),
            "{shape:?}: the full delta alone, in a frame of {} bytes",
            frame.len()
        );
        assert_closed_unsettled(shape, &outcome);
    }
}
