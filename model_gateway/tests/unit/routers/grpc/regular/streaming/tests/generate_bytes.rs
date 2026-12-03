//! The exact SSE bytes of `/generate` streams, pinned per scenario: the plain
//! loop and the loop that carries logprobs, driven over scripted engine frames
//! and compared byte for byte with `fixtures/generate_<scenario>.sse`, the
//! finish event's `e2e_latency` (the stream's clock) written as `0` on both
//! sides. The fixtures hold the bytes the per-chunk JSON trees produced, so
//! any change to the wire format of a generate event, intended or not, fails
//! here. Set `SMG_RECORD_SSE_FIXTURES=1` to rewrite them from the current code.

use smg_grpc_client::{
    sglang_scheduler::{proto as scheduler, proto::generate_response::Response as SchedulerEvent},
    vllm_engine::proto,
};

use super::{
    super::*,
    eof::{
        chunk, chunk_with_logprobs, complete, complete_with_prompt, scripted_stream,
        CharacterTokenizer,
    },
    sse_bytes::assert_recorded_bytes,
    usage::scheduler_stream,
};

struct GenerateScenario {
    name: &'static str,
    /// Drive the loop that carries logprobs (the prefill-decode and logprob
    /// streams' loop) instead of the plain one.
    logprobs_loop: bool,
    input_token_logprobs: Option<Vec<Vec<Option<f64>>>>,
    weight_version: &'static str,
    expected_choices: u32,
    frames: Vec<proto::GenerateResponse>,
    /// A substring the scenario's bytes must carry, so the scenario keeps
    /// exercising the path it was written for.
    must_contain: &'static str,
}

fn scenarios() -> Vec<GenerateScenario> {
    vec![
        GenerateScenario {
            name: "generate_text",
            logprobs_loop: false,
            input_token_logprobs: None,
            weight_version: "default",
            expected_choices: 1,
            frames: vec![
                chunk(0, "Hello"),
                chunk(0, ", world"),
                complete_with_prompt(0, "stop", 10),
            ],
            must_contain: r#""text":"Hello, world""#,
        },
        GenerateScenario {
            name: "generate_two_choices_length",
            logprobs_loop: false,
            input_token_logprobs: None,
            weight_version: "v7",
            expected_choices: 2,
            frames: vec![
                chunk(0, "left"),
                chunk(1, "right"),
                chunk(0, " one"),
                complete(0, "length"),
                complete(1, "length"),
            ],
            must_contain: r#""weight_version":"v7""#,
        },
        GenerateScenario {
            name: "generate_logprobs",
            logprobs_loop: true,
            input_token_logprobs: Some(vec![vec![None], vec![Some(-0.25)]]),
            weight_version: "default",
            expected_choices: 1,
            frames: vec![
                chunk_with_logprobs(0, "ab"),
                chunk_with_logprobs(0, "c"),
                complete(0, "stop"),
            ],
            must_contain: r#""output_token_logprobs":[["#,
        },
        GenerateScenario {
            name: "generate_logprobs_loop_without_logprobs",
            logprobs_loop: true,
            input_token_logprobs: None,
            weight_version: "default",
            expected_choices: 1,
            frames: vec![chunk(0, "hi"), complete(0, "stop")],
            must_contain: r#""input_token_logprobs":null"#,
        },
    ]
}

/// The SSE bytes of one scenario, its `e2e_latency` values written as `0`.
async fn stream_bytes(scenario: &GenerateScenario) -> Vec<u8> {
    let (stream, server) = scripted_stream(scenario.frames.clone(), "0").await;
    let ctx = GenerateStreamContext {
        request_id: "gen-bytes".to_string(),
        weight_version: scenario.weight_version.to_string(),
        return_logprob: scenario.logprobs_loop,
        backend_type: "test",
        model: "fixture-model".to_string(),
        expected_choices: scenario.expected_choices,
        dispatch_wait: None,
        selection: None,
    };
    let tokenizer: Arc<dyn Tokenizer> = Arc::new(CharacterTokenizer::default());
    let (tx, mut rx) = sse_channel();
    let result = if scenario.logprobs_loop {
        StreamingProcessor::process_generate_streaming_with_input_logprobs(
            tokenizer,
            stream,
            ctx,
            scenario.input_token_logprobs.clone(),
            &tx,
            None,
            None,
        )
        .await
    } else {
        StreamingProcessor::process_generate_streaming(tokenizer, stream, ctx, &tx, None).await
    };
    drop(tx);
    let mut bytes = Vec::new();
    while let Some(frame) = rx.recv().await {
        bytes.extend_from_slice(&frame.expect("successful SSE write"));
    }
    server.abort();
    assert!(result.is_ok(), "{}: {result:?}", scenario.name);
    without_latency(&bytes)
}

/// The bytes with every `e2e_latency` value written as `0`: the field is the
/// stream's clock, the one part of a finish event that differs run to run.
fn without_latency(bytes: &[u8]) -> Vec<u8> {
    const KEY: &[u8] = b"\"e2e_latency\":";
    let mut out = Vec::with_capacity(bytes.len());
    let mut rest = bytes;
    while let Some(at) = rest.windows(KEY.len()).position(|window| window == KEY) {
        let value = at + KEY.len();
        out.extend_from_slice(&rest[..value]);
        out.push(b'0');
        let end = rest[value..]
            .iter()
            .position(|b| !matches!(b, b'0'..=b'9' | b'.' | b'-' | b'+' | b'e' | b'E'))
            .map_or(rest.len(), |n| value + n);
        rest = &rest[end..];
    }
    out.extend_from_slice(rest);
    out
}

#[test]
fn the_latency_value_is_written_as_zero_wherever_it_appears() {
    let bytes = br#"{"meta_info":{"e2e_latency":0.0123,"x":1}}{"e2e_latency":1e-5}"#;
    assert_eq!(
        without_latency(bytes),
        br#"{"meta_info":{"e2e_latency":0,"x":1}}{"e2e_latency":0}"#
    );
}

#[tokio::test]
async fn generate_stream_bytes_match_the_recorded_fixtures() {
    for scenario in scenarios() {
        let actual = stream_bytes(&scenario).await;
        assert_recorded_bytes(scenario.name, scenario.must_contain, &actual);
    }
}

/// Text that needs escaping reaches the client as serde writes it, on both
/// loops: every event's `text` is the choice's text so far, written as the
/// JSON string literal serde makes of it, and it reads back as that text.
#[tokio::test]
async fn generate_events_write_text_that_needs_escaping_as_serde_does() {
    let chunks = [
        "say \"hi\"",
        "\n\ttab\\",
        " caf\u{e9} \u{1f600}",
        " \u{0}\u{1f}",
    ];
    let mut texts_so_far = Vec::new();
    let mut text = String::new();
    for chunk in chunks {
        text.push_str(chunk);
        texts_so_far.push(text.clone());
    }
    // The finish event carries the whole text once more.
    texts_so_far.push(text);
    for logprobs_loop in [false, true] {
        let mut frames: Vec<_> = chunks.iter().map(|text| chunk(0, text)).collect();
        frames.push(complete(0, "stop"));
        let scenario = GenerateScenario {
            name: "generate_escapes",
            logprobs_loop,
            input_token_logprobs: None,
            weight_version: "default",
            expected_choices: 1,
            frames,
            must_contain: "",
        };
        let bytes = stream_bytes(&scenario).await;
        let events: Vec<&str> = std::str::from_utf8(&bytes)
            .expect("UTF-8 SSE")
            .lines()
            .filter_map(|line| line.strip_prefix("data: "))
            .collect();
        assert_eq!(
            events.len(),
            texts_so_far.len(),
            "logprobs loop {logprobs_loop}: one event per chunk and the finish"
        );
        for (event, text) in events.iter().zip(&texts_so_far) {
            let literal = serde_json::to_string(text).expect("a string serializes");
            assert!(
                event.starts_with(&format!("{{\"text\":{literal},\"output_ids\":")),
                "logprobs loop {logprobs_loop}: {event}"
            );
            let parsed: Value = serde_json::from_str(event).expect("the event parses");
            assert_eq!(parsed["text"].as_str(), Some(text.as_str()));
        }
    }
}

/// A generate stream writes each logprob row to its JSON text once: the
/// prompt's rows as the stream starts and a chunk's rows as the chunk arrives,
/// while every event still carries the prompt's part and all output rows so
/// far. Written from the rows at each event, a stream of `EVENTS` chunks
/// wrote the prompt's rows once an event and the output rows a count that
/// grows with the square of `EVENTS` (3,184 row writes here). The count is the
/// test-only `LOGPROB_ROWS_WRITTEN` of the thread, which this test's runtime
/// keeps the stream on.
#[tokio::test]
async fn a_generate_stream_writes_each_logprob_row_once() {
    const PROMPT_ROWS: usize = 16;
    const EVENTS: usize = 64;
    const PROMPT_PART: &[u8] = b"\"input_token_logprobs\":[[";
    let mut frames: Vec<proto::GenerateResponse> =
        (0..EVENTS).map(|_| chunk_with_logprobs(0, "a")).collect();
    frames.push(complete(0, "stop"));
    let input: Vec<Vec<Option<f64>>> = (0..PROMPT_ROWS)
        .map(|at| vec![Some(-0.25), Some(at as f64)])
        .collect();
    let (stream, server) = scripted_stream(frames, "0").await;
    let ctx = GenerateStreamContext {
        request_id: "gen-rows".to_string(),
        weight_version: "v".to_string(),
        return_logprob: true,
        backend_type: "test",
        model: "fixture-model".to_string(),
        expected_choices: 1,
        dispatch_wait: None,
        selection: None,
    };
    let tokenizer: Arc<dyn Tokenizer> = Arc::new(CharacterTokenizer::default());
    let (tx, mut rx) = sse_channel();
    let written_before = LOGPROB_ROWS_WRITTEN.with(std::cell::Cell::get);
    let run = async move {
        let result = StreamingProcessor::process_generate_streaming_with_input_logprobs(
            tokenizer,
            stream,
            ctx,
            Some(input),
            &tx,
            None,
            None,
        )
        .await;
        drop(tx);
        result
    };
    let drain = async {
        let mut bytes = Vec::new();
        while let Some(frame) = rx.recv().await {
            bytes.extend_from_slice(&frame.expect("successful SSE write"));
        }
        bytes
    };
    let (result, bytes) = tokio::join!(run, drain);
    server.abort();
    assert!(result.is_ok(), "{result:?}");
    let written = LOGPROB_ROWS_WRITTEN.with(std::cell::Cell::get) - written_before;
    let prompt_parts = bytes
        .windows(PROMPT_PART.len())
        .filter(|window| *window == PROMPT_PART)
        .count();
    assert_eq!(
        prompt_parts,
        EVENTS + 1,
        "every chunk event and the finish event carry the prompt's rows"
    );
    assert_eq!(
        written,
        PROMPT_ROWS + EVENTS,
        "each row of the prompt and of the output is written to its text once"
    );
}

/// Drive a stream of cumulative chunks through the loop that carries
/// logprobs: chunk `i` brings `chunks[i]`, the (logprob, token id) rows of
/// the one choice so far. Every chunk event and the finish event must carry
/// the rows of its own chunk (the finish event those of the last), none of an
/// earlier chunk twice, in the text serde writes for them. Returns the rows
/// written to the kept text (the test-only `LOGPROB_ROWS_WRITTEN` of the
/// thread, which the caller's runtime keeps the stream on).
async fn cumulative_logprob_rows_written(chunks: &[Vec<(f32, u32)>]) -> usize {
    const ROWS_PART: &str = "\"output_token_logprobs\":";
    let token = u32::from('a');
    let mut frames: Vec<scheduler::GenerateResponse> = chunks
        .iter()
        .enumerate()
        .map(|(at, rows)| scheduler::GenerateResponse {
            response: Some(SchedulerEvent::Chunk(scheduler::GenerateStreamChunk {
                index: 0,
                completion_tokens: at as u32 + 1,
                token_ids: vec![token],
                output_logprobs: Some(scheduler::OutputLogProbs {
                    token_logprobs: rows.iter().map(|row| row.0).collect(),
                    token_ids: rows.iter().map(|row| row.1).collect(),
                    ..Default::default()
                }),
                ..Default::default()
            })),
            ..Default::default()
        })
        .collect();
    frames.push(scheduler::GenerateResponse {
        response: Some(SchedulerEvent::Complete(scheduler::GenerateComplete {
            index: 0,
            finish_reason: "stop".to_string(),
            completion_tokens: chunks.len() as u32,
            output_ids: vec![token; chunks.len()],
            ..Default::default()
        })),
        ..Default::default()
    });
    let (stream, server) = scheduler_stream(frames).await;
    let ctx = GenerateStreamContext {
        request_id: "gen-cumulative".to_string(),
        weight_version: "v".to_string(),
        return_logprob: true,
        backend_type: "test",
        model: "fixture-model".to_string(),
        expected_choices: 1,
        dispatch_wait: None,
        selection: None,
    };
    let tokenizer: Arc<dyn Tokenizer> = Arc::new(CharacterTokenizer::default());
    let (tx, mut rx) = sse_channel();
    let written_before = LOGPROB_ROWS_WRITTEN.with(std::cell::Cell::get);
    let run = async move {
        let result = StreamingProcessor::process_generate_streaming_with_input_logprobs(
            tokenizer, stream, ctx, None, &tx, None, None,
        )
        .await;
        drop(tx);
        result
    };
    let drain = async {
        let mut bytes = Vec::new();
        while let Some(frame) = rx.recv().await {
            bytes.extend_from_slice(&frame.expect("successful SSE write"));
        }
        bytes
    };
    let (result, bytes) = tokio::join!(run, drain);
    server.abort();
    assert!(result.is_ok(), "{result:?}");
    let written = LOGPROB_ROWS_WRITTEN.with(std::cell::Cell::get) - written_before;
    // A frame of the channel can hold several events: the blank line that
    // ends an event tells them apart.
    let text = std::str::from_utf8(&bytes).expect("an SSE stream is text");
    let with_rows: Vec<&str> = text
        .split("\n\n")
        .filter(|event| event.contains(ROWS_PART))
        .collect();
    assert_eq!(
        with_rows.len(),
        chunks.len() + 1,
        "every chunk event and the finish event carry the output rows"
    );
    for (at, event) in with_rows.iter().enumerate() {
        let own = chunks
            .get(at)
            .or_else(|| chunks.last())
            .expect("a stream of at least one chunk");
        let rows: Vec<Vec<Option<f64>>> = own
            .iter()
            .map(|row| vec![Some(f64::from(row.0)), Some(f64::from(row.1))])
            .collect();
        let expected = format!(
            "{ROWS_PART}{},",
            serde_json::to_string(&rows).expect("rows as JSON")
        );
        assert!(
            event.contains(&expected),
            "event {at} carries the rows of its own chunk as serde writes them: {event}"
        );
    }
    written
}

/// A stream whose chunks each carry every output logprob row so far (every
/// wire but the delta one) replaces the kept rows at each chunk: an event
/// carries the rows of its own chunk, none of an earlier chunk twice, in the
/// text serde writes for them, and the finish event carries the rows of the
/// last chunk. A row is written to the kept text once for the stream: a chunk
/// that repeats the rows before its own writes its own alone.
#[tokio::test]
async fn a_cumulative_generate_stream_replaces_its_logprob_rows_at_each_chunk() {
    const EVENTS: usize = 8;
    let token = u32::from('a');
    let chunks: Vec<Vec<(f32, u32)>> = (1..=EVENTS)
        .map(|rows| (0..rows).map(|row| (-0.5 - row as f32, token)).collect())
        .collect();
    assert_eq!(
        cumulative_logprob_rows_written(&chunks).await,
        EVENTS,
        "a chunk writes the rows behind the ones it repeats, none of those again"
    );
}

/// A cumulative chunk that brings fewer rows than the last, or another
/// logprob or token in a row the last brought, starts the kept text over: its
/// event carries the rows of its own chunk as a rewrite of every row gives
/// them (the sign of a zero is such a difference), and a chunk that then only
/// adds rows writes those alone.
#[tokio::test]
async fn a_cumulative_chunk_that_changes_an_earlier_row_starts_the_rows_over() {
    let token = u32::from('a');
    let other = u32::from('b');
    let chunks: [Vec<(f32, u32)>; 6] = [
        // Three rows written.
        vec![(-0.5, token), (0.0, token), (-2.5, token)],
        // A row fewer: the two rows written again.
        vec![(-0.5, token), (0.0, token)],
        // A row more: that row written.
        vec![(-0.5, token), (0.0, token), (-2.5, token)],
        // The zero of the other sign in a kept row: all three written again.
        vec![(-0.5, token), (-0.0, token), (-2.5, token)],
        // Another token in a kept row: all three written again.
        vec![(-0.5, token), (-0.0, token), (-2.5, other)],
        // A row more: that row written.
        vec![(-0.5, token), (-0.0, token), (-2.5, other), (-3.5, token)],
    ];
    assert_eq!(
        cumulative_logprob_rows_written(&chunks).await,
        3 + 2 + 1 + 3 + 3 + 1,
        "a chunk that changes an earlier row is written whole, one that adds rows writes those"
    );
}

/// The kept text takes the two kinds of chunk in any order (no wire mixes
/// them): rows a delta chunk appended are not rows a cumulative chunk
/// repeats, so the cumulative chunk behind them makes the text its own rows
/// alone, in the bytes serde writes for the rows a delta chunk appends.
#[test]
fn a_cumulative_chunk_behind_delta_rows_starts_the_rows_over() {
    let wire = scheduler::OutputLogProbs {
        token_logprobs: vec![-0.5, -1.5],
        token_ids: vec![u32::from('a'); 2],
        ..Default::default()
    };
    let chunk = ProtoOutputLogProbs::Sglang(&wire);
    let delta_rows = utils::convert_generate_output_logprobs(chunk);
    let own = serde_json::to_vec(&delta_rows).expect("rows as JSON");
    let written = || LOGPROB_ROWS_WRITTEN.with(std::cell::Cell::get);

    let mut rows = LogprobRowsText::default();
    rows.replace(chunk);
    assert_eq!(
        rows.as_bytes(),
        own.as_slice(),
        "a cumulative chunk writes a row as a delta chunk does"
    );

    rows.extend(&delta_rows);
    let before = written();
    rows.replace(chunk);
    assert_eq!(rows.as_bytes(), own.as_slice(), "the chunk's rows alone");
    assert_eq!(written() - before, 2, "both rows written again");

    rows.extend(&[]);
    let before = written();
    rows.replace(chunk);
    assert_eq!(rows.as_bytes(), own.as_slice());
    assert_eq!(
        written() - before,
        0,
        "a delta chunk with no row leaves the kept rows in step"
    );
}
