mod completion_failure;
mod delta_slicing;
mod departure;
pub(crate) mod eof;
mod failure;
mod frame_buffer;
mod generate_bytes;
mod generate_decode;
mod generate_finish;
mod generate_frames;
mod generate_tokens;
mod isolation;
mod local_stop;
mod messages_bytes;
mod messages_failure;
mod messages_truncation;
mod pd_anchor;
mod pd_usage;
mod sse_bytes;
mod symphony_chat;
mod symphony_choice;
mod symphony_stop_sequence;
mod thinking_display;
mod usage;
mod usage_chunk;

use openai_protocol::chat::ChatCompletionStreamResponse;

use super::{frames::TextDelta, *};

/// The frames write exactly the bytes of the serialized whole chunk
/// structs, so a field added to a struct turns up here, not on the wire
/// of the per-token chunks alone. The completion choice, written in one
/// pass, is pinned over the shapes the stream writes: texts that need
/// escaping (quotes, a backslash, control bytes, a tab, a newline, a
/// carriage return, characters of two, three and four bytes, a line
/// separator, an empty text, a JSON-looking text), four indices, the
/// logprobs absent and present (a missing and a non-finite value among
/// them; a top-logprobs entry present, missing and empty) and the finish
/// reason absent, `stop` and `length`, with and without the fingerprint and
/// the usage placeholder.
#[test]
fn chunk_frames_write_the_bytes_of_the_whole_structs() {
    use openai_protocol::common::LogProbs;

    fn event(frame: &BytesMut) -> Vec<u8> {
        frame
            .strip_prefix(b"data: ")
            .and_then(|body| body.strip_suffix(b"\n\n"))
            .expect("one SSE data event")
            .to_vec()
    }
    let texts = [
        "",
        "a",
        " ",
        "hello world",
        "he said \"hi\" \\ done",
        "\ttab\nnewline\rreturn",
        "\u{0}\u{1f}\u{7f}",
        " caf\u{e9}",
        " \u{65e5}\u{672c}\u{8a9e}",
        " \u{1f600}",
        " \u{2028}",
        "<|im_end|>",
        "{\"json\":[1,2]}",
    ];
    let logprobs = LogProbs {
        tokens: vec!["he".to_string(), " said".to_string(), " \"hi\"".to_string()],
        token_logprobs: vec![Some(-0.25), None, Some(f32::NEG_INFINITY)],
        top_logprobs: vec![
            Some(HashMap::from([("he".to_string(), -0.25)])),
            None,
            Some(HashMap::new()),
        ],
        text_offset: vec![0, 2, 7],
    };
    for fingerprint in [None, Some("v7")] {
        for usage_null_placeholder in [false, true] {
            let frame = CompletionChunkFrame::new(
                "cmpl-1",
                "model-x",
                1_700_000_000,
                fingerprint,
                usage_null_placeholder,
            );
            for text in texts {
                for index in [0u32, 1, 7, u32::MAX] {
                    for with_logprobs in [false, true] {
                        for finish_reason in [None, Some("stop"), Some("length")] {
                            let choice = CompletionStreamChoice {
                                text: text.to_string(),
                                index,
                                logprobs: with_logprobs.then(|| logprobs.clone()),
                                finish_reason: finish_reason.map(str::to_string),
                            };
                            let whole = CompletionStreamResponse {
                                id: "cmpl-1".to_string(),
                                object: "text_completion".to_string(),
                                created: 1_700_000_000,
                                choices: vec![choice.clone()],
                                model: "model-x".to_string(),
                                system_fingerprint: fingerprint.map(str::to_string),
                                usage: None,
                            };
                            let mut buffer = BytesMut::new();
                            frame.write_chunk(&mut buffer, &choice);
                            // The placeholder goes where a serialized `usage` would: last.
                            let mut expected = serde_json::to_vec(&whole).unwrap();
                            if usage_null_placeholder {
                                expected.pop();
                                expected.extend_from_slice(b",\"usage\":null}");
                            }
                            assert_eq!(
                                event(&buffer),
                                expected,
                                "completion {text:?} index {index} logprobs {with_logprobs} finish {finish_reason:?}, fingerprint {fingerprint:?}, placeholder {usage_null_placeholder}"
                            );
                        }
                    }
                }
            }
        }

        let choice = assistant_choice(0, Some("tok".to_string()), None, None);
        let frame = ChatChunkFrame::new("chatcmpl-1", "model-x", 1_700_000_000, fingerprint);
        for (usage, emit_usage_null) in [
            (None, false),
            (None, true),
            (Some(Usage::from_counts(3, 2)), false),
        ] {
            let mut buffer = BytesMut::new();
            frame.write_chunk(&mut buffer, &choice, usage.as_ref(), emit_usage_null);
            let whole = ChatCompletionStreamResponse {
                id: "chatcmpl-1".to_string(),
                object: "chat.completion.chunk".to_string(),
                created: 1_700_000_000,
                model: "model-x".to_string(),
                system_fingerprint: fingerprint.map(str::to_string),
                prompt_text: None,
                choices: vec![choice.clone()],
                usage: usage.clone(),
            };
            // The chunk that carries the rendered prompt is the same struct
            // with the prompt, its quotes and line end escaped as serde's.
            let prompt = "user: say \"hi\"\nassistant: ";
            let mut with_prompt = BytesMut::new();
            frame.write_chunk_with_prompt(
                &mut with_prompt,
                prompt,
                &choice,
                usage.as_ref(),
                emit_usage_null,
            );
            let whole_with_prompt = ChatCompletionStreamResponse {
                prompt_text: Some(prompt.to_string()),
                ..whole.clone()
            };
            for (written, whole) in [(&buffer, &whole), (&with_prompt, &whole_with_prompt)] {
                let mut expected = serde_json::to_vec(whole).unwrap();
                if emit_usage_null {
                    expected.pop();
                    expected.extend_from_slice(b",\"usage\":null}");
                }
                assert_eq!(
                    event(written),
                    expected,
                    "chat, fingerprint {fingerprint:?}, usage {}, placeholder {emit_usage_null}, \
                     prompt {}",
                    usage.is_some(),
                    whole.prompt_text.is_some()
                );
            }
        }

        let usage = Usage::from_counts(3, 2);
        let mut buffer = BytesMut::new();
        frame.write_usage_chunk(&mut buffer, &usage);
        let whole = ChatCompletionStreamResponse {
            id: "chatcmpl-1".to_string(),
            object: "chat.completion.chunk".to_string(),
            created: 1_700_000_000,
            model: "model-x".to_string(),
            system_fingerprint: fingerprint.map(str::to_string),
            prompt_text: None,
            choices: Vec::new(),
            usage: Some(usage),
        };
        assert_eq!(
            event(&buffer),
            serde_json::to_vec(&whole).unwrap(),
            "chat usage chunk, fingerprint {fingerprint:?}"
        );
    }
}

/// A bare text delta written in one pass is byte for byte the serialized
/// choice: over both text fields, the indices, texts that need escaping and
/// the usage tail's three shapes; and the shapes the one-pass writer does
/// not take are not read as text deltas.
#[test]
fn text_delta_frames_write_the_bytes_of_the_serialized_choice() {
    use std::borrow::Cow;

    use openai_protocol::chat::{ChatMessageDeltaRef, ChatStreamChoiceRef};

    fn bare(index: u32, field: TextDelta, text: &str) -> ChatStreamChoiceRef<'_> {
        ChatStreamChoiceRef {
            index,
            delta: ChatMessageDeltaRef {
                role: None,
                content: (field == TextDelta::Content).then_some(Cow::Borrowed(text)),
                tool_calls: None,
                reasoning_content: (field == TextDelta::Reasoning).then_some(Cow::Borrowed(text)),
            },
            logprobs: None,
            finish_reason: None,
            matched_stop: None,
        }
    }
    let frame = ChatChunkFrame::new("chatcmpl-1", "model-x", 1_700_000_000, Some("v7"));
    for field in [TextDelta::Content, TextDelta::Reasoning] {
        for index in [0u32, 1, 7, 4_000_000_000] {
            for text in [
                "a",
                " ",
                "hello world",
                "he said \"hi\" \\ done",
                "tab\tnewline\n",
                "\u{1F642} ünïcödé",
                "<|im_end|>",
                "{\"json\":[1,2]}",
                "\u{0}\u{1f}\u{7f}",
            ] {
                let choice = bare(index, field, text);
                let (read_field, read_text) = text_delta(&choice).expect("a bare text delta");
                assert_eq!((read_field, read_text), (field, text));
                for (usage, emit_usage_null) in [
                    (None, false),
                    (None, true),
                    (Some(Usage::from_counts(3, 2)), false),
                ] {
                    let mut expected = BytesMut::new();
                    frame.write_chunk(&mut expected, &choice, usage.as_ref(), emit_usage_null);
                    let mut got = BytesMut::new();
                    frame.write_text_delta(
                        &mut got,
                        index,
                        field,
                        text,
                        usage.as_ref(),
                        emit_usage_null,
                    );
                    assert_eq!(
                        got,
                        expected,
                        "{field:?} {index} {text:?} usage {} placeholder {emit_usage_null}",
                        usage.is_some()
                    );
                }
            }
        }
    }

    let mut finished = bare(0, TextDelta::Content, "x");
    finished.finish_reason = Some(Cow::Borrowed("stop"));
    assert!(text_delta(&finished).is_none(), "a finished choice");
    let mut stopped = bare(0, TextDelta::Content, "x");
    stopped.matched_stop = Some(serde_json::json!(7));
    assert!(text_delta(&stopped).is_none(), "a matched stop");
    let mut with_role = bare(0, TextDelta::Content, "x");
    with_role.delta.role = Some(Cow::Borrowed("assistant"));
    assert!(text_delta(&with_role).is_none(), "a role");
    let mut with_call = bare(0, TextDelta::Content, "x");
    with_call.delta.tool_calls = Some(vec![]);
    assert!(text_delta(&with_call).is_none(), "tool calls");
    let mut both = bare(0, TextDelta::Content, "x");
    both.delta.reasoning_content = Some(Cow::Borrowed("y"));
    assert!(text_delta(&both).is_none(), "two texts");
    let mut neither = bare(0, TextDelta::Content, "x");
    neither.delta.content = None;
    assert!(text_delta(&neither).is_none(), "no text");
}

/// A generate event written from the choice's escaped text is byte for byte
/// the serialized event with the raw text: the chunks (quotes, a backslash,
/// control bytes, a tab, a newline, a carriage return, characters of two,
/// three and four bytes, a line separator, an empty chunk, a JSON-looking
/// text) pushed one at a time, each step written as a chunk event and as a
/// finish event (the finish reasons length, stop, a raw object and a raw
/// string), without logprobs and with each of the two logprob lists present
/// or absent, over several indices, ids and weight versions that are empty,
/// escaped and non-ASCII, with and without the frame's room owed.
#[test]
fn generate_event_frames_write_the_bytes_of_the_serialized_event() {
    /// The event as serde serializes it from the raw text and the rows of
    /// its logprob lists: the oracle.
    #[derive(Serialize)]
    struct SerializedEvent<'a> {
        text: &'a str,
        output_ids: &'a [u32],
        meta_info: SerializedMetaInfo<'a>,
        index: u32,
    }
    /// The `meta_info` as serde serializes it, the logprob pair flattened
    /// into the object and written from its rows: the shape an event writes
    /// by hand, the pair from the texts kept for it.
    #[derive(Serialize)]
    struct SerializedMetaInfo<'a> {
        id: &'a str,
        finish_reason: &'a Option<GenerateFinishReason>,
        prompt_tokens: u32,
        weight_version: &'a str,
        #[serde(flatten, skip_serializing_if = "Option::is_none")]
        logprobs: Option<SerializedLogprobs<'a>>,
        completion_tokens: u32,
        cached_tokens: u32,
        reasoning_tokens: u32,
        #[serde(skip_serializing_if = "Option::is_none")]
        e2e_latency: Option<f64>,
    }
    #[derive(Serialize)]
    struct SerializedLogprobs<'a> {
        input_token_logprobs: Option<&'a [Vec<Option<f64>>]>,
        output_token_logprobs: Option<&'a [Vec<Option<f64>>]>,
    }
    let chunks = [
        "Hello",
        " \"quoted\"",
        " back\\slash",
        "\ttab\nnewline\rreturn",
        "\u{0}\u{1f}\u{7f}",
        "",
        " caf\u{e9}",
        " \u{65e5}\u{672c}\u{8a9e}",
        " \u{1f600}",
        " \u{2028}",
        " {\"json\":[1,2]}",
    ];
    let input_logprobs = [vec![None], vec![Some(-0.25)]];
    let output_logprobs = [
        vec![Some(-0.5)],
        vec![None, Some(-1.0), Some(f64::NEG_INFINITY)],
    ];
    for index in [0u32, 1, 7, u32::MAX] {
        let mut escaped = EscapedText::default();
        let mut raw = String::new();
        for (step, chunk) in chunks.iter().enumerate() {
            escaped.push_str(chunk);
            raw.push_str(chunk);
            let ids: Vec<u32> = chunk.chars().map(u32::from).collect();
            for (logprob_lists, id, weight_version) in [
                (None, "gen-frames-0", "v7"),
                (Some((true, true)), "gen-frames-0", "v7"),
                (Some((true, false)), "", ""),
                (Some((false, true)), "gen-frames-0", "v7"),
                (Some((false, false)), "gen-frames-0", "v7"),
                (
                    None,
                    "gen \"quoted\" back\\slash\ttab",
                    "v7 \u{2028} caf\u{e9}",
                ),
                (
                    Some((true, true)),
                    "\u{65e5}\u{672c}\u{8a9e} \u{1f600}",
                    "\u{0}\u{1f}\u{7f}",
                ),
            ] {
                for (what, finish_reason, e2e_latency) in [
                    ("chunk", None, None),
                    (
                        "finish-length",
                        Some(utils::parse_finish_reason("length", 7)),
                        Some(0.0123),
                    ),
                    (
                        "finish-stop",
                        Some(utils::parse_finish_reason("stop", 7)),
                        Some(1.5),
                    ),
                    (
                        "finish-raw-object",
                        Some(utils::parse_finish_reason(
                            "{\"type\":\"abort\",\"why\":\"x\"}",
                            7,
                        )),
                        Some(0.0),
                    ),
                    (
                        "finish-raw-string",
                        Some(utils::parse_finish_reason("eos", 7)),
                        Some(12345.678),
                    ),
                ] {
                    let lists = logprob_lists.map(|(with_input, with_output)| {
                        (
                            with_input.then_some(input_logprobs.as_slice()),
                            with_output.then_some(output_logprobs.as_slice()),
                        )
                    });
                    // The texts an event copies, made as a stream makes them:
                    // the prompt's rows at once, the output rows chunk by chunk.
                    let input_text = prompt_logprobs_text(lists.and_then(|(input, _)| input));
                    let mut output_text = LogprobRowsText::default();
                    for row in &output_logprobs {
                        output_text.extend(std::slice::from_ref(row));
                    }
                    let logprobs = lists.map(|(_, output)| GenerateLogprobs {
                        input_token_logprobs: &input_text,
                        output_token_logprobs: output
                            .map_or(NO_LOGPROB_ROWS, |_| output_text.as_bytes()),
                    });
                    let event = GenerateEvent {
                        text: &escaped,
                        output_ids: &ids,
                        meta_info: GenerateMetaInfo {
                            id,
                            finish_reason,
                            prompt_tokens: 10,
                            weight_version,
                            logprobs,
                            completion_tokens: step as u32 + 1,
                            cached_tokens: 3,
                            reasoning_tokens: 1,
                            e2e_latency,
                        },
                        index,
                    };
                    let mut expected = b"data: ".to_vec();
                    serde_json::to_writer(
                        &mut expected,
                        &SerializedEvent {
                            text: &raw,
                            output_ids: &ids,
                            meta_info: SerializedMetaInfo {
                                id,
                                finish_reason: &event.meta_info.finish_reason,
                                prompt_tokens: 10,
                                weight_version,
                                logprobs: lists.map(|(input, output)| SerializedLogprobs {
                                    input_token_logprobs: input,
                                    output_token_logprobs: output,
                                }),
                                completion_tokens: step as u32 + 1,
                                cached_tokens: 3,
                                reasoning_tokens: 1,
                                e2e_latency,
                            },
                            index,
                        },
                    )
                    .expect("the event serializes");
                    expected.extend_from_slice(b"\n\n");
                    for room_owed in [0, FRAME_ROOM] {
                        let mut got = BytesMut::new();
                        let mut owed = room_owed;
                        StreamingProcessor::write_generate_event(&mut got, &mut owed, &event, what)
                            .expect("the event writes");
                        assert_eq!(
                            got.as_ref(),
                            expected.as_slice(),
                            "index {index}, step {step} {chunk:?}, logprob lists {logprob_lists:?}, id {id:?}, weight version {weight_version:?}, {what}, room owed {room_owed}"
                        );
                        assert_eq!(owed, 0, "the write takes the room owed");
                    }
                }
            }
        }
    }
}

/// The text kept for a choice's output logprob rows is the list serde writes
/// for the rows so far at every step: appended chunk by chunk (a chunk with
/// no row, a row with no value, values serde writes as `null`) and started
/// over by a cumulative chunk; the prompt's text is the value serde writes
/// for its rows, `null` with none.
#[test]
fn the_kept_logprob_texts_are_the_bytes_serde_writes_for_the_rows() {
    let chunks: [&[Vec<Option<f64>>]; 6] = [
        &[],
        &[vec![Some(-0.5)]],
        &[vec![], vec![None, Some(-1.0e-7), Some(f64::NEG_INFINITY)]],
        &[],
        &[vec![Some(f64::NAN), Some(0.0), Some(-123_456.789)]],
        &[vec![Some(-0.1), Some(-0.2), Some(-0.3)], vec![None]],
    ];
    let mut text = LogprobRowsText::default();
    let mut rows: Vec<Vec<Option<f64>>> = Vec::new();
    assert_eq!(text.as_bytes(), b"[]");
    for (step, chunk) in chunks.iter().enumerate() {
        text.extend(chunk);
        rows.extend_from_slice(chunk);
        let expected = serde_json::to_vec(&rows).expect("the rows serialize");
        assert_eq!(text.as_bytes(), expected.as_slice(), "delta step {step}");
        assert_eq!(
            prompt_logprobs_text(Some(rows.as_slice())).as_ref(),
            expected.as_slice(),
            "the prompt rows of step {step}"
        );
    }
    // A cumulative chunk starts the list over.
    text.clear();
    assert_eq!(text.as_bytes(), b"[]");
    text.extend(chunks[5]);
    let expected = serde_json::to_vec(chunks[5]).expect("the rows serialize");
    assert_eq!(text.as_bytes(), expected.as_slice());
    assert_eq!(prompt_logprobs_text(None).as_ref(), NO_LOGPROB_ROWS);
}

#[test]
fn continuous_chat_usage_tracks_cumulative_counts_and_shared_prompt() {
    use smg_grpc_client::sglang_proto as proto;

    let mut tracker = ChatStreamUsage::default();
    for (index, completion_tokens, reasoning_tokens) in [(0, 2, 1), (0, 5, 3), (1, 4, 2)] {
        tracker.record_chunk(&ProtoGenerateStreamChunk::Sglang(
            proto::GenerateStreamChunk {
                index,
                prompt_tokens: 10,
                cached_tokens: 8,
                completion_tokens,
                reasoning_tokens,
                token_ids: vec![1], // Incremental IDs must not replace cumulative counts.
                ..Default::default()
            },
        ));
    }
    let usage = serde_json::to_value(tracker.snapshot(0, None)).unwrap();
    assert_eq!(usage["prompt_tokens"], 10);
    assert_eq!(usage["completion_tokens"], 9);
    assert_eq!(usage["total_tokens"], 19);
    assert_eq!(usage["prompt_tokens_details"]["cached_tokens"], 8);
    assert_eq!(usage["completion_tokens_details"]["reasoning_tokens"], 5);

    tracker.record_complete(&ProtoGenerateComplete::Sglang(proto::GenerateComplete {
        index: 0,
        prompt_tokens: 10,
        cached_tokens: 8,
        completion_tokens: 6,
        reasoning_tokens: 3,
        spec_accepted_tokens: 2,
        spec_draft_tokens: 3,
        ..Default::default()
    }));
    let usage = tracker.snapshot(0, None);
    assert_eq!(usage.completion_tokens, 10);
    let details = usage.completion_tokens_details.unwrap();
    assert_eq!(details.accepted_prediction_tokens, Some(2));
    // Choice 1 has only chunks, so its draft count is not yet known.
    assert_eq!(details.rejected_prediction_tokens, None);
    tracker.record_complete(&ProtoGenerateComplete::Sglang(proto::GenerateComplete {
        index: 1,
        prompt_tokens: 10,
        completion_tokens: 4,
        spec_accepted_tokens: 1,
        spec_draft_tokens: 1,
        ..Default::default()
    }));
    let details = tracker.snapshot(0, None).completion_tokens_details.unwrap();
    assert_eq!(details.accepted_prediction_tokens, Some(3));
    assert_eq!(details.rejected_prediction_tokens, Some(1));
}

#[test]
fn continuous_chat_usage_accumulates_delta_ids_without_double_counting_complete() {
    use smg_grpc_client::vllm_proto as proto;

    let mut tracker = ChatStreamUsage::default();
    for ids in [vec![1, 2], vec![3]] {
        tracker.record_chunk(&ProtoGenerateStreamChunk::Vllm(
            proto::GenerateStreamChunk {
                prompt_tokens: 10,
                token_ids: ids,
                ..Default::default()
            },
        ));
    }
    assert_eq!(tracker.snapshot(0, None).completion_tokens, 3);
    tracker.record_complete(&ProtoGenerateComplete::Vllm(Box::new(
        proto::GenerateComplete {
            prompt_tokens: 10,
            completion_tokens: 3,
            ..Default::default()
        },
    )));
    assert_eq!(tracker.snapshot(0, None).completion_tokens, 3);
}

/// Wire contract: cache counters serialize as integer zeros, never null,
/// in both the message_start skeleton and the final message_delta usage.
#[test]
fn messages_usage_cache_counters_serialize_as_integer_zeros() {
    let start = serde_json::to_value(StreamingProcessor::initial_messages_usage(0)).unwrap();
    assert_eq!(start["input_tokens"], 0);
    assert_eq!(start["output_tokens"], 0);
    assert_eq!(start["cache_creation_input_tokens"], 0);
    assert_eq!(start["cache_read_input_tokens"], 0);

    let delta = serde_json::to_value(StreamingProcessor::final_messages_delta_usage(
        15,
        Some(25),
        0,
        None,
    ))
    .unwrap();
    assert_eq!(delta["output_tokens"], 15);
    assert_eq!(delta["input_tokens"], 25);
    assert_eq!(delta["cache_creation_input_tokens"], 0);
    assert_eq!(delta["cache_read_input_tokens"], 0);
}

/// The final message_delta splits the engine's prompt count as the wire
/// does: the input outside the cache beside the hit as
/// `cache_read_input_tokens`, both integers, their sum the prompt; the
/// creation counter stays zero.
#[test]
fn message_delta_cache_read_input_tokens_is_the_engines_hit() {
    let delta = serde_json::to_value(StreamingProcessor::final_messages_delta_usage(
        15,
        Some(945),
        896,
        None,
    ))
    .unwrap();
    assert_eq!(delta["input_tokens"], 49);
    assert_eq!(delta["cache_read_input_tokens"], 896);
    assert_eq!(delta["cache_creation_input_tokens"], 0);
}

/// The `message_start` skeleton carries every key the public API writes
/// on a message's usage; the final delta carries the thinking tokens of a
/// turn that ran with thinking and no such key otherwise.
#[test]
fn messages_usage_always_present_keys_and_thinking_tokens() {
    let start = serde_json::to_value(StreamingProcessor::initial_messages_usage(25)).unwrap();
    // The skeleton reports the prompt's count, as the public API's reference
    // stream does, and no output yet.
    assert_eq!(start["input_tokens"], 25);
    assert_eq!(start["output_tokens"], 0);
    assert_eq!(
        start["cache_creation"],
        serde_json::json!({"ephemeral_5m_input_tokens": 0, "ephemeral_1h_input_tokens": 0})
    );
    assert_eq!(start["service_tier"], "standard");
    assert_eq!(start["inference_geo"], "not_available");

    let plain = serde_json::to_value(StreamingProcessor::final_messages_delta_usage(
        15,
        Some(25),
        0,
        None,
    ))
    .unwrap();
    assert!(plain.get("output_tokens_details").is_none());
    let thinking = serde_json::to_value(StreamingProcessor::final_messages_delta_usage(
        15,
        Some(25),
        0,
        Some(9),
    ))
    .unwrap();
    assert_eq!(thinking["output_tokens_details"]["thinking_tokens"], 9);
}

/// A clean EOF without a `Complete` message has no authoritative prompt
/// count: `input_tokens` must serialize as null, not a fabricated zero.
#[test]
fn message_delta_input_tokens_null_without_authoritative_usage() {
    let delta = serde_json::to_value(StreamingProcessor::final_messages_delta_usage(
        15, None, 0, None,
    ))
    .unwrap();
    assert!(delta.get("input_tokens").is_some_and(Value::is_null));
    assert_eq!(delta["cache_creation_input_tokens"], 0);
}

/// Tokenizer whose decode always fails, simulating a broken deployment
/// (corrupt or mismatched tokenizer files).
struct FailingTokenizer {
    special_tokens: llm_tokenizer::SpecialTokens,
}

impl llm_tokenizer::Encoder for FailingTokenizer {
    fn encode(
        &self,
        _input: &str,
        _add_special_tokens: bool,
    ) -> anyhow::Result<llm_tokenizer::Encoding> {
        Err(anyhow::anyhow!("encode is not supported"))
    }

    fn encode_batch(
        &self,
        _inputs: &[&str],
        _add_special_tokens: bool,
    ) -> anyhow::Result<Vec<llm_tokenizer::Encoding>> {
        Err(anyhow::anyhow!("encode_batch is not supported"))
    }
}

impl llm_tokenizer::Decoder for FailingTokenizer {
    fn decode(&self, _token_ids: &[u32], _skip_special_tokens: bool) -> anyhow::Result<String> {
        Err(anyhow::anyhow!("tokenizer decode failed"))
    }

    fn finish_decode(
        &self,
        _ids: &mut Vec<u32>,
        _prefix: &mut String,
        _prefix_index: &mut usize,
        _skip_special_tokens: bool,
    ) -> anyhow::Result<llm_tokenizer::DecodeStep> {
        Err(anyhow::anyhow!("pending token decode failed"))
    }
}

impl Tokenizer for FailingTokenizer {
    fn vocab_size(&self) -> usize {
        0
    }

    fn get_special_tokens(&self) -> &llm_tokenizer::SpecialTokens {
        &self.special_tokens
    }

    fn token_to_id(&self, _token: &str) -> Option<u32> {
        None
    }

    fn id_to_token(&self, _id: u32) -> Option<String> {
        None
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
}

#[test]
fn process_chunk_tokens_propagates_decode_errors() {
    // A decode error must surface instead of being swallowed as `Held`,
    // which would drop the text and let a configured stop silently miss.
    let tokenizer = Arc::new(FailingTokenizer {
        special_tokens: llm_tokenizer::SpecialTokens::default(),
    });
    let config = llm_tokenizer::StopSequenceConfig::default().with_stop_sequence("STOP");
    let mut decoder = StopSequenceDecoder::new(tokenizer, config, false);

    let result = StreamingProcessor::process_chunk_tokens(&mut decoder, &[1, 2]);

    let err = result.expect_err("decode failure must propagate");
    assert!(err.contains("Stop decoder failed to process token"));
}

#[test]
fn finish_preserves_pending_decode_errors() {
    let tokenizer = Arc::new(FailingTokenizer {
        special_tokens: llm_tokenizer::SpecialTokens::default(),
    });
    let mut decoder = StopSequenceDecoder::new(
        tokenizer,
        llm_tokenizer::StopSequenceConfig::default(),
        false,
    );
    let error = decoder
        .finish()
        .expect_err("EOF decode error must propagate");
    assert!(error.to_string().contains("pending token decode failed"));
}

/// The SSE frame of a Messages event written the plain way: the event's type line, then the
/// whole event through serde.
fn serialized_messages_event(event: &MessageStreamEvent) -> Vec<u8> {
    let mut bytes = format!(
        "event: {}\ndata: ",
        StreamingProcessor::message_event_type_name(event)
    )
    .into_bytes();
    serde_json::to_writer(&mut bytes, event).expect("the event serializes");
    bytes.extend_from_slice(b"\n\n");
    bytes
}

/// The one-pass `content_block_delta` frames write exactly the bytes of the
/// serialized event, so the literal head can never drift from serde's walk of
/// the two tagged enums: every string delta variant, several block indices and
/// texts that need escaping go through both and compare; the citations delta
/// and the other events keep the serialized whole.
#[test]
fn messages_delta_frames_write_the_bytes_of_the_serialized_event() {
    fn formatted(event: &MessageStreamEvent) -> Vec<u8> {
        let mut buffer = BytesMut::with_capacity(64);
        StreamingProcessor::format_messages_sse_into(&mut buffer, event)
            .expect("the event formats");
        buffer.to_vec()
    }
    let texts = [
        "",
        "Hello",
        "say \"hi\"",
        "back\\slash",
        "tab\tnewline\ncarriage\r",
        "\u{1f}control\u{7f}",
        "caf\u{e9} \u{1f600} \u{2028}",
        "{\"partial\": [1, 2",
    ];
    for index in [0u32, 1, 7, 1234, u32::MAX] {
        for text in texts {
            let deltas = [
                ContentBlockDelta::TextDelta {
                    text: text.to_string(),
                },
                ContentBlockDelta::InputJsonDelta {
                    partial_json: text.to_string(),
                },
                ContentBlockDelta::ThinkingDelta {
                    thinking: text.to_string(),
                },
                ContentBlockDelta::SignatureDelta {
                    signature: text.to_string(),
                },
            ];
            for delta in deltas {
                let event = MessageStreamEvent::ContentBlockDelta { index, delta };
                assert_eq!(
                    formatted(&event),
                    serialized_messages_event(&event),
                    "index {index}, text {text:?}"
                );
            }
        }
    }
    let citation = MessageStreamEvent::ContentBlockDelta {
        index: 2,
        delta: ContentBlockDelta::CitationsDelta {
            citation: messages::Citation::CharLocation(messages::CharLocationCitation {
                cited_text: "cited".to_string(),
                document_index: 0,
                document_title: Some("title".to_string()),
                start_char_index: 3,
                end_char_index: 8,
                file_id: None,
            }),
        },
    };
    assert_eq!(formatted(&citation), serialized_messages_event(&citation));
    let stop = MessageStreamEvent::ContentBlockStop { index: 3 };
    assert_eq!(formatted(&stop), serialized_messages_event(&stop));
    assert_eq!(
        formatted(&stop),
        b"event: content_block_stop\ndata: {\"type\":\"content_block_stop\",\"index\":3}\n\n"
    );
}

/// The chat writer stops at the flush bound and resumes: a step of many
/// events (content and reasoning in turns, since consecutive content events
/// merge on push) is written by calls that each return at the bound, the
/// caller splitting the frame off between them, and the frames hold every
/// event's text in order, each frame at most the bound plus the event that
/// crossed it.
#[test]
fn the_chat_writer_returns_at_the_bound_and_resumes_with_the_next_event() {
    use super::character_tokenizer::CharacterTokenizer;

    const EVENTS: usize = 600;
    const ONE_EVENT: usize = 1024;
    let frame = ChatChunkFrame::new("chatcmpl-1", "model-x", 1_700_000_000, Some("v7"));
    let texts: Vec<String> = (0..EVENTS)
        .map(|i| {
            format!(
                "{}{i:04}-{}",
                if i % 2 == 0 { 'c' } else { 'r' },
                "x".repeat(40)
            )
        })
        .collect();
    let mut events = Events::new();
    for (i, text) in texts.iter().enumerate() {
        let text = symphony::event::Text::new(text.as_str(), 1);
        if i % 2 == 0 {
            events.push(Event::Content(text));
        } else {
            events.push(Event::Reasoning(text));
        }
    }
    let mut buffer = BytesMut::new();
    let mut logprobs = None;
    let tokenizer: Arc<dyn Tokenizer> = Arc::new(CharacterTokenizer::default());
    let mut frames: Vec<Vec<u8>> = Vec::new();
    let mut pending = events.consume();
    while StreamingProcessor::write_events(
        &mut buffer,
        &frame,
        0,
        &mut pending,
        None,
        &mut logprobs,
        &tokenizer,
        None,
        None,
        false,
    ) {
        assert!(
            buffer.len() >= CHUNK_FLUSH_BYTES && buffer.len() < CHUNK_FLUSH_BYTES + ONE_EVENT,
            "the writer returned at the bound: {} bytes",
            buffer.len()
        );
        frames.push(buffer.split().to_vec());
    }
    drop(pending);
    frames.push(buffer.split().to_vec());
    assert!(
        frames.len() > 2,
        "the step left in more than two frames: {}",
        frames.len()
    );
    let all: Vec<u8> = frames.concat();
    let mut at = 0;
    for text in &texts {
        let found = all[at..]
            .windows(text.len())
            .position(|window| window == text.as_bytes())
            .unwrap_or_else(|| panic!("{text} missing or out of order"));
        at += found + text.len();
    }
    assert_eq!(
        all.windows(6).filter(|&window| window == b"data: ").count(),
        EVENTS,
        "every event left exactly once across the flushes"
    );
}

/// A bare text delta's logprobs written straight from the engine message's
/// view are byte for byte the serialized choice carrying the converted
/// object (which [`text_delta`] reads as a bare delta): over a column wire
/// and the record wire, requested candidate counts of none, fewer than, as
/// many as and more than the engine ranked, a position without candidates,
/// tokens whose text needs escaping, is empty or holds a replacement
/// character, logprobs that are negative, zero, large, tiny and not finite,
/// an empty view (`"content":null`), both text fields and the usage tail's
/// three shapes.
#[test]
fn text_delta_logprobs_frames_write_the_bytes_of_the_serialized_choice() {
    use std::{borrow::Cow, cell::Cell};

    use openai_protocol::chat::{ChatMessageDeltaRef, ChatStreamChoiceRef};
    use smg_grpc_client::{trtllm_proto as trtllm, vllm_proto as vllm};

    use crate::routers::grpc::{proto_wrapper::ProtoOutputLogProbs, utils::convert_proto_logprobs};

    let decodes = Cell::new(0);
    let decode = |id: u32| -> String {
        decodes.set(decodes.get() + 1);
        match id {
            1 => "he".to_string(),
            2 => " said \"hi\" \\".to_string(),
            3 => "\n".to_string(),
            4 => "\u{FFFD}".to_string(),
            5 => String::new(),
            6 => " \u{1F642} ünïcödé".to_string(),
            other => format!("<token_{other}>"),
        }
    };
    let columns = vllm::OutputLogProbs {
        token_logprobs: vec![-0.125, -0.0, f32::NEG_INFINITY, 0.0],
        token_ids: vec![1, 2, 4, 5],
        top_logprobs: vec![
            vllm::TopLogProbs {
                values: vec![-0.125, -1.5, -2.0, -3.25, -1e-7, f32::NAN],
                token_ids: vec![1, 2, 3, 4, 5, 6],
            },
            vllm::TopLogProbs {
                values: vec![],
                token_ids: vec![],
            },
            vllm::TopLogProbs {
                values: vec![1234.5678],
                token_ids: vec![9],
            },
            vllm::TopLogProbs {
                values: vec![f32::INFINITY, -0.5],
                token_ids: vec![5, 6],
            },
        ],
    };
    let candidate = |token_id, logprob| trtllm::TopLogprob { token_id, logprob };
    let records = vec![
        trtllm::TokenLogprob {
            token_id: 1,
            logprob: -0.125,
            top_logprobs: vec![candidate(3, -1.5), candidate(1, -2.0)],
        },
        trtllm::TokenLogprob {
            token_id: 6,
            logprob: -2.0,
            top_logprobs: vec![],
        },
    ];
    let empty = vllm::OutputLogProbs {
        token_logprobs: vec![],
        token_ids: vec![],
        top_logprobs: vec![],
    };
    // Counts include the chosen tokens and the requested candidates with different IDs.
    let cases = [
        (ProtoOutputLogProbs::Vllm(&columns), [4, 5, 7, 11, 11]),
        (ProtoOutputLogProbs::Trtllm(&records), [2, 3, 3, 3, 3]),
        (ProtoOutputLogProbs::Vllm(&empty), [0; 5]),
    ];
    let frame = ChatChunkFrame::new("chatcmpl-1", "model-x", 1_700_000_000, Some("v7"));
    for (view, counts) in cases {
        for (requested, expected_decodes) in [0, 1, 2, 6, 20].into_iter().zip(counts) {
            let converted = convert_proto_logprobs(view, Some(requested), decode);
            assert_eq!(
                decodes.replace(0),
                expected_decodes,
                "unary top {requested}"
            );
            for field in [TextDelta::Content, TextDelta::Reasoning] {
                for text in ["a", "he said \"hi\" \\ done", ""] {
                    let choice = ChatStreamChoiceRef {
                        index: 3,
                        delta: ChatMessageDeltaRef {
                            role: None,
                            content: (field == TextDelta::Content).then_some(Cow::Borrowed(text)),
                            tool_calls: None,
                            reasoning_content: (field == TextDelta::Reasoning)
                                .then_some(Cow::Borrowed(text)),
                        },
                        logprobs: Some(converted.clone()),
                        finish_reason: None,
                        matched_stop: None,
                    };
                    let Some((read_field, read_text)) = text_delta(&choice) else {
                        panic!("a bare delta with logprobs reads as one: {field:?} {text:?}");
                    };
                    assert_eq!((read_field, read_text), (field, text));
                    for (usage, emit_usage_null) in [
                        (None, false),
                        (None, true),
                        (Some(Usage::from_counts(3, 2)), false),
                    ] {
                        let mut expected = BytesMut::new();
                        frame.write_chunk(&mut expected, &choice, usage.as_ref(), emit_usage_null);
                        let mut got = BytesMut::new();
                        frame.write_text_delta_logprobs_view(
                            &mut got,
                            3,
                            field,
                            text,
                            view,
                            requested,
                            decode,
                            usage.as_ref(),
                            emit_usage_null,
                        );
                        assert_eq!(
                            decodes.replace(0),
                            expected_decodes,
                            "stream top {requested}"
                        );
                        assert_eq!(
                            got,
                            expected,
                            "{view:?} requested {requested} {field:?} {text:?} usage {} placeholder {emit_usage_null}",
                            usage.is_some()
                        );
                    }
                }
            }
        }
    }
}
