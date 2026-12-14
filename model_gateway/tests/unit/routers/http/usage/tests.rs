use super::*;
use crate::{
    config::types::PolicyConfig,
    observability::metrics::test_support::render_with_recorder,
    policies::PolicyRegistry,
    routers::common::{
        place_request::callers::limiting_tokens_on,
        placement::tests::{heard_request, Heard},
    },
};

#[test]
fn buffered_usage_extracts_chat_responses_and_messages_with_cache_fields() {
    let chat = br#"{
        "id": "chatcmpl-1",
        "usage": {
            "prompt_tokens": 120,
            "completion_tokens": 30,
            "total_tokens": 150,
            "prompt_tokens_details": {"cached_tokens": 90}
        }
    }"#;
    assert_eq!(
        extract_buffered_usage(CHAT_COMPLETIONS_ROUTE, chat),
        Some(ReportedUsage {
            input_tokens: 120,
            output_tokens: 30,
            cached_tokens: Some(90),
            cache_write_tokens: None,
        })
    );

    let responses = br#"{
        "id": "resp-1",
        "usage": {
            "input_tokens": 200,
            "output_tokens": 45,
            "total_tokens": 245,
            "input_tokens_details": {"cached_tokens": 150}
        }
    }"#;
    assert_eq!(
        extract_buffered_usage(RESPONSES_ROUTE, responses),
        Some(ReportedUsage {
            input_tokens: 200,
            output_tokens: 45,
            cached_tokens: Some(150),
            cache_write_tokens: None,
        })
    );

    let messages = br#"{
        "id": "msg-1",
        "usage": {
            "input_tokens": 50,
            "cache_read_input_tokens": 900,
            "cache_creation_input_tokens": 25,
            "output_tokens": 17
        }
    }"#;
    assert_eq!(
        extract_buffered_usage(MESSAGES_ROUTE, messages),
        Some(ReportedUsage {
            input_tokens: 975,
            output_tokens: 17,
            cached_tokens: Some(900),
            cache_write_tokens: Some(25),
        })
    );
}

#[test]
fn buffered_usage_distinguishes_explicit_zero_from_absent_and_rejects_malformed() {
    let explicit_zero = br#"{"usage":{"prompt_tokens":0,"completion_tokens":0,"prompt_tokens_details":{"cached_tokens":0}}}"#;
    assert_eq!(
        extract_buffered_usage(CHAT_COMPLETIONS_ROUTE, explicit_zero),
        Some(ReportedUsage {
            input_tokens: 0,
            output_tokens: 0,
            cached_tokens: Some(0),
            cache_write_tokens: None,
        })
    );

    let absent_cache =
        br#"{"usage":{"prompt_tokens":10,"completion_tokens":5,"prompt_tokens_details":null}}"#;
    assert_eq!(
        extract_buffered_usage(CHAT_COMPLETIONS_ROUTE, absent_cache),
        Some(ReportedUsage {
            input_tokens: 10,
            output_tokens: 5,
            cached_tokens: None,
            cache_write_tokens: None,
        })
    );

    let clamped = br#"{"usage":{"prompt_tokens":10,"completion_tokens":5,"prompt_tokens_details":{"cached_tokens":99}}}"#;
    assert_eq!(
        extract_buffered_usage(CHAT_COMPLETIONS_ROUTE, clamped),
        Some(ReportedUsage {
            input_tokens: 10,
            output_tokens: 5,
            cached_tokens: Some(10),
            cache_write_tokens: None,
        })
    );

    assert_eq!(
        extract_buffered_usage(CHAT_COMPLETIONS_ROUTE, br#"{"id":"no-usage"}"#),
        None
    );
    assert_eq!(
        extract_buffered_usage(
            CHAT_COMPLETIONS_ROUTE,
            br#"{"usage":{"prompt_tokens":"bad","completion_tokens":1}}"#,
        ),
        None
    );
    assert_eq!(
        extract_buffered_usage(
            "/generate",
            br#"{"usage":{"prompt_tokens":1,"completion_tokens":1}}"#
        ),
        None
    );
}

#[test]
fn buffered_usage_validates_counts_and_keeps_the_last_value_of_a_repeated_key() {
    let read = |usage: &str| {
        extract_buffered_usage(
            CHAT_COMPLETIONS_ROUTE,
            format!(r#"{{"usage":{usage}}}"#).as_bytes(),
        )
    };
    let counts = |input_tokens, output_tokens, cached_tokens| {
        Some(ReportedUsage {
            input_tokens,
            output_tokens,
            cached_tokens,
            cache_write_tokens: None,
        })
    };
    // A repeated key keeps its last value, in the usage and in its details.
    assert_eq!(
        read(r#"{"prompt_tokens":"x","completion_tokens":1,"prompt_tokens":5}"#),
        counts(5, 1, None)
    );
    assert_eq!(
        read(r#"{"prompt_tokens":5,"completion_tokens":1,"prompt_tokens":"x"}"#),
        None
    );
    assert_eq!(
        read(
            r#"{"prompt_tokens":5,"completion_tokens":1,"prompt_tokens_details":{"cached_tokens":4,"cached_tokens":2}}"#
        ),
        counts(5, 1, Some(2))
    );
    assert_eq!(
        read(
            r#"{"prompt_tokens":5,"completion_tokens":1,"prompt_tokens_details":{"cached_tokens":4},"prompt_tokens_details":null}"#
        ),
        counts(5, 1, None)
    );
    // A key is read by its decoded text.
    let backslash = char::from(92);
    assert_eq!(
        read(&format!(
            r#"{{"prompt{backslash}u005ftokens":5,"completion_tokens":1}}"#
        )),
        counts(5, 1, None)
    );
    // A count is a whole number a u64 holds; details are null or an object.
    for count in [
        r#""5""#,
        "5.0",
        "-1",
        "18446744073709551616",
        "null",
        "[5]",
        r#"{"n":5}"#,
    ] {
        let usage = format!(r#"{{"prompt_tokens":{count},"completion_tokens":1}}"#);
        assert_eq!(read(&usage), None, "{usage}");
    }
    for details in ["3", r#""x""#, "[]", "true"] {
        let usage = format!(
            r#"{{"prompt_tokens":5,"completion_tokens":1,"prompt_tokens_details":{details}}}"#
        );
        assert_eq!(read(&usage), None, "{usage}");
    }
    // A value no route reads is still read whole: a text a JSON value refuses
    // (a number past the range of a float, a lone surrogate, a nesting past
    // the depth bound) reads none.
    let nested = format!("{}{}", "[".repeat(200), "]".repeat(200));
    for refused in ["1e400".to_owned(), format!(r#""{backslash}ud800""#), nested] {
        let usage = format!(r#"{{"prompt_tokens":5,"completion_tokens":1,"other":{refused}}}"#);
        assert_eq!(read(&usage), None, "{usage}");
    }
    // A usage that is not an object reads none.
    for usage in ["5", "[1]", r#""usage""#] {
        assert_eq!(read(usage), None, "{usage}");
    }
    // Only explicit numeric fields contribute to usage. A private member does
    // not override its siblings, even when it comes first.
    let token = "$serde_json::private::RawValue";
    let text = r#"{\"prompt_tokens\":9,\"completion_tokens\":8}"#;
    assert_eq!(read(&format!(r#"{{"{token}":"{text}"}}"#)), None);
    assert_eq!(
        read(&format!(
            r#"{{"{token}":"{text}","prompt_tokens":5,"completion_tokens":1}}"#
        )),
        counts(5, 1, None)
    );
}

#[test]
fn buffered_messages_usage_whose_input_sum_overflows_reads_none() {
    // A messages input is its own count plus both cache counts: a sum past
    // a u64 reads no usage, not a saturated count.
    let max = u64::MAX;
    for cache in [
        r#""cache_read_input_tokens":1"#,
        r#""cache_creation_input_tokens":1"#,
    ] {
        let body = format!(r#"{{"usage":{{"input_tokens":{max},"output_tokens":1,{cache}}}}}"#);
        assert_eq!(
            extract_buffered_usage(MESSAGES_ROUTE, body.as_bytes()),
            None,
            "{body}"
        );
    }
}

#[test]
fn sse_chat_tracker_handles_arbitrary_splits_continuous_usage_and_unreported() {
    let stream = concat!(
        "data: {\"choices\":[{\"delta\":{\"content\":\"hi\"}}],\"usage\":null}\n\n",
        "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":10,\"completion_tokens\":1}}\r\n\r\n",
        "data:{\"choices\":[],\"usage\":{\"prompt_tokens\":10,\"completion_tokens\":4,\"prompt_tokens_details\":{\"cached_tokens\":6}}}\n\n",
        "data: [DONE]\n\n",
    );
    let mut tracker = SseUsageTracker::new(CHAT_COMPLETIONS_ROUTE);
    for chunk in stream.as_bytes().chunks(3) {
        tracker.feed(chunk);
    }
    assert_eq!(
        tracker.finish_clean(),
        UsageOutcome::Reported(ReportedUsage {
            input_tokens: 10,
            output_tokens: 4,
            cached_tokens: Some(6),
            cache_write_tokens: None,
        })
    );

    let mut no_usage = SseUsageTracker::new(CHAT_COMPLETIONS_ROUTE);
    no_usage.feed(b"data: {\"choices\":[{\"delta\":{\"content\":\"hi\"}}]}\n\ndata: [DONE]\n\n");
    assert_eq!(no_usage.finish_clean(), UsageOutcome::Unreported);
}

#[test]
fn sse_responses_tracker_reads_completed_and_incomplete_events() {
    for event_type in ["response.completed", "response.incomplete"] {
        let payload = format!(
            "event: {event_type}\ndata: {{\"type\":\"{event_type}\",\"response\":{{\"id\":\"r1\",\"usage\":{{\"input_tokens\":40,\"output_tokens\":9,\"input_tokens_details\":{{\"cached_tokens\":32}}}}}}}}\n\n"
        );
        let mut tracker = SseUsageTracker::new(RESPONSES_ROUTE);
        for chunk in payload.as_bytes().chunks(7) {
            tracker.feed(chunk);
        }
        assert_eq!(
            tracker.finish_clean(),
            UsageOutcome::Reported(ReportedUsage {
                input_tokens: 40,
                output_tokens: 9,
                cached_tokens: Some(32),
                cache_write_tokens: None,
            }),
            "{event_type}"
        );
    }
}

#[test]
fn sse_messages_tracker_combines_start_and_delta_and_marks_interrupted() {
    let stream = concat!(
        "event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"id\":\"msg_1\",\"usage\":{\"input_tokens\":20,\"cache_read_input_tokens\":100,\"cache_creation_input_tokens\":10,\"output_tokens\":1}}}\n\n",
        "event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"hello\"}}\n\n",
        "event: message_delta\ndata: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\"},\"usage\":{\"input_tokens\":null,\"cache_read_input_tokens\":null,\"cache_creation_input_tokens\":null,\"output_tokens\":14}}\n\n",
        "event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n",
    );
    let mut tracker = SseUsageTracker::new(MESSAGES_ROUTE);
    for chunk in stream.as_bytes().chunks(11) {
        tracker.feed(chunk);
    }
    assert_eq!(
        tracker.finish_clean(),
        UsageOutcome::Reported(ReportedUsage {
            input_tokens: 130,
            output_tokens: 14,
            cached_tokens: Some(100),
            cache_write_tokens: Some(10),
        })
    );

    let mut incomplete = SseUsageTracker::new(MESSAGES_ROUTE);
    incomplete.feed(b"event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"usage\":{\"input_tokens\":20,\"output_tokens\":1}}}\n\n");
    assert_eq!(incomplete.finish_clean(), UsageOutcome::Unreported);

    let mut malformed_delta = SseUsageTracker::new(MESSAGES_ROUTE);
    malformed_delta.feed(concat!(
        "event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"usage\":{\"input_tokens\":20,\"output_tokens\":1}}}\n\n",
        "event: message_delta\ndata: {\"type\":\"message_delta\",\"usage\":\"bad\"}\n\n",
    ).as_bytes());
    assert_eq!(malformed_delta.finish_clean(), UsageOutcome::Unreported);
}

#[test]
fn sse_messages_usage_whose_input_sum_overflows_reads_none() {
    // A streamed messages input is its own count plus both cache counts: a
    // sum past a u64 reads no usage, not a saturated count.
    let max = u64::MAX;
    for cache in [
        r#""cache_read_input_tokens":1"#,
        r#""cache_creation_input_tokens":1"#,
    ] {
        let start = format!(
            r#"{{"type":"message_start","message":{{"usage":{{"input_tokens":{max},"output_tokens":1,{cache}}}}}}}"#
        );
        let stream = format!(
            "event: message_start\ndata: {start}\n\nevent: message_stop\ndata: {{\"type\":\"message_stop\"}}\n\n"
        );
        let mut tracker = SseUsageTracker::new(MESSAGES_ROUTE);
        tracker.feed(stream.as_bytes());
        assert_eq!(tracker.finish_clean(), UsageOutcome::Unreported, "{stream}");
    }
}

#[test]
fn sse_tracker_skips_oversized_event_and_parses_later_usage() {
    let huge = format!(
        "data: {{\"text\":\"{}\"}}\n\n",
        "x".repeat(MAX_SSE_USAGE_EVENT_BYTES + 64)
    );
    let tail =
        "data: {\"usage\":{\"prompt_tokens\":12,\"completion_tokens\":3}}\n\ndata: [DONE]\n\n";
    let mut tracker = SseUsageTracker::new(CHAT_COMPLETIONS_ROUTE);
    tracker.feed(huge.as_bytes());
    tracker.feed(tail.as_bytes());
    assert_eq!(
        tracker.finish_clean(),
        UsageOutcome::Reported(ReportedUsage {
            input_tokens: 12,
            output_tokens: 3,
            cached_tokens: None,
            cache_write_tokens: None,
        })
    );
}

#[test]
fn sse_tracker_ends_lines_at_cr_lf_and_crlf_split_across_chunks() {
    let chat_usage = ReportedUsage {
        input_tokens: 10,
        output_tokens: 2,
        cached_tokens: None,
        cache_write_tokens: None,
    };

    let mut cr_only = SseUsageTracker::new(CHAT_COMPLETIONS_ROUTE);
    cr_only.feed(b"data: {\"usage\":{\"prompt_tokens\":10,\"completion_tokens\":2}}\r\r");
    assert_eq!(cr_only.finish_clean(), UsageOutcome::Reported(chat_usage));

    // One byte per chunk splits every CRLF: each must stay one line end, or
    // the blank line it fakes dispatches the first `data:` line alone and
    // the JSON spread over both lines never parses.
    let crlf = concat!(
        "data: {\"usage\":{\"prompt_tokens\":10,\r\n",
        "data: \"completion_tokens\":2}}\r\n\r\n",
    );
    let mut split = SseUsageTracker::new(CHAT_COMPLETIONS_ROUTE);
    for byte in crlf.as_bytes().chunks(1) {
        split.feed(byte);
    }
    assert_eq!(split.finish_clean(), UsageOutcome::Reported(chat_usage));
}

#[test]
fn sse_tracker_discards_an_event_the_stream_ends_without_its_blank_line() {
    let mut unterminated = SseUsageTracker::new(CHAT_COMPLETIONS_ROUTE);
    unterminated.feed(b"data: {\"usage\":{\"prompt_tokens\":10,\"completion_tokens\":2}}");
    assert_eq!(unterminated.finish_clean(), UsageOutcome::Unreported);

    let mut line_only = SseUsageTracker::new(CHAT_COMPLETIONS_ROUTE);
    line_only.feed(b"data: {\"usage\":{\"prompt_tokens\":10,\"completion_tokens\":2}}\n");
    assert_eq!(line_only.finish_clean(), UsageOutcome::Unreported);

    let mut dispatched_then_cut = SseUsageTracker::new(CHAT_COMPLETIONS_ROUTE);
    dispatched_then_cut.feed(
        concat!(
            "data: {\"usage\":{\"prompt_tokens\":10,\"completion_tokens\":2}}\n\n",
            "data: {\"usage\":{\"prompt_tokens\":10,\"completion_tokens\":9}}",
        )
        .as_bytes(),
    );
    assert_eq!(
        dispatched_then_cut.finish_clean(),
        UsageOutcome::Reported(ReportedUsage {
            input_tokens: 10,
            output_tokens: 2,
            cached_tokens: None,
            cache_write_tokens: None,
        })
    );
}

/// However the chunk ends fall, a stream reads as it does one byte a chunk:
/// a line or an event that lies whole in a chunk goes by the same rules as
/// one a chunk end cuts.
#[test]
fn sse_tracker_reads_a_stream_the_same_however_it_is_chunked() {
    let chat = |input_tokens, output_tokens| {
        UsageOutcome::Reported(ReportedUsage {
            input_tokens,
            output_tokens,
            cached_tokens: None,
            cache_write_tokens: None,
        })
    };
    let cases = [
        // Only the public token fields count, even in a nested Responses event.
        (
            RESPONSES_ROUTE,
            concat!(
                r#"data: {"type":"response.completed","response":{"usage":{"$serde_json::private::RawValue":"ignored","#,
                r#""input_tokens":5,"output_tokens":1}}}"#,
                "\n\n",
            ),
            chat(5, 1),
        ),
        // LF, CRLF and CR line ends; the last usage wins.
        (
            CHAT_COMPLETIONS_ROUTE,
            concat!(
                "data: {\"choices\":[{\"delta\":{\"content\":\"hi\"}}]}\n\n",
                "data: {\"usage\":{\"prompt_tokens\":10,\"completion_tokens\":1}}\r\n\r\n",
                "data: {\"usage\":{\"prompt_tokens\":10,\"completion_tokens\":2}}\r\r",
                "data: [DONE]\n\n",
            ),
            chat(10, 2),
        ),
        // A comment and other fields around a `data:` field with no space.
        (
            CHAT_COMPLETIONS_ROUTE,
            ": keep-alive\n\nevent: message\nid: 7\ndata:{\"usage\":{\"prompt_tokens\":3,\"completion_tokens\":4}}\nretry: 5\n\n",
            chat(3, 4),
        ),
        // One event over data lines, the first and the last of them empty.
        (
            CHAT_COMPLETIONS_ROUTE,
            "data:\ndata: {\"usage\":{\"prompt_tokens\":5,\ndata: \"completion_tokens\":6}}\ndata:\n\n",
            chat(5, 6),
        ),
        // Two data lines of one event are joined: two whole frames do not
        // parse as one, so the usage before them stands.
        (
            CHAT_COMPLETIONS_ROUTE,
            concat!(
                "data: {\"usage\":{\"prompt_tokens\":7,\"completion_tokens\":8}}\n\n",
                "data: {\"usage\":{\"prompt_tokens\":1,\"completion_tokens\":1}}\n",
                "data: {\"usage\":{\"prompt_tokens\":2,\"completion_tokens\":2}}\n\n",
            ),
            chat(7, 8),
        ),
        // An event the stream ends without its blank line is discarded.
        (
            CHAT_COMPLETIONS_ROUTE,
            concat!(
                "data: {\"usage\":{\"prompt_tokens\":9,\"completion_tokens\":9}}\n\n",
                "data: {\"usage\":{\"prompt_tokens\":1,\"completion_tokens\":1}}\n",
            ),
            chat(9, 9),
        ),
        (
            RESPONSES_ROUTE,
            concat!(
                "event: response.output_text.delta\ndata: {\"type\":\"response.output_text.delta\",\"delta\":\"usage\"}\n\n",
                "event: response.completed\ndata: {\"type\":\"response.completed\",\"response\":{\"id\":\"r1\",\"usage\":{\"input_tokens\":40,\"output_tokens\":9,\"input_tokens_details\":{\"cached_tokens\":32}}}}\n\n",
            ),
            UsageOutcome::Reported(ReportedUsage {
                input_tokens: 40,
                output_tokens: 9,
                cached_tokens: Some(32),
                cache_write_tokens: None,
            }),
        ),
        (
            MESSAGES_ROUTE,
            concat!(
                "event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"id\":\"msg_1\",\"usage\":{\"input_tokens\":20,\"cache_read_input_tokens\":100,\"cache_creation_input_tokens\":10,\"output_tokens\":1}}}\n\n",
                "event: content_block_delta\r\ndata: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"hello\"}}\r\n\r\n",
                "event: message_delta\ndata: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\"},\"usage\":{\"input_tokens\":null,\"cache_read_input_tokens\":null,\"cache_creation_input_tokens\":null,\"output_tokens\":14}}\n\n",
                "event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n",
            ),
            UsageOutcome::Reported(ReportedUsage {
                input_tokens: 130,
                output_tokens: 14,
                cached_tokens: Some(100),
                cache_write_tokens: Some(10),
            }),
        ),
    ];
    for (route, stream, expected) in cases {
        let bytes = stream.as_bytes();
        let mut bytewise = SseUsageTracker::new(route);
        for byte in bytes.chunks(1) {
            bytewise.feed(byte);
        }
        assert_eq!(
            bytewise.finish_clean(),
            expected,
            "one byte a chunk: {stream:?}"
        );

        for cut in 0..bytes.len() {
            let mut split = SseUsageTracker::new(route);
            split.feed(&bytes[..cut]);
            split.feed(&bytes[cut..]);
            assert_eq!(split.finish_clean(), expected, "cut at {cut}: {stream:?}");
        }
    }
}

/// An event is dropped whole when a line of it or its joined data passes the
/// bound, wherever the chunk ends fall, and the event behind it is read.
#[test]
fn sse_tracker_drops_a_whole_event_over_a_bound_however_it_is_chunked() {
    let usage = |output_tokens: u64| {
        format!(
            "data: {{\"usage\":{{\"prompt_tokens\":1,\"completion_tokens\":{output_tokens}}}}}\n"
        )
    };
    let filler = |bytes: usize| format!("data: {}\n", "x".repeat(bytes));
    let over = MAX_SSE_USAGE_EVENT_BYTES + 64;
    let half = MAX_SSE_USAGE_EVENT_BYTES / 2 + 64;
    let dropped_events = [
        // A line over the bound, then a data line of the same event.
        [filler(over), usage(2)].concat(),
        // A data line, then a line of the same event over the bound.
        [usage(3), filler(over)].concat(),
        // Lines under the bound whose joined data passes it.
        [filler(half), filler(half), usage(4)].concat(),
        [usage(5), filler(half), filler(half)].concat(),
    ];
    for event in dropped_events {
        let alone = format!("{event}\n");
        let followed = format!("{event}\n{}\n", usage(9));
        for (stream, expected) in [
            (&alone, UsageOutcome::Unreported),
            (
                &followed,
                UsageOutcome::Reported(ReportedUsage {
                    input_tokens: 1,
                    output_tokens: 9,
                    cached_tokens: None,
                    cache_write_tokens: None,
                }),
            ),
        ] {
            let bytes = stream.as_bytes();
            for cut in [0, 3, bytes.len() / 2, bytes.len() - 1] {
                let mut tracker = SseUsageTracker::new(CHAT_COMPLETIONS_ROUTE);
                tracker.feed(&bytes[..cut]);
                tracker.feed(&bytes[cut..]);
                assert_eq!(
                    tracker.finish_clean(),
                    expected,
                    "cut at {cut} of {}",
                    bytes.len()
                );
            }
        }
    }
}

/// A stream whose events lie whole in their chunks costs the tracker no
/// memory: nothing outlives its chunk, so neither buffer is ever allocated.
#[cfg(all(
    feature = "jemalloc-stats",
    not(target_env = "msvc"),
    not(target_env = "musl")
))]
#[test]
fn sse_tracker_allocates_nothing_for_events_that_lie_whole_in_their_chunks() {
    use crate::routers::grpc::testing::bytes_allocated_during;

    let chat = "data: {\"id\":\"chatcmpl-1\",\"object\":\"chat.completion.chunk\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"hello\"},\"finish_reason\":null}]}\n\n";
    let responses = "event: response.output_text.delta\ndata: {\"type\":\"response.output_text.delta\",\"output_index\":0,\"delta\":\"hello\"}\n\n";
    let messages = "event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"hello\"}}\n\n";
    for (route, event) in [
        (CHAT_COMPLETIONS_ROUTE, chat),
        (RESPONSES_ROUTE, responses),
        (MESSAGES_ROUTE, messages),
    ] {
        let two_events = event.repeat(2);
        let mut tracker = SseUsageTracker::new(route);
        let allocated = bytes_allocated_during(|| {
            for _ in 0..64 {
                tracker.feed(event.as_bytes());
                tracker.feed(two_events.as_bytes());
            }
        });
        assert_eq!(
            (
                allocated,
                tracker.line_buf.capacity(),
                tracker.event_data.capacity()
            ),
            (0, 0, 0),
            "{route}: bytes allocated over 192 events, then the bytes the line buffer and the event buffer hold"
        );
    }
}

/// A usage read builds no tree of the usage object: from a whole answer and
/// from a stream's usage event alike, it allocates less than the usage text
/// it reads.
#[cfg(all(
    feature = "jemalloc-stats",
    not(target_env = "msvc"),
    not(target_env = "musl")
))]
#[test]
fn a_usage_read_allocates_less_than_the_usage_text_it_reads() {
    use crate::routers::grpc::testing::bytes_allocated_during;

    let chat = r#"{"prompt_tokens":12,"completion_tokens":8,"total_tokens":20,"prompt_tokens_details":{"cached_tokens":4}}"#;
    let responses = r#"{"input_tokens":12,"input_tokens_details":{"cached_tokens":4},"output_tokens":8,"output_tokens_details":{"reasoning_tokens":0},"total_tokens":20}"#;
    let messages = r#"{"input_tokens":12,"cache_creation_input_tokens":0,"cache_read_input_tokens":4,"output_tokens":8}"#;
    let reads = [
        (
            CHAT_COMPLETIONS_ROUTE,
            chat,
            format!(
                r#"{{"id":"chatcmpl-1","choices":[{{"index":0,"message":{{"role":"assistant","content":"hi"}}}}],"usage":{chat}}}"#
            ),
            format!(r#"data: {{"id":"chatcmpl-1","choices":[],"usage":{chat}}}"#),
        ),
        (
            RESPONSES_ROUTE,
            responses,
            format!(r#"{{"id":"resp-1","output":[],"usage":{responses}}}"#),
            format!(
                r#"data: {{"type":"response.completed","response":{{"id":"resp-1","usage":{responses}}}}}"#
            ),
        ),
        (
            MESSAGES_ROUTE,
            messages,
            format!(
                r#"{{"id":"msg-1","content":[{{"type":"text","text":"hi"}}],"usage":{messages}}}"#
            ),
            format!(
                r#"data: {{"type":"message_start","message":{{"id":"msg-1","usage":{messages}}}}}"#
            ),
        ),
    ];
    for (route, usage, answer, event) in reads {
        let mut whole_read = None;
        let whole = bytes_allocated_during(|| {
            whole_read = extract_buffered_usage(route, answer.as_bytes());
        });
        let event = format!("{event}\n\n");
        let mut tracker = SseUsageTracker::new(route);
        let streamed = bytes_allocated_during(|| tracker.feed(event.as_bytes()));
        tracker.feed(b"data: {\"type\":\"message_stop\"}\n\n");
        assert!(
            whole_read.is_some(),
            "{route}: the whole answer states its usage"
        );
        assert_eq!(
            tracker.finish_clean(),
            whole_read.map_or(UsageOutcome::Unreported, UsageOutcome::Reported),
            "{route}: the stream states the usage of the whole answer"
        );
        let bound = u64::try_from(usage.len()).unwrap_or(u64::MAX);
        assert!(
            whole < bound && streamed < bound,
            "{route}: reading a usage text of {bound} bytes allocated {whole} bytes from a whole answer and {streamed} from a stream event"
        );
    }
}

#[test]
fn tenant_usage_target_renders_prometheus_series_cleanly() {
    let rendered = render_with_recorder(|| {
        let reported_target =
            TenantUsageTarget::new(Arc::from("team-a"), "qwen-32b", MESSAGES_ROUTE, "messages");
        reported_target.record(UsageOutcome::Reported(ReportedUsage {
            input_tokens: 100,
            output_tokens: 25,
            cached_tokens: Some(60),
            cache_write_tokens: Some(10),
        }));

        let unreported_target = TenantUsageTarget::new(
            Arc::from("team-b"),
            "qwen-32b",
            CHAT_COMPLETIONS_ROUTE,
            "chat",
        );
        unreported_target.record(UsageOutcome::Unreported);

        let interrupted_target = TenantUsageTarget::new(
            Arc::from("team-c"),
            "qwen-32b",
            RESPONSES_ROUTE,
            "responses",
        );
        interrupted_target.record(UsageOutcome::Interrupted);
    });

    for expected in [
        "smg_tenant_tokens_total{tenant=\"team-a\",model=\"qwen-32b\",endpoint=\"messages\",token_type=\"input\"} 100",
        "smg_tenant_tokens_total{tenant=\"team-a\",model=\"qwen-32b\",endpoint=\"messages\",token_type=\"output\"} 25",
        "smg_tenant_tokens_total{tenant=\"team-a\",model=\"qwen-32b\",endpoint=\"messages\",token_type=\"cached\"} 60",
        "smg_tenant_tokens_total{tenant=\"team-a\",model=\"qwen-32b\",endpoint=\"messages\",token_type=\"cache_write\"} 10",
        "smg_tenant_token_usage_outcomes_total{tenant=\"team-a\",model=\"qwen-32b\",endpoint=\"messages\",outcome=\"reported\"} 1",
        "smg_tenant_token_usage_outcomes_total{tenant=\"team-b\",model=\"qwen-32b\",endpoint=\"chat\",outcome=\"unreported\"} 1",
        "smg_tenant_token_usage_outcomes_total{tenant=\"team-c\",model=\"qwen-32b\",endpoint=\"responses\",outcome=\"interrupted\"} 1",
    ] {
        assert!(
            rendered.lines().any(|line| line == expected),
            "missing `{expected}` in:\n{rendered}"
        );
    }
    assert!(
        !rendered.contains("tenant=\"team-b\",model=\"qwen-32b\",endpoint=\"chat\",token_type="),
        "unreported response must not mint smg_tenant_tokens_total:\n{rendered}"
    );
}

/// The last word a hearing stage heard of a request.
fn last_heard(heard: &Heard) -> String {
    let heard = heard.lock().expect("the stage heard");
    heard.last().cloned().unwrap_or_default()
}

/// A registry whose callers' word says the spec in force limits tokens. A
/// spec sets that word by an admission that is on and states such a limit;
/// here it is set by hand.
fn limiting_tokens() -> PolicyRegistry {
    let policies = PolicyRegistry::new(PolicyConfig::RoundRobin);
    limiting_tokens_on(&policies);
    policies
}

/// A completions answer carries chat's `usage`, whole and streamed. It is
/// read for a request's end, and the tenant metrics' routes stay three.
#[test]
fn a_completions_answer_is_read_as_chats_and_the_metrics_routes_stay_three() {
    assert!(reads_usage(COMPLETIONS_ROUTE));
    assert!(!is_usage_route(COMPLETIONS_ROUTE));
    for route in [CHAT_COMPLETIONS_ROUTE, RESPONSES_ROUTE, MESSAGES_ROUTE] {
        assert!(reads_usage(route) && is_usage_route(route), "{route}");
    }
    for route in [
        "/generate",
        "/v1/embeddings",
        "/v1/classify",
        "/v1/rerank",
        "/v1/messages/count_tokens",
    ] {
        assert!(!reads_usage(route), "{route}");
    }

    let usage = ReportedUsage {
        input_tokens: 3,
        output_tokens: 2,
        cached_tokens: None,
        cache_write_tokens: None,
    };
    assert_eq!(
        extract_buffered_usage(
            COMPLETIONS_ROUTE,
            br#"{"choices":[{"text":"a"}],"usage":{"prompt_tokens":3,"completion_tokens":2}}"#,
        ),
        Some(usage)
    );

    let mut tracker = SseUsageTracker::new(COMPLETIONS_ROUTE);
    tracker.feed(
        b"data: {\"choices\":[{\"text\":\"a\"}]}\n\n\
          data: {\"choices\":[],\"usage\":{\"prompt_tokens\":3,\"completion_tokens\":2}}\n\n\
          data: [DONE]\n\n",
    );
    // What the events reported so far is what a clean end is recorded with.
    assert_eq!(tracker.reported(), Some(usage));
    assert_eq!(tracker.finish_clean(), UsageOutcome::Reported(usage));
}

/// Under a spec that limits tokens, a whole answer states its tokens on its
/// request's end where a stage hears that end, on the four routes the
/// reader reads. The cached tokens of a Messages answer are part of its
/// prompt's. An answer to a route nobody reads and one that carries no
/// usage state none: zero stays the word for a count nobody stated.
///
/// The cached part an answer states goes beside the two: the details'
/// `cached_tokens` of a chat, a completions and a responses answer, and
/// the tokens a Messages answer read from its cache. The tokens a Messages
/// answer wrote to its cache are part of its prompt and no cached part. An
/// answer that states a cached part of zero, or none, states no third
/// count.
#[test]
fn a_whole_answer_states_its_tokens_on_a_heard_end() {
    let limited = limiting_tokens();
    let chat: &[u8] = br#"{"id":"a","usage":{"prompt_tokens":7,"completion_tokens":9}}"#;
    let cases: [(&str, &[u8], &str); 10] = [
        (CHAT_COMPLETIONS_ROUTE, chat, "completed Ok 200 in 7 out 9"),
        (COMPLETIONS_ROUTE, chat, "completed Ok 200 in 7 out 9"),
        (
            CHAT_COMPLETIONS_ROUTE,
            CHAT_HIT,
            "completed Ok 200 in 7 out 9 cached 4",
        ),
        (
            COMPLETIONS_ROUTE,
            CHAT_HIT,
            "completed Ok 200 in 7 out 9 cached 4",
        ),
        (
            CHAT_COMPLETIONS_ROUTE,
            br#"{"usage":{"prompt_tokens":7,"completion_tokens":9,"prompt_tokens_details":{"cached_tokens":0}}}"#,
            "completed Ok 200 in 7 out 9",
        ),
        (
            RESPONSES_ROUTE,
            br#"{"usage":{"input_tokens":5,"output_tokens":3}}"#,
            "completed Ok 200 in 5 out 3",
        ),
        (
            RESPONSES_ROUTE,
            br#"{"usage":{"input_tokens":5,"output_tokens":3,"input_tokens_details":{"cached_tokens":2}}}"#,
            "completed Ok 200 in 5 out 3 cached 2",
        ),
        (
            MESSAGES_ROUTE,
            MESSAGES_HIT,
            "completed Ok 200 in 7 out 6 cached 2",
        ),
        ("/v1/embeddings", CHAT_HIT, "completed Ok 200"),
        (
            CHAT_COMPLETIONS_ROUTE,
            br#"{"id":"no-usage"}"#,
            "completed Ok 200",
        ),
    ];
    for (route, body, word) in cases {
        let (heard, guard, end) = heard_request();
        let (callers, cached) = (limited.callers(), CachedPart::Stated);
        read_whole(route, body, None, &end, callers, Some(1), cached);
        end.report(200, || true);
        drop((end, guard));
        assert_eq!(last_heard(&heard), word, "{route}");
    }
}

/// A chat answer whose prompt of seven tokens had four in its engine's
/// cache.
const CHAT_HIT: &[u8] = br#"{"usage":{"prompt_tokens":7,"completion_tokens":9,"prompt_tokens_details":{"cached_tokens":4}}}"#;
/// A Messages answer whose prompt of seven tokens had two read from its
/// cache and one written to it.
const MESSAGES_HIT: &[u8] = br#"{"usage":{"input_tokens":4,"cache_read_input_tokens":2,"cache_creation_input_tokens":1,"output_tokens":6}}"#;

/// The answer of a pair's decode states the prefix its engine was handed
/// as cached, whatever the prefill's cache held. So a pair's readers take
/// the two counts alone ([`CachedPart::NotRead`]): a whole answer and a
/// stream state no cached part on the decode's end, though each carries
/// one.
#[test]
fn a_pairs_decode_answer_states_no_cached_part() {
    let limited = limiting_tokens();
    let callers = limited.callers();
    let cases: [(&str, &[u8], &str); 2] = [
        (
            CHAT_COMPLETIONS_ROUTE,
            CHAT_HIT,
            "completed Ok 200 in 7 out 9",
        ),
        (MESSAGES_ROUTE, MESSAGES_HIT, "completed Ok 200 in 7 out 6"),
    ];
    for (route, body, word) in cases {
        let (heard, guard, end) = heard_request();
        read_whole(
            route,
            body,
            None,
            &end,
            callers,
            Some(1),
            CachedPart::NotRead,
        );
        end.report(200, || true);
        drop((end, guard));
        assert_eq!(last_heard(&heard), word, "{route}, whole");
    }

    for (cached, word) in [
        (CachedPart::Stated, "completed Ok 200 in 7 out 9 cached 4"),
        (CachedPart::NotRead, "completed Ok 200 in 7 out 9"),
    ] {
        let (heard, guard, end) = heard_request();
        let mut scan =
            StreamUsageObserver::for_readers(None, CHAT_COMPLETIONS_ROUTE, &end, callers, cached)
                .expect("a heard end under a limit of tokens");
        scan.feed(b"data: {\"choices\":[],\"usage\":{\"prompt_tokens\":7,\"completion_tokens\":9,\"prompt_tokens_details\":{\"cached_tokens\":4}}}\n\ndata: [DONE]\n\n");
        scan.state(&end);
        end.report(200, || true);
        scan.finish_clean();
        drop((end, guard));
        assert_eq!(last_heard(&heard), word, "{cached:?}, streamed");
    }
}

/// Under a spec that limits tokens a whole `/generate` answer states its
/// tokens on its request's end, read by the tenant rate limiter's reader,
/// which a reservation settles by: one answer's counts, a batch's sums, and
/// a prompt of several samples counted once. An answer that is short of its
/// samples states none, and so does one in another shape. The answer of a
/// request that went unread states none: nobody knows its samples. That
/// reader takes the two counts, so a `/generate` answer states no cached
/// part, though its `meta_info` carries one.
#[test]
fn a_whole_generate_answer_states_its_tokens_by_the_limiters_reader() {
    let limited = limiting_tokens();
    let one: &[u8] =
        br#"{"text":"a","meta_info":{"prompt_tokens":7,"completion_tokens":9,"cached_tokens":4}}"#;
    let two: &[u8] = br#"[{"meta_info":{"prompt_tokens":7,"completion_tokens":9}},{"meta_info":{"prompt_tokens":7,"completion_tokens":4}}]"#;
    let chat: &[u8] = br#"{"usage":{"prompt_tokens":7,"completion_tokens":9}}"#;
    let cases: [(&[u8], Option<u32>, &str); 6] = [
        (one, Some(1), "completed Ok 200 in 7 out 9"),
        // Two prompts of one sample each: both prompts count.
        (two, Some(1), "completed Ok 200 in 14 out 13"),
        // One prompt of two samples: its entries repeat its count.
        (two, Some(2), "completed Ok 200 in 7 out 13"),
        // Two entries do not come three to a prompt.
        (two, Some(3), "completed Ok 200"),
        (chat, Some(1), "completed Ok 200"),
        (one, None, "completed Ok 200"),
    ];
    for (body, samples, word) in cases {
        let (heard, guard, end) = heard_request();
        let (callers, cached) = (limited.callers(), CachedPart::Stated);
        read_whole(GENERATE_ROUTE, body, None, &end, callers, samples, cached);
        end.report(200, || true);
        drop((end, guard));
        assert_eq!(last_heard(&heard), word, "{samples:?}");
    }

    // The limiter settles a reservation by the same two counts.
    let settled = usage_from_body(GENERATE_ROUTE, 2, two).expect("the limiter's reading");
    let counts = (settled.actual_input_tokens, settled.completion_tokens);
    assert_eq!(counts, (7, 13));
}

/// A request's end takes an answer's tokens under a spec that limits tokens
/// and under no other. Under a spec with no such limit a handle that a
/// stage hears through states none, whole or streamed, and no observer
/// stands to scan its stream. A tenant's stream is scanned for the tenant
/// alone there.
#[test]
fn a_heard_end_under_no_limit_of_tokens_states_none() {
    let unlimited = PolicyRegistry::new(PolicyConfig::RoundRobin);
    let (callers, cached) = (unlimited.callers(), CachedPart::Stated);
    let route = CHAT_COMPLETIONS_ROUTE;

    let (heard, guard, end) = heard_request();
    assert!(!end.is_empty());
    assert!(!end_reads(route, &end, callers));
    assert!(!end_reads(GENERATE_ROUTE, &end, callers));
    read_whole(route, CHAT_HIT, None, &end, callers, Some(1), cached);
    assert!(StreamUsageObserver::for_readers(None, route, &end, callers, cached).is_none());
    end.report(200, || true);
    drop((end, guard));
    assert_eq!(last_heard(&heard), "completed Ok 200");

    let (heard, guard, end) = heard_request();
    let target = TenantUsageTarget::new(Arc::from("team-a"), "m", route, "chat");
    let mut observer = StreamUsageObserver::for_readers(Some(target), route, &end, callers, cached)
        .expect("a tenant's stream is scanned");
    observer.feed(b"data: {\"usage\":{\"prompt_tokens\":3,\"completion_tokens\":2,\"prompt_tokens_details\":{\"cached_tokens\":1}}}\n\n");
    observer.state(&end);
    end.report(200, || true);
    drop((end, guard));
    assert_eq!(last_heard(&heard), "completed Ok 200");
}

/// A count past the room of a request's end saturates there, the cached
/// part as the prompt it is a part of.
#[test]
fn a_count_past_the_room_of_a_requests_end_saturates() {
    let limited = limiting_tokens();
    let past = u64::from(u32::MAX) + 5;
    let plain = format!(r#"{{"usage":{{"prompt_tokens":{past},"completion_tokens":1}}}}"#);
    let hit = format!(
        r#"{{"usage":{{"prompt_tokens":{past},"completion_tokens":1,"prompt_tokens_details":{{"cached_tokens":{past}}}}}}}"#
    );
    for (body, word) in [
        (plain, "completed Ok 200 in 4294967295 out 1"),
        (
            hit,
            "completed Ok 200 in 4294967295 out 1 cached 4294967295",
        ),
    ] {
        let (heard, guard, end) = heard_request();
        let (route, callers) = (CHAT_COMPLETIONS_ROUTE, limited.callers());
        read_whole(
            route,
            body.as_bytes(),
            None,
            &end,
            callers,
            Some(1),
            CachedPart::Stated,
        );
        end.report(200, || true);
        drop((end, guard));
        assert_eq!(last_heard(&heard), word);
    }
}

/// The test a route makes ahead of a reader ([`end_takes`]): an end takes
/// an answer's tokens where a stage hears it and the spec in force limits
/// tokens, whatever the route. An empty handle takes none under such a
/// spec, and a heard end takes none under a spec that limits no tokens: a
/// route builds no reader's arguments for either. The readers' one test
/// stands on it, with the routes they read: `/generate` among them, for a
/// whole answer and for a stream.
#[test]
fn a_route_asks_its_end_before_it_builds_a_reading() {
    let limited = limiting_tokens();
    let unlimited = PolicyRegistry::new(PolicyConfig::RoundRobin);
    let (_heard, guard, end) = heard_request();
    let empty = RequestEnd::default();

    assert!(end_takes(&end, limited.callers()));
    assert!(!end_takes(&end, unlimited.callers()));
    assert!(!end_takes(&empty, limited.callers()));
    assert!(!end_takes(&empty, unlimited.callers()));

    assert!(end_reads(CHAT_COMPLETIONS_ROUTE, &end, limited.callers()));
    assert!(end_reads(GENERATE_ROUTE, &end, limited.callers()));
    assert!(!end_reads("/v1/embeddings", &end, limited.callers()));
    drop((end, guard));
}

/// The option off: an empty handle asks for no reading of its own, under a
/// limit of tokens too. A whole answer with a tenant's target is recorded
/// for that tenant as it was before a request's end read it too, reported
/// or not.
#[test]
fn a_whole_answer_under_an_empty_handle_is_read_for_its_tenant_alone() {
    let limited = limiting_tokens();
    let callers = limited.callers();
    let rendered = render_with_recorder(|| {
        let empty = RequestEnd::default();
        let answer = br#"{"usage":{"prompt_tokens":10,"completion_tokens":5}}"#;
        assert!(!end_reads(CHAT_COMPLETIONS_ROUTE, &empty, callers));
        assert!(!end_reads(GENERATE_ROUTE, &empty, callers));
        read_whole(
            CHAT_COMPLETIONS_ROUTE,
            answer,
            None,
            &empty,
            callers,
            Some(1),
            CachedPart::Stated,
        );

        let reported =
            TenantUsageTarget::new(Arc::from("team-a"), "m", CHAT_COMPLETIONS_ROUTE, "chat");
        read_whole(
            CHAT_COMPLETIONS_ROUTE,
            answer,
            Some(&reported),
            &empty,
            callers,
            Some(1),
            CachedPart::Stated,
        );

        let unreported =
            TenantUsageTarget::new(Arc::from("team-b"), "m", CHAT_COMPLETIONS_ROUTE, "chat");
        let no_usage = br#"{"id":"no-usage"}"#;
        read_whole(
            CHAT_COMPLETIONS_ROUTE,
            no_usage,
            Some(&unreported),
            &empty,
            callers,
            Some(1),
            CachedPart::Stated,
        );
    });

    for expected in [
        "smg_tenant_tokens_total{tenant=\"team-a\",model=\"m\",endpoint=\"chat\",token_type=\"input\"} 10",
        "smg_tenant_tokens_total{tenant=\"team-a\",model=\"m\",endpoint=\"chat\",token_type=\"output\"} 5",
        "smg_tenant_token_usage_outcomes_total{tenant=\"team-a\",model=\"m\",endpoint=\"chat\",outcome=\"reported\"} 1",
        "smg_tenant_token_usage_outcomes_total{tenant=\"team-b\",model=\"m\",endpoint=\"chat\",outcome=\"unreported\"} 1",
    ] {
        assert!(
            rendered.lines().any(|line| line == expected),
            "missing `{expected}` in:\n{rendered}"
        );
    }
    assert!(
        !rendered.contains("tenant=\"team-b\",model=\"m\",endpoint=\"chat\",token_type="),
        "an answer with no usage mints no tokens:\n{rendered}"
    );
}

/// One reading of a whole answer feeds both readers: under a spec that
/// limits tokens the tenant's series and the request's end hold the same
/// counts, the cached part among them.
#[test]
fn one_reading_of_a_whole_answer_feeds_its_tenant_and_its_end() {
    let limited = limiting_tokens();
    let mut word = String::new();
    let rendered = render_with_recorder(|| {
        let (heard, guard, end) = heard_request();
        let target = TenantUsageTarget::new(Arc::from("team-a"), "m", MESSAGES_ROUTE, "messages");
        let answer =
            br#"{"usage":{"input_tokens":4,"cache_read_input_tokens":2,"output_tokens":6}}"#;
        read_whole(
            MESSAGES_ROUTE,
            answer,
            Some(&target),
            &end,
            limited.callers(),
            Some(1),
            CachedPart::Stated,
        );
        end.report(200, || true);
        drop((end, guard));
        word = last_heard(&heard);
    });

    assert_eq!(word, "completed Ok 200 in 6 out 6 cached 2");
    for expected in [
        "smg_tenant_tokens_total{tenant=\"team-a\",model=\"m\",endpoint=\"messages\",token_type=\"input\"} 6",
        "smg_tenant_tokens_total{tenant=\"team-a\",model=\"m\",endpoint=\"messages\",token_type=\"output\"} 6",
        "smg_tenant_tokens_total{tenant=\"team-a\",model=\"m\",endpoint=\"messages\",token_type=\"cached\"} 2",
        "smg_tenant_token_usage_outcomes_total{tenant=\"team-a\",model=\"m\",endpoint=\"messages\",outcome=\"reported\"} 1",
    ] {
        assert!(
            rendered.lines().any(|line| line == expected),
            "missing `{expected}` in:\n{rendered}"
        );
    }
}

/// A stream no tenant reads is scanned for its request's end alone: only
/// under a spec that limits tokens, where a stage hears that end, on a
/// route the reader reads. What its events reported is stated ahead of the
/// end's report.
#[test]
fn a_streams_observer_for_its_end_stands_under_a_heard_end_on_a_read_route() {
    let limited = limiting_tokens();
    let callers = limited.callers();
    let empty = RequestEnd::default();
    let cached = CachedPart::Stated;
    let reader = |route, end: &RequestEnd| {
        StreamUsageObserver::for_readers(None, route, end, callers, cached)
    };
    assert!(reader(CHAT_COMPLETIONS_ROUTE, &empty).is_none());

    let (heard, guard, end) = heard_request();
    assert!(reader("/v1/embeddings", &end).is_none());
    let mut observer = reader(COMPLETIONS_ROUTE, &end)
        .expect("a heard end under a limit of tokens, on a route the reader reads");
    observer.feed(b"data: {\"usage\":{\"prompt_tokens\":3,\"completion_tokens\":2}}\n\n");
    observer.state(&end);
    end.report(200, || true);
    observer.finish_clean();
    drop((end, guard));
    assert_eq!(last_heard(&heard), "completed Ok 200 in 3 out 2");
}

/// A frame of a `/generate` stream while its sample runs: the counts so far,
/// and no finish reason yet.
const GENERATE_RUNNING: &str = r#"{"text":"a","meta_info":{"id":"x","finish_reason":null,"prompt_tokens":7,"completion_tokens":1}}"#;
/// The last frame of that sample: its finish reason, and its two counts.
const GENERATE_LAST: &str = r#"{"text":"a b","meta_info":{"id":"x","finish_reason":{"type":"stop","matched":null},"prompt_tokens":7,"completion_tokens":9}}"#;
/// The last frame of the first sample of a batch: it names its place.
const GENERATE_FIRST: &str = r#"{"text":"a b","index":0,"meta_info":{"id":"x","finish_reason":{"type":"stop","matched":null},"prompt_tokens":7,"completion_tokens":9}}"#;
/// The last frame of the second sample of that batch, by its `index`.
const GENERATE_SECOND: &str = r#"{"text":"c","index":1,"meta_info":{"id":"y","finish_reason":{"type":"length","length":4},"prompt_tokens":5,"completion_tokens":4}}"#;

/// A `/generate` stream of `frames`, each on its `data:` line, and its end.
fn generate_stream(frames: &[&str]) -> String {
    let frames = frames.iter().map(|frame| format!("data: {frame}\n\n"));
    frames.chain(["data: [DONE]\n\n".to_owned()]).collect()
}

/// Every frame of a `/generate` stream carries its sample's counts so far
/// in `meta_info`, and a sample's last frame a finish reason. The tracker
/// reads the two counts of a frame that ends its sample, and no other
/// frame's. One prompt with one sample names no place in its frames, and
/// reports its prompt and its output. A frame of a batch or of several
/// samples names its place: such a stream reports its outputs' sum and no
/// prompt, whichever of its samples end, since nobody here knows how many
/// of them share a prompt. So does a stream whose second sample ends with
/// no place named. A sample that never ended reports nothing, and neither
/// does one whose last frame lacks a count. However a chunk end cuts the
/// stream, it reads the same.
#[test]
fn a_generate_stream_reports_the_counts_of_each_samples_last_frame() {
    // The null written with a space: the frame is parsed, and ends nothing.
    let spaced = r#"{"text": "a", "meta_info": {"finish_reason": null, "prompt_tokens": 7, "completion_tokens": 1}}"#;
    let no_output =
        r#"{"text":"a","meta_info":{"finish_reason":{"type":"stop"},"prompt_tokens":7}}"#;
    let no_counts = r#"{"text":"a","finish_reason":{"type":"stop"}}"#;
    let usage = |input_tokens, output_tokens| ReportedUsage {
        input_tokens,
        output_tokens,
        cached_tokens: None,
        cache_write_tokens: None,
    };
    let cases: [(&[&str], Option<ReportedUsage>); 11] = [
        (&[GENERATE_RUNNING, GENERATE_LAST], Some(usage(7, 9))),
        (&[GENERATE_FIRST, GENERATE_SECOND], Some(usage(0, 13))),
        // The batch's second sample never ends: the first states no prompt.
        (&[GENERATE_FIRST], Some(usage(0, 9))),
        // No place is named, and a second sample ends: the first's prompt
        // is taken back.
        (&[GENERATE_LAST, GENERATE_LAST], Some(usage(0, 18))),
        (
            &[GENERATE_RUNNING, GENERATE_SECOND, GENERATE_LAST],
            Some(usage(0, 13)),
        ),
        (&[GENERATE_RUNNING, GENERATE_RUNNING], None),
        (&[spaced, GENERATE_LAST], Some(usage(7, 9))),
        (&[spaced], None),
        (&[GENERATE_RUNNING, no_output], None),
        (&[no_counts], None),
        (&[], None),
    ];
    for (frames, reported) in cases {
        let stream = generate_stream(frames);
        let mut tracker = SseUsageTracker::new(GENERATE_ROUTE);
        tracker.feed(stream.as_bytes());
        assert_eq!(tracker.reported(), reported, "{frames:?}");

        for cut in 1..stream.len() {
            let (head, tail) = stream.as_bytes().split_at(cut);
            let mut tracker = SseUsageTracker::new(GENERATE_ROUTE);
            tracker.feed(head);
            tracker.feed(tail);
            assert_eq!(tracker.reported(), reported, "cut at {cut}: {frames:?}");
        }
    }
}

/// A sample's last frame past the tracker's bound is read as it passes,
/// however its chunks cut it and on however many `data:` lines it comes,
/// and reports as a frame under the bound does: one prompt with one sample
/// reports its prompt and its output, a frame that names its place its
/// output alone. A running frame of that size reports nothing.
#[test]
fn a_generate_sample_whose_last_frame_is_over_the_bound_reports_its_counts() {
    let text = "x".repeat(MAX_SSE_USAGE_EVENT_BYTES + 64);
    let half = "x".repeat(MAX_SSE_USAGE_EVENT_BYTES / 2 + 64);
    let meta = |reason: &str| {
        format!(
            r#""meta_info":{{"finish_reason":{reason},"prompt_tokens":7,"completion_tokens":9}}}}"#
        )
    };
    let ended = meta(r#"{"type":"length"}"#);
    let over = |index: &str| format!(r#"{{"text":"{text}"{index},{ended}"#);
    let lines = format!("{{\"text\":\"{half}\",\ndata: \"more\":\"{half}\",{ended}");
    let running = format!(r#"{{"text":"{text}",{}"#, meta("null"));
    let usage = |input_tokens, output_tokens| ReportedUsage {
        input_tokens,
        output_tokens,
        cached_tokens: None,
        cache_write_tokens: None,
    };
    let streams = [
        (
            generate_stream(&[GENERATE_RUNNING, &over("")]),
            Some(usage(7, 9)),
        ),
        (
            generate_stream(&[GENERATE_RUNNING, &lines]),
            Some(usage(7, 9)),
        ),
        (
            generate_stream(&[GENERATE_FIRST, &over(r#","index":1"#)]),
            Some(usage(0, 18)),
        ),
        (generate_stream(&[GENERATE_RUNNING, &running]), None),
    ];
    for (stream, reported) in streams {
        for piece in [stream.len(), 4096, 65_537] {
            let mut tracker = SseUsageTracker::new(GENERATE_ROUTE);
            for chunk in stream.as_bytes().chunks(piece) {
                tracker.feed(chunk);
            }
            assert_eq!(tracker.reported(), reported, "chunks of {piece} bytes");
        }
        // Cut in two inside the `data: ` of the frame past the bound: a part
        // of it waits in the line buffer when the line crosses the bound.
        let at = stream[..stream.find("xx").expect("the long text")]
            .rfind("data: ")
            .expect("its line")
            + 3;
        let mut tracker = SseUsageTracker::new(GENERATE_ROUTE);
        tracker.feed(&stream.as_bytes()[..at]);
        tracker.feed(&stream.as_bytes()[at..]);
        assert_eq!(tracker.reported(), reported, "cut at byte {at}");
    }
}

/// The scan of a frame past the bound reads what the parse of a frame under
/// it reads, fed whole or a byte at a time: the keys it reads, the values it
/// passes over and each shape that states nothing. A frame that writes a key
/// of its own or of its `meta_info` with an escape states nothing to the
/// scan alone.
#[test]
fn a_generate_frame_scan_reads_as_the_frame_parse() {
    fn readers(frame: &str) -> [Option<ReportedUsage>; 3] {
        let ended = |scan: FrameScan| {
            let mut latest = None;
            if let Some((placed, prompt, completion)) = scan.end() {
                SseUsageTracker::sample_ended(&mut latest, placed, prompt, completion);
            }
            latest
        };
        let mut parsed = None;
        SseUsageTracker::generate_frame(&mut parsed, frame.as_bytes());
        let mut bytewise = FrameScan::default();
        for byte in frame.as_bytes() {
            bytewise.feed(std::slice::from_ref(byte));
        }
        [
            parsed,
            ended(FrameScan::new(b"", frame.as_bytes())),
            ended(bytewise),
        ]
    }
    let same = [
        GENERATE_RUNNING,
        GENERATE_LAST,
        GENERATE_FIRST,
        GENERATE_SECOND,
        r#"{"meta_info":{"finish_reason":"stop","prompt_tokens":7,"completion_tokens":9}}"#,
        r#" { "meta_info" : { "finish_reason" : "null" , "prompt_tokens" : 0 , "completion_tokens" : 9 } } "#,
        r#"{"index":null,"meta_info":{"finish_reason":"stop","prompt_tokens":7,"completion_tokens":9}}"#,
        r#"{"index":false,"meta_info":{"finish_reason":"stop","prompt_tokens":7,"completion_tokens":9}}"#,
        r#"{"meta_info":{"finish_reason": null,"prompt_tokens":7,"completion_tokens":1}}"#,
        r#"{"meta_info":{"spec":{"finish_reason":null},"finish_reason":"stop","prompt_tokens":7,"completion_tokens":9}}"#,
        r#"{"meta_info":{"spec":{"\u0061":1},"finish_reason":"stop","prompt_tokens":7,"completion_tokens":9}}"#,
        r#"{"text":"{[\"]}\\A","prompt_tokens":1,"logprobs":[[1,{"index":2}]],"meta_info":{"spec":{"a":[]},"finish_reason":{"type":"stop"},"prompt_tokens":7,"completion_tokens":18446744073709551615}}"#,
        r#"[{"meta_info":{"finish_reason":"stop","prompt_tokens":7,"completion_tokens":9}}]"#,
        r#"{"meta_info":{"finish_reason":"stop","prompt_tokens":7,"completion_tokens":9}} {}"#,
        r#"{"index":0,"index":1,"meta_info":{"finish_reason":"stop","prompt_tokens":7,"completion_tokens":9}}"#,
        r#"{"meta_info":{"finish_reason":"stop","prompt_tokens":7,"prompt_tokens":8,"completion_tokens":9}}"#,
        r#"{"meta_info":[7,9]}"#,
        r#"{"meta_info":{"finish_reason":"stop","prompt_tokens":7}}"#,
        r#"{"meta_info":{"finish_reason":"stop","prompt_tokens":7.0,"completion_tokens":9}}"#,
        r#"{"meta_info":{"finish_reason":"stop","prompt_tokens":-7,"completion_tokens":9}}"#,
        r#"{"meta_info":{"finish_reason":"stop","prompt_tokens":07,"completion_tokens":9}}"#,
        r#"{"meta_info":{"finish_reason":"stop","prompt_tokens":7e0,"completion_tokens":9}}"#,
        r#"{"meta_info":{"finish_reason":"stop","prompt_tokens":"7","completion_tokens":9}}"#,
        r#"{"meta_info":{"finish_reason":"stop","prompt_tokens":7,"completion_tokens":18446744073709551616}}"#,
    ];
    for frame in same {
        let [parsed, whole, bytewise] = readers(frame);
        assert_eq!(whole, parsed, "{frame}");
        assert_eq!(bytewise, parsed, "{frame} a byte at a time");
    }
    let escaped = [
        r#"{"te\u0078t":"a","meta_info":{"finish_reason":"stop","prompt_tokens":7,"completion_tokens":9}}"#,
        r#"{"meta_info":{"\u0069d":"x","finish_reason":"stop","prompt_tokens":7,"completion_tokens":9}}"#,
        r#"{"meta_info":{"finish_reason":"stop","prompt\u005ftokens":7,"completion_tokens":9}}"#,
    ];
    for frame in escaped {
        let [parsed, whole, bytewise] = readers(frame);
        assert!(parsed.is_some(), "{frame}");
        assert_eq!([whole, bytewise], [None, None], "{frame}");
    }
}

/// Under a spec that limits tokens a `/generate` stream states its tokens
/// on its request's end, ahead of the end's report: an observer stands for
/// it where a stage hears that end, and under no other spec. A stream of
/// one prompt with one sample states its prompt and its output. A stream
/// of a batch states its output alone. A stream none of whose samples
/// ended states none: zero stays the word for a count nobody stated.
#[test]
fn a_generate_stream_states_its_tokens_on_a_heard_end() {
    let limited = limiting_tokens();
    let unlimited = PolicyRegistry::new(PolicyConfig::RoundRobin);
    let empty = RequestEnd::default();
    let observer = |end: &RequestEnd, policies: &PolicyRegistry| {
        let (callers, cached) = (policies.callers(), CachedPart::Stated);
        StreamUsageObserver::for_readers(None, GENERATE_ROUTE, end, callers, cached)
    };
    assert!(observer(&empty, &limited).is_none());

    let cases: [(&[&str], &str); 3] = [
        (
            &[GENERATE_RUNNING, GENERATE_LAST],
            "completed Ok 200 in 7 out 9",
        ),
        (
            &[GENERATE_FIRST, GENERATE_SECOND],
            "completed Ok 200 in 0 out 13",
        ),
        (&[GENERATE_RUNNING], "completed Ok 200"),
    ];
    for (frames, word) in cases {
        let (heard, guard, end) = heard_request();
        assert!(observer(&end, &unlimited).is_none());
        let mut scan = observer(&end, &limited).expect("a heard end under a limit of tokens");
        scan.feed(generate_stream(frames).as_bytes());
        scan.state(&end);
        end.report(200, || true);
        scan.finish_clean();
        drop((end, guard));
        assert_eq!(last_heard(&heard), word, "{frames:?}");
    }
}

/// The frame of usage a worker writes where its request asks for it: the
/// stream's counts, and no choice.
const USAGE_FRAME: &str = "data: {\"id\":\"c\",\"choices\":[],\"usage\":{\"prompt_tokens\":7,\"completion_tokens\":9,\"total_tokens\":16}}\n\n";
/// A worker's chat stream of two chunks, its frame of usage and its end, as
/// an engine that writes no `usage` member on its other chunks writes it.
const KEYLESS_STREAM: [&str; 4] = [
    "data: {\"id\":\"c\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"a\"}}]}\n\n",
    "data: {\"id\":\"c\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n",
    USAGE_FRAME,
    "data: [DONE]\n\n",
];
/// The same stream as an engine that writes the member as `null` on every
/// other chunk writes it, asked for the frame or not.
const NULL_STREAM: [&str; 4] = [
    "data: {\"id\":\"c\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"a\"}}],\"usage\":null}\n\n",
    "data: {\"id\":\"c\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}],\"usage\":null}\n\n",
    USAGE_FRAME,
    "data: [DONE]\n\n",
];

/// The observer of a stream whose usage frame the gateway asked for, where
/// nobody else reads the stream: no tenant, an empty handle and a spec
/// with no limit of tokens.
fn keeping(route: &'static str) -> StreamUsageObserver {
    let unlimited = PolicyRegistry::new(PolicyConfig::RoundRobin);
    let empty = RequestEnd::default();
    let (callers, cached) = (unlimited.callers(), CachedPart::Stated);
    StreamUsageObserver::for_stream(None, route, &empty, callers, cached, true)
        .expect("an asked stream is scanned whoever reads")
}

/// What the client reads of `chunks` through `observer`, and of what the
/// observer still holds where the stream ends.
fn read_through<C: AsRef<[u8]>>(
    observer: &mut StreamUsageObserver,
    chunks: impl IntoIterator<Item = C>,
) -> Vec<u8> {
    let mut read = Vec::new();
    for chunk in chunks {
        if let Some(part) = observer.read(Bytes::copy_from_slice(chunk.as_ref())) {
            assert!(!part.is_empty(), "no empty chunk is handed on");
            read.extend_from_slice(&part);
        }
    }
    read.extend_from_slice(&observer.behind(Bytes::new()));
    read
}

/// The gateway asked the worker for the stream's usage frame, and the
/// client did not. The client reads every chunk as the worker wrote it, the
/// worker's own bytes, but that frame, and the frame's counts are stated on
/// the request's end. One shape of worker a round: one that writes no
/// `usage` member on its other chunks, and one that writes it as `null` on
/// every chunk.
#[test]
fn a_client_that_asked_no_usage_frame_reads_its_stream_without_it() {
    let limited = limiting_tokens();
    for stream in [KEYLESS_STREAM, NULL_STREAM] {
        let (heard, guard, end) = heard_request();
        let route = CHAT_COMPLETIONS_ROUTE;
        let (callers, cached) = (limited.callers(), CachedPart::Stated);
        let mut observer =
            StreamUsageObserver::for_stream(None, route, &end, callers, cached, true)
                .expect("an asked stream is scanned");
        for chunk in stream {
            let sent = Bytes::from_static(chunk.as_bytes());
            let read = observer.read(sent.clone());
            if chunk == USAGE_FRAME {
                assert!(read.is_none(), "the frame is kept");
            } else {
                let read = read.expect("the client's chunk");
                assert_eq!(&read[..], chunk.as_bytes());
                assert_eq!(read.as_ptr(), sent.as_ptr(), "{chunk}: the worker's bytes");
            }
        }
        assert!(observer.behind(Bytes::new()).is_empty());
        observer.state(&end);
        end.report(200, || true);
        observer.finish_clean();
        drop((end, guard));
        assert_eq!(last_heard(&heard), "completed Ok 200 in 7 out 9");
    }
}

/// A chunk end may fall anywhere. An event goes on at its blank line, and
/// the frame is kept whole wherever its bytes were parted: the stream's
/// other bytes reach the client as they were written, in two parts at
/// every place and byte by byte.
#[test]
fn a_usage_frame_is_kept_wherever_a_chunk_end_falls() {
    for stream in [KEYLESS_STREAM, NULL_STREAM] {
        let whole = stream.concat();
        let wanted = whole.replace(USAGE_FRAME, "");
        let bytes = whole.as_bytes();
        for cut in 0..=bytes.len() {
            let parts = [&bytes[..cut], &bytes[cut..]];
            let read = read_through(&mut keeping(CHAT_COMPLETIONS_ROUTE), parts);
            assert_eq!(String::from_utf8_lossy(&read), wanted, "cut at {cut}");
        }
        let bytewise = read_through(&mut keeping(COMPLETIONS_ROUTE), bytes.chunks(1));
        assert_eq!(String::from_utf8_lossy(&bytewise), wanted);
    }
}

/// A stream whose lines end in a carriage return and a line feed is read
/// alike. Where a chunk end parts the two beside the kept frame one line
/// feed moves, and the client reads the same events: the line feed ahead
/// of the frame goes with it, and the frame's own last one goes on with
/// the next event.
#[test]
fn a_chunk_end_inside_a_line_end_beside_the_kept_frame_moves_one_line_feed() {
    let whole = KEYLESS_STREAM.concat().replace('\n', "\r\n");
    let frame = USAGE_FRAME.replace('\n', "\r\n");
    let at = whole.find(&frame).expect("the frame");
    let behind = at + frame.len();
    let bytes = whole.as_bytes();
    for cut in 0..=bytes.len() {
        let parts = [&bytes[..cut], &bytes[cut..]];
        let read = read_through(&mut keeping(CHAT_COMPLETIONS_ROUTE), parts);
        let wanted = if cut == at - 1 {
            [&whole[..at - 1], &whole[behind..]].concat()
        } else if cut == behind - 1 {
            [&whole[..at], &whole[behind - 1..]].concat()
        } else {
            [&whole[..at], &whole[behind..]].concat()
        };
        assert_eq!(String::from_utf8_lossy(&read), wanted, "cut at {cut}");
    }
}

/// A chunk may hold several events. The frame is kept from among them,
/// first, between or last, and a second such frame too.
#[test]
fn a_usage_frame_is_kept_from_among_a_chunks_events() {
    let [first, second, frame, done] = KEYLESS_STREAM;
    let cases: [(&[&str], &[&str]); 5] = [
        (&[frame, first, done], &[first, done]),
        (&[first, frame, done], &[first, done]),
        (&[first, second, frame], &[first, second]),
        (&[frame], &[]),
        (&[first, frame, second, frame, done], &[first, second, done]),
    ];
    for (sent, wanted) in cases {
        let read = read_through(&mut keeping(CHAT_COMPLETIONS_ROUTE), [sent.concat()]);
        assert_eq!(String::from_utf8_lossy(&read), wanted.concat(), "{sent:?}");
    }
}

/// The frame that is kept states a usage object and holds no choice: an
/// empty list of them, none, or no such member. A chunk that states usage
/// beside a choice is the client's, and so is every event that states no
/// usage object.
#[test]
fn only_an_event_of_usage_alone_is_kept() {
    let kept = [
        "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":1,\"completion_tokens\":2}}\n\n",
        "data: {\"usage\":{\"prompt_tokens\":1,\"completion_tokens\":2}}\n\n",
        "data: {\"choices\":null,\"usage\":{}}\n\n",
    ];
    let passed = [
        "data: {\"choices\":[{\"index\":0,\"delta\":{}}],\"usage\":{\"prompt_tokens\":1,\"completion_tokens\":2}}\n\n",
        "data: {\"choices\":[],\"usage\":null}\n\n",
        "data: {\"choices\":[],\"usage\":7}\n\n",
        "data: {\"choices\":[]}\n\n",
        "data: [DONE]\n\n",
        ": usage\n\n",
        "data: usage that is no object\n\n",
    ];
    for route in [CHAT_COMPLETIONS_ROUTE, COMPLETIONS_ROUTE] {
        for event in kept {
            let read = read_through(&mut keeping(route), [event]);
            assert!(read.is_empty(), "{route} {event}");
        }
        for event in passed {
            let read = read_through(&mut keeping(route), [event]);
            assert_eq!(String::from_utf8_lossy(&read), event, "{route}");
        }
    }
}

/// An event the worker leaves open where its stream ends is the client's,
/// as it was before the gateway asked for the frame. Its bytes wait for
/// their blank line, and go on behind the stream's tail where none comes.
/// They are handed once.
#[test]
fn an_event_left_open_goes_on_where_the_stream_ends() {
    let mut observer = keeping(CHAT_COMPLETIONS_ROUTE);
    let first = KEYLESS_STREAM[0].as_bytes();
    assert_eq!(
        observer.read(Bytes::from_static(first)).as_deref(),
        Some(first)
    );
    assert!(observer.read(Bytes::from_static(b"data: [DO")).is_none());
    assert!(observer.read(Bytes::from_static(b"NE]\n")).is_none());
    let owed = observer.behind(Bytes::from_static(b"tail "));
    assert_eq!(&owed[..], b"tail data: [DONE]\n");
    assert!(observer.behind(Bytes::new()).is_empty());
}

/// An event that outgrows the scan's bound is never read. Its bytes wait
/// up to the bound, and from there go on as they come, a frame of usage
/// inside it too. Its counts are not taken: the client reads what its
/// worker wrote.
#[test]
fn an_event_over_the_scans_bound_goes_on_unread() {
    let mut event = Vec::new();
    for _ in 0..3 {
        event.extend_from_slice(b": ");
        event.resize(event.len() + MAX_SSE_USAGE_EVENT_BYTES / 2, b'x');
        event.push(b'\n');
    }
    event.extend_from_slice(USAGE_FRAME.as_bytes());
    let mut observer = keeping(CHAT_COMPLETIONS_ROUTE);
    let (mut sent, mut read) = (0, Vec::new());
    for chunk in event.chunks(64 * 1024) {
        sent += chunk.len();
        if let Some(part) = observer.read(Bytes::copy_from_slice(chunk)) {
            read.extend_from_slice(&part);
        }
        let wanted = if sent > MAX_SSE_USAGE_EVENT_BYTES {
            sent
        } else {
            0
        };
        assert_eq!(read.len(), wanted, "{sent} bytes in");
    }
    assert!(read == event, "every byte, in its order");
    assert!(observer.behind(Bytes::new()).is_empty());
    assert_eq!(observer.tracker.reported(), None);
}

/// A route that asked no frame gets the observer its readers get, or none.
/// Such an observer answers each chunk as it came, a frame of usage too,
/// and holds nothing back.
#[test]
fn an_observer_of_an_unasked_stream_answers_each_chunk_as_it_came() {
    let limited = limiting_tokens();
    let unlimited = PolicyRegistry::new(PolicyConfig::RoundRobin);
    let empty = RequestEnd::default();
    let (route, cached) = (CHAT_COMPLETIONS_ROUTE, CachedPart::Stated);
    let callers = unlimited.callers();
    let unread = StreamUsageObserver::for_stream(None, route, &empty, callers, cached, false);
    assert!(unread.is_none());

    let (_heard, _guard, end) = heard_request();
    let callers = limited.callers();
    let mut observer = StreamUsageObserver::for_stream(None, route, &end, callers, cached, false)
        .expect("a heard end under a limit of tokens");
    for chunk in KEYLESS_STREAM {
        let sent = Bytes::from_static(chunk.as_bytes());
        let read = observer
            .read(sent.clone())
            .expect("each chunk is the client's");
        assert_eq!(
            (read.as_ptr(), read.len()),
            (sent.as_ptr(), sent.len()),
            "{chunk}"
        );
    }
    assert_eq!(&observer.behind(Bytes::from_static(b"tail"))[..], b"tail");
}

/// The worker of a chat or completions stream is asked for its usage frame
/// under a spec that limits tokens, and under no other. No other route's
/// worker is asked.
#[test]
fn a_chat_or_completions_streams_worker_is_asked_under_a_limit_of_tokens_alone() {
    let limited = limiting_tokens();
    let unlimited = PolicyRegistry::new(PolicyConfig::RoundRobin);
    for route in [CHAT_COMPLETIONS_ROUTE, COMPLETIONS_ROUTE] {
        assert!(asks_frame(route, limited.callers()), "{route}");
        assert!(!asks_frame(route, unlimited.callers()), "{route}");
    }
    for route in [
        RESPONSES_ROUTE,
        MESSAGES_ROUTE,
        GENERATE_ROUTE,
        "/v1/embeddings",
    ] {
        assert!(!asks_frame(route, limited.callers()), "{route}");
    }
}
