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
    let backslash = char::from(92);
    assert_eq!(
        read(&format!(
            r#"{{"prompt{backslash}u005ftokens":5,"completion_tokens":1}}"#
        )),
        counts(5, 1, None)
    );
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
    let nested = format!("{}{}", "[".repeat(200), "]".repeat(200));
    for refused in ["1e400".to_owned(), format!(r#""{backslash}ud800""#), nested] {
        let usage = format!(r#"{{"prompt_tokens":5,"completion_tokens":1,"other":{refused}}}"#);
        assert_eq!(read(&usage), None, "{usage}");
    }
    for usage in ["5", "[1]", r#""usage""#] {
        assert_eq!(read(usage), None, "{usage}");
    }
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

    // One byte per chunk splits every CRLF; each must stay one line end, or the faked blank line
    // dispatches the first `data:` line alone.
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
        (
            RESPONSES_ROUTE,
            concat!(
                r#"data: {"type":"response.completed","response":{"usage":{"$serde_json::private::RawValue":"ignored","#,
                r#""input_tokens":5,"output_tokens":1}}}"#,
                "\n\n",
            ),
            chat(5, 1),
        ),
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
        (
            CHAT_COMPLETIONS_ROUTE,
            ": keep-alive\n\nevent: message\nid: 7\ndata:{\"usage\":{\"prompt_tokens\":3,\"completion_tokens\":4}}\nretry: 5\n\n",
            chat(3, 4),
        ),
        (
            CHAT_COMPLETIONS_ROUTE,
            "data:\ndata: {\"usage\":{\"prompt_tokens\":5,\ndata: \"completion_tokens\":6}}\ndata:\n\n",
            chat(5, 6),
        ),
        (
            CHAT_COMPLETIONS_ROUTE,
            concat!(
                "data: {\"usage\":{\"prompt_tokens\":7,\"completion_tokens\":8}}\n\n",
                "data: {\"usage\":{\"prompt_tokens\":1,\"completion_tokens\":1}}\n",
                "data: {\"usage\":{\"prompt_tokens\":2,\"completion_tokens\":2}}\n\n",
            ),
            chat(7, 8),
        ),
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
        [filler(over), usage(2)].concat(),
        [usage(3), filler(over)].concat(),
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

fn last_heard(heard: &Heard) -> String {
    let heard = heard.lock().expect("the stage heard");
    heard.last().cloned().unwrap_or_default()
}

fn limiting_tokens() -> PolicyRegistry {
    let policies = PolicyRegistry::new(PolicyConfig::RoundRobin);
    limiting_tokens_on(&policies);
    policies
}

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
    assert_eq!(tracker.reported(), Some(usage));
    assert_eq!(tracker.finish_clean(), UsageOutcome::Reported(usage));
}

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

const CHAT_HIT: &[u8] = br#"{"usage":{"prompt_tokens":7,"completion_tokens":9,"prompt_tokens_details":{"cached_tokens":4}}}"#;
const MESSAGES_HIT: &[u8] = br#"{"usage":{"input_tokens":4,"cache_read_input_tokens":2,"cache_creation_input_tokens":1,"output_tokens":6}}"#;

/// The decode answer of a pair states the prefix its engine was handed as cached, whatever the
/// prefill's cache held, so the pair's readers take the two counts alone.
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

#[test]
fn a_whole_generate_answer_states_its_tokens_by_the_limiters_reader() {
    let limited = limiting_tokens();
    let one: &[u8] =
        br#"{"text":"a","meta_info":{"prompt_tokens":7,"completion_tokens":9,"cached_tokens":4}}"#;
    let two: &[u8] = br#"[{"meta_info":{"prompt_tokens":7,"completion_tokens":9}},{"meta_info":{"prompt_tokens":7,"completion_tokens":4}}]"#;
    let chat: &[u8] = br#"{"usage":{"prompt_tokens":7,"completion_tokens":9}}"#;
    let cases: [(&[u8], Option<u32>, &str); 7] = [
        (one, Some(1), "completed Ok 200 in 7 out 9 cached 4"),
        (two, Some(1), "completed Ok 200 in 14 out 13"),
        (two, Some(2), "completed Ok 200 in 7 out 13"),
        (two, Some(3), "completed Ok 200"),
        (chat, Some(1), "completed Ok 200"),
        (one, None, "completed Ok 200 in 7 out 9 cached 4"),
        (two, None, "completed Ok 200"),
    ];
    for (body, samples, word) in cases {
        let (heard, guard, end) = heard_request();
        let (callers, cached) = (limited.callers(), CachedPart::Stated);
        read_whole(GENERATE_ROUTE, body, None, &end, callers, samples, cached);
        end.report(200, || true);
        drop((end, guard));
        assert_eq!(last_heard(&heard), word, "{samples:?}");
    }

    let settled = usage_from_body(GENERATE_ROUTE, 2, two).expect("the limiter's reading");
    let counts = (settled.actual_input_tokens, settled.completion_tokens);
    assert_eq!(counts, (7, 13));
}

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

const GENERATE_RUNNING: &str = r#"{"text":"a","meta_info":{"id":"x","finish_reason":null,"prompt_tokens":7,"completion_tokens":1}}"#;
const GENERATE_LAST: &str = r#"{"text":"a b","meta_info":{"id":"x","finish_reason":{"type":"stop","matched":null},"prompt_tokens":7,"completion_tokens":9}}"#;
const GENERATE_FIRST: &str = r#"{"text":"a b","index":0,"meta_info":{"id":"x","finish_reason":{"type":"stop","matched":null},"prompt_tokens":7,"completion_tokens":9}}"#;
const GENERATE_SECOND: &str = r#"{"text":"c","index":1,"meta_info":{"id":"y","finish_reason":{"type":"length","length":4},"prompt_tokens":5,"completion_tokens":4}}"#;

fn generate_stream(frames: &[&str]) -> String {
    let frames = frames.iter().map(|frame| format!("data: {frame}\n\n"));
    frames.chain(["data: [DONE]\n\n".to_owned()]).collect()
}

#[test]
fn a_generate_stream_reports_the_counts_of_each_samples_last_frame() {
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
        (&[GENERATE_FIRST], Some(usage(0, 9))),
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

#[tokio::test]
async fn a_realistic_http_mock_generate_answer_is_read_by_usage_parsers() {
    use std::time::Duration;

    use mock_worker::{
        config::Config,
        engine::{EngineParams, TimingModel},
        http::serve_with_listener_until,
    };
    use serde_json::json;
    use tokio::{net::TcpListener, sync::oneshot};

    let listener = TcpListener::bind(("127.0.0.1", 0)).await.expect("bind");
    let port = listener.local_addr().expect("addr").port();
    let cfg = Arc::new(Config {
        http_base_port: port,
        http_count: 1,
        grpc_count: 0,
        realistic: true,
        output_tokens: 4,
        engine: EngineParams {
            timing: TimingModel::Linear {
                prefill_tps: 1e9,
                decode_base_ms: 0.0,
                decode_per_req_ms: 0.0,
            },
            ..EngineParams::default()
        },
        ..Config::default()
    });
    let (stop, stopped) = oneshot::channel::<()>();
    let server = serve_with_listener_until(cfg, listener, async move {
        let _ = stopped.await;
    });
    let client = crate::server::http_client_builder()
        .no_proxy()
        .build()
        .expect("client");
    let url = format!("http://127.0.0.1:{port}/generate");
    let post = |body: serde_json::Value| {
        let client = &client;
        let url = &url;
        async move {
            let resp = client.post(url).json(&body).send().await.expect("send");
            assert!(resp.status().is_success(), "{body}: {}", resp.status());
            resp.bytes().await.expect("bytes")
        }
    };
    let requests = async {
        for (base, want_in) in [
            (json!({"text": "one two three four five"}), 5u64),
            (json!({"input_ids": [1, 2, 3]}), 3u64),
        ] {
            let mut plain = base.clone();
            plain["stream"] = json!(false);
            let counts = generate_counts(&post(plain).await).expect("generate_counts");
            assert_eq!(
                (
                    counts.entries,
                    counts.prompt_tokens,
                    counts.completion_tokens
                ),
                (1, want_in, 4),
                "{base}"
            );

            let mut streamed = base.clone();
            streamed["stream"] = json!(true);
            let raw = post(streamed).await;
            let mut tracker = SseUsageTracker::new(GENERATE_ROUTE);
            tracker.feed(&raw);
            let expected = ReportedUsage {
                input_tokens: want_in,
                output_tokens: 4,
                cached_tokens: None,
                cache_write_tokens: None,
            };
            assert_eq!(
                tracker.finish_clean(),
                UsageOutcome::Reported(expected),
                "{base}"
            );
        }
        let _ = stop.send(());
    };
    tokio::time::timeout(Duration::from_secs(30), async {
        tokio::join!(server, requests);
    })
    .await
    .expect("realistic mock /generate usage test completes");
}

#[tokio::test]
async fn a_scripted_http_mock_generate_answer_is_read_by_usage_parsers() {
    use std::time::Duration;

    use mock_worker::{config::Config, http::serve_with_listener_until, script};
    use serde_json::json;
    use tokio::{net::TcpListener, sync::oneshot};

    let listener = TcpListener::bind(("127.0.0.1", 0)).await.expect("bind");
    let port = listener.local_addr().expect("addr").port();
    let worker = format!("http:{port}");
    let cfg = Arc::new(Config {
        http_base_port: port,
        http_count: 1,
        grpc_count: 0,
        ..Config::default()
    });
    let (stop, stopped) = oneshot::channel::<()>();
    let server = serve_with_listener_until(cfg, listener, async move {
        let _ = stopped.await;
    });
    let client = crate::server::http_client_builder()
        .no_proxy()
        .build()
        .expect("client");
    let base = format!("http://127.0.0.1:{port}");
    let url = format!("{base}/generate");
    let post = |body: serde_json::Value| {
        let client = &client;
        let url = &url;
        async move {
            let resp = client.post(url).json(&body).send().await.expect("send");
            assert!(resp.status().is_success(), "{body}: {}", resp.status());
            resp.bytes().await.expect("bytes")
        }
    };
    let enqueue = |specs: &[serde_json::Value]| {
        let parsed = specs
            .iter()
            .map(|s| script::Answer::parse(s).expect("scripted answer"))
            .collect();
        script::enqueue(&worker, parsed).expect("registered worker");
    };
    let requests = async {
        let ready = client
            .get(format!("{base}/health"))
            .send()
            .await
            .expect("health");
        assert!(ready.status().is_success());

        let one = json!({
            "output_ids": [10, 11, 12],
            "output_text": ["a", " b", " c"],
            "chunk_tokens": 2,
        });
        enqueue(&[one.clone(), one]);
        let plain = post(json!({"text": "one two three four five", "stream": false})).await;
        let counts = generate_counts(&plain).expect("generate_counts");
        assert_eq!(
            (
                counts.entries,
                counts.prompt_tokens,
                counts.completion_tokens
            ),
            (1, 5, 3)
        );
        let settled = usage_from_body(GENERATE_ROUTE, 1, &plain).expect("usage_from_body");
        assert_eq!(
            (settled.actual_input_tokens, settled.completion_tokens),
            (5, 3)
        );

        let raw = post(json!({"text": "one two three four five", "stream": true})).await;
        let mut tracker = SseUsageTracker::new(GENERATE_ROUTE);
        tracker.feed(&raw);
        assert_eq!(
            tracker.finish_clean(),
            UsageOutcome::Reported(ReportedUsage {
                input_tokens: 5,
                output_tokens: 3,
                cached_tokens: None,
                cache_write_tokens: None,
            })
        );

        let ids = [9101u32, 9102, 9103];
        enqueue(&[json!({
            "input_ids": ids,
            "output_text": ["ok"],
            "completion_tokens": 4,
        })]);
        let plain = post(json!({"input_ids": ids, "stream": false})).await;
        let counts = generate_counts(&plain).expect("generate_counts for input_ids");
        assert_eq!(
            (
                counts.entries,
                counts.prompt_tokens,
                counts.completion_tokens
            ),
            (1, 3, 4)
        );
        let raw = post(json!({"input_ids": ids, "stream": true})).await;
        let mut tracker = SseUsageTracker::new(GENERATE_ROUTE);
        tracker.feed(&raw);
        assert_eq!(
            tracker.finish_clean(),
            UsageOutcome::Reported(ReportedUsage {
                input_tokens: 3,
                output_tokens: 4,
                cached_tokens: None,
                cache_write_tokens: None,
            })
        );

        let two = [
            json!({"output_text": "one"}),
            json!({"output_text": ["two", " more"]}),
        ];
        enqueue(&two);
        let plain =
            post(json!({"text": "pick two", "sampling_params": {"n": 2}, "stream": false})).await;
        let counts = generate_counts(&plain).expect("generate_counts for two choices");
        assert_eq!(
            (
                counts.entries,
                counts.prompt_tokens,
                counts.completion_tokens
            ),
            (2, 4, 3)
        );
        let settled = usage_from_body(GENERATE_ROUTE, 2, &plain).expect("usage_from_body n=2");
        assert_eq!(
            (settled.actual_input_tokens, settled.completion_tokens),
            (2, 3)
        );

        enqueue(&two);
        let raw =
            post(json!({"text": "pick two", "sampling_params": {"n": 2}, "stream": true})).await;
        let mut tracker = SseUsageTracker::new(GENERATE_ROUTE);
        tracker.feed(&raw);
        assert_eq!(
            tracker.finish_clean(),
            UsageOutcome::Reported(ReportedUsage {
                input_tokens: 0,
                output_tokens: 3,
                cached_tokens: None,
                cache_write_tokens: None,
            })
        );

        let status = script::status(&worker).expect("worker status");
        assert_eq!((&status["hits"], &status["misses"]), (&json!(8), &json!(0)));
        let _ = stop.send(());
    };
    tokio::time::timeout(Duration::from_secs(30), async {
        tokio::join!(server, requests);
    })
    .await
    .expect("scripted mock /generate usage test completes");
}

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

#[test]
fn a_generate_frame_scan_reads_as_the_frame_parse() {
    fn readers(frame: &str) -> [Option<ReportedUsage>; 3] {
        let ended = |scan: FrameScan| {
            let mut latest = None;
            let mut multi = false;
            if let Some((placed, prompt, completion, cached)) = scan.end() {
                SseUsageTracker::sample_ended(
                    &mut latest,
                    &mut multi,
                    placed,
                    prompt,
                    completion,
                    cached,
                );
            }
            latest
        };
        let mut parsed = None;
        let mut multi = false;
        let mut ambiguous = false;
        SseUsageTracker::generate_frame(&mut parsed, &mut multi, &mut ambiguous, frame.as_bytes());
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
        r#"{"meta_info":{"finish_reason":"stop","prompt_tokens":7,"completion_tokens":9,"cached_tokens":4}}"#,
        r#"{"meta_info":{"finish_reason":"stop","prompt_tokens":7,"completion_tokens":9,"cached_tokens":0}}"#,
        r#"{"meta_info":{"finish_reason":"stop","prompt_tokens":7,"completion_tokens":9,"cached_tokens":null}}"#,
        r#"{"meta_info":{"finish_reason":"stop","prompt_tokens":7,"completion_tokens":9,"cached_tokens":99}}"#,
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
    let expected_uncached = Some(ReportedUsage {
        input_tokens: 7,
        output_tokens: 9,
        cached_tokens: None,
        cache_write_tokens: None,
    });
    for frame in [
        r#"{"meta_info":{"spec":{"finish_reason":null},"finish_reason":"stop","prompt_tokens":7,"completion_tokens":9}}"#,
        r#"{"meta_info":{"spec":{"finish_reason": null},"finish_reason":"stop","prompt_tokens":7,"completion_tokens":9}}"#,
        r#"{"meta_info":{"finish_reason":"stop","prompt_tokens":7,"completion_tokens":9,"cached_tokens":"bad"}}"#,
        r#"{"meta_info":{"finish_reason":"stop","prompt_tokens":7,"completion_tokens":9,"cached_tokens":-1}}"#,
        r#"{"meta_info":{"finish_reason":"stop","prompt_tokens":7,"completion_tokens":9,"cached_tokens":4.0}}"#,
        r#"{"meta_info":{"finish_reason":"stop","prompt_tokens":7,"completion_tokens":9,"cached_tokens":4e0}}"#,
        r#"{"meta_info":{"finish_reason":"stop","prompt_tokens":7,"completion_tokens":9,"cached_tokens":true}}"#,
        r#"{"meta_info":{"finish_reason":"stop","prompt_tokens":7,"completion_tokens":9,"cached_tokens":[1]}}"#,
        r#"{"meta_info":{"finish_reason":"stop","prompt_tokens":7,"completion_tokens":9,"cached_tokens":{"a":1}}}"#,
        r#"{"meta_info":{"finish_reason":"stop","prompt_tokens":7,"completion_tokens":9,"cached_tokens":18446744073709551616}}"#,
    ] {
        let [parsed, whole, bytewise] = readers(frame);
        assert_eq!(parsed, expected_uncached, "{frame}");
        assert_eq!(whole, expected_uncached, "{frame}");
        assert_eq!(bytewise, expected_uncached, "{frame} a byte at a time");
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

const USAGE_FRAME: &str = "data: {\"id\":\"c\",\"choices\":[],\"usage\":{\"prompt_tokens\":7,\"completion_tokens\":9,\"total_tokens\":16}}\n\n";
const KEYLESS_STREAM: [&str; 4] = [
    "data: {\"id\":\"c\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"a\"}}]}\n\n",
    "data: {\"id\":\"c\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n",
    USAGE_FRAME,
    "data: [DONE]\n\n",
];
const NULL_STREAM: [&str; 4] = [
    "data: {\"id\":\"c\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"a\"}}],\"usage\":null}\n\n",
    "data: {\"id\":\"c\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}],\"usage\":null}\n\n",
    USAGE_FRAME,
    "data: [DONE]\n\n",
];

fn keeping(route: &'static str) -> StreamUsageObserver {
    let unlimited = PolicyRegistry::new(PolicyConfig::RoundRobin);
    let empty = RequestEnd::default();
    let (callers, cached) = (unlimited.callers(), CachedPart::Stated);
    StreamUsageObserver::for_stream(None, route, &empty, callers, cached, true)
        .expect("an asked stream is scanned whoever reads")
}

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

#[test]
fn only_an_event_of_usage_alone_is_kept() {
    let kept = [
        "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":1,\"completion_tokens\":2}}\n\n",
        "data: {\"usage\":{\"prompt_tokens\":1,\"completion_tokens\":2}}\n\n",
        "data: {\"choices\":null,\"usage\":{}}\n\n",
    ];
    let passed = [
        "data: {\"choices\":[{\"index\":0,\"delta\":{}}],\"usage\":{\"prompt_tokens\":1,\"completion_tokens\":2}}\n\n",
        "data: {\"choices\":{\"delta\":{\"content\":\"hi\"}},\"usage\":{}}\n\n",
        "data: {\"choices\":{\"delta\":{\"content\":\"hi\"}},\"usage\":{\"prompt_tokens\":1,\"completion_tokens\":2}}\n\n",
        "data: {\"choices\":\"not-an-array\",\"usage\":{}}\n\n",
        "data: {\"choices\":7,\"usage\":{}}\n\n",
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

        // Non-array `choices` must still pass through AND account for independently valid usage.
        let invalid_choices_with_usage = "data: {\"choices\":{\"delta\":{\"content\":\"hi\"}},\"usage\":{\"prompt_tokens\":1,\"completion_tokens\":2}}\n\n";
        let expected = ReportedUsage {
            input_tokens: 1,
            output_tokens: 2,
            cached_tokens: None,
            cache_write_tokens: None,
        };
        let limited = limiting_tokens();
        let (heard, guard, end) = heard_request();
        let mut observer = StreamUsageObserver::for_stream(
            None,
            route,
            &end,
            limited.callers(),
            CachedPart::Stated,
            true,
        )
        .expect("observer");
        let read = read_through(&mut observer, [invalid_choices_with_usage]);
        assert_eq!(
            String::from_utf8_lossy(&read),
            invalid_choices_with_usage,
            "{route} passthrough"
        );
        assert_eq!(observer.tracker.reported(), Some(expected), "{route}");
        observer.state(&end);
        end.report(200, || true);
        drop((end, guard));
        assert_eq!(
            last_heard(&heard),
            "completed Ok 200 in 1 out 2",
            "{route} accounting"
        );
        assert_eq!(
            observer.tracker.finish_clean(),
            UsageOutcome::Reported(expected),
            "{route} tenant outcome"
        );
    }
}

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

#[test]
fn generate_preserves_cached_tokens_for_json_and_unindexed_sse() {
    use smg_grand_central::{
        engine::{Candidate, RequestFacts, Scorer, WorkerId},
        stages::{LatencyFeedback, Lifecycle},
        tracking::{Lease, Outcome, Side, TransportClass},
    };

    let cold_json = br#"{"text":"a","meta_info":{"prompt_tokens":512,"completion_tokens":3,"cached_tokens":0}}"#;
    let warm_json = br#"{"text":"b","meta_info":{"prompt_tokens":5120,"completion_tokens":3,"cached_tokens":4608}}"#;
    let cold_sse = generate_stream(&[
        GENERATE_RUNNING,
        r#"{"text":"a","meta_info":{"finish_reason":{"type":"stop"},"prompt_tokens":512,"completion_tokens":3,"cached_tokens":0}}"#,
    ]);
    let warm_sse = generate_stream(&[
        GENERATE_RUNNING,
        r#"{"text":"b","meta_info":{"finish_reason":{"type":"stop"},"prompt_tokens":5120,"completion_tokens":3,"cached_tokens":4608}}"#,
    ]);

    let parse_sse = |stream: &str| {
        let mut tracker = SseUsageTracker::new(GENERATE_ROUTE);
        tracker.feed(stream.as_bytes());
        tracker.reported()
    };

    let cases: [(&str, Option<ReportedUsage>, Option<ReportedUsage>); 3] = [
        (
            "json samples=Some(1)",
            generate_usage(Some(1), cold_json),
            generate_usage(Some(1), warm_json),
        ),
        (
            "json samples=None",
            generate_usage(None, cold_json),
            generate_usage(None, warm_json),
        ),
        ("unindexed sse", parse_sse(&cold_sse), parse_sse(&warm_sse)),
    ];

    for (label, cold, warm) in cases {
        let cold = cold.unwrap_or_else(|| panic!("{label}: cold usage missing"));
        let warm = warm.unwrap_or_else(|| panic!("{label}: warm usage missing"));

        let scorer = LatencyFeedback::new(LatencyFeedback::DEFAULT_ALPHA, 3_000, 0);
        let mut c0 = Candidate::default();
        c0.position = 0;
        c0.id = WorkerId(1);
        c0.health.healthy = true;
        let mut c1 = Candidate::default();
        c1.position = 1;
        c1.id = WorkerId(2);
        c1.health.healthy = true;
        let pool = [c0, c1];

        let outcome_for = |id: WorkerId, dur: u32, u: ReportedUsage| {
            let mut o = Outcome::reported(200, TransportClass::Ok).with_served(Side::Single, id);
            o.duration_micros = dur;
            o.tokens_in = u.input_tokens as u32;
            o.tokens_out = u.output_tokens as u32;
            o.tokens_cached = u.cached_tokens.unwrap_or(0) as u32;
            o
        };
        let mut lease = Lease::default();
        lease.issued_micros = 1_000_000;
        lease.tokens = 512;
        scorer.on_completed(&lease, &outcome_for(WorkerId(1), 48_000, cold));
        scorer.on_completed(&lease, &outcome_for(WorkerId(2), 96_000, warm));

        let mut out = [0.0f32; 2];
        let mut facts = RequestFacts::default();
        facts.now_micros = 1_200_000;
        scorer.score(&facts, &pool, &[0, 1], &mut out);
        assert_eq!(
            out[0], 1.0,
            "{label}: faster 48 ms worker must score 1.0, got {out:?}"
        );
        assert!(
            (out[1] - 0.675).abs() < 1e-6,
            "{label}: slower 96 ms cached worker must score 0.675, got {out:?}"
        );
        assert_eq!(cold.cached_tokens, Some(0), "{label}: cold cached_tokens");
        assert_eq!(
            warm.cached_tokens,
            Some(4_608),
            "{label}: warm cached_tokens"
        );
    }

    let indexed_cached = generate_stream(&[
        r#"{"text":"a","index":0,"meta_info":{"finish_reason":{"type":"stop"},"prompt_tokens":5120,"completion_tokens":3,"cached_tokens":4608}}"#,
    ]);
    assert_eq!(
        parse_sse(&indexed_cached).and_then(|u| u.cached_tokens),
        None,
        "indexed /generate SSE drops prompt and cached counts"
    );

    let big_text = "x".repeat(MAX_SSE_USAGE_EVENT_BYTES + 64);
    let over_bound = generate_stream(&[&format!(
        r#"{{"text":"{big_text}","meta_info":{{"finish_reason":{{"type":"stop"}},"prompt_tokens":5120,"completion_tokens":3,"cached_tokens":4608}}}}"#
    )]);
    assert_eq!(
        parse_sse(&over_bound),
        Some(ReportedUsage {
            input_tokens: 5_120,
            output_tokens: 3,
            cached_tokens: Some(4_608),
            cache_write_tokens: None,
        }),
        "over-the-bound unindexed /generate SSE preserves cached_tokens"
    );
}

#[test]
fn responses_usage_accepts_classic_format_for_json_and_sse() {
    let classic_json = br#"{
        "id": "resp-classic",
        "usage": {
            "prompt_tokens": 200,
            "completion_tokens": 45,
            "total_tokens": 245,
            "prompt_tokens_details": {"cached_tokens": 150}
        }
    }"#;
    assert_eq!(
        extract_buffered_usage(RESPONSES_ROUTE, classic_json),
        Some(ReportedUsage {
            input_tokens: 200,
            output_tokens: 45,
            cached_tokens: Some(150),
            cache_write_tokens: None,
        })
    );

    let limited = limiting_tokens();
    let (heard, guard, end) = heard_request();
    read_whole(
        RESPONSES_ROUTE,
        classic_json,
        None,
        &end,
        limited.callers(),
        Some(1),
        CachedPart::Stated,
    );
    end.report(200, || true);
    drop((end, guard));
    assert_eq!(
        last_heard(&heard),
        "completed Ok 200 in 200 out 45 cached 150"
    );

    for event_type in [ResponseEvent::COMPLETED, ResponseEvent::INCOMPLETE] {
        let payload = format!(
            "event: {event_type}\ndata: {{\"type\":\"{event_type}\",\"response\":{{\"id\":\"r1\",\"usage\":{{\"prompt_tokens\":40,\"completion_tokens\":9,\"prompt_tokens_details\":{{\"cached_tokens\":32}}}}}}}}\n\n"
        );
        let mut tracker = SseUsageTracker::new(RESPONSES_ROUTE);
        tracker.feed(payload.as_bytes());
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

    let invalid_modern =
        br#"{"usage":{"input_tokens":"bad","prompt_tokens":20,"completion_tokens":5}}"#;
    assert_eq!(
        extract_buffered_usage(RESPONSES_ROUTE, invalid_modern),
        None
    );

    let classic_wrong_details = br#"{"usage":{"prompt_tokens":20,"completion_tokens":5,"input_tokens_details":{"cached_tokens":10}}}"#;
    assert_eq!(
        extract_buffered_usage(RESPONSES_ROUTE, classic_wrong_details),
        Some(ReportedUsage {
            input_tokens: 20,
            output_tokens: 5,
            cached_tokens: None,
            cache_write_tokens: None,
        })
    );
}

#[test]
fn multi_sequence_http_usage_tracks_sequences_and_guards_feedback_only_ends() {
    let feedback = latency_feedback_policy();
    assert!(feedback.callers().reads_usage() && !feedback.callers().limits_tokens());

    let multi_chat = br#"{"choices":[{"index":0,"message":{"role":"assistant","content":"a"}},{"index":1,"message":{"role":"assistant","content":"b"}}],"usage":{"prompt_tokens":256,"completion_tokens":128}}"#;
    let (heard, guard, end) = heard_request();
    read_whole(
        CHAT_COMPLETIONS_ROUTE,
        multi_chat,
        None,
        &end,
        feedback.callers(),
        None,
        CachedPart::Stated,
    );
    end.report(200, || true);
    drop((end, guard));
    assert_eq!(
        last_heard(&heard),
        "completed Ok 200",
        "feedback-only multi-choice chat skips stating summed tokens"
    );

    let multi_gen = br#"[{"meta_info":{"prompt_tokens":256,"completion_tokens":64}},{"meta_info":{"prompt_tokens":256,"completion_tokens":64}}]"#;
    let (heard, guard, end) = heard_request();
    read_whole(
        GENERATE_ROUTE,
        multi_gen,
        None,
        &end,
        feedback.callers(),
        Some(2),
        CachedPart::Stated,
    );
    end.report(200, || true);
    drop((end, guard));
    assert_eq!(
        last_heard(&heard),
        "completed Ok 200",
        "feedback-only multi-sample /generate skips stating summed tokens"
    );

    let multi_sse = concat!(
        "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"a\"}}]}\n\n",
        "data: {\"choices\":[{\"index\":1,\"delta\":{\"content\":\"b\"}}]}\n\n",
        "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":256,\"completion_tokens\":128}}\n\n",
        "data: [DONE]\n\n",
    );
    let (heard, guard, end) = heard_request();
    let mut observer = StreamUsageObserver::for_stream(
        None,
        CHAT_COMPLETIONS_ROUTE,
        &end,
        feedback.callers(),
        CachedPart::Stated,
        false,
    )
    .expect("observer for feedback-only stream");
    observer.feed(multi_sse.as_bytes());
    assert!(observer.tracker.multi_sequence);
    observer.state(&end);
    end.report(200, || true);
    drop((end, guard));
    assert_eq!(
        last_heard(&heard),
        "completed Ok 200",
        "feedback-only multi-choice SSE chat skips stating summed tokens"
    );

    // Single-sequence SSE still states tokens on feedback-only HTTP.
    let single_sse = concat!(
        "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"a\"}}]}\n\n",
        "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":256,\"completion_tokens\":64}}\n\n",
        "data: [DONE]\n\n",
    );
    let (heard, guard, end) = heard_request();
    let mut observer = StreamUsageObserver::for_stream(
        None,
        CHAT_COMPLETIONS_ROUTE,
        &end,
        feedback.callers(),
        CachedPart::Stated,
        false,
    )
    .expect("observer");
    observer.feed(single_sse.as_bytes());
    assert!(!observer.tracker.multi_sequence);
    observer.state(&end);
    end.report(200, || true);
    drop((end, guard));
    assert_eq!(last_heard(&heard), "completed Ok 200 in 256 out 64");

    // Under token limits, tokens are still stated for multi-sequence responses.
    let limited = limiting_tokens();
    let (heard, guard, end) = heard_request();
    read_whole(
        CHAT_COMPLETIONS_ROUTE,
        multi_chat,
        None,
        &end,
        limited.callers(),
        Some(2),
        CachedPart::Stated,
    );
    end.report(200, || true);
    drop((end, guard));
    assert_eq!(last_heard(&heard), "completed Ok 200 in 256 out 128");
}

#[test]
fn generate_buffered_cached_tokens_takes_max_per_prompt_and_sums_prompts() {
    let one_prompt = br#"[
        {"meta_info":{"prompt_tokens":9,"completion_tokens":3,"cached_tokens":2}},
        {"meta_info":{"prompt_tokens":9,"completion_tokens":5,"cached_tokens":6}}
    ]"#;
    assert_eq!(
        generate_usage(Some(2), one_prompt),
        Some(ReportedUsage {
            input_tokens: 9,
            output_tokens: 8,
            cached_tokens: Some(6),
            cache_write_tokens: None,
        })
    );

    let two_prompts = br#"[
        {"meta_info":{"prompt_tokens":9,"completion_tokens":3,"cached_tokens":2}},
        {"meta_info":{"prompt_tokens":9,"completion_tokens":5,"cached_tokens":6}},
        {"meta_info":{"prompt_tokens":20,"completion_tokens":4,"cached_tokens":15}},
        {"meta_info":{"prompt_tokens":20,"completion_tokens":2,"cached_tokens":7}}
    ]"#;
    assert_eq!(
        generate_usage(Some(2), two_prompts),
        Some(ReportedUsage {
            input_tokens: 29,
            output_tokens: 14,
            cached_tokens: Some(21),
            cache_write_tokens: None,
        })
    );

    let partial_missing = br#"[
        {"meta_info":{"prompt_tokens":9,"completion_tokens":3,"cached_tokens":2}},
        {"meta_info":{"prompt_tokens":9,"completion_tokens":5}}
    ]"#;
    assert_eq!(
        generate_usage(Some(2), partial_missing),
        Some(ReportedUsage {
            input_tokens: 9,
            output_tokens: 8,
            cached_tokens: None,
            cache_write_tokens: None,
        })
    );

    let clamped = br#"[
        {"meta_info":{"prompt_tokens":9,"completion_tokens":3,"cached_tokens":99}},
        {"meta_info":{"prompt_tokens":9,"completion_tokens":5,"cached_tokens":4}}
    ]"#;
    assert_eq!(
        generate_usage(Some(2), clamped),
        Some(ReportedUsage {
            input_tokens: 9,
            output_tokens: 8,
            cached_tokens: Some(9),
            cache_write_tokens: None,
        })
    );

    let limited = limiting_tokens();
    let (heard, guard, end) = heard_request();
    read_whole(
        GENERATE_ROUTE,
        one_prompt,
        None,
        &end,
        limited.callers(),
        Some(2),
        CachedPart::Stated,
    );
    end.report(200, || true);
    drop((end, guard));
    assert_eq!(last_heard(&heard), "completed Ok 200 in 9 out 8 cached 6");
}

#[test]
fn generate_buffered_varying_prompts_sum_per_prompt_maxima_for_input_and_cached() {
    let prompt_one = br#"[
        {"meta_info":{"prompt_tokens":4,"completion_tokens":1,"cached_tokens":4}},
        {"meta_info":{"prompt_tokens":5,"completion_tokens":2,"cached_tokens":5}}
    ]"#;
    let prompt_two = br#"[
        {"meta_info":{"prompt_tokens":4,"completion_tokens":3,"cached_tokens":0}},
        {"meta_info":{"prompt_tokens":5,"completion_tokens":4,"cached_tokens":0}}
    ]"#;
    let batched = br#"[
        {"meta_info":{"prompt_tokens":4,"completion_tokens":1,"cached_tokens":4}},
        {"meta_info":{"prompt_tokens":5,"completion_tokens":2,"cached_tokens":5}},
        {"meta_info":{"prompt_tokens":4,"completion_tokens":3,"cached_tokens":0}},
        {"meta_info":{"prompt_tokens":5,"completion_tokens":4,"cached_tokens":0}}
    ]"#;
    let u1 = generate_usage(Some(2), prompt_one).expect("prompt 1");
    let u2 = generate_usage(Some(2), prompt_two).expect("prompt 2");
    let batch = generate_usage(Some(2), batched).expect("batched");
    assert_eq!(
        u1,
        ReportedUsage {
            input_tokens: 5,
            output_tokens: 3,
            cached_tokens: Some(5),
            cache_write_tokens: None,
        }
    );
    assert_eq!(
        u2,
        ReportedUsage {
            input_tokens: 5,
            output_tokens: 7,
            cached_tokens: Some(0),
            cache_write_tokens: None,
        }
    );
    assert_eq!(
        batch,
        ReportedUsage {
            input_tokens: 10,
            output_tokens: 10,
            cached_tokens: Some(5),
            cache_write_tokens: None,
        }
    );
    assert_eq!(
        batch.input_tokens - batch.cached_tokens.unwrap(),
        (u1.input_tokens - u1.cached_tokens.unwrap())
            + (u2.input_tokens - u2.cached_tokens.unwrap())
    );
    assert_eq!(
        usage_from_body(GENERATE_ROUTE, 2, batched)
            .map(|s| (s.actual_input_tokens, s.completion_tokens)),
        Some((10, 10))
    );

    let limited = limiting_tokens();
    let (heard, guard, end) = heard_request();
    read_whole(
        GENERATE_ROUTE,
        batched,
        None,
        &end,
        limited.callers(),
        Some(2),
        CachedPart::Stated,
    );
    end.report(200, || true);
    drop((end, guard));
    assert_eq!(last_heard(&heard), "completed Ok 200 in 10 out 10 cached 5");
}

#[test]
fn oversized_choice_event_withholds_feedback_but_preserves_accounting() {
    let feedback = latency_feedback_policy();
    let limited = limiting_tokens();

    let sse = format!(
        "data: {{\"choices\":[{{\"index\":0,\"delta\":{{\"content\":\"a\"}}}}]}}\n\n\
         data: {{\"choices\":[{{\"index\":1,\"delta\":{{\"content\":\"{}\"}}}}]}}\n\n\
         data: {{\"choices\":[],\"usage\":{{\"prompt_tokens\":256,\"completion_tokens\":128}}}}\n\n\
         data: [DONE]\n\n",
        "x".repeat(MAX_SSE_USAGE_EVENT_BYTES + 128)
    );
    let bytes = sse.as_bytes();
    let expected = ReportedUsage {
        input_tokens: 256,
        output_tokens: 128,
        cached_tokens: None,
        cache_write_tokens: None,
    };

    for route in [CHAT_COMPLETIONS_ROUTE, COMPLETIONS_ROUTE] {
        for cut in [bytes.len(), bytes.len() / 2] {
            let (heard, guard, end) = heard_request();
            let mut observer = StreamUsageObserver::for_stream(
                None,
                route,
                &end,
                feedback.callers(),
                CachedPart::Stated,
                false,
            )
            .expect("feedback observer");
            observer.feed(&bytes[..cut]);
            observer.feed(&bytes[cut..]);
            observer.state(&end);
            end.report(200, || true);
            drop((end, guard));
            assert_eq!(
                last_heard(&heard),
                "completed Ok 200",
                "{route} cut={cut}: skipped oversized choice event must withhold feedback"
            );
            assert_eq!(
                observer.tracker.finish_clean(),
                UsageOutcome::Reported(expected),
                "{route} cut={cut}: tenant billing must still receive usage"
            );

            let (heard, guard, end) = heard_request();
            let mut observer = StreamUsageObserver::for_stream(
                None,
                route,
                &end,
                limited.callers(),
                CachedPart::Stated,
                false,
            )
            .expect("limited observer");
            observer.feed(&bytes[..cut]);
            observer.feed(&bytes[cut..]);
            observer.state(&end);
            end.report(200, || true);
            drop((end, guard));
            assert_eq!(
                last_heard(&heard),
                "completed Ok 200 in 256 out 128",
                "{route} cut={cut}: token rate limit accounting must still state usage"
            );
        }
    }
}

#[test]
fn deeply_nested_choice_extension_preserves_usage_while_usage_stays_strict() {
    let nested = format!("{}{}", "[".repeat(200), "]".repeat(200));
    let buffered = format!(
        r#"{{"choices":[{{"index":0,"message":{{"role":"assistant","content":"hi"}},"ext":{nested}}}],"usage":{{"prompt_tokens":11,"completion_tokens":7}}}}"#
    );
    assert_eq!(
        extract_buffered_usage(CHAT_COMPLETIONS_ROUTE, buffered.as_bytes()),
        Some(ReportedUsage {
            input_tokens: 11,
            output_tokens: 7,
            cached_tokens: None,
            cache_write_tokens: None,
        })
    );
    assert_eq!(
        usage_from_body(CHAT_COMPLETIONS_ROUTE, 1, buffered.as_bytes())
            .map(|s| (s.actual_input_tokens, s.completion_tokens)),
        Some((11, 7))
    );

    let sse = format!(
        "data: {{\"choices\":[{{\"index\":1,\"delta\":{{\"content\":\"hi\"}},\"ext\":{nested}}}],\"usage\":{{\"prompt_tokens\":11,\"completion_tokens\":7}}}}\n\ndata: [DONE]\n\n"
    );
    let mut tracker = SseUsageTracker::new(CHAT_COMPLETIONS_ROUTE);
    tracker.feed(sse.as_bytes());
    assert!(tracker.multi_sequence);
    assert_eq!(
        tracker.finish_clean(),
        UsageOutcome::Reported(ReportedUsage {
            input_tokens: 11,
            output_tokens: 7,
            cached_tokens: None,
            cache_write_tokens: None,
        })
    );

    let strict_usage = format!(
        r#"{{"choices":[{{"index":0}}],"usage":{{"prompt_tokens":11,"completion_tokens":7,"other":{nested}}}}}"#
    );
    assert_eq!(
        extract_buffered_usage(CHAT_COMPLETIONS_ROUTE, strict_usage.as_bytes()),
        None
    );
}

fn latency_feedback_policy() -> PolicyRegistry {
    use smg_grand_central::document::{AppliedSpec, PolicySpec};

    let doc: PolicySpec = serde_json::from_str(
        r#"{"apiVersion":"smg.policy/v1","generation":1,
            "profiles":{"p":{"score":["latency-feedback"],"pick":"best"}},
            "bindings":[{"match":{"model":"*"},"profile":"p"}]}"#,
    )
    .expect("valid spec");
    let spec = AppliedSpec::validate(&doc).expect("valid spec");
    let registry = PolicyRegistry::new(PolicyConfig::RoundRobin);
    registry.callers().read_spec(&spec);
    registry
}

#[test]
fn oversized_generate_running_frame_preserves_feedback_and_tracks_index() {
    let feedback = latency_feedback_policy();
    let limited = limiting_tokens();
    let text = "x".repeat(MAX_SSE_USAGE_EVENT_BYTES + 64);
    let expected = ReportedUsage {
        input_tokens: 7,
        output_tokens: 9,
        cached_tokens: None,
        cache_write_tokens: None,
    };

    let compact_running = format!(
        r#"{{"text":"{text}","meta_info":{{"finish_reason":null,"prompt_tokens":7,"completion_tokens":1}}}}"#
    );
    let spaced_running = format!(
        r#"{{"text":"{text}","meta_info":{{"finish_reason": null,"prompt_tokens":7,"completion_tokens":1}}}}"#
    );
    for (label, running) in [("compact", &compact_running), ("spaced", &spaced_running)] {
        let stream = generate_stream(&[running, GENERATE_LAST]);
        let bytes = stream.as_bytes();
        for cut in [bytes.len(), bytes.len() / 2] {
            let (heard, guard, end) = heard_request();
            let mut observer = StreamUsageObserver::for_stream(
                None,
                GENERATE_ROUTE,
                &end,
                feedback.callers(),
                CachedPart::Stated,
                false,
            )
            .expect("feedback observer");
            observer.feed(&bytes[..cut]);
            observer.feed(&bytes[cut..]);
            assert_eq!(
                observer.tracker.reported(),
                Some(expected),
                "{label} cut={cut}"
            );
            observer.state(&end);
            end.report(200, || true);
            drop((end, guard));
            assert_eq!(
                last_heard(&heard),
                "completed Ok 200 in 7 out 9",
                "{label} cut={cut}: valid oversized running frame must preserve feedback"
            );
            assert!(
                !observer.tracker.multi_sequence,
                "{label} cut={cut}: single-sequence running frame must not set multi_sequence"
            );
            assert!(
                !observer.tracker.ambiguous_multi,
                "{label} cut={cut}: valid running frame must not set ambiguous_multi"
            );
            assert_eq!(
                observer.tracker.finish_clean(),
                UsageOutcome::Reported(expected),
                "{label} cut={cut}: tenant billing must keep counts"
            );
        }
    }

    let indexed_after_compact = format!(
        r#"{{"text":"{text}","meta_info":{{"finish_reason":null,"prompt_tokens":7,"completion_tokens":1}},"index":1}}"#
    );
    let indexed_after_spaced = format!(
        r#"{{"text":"{text}","meta_info":{{"finish_reason": null,"prompt_tokens":7,"completion_tokens":1}},"index":1}}"#
    );
    let indexed_before_compact = format!(
        r#"{{"index":1,"text":"{text}","meta_info":{{"finish_reason":null,"prompt_tokens":7,"completion_tokens":1}}}}"#
    );
    for (label, running) in [
        ("indexed_after_compact", &indexed_after_compact),
        ("indexed_after_spaced", &indexed_after_spaced),
        ("indexed_before_compact", &indexed_before_compact),
    ] {
        let stream = generate_stream(&[running, GENERATE_LAST]);
        let (heard, guard, end) = heard_request();
        let mut observer = StreamUsageObserver::for_stream(
            None,
            GENERATE_ROUTE,
            &end,
            feedback.callers(),
            CachedPart::Stated,
            false,
        )
        .expect("feedback observer");
        observer.feed(stream.as_bytes());
        assert!(
            observer.tracker.multi_sequence,
            "{label}: oversized running frame with index must mark multi_sequence"
        );
        assert!(
            !observer.tracker.ambiguous_multi,
            "{label}: valid indexed running frame must not mark ambiguous_multi"
        );
        observer.state(&end);
        end.report(200, || true);
        drop((end, guard));
        assert_eq!(
            last_heard(&heard),
            "completed Ok 200",
            "{label}: indexed running frame must withhold feedback"
        );
        assert_eq!(
            observer.tracker.finish_clean(),
            UsageOutcome::Reported(expected),
            "{label}: tenant billing must keep counts"
        );
    }

    let truncated = format!(r#"{{"text":"{text}","meta_info":{{"finish_reason":null"#);
    let repeated_count = format!(
        r#"{{"text":"{text}","meta_info":{{"finish_reason":null,"prompt_tokens":7,"prompt_tokens":8,"completion_tokens":1}}}}"#
    );
    for (label, malformed) in [
        ("truncated", &truncated),
        ("repeated_count", &repeated_count),
    ] {
        let stream = generate_stream(&[malformed, GENERATE_LAST]);
        let (heard, guard, end) = heard_request();
        let mut observer = StreamUsageObserver::for_stream(
            None,
            GENERATE_ROUTE,
            &end,
            feedback.callers(),
            CachedPart::Stated,
            false,
        )
        .expect("feedback observer");
        observer.feed(stream.as_bytes());
        assert!(
            observer.tracker.ambiguous_multi,
            "{label}: malformed oversized frame must mark ambiguous_multi"
        );
        observer.state(&end);
        end.report(200, || true);
        drop((end, guard));
        assert_eq!(
            last_heard(&heard),
            "completed Ok 200",
            "{label}: malformed oversized frame must withhold feedback"
        );

        let (heard, guard, end) = heard_request();
        let mut observer = StreamUsageObserver::for_stream(
            None,
            GENERATE_ROUTE,
            &end,
            limited.callers(),
            CachedPart::Stated,
            false,
        )
        .expect("limited observer");
        observer.feed(stream.as_bytes());
        observer.state(&end);
        end.report(200, || true);
        drop((end, guard));
        assert_eq!(
            last_heard(&heard),
            "completed Ok 200 in 7 out 9",
            "{label}: token-limit accounting must still receive valid later frame"
        );
    }
}

#[test]
fn invalid_choices_metadata_withholds_feedback_but_preserves_accounting() {
    let feedback = latency_feedback_policy();
    let limited = limiting_tokens();
    let expected = ReportedUsage {
        input_tokens: 256,
        output_tokens: 128,
        cached_tokens: None,
        cache_write_tokens: None,
    };

    let usage_path_sse = concat!(
        "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"a\"}}]}\n\n",
        "data: {\"choices\":{\"index\":1},\"usage\":{\"prompt_tokens\":256,\"completion_tokens\":128}}\n\n",
        "data: [DONE]\n\n",
    );
    let hint_path_sse = concat!(
        "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"a\"}}]}\n\n",
        "data: {\"choices\":{\"index\":1,\"delta\":{\"content\":\"b\"}}}\n\n",
        "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":256,\"completion_tokens\":128}}\n\n",
        "data: [DONE]\n\n",
    );
    let buffered_body =
        br#"{"choices":{"index":1},"usage":{"prompt_tokens":256,"completion_tokens":128}}"#;

    for route in [CHAT_COMPLETIONS_ROUTE, COMPLETIONS_ROUTE] {
        for (label, sse, asked) in [
            ("usage_path_unasked", usage_path_sse, false),
            ("usage_path_asked", usage_path_sse, true),
            ("hint_path_unasked", hint_path_sse, false),
        ] {
            let (heard, guard, end) = heard_request();
            let mut observer = StreamUsageObserver::for_stream(
                None,
                route,
                &end,
                feedback.callers(),
                CachedPart::Stated,
                asked,
            )
            .expect("feedback observer");
            let read = read_through(&mut observer, [sse]);
            assert_eq!(
                String::from_utf8_lossy(&read),
                sse,
                "{route} {label}: non-array choices event must pass through"
            );
            assert_eq!(
                observer.tracker.reported(),
                Some(expected),
                "{route} {label}: reported usage must be preserved"
            );
            observer.state(&end);
            end.report(200, || true);
            drop((end, guard));
            assert_eq!(
                last_heard(&heard),
                "completed Ok 200",
                "{route} {label}: invalid choices must withhold latency feedback"
            );
            assert!(
                observer.tracker.ambiguous_multi,
                "{route} {label}: invalid choices must set ambiguous_multi"
            );
            assert_eq!(
                observer.tracker.finish_clean(),
                UsageOutcome::Reported(expected),
                "{route} {label}: tenant billing must keep usage"
            );

            let (heard, guard, end) = heard_request();
            let mut observer = StreamUsageObserver::for_stream(
                None,
                route,
                &end,
                limited.callers(),
                CachedPart::Stated,
                asked,
            )
            .expect("limited observer");
            let read = read_through(&mut observer, [sse]);
            assert_eq!(
                String::from_utf8_lossy(&read),
                sse,
                "{route} {label} limited: passthrough must be preserved"
            );
            observer.state(&end);
            end.report(200, || true);
            drop((end, guard));
            assert_eq!(
                last_heard(&heard),
                "completed Ok 200 in 256 out 128",
                "{route} {label}: token-limit accounting must keep usage"
            );
            assert_eq!(
                observer.tracker.finish_clean(),
                UsageOutcome::Reported(expected),
                "{route} {label} limited: tenant billing must keep usage"
            );
        }

        assert_eq!(
            extract_buffered_usage(route, buffered_body),
            Some(expected),
            "{route} buffered: usage extraction must be preserved"
        );

        let (heard, guard, end) = heard_request();
        read_whole(
            route,
            buffered_body,
            None,
            &end,
            feedback.callers(),
            None,
            CachedPart::Stated,
        );
        end.report(200, || true);
        drop((end, guard));
        assert_eq!(
            last_heard(&heard),
            "completed Ok 200",
            "{route} buffered: invalid choices must withhold latency feedback"
        );

        let (heard, guard, end) = heard_request();
        read_whole(
            route,
            buffered_body,
            None,
            &end,
            limited.callers(),
            None,
            CachedPart::Stated,
        );
        end.report(200, || true);
        drop((end, guard));
        assert_eq!(
            last_heard(&heard),
            "completed Ok 200 in 256 out 128",
            "{route} buffered: token-limit accounting must keep usage"
        );
    }
}

fn assert_nested_finish_reason_null_terminal_counts_as_a_sample(cases: &[(&str, String)]) {
    let feedback = latency_feedback_policy();
    let limited = limiting_tokens();
    let single = ReportedUsage {
        input_tokens: 7,
        output_tokens: 9,
        cached_tokens: None,
        cache_write_tokens: None,
    };
    let multi = ReportedUsage {
        input_tokens: 0,
        output_tokens: 18,
        cached_tokens: None,
        cache_write_tokens: None,
    };

    for (label, terminal) in cases {
        let stream = generate_stream(&[terminal, GENERATE_LAST]);
        let bytes = stream.as_bytes();
        for cut in [bytes.len(), bytes.len() / 2] {
            let (heard, guard, end) = heard_request();
            let mut observer = StreamUsageObserver::for_stream(
                None,
                GENERATE_ROUTE,
                &end,
                feedback.callers(),
                CachedPart::Stated,
                false,
            )
            .expect("feedback observer");
            observer.feed(&bytes[..cut]);
            observer.feed(&bytes[cut..]);
            assert_eq!(
                observer.tracker.reported(),
                Some(multi),
                "{label} cut={cut}: both terminal samples must be summed"
            );
            assert!(
                observer.tracker.multi_sequence,
                "{label} cut={cut}: nested finish_reason:null terminal + GENERATE_LAST must mark multi_sequence"
            );
            assert!(
                !observer.tracker.ambiguous_multi,
                "{label} cut={cut}: valid nested finish_reason:null terminal must not mark ambiguous_multi"
            );
            observer.state(&end);
            end.report(200, || true);
            drop((end, guard));
            assert_eq!(
                last_heard(&heard),
                "completed Ok 200",
                "{label} cut={cut}: multi-sample stream must withhold feedback"
            );
            assert_eq!(
                observer.tracker.finish_clean(),
                UsageOutcome::Reported(multi),
                "{label} cut={cut}: tenant billing must keep summed counts"
            );

            let (heard, guard, end) = heard_request();
            let mut observer = StreamUsageObserver::for_stream(
                None,
                GENERATE_ROUTE,
                &end,
                limited.callers(),
                CachedPart::Stated,
                false,
            )
            .expect("limited observer");
            observer.feed(&bytes[..cut]);
            observer.feed(&bytes[cut..]);
            observer.state(&end);
            end.report(200, || true);
            drop((end, guard));
            assert_eq!(
                last_heard(&heard),
                "completed Ok 200 in 0 out 18",
                "{label} cut={cut}: token-limit accounting must keep summed counts"
            );
            assert_eq!(
                observer.tracker.finish_clean(),
                UsageOutcome::Reported(multi),
                "{label} cut={cut} limited: tenant billing must keep summed counts"
            );
        }

        let single_stream = generate_stream(&[terminal]);
        let single_bytes = single_stream.as_bytes();
        for cut in [single_bytes.len(), single_bytes.len() / 2] {
            let (heard, guard, end) = heard_request();
            let mut observer = StreamUsageObserver::for_stream(
                None,
                GENERATE_ROUTE,
                &end,
                feedback.callers(),
                CachedPart::Stated,
                false,
            )
            .expect("feedback observer");
            observer.feed(&single_bytes[..cut]);
            observer.feed(&single_bytes[cut..]);
            assert_eq!(
                observer.tracker.reported(),
                Some(single),
                "{label} single cut={cut}: single-sample nested terminal must keep its sample"
            );
            assert!(
                !observer.tracker.multi_sequence && !observer.tracker.ambiguous_multi,
                "{label} single cut={cut}: single-sample nested terminal must not mark multi or ambiguous"
            );
            observer.state(&end);
            end.report(200, || true);
            drop((end, guard));
            assert_eq!(
                last_heard(&heard),
                "completed Ok 200 in 7 out 9",
                "{label} single cut={cut}: single-sample nested terminal must preserve feedback"
            );
            assert_eq!(
                observer.tracker.finish_clean(),
                UsageOutcome::Reported(single),
                "{label} single cut={cut}: tenant billing must keep single-sample counts"
            );

            let (heard, guard, end) = heard_request();
            let mut observer = StreamUsageObserver::for_stream(
                None,
                GENERATE_ROUTE,
                &end,
                limited.callers(),
                CachedPart::Stated,
                false,
            )
            .expect("limited observer");
            observer.feed(&single_bytes[..cut]);
            observer.feed(&single_bytes[cut..]);
            observer.state(&end);
            end.report(200, || true);
            drop((end, guard));
            assert_eq!(
                last_heard(&heard),
                "completed Ok 200 in 7 out 9",
                "{label} single cut={cut}: token-limit accounting must keep single-sample counts"
            );
            assert_eq!(
                observer.tracker.finish_clean(),
                UsageOutcome::Reported(single),
                "{label} single cut={cut} limited: tenant billing must keep single-sample counts"
            );
        }
    }
}

fn assert_single_sample_running_preserves_feedback(cases: &[(&str, String)]) {
    let feedback = latency_feedback_policy();
    let expected = ReportedUsage {
        input_tokens: 7,
        output_tokens: 9,
        cached_tokens: None,
        cache_write_tokens: None,
    };

    for (label, running) in cases {
        let running_only = generate_stream(&[running]);
        let (_heard, _guard, end) = heard_request();
        let mut running_observer = StreamUsageObserver::for_stream(
            None,
            GENERATE_ROUTE,
            &end,
            feedback.callers(),
            CachedPart::Stated,
            false,
        )
        .expect("feedback observer");
        running_observer.feed(running_only.as_bytes());
        assert_eq!(
            running_observer.tracker.reported(),
            None,
            "{label}: running frame alone must not report terminal usage"
        );
        assert!(
            !running_observer.tracker.multi_sequence && !running_observer.tracker.ambiguous_multi,
            "{label}: running frame alone must not mark multi or ambiguous"
        );

        let stream = generate_stream(&[running, GENERATE_LAST]);
        let (heard, guard, end) = heard_request();
        let mut observer = StreamUsageObserver::for_stream(
            None,
            GENERATE_ROUTE,
            &end,
            feedback.callers(),
            CachedPart::Stated,
            false,
        )
        .expect("feedback observer");
        observer.feed(stream.as_bytes());
        observer.state(&end);
        end.report(200, || true);
        drop((end, guard));
        assert_eq!(
            last_heard(&heard),
            "completed Ok 200 in 7 out 9",
            "{label}: valid single-sample running frame must preserve feedback"
        );
        assert!(
            !observer.tracker.multi_sequence && !observer.tracker.ambiguous_multi,
            "{label}: valid single-sample running frame must not mark multi or ambiguous"
        );
        assert_eq!(
            observer.tracker.finish_clean(),
            UsageOutcome::Reported(expected),
            "{label}: tenant billing must keep counts"
        );
    }
}

#[test]
fn nested_finish_reason_null_terminal_under_bound_counts_as_a_sample() {
    let cases = [
        (
            "nested_before_stop_spaced",
            r#"{"meta_info":{"spec":{"finish_reason": null},"finish_reason":"stop","prompt_tokens":7,"completion_tokens":9}}"#.to_owned(),
        ),
        (
            "nested_before_stop_compact",
            r#"{"meta_info":{"spec":{"finish_reason":null},"finish_reason":"stop","prompt_tokens":7,"completion_tokens":9}}"#.to_owned(),
        ),
        (
            "nested_after_stop_spaced",
            r#"{"meta_info":{"finish_reason":"stop","spec":{"finish_reason": null},"prompt_tokens":7,"completion_tokens":9}}"#.to_owned(),
        ),
        (
            "nested_after_stop_compact",
            r#"{"meta_info":{"finish_reason":"stop","spec":{"finish_reason":null},"prompt_tokens":7,"completion_tokens":9}}"#.to_owned(),
        ),
        (
            "nested_outside_meta_info_spaced",
            r#"{"spec":{"finish_reason": null},"meta_info":{"finish_reason":"stop","prompt_tokens":7,"completion_tokens":9}}"#.to_owned(),
        ),
        (
            "nested_outside_meta_info_compact",
            r#"{"spec":{"finish_reason":null},"meta_info":{"finish_reason":"stop","prompt_tokens":7,"completion_tokens":9}}"#.to_owned(),
        ),
    ];
    assert_nested_finish_reason_null_terminal_counts_as_a_sample(&cases);

    let feedback = latency_feedback_policy();
    let malformed = r#"{"meta_info":{"spec":{"finish_reason":null},"finish_reason":"stop","prompt_tokens":"bad","completion_tokens":9}}"#;
    let stream = generate_stream(&[malformed, GENERATE_LAST]);
    let (heard, guard, end) = heard_request();
    let mut observer = StreamUsageObserver::for_stream(
        None,
        GENERATE_ROUTE,
        &end,
        feedback.callers(),
        CachedPart::Stated,
        false,
    )
    .expect("feedback observer");
    observer.feed(stream.as_bytes());
    assert!(
        observer.tracker.ambiguous_multi,
        "malformed nested finish_reason:null frame must mark ambiguous_multi"
    );
    observer.state(&end);
    end.report(200, || true);
    drop((end, guard));
    assert_eq!(
        last_heard(&heard),
        "completed Ok 200",
        "malformed nested finish_reason:null frame must withhold feedback"
    );

    let running_cases = [
        (
            "running_text_mentions_finish_reason",
            r#"{"text":"finish_reason","meta_info":{"finish_reason":null,"prompt_tokens":7,"completion_tokens":1}}"#.to_owned(),
        ),
        (
            "running_with_nested_null_compact",
            r#"{"meta_info":{"spec":{"finish_reason":null},"finish_reason":null,"prompt_tokens":7,"completion_tokens":1}}"#.to_owned(),
        ),
        (
            "running_with_nested_null_spaced",
            r#"{"meta_info":{"spec":{"finish_reason":null},"finish_reason": null,"prompt_tokens":7,"completion_tokens":1}}"#.to_owned(),
        ),
    ];
    assert_single_sample_running_preserves_feedback(&running_cases);
}

#[test]
fn nested_finish_reason_null_terminal_over_bound_counts_as_a_sample() {
    let text = "x".repeat(MAX_SSE_USAGE_EVENT_BYTES + 64);
    let cases = [
        (
            "oversized_nested_before_stop_spaced",
            format!(
                r#"{{"text":"{text}","meta_info":{{"spec":{{"finish_reason": null}},"finish_reason":"stop","prompt_tokens":7,"completion_tokens":9}}}}"#
            ),
        ),
        (
            "oversized_nested_before_stop_compact",
            format!(
                r#"{{"text":"{text}","meta_info":{{"spec":{{"finish_reason":null}},"finish_reason":"stop","prompt_tokens":7,"completion_tokens":9}}}}"#
            ),
        ),
        (
            "oversized_nested_after_stop_spaced",
            format!(
                r#"{{"text":"{text}","meta_info":{{"finish_reason":"stop","spec":{{"finish_reason": null}},"prompt_tokens":7,"completion_tokens":9}}}}"#
            ),
        ),
        (
            "oversized_nested_after_stop_compact",
            format!(
                r#"{{"text":"{text}","meta_info":{{"finish_reason":"stop","spec":{{"finish_reason":null}},"prompt_tokens":7,"completion_tokens":9}}}}"#
            ),
        ),
        (
            "oversized_nested_outside_meta_info_spaced",
            format!(
                r#"{{"text":"{text}","spec":{{"finish_reason": null}},"meta_info":{{"finish_reason":"stop","prompt_tokens":7,"completion_tokens":9}}}}"#
            ),
        ),
        (
            "oversized_nested_outside_meta_info_compact",
            format!(
                r#"{{"text":"{text}","spec":{{"finish_reason":null}},"meta_info":{{"finish_reason":"stop","prompt_tokens":7,"completion_tokens":9}}}}"#
            ),
        ),
    ];
    assert_nested_finish_reason_null_terminal_counts_as_a_sample(&cases);

    let running_cases = [
        (
            "oversized_running_with_nested_null_compact",
            format!(
                r#"{{"text":"{text}","meta_info":{{"spec":{{"finish_reason":null}},"finish_reason":null,"prompt_tokens":7,"completion_tokens":1}}}}"#
            ),
        ),
        (
            "oversized_running_with_nested_null_spaced",
            format!(
                r#"{{"text":"{text}","meta_info":{{"spec":{{"finish_reason":null}},"finish_reason": null,"prompt_tokens":7,"completion_tokens":1}}}}"#
            ),
        ),
    ];
    assert_single_sample_running_preserves_feedback(&running_cases);
}

#[test]
fn generate_index_and_last_frame_counts_guard_feedback_under_and_over_the_bound() {
    const KEPT: (bool, bool) = (false, false);
    const MULTI: (bool, bool) = (true, false);
    const AMBIGUOUS: (bool, bool) = (false, true);
    // Each frame goes on after `{"pad":"..",` and stands before `GENERATE_LAST`; the flags are
    // the tracker's `(multi_sequence, ambiguous_multi)`.
    let cases: [(&str, &str, (bool, bool)); 18] = [
        (
            "indexed running",
            r#""index":1,"meta_info":{"finish_reason":null,"prompt_tokens":7,"completion_tokens":1}}"#,
            MULTI,
        ),
        (
            "indexed running, spaced",
            r#""index": 1, "meta_info": {"finish_reason": null, "prompt_tokens": 7, "completion_tokens": 1}}"#,
            MULTI,
        ),
        (
            "indexed running, nested null",
            r#""index":1,"meta_info":{"spec":{"finish_reason":null},"finish_reason":null,"prompt_tokens":7,"completion_tokens":1}}"#,
            MULTI,
        ),
        (
            "running, index last",
            r#""meta_info":{"finish_reason":null,"prompt_tokens":7,"completion_tokens":1},"index":1}"#,
            MULTI,
        ),
        (
            "running, null index",
            r#""index":null,"meta_info":{"finish_reason":null,"prompt_tokens":7,"completion_tokens":1}}"#,
            KEPT,
        ),
        (
            "running, nested index",
            r#""logprobs":[{"index":1}],"meta_info":{"finish_reason":null,"prompt_tokens":7,"completion_tokens":1}}"#,
            KEPT,
        ),
        (
            "running, text index",
            r#""text":"index","meta_info":{"finish_reason":null,"prompt_tokens":7,"completion_tokens":1}}"#,
            KEPT,
        ),
        (
            "running, text finish_reason, no prompt_tokens",
            r#""text":"finish_reason","meta_info":{"completion_tokens":1,"finish_reason":null}}"#,
            KEPT,
        ),
        (
            "running, spaced, no counts",
            r#""meta_info": {"finish_reason": null}}"#,
            KEPT,
        ),
        ("no meta_info", r#""error":{"message":"m"}}"#, KEPT),
        (
            "running, prompt_tokens a string",
            r#""meta_info":{"finish_reason":null,"prompt_tokens":"bad","completion_tokens":1}}"#,
            KEPT,
        ),
        (
            "running, nested null, prompt_tokens a float",
            r#""meta_info":{"spec":{"finish_reason":null},"finish_reason":null,"prompt_tokens":7.5,"completion_tokens":1}}"#,
            KEPT,
        ),
        (
            "last, no completion_tokens",
            r#""meta_info":{"finish_reason":"stop","prompt_tokens":7}}"#,
            AMBIGUOUS,
        ),
        (
            "last, nested null, no completion_tokens",
            r#""meta_info":{"spec":{"finish_reason":null},"finish_reason":"stop","prompt_tokens":7}}"#,
            AMBIGUOUS,
        ),
        (
            "last, no prompt_tokens",
            r#""meta_info":{"finish_reason":"stop","completion_tokens":9}}"#,
            AMBIGUOUS,
        ),
        (
            "last, prompt_tokens a string",
            r#""meta_info":{"finish_reason":"stop","prompt_tokens":"7","completion_tokens":9}}"#,
            AMBIGUOUS,
        ),
        (
            "last, prompt_tokens twice",
            r#""meta_info":{"finish_reason":"stop","prompt_tokens":7,"prompt_tokens":8,"completion_tokens":9}}"#,
            AMBIGUOUS,
        ),
        (
            "indexed last, no completion_tokens",
            r#""index":1,"meta_info":{"finish_reason":"stop","prompt_tokens":7}}"#,
            (true, true),
        ),
    ];
    let single = UsageOutcome::Reported(ReportedUsage {
        input_tokens: 7,
        output_tokens: 9,
        cached_tokens: None,
        cache_write_tokens: None,
    });
    let (feedback, limited) = (latency_feedback_policy(), limiting_tokens());
    let heard_by = |policies: &PolicyRegistry, stream: &[u8], cut: usize| {
        let (heard, guard, end) = heard_request();
        let (callers, cached) = (policies.callers(), CachedPart::Stated);
        let mut observer =
            StreamUsageObserver::for_stream(None, GENERATE_ROUTE, &end, callers, cached, false)
                .expect("a heard end under a reader of usage");
        observer.feed(&stream[..cut]);
        observer.feed(&stream[cut..]);
        observer.state(&end);
        end.report(200, || true);
        drop((end, guard));
        let tracker = observer.tracker;
        let flags = (tracker.multi_sequence, tracker.ambiguous_multi);
        (last_heard(&heard), flags, tracker.finish_clean())
    };
    let mut wrong = Vec::new();
    for (label, rest, flags) in cases {
        for pad in [1, MAX_SSE_USAGE_EVENT_BYTES + 64] {
            let frame = format!(r#"{{"pad":"{}",{rest}"#, "x".repeat(pad));
            let stream = generate_stream(&[&frame, GENERATE_LAST]);
            let stream = stream.as_bytes();
            for cut in [stream.len(), stream.len() / 2] {
                let word = if flags == KEPT {
                    "completed Ok 200 in 7 out 9"
                } else {
                    "completed Ok 200"
                };
                let got = heard_by(&feedback, stream, cut);
                if got != (word.to_owned(), flags, single) {
                    wrong.push(format!("{label}, pad {pad}, cut {cut}: {got:?}"));
                }
                let (word, _, billed) = heard_by(&limited, stream, cut);
                if (word.as_str(), billed) != ("completed Ok 200 in 7 out 9", single) {
                    wrong.push(format!("{label}, pad {pad}, cut {cut}, limited: {word}"));
                }
            }
        }
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
}
