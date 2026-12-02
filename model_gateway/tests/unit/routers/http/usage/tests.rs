use super::*;
use crate::observability::metrics::test_support::render_with_recorder;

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
