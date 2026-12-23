use std::collections::BTreeMap;

use super::*;
use crate::cell::Bound;

fn sse_answer(body: &str) -> Answer {
    Answer {
        status: 200,
        headers: BTreeMap::from([("content-type".to_string(), "text/event-stream".to_string())]),
        body: body.to_string(),
        ..Answer::default()
    }
}

#[test]
fn inspect_reads_ordered_chat_stream_with_usage_and_done() {
    let body = "\
data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"hi\"},\"finish_reason\":null}]}\n\n\
data: {\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n\
data: {\"choices\":[],\"usage\":{\"prompt_tokens\":3,\"completion_tokens\":1,\"total_tokens\":4}}\n\n\
data: [DONE]\n\n";
    let summary = inspect(
        body,
        Some("text/event-stream; charset=utf-8"),
        "/v1/chat/completions",
    )
    .unwrap();
    assert_eq!(
        summary,
        StreamSummary {
            events: 3,
            done: true,
            usage: true,
            error: false,
        }
    );
}

#[test]
fn inspect_catches_mid_stream_error_after_200() {
    let chat_err = "\
data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"a\"},\"finish_reason\":null}]}\n\n\
data: {\"error\":{\"message\":\"Stream error: cut\",\"type\":\"stream_error\"}}\n\n\
data: [DONE]\n\n";
    let got = inspect(chat_err, Some("text/event-stream"), "/v1/chat/completions").unwrap();
    assert_eq!(
        got,
        StreamSummary {
            events: 2,
            done: true,
            usage: false,
            error: true,
        }
    );

    let msg_err = "\
event: message_start\ndata: {\"type\":\"message_start\"}\n\n\
event: error\ndata: {\"type\":\"error\",\"error\":{\"type\":\"api_error\",\"message\":\"cut\"}}\n\n";
    let got = inspect(msg_err, Some("text/event-stream"), "/v1/messages").unwrap();
    assert_eq!(
        got,
        StreamSummary {
            events: 2,
            done: false,
            usage: false,
            error: true,
        }
    );
}

#[test]
fn inspect_reads_messages_stream_and_catches_frame_order_violations() {
    let ok = "\
event: message_start\ndata: {\"type\":\"message_start\"}\n\n\
event: content_block_start\ndata: {\"type\":\"content_block_start\"}\n\n\
event: content_block_delta\ndata: {\"type\":\"content_block_delta\"}\n\n\
event: content_block_stop\ndata: {\"type\":\"content_block_stop\"}\n\n\
event: message_delta\ndata: {\"type\":\"message_delta\",\"usage\":{\"output_tokens\":2}}\n\n\
event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n";
    let got = inspect(ok, Some("text/event-stream"), "/v1/messages").unwrap();
    assert_eq!(
        got,
        StreamSummary {
            events: 5,
            done: true,
            usage: true,
            error: false,
        }
    );

    let cases = [
        (
            "text/plain",
            "/v1/chat/completions",
            "data: [DONE]\n\n",
            "is no event stream",
        ),
        (
            "text/event-stream",
            "/v1/chat/completions",
            "data: [DONE]\n\ndata: {\"choices\":[]}\n\n",
            "after its terminal event",
        ),
        (
            "text/event-stream",
            "/v1/messages",
            "data: [DONE]\n\n",
            "unexpected `[DONE]`",
        ),
        (
            "text/event-stream",
            "/v1/chat/completions",
            "data: not-json\n\n",
            "non-JSON",
        ),
        (
            "text/event-stream",
            "/v1/chat/completions",
            "data: {\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n\
             data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"late\"},\"finish_reason\":null}]}\n\n\
             data: [DONE]\n\n",
            "after finish frame",
        ),
        (
            "text/event-stream",
            "/v1/chat/completions",
            "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":1}}\n\n\
             data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"late\"},\"finish_reason\":null}]}\n\n\
             data: [DONE]\n\n",
            "after usage frame",
        ),
        (
            "text/event-stream",
            "/v1/messages",
            "data: {\"type\":\"content_block_delta\"}\n\n",
            "before `message_start`",
        ),
        (
            "text/event-stream",
            "/v1/messages",
            "data: {\"type\":\"message_start\"}\n\n\
             data: {\"type\":\"message_delta\"}\n\n\
             data: {\"type\":\"content_block_delta\"}\n\n",
            "after `message_delta`",
        ),
        (
            "text/event-stream",
            "/v1/chat/completions",
            "data: {\"choices\":[]}\n",
            "is cut mid-event",
        ),
    ];
    for (ct, path, body, expected) in cases {
        let err = inspect(body, Some(ct), path).unwrap_err();
        assert!(err.contains(expected), "{path}: {err}");
    }
}

#[test]
fn check_reports_mismatches_on_events_done_usage_and_error() {
    let basic = "\
data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"a\"},\"finish_reason\":\"stop\"}]}\n\n\
data: [DONE]\n\n";
    let want = StreamRead {
        events: Some(Bound::exactly(1)),
        done: Some(true),
        usage: Some(false),
        error: Some(false),
    };
    let mut findings = Vec::new();
    check(
        "s",
        want,
        &[sse_answer(basic)],
        "/v1/chat/completions",
        &mut findings,
    );
    assert!(findings.is_empty(), "{findings:?}");

    let with_usage = "\
data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"a\"},\"finish_reason\":\"stop\"}]}\n\n\
data: {\"choices\":[],\"usage\":{\"prompt_tokens\":1,\"completion_tokens\":1}}\n\n\
data: [DONE]\n\n";
    let with_err = "\
data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"a\"},\"finish_reason\":null}]}\n\n\
data: {\"error\":{\"message\":\"cut\",\"type\":\"stream_error\"}}\n\n";

    let cases = [
        (
            basic,
            StreamRead {
                events: Some(Bound {
                    min: Some(2),
                    max: None,
                }),
                ..want
            },
            "carried 1 event(s), expected 2 or more",
        ),
        (
            with_usage,
            StreamRead {
                events: Some(Bound {
                    min: None,
                    max: Some(1),
                }),
                usage: Some(true),
                ..want
            },
            "carried 2 event(s), expected 1 or fewer",
        ),
        (
            with_err,
            StreamRead {
                events: Some(Bound::exactly(2)),
                done: Some(true),
                error: Some(true),
                ..want
            },
            "carried no terminal event",
        ),
        (
            basic,
            StreamRead {
                done: Some(false),
                ..want
            },
            "carried an unexpected terminal event",
        ),
        (
            basic,
            StreamRead {
                usage: Some(true),
                ..want
            },
            "carried no usage frame",
        ),
        (
            with_usage,
            StreamRead {
                events: Some(Bound::exactly(2)),
                usage: Some(false),
                ..want
            },
            "carried an unexpected usage frame",
        ),
        (
            basic,
            StreamRead {
                error: Some(true),
                ..want
            },
            "carried no error event",
        ),
        (
            with_err,
            StreamRead {
                events: Some(Bound::exactly(2)),
                done: Some(false),
                error: Some(false),
                ..want
            },
            "carried an unexpected error event",
        ),
    ];
    for (body, rule, expected) in cases {
        let mut out = Vec::new();
        check(
            "s",
            rule,
            &[sse_answer(body)],
            "/v1/chat/completions",
            &mut out,
        );
        assert_eq!(
            out,
            [format!(
                "`s`: 1 of 1 answers break `answers.stream`; answer 1: {expected}"
            )]
        );
    }
}

#[test]
fn inspect_rejects_non_sse_prefix_media_types() {
    let body = "data: [DONE]\n\n";
    for bad_ct in [
        "text/event-streaming",
        "text/event-streaming; charset=utf-8",
    ] {
        let err = inspect(body, Some(bad_ct), "/v1/chat/completions").unwrap_err();
        assert!(err.contains("is no event stream"), "{bad_ct}: {err}");
    }
    let ok = inspect(
        body,
        Some(" TEXT/EVENT-STREAM ; charset=utf-8 "),
        "/v1/chat/completions",
    )
    .unwrap();
    assert!(ok.done);
}

#[test]
fn inspect_validates_messages_terminal_and_content_block_transitions() {
    for (label, body, want) in [
        (
            "lone message_stop",
            "data: {\"type\":\"message_stop\"}\n\n",
            "`message_stop` before `message_delta`",
        ),
        (
            "message_stop without message_delta",
            "data: {\"type\":\"message_start\"}\n\ndata: {\"type\":\"message_stop\"}\n\n",
            "`message_stop` before `message_delta`",
        ),
        (
            "block delta without start",
            "data: {\"type\":\"message_start\"}\n\ndata: {\"type\":\"content_block_delta\"}\n\n",
            "without `content_block_start`",
        ),
        (
            "block stop without start",
            "data: {\"type\":\"message_start\"}\n\ndata: {\"type\":\"content_block_stop\"}\n\n",
            "without `content_block_start`",
        ),
        (
            "nested block start",
            "data: {\"type\":\"message_start\"}\n\n\
             data: {\"type\":\"content_block_start\"}\n\n\
             data: {\"type\":\"content_block_start\"}\n\n",
            "nested `content_block_start`",
        ),
        (
            "message_delta with open block",
            "data: {\"type\":\"message_start\"}\n\n\
             data: {\"type\":\"content_block_start\"}\n\n\
             data: {\"type\":\"message_delta\"}\n\n",
            "before `content_block_stop`",
        ),
    ] {
        let err = inspect(body, Some("text/event-stream"), "/v1/messages").unwrap_err();
        assert!(err.contains(want), "{label}: {err}");
    }

    let err_then_stop = "\
data: {\"type\":\"message_start\"}\n\n\
data: {\"type\":\"error\",\"error\":{\"type\":\"api_error\",\"message\":\"cut\"}}\n\n\
data: {\"type\":\"message_stop\"}\n\n";
    let got = inspect(err_then_stop, Some("text/event-stream"), "/v1/messages").unwrap();
    assert_eq!(
        got,
        StreamSummary {
            events: 2,
            done: true,
            usage: false,
            error: true,
        }
    );

    let two_blocks = "\
data: {\"type\":\"message_start\"}\n\n\
data: {\"type\":\"content_block_start\"}\n\n\
data: {\"type\":\"content_block_delta\"}\n\n\
data: {\"type\":\"content_block_stop\"}\n\n\
data: {\"type\":\"content_block_start\"}\n\n\
data: {\"type\":\"content_block_stop\"}\n\n\
data: {\"type\":\"message_delta\"}\n\n\
data: {\"type\":\"message_stop\"}\n\n";
    let got = inspect(two_blocks, Some("text/event-stream"), "/v1/messages").unwrap();
    assert_eq!(
        got,
        StreamSummary {
            events: 7,
            done: true,
            usage: false,
            error: false,
        }
    );
}

#[test]
fn inspect_enforces_order_after_choice_and_top_level_errors() {
    for reason in ["error", "abort", "failed"] {
        let late_after_err_finish = format!(
            "data: {{\"choices\":[{{\"index\":0,\"delta\":{{}},\"finish_reason\":\"{reason}\"}}]}}\n\n\
             data: {{\"choices\":[{{\"index\":0,\"delta\":{{\"content\":\"late\"}},\"finish_reason\":null}}]}}\n\n\
             data: [DONE]\n\n"
        );
        let err = inspect(
            &late_after_err_finish,
            Some("text/event-stream"),
            "/v1/chat/completions",
        )
        .unwrap_err();
        assert!(err.contains("after finish frame"), "{reason}: {err}");

        let after_usage = format!(
            "data: {{\"choices\":[],\"usage\":{{\"prompt_tokens\":1}}}}\n\n\
             data: {{\"choices\":[{{\"index\":0,\"delta\":{{}},\"finish_reason\":\"{reason}\"}}]}}\n\n\
             data: [DONE]\n\n"
        );
        let err = inspect(
            &after_usage,
            Some("text/event-stream"),
            "/v1/chat/completions",
        )
        .unwrap_err();
        assert!(err.contains("after usage frame"), "{reason}: {err}");

        let clean_err_finish = format!(
            "data: {{\"choices\":[{{\"index\":0,\"delta\":{{}},\"finish_reason\":\"{reason}\"}}]}}\n\n\
             data: [DONE]\n\n"
        );
        let got = inspect(
            &clean_err_finish,
            Some("text/event-stream"),
            "/v1/chat/completions",
        )
        .unwrap();
        assert!(got.error && got.done, "{reason}: {got:?}");
    }

    let spliced_after_top_err = "\
data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"a\"},\"finish_reason\":null}]}\n\n\
data: {\"error\":{\"message\":\"cut\",\"type\":\"stream_error\"}}\n\n\
data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"b\"},\"finish_reason\":\"stop\"}]}\n\n\
data: [DONE]\n\n";
    let err = inspect(
        spliced_after_top_err,
        Some("text/event-stream"),
        "/v1/chat/completions",
    )
    .unwrap_err();
    assert!(err.contains("after error event"), "{err}");

    let msg_after_err = "\
data: {\"type\":\"message_start\"}\n\n\
data: {\"type\":\"error\",\"error\":{\"type\":\"api_error\",\"message\":\"cut\"}}\n\n\
data: {\"type\":\"content_block_start\"}\n\n";
    let err = inspect(msg_after_err, Some("text/event-stream"), "/v1/messages").unwrap_err();
    assert!(err.contains("after error event"), "{err}");
}

#[test]
fn inspect_requires_final_numeric_generate_usage() {
    for (label, frame) in [
        (
            "running frame with null finish_reason",
            "{\"text\":\"a\",\"meta_info\":{\"finish_reason\":null,\"prompt_tokens\":4,\"completion_tokens\":2}}",
        ),
        (
            "null completion_tokens",
            "{\"text\":\"a\",\"meta_info\":{\"finish_reason\":{\"type\":\"stop\"},\"prompt_tokens\":4,\"completion_tokens\":null}}",
        ),
        (
            "missing prompt_tokens",
            "{\"text\":\"a\",\"meta_info\":{\"finish_reason\":{\"type\":\"stop\"},\"completion_tokens\":2}}",
        ),
        (
            "string prompt_tokens",
            "{\"text\":\"a\",\"meta_info\":{\"finish_reason\":{\"type\":\"stop\"},\"prompt_tokens\":\"4\",\"completion_tokens\":2}}",
        ),
    ] {
        let body = format!("data: {frame}\n\ndata: [DONE]\n\n");
        let got = inspect(&body, Some("text/event-stream"), "/generate").unwrap();
        assert!(!got.usage, "{label}: {got:?}");
    }

    let final_body = "\
data: {\"text\":\"a\",\"meta_info\":{\"finish_reason\":null,\"prompt_tokens\":4,\"completion_tokens\":1}}\n\n\
data: {\"text\":\"ab\",\"meta_info\":{\"finish_reason\":{\"type\":\"stop\"},\"prompt_tokens\":4,\"completion_tokens\":2}}\n\n\
data: [DONE]\n\n";
    let got = inspect(final_body, Some("text/event-stream"), "/generate").unwrap();
    assert_eq!(
        got,
        StreamSummary {
            events: 2,
            done: true,
            usage: true,
            error: false,
        }
    );
}
