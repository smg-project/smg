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
    let body = "\
data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"a\"},\"finish_reason\":\"stop\"}]}\n\n\
data: [DONE]\n\n";
    let answers = vec![sse_answer(body)];
    let want = StreamRead {
        events: Some(Bound::exactly(1)),
        done: Some(true),
        usage: Some(false),
        error: Some(false),
    };
    let mut findings = Vec::new();
    check("s", want, &answers, "/v1/chat/completions", &mut findings);
    assert!(findings.is_empty(), "{findings:?}");

    let missing_usage = StreamRead {
        usage: Some(true),
        ..want
    };
    check(
        "s",
        missing_usage,
        &answers,
        "/v1/chat/completions",
        &mut findings,
    );
    assert_eq!(
        findings,
        ["`s`: 1 of 1 answers break `answers.stream`; answer 1: carried no usage frame"]
    );
}
