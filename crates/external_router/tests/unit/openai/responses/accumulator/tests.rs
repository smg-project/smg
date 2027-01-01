use serde_json::json;

use super::*;

#[test]
fn ignored_deltas_and_duplicate_created_skip_dom_parse() {
    let mut acc = StreamingResponseAccumulator::new();

    for (event_name, data) in [
        (
            Some("response.output_text.delta"),
            r#"{"type":"response.output_text.delta","delta":"hi\n\"quoted\""}"#,
        ),
        (Some("response.output_text.delta"), "{not valid json"),
        (
            Some("response.output_text.delta"),
            r#"{"type":"response.completed","response":{"id":"ignored"}}"#,
        ),
        (
            None,
            r#"{"type":"response.output_text.delta","delta":"hi\n\"quoted\""}"#,
        ),
        (
            None,
            r#"{"item":{"type":"response.completed"},"response":{"id":"nested"}}"#,
        ),
        (None, r#"{"type":null,"response":{"id":"null"}}"#),
    ] {
        let before = DOM_PARSES.get();
        acc.ingest_event(event_name, data);
        assert_eq!(
            DOM_PARSES.get() - before,
            0,
            "ignored event must skip Value DOM parse: ({event_name:?}, {data})"
        );
    }
    assert!(!acc.is_completed());
    assert!(acc.original_response_id().is_none());

    let before = DOM_PARSES.get();
    acc.ingest_event(
        Some("response.created"),
        r#"{"type":"response.created","response":{"id":"resp_first"}}"#,
    );
    assert_eq!(DOM_PARSES.get() - before, 1);
    assert_eq!(acc.original_response_id(), Some("resp_first"));

    for event_name in [Some("response.created"), None] {
        let before = DOM_PARSES.get();
        acc.ingest_event(
            event_name,
            r#"{"type":"response.created","response":{"id":"resp_second"}}"#,
        );
        assert_eq!(
            DOM_PARSES.get() - before,
            0,
            "second response.created must skip Value DOM parse: {event_name:?}"
        );
    }
    assert_eq!(acc.original_response_id(), Some("resp_first"));
}

#[test]
fn tracked_events_move_owned_fields_with_and_without_event_header() {
    let mut fallback = StreamingResponseAccumulator::new();
    fallback.ingest_block(
        "event: response.created\n\
         data: {\"type\":\"response.created\",\"response\":{\"id\":\"resp_fb\",\"status\":\"in_progress\"}}",
    );
    fallback.ingest_block(
        "data: {\"type\":\"response.output_item.done\",\"output_index\":1,\"item\":{\"id\":\"item_1\",\"type\":\"message\"}}",
    );
    fallback.ingest_block(
        "event: response.output_item.done\n\
         data: {\"type\":\"response.output_item.done\",\"output_index\":0,\"item\":{\"id\":\"item_0\",\"type\":\"message\"}}",
    );
    fallback.ingest_block("data: {\"type\":\"response.error\",\"error\":{\"message\":\"boom\"}}");
    assert_eq!(
        fallback
            .encountered_error()
            .and_then(|e| e.pointer("/error/message"))
            .and_then(Value::as_str),
        Some("boom")
    );
    let final_fb = fallback.into_final_response().expect("fallback response");
    assert_eq!(final_fb["id"], "resp_fb");
    assert_eq!(final_fb["status"], "completed");
    assert_eq!(final_fb["output"][0]["id"], "item_0");
    assert_eq!(final_fb["output"][1]["id"], "item_1");

    let mut completed = StreamingResponseAccumulator::new();
    completed.ingest_block(
        "data: {\"type\":\"response.completed\",\"response\":{\"id\":\"resp_done\",\"status\":\"completed\",\"output\":[{\"id\":\"m1\"}]}}",
    );
    assert!(completed.is_completed());
    let final_done = completed.into_final_response().expect("completed response");
    assert_eq!(final_done["id"], "resp_done");
    assert_eq!(final_done["output"][0]["id"], "m1");
}

#[test]
fn escaped_duplicate_malformed_and_borrowed_parsed_events_preserve_parity() {
    for (data, expected_id) in [
        (
            r#"{"type":"response\u002ecompleted","response":{"id":"resp_esc"}}"#,
            "resp_esc",
        ),
        (
            r#"{"type":"response.output_text.delta","type":"response.completed","response":{"id":"resp_dup"}}"#,
            "resp_dup",
        ),
    ] {
        let mut acc = StreamingResponseAccumulator::new();
        acc.ingest_event(None, data);
        assert!(acc.is_completed(), "data={data}");
        assert_eq!(acc.into_final_response().expect("final")["id"], expected_id);
    }

    let mut bad = StreamingResponseAccumulator::new();
    for (event_name, data) in [
        (None, "   "),
        (None, "{not json"),
        (Some("response.completed"), "{not json"),
        (None, "[1, 2]"),
        (None, "42"),
        (None, r#"{"type": 123}"#),
    ] {
        bad.ingest_event(event_name, data);
    }
    assert!(!bad.is_completed());
    assert!(bad.into_final_response().is_none());

    let created = json!({"type": "response.created", "response": {"id": "resp_b"}});
    let item =
        json!({"type": "response.output_item.done", "output_index": 0, "item": {"id": "i0"}});
    let done = json!({"type": "response.completed", "response": {"id": "resp_b", "output": [{"id": "i0"}]}});
    let err = json!({"type": "response.error", "error": {"code": "server_error"}});

    let mut borrowed = StreamingResponseAccumulator::new();
    borrowed.ingest_parsed(Some("response.created"), &created);
    let second_created = json!({"type": "response.created", "response": {"id": "resp_second"}});
    borrowed.ingest_parsed(Some("response.created"), &second_created);
    borrowed.ingest_parsed(Some("response.output_item.done"), &item);
    borrowed.ingest_parsed(None, &done);
    borrowed.ingest_parsed(None, &err);

    assert_eq!(created["response"]["id"], "resp_b");
    assert_eq!(item["item"]["id"], "i0");
    assert_eq!(done["response"]["id"], "resp_b");
    assert_eq!(borrowed.original_response_id(), Some("resp_b"));
    assert_eq!(
        borrowed.encountered_error().expect("error")["error"]["code"],
        "server_error"
    );
    let final_b = borrowed.into_final_response().expect("borrowed final");
    assert_eq!(final_b["id"], "resp_b");
    assert_eq!(final_b["output"][0]["id"], "i0");
}
