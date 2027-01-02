use super::*;

fn sse(event: Option<&str>, data: &str) -> SseEvent {
    SseEvent {
        event: event.map(str::to_owned),
        data: data.to_owned(),
    }
}

#[test]
fn matching_event_type_skips_reserialization_and_preserves_bytes() {
    let raw = r#"{  "index": 0, "delta": { "type": "text_delta", "text": "hello\n\"world\" \\u0041" }, "type": "content_block_delta" }"#;
    let input = sse(Some("content_block_delta"), raw);
    let ptr = input.data.as_ptr();

    let out = inject_event_type(Ok(input)).expect("matching event succeeds");
    assert_eq!(
        out.data, raw,
        "non-canonical whitespace and key order stay untouched"
    );
    assert_eq!(out.data.as_ptr(), ptr, "fast path must not reallocate data");

    let parsed: MessageStreamEvent =
        serde_json::from_str(&out.data).expect("fast-path output deserializes");
    assert!(matches!(
        parsed,
        MessageStreamEvent::ContentBlockDelta { .. }
    ));
}

#[test]
fn missing_top_level_type_is_injected_even_when_nested_type_matches() {
    let nested_match = r#"{"index":0,"delta":{"type":"content_block_delta","text":"hi"}}"#;
    let out = inject_event_type(Ok(sse(Some("content_block_delta"), nested_match)))
        .expect("missing top-level type succeeds");
    let v: serde_json::Value = serde_json::from_str(&out.data).expect("valid json");
    assert_eq!(v["type"], "content_block_delta");
    assert_eq!(v["delta"]["type"], "content_block_delta");
    assert_eq!(v["index"], 0);

    let delta_no_type = r#"{"index":0,"delta":{"type":"text_delta","text":"hi"}}"#;
    let out = inject_event_type(Ok(sse(Some("content_block_delta"), delta_no_type)))
        .expect("injected event succeeds");
    let parsed: MessageStreamEvent =
        serde_json::from_str(&out.data).expect("injected output deserializes");
    assert!(matches!(
        parsed,
        MessageStreamEvent::ContentBlockDelta { .. }
    ));
}

#[test]
fn differing_non_string_duplicate_and_escaped_type_fields_are_overridden() {
    for raw in [
        r#"{"type":"ping","index":0}"#,
        r#"{"type":null,"index":0}"#,
        r#"{"type":42,"index":0}"#,
        r#"{"type":true,"index":0}"#,
        r#"{"type":{},"index":0}"#,
        r#"{"type":[],"index":0}"#,
        r#"{"type":"content_block_delta","type":"wrong","index":0}"#,
        r#"{"type":"wrong","type":"content_block_delta","index":0}"#,
        r#"{"type":"content_block\u005fdelta","index":0}"#,
    ] {
        let out = inject_event_type(Ok(sse(Some("content_block_delta"), raw)))
            .expect("override path succeeds");
        let v: serde_json::Value = serde_json::from_str(&out.data).expect("valid json");
        assert_eq!(v["type"], "content_block_delta", "raw={raw}");
        assert_eq!(v["index"], 0, "raw={raw}");
    }
}

#[test]
fn invalid_json_non_object_missing_event_and_error_pass_through() {
    for raw in [
        "{not json",
        r#"{"type":"ping"} trailing"#,
        "[1, 2, 3]",
        r#""ping""#,
        "42",
        "null",
    ] {
        let input = sse(Some("ping"), raw);
        let ptr = input.data.as_ptr();
        let out = inject_event_type(Ok(input)).expect("passthrough succeeds");
        assert_eq!(out.data, raw, "raw={raw}");
        assert_eq!(out.data.as_ptr(), ptr, "raw={raw}");
    }

    let raw = r#"{ "index": 0 }"#;
    let input = sse(None, raw);
    let ptr = input.data.as_ptr();
    let out = inject_event_type(Ok(input)).expect("no event header passes through");
    assert_eq!(out.data, raw);
    assert_eq!(out.data.as_ptr(), ptr);

    let err = inject_event_type(Err(SmgError::Stream("boom".into())))
        .expect_err("upstream error propagates");
    assert!(matches!(err, SmgError::Stream(msg) if msg == "boom"));
}
