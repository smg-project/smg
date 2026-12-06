use super::*;
use crate::routers::grpc::common::responses::utils::namespace_test_request;
#[tokio::test]
async fn namespace_stream_events_and_completed_output_agree() {
    let request: ResponsesRequest = namespace_test_request();
    let mut emitter = ResponseStreamEventEmitter::new("resp_test".into(), "test-model".into(), 0);
    emitter.set_original_request(Arc::new(request));
    let (index, id) = emitter.allocate_output_index(OutputItemKind::FunctionCall);
    let item = json!({"id":id,"type":"function_call","call_id":"call_test","name":"weather.lookup","arguments":"{}","status":"completed"});
    let (tx, mut rx) = sse_channel();
    emitter
        .send_output_item_added(index, &item, &tx)
        .await
        .unwrap();
    emitter
        .send_output_item_done(index, item, RETAIN_OUTPUT_ITEM, &tx)
        .await
        .unwrap();
    for _ in 0..2 {
        let frame = rx
            .recv()
            .await
            .expect("a frame")
            .expect("a frame, not an error");
        let text = String::from_utf8(frame.to_vec()).unwrap();
        let data = text.lines().find_map(|l| l.strip_prefix("data: ")).unwrap();
        let event: serde_json::Value = serde_json::from_str(data).unwrap();
        assert_eq!(event["item"]["name"], "lookup", "{text}");
        assert_eq!(event["item"]["namespace"], "weather", "{text}");
    }
    emitter.complete_output_item(index);
    let event = emitter.emit_completed(None);
    assert_eq!(event["response"]["output"][0]["name"], "lookup");
    assert_eq!(event["response"]["output"][0]["namespace"], "weather");
}

/// Whether a name is a declared custom tool is read from the declared tools
/// in place: the ask allocates nothing, for a top-level tool and for a
/// namespace member alike.
#[cfg(all(
    feature = "jemalloc-stats",
    not(target_env = "msvc"),
    not(target_env = "musl")
))]
#[test]
fn asking_whether_a_name_is_a_custom_tool_allocates_nothing() {
    use crate::routers::grpc::testing::bytes_allocated_during;

    let request: ResponsesRequest = serde_json::from_value(json!({
        "model": "test-model",
        "input": "run it",
        "tools": [
            {"type": "custom", "name": "emit_command"},
            {"type": "namespace", "name": "shell", "description": "Shell tools", "tools": [
                {"type": "custom", "name": "run"},
                {"type": "function", "name": "lookup", "parameters": {"type": "object", "properties": {}}}
            ]}
        ]
    }))
    .unwrap();
    let mut emitter = ResponseStreamEventEmitter::new("resp_test".into(), "test-model".into(), 0);
    emitter.set_original_request(Arc::new(request));

    let asked = ["emit_command", "shell.run", "shell.lookup", "run", "shell"];
    let mut answers = [false; 5];
    let bytes = bytes_allocated_during(|| {
        for (answer, name) in answers.iter_mut().zip(asked) {
            *answer = emitter.is_custom_tool(name);
        }
    });

    assert_eq!(answers, [true, true, false, false, false]);
    assert_eq!(bytes, 0, "the ask builds no name");
}
