use openai_protocol::messages::CreateMessageRequest;
use serde_json::{json, Value};
use validator::Validate;

#[expect(clippy::expect_used, reason = "test helper")]
fn message_request(extra: Value) -> Result<CreateMessageRequest, serde_json::Error> {
    let mut body = json!({
        "model": "claude-sonnet-4-20250514",
        "max_tokens": 16,
        "messages": [{"role": "user", "content": "hi"}]
    });
    body.as_object_mut()
        .expect("object")
        .extend(extra.as_object().expect("object").clone());
    serde_json::from_value(body)
}

/// An `mcp_toolset` tool requires at least one entry in `mcp_servers`: both an
/// omitted list and an empty list are refused with `mcp_servers_required`, and
/// a configured server passes.
#[test]
fn an_mcp_toolset_requires_mcp_servers() {
    let toolset = json!([{"type": "mcp_toolset", "mcp_server_name": "brave"}]);
    for body in [
        json!({"tools": toolset}),
        json!({"tools": toolset, "mcp_servers": []}),
    ] {
        let req = message_request(body.clone()).unwrap();
        let Err(errors) = req.validate() else {
            panic!("{body} is accepted");
        };
        let error = &errors.field_errors()["__all__"][0];
        assert_eq!(error.code, "mcp_servers_required", "{body}");
        assert!(!error.params.contains_key("field"), "{body}");
        assert_eq!(
            error.message.as_deref(),
            Some("mcp_servers is required when mcp_toolset tools are present"),
            "{body}"
        );
    }

    let valid = message_request(json!({
        "tools": toolset,
        "mcp_servers": [{"type": "url", "name": "brave", "url": "https://example.com/mcp"}]
    }))
    .unwrap();
    assert!(valid.validate().is_ok());
}

/// A custom tool declared with an empty name is refused under
/// `invalid_tool_name` with its index in `tools`; a non-empty valid name
/// passes.
#[test]
fn a_custom_tool_name_cannot_be_empty() {
    let custom = |name: &str| json!({"name": name, "input_schema": {"type": "object"}});
    for (tools, index) in [
        (json!([custom("")]), 0),
        (json!([custom("get_weather"), custom("")]), 1),
    ] {
        let req = message_request(json!({"tools": tools})).unwrap();
        let Err(errors) = req.validate() else {
            panic!("index {index} is accepted");
        };
        let error = &errors.field_errors()["__all__"][0];
        assert_eq!(error.code, "invalid_tool_name", "index {index}");
        assert!(!error.params.contains_key("field"), "index {index}");
        assert_eq!(
            error.message.as_deref(),
            Some(
                format!(
                    "tools.{index}.custom.name: String should match pattern '^[a-zA-Z0-9_-]{{1,128}}$'"
                )
                .as_str()
            ),
            "index {index}"
        );
    }

    let valid = message_request(json!({"tools": [custom("get_weather")]})).unwrap();
    assert!(valid.validate().is_ok());
}
