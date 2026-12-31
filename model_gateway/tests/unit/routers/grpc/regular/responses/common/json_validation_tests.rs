use std::{borrow::Cow, sync::Arc};

use smg_mcp::{McpConfig, McpOrchestrator, McpServerBinding, McpToolSession, Tool as McpTool};

use super::{has_unfinished_mcp_call, ExtractedToolCall};

async fn session_with_exposed_tool(tool_name: &'static str) -> (McpOrchestrator, McpServerBinding) {
    let orchestrator = McpOrchestrator::new(McpConfig::default())
        .await
        .expect("mcp orchestrator");
    orchestrator.tool_inventory().insert_tool(
        tool_name.to_string(),
        "test-mcp".to_string(),
        McpTool::new(
            Cow::Borrowed(tool_name),
            Cow::Borrowed("test tool"),
            Arc::new(serde_json::Map::new()),
        ),
    );
    let binding = McpServerBinding {
        label: "test".to_string(),
        server_key: "test-mcp".to_string(),
        allowed_tools: None,
        list_error: None,
        pool_key: None,
    };
    (orchestrator, binding)
}

#[tokio::test]
async fn has_unfinished_mcp_call_matches_value_validity_and_respects_exposed_tools() {
    let (orchestrator, binding) = session_with_exposed_tool("search").await;
    let session = McpToolSession::new(&orchestrator, vec![binding], "req-1");
    assert!(session.has_exposed_tool("search"));
    assert!(!session.has_exposed_tool("client_only"));

    // Empty calls are never unfinished.
    assert!(!has_unfinished_mcp_call(&[], &session));

    // Unexposed tool with invalid JSON does not count as an unfinished MCP call.
    let unexposed_invalid = [ExtractedToolCall::new(
        "c1".to_string(),
        "client_only".to_string(),
        Some("{truncated".to_string()),
    )];
    assert!(!has_unfinished_mcp_call(&unexposed_invalid, &session));

    // Exposed tool with valid JSON is complete.
    let exposed_valid = [ExtractedToolCall::new(
        "c2".to_string(),
        "search".to_string(),
        Some(r#"{"query":"weather","limit":5,"nested":{"ok":true}}"#.to_string()),
    )];
    assert!(!has_unfinished_mcp_call(&exposed_valid, &session));

    // Exposed tool with malformed, trailing, lone-surrogate, out-of-range, or too-deep JSON is unfinished.
    let depth_129 = format!("{}{}", "[".repeat(129), "]".repeat(129));
    for bad in [
        "",
        r#"{"query":"cut"#,
        r#"{"query":"ok"} trailing"#,
        r#"{"query":"\uD800"}"#,
        r#"{"limit":1e309}"#,
        depth_129.as_str(),
    ] {
        let calls = [
            ExtractedToolCall::new(
                "c_ok".to_string(),
                "search".to_string(),
                Some("{}".to_string()),
            ),
            ExtractedToolCall::new(
                "c_bad".to_string(),
                "search".to_string(),
                Some(bad.to_string()),
            ),
        ];
        assert!(
            has_unfinished_mcp_call(&calls, &session),
            "expected unfinished for bad arguments: {bad:?}"
        );
    }
}

#[cfg(all(
    feature = "jemalloc-stats",
    not(target_env = "msvc"),
    not(target_env = "musl")
))]
#[tokio::test]
async fn has_unfinished_mcp_call_allocates_zero_bytes_on_large_nested_json() {
    use std::hint::black_box;

    use crate::routers::grpc::testing::bytes_allocated_during;

    let (orchestrator, binding) = session_with_exposed_tool("search").await;
    let session = McpToolSession::new(&orchestrator, vec![binding], "req-2");

    let mut nested = String::with_capacity(68 * 1024);
    nested.push_str(r#"{"items":["#);
    for i in 0..800 {
        if i > 0 {
            nested.push(',');
        }
        nested.push_str(&format!(r#"{{"idx":{i},"label":"item_{i}","ok":true}}"#));
    }
    nested.push_str("]}");

    let calls = [ExtractedToolCall::new(
        "c_big".to_string(),
        "search".to_string(),
        Some(nested),
    )];

    assert_eq!(
        bytes_allocated_during(|| {
            assert!(!has_unfinished_mcp_call(
                black_box(&calls),
                black_box(&session)
            ));
        }),
        0,
        "has_unfinished_mcp_call must not allocate on valid nested JSON"
    );
}
