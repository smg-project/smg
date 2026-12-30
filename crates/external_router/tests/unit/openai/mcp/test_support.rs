use smg_mcp::{
    BuiltinToolType, McpConfig, McpOrchestrator, McpServerBinding, McpServerConfig, McpToolSession,
    McpTransport, Tool, ToolEntry,
};

pub(crate) const INTERNAL_SERVER: &str = "internal-server";

/// The server is optional, so nothing needs to listen: the tests fill the tool inventory by hand.
pub(crate) async fn internal_orchestrator(
    builtin: Option<(BuiltinToolType, &str)>,
) -> McpOrchestrator {
    let (builtin_type, builtin_tool_name) = match builtin {
        Some((kind, tool_name)) => (Some(kind), Some(tool_name.to_string())),
        None => (None, None),
    };
    McpOrchestrator::new(McpConfig {
        servers: vec![McpServerConfig {
            name: INTERNAL_SERVER.to_string(),
            transport: McpTransport::Sse {
                url: "http://localhost:3000/sse".to_string(),
                token: None,
                headers: Default::default(),
            },
            proxy: None,
            required: false,
            tools: None,
            builtin_type,
            builtin_tool_name,
            internal: true,
        }],
        ..Default::default()
    })
    .await
    .expect("orchestrator")
}

fn internal_binding() -> McpServerBinding {
    McpServerBinding {
        label: "internal-label".to_string(),
        server_key: INTERNAL_SERVER.to_string(),
        allowed_tools: None,
        list_error: None,
        pool_key: None,
    }
}

pub(crate) async fn internal_orchestrator_serving(
    builtin: Option<(BuiltinToolType, &str)>,
    tools: Vec<Tool>,
) -> McpOrchestrator {
    let orchestrator = internal_orchestrator(builtin).await;
    for tool in tools {
        orchestrator
            .tool_inventory()
            .insert_entry(ToolEntry::from_server_tool(INTERNAL_SERVER, tool));
    }
    orchestrator
}

pub(crate) fn internal_session(orchestrator: &McpOrchestrator) -> McpToolSession<'_> {
    McpToolSession::new(orchestrator, vec![internal_binding()], "test-request")
}
