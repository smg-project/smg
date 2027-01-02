use std::{collections::HashMap, sync::atomic::AtomicBool, time::Duration};

use tokio::time::timeout;

use super::*;
use crate::{
    annotations::ToolAnnotations,
    core::{
        config::{
            test_support::sse_server, ArgMappingConfig, ResponseFormatConfig, Tool as McpTool,
            ToolConfig,
        },
        session,
    },
};

#[path = "tool_call_cost.rs"]
mod tool_call_cost;

fn create_test_tool(name: &str) -> McpTool {
    use std::sync::Arc;

    McpTool::new(
        Cow::Owned(name.to_string()),
        Cow::Owned(format!("Test tool: {name}")),
        Arc::new(serde_json::Map::new()),
    )
}

fn streamable(name: &str, url: &str) -> McpServerConfig {
    McpServerConfig {
        transport: McpTransport::Streamable {
            url: url.to_string(),
            token: None,
            headers: HashMap::new(),
        },
        ..sse_server(name, url)
    }
}
#[test]
fn tools_are_listed_in_the_servers_listing_order() {
    let orchestrator = McpOrchestrator::new_test();
    let listed = [
        "echo",
        "sleep",
        "fail",
        "big",
        "nested",
        "multi",
        "rpc_error",
        "zeta",
    ];
    for (position, name) in listed.iter().enumerate() {
        orchestrator.tool_inventory().insert_entry(
            ToolEntry::from_server_tool("s1", create_test_tool(name)).with_position(position),
        );
    }
    orchestrator
        .tool_inventory()
        .insert_entry(ToolEntry::from_server_tool("s1", create_test_tool("aaa")));
    for (position, name) in ["second", "first"].iter().enumerate() {
        orchestrator.tool_inventory().insert_entry(
            ToolEntry::from_server_tool("s2", create_test_tool(name)).with_position(position),
        );
    }
    let names = |keys: &[&str]| -> Vec<String> {
        let keys: Vec<String> = keys.iter().map(ToString::to_string).collect();
        orchestrator
            .list_tools_for_servers(&keys)
            .iter()
            .map(|entry| format!("{}/{}", entry.server_key(), entry.tool_name()))
            .collect()
    };

    let mut s1: Vec<String> = listed.iter().map(|name| format!("s1/{name}")).collect();
    s1.push("s1/aaa".to_string());
    let s2 = ["s2/second".to_string(), "s2/first".to_string()];
    assert_eq!(names(&["s1"]), s1);
    assert_eq!(names(&["s2", "s1"]), [&s2[..], &s1[..]].concat());
    assert_eq!(names(&["s1", "s2"]), [&s1[..], &s2[..]].concat());
    assert!(names(&["s3"]).is_empty());
}

#[test]
fn approval_elicitation_id_is_keyed_by_call_id() {
    assert_eq!(
        McpOrchestrator::approval_elicitation_id("order", "call_1"),
        "tool-order-call_1"
    );
    assert_ne!(
        McpOrchestrator::approval_elicitation_id("order", "call_1"),
        McpOrchestrator::approval_elicitation_id("order", "call_2")
    );
    assert_eq!(
        McpOrchestrator::approval_elicitation_id("order", ""),
        "tool-order"
    );
}

#[test]
fn only_side_effect_free_tools_are_replayed() {
    let mut entry = ToolEntry::new(
        QualifiedToolName::new("srv", "order"),
        create_test_tool("order"),
    );
    assert!(!McpOrchestrator::replayable(&entry));

    entry.annotations.read_only = true;
    assert!(McpOrchestrator::replayable(&entry));

    entry.annotations.read_only = false;
    entry.annotations.idempotent = true;
    assert!(McpOrchestrator::replayable(&entry));
}

#[test]
fn a_string_argument_becomes_the_number_it_spells() {
    let schema = serde_json::json!({
        "properties": {
            "count": { "type": "integer" },
            "ratio": { "type": "number" },
            "label": { "type": "string" },
        }
    });
    let schema = schema.as_object().expect("an object");
    let sent = |key: &str, text: &str| {
        let mut args = serde_json::json!({ key: text });
        McpOrchestrator::coerce_arg_types(&mut args, schema);
        args[key].take()
    };
    let json = |text: &str| serde_json::from_str::<Value>(text).expect("a JSON value");

    for key in ["count", "ratio"] {
        for text in ["42", "-7", "9007199254740993", "18446744073709551615"] {
            assert_eq!(sent(key, text).to_string(), text, "{key}");
        }
        assert_eq!(sent(key, "4.5"), json("4.5"));
        assert_eq!(sent(key, "1e3"), json("1000.0"));
        for text in [
            "NaN",
            "inf",
            "-inf",
            "1e999",
            " 42",
            "0x2A",
            "",
            "forty-two",
        ] {
            assert_eq!(sent(key, text), Value::String(text.to_string()), "{key}");
        }
    }
    assert_eq!(sent("label", "42"), json("\"42\""));
}

#[test]
fn a_tool_listed_read_only_or_idempotent_is_replayable() {
    let listed = |hints: rmcp::model::ToolAnnotations| {
        let mut tool = create_test_tool("lookup");
        tool.annotations = Some(hints);
        ToolEntry::from_server_tool("srv", tool)
    };
    let hints = rmcp::model::ToolAnnotations::new;
    assert!(McpOrchestrator::replayable(&listed(
        hints().read_only(true)
    )));
    assert!(McpOrchestrator::replayable(&listed(
        hints().idempotent(true)
    )));
    assert!(!McpOrchestrator::replayable(&listed(
        hints().read_only(false)
    )));
    assert!(!McpOrchestrator::replayable(&listed(
        rmcp::model::ToolAnnotations::with_title("Look up")
    )));

    let unhinted = ToolEntry::from_server_tool("srv", create_test_tool("order"));
    assert!(!McpOrchestrator::replayable(&unhinted));
}

#[test]
fn a_server_is_rebuilt_from_what_it_was_connected_with() {
    let late = sse_server("late", "http://localhost:1/sse");
    let configured = vec![sse_server("listed", "http://localhost:2/sse")];
    let found = McpOrchestrator::recovery_config(Some(late), &[], "late");
    assert_eq!(found.expect("the entry's settings").name, "late");
    let found = McpOrchestrator::recovery_config(None, &configured, "listed");
    assert_eq!(found.expect("the configuration's entry").name, "listed");
    assert!(matches!(
        McpOrchestrator::recovery_config(None, &configured, "late"),
        Err(McpError::ServerNotFound(name)) if name == "late"
    ));
    let connected = sse_server("listed", "http://localhost:3/sse");
    let found = McpOrchestrator::recovery_config(Some(connected), &configured, "listed")
        .expect("the entry's settings");
    assert!(matches!(
        found.transport,
        McpTransport::Sse { ref url, .. } if url == "http://localhost:3/sse"
    ));
}

#[tokio::test]
async fn a_failed_connection_attempt_leaves_the_server_map_as_it_was() {
    let orchestrator = McpOrchestrator::new_test();
    let mut late = sse_server("late", "http://127.0.0.1:1/mcp");
    late.transport = McpTransport::Streamable {
        url: "http://127.0.0.1:1/mcp".to_string(),
        token: None,
        headers: HashMap::new(),
    };
    late.internal = true;
    orchestrator
        .establish_static_server(&late)
        .await
        .expect_err("nothing listens on the port");
    assert!(!orchestrator.static_servers.contains_key("late"));
    assert!(orchestrator.internal_server_names().is_empty());
}

#[test]
fn a_non_replayable_call_is_unknown_whether_or_not_recovery_succeeds() {
    let failed = || Err(McpError::ConnectionFailed("handshake".to_string()));

    assert!(matches!(
        McpOrchestrator::after_recovery(false, failed(), "srv", "order"),
        Err(McpError::OutcomeUnknown { .. })
    ));
    assert!(matches!(
        McpOrchestrator::after_recovery(false, Ok(()), "srv", "order"),
        Err(McpError::OutcomeUnknown { .. })
    ));

    assert!(matches!(
        McpOrchestrator::after_recovery(true, failed(), "srv", "order"),
        Err(McpError::ConnectionFailed(_))
    ));
    assert!(McpOrchestrator::after_recovery(true, Ok(()), "srv", "order").is_ok());
}

#[tokio::test]
async fn an_expired_call_maps_to_the_timeout_error() {
    let pending = std::future::pending::<Result<CallToolResult, ServiceError>>();
    let result = McpOrchestrator::bounded(Some(Duration::from_millis(5)), pending).await;
    assert!(result.is_err(), "the bound must fire");

    let mapped = McpOrchestrator::map_call_result("srv", "order", 7, result);
    assert!(
        matches!(&mapped, Err(e @ McpError::CallTimeout { secs: 7, .. }) if e.kind() == "timeout")
    );
}

#[test]
fn a_passed_deadline_leaves_no_budget() {
    assert_eq!(McpOrchestrator::remaining(None), None);
    let passed = Instant::now() - Duration::from_secs(1);
    assert_eq!(
        McpOrchestrator::remaining(Some(passed)),
        Some(Duration::ZERO)
    );
    let ahead = Instant::now() + Duration::from_secs(60);
    assert!(
        McpOrchestrator::remaining(Some(ahead)).is_some_and(|left| left > Duration::from_secs(50))
    );
}

#[tokio::test]
async fn test_orchestrator_graceful_shutdown_flow() {
    let orchestrator = McpOrchestrator::new_test();
    let tenant = TenantContext::new("test-tenant");
    let ctx =
        orchestrator.create_request_context("req-shutdown-test", tenant, ApprovalMode::Interactive);

    let hints = ToolAnnotations::new();
    let params = ApprovalParams {
        request_id: "req-shutdown-test",
        server_key: "test-server",
        elicitation_id: "elicit-1",
        tool_name: "test_tool",
        hints: &hints,
        message: "Allow tool execution?",
        tenant_ctx: &ctx.tenant_ctx,
    };

    let outcome = orchestrator
        .approval_manager()
        .handle_approval(ApprovalMode::Interactive, params)
        .await
        .expect("Failed to create pending approval");

    let rx = match outcome {
        ApprovalOutcome::Pending { rx, .. } => rx,
        ApprovalOutcome::Decided(_) => {
            panic!("Expected the outcome to be Pending for interactive mode")
        }
    };

    let shutdown_result = timeout(Duration::from_secs(5), orchestrator.shutdown()).await;
    assert!(shutdown_result.is_ok(), "Orchestrator shutdown timed out");

    let decision = rx
        .await
        .expect("The approval channel should have received a response before closing");
    match decision {
        ApprovalDecision::Denied { reason } => {
            assert_eq!(
                reason, "System shutdown",
                "Denial reason should be 'System shutdown'"
            );
        }
        ApprovalDecision::Approved => {
            panic!("Expected the tool call to be Denied, but it was Approved")
        }
    }

    assert_eq!(
        orchestrator.active_executions.load(Ordering::SeqCst),
        0,
        "Active execution counter must be zero"
    );
    assert_eq!(
        orchestrator.pending_approval_count(),
        0,
        "Pending approvals were not cleared"
    );
    assert!(
        orchestrator.list_servers().is_empty(),
        "Server registry was not cleared"
    );
    assert_eq!(
        orchestrator.tool_inventory().counts().0,
        0,
        "Tool inventory was not cleared"
    );
}

#[test]
fn test_orchestrator_creation() {
    let orchestrator = McpOrchestrator::new_test();
    assert!(orchestrator.list_servers().is_empty());
}

#[test]
fn test_request_context_creation() {
    let orchestrator = McpOrchestrator::new_test();
    let ctx = orchestrator.create_request_context(
        "req-1",
        TenantContext::new("tenant-1"),
        ApprovalMode::PolicyOnly,
    );

    assert_eq!(ctx.request_id, "req-1");
    assert_eq!(ctx.tenant_ctx.tenant_id.as_str(), "tenant-1");
    assert!(ctx.forwarded_headers.is_empty());
}

#[tokio::test]
async fn request_context_lists_dynamic_tools_and_closes_clients_on_drop() {
    use rmcp::{
        model::{ServerCapabilities, ServerConfig},
        ServerHandler, ServiceExt,
    };

    struct IdleServer;
    impl ServerHandler for IdleServer {
        fn get_info(&self) -> ServerConfig {
            ServerConfig::new(ServerCapabilities::builder().enable_tools().build())
        }
    }

    let orchestrator = McpOrchestrator::new_test();
    orchestrator
        .tool_inventory
        .insert_entry(ToolEntry::from_server_tool(
            "static",
            create_test_tool("base_tool"),
        ));

    let ctx = orchestrator.create_request_context(
        "req-dyn",
        TenantContext::new("tenant-1"),
        ApprovalMode::PolicyOnly,
    );
    let dyn_entry = ToolEntry::from_server_tool("dyn", create_test_tool("dyn_tool"));
    ctx.dynamic_tools
        .write()
        .insert(dyn_entry.qualified_name.clone(), dyn_entry);

    let handler = SmgClientHandler::new("dyn", Arc::clone(&orchestrator.approval_manager));
    let (server_io, client_io) = tokio::io::duplex(4096);
    let (server, client) = tokio::join!(IdleServer.serve(server_io), handler.serve(client_io));
    let server = server.unwrap();
    let client = Arc::new(client.unwrap());
    ctx.dynamic_clients
        .write()
        .insert("dyn".to_string(), client);

    let listed: Vec<String> = ctx
        .list_tools()
        .into_iter()
        .map(|entry| entry.tool_name().to_string())
        .collect();
    assert!(listed.contains(&"base_tool".to_string()));
    assert!(listed.contains(&"dyn_tool".to_string()));
    assert_eq!(ctx.dynamic_server_keys(), vec!["dyn".to_string()]);

    drop(ctx);
    timeout(Duration::from_secs(5), server.waiting())
        .await
        .expect("dropping McpRequestContext closes its dynamic client's connection")
        .unwrap();
}

#[tokio::test]
async fn request_context_add_dynamic_server_registers_tools_and_client() {
    let server = LateServer::start(Duration::ZERO, Duration::ZERO, 0);
    let orchestrator = McpOrchestrator::new_test();
    orchestrator
        .tool_inventory
        .insert_entry(ToolEntry::from_server_tool(
            "static",
            create_test_tool("base_tool"),
        ));

    let ctx = orchestrator.create_request_context(
        "req-add-dyn",
        TenantContext::new("tenant-1"),
        ApprovalMode::PolicyOnly,
    );
    ctx.add_dynamic_server(&streamable("dyn-late", &server.url))
        .await
        .expect("adding dynamic server succeeds");

    let listed: Vec<String> = ctx
        .list_tools()
        .into_iter()
        .map(|entry| entry.tool_name().to_string())
        .collect();
    assert!(listed.contains(&"base_tool".to_string()));
    assert!(listed.contains(&"lookup".to_string()));
    assert_eq!(ctx.dynamic_server_keys(), vec!["dyn-late".to_string()]);
}

#[test]
fn test_handler_context() {
    let orchestrator = McpOrchestrator::new_test();
    let ctx = orchestrator.create_request_context(
        "req-1",
        TenantContext::new("tenant-1"),
        ApprovalMode::Interactive,
    );

    let handler_ctx = ctx.handler_context();
    assert_eq!(handler_ctx.request_id, "req-1");
    assert_eq!(handler_ctx.approval_mode, ApprovalMode::Interactive);
    assert!(handler_ctx.forwarded_headers.is_empty());
}

#[test]
fn test_tool_inventory_access() {
    let orchestrator = McpOrchestrator::new_test();

    let tool = create_test_tool("test_tool");
    let entry = ToolEntry::from_server_tool("test_server", tool);
    orchestrator.tool_inventory.insert_entry(entry);

    assert!(orchestrator.has_tool("test_server", "test_tool"));
    assert!(!orchestrator.has_tool("other_server", "test_tool"));
}

#[test]
fn test_alias_registration() {
    let orchestrator = McpOrchestrator::new_test();

    let tool = create_test_tool("brave_web_search");
    let entry = ToolEntry::from_server_tool("brave", tool);
    orchestrator.tool_inventory.insert_entry(entry);

    let result = orchestrator.register_alias("web_search", "brave", "brave_web_search", None);

    assert!(result.is_ok());
    assert!(orchestrator
        .tool_inventory
        .resolve_alias("web_search")
        .is_some());
}

#[test]
fn test_alias_registration_missing_target() {
    let orchestrator = McpOrchestrator::new_test();

    let result = orchestrator.register_alias("web_search", "missing_server", "missing_tool", None);

    assert!(result.is_err());
}

#[test]
fn test_arg_mapping() {
    let mapping = ArgMapping::new()
        .with_rename("query", "search_query")
        .with_default("limit", serde_json::json!(10));

    let args = serde_json::json!({
        "query": "rust programming"
    });

    let result = McpOrchestrator::apply_arg_mapping(args, &mapping);

    let obj = result.as_object().unwrap();
    assert!(obj.contains_key("search_query"));
    assert!(!obj.contains_key("query"));
    assert_eq!(obj.get("limit"), Some(&serde_json::json!(10)));
}

#[test]
fn test_arg_mapping_overrides_take_precedence() {
    let mapping = ArgMapping::new()
        .with_default("enable_source", serde_json::json!(true))
        .with_override("enable_brave", serde_json::json!(false));

    let args = serde_json::json!({
        "query": "rust programming",
        "enable_brave": true
    });

    let result = McpOrchestrator::apply_arg_mapping(args, &mapping);

    let obj = result.as_object().unwrap();
    assert_eq!(obj.get("enable_source"), Some(&serde_json::json!(true)));
    assert_eq!(obj.get("enable_brave"), Some(&serde_json::json!(false)));
}

#[test]
fn a_listed_tool_goes_in_with_its_direct_arg_mapping() {
    let orchestrator = McpOrchestrator::new_test();

    let mut tools = HashMap::new();
    tools.insert(
        "search_web".to_string(),
        ToolConfig {
            alias: None,
            response_format: Some(ResponseFormatConfig::WebSearchCall),
            arg_mapping: Some(ArgMappingConfig {
                renames: HashMap::new(),
                defaults: HashMap::from([("enable_source".to_string(), serde_json::json!(true))]),
                overrides: HashMap::from([("enable_brave".to_string(), serde_json::json!(false))]),
            }),
        },
    );

    let config = McpServerConfig {
        tools: Some(tools),
        ..sse_server("web-search", "http://localhost:8080/sse")
    };

    swap_server_tools(
        &orchestrator.tool_inventory,
        &config,
        vec![ToolEntry::from_server_tool(
            "web-search",
            create_test_tool("search_web"),
        )],
    );

    let entry = orchestrator
        .tool_inventory
        .get_entry("web-search", "search_web")
        .expect("tool entry should exist");
    let mapping = entry.arg_mapping.expect("direct arg mapping should be set");
    assert_eq!(
        mapping.defaults,
        vec![("enable_source".to_string(), serde_json::json!(true))]
    );
    assert_eq!(
        mapping.overrides,
        vec![("enable_brave".to_string(), serde_json::json!(false))]
    );
}

#[test]
fn an_aliased_tool_keeps_its_arg_mapping_on_the_alias() {
    let orchestrator = McpOrchestrator::new_test();

    let mut tools = HashMap::new();
    tools.insert(
        "search_web".to_string(),
        ToolConfig {
            alias: Some("web_search".to_string()),
            response_format: None,
            arg_mapping: Some(ArgMappingConfig {
                renames: HashMap::new(),
                defaults: HashMap::new(),
                overrides: HashMap::from([("enable_brave".to_string(), serde_json::json!(false))]),
            }),
        },
    );

    let config = McpServerConfig {
        tools: Some(tools),
        ..sse_server("web-search", "http://localhost:8080/sse")
    };

    swap_server_tools(
        &orchestrator.tool_inventory,
        &config,
        vec![ToolEntry::from_server_tool(
            "web-search",
            create_test_tool("search_web"),
        )],
    );
    orchestrator.static_connector().apply_tool_configs(&config);

    let own = orchestrator
        .tool_inventory
        .get_entry("web-search", "search_web")
        .expect("tool entry should exist");
    assert!(
        own.arg_mapping.is_none(),
        "the tool's own entry takes no mapping: the alias carries it"
    );
    let alias = orchestrator
        .tool_inventory
        .get_entry(ALIAS_SERVER_KEY, "web_search")
        .expect("alias entry should exist");
    let mapping = alias
        .alias_target
        .and_then(|target| target.arg_mapping)
        .expect("the alias carries the arg mapping");
    assert_eq!(
        mapping.overrides,
        vec![("enable_brave".to_string(), serde_json::json!(false))]
    );
}

#[tokio::test]
async fn a_listing_that_ends_after_its_connection_left_the_pool_lists_nothing() {
    use rmcp::{
        model::{ListToolsResult, PaginatedRequestParams, ServerCapabilities, ServerConfig},
        service::RequestContext,
        RoleServer, ServerHandler, ServiceExt,
    };
    use tokio::sync::Notify;

    struct Slow {
        asked: Arc<Notify>,
        go: Arc<Notify>,
    }
    impl ServerHandler for Slow {
        fn get_info(&self) -> ServerConfig {
            ServerConfig::new(ServerCapabilities::builder().enable_tools().build())
        }

        async fn list_tools(
            &self,
            _request: Option<PaginatedRequestParams>,
            _context: RequestContext<RoleServer>,
        ) -> Result<ListToolsResult, rmcp::ErrorData> {
            self.asked.notify_one();
            self.go.notified().await;
            Ok(ListToolsResult::with_all_items(vec![create_test_tool(
                "late",
            )]))
        }
    }

    let mut config = McpConfig::default();
    config.pool.max_connections = 1;
    let orchestrator = &McpOrchestrator::new(config).await.unwrap();
    let (asked, go) = (Arc::new(Notify::new()), Arc::new(Notify::new()));
    let server_at = |url: &str| McpServerConfig {
        transport: McpTransport::Streamable {
            url: url.to_string(),
            token: None,
            headers: HashMap::new(),
        },
        ..sse_server("tools", url)
    };
    let pool = |url: &str, client| {
        orchestrator.connection_pool.get_or_create(
            PoolKey::from_config(&server_at(url), None),
            server_at(url),
            |_, _| std::future::ready(Ok(client)),
        )
    };
    let slow = Slow {
        asked: Arc::clone(&asked),
        go: Arc::clone(&go),
    };
    let (server_io, client_io) = tokio::io::duplex(4096);
    let (_server, client) = tokio::join!(slow.serve(server_io), ().serve(client_io));
    let url = "http://slow.example/mcp";
    pool(url, client.unwrap()).await.unwrap();
    let (_idle_io, client_io) = tokio::io::duplex(64);
    let other = pool(
        "http://other.example/mcp",
        rmcp::service::serve_directly((), client_io, None),
    );
    let (listed, ()) = timeout(Duration::from_secs(5), async {
        tokio::join!(orchestrator.connect_dynamic_server(server_at(url)), async {
            asked.notified().await;
            other.await.unwrap();
            go.notify_one();
        })
    })
    .await
    .unwrap();
    assert_eq!(listed.unwrap().list_error, None);

    let key = PoolKey::from_config(&server_at(url), None);
    assert!(orchestrator.connection_pool.get(&key).is_none());
    assert!(orchestrator
        .tool_inventory()
        .get_entry(url, "late")
        .is_none());
}

#[tokio::test]
async fn a_server_whose_connection_left_the_pool_lists_with_an_error() {
    use crate::core::session::{McpServerBinding, McpToolSession};

    let mut config = McpConfig::default();
    config.pool.max_connections = 1;
    let orchestrator = &McpOrchestrator::new(config).await.unwrap();
    let pool = |url: &str| {
        let config = McpServerConfig {
            transport: McpTransport::Streamable {
                url: url.to_string(),
                token: None,
                headers: HashMap::new(),
            },
            ..sse_server("tools", url)
        };
        let key = PoolKey::from_config(&config, None);
        let (_, client_io) = tokio::io::duplex(64);
        let client = rmcp::service::serve_directly((), client_io, None);
        let pooling = orchestrator
            .connection_pool
            .get_or_create(key.clone(), config, |_, _| std::future::ready(Ok(client)));
        async move {
            pooling.await.unwrap();
            key
        }
    };
    let url = "http://tools.example/mcp";
    let mut binding = McpServerBinding {
        label: "tools".to_string(),
        server_key: url.to_string(),
        allowed_tools: None,
        list_error: None,
        pool_key: Some(pool(url).await),
    };
    let list_error = |binding: &McpServerBinding| {
        McpToolSession::new(orchestrator, vec![binding.clone()], "request")
            .list_error_for_binding(&binding.label, url)
    };
    assert_eq!(list_error(&binding), None);

    pool("http://other.example/mcp").await;
    assert_eq!(
        list_error(&binding).as_deref(),
        Some("Server not found: tools")
    );
    binding.label.clear();
    assert_eq!(
        list_error(&binding).as_deref(),
        Some("Server not found: unnamed")
    );
    binding.list_error = Some("boom".to_string());
    assert_eq!(list_error(&binding).as_deref(), Some("boom"));
}

#[test]
fn test_metrics_access() {
    let orchestrator = McpOrchestrator::new_test();
    let metrics = orchestrator.metrics();

    let snapshot = metrics.snapshot();
    assert_eq!(snapshot.total_calls, 0);
}

#[test]
fn test_determine_approval_mode() {
    assert_eq!(
        McpOrchestrator::determine_approval_mode(true),
        ApprovalMode::Interactive
    );

    assert_eq!(
        McpOrchestrator::determine_approval_mode(false),
        ApprovalMode::PolicyOnly
    );
}

#[test]
fn test_pending_approval_count() {
    let orchestrator = McpOrchestrator::new_test();
    assert_eq!(orchestrator.pending_approval_count(), 0);
}

#[test]
fn test_call_tool_by_name_finds_unique_tool() {
    let orchestrator = McpOrchestrator::new_test();

    let tool = create_test_tool("unique_tool");
    let entry = ToolEntry::from_server_tool("server1", tool);
    orchestrator.tool_inventory.insert_entry(entry);

    let tools = orchestrator.tool_inventory.list_tools();
    let matching: Vec<_> = tools
        .into_iter()
        .filter(|(name, server_key, _)| name == "unique_tool" && server_key == "server1")
        .collect();

    assert_eq!(matching.len(), 1);
    assert_eq!(matching[0].1, "server1");
}

#[test]
fn test_call_tool_by_name_collision_detection() {
    let orchestrator = McpOrchestrator::new_test();

    let tool1 = create_test_tool("shared_tool");
    let entry1 = ToolEntry::from_server_tool("server1", tool1);
    orchestrator.tool_inventory.insert_entry(entry1);

    let tool2 = create_test_tool("shared_tool");
    let entry2 = ToolEntry::from_server_tool("server2", tool2);
    orchestrator.tool_inventory.insert_entry(entry2);

    let tools = orchestrator.tool_inventory.list_tools();
    let allowed_servers = ["server1", "server2"];
    let matching: Vec<_> = tools
        .into_iter()
        .filter(|(name, server_key, _)| {
            name == "shared_tool" && allowed_servers.contains(&server_key.as_str())
        })
        .collect();

    assert_eq!(matching.len(), 2);
}

#[test]
fn test_call_tool_by_name_no_collision_with_single_server() {
    let orchestrator = McpOrchestrator::new_test();

    let tool1 = create_test_tool("shared_tool");
    let entry1 = ToolEntry::from_server_tool("server1", tool1);
    orchestrator.tool_inventory.insert_entry(entry1);

    let tool2 = create_test_tool("shared_tool");
    let entry2 = ToolEntry::from_server_tool("server2", tool2);
    orchestrator.tool_inventory.insert_entry(entry2);

    let tools = orchestrator.tool_inventory.list_tools();
    let allowed_servers = ["server1"];
    let matching: Vec<_> = tools
        .into_iter()
        .filter(|(name, server_key, _)| {
            name == "shared_tool" && allowed_servers.contains(&server_key.as_str())
        })
        .collect();

    assert_eq!(matching.len(), 1);
    assert_eq!(matching[0].1, "server1");
}

#[tokio::test]
async fn a_dynamic_servers_dropped_transport_is_a_disconnect_and_leaves_no_lock() {
    let orchestrator = McpOrchestrator::new_test();
    let key = "https://tools.example/mcp";
    let err = orchestrator
        .recover_after_disconnect(key, None)
        .await
        .expect_err("a dynamic server has no static recovery");
    assert!(
        matches!(&err, McpError::ServerDisconnected(name) if name == key),
        "{err:?}"
    );
    assert!(orchestrator.reconnection_locks.is_empty());
}

#[tokio::test]
async fn a_closed_pooled_connection_leaves_the_pool_at_the_next_connect() {
    let orchestrator = McpOrchestrator::new(McpConfig::default()).await.unwrap();
    let url = "http://127.0.0.1:1/mcp";
    let config = McpServerConfig {
        transport: McpTransport::Streamable {
            url: url.to_string(),
            token: None,
            headers: HashMap::new(),
        },
        ..sse_server("tools", url)
    };
    let key = PoolKey::from_config(&config, None);
    let pool = &orchestrator.connection_pool;
    let (server_io, client_io) = tokio::io::duplex(64);
    let client = rmcp::service::serve_directly((), client_io, None);
    let client = pool
        .get_or_create(key.clone(), config.clone(), |_, _| {
            std::future::ready(Ok(client))
        })
        .await
        .unwrap();
    let find = ToolEntry::from_server_tool(url, create_test_tool("find"));
    pool.set_listing(
        &key,
        &client,
        Listing::Listed,
        Arc::from([find.clone()]),
        || orchestrator.tool_inventory.insert_entry(find),
    );

    drop(server_io);
    timeout(Duration::from_secs(5), async {
        while !client.is_transport_closed() {
            tokio::task::yield_now().await;
        }
    })
    .await
    .expect("the client reads its transport closed");
    let err = orchestrator
        .connect_dynamic_server(config)
        .await
        .unwrap_err();
    assert!(matches!(err, McpError::ConnectionFailed(_)), "{err:?}");
    assert!(pool.is_empty());
    assert!(orchestrator.tool_inventory.get_entry(url, "find").is_none());
}

#[tokio::test]
async fn a_dynamic_call_uses_the_connection_its_own_caller_made() {
    use rmcp::{
        model::{CallToolResponse, ContentBlock, ServerCapabilities, ServerConfig},
        service::RequestContext,
        RoleServer, ServerHandler, ServiceExt,
    };

    use crate::core::session::{McpServerBinding, McpToolSession};

    struct Named(&'static str);
    impl ServerHandler for Named {
        fn get_info(&self) -> ServerConfig {
            ServerConfig::new(ServerCapabilities::builder().enable_tools().build())
        }

        async fn call_tool(
            &self,
            _request: CallToolRequestParams,
            _context: RequestContext<RoleServer>,
        ) -> Result<CallToolResponse, rmcp::ErrorData> {
            Ok(CallToolResult::success(vec![ContentBlock::text(self.0)]).into())
        }
    }

    let url = "http://tools.example/mcp";
    let mut config = McpConfig::default();
    config.pool.max_connections = 2;
    let orchestrator = &McpOrchestrator::new(config).await.unwrap();
    // Not read-only here, read-only as the connections list it: a dropped call reads the disconnect
    // where the listed entry ran, and an unknown outcome where this one ran.
    orchestrator
        .tool_inventory()
        .insert_entry(ToolEntry::from_server_tool(url, create_test_tool("whoami")));
    orchestrator
        .tool_inventory()
        .insert_entry(ToolEntry::from_server_tool(url, create_test_tool("write")));
    orchestrator
        .tool_inventory()
        .insert_entry(ToolEntry::from_server_tool(
            "conf",
            create_test_tool("whoami"),
        ));
    orchestrator
        .register_alias("who", "conf", "whoami", None)
        .unwrap();

    let mut servers = Vec::new();
    let mut clients = Vec::new();
    for token in ["three", "two", "one"] {
        let (server_io, client_io) = tokio::io::duplex(4096);
        let (server, client) = tokio::join!(Named(token).serve(server_io), ().serve(client_io));
        servers.push(server.unwrap());
        clients.push(client.unwrap());
    }
    let handler = Arc::new(SmgClientHandler::new(
        url,
        Arc::clone(&orchestrator.approval_manager),
    ));
    let (server_io, client_io) = tokio::io::duplex(4096);
    let (server, client) = tokio::join!(
        Named("configured").serve(server_io),
        (*handler).clone().serve(client_io)
    );
    servers.push(server.unwrap());
    let configured = Arc::new(client.unwrap());
    for name in [url, "conf"] {
        orchestrator.static_servers.insert(
            name.to_string(),
            ServerEntry {
                client: Arc::clone(&configured),
                handler: Arc::clone(&handler),
                config: sse_server(name, url),
                list_error: None,
            },
        );
    }
    let mut connect = |url: &str, token: &str| {
        let config = McpServerConfig {
            transport: McpTransport::Streamable {
                url: url.to_string(),
                token: Some(token.to_string()),
                headers: HashMap::new(),
            },
            ..sse_server("tools", url)
        };
        let key = PoolKey::from_config(&config, None);
        let client = clients.pop().unwrap();
        let pooling = orchestrator
            .connection_pool
            .get_or_create(key.clone(), config, |_, _| std::future::ready(Ok(client)));
        let mut whoami = ToolEntry::from_server_tool(url, create_test_tool("whoami"));
        whoami.annotations.read_only = true;
        let write = ToolEntry::from_server_tool(url, create_test_tool("write"));
        let listed: Arc<[ToolEntry]> = Arc::from([whoami, write]);
        let binding = McpServerBinding {
            label: "tools".to_string(),
            server_key: url.to_string(),
            allowed_tools: None,
            list_error: None,
            pool_key: Some(key.clone()),
        };
        async move {
            let client = pooling.await.unwrap();
            orchestrator
                .connection_pool
                .set_listing(&key, &client, Listing::Listed, listed, || {});
            binding
        }
    };
    let session = |bindings| McpToolSession::new(orchestrator, bindings, "request");
    let input = || ToolExecutionInput {
        call_id: "call".to_string(),
        tool_name: "whoami".to_string(),
        arguments: serde_json::json!({}),
    };
    let read = |output: ToolExecutionOutput| match output.error_message {
        Some(error) => error,
        None => output.output[0]["text"].as_str().unwrap().to_string(),
    };

    let one = connect(url, "one").await;
    let first = session(vec![one.clone()]);
    assert_eq!(read(first.execute_tool(input()).await), "one");

    let two = connect(url, "two").await;
    assert_eq!(
        first.execute_tool(input()).await.error_message.as_deref(),
        Some(
            "Tool call failed: Server access denied: ambiguous MCP connection for 'tools': \
                 multiple credentials or tenants are pooled for this URL"
        )
    );
    let narrowed = McpServerBinding {
        allowed_tools: Some(vec!["other".to_string()]),
        ..one
    };
    let second = session(vec![narrowed, two.clone()]);

    connect("http://other.example/mcp", "three").await;
    assert_eq!(
        first.execute_tool(input()).await.error_message.as_deref(),
        Some("Tool call failed: Server not found: tools")
    );
    assert_eq!(read(second.execute_tool(input()).await), "two");
    let mut ctx = orchestrator.create_request_context(
        "request",
        TenantContext::new("tenant"),
        ApprovalMode::PolicyOnly,
    );
    ctx.pool_key = two.pool_key;
    assert_eq!(
        read(
            orchestrator
                .execute_tool_resolved(input(), url, "tools", &ctx)
                .await
        ),
        "two"
    );
    for (server, label, named) in [
        (url, "tools", "tools"),
        (url, url, "unnamed"),
        (url, "two\nlines", "unnamed"),
        ("conf", "tools", "conf"),
    ] {
        let missing = ToolExecutionInput {
            tool_name: "missing".to_string(),
            ..input()
        };
        let output = orchestrator
            .execute_tool_resolved(missing, server, label, &ctx)
            .await;
        assert_eq!(
            output.error_message,
            Some(format!("Tool 'missing' not found on server '{named}'"))
        );
        assert_eq!(output.error_kind, Some("tool_not_found"));
    }
    let who = ToolExecutionInput {
        tool_name: "who".to_string(),
        ..input()
    };
    assert_eq!(
        read(
            orchestrator
                .execute_tool_resolved(who, ALIAS_SERVER_KEY, "tools", &ctx)
                .await
        ),
        "configured"
    );

    servers.remove(1).cancel().await.unwrap();
    let failed = second.execute_tool(input()).await;
    assert_eq!(failed.error_kind, Some("server_disconnected"));
    assert_eq!(
        failed.error_message.as_deref(),
        Some("Tool call failed: Server disconnected: tools")
    );
    let write = ToolExecutionInput {
        tool_name: "write".to_string(),
        ..input()
    };
    assert_eq!(
        second.execute_tool(write).await.error_message.as_deref(),
        Some(
            "Tool call failed: Tool call outcome unknown: server 'tools' disconnected while \
                 executing 'write'; the call was not retried because the tool is not marked \
                 idempotent or read-only"
        )
    );
    assert_eq!(
        orchestrator
            .execute_tool_resolved(input(), url, "", &ctx)
            .await
            .error_message
            .as_deref(),
        Some(
            "Tool call failed: Tool call outcome unknown: server 'unnamed' disconnected while \
                 executing 'whoami'; the call was not retried because the tool is not marked \
                 idempotent or read-only"
        )
    );
}

#[tokio::test]
async fn each_connection_to_an_address_lists_its_own_tools() {
    use crate::core::session::{McpServerBinding, McpToolSession};

    let server = LateServer::start(Duration::ZERO, Duration::ZERO, 0);
    let other = LateServer::start(Duration::ZERO, Duration::ZERO, 0);
    let mut config = McpConfig::default();
    config.pool.max_connections = 2;
    let orchestrator = &McpOrchestrator::new(config).await.unwrap();
    let connect = |url: &str, account: &str| {
        let config = McpServerConfig {
            transport: McpTransport::Streamable {
                url: url.to_string(),
                token: None,
                headers: HashMap::from([("x-account".to_string(), account.to_string())]),
            },
            ..sse_server("tools", url)
        };
        async move {
            let connected = orchestrator.connect_dynamic_server(config).await.unwrap();
            assert_eq!(connected.list_error, None);
            McpServerBinding {
                label: "tools".to_string(),
                server_key: connected.server_key,
                allowed_tools: None,
                list_error: None,
                pool_key: Some(connected.pool_key),
            }
        }
    };
    let described = |tools: Vec<ToolEntry>| {
        tools
            .iter()
            .map(|entry| {
                let description = entry.tool.description.as_deref().unwrap_or_default();
                format!("{}={description}", entry.tool_name())
            })
            .collect::<Vec<_>>()
    };
    let listed = |binding: &McpServerBinding| {
        described(
            McpToolSession::new(orchestrator, vec![binding.clone()], "request")
                .list_tools_for_binding(binding),
        )
    };

    let one = connect(&server.url, "one").await;
    let two = connect(&server.url, "two").await;
    assert_eq!(one.server_key, two.server_key);
    assert_eq!(listed(&one), ["one=one", "lookup=one"]);
    assert_eq!(listed(&two), ["two=two", "lookup=two"]);
    let more = McpServerBinding {
        label: "more".to_string(),
        ..two.clone()
    };
    let both = McpToolSession::new(orchestrator, vec![one.clone(), more.clone()], "request");
    assert_eq!(
        described(both.list_tools_for_binding(&more)),
        ["one=one", "lookup=one", "two=two"]
    );
    assert_eq!(both.resolve_tool_server_label("one"), "tools");
    assert_eq!(both.resolve_tool_server_label("lookup"), "tools");
    assert_eq!(both.resolve_tool_server_label("two"), "more");
    let narrow = McpServerBinding {
        allowed_tools: Some(vec!["one".to_string()]),
        ..one.clone()
    };
    let split = McpToolSession::new(orchestrator, vec![narrow, more.clone()], "request");
    assert_eq!(
        described(split.mcp_tools().to_vec()),
        ["one=one", "two=two", "lookup=two"]
    );
    assert_eq!(split.resolve_tool_server_label("lookup"), "more");
    let again = connect(&server.url, "one").await;
    assert_eq!(again.pool_key, one.pool_key);
    assert_eq!(listed(&again), ["one=one", "lookup=one"]);

    connect(&other.url, "three").await;
    assert_eq!(listed(&two), Vec::<String>::new());
    assert_eq!(listed(&one), ["one=one", "lookup=one"]);
}

async fn connect_account(orchestrator: &McpOrchestrator, url: &str) -> ConnectedServer {
    let config = McpServerConfig {
        transport: McpTransport::Streamable {
            url: url.to_string(),
            token: None,
            headers: HashMap::from([("x-account".to_string(), "one".to_string())]),
        },
        ..sse_server("tools", url)
    };
    orchestrator.connect_dynamic_server(config).await.unwrap()
}

#[tokio::test]
async fn a_failed_listing_leaves_what_its_connection_listed() {
    let server = LateServer::start(Duration::ZERO, Duration::ZERO, 0);
    let orchestrator = McpOrchestrator::new(McpConfig::default()).await.unwrap();
    let key = connect_account(&orchestrator, &server.url).await.pool_key;
    let names = || {
        orchestrator
            .pooled_tools(&key)
            .unwrap()
            .iter()
            .map(|entry| entry.tool_name().to_string())
            .collect::<Vec<_>>()
    };
    assert_eq!(names(), ["one", "lookup"]);

    let client = orchestrator.connection_pool.get(&key).unwrap();
    assert!(orchestrator.connection_pool.set_listing(
        &key,
        &client,
        Listing::Failed("busy".to_string()),
        Vec::new().into(),
        || {},
    ));
    assert_eq!(names(), ["one", "lookup"]);
}

#[tokio::test]
async fn an_alias_of_a_pooled_tool_registered_again_with_another_target_is_not_called() {
    use crate::core::session::{McpServerBinding, McpToolSession};

    let server = LateServer::start(Duration::ZERO, Duration::ZERO, 0);
    let orchestrator = McpOrchestrator::new(McpConfig::default()).await.unwrap();
    let connected = connect_account(&orchestrator, &server.url).await;
    orchestrator
        .register_alias("find", &connected.server_key, "lookup", None)
        .unwrap();
    let session = McpToolSession::new(
        &orchestrator,
        vec![McpServerBinding {
            label: "tools".to_string(),
            server_key: connected.server_key,
            allowed_tools: None,
            list_error: None,
            pool_key: Some(connected.pool_key),
        }],
        "request",
    );
    assert!(session.has_exposed_tool("find"));

    orchestrator
        .tool_inventory()
        .insert_entry(ToolEntry::from_server_tool(
            "server2",
            create_test_tool("search"),
        ));
    orchestrator
        .register_alias("find", "server2", "search", None)
        .unwrap();
    let refused = session
        .execute_tool(ToolExecutionInput {
            call_id: "call".to_string(),
            tool_name: "find".to_string(),
            arguments: serde_json::json!({}),
        })
        .await;
    assert_eq!(
        refused.error_message.as_deref(),
        Some("Tool 'find' is not in this session's exposed tool map")
    );
}

#[tokio::test]
async fn a_reconnection_lock_leaves_the_map_with_its_last_holder() {
    let orchestrator = McpOrchestrator::new_test();
    let locks = &orchestrator.reconnection_locks;

    let first = ReconnectionLockLease::take(locks, "srv").await;
    let mut second = Box::pin(ReconnectionLockLease::take(locks, "srv"));
    assert!(futures::poll!(second.as_mut()).is_pending());
    drop(first);
    assert!(locks.contains_key("srv"), "a waiting lease keeps the entry");
    drop(second.await);
    assert!(locks.is_empty(), "the last lease out removes the entry");

    let first = ReconnectionLockLease::take(locks, "srv").await;
    let mut cancelled = Box::pin(ReconnectionLockLease::take(locks, "srv"));
    assert!(futures::poll!(cancelled.as_mut()).is_pending());
    drop(cancelled);
    assert!(locks.contains_key("srv"), "the holder keeps the entry");
    drop(first);
    assert!(locks.is_empty(), "a cancelled waiter leaves nothing behind");
}

#[tokio::test]
async fn one_recovery_cycle_serves_every_caller_queued_behind_it() {
    let mut config = McpConfig::default();
    let mut listed = sse_server("listed", "http://127.0.0.1:1/mcp");
    listed.transport = McpTransport::Streamable {
        url: "http://127.0.0.1:1/mcp".to_string(),
        token: None,
        headers: HashMap::new(),
    };
    config.servers.push(listed);
    let orchestrator = Arc::new(McpOrchestrator::new_test_with_config(config));

    let held = ReconnectionLockLease::take(&orchestrator.reconnection_locks, "listed").await;
    let state = Arc::clone(
        orchestrator
            .reconnection_locks
            .get("listed")
            .expect("the held entry")
            .value(),
    );
    #[expect(
        clippy::disallowed_methods,
        reason = "test concurrency: the four callers are the test's own tasks, each joined below"
    )]
    let waiters: Vec<_> = (0..4)
        .map(|_| {
            let orchestrator = Arc::clone(&orchestrator);
            tokio::spawn(async move { orchestrator.recover_after_disconnect("listed", None).await })
        })
        .collect();
    // the map's entry, this clone, the held lease and the four waiters
    for _ in 0..10_000 {
        if Arc::strong_count(&state) >= 7 {
            break;
        }
        tokio::task::yield_now().await;
    }
    assert_eq!(Arc::strong_count(&state), 7, "four callers queued");
    drop(held);

    for waiter in waiters {
        let outcome = waiter.await.expect("the caller's task ran");
        assert!(outcome.is_err(), "nothing listens on the port");
    }
    assert_eq!(
        state.cycles.load(Ordering::SeqCst),
        1,
        "one cycle for the wave"
    );

    assert!(orchestrator
        .recover_after_disconnect("listed", None)
        .await
        .is_err());
    assert_eq!(
        state.cycles.load(Ordering::SeqCst),
        2,
        "a later caller's own cycle"
    );
}

const NO_LISTENER: &str = "http://127.0.0.1:1/mcp";

async fn closed_server(orchestrator: &McpOrchestrator, name: &str, url: &str) {
    let handler = Arc::new(SmgClientHandler::new(
        name,
        Arc::clone(&orchestrator.approval_manager),
    ));
    let (server_io, client_io) = tokio::io::duplex(64);
    let client = Arc::new(rmcp::service::serve_directly(
        (*handler).clone(),
        client_io,
        None,
    ));
    orchestrator.static_servers.insert(
        name.to_string(),
        ServerEntry {
            client: Arc::clone(&client),
            handler,
            config: McpServerConfig {
                transport: McpTransport::Streamable {
                    url: url.to_string(),
                    token: None,
                    headers: HashMap::new(),
                },
                ..sse_server(name, url)
            },
            list_error: None,
        },
    );
    drop(server_io);
    for _ in 0..10_000 {
        if client.is_transport_closed() {
            break;
        }
        tokio::task::yield_now().await;
    }
    assert!(client.is_transport_closed(), "the server's end closed");
}

async fn guarded_call(
    orchestrator: &McpOrchestrator,
    server: &str,
    entry: &ToolEntry,
) -> McpResult<CallToolResult> {
    timeout(
        Duration::from_secs(30),
        orchestrator.execute_tool_with_reconnect(entry, serde_json::json!({}), server, None),
    )
    .await
    .expect("the call answers at its own deadline, not behind the recovery")
}

fn read_only_tool(server: &str) -> ToolEntry {
    let mut tool = create_test_tool("lookup");
    tool.annotations = Some(rmcp::model::ToolAnnotations::new().read_only(true));
    ToolEntry::from_server_tool(server, tool)
}

fn read_http_request(socket: &mut std::net::TcpStream) -> Option<(String, Vec<u8>)> {
    use std::io::Read;

    let mut request = Vec::new();
    let mut buf = [0u8; 4096];
    loop {
        let n = socket.read(&mut buf).unwrap_or(0);
        if n == 0 {
            return None;
        }
        request.extend_from_slice(&buf[..n]);
        let Some(end) = request.windows(4).position(|w| w == b"\r\n\r\n") else {
            continue;
        };
        let head = String::from_utf8_lossy(&request[..end]).to_ascii_lowercase();
        let length = head
            .lines()
            .find_map(|line| line.strip_prefix("content-length:"))
            .and_then(|length| length.trim().parse::<usize>().ok())
            .unwrap_or(0);
        if request.len() >= end + 4 + length {
            return Some((head, request.split_off(end + 4)));
        }
    }
}

struct LateServer {
    url: String,
    handshakes: Arc<AtomicUsize>,
    stop: Arc<AtomicBool>,
    addr: std::net::SocketAddr,
}

impl LateServer {
    fn start(silent: Duration, late: Duration, unanswered: usize) -> Self {
        use std::{net::TcpListener, thread};

        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let handshakes = Arc::new(AtomicUsize::new(0));
        let stop = Arc::new(AtomicBool::new(false));
        let (counted, stopped) = (Arc::clone(&handshakes), Arc::clone(&stop));
        let opens = Instant::now() + silent;
        thread::spawn(move || {
            for socket in listener.incoming() {
                let Ok(socket) = socket else { break };
                if stopped.load(Ordering::Acquire) {
                    break;
                }
                let counted = Arc::clone(&counted);
                thread::spawn(move || Self::answer(socket, &counted, opens, late, unanswered));
            }
        });
        Self {
            url: format!("http://{addr}/mcp"),
            handshakes,
            stop,
            addr,
        }
    }

    fn answer(
        mut socket: std::net::TcpStream,
        handshakes: &AtomicUsize,
        opens: Instant,
        late: Duration,
        unanswered: usize,
    ) {
        use std::{
            io::{Read, Write},
            thread,
        };

        let Some((head, body)) = read_http_request(&mut socket) else {
            return;
        };
        if !head.starts_with("post ") {
            let _ = socket.write_all(
                b"HTTP/1.1 405 Method Not Allowed\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
            );
            return;
        }
        let request: Value = serde_json::from_slice(&body).unwrap_or_default();
        let method = request["method"].as_str().unwrap_or_default();
        if method == "initialize" && handshakes.fetch_add(1, Ordering::AcqRel) < unanswered {
            let mut buf = [0u8; 4096];
            let _ = socket.read(&mut buf);
            return;
        }
        let due = (Instant::now() + late).max(opens);
        thread::sleep(due.saturating_duration_since(Instant::now()));
        let result = match method {
            "initialize" => serde_json::json!({
                "protocolVersion": request["params"]["protocolVersion"],
                "capabilities": { "tools": {} },
                "serverInfo": { "name": "late", "version": "0" },
            }),
            "tools/list" => match head
                .lines()
                .find_map(|line| line.strip_prefix("x-account:"))
            {
                Some(account) => {
                    let account = account.trim();
                    let tools: Vec<Value> = [account, "lookup"]
                        .into_iter()
                        .map(|name| {
                            serde_json::json!({
                                "name": name,
                                "description": account,
                                "inputSchema": { "type": "object" },
                            })
                        })
                        .collect();
                    serde_json::json!({ "tools": tools })
                }
                None => serde_json::json!({
                    "tools": [{
                        "name": "lookup",
                        "description": "Answers every call",
                        "inputSchema": { "type": "object" },
                    }],
                }),
            },
            "prompts/list" => serde_json::json!({ "prompts": [] }),
            "resources/list" => serde_json::json!({ "resources": [] }),
            "tools/call" => serde_json::json!({
                "content": [{ "type": "text", "text": "served" }],
            }),
            _ => serde_json::json!({}),
        };
        let answer = if request.get("id").is_none() {
            "HTTP/1.1 202 Accepted\r\nContent-Length: 0\r\nConnection: close\r\n\r\n".to_string()
        } else {
            let body =
                serde_json::json!({ "jsonrpc": "2.0", "id": request["id"], "result": result })
                    .to_string();
            format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                body.len()
            )
        };
        let _ = socket.write_all(answer.as_bytes());
    }
}

impl Drop for LateServer {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Release);
        let _ = std::net::TcpStream::connect(self.addr);
    }
}

#[tokio::test]
async fn a_call_answers_at_its_deadline_while_its_server_recovers() {
    let mut config = McpConfig::default();
    config.pool.call_timeout = 1;
    let mut orchestrator = McpOrchestrator::new_test_with_config(config);
    // The production budget: the waits between a cycle's connection attempts outlast the bound.
    orchestrator.reconnection = ReconnectionManager::default();
    closed_server(&orchestrator, "queued", NO_LISTENER).await;
    closed_server(&orchestrator, "running", NO_LISTENER).await;

    let (queued, running) = (read_only_tool("queued"), read_only_tool("running"));
    let order = ToolEntry::from_server_tool("queued", create_test_tool("order"));

    let held = ReconnectionLockLease::take(&orchestrator.reconnection_locks, "queued").await;
    let (replayable, not_replayable, ran_the_cycle) = tokio::join!(
        guarded_call(&orchestrator, "queued", &queued),
        guarded_call(&orchestrator, "queued", &order),
        guarded_call(&orchestrator, "running", &running),
    );
    assert!(
        matches!(replayable, Err(McpError::CallTimeout { secs: 1, .. })),
        "{replayable:?}"
    );
    assert!(
        matches!(not_replayable, Err(McpError::OutcomeUnknown { .. })),
        "{not_replayable:?}"
    );
    assert!(
        matches!(ran_the_cycle, Err(McpError::CallTimeout { secs: 1, .. })),
        "{ran_the_cycle:?}"
    );

    drop(held);
    assert!(
        orchestrator.reconnection_locks.contains_key("running"),
        "the cycle outlives the call that started it"
    );
    assert!(
        !orchestrator.reconnection_locks.contains_key("queued"),
        "a wait cut at a deadline holds no lock entry"
    );
    assert!(
        orchestrator.static_servers.contains_key("running"),
        "the entry stays while its cycle runs"
    );

    orchestrator.shutdown_token.cancel();
    timeout(Duration::from_secs(5), async {
        while !orchestrator.reconnection_locks.is_empty() {
            tokio::task::yield_now().await;
        }
    })
    .await
    .expect("the cancelled cycle releases its lock");
    let behind_shutdown = timeout(
        Duration::from_millis(200),
        guarded_call(&orchestrator, "running", &running),
    )
    .await
    .expect("no cycle starts behind a shutdown");
    assert!(
        matches!(&behind_shutdown, Err(McpError::ServerDisconnected(name)) if name == "running"),
        "{behind_shutdown:?}"
    );
    assert!(orchestrator.reconnection_locks.is_empty());
}

#[tokio::test]
async fn a_recovery_cycle_goes_on_behind_the_calls_cut_at_their_deadlines() {
    let server = LateServer::start(Duration::from_secs(2), Duration::from_millis(300), 0);
    let mut config = McpConfig::default();
    config.pool.call_timeout = 1;
    let orchestrator = McpOrchestrator::new_test_with_config(config);
    closed_server(&orchestrator, "late", &server.url).await;
    let dropped = Arc::clone(&orchestrator.static_servers.get("late").unwrap().client);
    let lookup = read_only_tool("late");

    let back = || {
        orchestrator
            .static_servers
            .get("late")
            .is_some_and(|entry| !Arc::ptr_eq(&dropped, &entry.client))
    };

    let calls = futures::future::join_all((0..50).map(|nth| {
        let (orchestrator, lookup, back) = (&orchestrator, &lookup, &back);
        async move {
            tokio::time::sleep(Duration::from_millis(100) * nth).await;
            let began_back = back();
            let answer = guarded_call(orchestrator, "late", lookup).await;
            (began_back, answer, back())
        }
    }))
    .await;

    let first = calls.first();
    assert!(
        matches!(
            first,
            Some((false, Err(McpError::CallTimeout { secs: 1, .. }), false))
        ),
        "{first:?}"
    );
    for (nth, (back, answer, _)) in calls.iter().enumerate() {
        assert!(
            matches!(answer, Ok(_) | Err(McpError::CallTimeout { secs: 1, .. })),
            "call {nth} was neither served nor cut at its bound: {answer:?}"
        );
        assert!(
            !back || answer.is_ok(),
            "call {nth} began behind the cycle's end and was not served: {answer:?}"
        );
    }
    assert!(
        calls.last().is_some_and(|(back, ..)| *back),
        "the server is back while the calls still come"
    );
    assert_eq!(
        server.handshakes.load(Ordering::Acquire),
        1,
        "one cycle makes one connection attempt"
    );
}

#[tokio::test]
async fn shutdown_ends_a_recovery_cycle_for_the_callers_queued_behind_it() {
    use futures::FutureExt;

    let mut orchestrator = McpOrchestrator::new_test();
    // The production budget: the cycle waits between its attempts, so it
    // still runs when the shutdown comes.
    orchestrator.reconnection = ReconnectionManager::default();
    closed_server(&orchestrator, "down", NO_LISTENER).await;
    let dropped = Arc::clone(&orchestrator.static_servers.get("down").unwrap().client);
    let lookup = read_only_tool("down");

    let queued_lease = async {
        timeout(Duration::from_secs(5), async {
            while !orchestrator.reconnection_locks.contains_key("down") {
                tokio::task::yield_now().await;
            }
        })
        .await
        .expect("a call starts the cycle");
        ReconnectionLockLease::take(&orchestrator.reconnection_locks, "down")
            .await
            .a_cycle_ran_while_waiting()
    };
    let shutdown = async {
        tokio::time::sleep(Duration::from_millis(100)).await;
        orchestrator.shutdown_token.cancel();
    };
    let (started_the_cycle, queued, also_queued, a_cycle_ran, ()) = tokio::join!(
        guarded_call(&orchestrator, "down", &lookup),
        guarded_call(&orchestrator, "down", &lookup),
        guarded_call(&orchestrator, "down", &lookup),
        queued_lease,
        shutdown,
    );
    for answer in [started_the_cycle, queued, also_queued] {
        assert!(
            matches!(&answer, Err(McpError::ServerDisconnected(name)) if name == "down"),
            "{answer:?}"
        );
    }
    assert!(
        a_cycle_ran,
        "the cancelled cycle is counted before its lock releases"
    );
    assert!(orchestrator.reconnection_locks.is_empty());

    let behind_shutdown = orchestrator
        .recover_after_disconnect("down", Some(dropped))
        .now_or_never()
        .expect("a recovery behind the shutdown answers at its first poll: it starts no task");
    assert!(
        matches!(&behind_shutdown, Err(McpError::ServerDisconnected(name)) if name == "down"),
        "{behind_shutdown:?}"
    );
    assert!(orchestrator.reconnection_locks.is_empty());
}

#[tokio::test]
async fn a_recovery_attempt_ends_at_its_bound() {
    let server = LateServer::start(Duration::ZERO, Duration::ZERO, 1);
    let mut orchestrator = McpOrchestrator::new_test();
    orchestrator.reconnection = ReconnectionManager {
        max_retries: 2,
        base_delay: Duration::ZERO,
        max_delay: Duration::ZERO,
    };
    orchestrator.reconnect_attempt_bound = Duration::from_millis(300);
    closed_server(&orchestrator, "hung", &server.url).await;
    let lookup = read_only_tool("hung");

    let served = timeout(
        Duration::from_secs(10),
        orchestrator.execute_tool_with_reconnect(&lookup, serde_json::json!({}), "hung", None),
    )
    .await
    .expect("the attempt ends at its bound");
    assert!(served.is_ok(), "{served:?}");
    assert_eq!(
        server.handshakes.load(Ordering::Acquire),
        2,
        "the second attempt connected"
    );
}

#[tokio::test]
async fn shutdown_returns_behind_the_end_of_a_recovery_cycle_in_flight() {
    let mut orchestrator = McpOrchestrator::new_test();
    // The production budget: the cycle waits between its attempts, so it
    // still runs when the shutdown comes.
    orchestrator.reconnection = ReconnectionManager::default();
    closed_server(&orchestrator, "down", NO_LISTENER).await;
    let dropped = Arc::clone(&orchestrator.static_servers.get("down").unwrap().client);

    let cut = timeout(
        Duration::from_millis(50),
        orchestrator.recover_after_disconnect("down", Some(dropped)),
    )
    .await;
    assert!(cut.is_err(), "the cycle outlives its caller: {cut:?}");
    assert!(
        orchestrator.reconnection_locks.contains_key("down"),
        "the cycle is in flight"
    );

    timeout(Duration::from_secs(5), orchestrator.shutdown())
        .await
        .expect("a cancelled cycle ends at its next poll");
    assert!(
        orchestrator.reconnection_locks.is_empty(),
        "no recovery cycle is left behind shutdown()"
    );
    assert!(orchestrator.static_servers.is_empty());
}

#[tokio::test]
async fn a_recovery_attempt_is_bound_by_the_call_bound_and_no_less_than_its_default() {
    let default = McpConfig::default().pool.call_timeout;
    let rows = [
        (0, default),
        (default - 1, default),
        (default + 1, default + 1),
    ];
    for (call_timeout, bound) in rows {
        let mut config = McpConfig::default();
        config.pool.call_timeout = call_timeout;
        let constructed = [
            McpOrchestrator::new(config.clone()).await.unwrap(),
            McpOrchestrator::new_test_with_config(config),
        ];
        for orchestrator in constructed {
            assert_eq!(
                orchestrator.reconnect_attempt_bound,
                Duration::from_secs(bound),
                "a call bound of {call_timeout} s"
            );
        }
    }
}

#[test]
fn a_calls_recovery_is_keyed_by_the_server_it_reaches() {
    let plain = ToolEntry::new(
        QualifiedToolName::new("brave", "web_search"),
        create_test_tool("web_search"),
    );
    assert_eq!(McpOrchestrator::target_server_key(&plain), "brave");

    let alias = ToolEntry::new(
        QualifiedToolName::new(ALIAS_SERVER_KEY, "search"),
        create_test_tool("web_search"),
    )
    .with_alias(AliasTarget {
        target: QualifiedToolName::new("brave", "web_search"),
        arg_mapping: None,
    });
    assert_eq!(McpOrchestrator::target_server_key(&alias), "brave");
}

#[test]
fn test_call_tool_by_name_tool_not_found() {
    let orchestrator = McpOrchestrator::new_test();

    let tool = create_test_tool("existing_tool");
    let entry = ToolEntry::from_server_tool("server1", tool);
    orchestrator.tool_inventory.insert_entry(entry);

    let tools = orchestrator.tool_inventory.list_tools();
    let allowed_servers = ["server1"];
    let matching: Vec<_> = tools
        .into_iter()
        .filter(|(name, server_key, _)| {
            name == "nonexistent_tool" && allowed_servers.contains(&server_key.as_str())
        })
        .collect();

    assert_eq!(matching.len(), 0);
}

#[tokio::test]
async fn the_first_connected_server_of_a_builtin_type_answers_until_shutdown() {
    let search = |name: &str, tool: &str| McpServerConfig {
        builtin_type: Some(BuiltinToolType::WebSearchPreview),
        builtin_tool_name: Some(tool.to_string()),
        ..sse_server(name, "http://localhost:1/sse")
    };
    let orchestrator = McpOrchestrator::new_test_with_config(McpConfig {
        servers: vec![search("configured", "configured_search")],
        ..Default::default()
    });
    let found = || orchestrator.find_builtin_server(BuiltinToolType::WebSearchPreview);
    let answer = |server: &str, tool: &str| Some((server.to_string(), tool.to_string()));
    assert_eq!(found(), answer("configured", "configured_search"));

    orchestrator
        .static_connector()
        .index_builtin_server(&search("first", "search"));
    orchestrator
        .static_connector()
        .index_builtin_server(&search("second", "other_search"));
    orchestrator
        .static_connector()
        .index_builtin_server(&search("first", "search"));
    assert_eq!(found(), answer("first", "search"));
    assert_eq!(
        orchestrator.find_builtin_server(BuiltinToolType::CodeInterpreter),
        None
    );

    orchestrator.shutdown().await;
    assert_eq!(found(), answer("configured", "configured_search"));
}

#[test]
fn test_find_builtin_server_web_search() {
    let config = McpConfig {
        servers: vec![McpServerConfig {
            builtin_type: Some(BuiltinToolType::WebSearchPreview),
            builtin_tool_name: Some("brave_web_search".to_string()),
            ..sse_server("brave", "https://mcp.brave.com/sse")
        }],
        ..Default::default()
    };

    let orchestrator = McpOrchestrator::new_test_with_config(config);

    let result = orchestrator.find_builtin_server(BuiltinToolType::WebSearchPreview);
    assert!(result.is_some());

    let (server_key, tool_name) = result.unwrap();
    assert_eq!(server_key, "brave");
    assert_eq!(tool_name, "brave_web_search");

    let result = orchestrator.find_builtin_server(BuiltinToolType::CodeInterpreter);
    assert!(result.is_none());
}

#[test]
fn test_find_builtin_server_with_custom_response_format() {
    let mut tools = HashMap::new();
    tools.insert(
        "my_search".to_string(),
        ToolConfig {
            alias: None,
            response_format: Some(ResponseFormatConfig::Passthrough), // Override default
            arg_mapping: None,
        },
    );

    let config = McpConfig {
        servers: vec![McpServerConfig {
            tools: Some(tools),
            builtin_type: Some(BuiltinToolType::WebSearchPreview),
            builtin_tool_name: Some("my_search".to_string()),
            ..sse_server("custom-search", "http://localhost:3000/sse")
        }],
        ..Default::default()
    };

    let orchestrator = McpOrchestrator::new_test_with_config(config);

    let result = orchestrator.find_builtin_server(BuiltinToolType::WebSearchPreview);
    assert!(result.is_some());

    let (server_key, tool_name) = result.unwrap();
    assert_eq!(server_key, "custom-search");
    assert_eq!(tool_name, "my_search");
}

#[test]
fn test_find_builtin_server_no_config() {
    let orchestrator = McpOrchestrator::new_test();

    assert!(orchestrator
        .find_builtin_server(BuiltinToolType::WebSearchPreview)
        .is_none());
    assert!(orchestrator
        .find_builtin_server(BuiltinToolType::CodeInterpreter)
        .is_none());
    assert!(orchestrator
        .find_builtin_server(BuiltinToolType::FileSearch)
        .is_none());
}

#[tokio::test]
async fn every_client_names_identity_so_a_server_compressing_unasked_answers_in_the_clear() {
    use std::{
        io::{Read, Write},
        net::TcpListener,
        sync::mpsc,
        thread,
    };
    // `{"ok":true}` under gzip: what the server sends a request that names no coding.
    const GZIPPED_BODY: &[u8] = &[
        0x1f, 0x8b, 0x08, 0x00, 0x00, 0x00, 0x00, 0x00, 0x02, 0x03, 0xab, 0x56, 0xca, 0xcf, 0x56,
        0xb2, 0x2a, 0x29, 0x2a, 0x4d, 0xad, 0x05, 0x00, 0x90, 0x5f, 0xd4, 0xa7, 0x0b, 0x00, 0x00,
        0x00,
    ];
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let (tx, rx) = mpsc::channel::<String>();
    thread::spawn(move || {
        let (mut socket, _) = listener.accept().unwrap();
        let mut head = Vec::new();
        let mut buf = [0u8; 1024];
        loop {
            let n = socket.read(&mut buf).unwrap_or(0);
            if n == 0 {
                break;
            }
            head.extend_from_slice(&buf[..n]);
            if head.windows(4).any(|w| w == b"\r\n\r\n") {
                break;
            }
        }
        let head = String::from_utf8_lossy(&head).into_owned();
        let names_identity = head
            .lines()
            .any(|line| line.eq_ignore_ascii_case("accept-encoding: identity"));
        let _ = tx.send(head);
        let response_head: &[u8] = if names_identity {
            b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: 11\r\nConnection: close\r\n\r\n"
        } else {
            b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Encoding: gzip\r\nContent-Length: 31\r\nConnection: close\r\n\r\n"
        };
        let body: &[u8] = if names_identity {
            b"{\"ok\":true}"
        } else {
            GZIPPED_BODY
        };
        let _ = socket
            .write_all(response_head)
            .and_then(|()| socket.write_all(body));
    });

    let client = build_http_client(None, Some("token"), &HashMap::new()).unwrap();
    let response = client.get(format!("http://{addr}/")).send().await.unwrap();
    assert_eq!(response.status(), 200);
    let body: Value = response.json().await.unwrap();
    assert_eq!(body, serde_json::json!({ "ok": true }));
    let head = rx.recv().unwrap();
    assert!(
        head.lines()
            .any(|line| line.eq_ignore_ascii_case("accept-encoding: identity")),
        "the request head names no identity coding:\n{head}"
    );
}

/// A close with unread bytes resets the connection under the answer, so the whole request body is
/// read.
fn read_request(socket: &mut std::net::TcpStream) -> String {
    use std::io::Read;
    let mut seen = Vec::new();
    let mut buf = [0u8; 1024];
    loop {
        if let Some(end) = seen.windows(4).position(|w| w == b"\r\n\r\n") {
            let head = String::from_utf8_lossy(&seen[..end]).into_owned();
            let length = head
                .lines()
                .filter_map(|line| line.split_once(':'))
                .find(|(name, _)| name.eq_ignore_ascii_case("content-length"))
                .and_then(|(_, value)| value.trim().parse::<usize>().ok())
                .unwrap_or(0);
            if seen.len() >= end + 4 + length {
                return head;
            }
        }
        match socket.read(&mut buf) {
            Ok(0) | Err(_) => return String::from_utf8_lossy(&seen).into_owned(),
            Ok(n) => seen.extend_from_slice(&buf[..n]),
        }
    }
}

#[tokio::test]
async fn a_redirect_to_another_address_fails_the_connect_and_no_entry_header_reaches_it() {
    use std::{
        io::Write,
        net::TcpListener,
        sync::{
            atomic::{AtomicUsize, Ordering},
            Arc,
        },
        thread,
    };

    let target = TcpListener::bind("127.0.0.1:0").unwrap();
    let target_addr = target.local_addr().unwrap();
    let keyed = Arc::new(AtomicUsize::new(0));
    let counted = Arc::clone(&keyed);
    thread::spawn(move || {
        for socket in target.incoming() {
            let Ok(mut socket) = socket else { break };
            let head = read_request(&mut socket);
            if head
                .lines()
                .any(|line| line.to_ascii_lowercase().starts_with("x-api-key:"))
            {
                counted.fetch_add(1, Ordering::SeqCst);
            }
            let _ = socket
                .write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 0\r\nConnection: close\r\n\r\n");
        }
    });
    let moved = TcpListener::bind("127.0.0.1:0").unwrap();
    let moved_addr = moved.local_addr().unwrap();
    thread::spawn(move || {
        for socket in moved.incoming() {
            let Ok(mut socket) = socket else { break };
            read_request(&mut socket);
            let answer = format!(
                "HTTP/1.1 308 Permanent Redirect\r\nLocation: http://{target_addr}/target\r\n\
                 Content-Length: 0\r\nConnection: close\r\n\r\n"
            );
            let _ = socket.write_all(answer.as_bytes());
        }
    });

    let orchestrator = McpOrchestrator::new(McpConfig::default()).await.unwrap();
    let url = format!("http://{moved_addr}/mcp");
    let config = McpServerConfig {
        transport: McpTransport::Streamable {
            url: url.clone(),
            token: None,
            headers: HashMap::from([("x-api-key".to_string(), "the entry key".to_string())]),
        },
        ..sse_server("tools", &url)
    };
    let err = orchestrator
        .connect_dynamic_server(config)
        .await
        .unwrap_err();

    assert!(
        matches!(&err, McpError::ConnectionFailed(message)
            if message.ends_with(REDIRECT_LEAVES_ORIGIN)
                && !message.contains(&target_addr.to_string())),
        "{err:?}"
    );
    assert_eq!(keyed.load(Ordering::SeqCst), 0);
}

fn redirecting_server(
    location: impl Fn(std::net::SocketAddr) -> String,
    redirects: usize,
) -> (std::net::SocketAddr, Arc<AtomicUsize>) {
    use std::{
        io::Write,
        net::TcpListener,
        sync::{
            atomic::{AtomicUsize, Ordering},
            Arc,
        },
        thread,
    };
    let server = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = server.local_addr().unwrap();
    let redirect = format!(
        "HTTP/1.1 307 Temporary Redirect\r\nLocation: {}\r\n\
         Content-Length: 0\r\nConnection: close\r\n\r\n",
        location(addr)
    );
    let taken = Arc::new(AtomicUsize::new(0));
    let counted = Arc::clone(&taken);
    thread::spawn(move || {
        for socket in server.incoming() {
            let Ok(mut socket) = socket else { break };
            read_request(&mut socket);
            let answer: &[u8] = if counted.fetch_add(1, Ordering::SeqCst) < redirects {
                redirect.as_bytes()
            } else {
                b"HTTP/1.1 200 OK\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
            };
            let _ = socket.write_all(answer);
        }
    });
    (addr, taken)
}

#[tokio::test]
async fn a_redirect_inside_the_origin_of_the_entry_is_followed() {
    let (addr, taken) = redirecting_server(|addr| format!("http://{addr}/mcp/"), 1);
    let client = build_http_client(None, None, &HashMap::new()).unwrap();
    let answer = client
        .post(format!("http://{addr}/mcp"))
        .body("{}")
        .send()
        .await
        .unwrap();

    assert_eq!(answer.status(), 200);
    assert_eq!(answer.url().path(), "/mcp/");
    assert_eq!(taken.load(Ordering::SeqCst), 2);
}

#[tokio::test]
async fn a_redirect_loop_inside_the_origin_ends_in_an_error_at_the_hop_limit() {
    let (addr, taken) = redirecting_server(|addr| format!("http://{addr}/mcp/"), usize::MAX);
    let client = build_http_client(None, None, &HashMap::new()).unwrap();
    let err = client
        .post(format!("http://{addr}/mcp"))
        .body("{}")
        .send()
        .await
        .unwrap_err();

    assert!(err.is_redirect(), "{err:?}");
    assert_eq!(taken.load(Ordering::SeqCst), 11);
}

#[tokio::test]
async fn a_redirect_to_another_host_on_the_same_port_is_an_error() {
    let (addr, taken) =
        redirecting_server(|addr| format!("http://localhost:{}/mcp/", addr.port()), 1);
    let client = build_http_client(None, None, &HashMap::new()).unwrap();
    let err = client
        .post(format!("http://{addr}/mcp"))
        .body("{}")
        .send()
        .await
        .unwrap_err();

    let reason = std::error::Error::source(&err).map(ToString::to_string);
    assert_eq!(reason.as_deref(), Some(REDIRECT_LEAVES_ORIGIN), "{err:?}");
    assert_eq!(taken.load(Ordering::SeqCst), 1);
}

#[tokio::test]
async fn a_redirect_to_another_scheme_on_the_same_host_and_port_is_an_error() {
    let (addr, taken) = redirecting_server(|addr| format!("https://{addr}/mcp/"), 1);
    let client = build_http_client(None, None, &HashMap::new()).unwrap();
    let err = client
        .post(format!("http://{addr}/mcp"))
        .body("{}")
        .send()
        .await
        .unwrap_err();

    let reason = std::error::Error::source(&err).map(ToString::to_string);
    assert_eq!(reason.as_deref(), Some(REDIRECT_LEAVES_ORIGIN), "{err:?}");
    assert_eq!(taken.load(Ordering::SeqCst), 1);
}

struct Whoami(Option<[Arc<tokio::sync::Notify>; 2]>);

impl rmcp::ServerHandler for Whoami {
    fn get_info(&self) -> rmcp::model::ServerConfig {
        rmcp::model::ServerConfig::new(
            rmcp::model::ServerCapabilities::builder()
                .enable_tools()
                .build(),
        )
    }

    async fn call_tool(
        &self,
        _request: CallToolRequestParams,
        _context: rmcp::service::RequestContext<rmcp::RoleServer>,
    ) -> Result<rmcp::model::CallToolResponse, rmcp::ErrorData> {
        if let Some([reached, release]) = &self.0 {
            reached.notify_one();
            release.notified().await;
        }
        Ok(CallToolResult::success(vec![rmcp::model::ContentBlock::text("me")]).into())
    }
}

async fn pooled_whoami<'a>(
    orchestrator: &'a McpOrchestrator,
    url: &str,
    category: ToolCategory,
    server: Whoami,
) -> (session::McpToolSession<'a>, impl Sized) {
    use rmcp::ServiceExt;

    let whoami =
        ToolEntry::from_server_tool(url, create_test_tool("whoami")).with_category(category);
    orchestrator.tool_inventory().insert_entry(whoami.clone());
    let (server_io, client_io) = tokio::io::duplex(4096);
    let (served, client) = tokio::join!(server.serve(server_io), ().serve(client_io));
    let client = client.unwrap();
    let config = sse_server("tools", url);
    let key = PoolKey::from_config(&config, None);
    let client = orchestrator
        .connection_pool
        .get_or_create(key.clone(), config, |_, _| std::future::ready(Ok(client)))
        .await
        .unwrap();
    orchestrator.connection_pool.set_listing(
        &key,
        &client,
        Listing::Listed,
        Arc::from([whoami]),
        || {},
    );
    let binding = session::McpServerBinding {
        label: "tools".to_string(),
        server_key: url.to_string(),
        allowed_tools: None,
        list_error: None,
        pool_key: Some(key),
    };
    (
        session::McpToolSession::new(orchestrator, vec![binding], "request"),
        served.unwrap(),
    )
}

fn whoami_call() -> ToolExecutionInput {
    ToolExecutionInput {
        call_id: "call".to_string(),
        tool_name: "whoami".to_string(),
        arguments: serde_json::json!({}),
    }
}

#[tokio::test]
async fn a_dynamic_servers_latency_stats_leave_with_its_pooled_connection() {
    let mut config = McpConfig::default();
    config.pool.max_connections = 1;
    let orchestrator = &McpOrchestrator::new(config).await.unwrap();
    let urls = [
        "http://a.example/mcp",
        "http://b.example/mcp",
        "http://c.example/mcp",
    ];

    for url in urls {
        let (session, _served) =
            pooled_whoami(orchestrator, url, ToolCategory::Dynamic, Whoami(None)).await;
        let output = session.execute_tool(whoami_call()).await;
        assert_eq!(output.error_message, None);
    }

    let held: Vec<String> = orchestrator
        .metrics()
        .all_tool_latencies()
        .into_iter()
        .map(|(tool, _)| tool.server_key().to_string())
        .collect();
    assert_eq!(held, [urls[2]]);
}

#[tokio::test]
async fn a_call_ending_behind_its_servers_eviction_keeps_no_latency_stats() {
    let url = "http://slow.example/mcp";
    for (category, kept) in [(ToolCategory::Dynamic, false), (ToolCategory::Static, true)] {
        let mut config = McpConfig::default();
        config.pool.max_connections = 1;
        let orchestrator = &McpOrchestrator::new(config).await.unwrap();
        let gate = [(); 2].map(|()| Arc::new(tokio::sync::Notify::new()));
        let [reached, release] = &gate;
        let (session, _served) =
            pooled_whoami(orchestrator, url, category, Whoami(Some(gate.clone()))).await;

        let evict = async {
            timeout(Duration::from_secs(10), reached.notified())
                .await
                .expect("the call reached its server");
            let other = "http://other.example/mcp";
            let pooled = pooled_whoami(orchestrator, other, category, Whoami(None)).await;
            assert!(!orchestrator
                .tool_inventory()
                .has_tool_qualified(url, "whoami"));
            release.notify_one();
            pooled
        };
        let (_output, _other) = tokio::join!(session.execute_tool(whoami_call()), evict);

        let stats = orchestrator
            .metrics()
            .tool_latency(&QualifiedToolName::new(url, "whoami"));
        assert_eq!(stats.is_some(), kept, "{category:?}");
    }
}

struct Paging {
    pages: Arc<AtomicUsize>,
    last: Option<usize>,
    description_len: usize,
}

impl rmcp::ServerHandler for Paging {
    fn get_info(&self) -> rmcp::model::ServerConfig {
        rmcp::model::ServerConfig::new(
            rmcp::model::ServerCapabilities::builder()
                .enable_tools()
                .build(),
        )
    }

    async fn list_tools(
        &self,
        _request: Option<rmcp::model::PaginatedRequestParams>,
        _context: rmcp::service::RequestContext<rmcp::RoleServer>,
    ) -> Result<rmcp::model::ListToolsResult, rmcp::ErrorData> {
        let page = self.pages.fetch_add(1, Ordering::SeqCst);
        let mut tool = create_test_tool(&format!("tool_{page}"));
        tool.description = Some("x".repeat(self.description_len).into());
        let mut result = rmcp::model::ListToolsResult::with_all_items(vec![tool]);
        if self.last != Some(page + 1) {
            result.next_cursor = Some(format!("after_{page}"));
        }
        Ok(result)
    }
}

async fn list_paging(
    last: Option<usize>,
    description_len: usize,
) -> (Result<usize, String>, usize) {
    use rmcp::ServiceExt;

    let pages = Arc::new(AtomicUsize::new(0));
    let server = Paging {
        pages: Arc::clone(&pages),
        last,
        description_len,
    };
    let (server_io, client_io) = tokio::io::duplex(4096);
    let (server, client) = tokio::join!(server.serve(server_io), ().serve(client_io));
    let (_server, client) = (server.unwrap(), client.unwrap());
    let listing = tools_of(&client, "paging", "paging", ToolCategory::Dynamic);
    let listed = timeout(Duration::from_secs(20), listing)
        .await
        .expect("the listing ends");
    (
        listed.map(|tools| tools.len()),
        pages.load(Ordering::SeqCst),
    )
}

#[tokio::test]
async fn a_tool_listing_walks_every_page_a_server_names() {
    let (listed, pages) = list_paging(Some(3), 1).await;

    assert_eq!(listed, Ok(3));
    assert_eq!(pages, 3);
}

#[tokio::test]
async fn a_tool_listing_that_names_a_next_page_forever_fails_at_the_page_bound() {
    let (listed, pages) = list_paging(None, 1).await;

    assert!(listed.is_err());
    assert_eq!(pages, MAX_LISTING_PAGES);
}

#[tokio::test]
async fn a_tool_listing_past_the_bytes_of_one_message_fails() {
    let (listed, pages) = list_paging(None, MAX_LISTING_BYTES / 4).await;

    let error = listed.expect_err("past the byte bound");
    assert!(error.contains("bytes"), "{error}");
    assert_eq!(pages, 4);
}

#[tokio::test]
async fn a_listing_one_byte_past_the_byte_bound_fails() {
    // A text serializes to its letters and two quotes.
    let first = "x".repeat(MAX_LISTING_BYTES / 2 - 2);
    let second = "x".repeat(MAX_LISTING_BYTES - MAX_LISTING_BYTES / 2 - 1);
    let listed = walk_pages(|cursor| {
        let (item, next) = match cursor {
            None => (first.clone(), Some("page-2".to_string())),
            Some(_) => (second.clone(), None),
        };
        async move { Ok::<_, ServiceError>((vec![item], next)) }
    })
    .await;

    let error = listed
        .map(|items| items.len())
        .expect_err("one byte past the byte bound");
    assert!(error.contains("bytes"), "{error}");
}

#[tokio::test]
async fn a_listing_counts_its_bytes_once_it_names_a_second_page() {
    let item = "x".repeat(MAX_LISTING_BYTES);
    let one_page = walk_pages(|_| {
        let item = item.clone();
        async move { Ok::<_, ServiceError>((vec![item], None)) }
    })
    .await;
    assert_eq!(one_page.map(|items| items.len()), Ok(1));

    let two_pages = walk_pages(|cursor| {
        let item = item.clone();
        async move {
            let next = cursor.is_none().then(|| "page-2".to_string());
            Ok::<_, ServiceError>((vec![item], next))
        }
    })
    .await;
    let error = two_pages.expect_err("a first page past the byte bound with a page behind it");
    assert!(error.contains("bytes"), "{error}");
}

#[tokio::test]
async fn a_listing_whose_items_fill_the_byte_bound_is_taken() {
    // A text serializes to its letters and two quotes.
    let first = "x".repeat(MAX_LISTING_BYTES / 2 - 2);
    let second = "x".repeat(MAX_LISTING_BYTES - MAX_LISTING_BYTES / 2 - 2);
    let listed = walk_pages(|cursor| {
        let (item, next) = match cursor {
            None => (first.clone(), Some("page-2".to_string())),
            Some(_) => (second.clone(), None),
        };
        async move { Ok::<_, ServiceError>((vec![item], next)) }
    })
    .await;

    assert_eq!(listed.map(|items| items.len()), Ok(2));
}

#[tokio::test]
async fn a_listing_fails_on_an_item_that_cannot_be_serialized() {
    struct Unserializable;
    impl serde::Serialize for Unserializable {
        fn serialize<S: serde::Serializer>(&self, _: S) -> Result<S::Ok, S::Error> {
            Err(serde::ser::Error::custom("no serialized form"))
        }
    }

    let listed = walk_pages(|cursor| async move {
        let next = cursor.is_none().then(|| "page-2".to_string());
        Ok::<_, ServiceError>((vec![Unserializable], next))
    })
    .await;

    let error = listed
        .map(|items| items.len())
        .expect_err("an item with no serialized form");
    assert!(error.contains("bytes"), "{error}");
}

#[tokio::test]
async fn a_refresh_whose_tool_listing_never_ends_gives_way_to_the_next() {
    use rmcp::{
        model::{ListToolsResult, PaginatedRequestParams, ServerCapabilities, ServerConfig},
        service::RequestContext,
        RoleServer, ServerHandler, ServiceExt,
    };

    struct Silent;
    impl ServerHandler for Silent {
        fn get_info(&self) -> ServerConfig {
            ServerConfig::new(ServerCapabilities::builder().enable_tools().build())
        }

        async fn list_tools(
            &self,
            _request: Option<PaginatedRequestParams>,
            _context: RequestContext<RoleServer>,
        ) -> Result<ListToolsResult, rmcp::ErrorData> {
            std::future::pending().await
        }
    }

    let mut orchestrator = McpOrchestrator::new(McpConfig::default()).await.unwrap();
    orchestrator.reconnect_attempt_bound = Duration::from_millis(100);
    let (refresh, requests) = mpsc::channel(4);
    orchestrator.spawn_refresh_handler(requests);
    let connect = |name: &str| {
        let handler = Arc::new(SmgClientHandler::new(
            name,
            Arc::clone(&orchestrator.approval_manager),
        ));
        let (server_io, client_io) = tokio::io::duplex(4096);
        (handler, server_io, client_io)
    };
    let (silent_handler, server_io, client_io) = connect("silent");
    let (silent_server, silent_client) = tokio::join!(
        Silent.serve(server_io),
        (*silent_handler).clone().serve(client_io)
    );
    let (fresh_handler, server_io, client_io) = connect("fresh");
    let fresh = Paging {
        pages: Arc::new(AtomicUsize::new(0)),
        last: Some(1),
        description_len: 1,
    };
    let (fresh_server, fresh_client) = tokio::join!(
        fresh.serve(server_io),
        (*fresh_handler).clone().serve(client_io)
    );
    let _servers = (silent_server.unwrap(), fresh_server.unwrap());
    for (name, handler, client) in [
        ("silent", silent_handler, silent_client.unwrap()),
        ("fresh", fresh_handler, fresh_client.unwrap()),
    ] {
        orchestrator.static_servers.insert(
            name.to_string(),
            ServerEntry {
                client: Arc::new(client),
                handler,
                config: sse_server(name, "http://configured.example/mcp"),
                list_error: None,
            },
        );
    }

    for name in ["silent", "fresh"] {
        let request = RefreshRequest {
            server_key: name.to_string(),
        };
        refresh.send(request).await.unwrap();
    }
    let refreshed = timeout(Duration::from_secs(10), async {
        while orchestrator
            .tool_inventory
            .get_entry("fresh", "tool_0")
            .is_none()
        {
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    })
    .await;

    assert!(refreshed.is_ok(), "the refresh behind never ran");
}

struct CapturedEvent {
    level: tracing::Level,
    target: &'static str,
    message: String,
}

#[derive(Clone, Default)]
struct LogCapture(Arc<parking_lot::Mutex<Vec<CapturedEvent>>>);

struct LogCaptureGuard {
    _default: tracing::subscriber::DefaultGuard,
    // A second live dispatcher prevents tracing's single-dispatcher callsite cache from disabling
    // events when parallel unsubscribed tests reach the same callsite first.
    _second: tracing::Dispatch,
}

impl LogCapture {
    fn install(&self) -> LogCaptureGuard {
        use tracing::subscriber::NoSubscriber;

        let second = tracing::Dispatch::new(NoSubscriber::default());
        let default = tracing::subscriber::set_default(self.clone());
        LogCaptureGuard {
            _default: default,
            _second: second,
        }
    }

    fn warnings(&self) -> Vec<String> {
        self.0
            .lock()
            .iter()
            .filter(|event| event.level == tracing::Level::WARN)
            .map(|event| event.message.clone())
            .collect()
    }

    fn smg_mcp_events(&self) -> Vec<(tracing::Level, String)> {
        self.0
            .lock()
            .iter()
            .filter(|event| {
                matches!(event.level, tracing::Level::INFO | tracing::Level::WARN)
                    && event.target.starts_with("smg_mcp")
            })
            .map(|event| (event.level, event.message.clone()))
            .collect()
    }

    fn clear(&self) {
        self.0.lock().clear();
    }
}

impl tracing::Subscriber for LogCapture {
    fn enabled(&self, _: &tracing::Metadata<'_>) -> bool {
        true
    }

    fn new_span(&self, _: &tracing::span::Attributes<'_>) -> tracing::span::Id {
        tracing::span::Id::from_u64(1)
    }

    fn record(&self, _: &tracing::span::Id, _: &tracing::span::Record<'_>) {}

    fn record_follows_from(&self, _: &tracing::span::Id, _: &tracing::span::Id) {}

    fn event(&self, event: &tracing::Event<'_>) {
        struct Message<'a>(&'a mut String);

        impl tracing::field::Visit for Message<'_> {
            fn record_debug(&mut self, field: &tracing::field::Field, value: &dyn std::fmt::Debug) {
                if field.name() == "message" {
                    *self.0 = format!("{value:?}");
                }
            }
        }

        let mut message = String::new();
        event.record(&mut Message(&mut message));
        self.0.lock().push(CapturedEvent {
            level: *event.metadata().level(),
            target: event.metadata().target(),
            message,
        });
    }

    fn enter(&self, _: &tracing::span::Id) {}

    fn exit(&self, _: &tracing::span::Id) {}
}

#[tokio::test]
async fn a_listing_that_does_not_end_in_time_gives_way_with_a_warning() {
    let logs = LogCapture::default();
    let _guard = logs.install();

    let listed = listed_within(
        Duration::from_millis(1),
        std::future::pending::<Option<Vec<(String, Prompt)>>>(),
        "slow",
        "prompts",
    )
    .await;

    assert!(listed.is_none());
    assert_eq!(
        logs.warnings(),
        ["Listing prompts from 'slow' did not end in time"]
    );
}

#[derive(Clone, Copy)]
enum ListToolsOutcome {
    Empty,
    Error(&'static str),
    Stall,
    StallOnce,
    DropConnection,
    HttpStatus(u16),
}

struct DynamicListServer {
    url: String,
    deletes: Arc<AtomicUsize>,
    stop: Arc<AtomicBool>,
    addr: std::net::SocketAddr,
}

impl DynamicListServer {
    fn start(outcome: ListToolsOutcome) -> Self {
        use std::{net::TcpListener, thread};

        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let deletes = Arc::new(AtomicUsize::new(0));
        let list_calls = Arc::new(AtomicUsize::new(0));
        let stop = Arc::new(AtomicBool::new(false));
        let (counted, calls, stopped) = (
            Arc::clone(&deletes),
            Arc::clone(&list_calls),
            Arc::clone(&stop),
        );
        thread::spawn(move || {
            for socket in listener.incoming() {
                let Ok(socket) = socket else { break };
                if stopped.load(Ordering::Acquire) {
                    break;
                }
                let counted = Arc::clone(&counted);
                let calls = Arc::clone(&calls);
                let stopped = Arc::clone(&stopped);
                thread::spawn(move || Self::answer(socket, &counted, &calls, &stopped, outcome));
            }
        });
        Self {
            url: format!("http://{addr}/mcp"),
            deletes,
            stop,
            addr,
        }
    }

    fn hold_until_closed(socket: &mut std::net::TcpStream, stop: &AtomicBool) {
        use std::io::{ErrorKind, Read};

        let _ = socket.set_read_timeout(Some(Duration::from_millis(50)));
        let mut buf = [0u8; 64];
        while !stop.load(Ordering::Acquire) {
            match socket.read(&mut buf) {
                Ok(0) => break,
                Ok(_) => {}
                Err(err) if matches!(err.kind(), ErrorKind::WouldBlock | ErrorKind::TimedOut) => {}
                Err(_) => break,
            }
        }
    }

    fn answer(
        mut socket: std::net::TcpStream,
        deletes: &AtomicUsize,
        list_calls: &AtomicUsize,
        stop: &AtomicBool,
        outcome: ListToolsOutcome,
    ) {
        use std::io::Write;

        let Some((head, body)) = read_http_request(&mut socket) else {
            return;
        };
        if head.starts_with("delete ") {
            deletes.fetch_add(1, Ordering::AcqRel);
            let _ = socket
                .write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 0\r\nConnection: close\r\n\r\n");
            return;
        }
        if !head.starts_with("post ") {
            let _ = socket.write_all(
                b"HTTP/1.1 405 Method Not Allowed\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
            );
            return;
        }
        let request: Value = serde_json::from_slice(&body).unwrap_or_default();
        if request.get("id").is_none() {
            let _ = socket.write_all(
                b"HTTP/1.1 202 Accepted\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
            );
            return;
        }
        let method = request["method"].as_str().unwrap_or_default();
        let (extra_header, payload) = match method {
            "initialize" => (
                "Mcp-Session-Id: dyn-session\r\n",
                serde_json::json!({
                    "jsonrpc": "2.0",
                    "id": request["id"],
                    "result": {
                        "protocolVersion": request["params"]["protocolVersion"],
                        "capabilities": { "tools": {} },
                        "serverInfo": { "name": "dyn-list", "version": "0" },
                    },
                }),
            ),
            "tools/list" => match outcome {
                ListToolsOutcome::Empty => (
                    "",
                    serde_json::json!({
                        "jsonrpc": "2.0",
                        "id": request["id"],
                        "result": { "tools": [] },
                    }),
                ),
                ListToolsOutcome::Error(message) => (
                    "",
                    serde_json::json!({
                        "jsonrpc": "2.0",
                        "id": request["id"],
                        "error": { "code": -32603, "message": message },
                    }),
                ),
                ListToolsOutcome::Stall => {
                    Self::hold_until_closed(&mut socket, stop);
                    return;
                }
                ListToolsOutcome::StallOnce => {
                    if list_calls.fetch_add(1, Ordering::AcqRel) == 0 {
                        Self::hold_until_closed(&mut socket, stop);
                        return;
                    }
                    (
                        "",
                        serde_json::json!({
                            "jsonrpc": "2.0",
                            "id": request["id"],
                            "result": {
                                "tools": [{
                                    "name": "lookup",
                                    "description": "Dynamic lookup tool",
                                    "inputSchema": { "type": "object" },
                                }],
                            },
                        }),
                    )
                }
                ListToolsOutcome::DropConnection => return,
                ListToolsOutcome::HttpStatus(status) => {
                    let answer = format!(
                        "HTTP/1.1 {status} Service Unavailable\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
                    );
                    let _ = socket.write_all(answer.as_bytes());
                    return;
                }
            },
            _ => (
                "",
                serde_json::json!({
                    "jsonrpc": "2.0",
                    "id": request["id"],
                    "result": {},
                }),
            ),
        };
        let body = payload.to_string();
        let answer = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n{extra_header}Content-Length: {}\r\nConnection: close\r\n\r\n{body}",
            body.len()
        );
        let _ = socket.write_all(answer.as_bytes());
    }
}

impl Drop for DynamicListServer {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Release);
        let _ = std::net::TcpStream::connect(self.addr);
    }
}

#[tokio::test]
async fn request_context_add_dynamic_server_propagates_list_tools_error_and_does_not_register() {
    let server = DynamicListServer::start(ListToolsOutcome::Error("catalog unavailable"));
    let orchestrator = McpOrchestrator::new_test();
    orchestrator
        .tool_inventory
        .insert_entry(ToolEntry::from_server_tool(
            "static",
            create_test_tool("base_tool"),
        ));

    let ctx = orchestrator.create_request_context(
        "req-add-dyn-fail",
        TenantContext::new("tenant-1"),
        ApprovalMode::PolicyOnly,
    );

    let err = ctx
        .add_dynamic_server(&streamable("dyn-failing", &server.url))
        .await
        .expect_err("failed tools/list must propagate an error");
    assert!(
        matches!(
            &err,
            McpError::ConnectionFailed(message)
                if message.contains("dyn-failing") && message.contains("catalog unavailable")
        ),
        "unexpected error: {err:?}"
    );
    assert!(ctx.dynamic_server_keys().is_empty());
    let listed: Vec<String> = ctx
        .list_tools()
        .into_iter()
        .map(|entry| entry.tool_name().to_string())
        .collect();
    assert_eq!(listed, vec!["base_tool".to_string()]);
    assert_eq!(server.deletes.load(Ordering::Acquire), 1);
}

#[tokio::test]
async fn request_context_add_dynamic_server_allows_empty_tool_list() {
    let server = DynamicListServer::start(ListToolsOutcome::Empty);
    let orchestrator = McpOrchestrator::new_test();
    orchestrator
        .tool_inventory
        .insert_entry(ToolEntry::from_server_tool(
            "static",
            create_test_tool("base_tool"),
        ));

    let ctx = orchestrator.create_request_context(
        "req-add-dyn-empty",
        TenantContext::new("tenant-1"),
        ApprovalMode::PolicyOnly,
    );

    ctx.add_dynamic_server(&streamable("dyn-empty", &server.url))
        .await
        .expect("empty tools/list must succeed");
    assert_eq!(ctx.dynamic_server_keys(), vec!["dyn-empty".to_string()]);
    let listed: Vec<String> = ctx
        .list_tools()
        .into_iter()
        .map(|entry| entry.tool_name().to_string())
        .collect();
    assert_eq!(listed, vec!["base_tool".to_string()]);
    assert_eq!(server.deletes.load(Ordering::Acquire), 0);
}

#[tokio::test]
async fn request_context_add_dynamic_server_replaces_stale_tools_when_reregistered_empty() {
    let with_tools = LateServer::start(Duration::ZERO, Duration::ZERO, 0);
    let empty_server = DynamicListServer::start(ListToolsOutcome::Empty);
    let orchestrator = McpOrchestrator::new_test();
    orchestrator
        .tool_inventory
        .insert_entry(ToolEntry::from_server_tool(
            "static",
            create_test_tool("base_tool"),
        ));

    let ctx = orchestrator.create_request_context(
        "req-rereg-empty",
        TenantContext::new("tenant-1"),
        ApprovalMode::PolicyOnly,
    );
    ctx.add_dynamic_server(&streamable("dyn-rereg", &with_tools.url))
        .await
        .expect("initial registration succeeds");
    ctx.add_dynamic_server(&streamable("dyn-other", &with_tools.url))
        .await
        .expect("other server registration succeeds");

    ctx.add_dynamic_server(&streamable("dyn-rereg", &empty_server.url))
        .await
        .expect("re-registration with empty tools succeeds");

    let mut listed: Vec<(String, String)> = ctx
        .list_tools()
        .into_iter()
        .map(|entry| {
            (
                entry.server_key().to_string(),
                entry.tool_name().to_string(),
            )
        })
        .collect();
    listed.sort();
    assert_eq!(
        listed,
        vec![
            ("dyn-other".to_string(), "lookup".to_string()),
            ("static".to_string(), "base_tool".to_string()),
        ]
    );
    let mut keys = ctx.dynamic_server_keys();
    keys.sort();
    assert_eq!(keys, vec!["dyn-other".to_string(), "dyn-rereg".to_string()]);
}

#[tokio::test]
async fn request_context_add_dynamic_server_preserves_existing_tools_and_client_when_reregistration_fails(
) {
    let with_tools = LateServer::start(Duration::ZERO, Duration::ZERO, 0);
    let failing = DynamicListServer::start(ListToolsOutcome::Error("catalog unavailable"));
    let orchestrator = McpOrchestrator::new_test();

    let ctx = orchestrator.create_request_context(
        "req-rereg-fail",
        TenantContext::new("tenant-1"),
        ApprovalMode::PolicyOnly,
    );
    ctx.add_dynamic_server(&streamable("dyn-rereg", &with_tools.url))
        .await
        .expect("initial registration succeeds");
    let before_client = Arc::clone(ctx.dynamic_clients.read().get("dyn-rereg").unwrap());

    let err = ctx
        .add_dynamic_server(&streamable("dyn-rereg", &failing.url))
        .await
        .expect_err("failed re-registration must propagate an error");
    assert!(
        matches!(
            &err,
            McpError::ConnectionFailed(message)
                if message.contains("dyn-rereg") && message.contains("catalog unavailable")
        ),
        "unexpected error: {err:?}"
    );
    let after_client = Arc::clone(ctx.dynamic_clients.read().get("dyn-rereg").unwrap());
    assert!(Arc::ptr_eq(&before_client, &after_client));
    let listed: Vec<(String, String)> = ctx
        .list_tools()
        .into_iter()
        .map(|entry| {
            (
                entry.server_key().to_string(),
                entry.tool_name().to_string(),
            )
        })
        .collect();
    assert_eq!(
        listed,
        vec![("dyn-rereg".to_string(), "lookup".to_string())]
    );
    assert_eq!(failing.deletes.load(Ordering::Acquire), 1);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn request_context_add_dynamic_server_holds_tools_lock_across_client_insert() {
    let server = LateServer::start(Duration::ZERO, Duration::ZERO, 0);
    let orchestrator = McpOrchestrator::new_test();
    let ctx = orchestrator.create_request_context(
        "req-lock-order",
        TenantContext::new("tenant-1"),
        ApprovalMode::PolicyOnly,
    );
    let config = streamable("dyn-lock", &server.url);

    let handle = tokio::runtime::Handle::current();
    let (writer_queued, held_across_client_lock, result) = std::thread::scope(|scope| {
        let clients_guard = ctx.dynamic_clients.read();
        let waiter = scope.spawn(|| handle.block_on(ctx.add_dynamic_server(&config)));
        let deadline = Instant::now() + Duration::from_secs(5);
        let mut writer_queued = false;
        while Instant::now() < deadline && !waiter.is_finished() {
            if ctx.dynamic_clients.try_read().is_none() {
                writer_queued = true;
                break;
            }
            std::thread::yield_now();
        }
        let held_across_client_lock = writer_queued && ctx.dynamic_tools.try_read().is_none();
        drop(clients_guard);
        (
            writer_queued,
            held_across_client_lock,
            waiter.join().unwrap(),
        )
    });
    result.expect("adding dynamic server succeeds");
    assert!(writer_queued, "timed out waiting for dynamic_clients write");
    assert!(
        held_across_client_lock,
        "dynamic_tools lock was released before dynamic_clients was updated"
    );
    assert_eq!(ctx.dynamic_server_keys(), vec!["dyn-lock".to_string()]);
}

#[tokio::test]
async fn connect_dynamic_server_times_out_when_tool_listing_stalls() {
    let server = DynamicListServer::start(ListToolsOutcome::StallOnce);
    let mut orchestrator = McpOrchestrator::new_test();
    orchestrator.reconnect_attempt_bound = Duration::from_millis(100);

    let first = timeout(
        Duration::from_secs(5),
        orchestrator.connect_dynamic_server(streamable("dyn-stalled", &server.url)),
    )
    .await
    .expect("stalled tools/list must time out at listing bound")
    .expect("stalled listing returns ConnectedServer with list_error");
    assert_eq!(
        first.list_error.as_deref(),
        Some("the tool listing did not end in time")
    );
    assert!(!orchestrator.connection_pool.is_listed(&first.pool_key));
    assert_eq!(
        orchestrator
            .pooled_tools(&first.pool_key)
            .expect("pooled entry exists after timeout")
            .len(),
        0
    );
    assert!(orchestrator
        .list_tools_for_servers(std::slice::from_ref(&first.server_key))
        .is_empty());

    orchestrator.reconnect_attempt_bound = Duration::from_secs(5);
    let second = timeout(
        Duration::from_secs(5),
        orchestrator.connect_dynamic_server(streamable("dyn-stalled", &server.url)),
    )
    .await
    .expect("subsequent connect retries listing")
    .expect("second listing succeeds");
    assert_eq!(second.list_error, None);
    assert!(orchestrator.connection_pool.is_listed(&second.pool_key));
    let pooled = orchestrator
        .pooled_tools(&second.pool_key)
        .expect("pooled entry exists after retry");
    assert_eq!(pooled.len(), 1);
    assert_eq!(pooled[0].tool_name(), "lookup");
    assert_eq!(pooled[0].category, ToolCategory::Dynamic);
    let listed = orchestrator.list_tools_for_servers(std::slice::from_ref(&second.server_key));
    assert_eq!(listed.len(), 1);
    assert_eq!(listed[0].tool_name(), "lookup");
    assert_eq!(listed[0].category, ToolCategory::Dynamic);
}

#[tokio::test]
async fn connect_dynamic_server_listing_logs_use_sanitized_label_across_outcomes() {
    let logs = LogCapture::default();
    let _guard = logs.install();

    let cases = [
        (ListToolsOutcome::Stall, tracing::Level::WARN),
        (ListToolsOutcome::Empty, tracing::Level::INFO),
        (
            ListToolsOutcome::Error("catalog unavailable"),
            tracing::Level::WARN,
        ),
        (ListToolsOutcome::DropConnection, tracing::Level::WARN),
        (ListToolsOutcome::HttpStatus(503), tracing::Level::WARN),
    ];

    for (outcome, expected_level) in cases {
        let server = DynamicListServer::start(outcome);
        let secret_url = format!("http://user:s3cr3t@{}/mcp?api_key=tok123", server.addr);

        for (name, expected_label) in [
            ("dyn-secret", "dyn-secret"),
            (secret_url.as_str(), "unnamed"),
            ("mF_9.B5f-4.1JqM", "unnamed"),
        ] {
            let mut orchestrator = McpOrchestrator::new_test();
            orchestrator.reconnect_attempt_bound = match outcome {
                ListToolsOutcome::Stall => Duration::from_millis(100),
                _ => Duration::from_secs(5),
            };
            logs.clear();

            let connected = timeout(
                Duration::from_secs(5),
                orchestrator.connect_dynamic_server(streamable(name, &secret_url)),
            )
            .await
            .expect("dynamic tools/list must complete within timeout")
            .expect("connect_dynamic_server returns ConnectedServer");
            assert_eq!(connected.server_key, secret_url);

            let logged = logs.smg_mcp_events();
            assert_eq!(logged.len(), 1, "unexpected logs: {logged:?}");
            assert_eq!(logged[0].0, expected_level);
            match outcome {
                ListToolsOutcome::Stall => {
                    assert_eq!(
                        connected.list_error.as_deref(),
                        Some("the tool listing did not end in time")
                    );
                    assert_eq!(
                        logged[0].1,
                        format!("Listing tools from '{expected_label}' did not end in time")
                    );
                }
                ListToolsOutcome::Empty => {
                    assert_eq!(connected.list_error, None);
                    assert_eq!(
                        logged[0].1,
                        format!("Discovered 0 tools from '{expected_label}'")
                    );
                }
                ListToolsOutcome::Error(message) => {
                    let list_err = connected.list_error.as_deref().unwrap_or_default();
                    assert!(list_err.contains(message), "unexpected error: {list_err}");
                    assert!(
                        logged[0].1.starts_with(&format!(
                            "Failed to list tools from '{expected_label}': "
                        )),
                        "unexpected warning: {}",
                        logged[0].1
                    );
                }
                ListToolsOutcome::DropConnection => {
                    let list_err = connected.list_error.as_deref().unwrap_or_default();
                    assert!(!list_err.is_empty(), "dropped connection must fail listing");
                    assert!(
                        !list_err.contains("s3cr3t")
                            && !list_err.contains("tok123")
                            && !list_err.contains("api_key"),
                        "list_error leaked URL secrets: {list_err}"
                    );
                    assert!(
                        logged[0].1.starts_with(&format!(
                            "Failed to list tools from '{expected_label}': "
                        )),
                        "unexpected warning: {}",
                        logged[0].1
                    );
                }
                ListToolsOutcome::HttpStatus(status) => {
                    let list_err = connected.list_error.as_deref().unwrap_or_default();
                    let status_text = status.to_string();
                    assert!(
                        list_err.contains(&status_text),
                        "list_error dropped HTTP status {status}: {list_err}"
                    );
                    assert!(
                        !list_err.contains("s3cr3t")
                            && !list_err.contains("tok123")
                            && !list_err.contains("api_key"),
                        "list_error leaked URL secrets: {list_err}"
                    );
                    assert!(
                        logged[0].1.starts_with(&format!(
                            "Failed to list tools from '{expected_label}': "
                        )) && logged[0].1.contains(&status_text),
                        "unexpected warning: {}",
                        logged[0].1
                    );
                }
                ListToolsOutcome::StallOnce => panic!("unexpected outcome"),
            }
            assert!(
                !logged[0].1.contains("s3cr3t")
                    && !logged[0].1.contains("tok123")
                    && !logged[0].1.contains("api_key"),
                "log leaked URL secrets: {}",
                logged[0].1
            );
        }
    }
}

#[tokio::test]
async fn listing_error_message_redacts_reqwest_status_url() {
    use std::any::TypeId;

    use rmcp::transport::DynamicTransportError;

    let server = DynamicListServer::start(ListToolsOutcome::HttpStatus(503));
    let secret_url = format!("http://user:s3cr3t@{}/mcp?api_key=tok123", server.addr);
    let err = build_http_client(None, None, &HashMap::new())
        .expect("HTTP client builds")
        .post(&secret_url)
        .json(&serde_json::json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/list",
        }))
        .send()
        .await
        .expect("503 response arrives")
        .error_for_status()
        .expect_err("503 is an HTTP status error");
    let raw = err.to_string();
    assert!(
        raw.contains("api_key=tok123"),
        "expected reqwest Display to include query string: {raw}"
    );
    let service_err = ServiceError::TransportSend(DynamicTransportError::from_parts(
        "streamable",
        TypeId::of::<()>(),
        Box::new(StreamableHttpError::Client(err)),
    ));
    let redacted = listing_error_message(&service_err);
    assert_eq!(
        redacted,
        "Transport send error: HTTP status 503 Service Unavailable"
    );
}

#[tokio::test]
async fn request_context_add_dynamic_server_times_out_when_tool_listing_stalls() {
    let with_tools = LateServer::start(Duration::ZERO, Duration::ZERO, 0);
    let stalled = DynamicListServer::start(ListToolsOutcome::Stall);
    let mut orchestrator = McpOrchestrator::new_test();
    orchestrator.reconnect_attempt_bound = Duration::from_millis(300);
    orchestrator
        .tool_inventory
        .insert_entry(ToolEntry::from_server_tool(
            "static",
            create_test_tool("base_tool"),
        ));

    let ctx = orchestrator.create_request_context(
        "req-add-dyn-timeout",
        TenantContext::new("tenant-1"),
        ApprovalMode::PolicyOnly,
    );

    let err = timeout(
        Duration::from_secs(5),
        ctx.add_dynamic_server(&streamable("dyn-stalled", &stalled.url)),
    )
    .await
    .expect("stalled tools/list must time out at listing bound")
    .expect_err("stalled tools/list must propagate an error");
    assert!(
        matches!(
            &err,
            McpError::ConnectionFailed(message)
                if message.contains("dyn-stalled")
                    && message.contains("the tool listing did not end in time")
        ),
        "unexpected error: {err:?}"
    );
    assert!(ctx.dynamic_server_keys().is_empty());
    let listed: Vec<String> = ctx
        .list_tools()
        .into_iter()
        .map(|entry| entry.tool_name().to_string())
        .collect();
    assert_eq!(listed, vec!["base_tool".to_string()]);
    assert_eq!(stalled.deletes.load(Ordering::Acquire), 1);

    ctx.add_dynamic_server(&streamable("dyn-existing", &with_tools.url))
        .await
        .expect("initial registration succeeds");
    let before_client = Arc::clone(ctx.dynamic_clients.read().get("dyn-existing").unwrap());
    let existing_tool = ctx
        .list_tools()
        .into_iter()
        .find(|entry| entry.server_key() == "dyn-existing")
        .expect("registered dynamic tool present");
    assert_eq!(existing_tool.category, ToolCategory::Dynamic);

    let rereg_err = timeout(
        Duration::from_secs(5),
        ctx.add_dynamic_server(&streamable("dyn-existing", &stalled.url)),
    )
    .await
    .expect("stalled re-registration must time out at listing bound")
    .expect_err("stalled re-registration must propagate an error");
    assert!(
        matches!(
            &rereg_err,
            McpError::ConnectionFailed(message)
                if message.contains("dyn-existing")
                    && message.contains("the tool listing did not end in time")
        ),
        "unexpected error: {rereg_err:?}"
    );
    let after_client = Arc::clone(ctx.dynamic_clients.read().get("dyn-existing").unwrap());
    assert!(Arc::ptr_eq(&before_client, &after_client));
    assert!(ctx
        .list_tools()
        .iter()
        .any(|entry| entry.server_key() == "dyn-existing" && entry.tool_name() == "lookup"));
    assert_eq!(stalled.deletes.load(Ordering::Acquire), 2);
}

#[tokio::test]
async fn tools_within_times_out_at_bound_and_tags_category() {
    use rmcp::{
        model::{ListToolsResult, PaginatedRequestParams, ServerCapabilities, ServerConfig},
        service::RequestContext,
        RoleServer, ServerHandler, ServiceExt,
    };

    struct Silent;
    impl ServerHandler for Silent {
        fn get_info(&self) -> ServerConfig {
            ServerConfig::new(ServerCapabilities::builder().enable_tools().build())
        }

        async fn list_tools(
            &self,
            _request: Option<PaginatedRequestParams>,
            _context: RequestContext<RoleServer>,
        ) -> Result<ListToolsResult, rmcp::ErrorData> {
            std::future::pending().await
        }
    }

    let (server_io, client_io) = tokio::io::duplex(4096);
    let (silent_server, silent_client) = tokio::join!(Silent.serve(server_io), ().serve(client_io));
    let (_silent_server, silent_client) = (silent_server.unwrap(), silent_client.unwrap());

    let logs = LogCapture::default();
    let _guard = logs.install();
    let bound = Duration::from_millis(20);
    let err = timeout(
        Duration::from_secs(5),
        tools_within(
            bound,
            &silent_client,
            "http://user:secret@slow.example/mcp?k=1",
            "slow-dyn",
            ToolCategory::Dynamic,
        ),
    )
    .await
    .expect("tools_within must end at its bound")
    .expect_err("stalled tools/list must time out");
    assert_eq!(err, "the tool listing did not end in time");
    assert_eq!(
        logs.warnings(),
        ["Listing tools from 'slow-dyn' did not end in time"]
    );

    let pages = Arc::new(AtomicUsize::new(0));
    let paging = Paging {
        pages: Arc::clone(&pages),
        last: Some(1),
        description_len: 1,
    };
    let (server_io, client_io) = tokio::io::duplex(4096);
    let (fast_server, fast_client) = tokio::join!(paging.serve(server_io), ().serve(client_io));
    let (_fast_server, fast_client) = (fast_server.unwrap(), fast_client.unwrap());
    for category in [ToolCategory::Static, ToolCategory::Dynamic] {
        pages.store(0, Ordering::SeqCst);
        let entries = tools_within(
            Duration::from_secs(5),
            &fast_client,
            "http://fast.example/mcp",
            "fast",
            category,
        )
        .await
        .expect("fast tools/list succeeds");
        assert_eq!(entries.len(), 1);
        assert_eq!(entries[0].server_key(), "http://fast.example/mcp");
        assert_eq!(entries[0].category, category);
    }
}

#[tokio::test]
async fn configured_static_servers_track_unconnected_and_retrying_labels() {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind loopback listener");
    let port = listener.local_addr().expect("listener addr").port();
    let unreachable = |name: &str| McpServerConfig {
        name: name.to_string(),
        transport: McpTransport::Streamable {
            url: format!("http://127.0.0.1:{port}/mcp"),
            token: None,
            headers: HashMap::new(),
        },
        proxy: None,
        required: false,
        tools: None,
        builtin_type: None,
        builtin_tool_name: None,
        internal: false,
    };
    let accept = async {
        while let Ok((stream, _)) = listener.accept().await {
            drop(stream);
        }
        std::future::pending().await
    };
    let config = McpConfig {
        servers: vec![unreachable("from-config")],
        ..Default::default()
    };
    let orchestrator = tokio::select! {
        res = McpOrchestrator::new(config) => res,
        res = accept => res,
    }
    .expect("optional failure initializes orchestrator");

    assert!(!orchestrator.has_static_server("from-config"));
    assert!(orchestrator.has_configured_static_server("from-config"));
    assert!(!orchestrator.has_configured_static_server("unknown"));

    orchestrator.note_configured_static_servers(["queued".to_string()]);
    assert!(!orchestrator.has_static_server("queued"));
    assert!(orchestrator.has_configured_static_server("queued"));

    let retry_listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind retry listener");
    let retry_port = retry_listener.local_addr().expect("retry addr").port();
    let retry_cfg = McpServerConfig {
        name: "retrying".to_string(),
        transport: McpTransport::Streamable {
            url: format!("http://127.0.0.1:{retry_port}/mcp"),
            token: None,
            headers: HashMap::new(),
        },
        proxy: None,
        required: false,
        tools: None,
        builtin_type: None,
        builtin_tool_name: None,
        internal: false,
    };
    let retry_accept = async {
        while let Ok((stream, _)) = retry_listener.accept().await {
            drop(stream);
        }
        std::future::pending().await
    };
    let res = tokio::select! {
        res = orchestrator.connect_static_server(&retry_cfg) => res,
        res = retry_accept => res,
    };
    assert!(res.is_err());
    assert!(!orchestrator.has_static_server("retrying"));
    assert!(orchestrator.has_configured_static_server("retrying"));
}

#[tokio::test]
async fn connect_static_server_listing_failure_sanitizes_url_shaped_name() {
    let server = DynamicListServer::start(ListToolsOutcome::Error("catalog unavailable"));
    let secret_name = format!("http://user:s3cr3t@{}/mcp?api_key=tok123", server.addr);
    let logs = LogCapture::default();
    let _guard = logs.install();

    for (name, expected_label) in [
        (secret_name.as_str(), "unnamed"),
        ("user:s3cr3t@docs.internal", "unnamed"),
        (
            "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiJ1c2VyIn0.s3cr3t-sig_0123456789abcdef",
            "unnamed",
        ),
        ("docs.internal", "docs.internal"),
        ("context7.com", "context7.com"),
        ("1mcp", "1mcp"),
    ] {
        let orchestrator = McpOrchestrator::new_test();
        logs.clear();

        orchestrator
            .connect_static_server(&streamable(name, &server.url))
            .await
            .expect("static server connects even when tool listing fails");

        assert!(orchestrator.has_static_server(name));
        let warnings: Vec<_> = logs
            .smg_mcp_events()
            .into_iter()
            .filter_map(|(level, message)| (level == tracing::Level::WARN).then_some(message))
            .collect();
        assert_eq!(warnings.len(), 1, "unexpected warnings: {warnings:?}");
        assert!(
            warnings[0].starts_with(&format!("Failed to list tools from '{expected_label}': ")),
            "unexpected warning: {}",
            warnings[0]
        );
        assert!(
            !warnings[0].contains("s3cr3t")
                && !warnings[0].contains("tok123")
                && !warnings[0].contains("api_key"),
            "warning leaked credential: {}",
            warnings[0]
        );
    }
}

#[test]
fn io_failure_reads_uncategorized_io_as_missing_host_only_without_os_code() {
    let socket = std::io::Error::from_raw_os_error(9999);
    assert_eq!(socket.kind().to_string(), "uncategorized error");
    assert!(socket.raw_os_error().is_some());

    let resolver = std::io::Error::new(socket.kind(), "failed to lookup address information");
    assert_eq!(resolver.kind().to_string(), "uncategorized error");
    assert!(resolver.raw_os_error().is_none());

    assert_eq!(io_failure(&resolver), "the host was not found");
    assert_eq!(io_failure(&socket), "no answer: uncategorized error");
}

struct RestartableServer {
    url: String,
    addr: std::net::SocketAddr,
    stop: Arc<AtomicBool>,
    accept_thread: Option<std::thread::JoinHandle<()>>,
}

impl RestartableServer {
    fn start(session_id: &'static str) -> Self {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("bind loopback listener");
        Self::serve(listener, session_id)
    }

    fn start_on(addr: std::net::SocketAddr, session_id: &'static str) -> Self {
        let listener = std::net::TcpListener::bind(addr).expect("rebind loopback address");
        Self::serve(listener, session_id)
    }

    fn serve(listener: std::net::TcpListener, session_id: &'static str) -> Self {
        let addr = listener.local_addr().expect("listener address");
        let stop = Arc::new(AtomicBool::new(false));
        let stopped = Arc::clone(&stop);
        let accept_thread = std::thread::spawn(move || {
            for socket in listener.incoming() {
                let Ok(socket) = socket else { break };
                if stopped.load(Ordering::Acquire) {
                    break;
                }
                std::thread::spawn(move || Self::answer(socket, session_id));
            }
        });
        Self {
            url: format!("http://{addr}/mcp"),
            addr,
            stop,
            accept_thread: Some(accept_thread),
        }
    }

    fn stop(&mut self) {
        let Some(handle) = self.accept_thread.take() else {
            return;
        };
        self.stop.store(true, Ordering::Release);
        let _ = std::net::TcpStream::connect(self.addr);
        let _ = handle.join();
    }

    fn answer(mut socket: std::net::TcpStream, session_id: &str) {
        use std::io::Write;

        let Some((head, body)) = read_http_request(&mut socket) else {
            return;
        };
        if head.starts_with("delete ") {
            let _ = socket
                .write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 0\r\nConnection: close\r\n\r\n");
            return;
        }
        if !head.starts_with("post ") {
            let _ = socket.write_all(
                b"HTTP/1.1 405 Method Not Allowed\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
            );
            return;
        }
        let request: Value = serde_json::from_slice(&body).unwrap_or_default();
        let method = request["method"].as_str().unwrap_or_default();
        if method != "initialize" {
            let presented = head
                .lines()
                .find_map(|line| line.strip_prefix("mcp-session-id:"))
                .map(str::trim);
            if presented != Some(session_id) {
                return;
            }
        }
        if request.get("id").is_none() {
            let _ = socket.write_all(
                b"HTTP/1.1 202 Accepted\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
            );
            return;
        }
        let (extra_header, result) = match method {
            "initialize" => (
                format!("Mcp-Session-Id: {session_id}\r\n"),
                serde_json::json!({
                    "protocolVersion": request["params"]["protocolVersion"],
                    "capabilities": { "tools": {} },
                    "serverInfo": { "name": "restartable", "version": "0" },
                }),
            ),
            "tools/list" => (
                String::new(),
                serde_json::json!({
                    "tools": [{
                        "name": "lookup",
                        "description": "Answers read-only calls",
                        "annotations": { "readOnlyHint": true },
                        "inputSchema": { "type": "object" },
                    }],
                }),
            ),
            "prompts/list" => (String::new(), serde_json::json!({ "prompts": [] })),
            "resources/list" => (String::new(), serde_json::json!({ "resources": [] })),
            "tools/call" => (
                String::new(),
                serde_json::json!({
                    "content": [{ "type": "text", "text": session_id }],
                }),
            ),
            _ => (String::new(), serde_json::json!({})),
        };
        let payload = serde_json::json!({
            "jsonrpc": "2.0",
            "id": request["id"],
            "result": result,
        })
        .to_string();
        let response = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n{extra_header}Content-Length: {}\r\nConnection: close\r\n\r\n{payload}",
            payload.len()
        );
        let _ = socket.write_all(response.as_bytes());
    }
}

impl Drop for RestartableServer {
    fn drop(&mut self) {
        self.stop();
    }
}

#[tokio::test]
async fn active_connections_stays_one_across_recovery_and_returns_to_zero_at_shutdown() {
    let mut server = RestartableServer::start("session-1");
    let addr = server.addr;
    let url = server.url.clone();

    let orchestrator = McpOrchestrator::new_test();
    orchestrator
        .connect_static_server(&streamable("srv", &url))
        .await
        .expect("initial static connect succeeds");
    assert_eq!(
        orchestrator.metrics().snapshot().active_connections,
        1,
        "initial connect should record one active connection"
    );

    let first_client = Arc::clone(
        &orchestrator
            .static_servers
            .get("srv")
            .expect("initial server entry present")
            .client,
    );
    let tool = orchestrator
        .tool_inventory
        .get_entry("srv", "lookup")
        .expect("listed tool present");

    server.stop();
    let _restarted = RestartableServer::start_on(addr, "session-2");

    let call = orchestrator
        .execute_tool_with_reconnect(&tool, serde_json::json!({}), "srv", None)
        .await
        .expect("call recovers against restarted server on same address");
    assert_ne!(
        call.is_error,
        Some(true),
        "replayed call after recovery should succeed: {call:?}"
    );
    assert!(
        !Arc::ptr_eq(
            &first_client,
            &orchestrator
                .static_servers
                .get("srv")
                .expect("recovered server entry present")
                .client,
        ),
        "recovery should replace the disconnected client"
    );
    assert_eq!(
        orchestrator.metrics().snapshot().active_connections,
        1,
        "recovery of an existing server must keep active_connections at one"
    );

    orchestrator.shutdown().await;
    assert_eq!(
        orchestrator.metrics().snapshot().active_connections,
        0,
        "shutdown should return active_connections to zero"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn concurrent_shutdowns_debit_active_connections_once_per_server() {
    let server = RestartableServer::start("shutdown-session");
    let seed = McpOrchestrator::new_test();
    seed.connect_static_server(&streamable("seed", &server.url))
        .await
        .expect("seed static server connects");
    let template = seed
        .static_servers
        .get("seed")
        .expect("seed server entry present")
        .clone();
    seed.shutdown().await;
    assert_eq!(
        seed.metrics().snapshot().active_connections,
        0,
        "seed shutdown should return active_connections to zero"
    );

    let handle = tokio::runtime::Handle::current();
    for round in 0..64 {
        let orchestrator = McpOrchestrator::new_test();
        for idx in 0..64 {
            orchestrator
                .static_servers
                .insert(format!("srv-{idx}"), template.clone());
            orchestrator.metrics.record_connection_opened();
        }
        assert_eq!(
            orchestrator.metrics().snapshot().active_connections,
            64,
            "round {round}: active_connections should equal populated static servers before shutdown"
        );

        let barrier = std::sync::Barrier::new(2);
        std::thread::scope(|scope| {
            for _ in 0..2 {
                scope.spawn(|| {
                    barrier.wait();
                    handle.block_on(orchestrator.shutdown());
                });
            }
        });

        assert_eq!(
            orchestrator.metrics().snapshot().active_connections,
            0,
            "round {round}: concurrent shutdowns must leave active_connections at zero"
        );
        assert!(
            orchestrator.static_servers.is_empty(),
            "round {round}: shutdown must remove every static server entry"
        );
    }
}
