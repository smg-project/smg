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

/// What the crate adds to one tool call: an ignored measurement, run in
/// release by its name.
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
/// The tools of the request's servers come in the request's server order,
/// then each server's listing order (the position the listing recorded),
/// an entry without a position last, however the inventory's maps hash
/// them.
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
    // made otherwise than by the listing (no position): last, whatever its name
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

    // Read-only tools rarely carry the idempotency hint; they cannot
    // double-execute anything, so they are replayed.
    entry.annotations.read_only = true;
    assert!(McpOrchestrator::replayable(&entry));

    entry.annotations.read_only = false;
    entry.annotations.idempotent = true;
    assert!(McpOrchestrator::replayable(&entry));
}

/// A string argument whose schema says integer or number is sent as the
/// number it spells: an integer text within 64 bits as that integer, any
/// other text as a float where it is finite. A text that spells no finite
/// number stays the string it was.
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
        // An integer text is that integer, not a float, to its last digit.
        for text in ["42", "-7", "9007199254740993", "18446744073709551615"] {
            assert_eq!(sent(key, text).to_string(), text, "{key}");
        }
        // A float text is a float.
        assert_eq!(sent(key, "4.5"), json("4.5"));
        assert_eq!(sent(key, "1e3"), json("1000.0"));
        // No finite number: the string stays.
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
    // What the schema calls a string is not read as a number.
    assert_eq!(sent("label", "42"), json("\"42\""));
}

#[test]
fn a_tool_listed_read_only_or_idempotent_is_replayable() {
    // The server's own hints, as tools/list carries them, decide replay
    // without any hand-set annotation; a listing that declares neither
    // (a title alone, or read-only false) is no declaration.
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
    // A server registered after start-up is not in the configuration's
    // list; its entry's settings are what recovery reads first.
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
    // Both hold the name: the settings the entry was connected with win
    // (a configured server that failed its optional connect at start-up
    // and was registered later with other settings recovers the live one).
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
    // The entry is written last, by a connection that came up: an attempt
    // that fails (nothing listens on the port) leaves the map, and the
    // visibility it answers for, as they were.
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

    // A replayable call surfaces the recovery error itself, and proceeds
    // to the replay once the connection is back.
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
    assert!(matches!(mapped, Err(McpError::CallTimeout { secs: 7, .. })));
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

    // Use the approval manager directly to simulate a real pending state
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
    let config = McpServerConfig {
        transport: McpTransport::Streamable {
            url: server.url.clone(),
            token: None,
            headers: HashMap::new(),
        },
        ..sse_server("dyn-late", &server.url)
    };
    ctx.add_dynamic_server(&config)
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

    // Insert a test tool
    let tool = create_test_tool("test_tool");
    let entry = ToolEntry::from_server_tool("test_server", tool);
    orchestrator.tool_inventory.insert_entry(entry);

    assert!(orchestrator.has_tool("test_server", "test_tool"));
    assert!(!orchestrator.has_tool("other_server", "test_tool"));
}

#[test]
fn test_alias_registration() {
    let orchestrator = McpOrchestrator::new_test();

    // Insert target tool
    let tool = create_test_tool("brave_web_search");
    let entry = ToolEntry::from_server_tool("brave", tool);
    orchestrator.tool_inventory.insert_entry(entry);

    // Register alias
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

/// A tool listing that ends after its connection left the pool puts no
/// tool into the inventory: no pooled connection is left to clear it.
#[tokio::test]
async fn a_listing_that_ends_after_its_connection_left_the_pool_lists_nothing() {
    use rmcp::{
        model::{ListToolsResult, PaginatedRequestParams, ServerCapabilities, ServerConfig},
        service::RequestContext,
        RoleServer, ServerHandler, ServiceExt,
    };
    use tokio::sync::Notify;

    /// A server whose listing says it was asked, then waits to be let go.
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
    // The connection that takes the pool's one place is never asked.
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

/// A request's own server whose connection left the pool before the
/// session is built lists with an error, not as a server of no tools.
#[tokio::test]
async fn a_server_whose_connection_left_the_pool_lists_with_an_error() {
    use crate::core::session::{McpServerBinding, McpToolSession};

    let mut config = McpConfig::default();
    config.pool.max_connections = 1;
    let orchestrator = &McpOrchestrator::new(config).await.unwrap();
    // Pools a connection that is never asked and answers its key.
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

    // Another server's connection takes the pool's one place.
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
    // A listing that failed keeps its own error.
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
    // OpenAI Responses API supports MCP approval
    assert_eq!(
        McpOrchestrator::determine_approval_mode(true),
        ApprovalMode::Interactive
    );

    // Other APIs don't support MCP approval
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

    // Insert a tool on server1
    let tool = create_test_tool("unique_tool");
    let entry = ToolEntry::from_server_tool("server1", tool);
    orchestrator.tool_inventory.insert_entry(entry);

    // Check that the tool is found in inventory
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

    // Insert same tool name on two different servers
    let tool1 = create_test_tool("shared_tool");
    let entry1 = ToolEntry::from_server_tool("server1", tool1);
    orchestrator.tool_inventory.insert_entry(entry1);

    let tool2 = create_test_tool("shared_tool");
    let entry2 = ToolEntry::from_server_tool("server2", tool2);
    orchestrator.tool_inventory.insert_entry(entry2);

    // Check collision: both servers allowed
    let tools = orchestrator.tool_inventory.list_tools();
    let allowed_servers = ["server1", "server2"];
    let matching: Vec<_> = tools
        .into_iter()
        .filter(|(name, server_key, _)| {
            name == "shared_tool" && allowed_servers.contains(&server_key.as_str())
        })
        .collect();

    // Should find 2 matches (collision)
    assert_eq!(matching.len(), 2);
}

#[test]
fn test_call_tool_by_name_no_collision_with_single_server() {
    let orchestrator = McpOrchestrator::new_test();

    // Insert same tool name on two different servers
    let tool1 = create_test_tool("shared_tool");
    let entry1 = ToolEntry::from_server_tool("server1", tool1);
    orchestrator.tool_inventory.insert_entry(entry1);

    let tool2 = create_test_tool("shared_tool");
    let entry2 = ToolEntry::from_server_tool("server2", tool2);
    orchestrator.tool_inventory.insert_entry(entry2);

    // Check no collision: only one server allowed
    let tools = orchestrator.tool_inventory.list_tools();
    let allowed_servers = ["server1"];
    let matching: Vec<_> = tools
        .into_iter()
        .filter(|(name, server_key, _)| {
            name == "shared_tool" && allowed_servers.contains(&server_key.as_str())
        })
        .collect();

    // Should find only 1 match (no collision)
    assert_eq!(matching.len(), 1);
    assert_eq!(matching[0].1, "server1");
}

/// A dynamic server (no static entry, none configured) whose transport
/// dropped is answered as the disconnect it is, not the configured-server
/// lookup's "not found", and no reconnection lock is kept under its key.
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

/// A pooled connection whose transport closed is no hit at the connect:
/// it leaves the pool with its address's tools, and the caller connects
/// anew.
#[tokio::test]
async fn a_closed_pooled_connection_leaves_the_pool_at_the_next_connect() {
    let orchestrator = McpOrchestrator::new(McpConfig::default()).await.unwrap();
    // A dead local port: a new connect fails at once.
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

    // The server's end closes.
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
    // No other pooled connection holds the address: its tools left too.
    assert!(orchestrator.tool_inventory.get_entry(url, "find").is_none());
}

/// A dynamic server's tool call uses the connection pooled under its own
/// key, through a session and made directly with the key on the caller's
/// context; while its address is pooled under two keys it stays refused;
/// a call whose key the pool holds no more reads the server as not found
/// while its tool is still listed; a pooled connection that drops starts
/// no reconnection.
#[tokio::test]
async fn a_dynamic_call_uses_the_connection_its_own_caller_made() {
    use rmcp::{
        model::{CallToolResponse, ContentBlock, ServerCapabilities, ServerConfig},
        service::RequestContext,
        RoleServer, ServerHandler, ServiceExt,
    };

    use crate::core::session::{McpServerBinding, McpToolSession};

    /// A server that answers every call with its own name.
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
    // Not read-only here, read-only as the connections list it: a dropped
    // call reads the disconnect where the listed entry ran, and an unknown
    // outcome where this one ran.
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

    // One connection for each token; its server answers with the token.
    let mut servers = Vec::new();
    let mut clients = Vec::new();
    for token in ["three", "two", "one"] {
        let (server_io, client_io) = tokio::io::duplex(4096);
        let (server, client) = tokio::join!(Named(token).serve(server_io), ().serve(client_io));
        servers.push(server.unwrap());
        clients.push(client.unwrap());
    }
    // A configured server held under the address as its name, and under a
    // name of its own: a call made for a binding with a pool key still
    // uses its own connection.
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
    // Pools the next connection as the one `token` made to `url`; the
    // binding holds that connection's key.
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
        // The connection lists the tools the inventory holds for `url`.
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
    // What a call reads: the text of its answer, or its error.
    let read = |output: ToolExecutionOutput| match output.error_message {
        Some(error) => error,
        None => output.output[0]["text"].as_str().unwrap().to_string(),
    };

    let one = connect(url, "one").await;
    let first = session(vec![one.clone()]);
    assert_eq!(read(first.execute_tool(input()).await), "one");

    // The address pooled under a second key: a call on it is refused.
    let two = connect(url, "two").await;
    assert_eq!(
        first.execute_tool(input()).await.error_message.as_deref(),
        Some(
            "Tool call failed: Server access denied: ambiguous MCP connection for 'tools': \
                 multiple credentials or tenants are pooled for this URL"
        )
    );
    // Two bindings of the label, of which only the second admits the
    // tool: the call uses the second's connection.
    let narrowed = McpServerBinding {
        allowed_tools: Some(vec!["other".to_string()]),
        ..one
    };
    let second = session(vec![narrowed, two.clone()]);

    // A third connection takes the first one's place in the pool of two.
    connect("http://other.example/mcp", "three").await;
    assert_eq!(
        first.execute_tool(input()).await.error_message.as_deref(),
        Some("Tool call failed: Server not found: tools")
    );
    assert_eq!(read(second.execute_tool(input()).await), "two");
    // The same call made directly: the key goes on the caller's context.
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
    }
    // A key serves its own address alone: an alias whose target is
    // another server is called there, without the key.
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

    // The second one's server goes away.
    servers.remove(1).cancel().await.unwrap();
    assert_eq!(
        second.execute_tool(input()).await.error_message.as_deref(),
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

/// A request's own server lists to each binding what the binding's own
/// connection listed: two connections to one address with other headers
/// list their own tools, a tool of one name with its own description, and
/// a connection that leaves the pool takes its tools along while the other
/// keeps its own.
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
    // Each tool's name and description.
    let described = |tools: Vec<ToolEntry>| {
        tools
            .iter()
            .map(|entry| {
                let description = entry.tool.description.as_deref().unwrap_or_default();
                format!("{}={description}", entry.tool_name())
            })
            .collect::<Vec<_>>()
    };
    // What a binding lists in a session of its own.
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
    // One session binding the address under two labels, a connection each:
    // each one's own tools, the first binding's entry for a shared name; a
    // label lists the address's tools its allowlist admits, and each tool
    // goes with the binding whose connection listed it.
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
    // The first binding admits its own tool alone: the shared name is the
    // second binding's, with the entry its connection listed.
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
    // The same headers again: the pooled connection, with its own tools.
    let again = connect(&server.url, "one").await;
    assert_eq!(again.pool_key, one.pool_key);
    assert_eq!(listed(&again), ["one=one", "lookup=one"]);

    // A connection to another address takes the place of the least recently
    // used one, `two`: its tools leave with it, and `one` keeps its own.
    connect(&other.url, "three").await;
    assert_eq!(listed(&two), Vec::<String>::new());
    assert_eq!(listed(&one), ["one=one", "lookup=one"]);
}

/// A server of a request, pooled with its own account's headers.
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

/// A caller that came while the opener was still listing lists on the same
/// connection: its failed listing leaves the tools the opener's listing
/// recorded.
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

/// An alias of a tool that a pooled connection listed is read in the
/// inventory: registered again with another target, it is refused.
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

/// A static server's reconnection lock leaves the map with the last
/// lease out: a lease waiting on the first keeps the entry, the last one
/// removes it, and a waiter dropped before it acquires (a cancelled
/// request) leaves nothing behind.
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

/// The callers that dropped during one outage are one wave: the first
/// runs the recovery cycle, the ones queued behind it read the cycle
/// that ran while they waited and answer the disconnect without a cycle
/// of their own.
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

    // The test holds the lock while the wave queues up behind it; its own
    // clone of the entry outlives the leases, so the count can be read.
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

    // The wave has drained: the next caller starts a cycle of its own, so a
    // server whose first recovery failed is still retried.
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

/// Where nothing listens: a recovery that looks there fails at once.
const NO_LISTENER: &str = "http://127.0.0.1:1/mcp";

/// A configured server whose connection closed; a recovery looks for it
/// at `url`.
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

/// A call under a guard, which only turns a call that waits behind the
/// recovery into a failure.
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

/// A tool of `server` whose call may be replayed.
fn read_only_tool(server: &str) -> ToolEntry {
    let mut tool = create_test_tool("lookup");
    tool.annotations = Some(rmcp::model::ToolAnnotations::new().read_only(true));
    ToolEntry::from_server_tool(server, tool)
}

/// A streamable HTTP server of one tool, on a socket of this host. It
/// answers the handshake, the three listings and every call, each answer
/// `late` behind its request and none before `silent` has passed since its
/// start; the first `unanswered` handshakes get no answer at all. It counts
/// the handshakes it is sent: one a connection attempt.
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

    /// One request a connection: its head, the body its length names, then
    /// the answer.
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

        let mut request = Vec::new();
        let mut buf = [0u8; 4096];
        let (head, body) = loop {
            let n = socket.read(&mut buf).unwrap_or(0);
            if n == 0 {
                return;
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
                break (head, request.split_off(end + 4));
            }
        };
        if !head.starts_with("post ") {
            // No event stream beside the answers.
            let _ = socket.write_all(
                b"HTTP/1.1 405 Method Not Allowed\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
            );
            return;
        }
        let request: Value = serde_json::from_slice(&body).unwrap_or_default();
        let method = request["method"].as_str().unwrap_or_default();
        if method == "initialize" && handshakes.fetch_add(1, Ordering::AcqRel) < unanswered {
            // No answer: the connection stays open until the client leaves.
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
                // An account lists a tool of its own beside the shared one,
                // each described by the account.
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
        // Wake the acceptor, so its thread ends with the case.
        self.stop.store(true, Ordering::Release);
        let _ = std::net::TcpStream::connect(self.addr);
    }
}

/// A call bounds the recovery it waits for: where its server is not back
/// by the call's deadline, a replayable call ends with its timeout and a
/// call that must not be replayed with the unknown outcome, whether it
/// queued behind another call's cycle or started the cycle itself. A cut
/// ends a wait, not a cycle: the cycle goes on behind the call that
/// started it, holding its server's lock, and the entry stays; a wait cut
/// while it queued leaves no lock entry. Shutdown ends the cycle: its lock
/// goes, and a call behind it answers the disconnect with no cycle.
/// The three calls wait out the smallest bound the configuration takes,
/// side by side: the case costs one second a run.
#[tokio::test]
async fn a_call_answers_at_its_deadline_while_its_server_recovers() {
    let mut config = McpConfig::default();
    config.pool.call_timeout = 1;
    let mut orchestrator = McpOrchestrator::new_test_with_config(config);
    // The production budget: the waits between a cycle's connection
    // attempts outlast the bound.
    orchestrator.reconnection = ReconnectionManager::default();
    closed_server(&orchestrator, "queued", NO_LISTENER).await;
    closed_server(&orchestrator, "running", NO_LISTENER).await;

    let (queued, running) = (read_only_tool("queued"), read_only_tool("running"));
    let order = ToolEntry::from_server_tool("queued", create_test_tool("order"));

    // Two calls queue behind another call's cycle (the test holds that
    // server's lock); the third runs its server's cycle itself.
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

    // Shutdown ends the cycle, which releases its lock; a call behind it
    // answers the disconnect at once and starts no cycle.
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

/// A cut ends a wait, never the cycle. The first call is cut while the
/// cycle still runs; that one cycle reconnects the server, a call it does
/// not serve reads the call timeout, and the calls that begin behind its
/// end are served: one connection attempt in all.
/// The case costs six seconds a run: fifty calls, one every 100 ms.
#[tokio::test]
async fn a_recovery_cycle_goes_on_behind_the_calls_cut_at_their_deadlines() {
    let server = LateServer::start(Duration::from_secs(2), Duration::from_millis(300), 0);
    let mut config = McpConfig::default();
    config.pool.call_timeout = 1;
    let orchestrator = McpOrchestrator::new_test_with_config(config);
    closed_server(&orchestrator, "late", &server.url).await;
    let dropped = Arc::clone(&orchestrator.static_servers.get("late").unwrap().client);
    let lookup = read_only_tool("late");

    // Whether the cycle has put the server's new connection in its entry.
    let back = || {
        orchestrator
            .static_servers
            .get("late")
            .is_some_and(|entry| !Arc::ptr_eq(&dropped, &entry.client))
    };

    // Each call notes whether its server was back when it began and when
    // it answered.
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

    // The server answers nothing for two seconds and the bound of a call
    // is one: the first call is cut while its cycle still runs, and a cut
    // reads the call timeout.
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

/// Shutdown ends a recovery cycle for every caller behind it. The cancelled
/// cycle counts itself before it releases its lock, so a caller queued
/// behind it reads that its wave had a cycle and answers the disconnect
/// with no cycle of its own; a recovery asked for behind the shutdown
/// answers at its first poll, so it started no task.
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

    // A lease that queues behind the running cycle, as a caller's does.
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

/// An attempt of a cycle ends at its bound as a failed attempt, and the
/// cycle's next attempt connects. No call owns a cycle, so its attempts
/// have a bound of their own.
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

/// `shutdown()` returns behind the end of a recovery cycle in flight. The
/// cycle outlives the call that started it, so no execution counts it;
/// it holds its server's reconnection lock to its own end, and a cycle
/// that is gone puts no entry back behind the clears of the shutdown.
#[tokio::test]
async fn shutdown_returns_behind_the_end_of_a_recovery_cycle_in_flight() {
    let mut orchestrator = McpOrchestrator::new_test();
    // The production budget: the cycle waits between its attempts, so it
    // still runs when the shutdown comes.
    orchestrator.reconnection = ReconnectionManager::default();
    closed_server(&orchestrator, "down", NO_LISTENER).await;
    let dropped = Arc::clone(&orchestrator.static_servers.get("down").unwrap().client);

    // The call that started the cycle is cut at its deadline.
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

/// The bound of an attempt is the call bound and no less than its default:
/// a call bound that is disabled or shorter leaves an attempt the default.
/// Both constructors read it from the config.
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

/// The client captured before a call, and the recovery after its drop,
/// are keyed by the server the call reaches: an alias's target, else
/// the entry's own server, as the disconnect error names it.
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

    // Insert a tool
    let tool = create_test_tool("existing_tool");
    let entry = ToolEntry::from_server_tool("server1", tool);
    orchestrator.tool_inventory.insert_entry(entry);

    // Search for non-existent tool
    let tools = orchestrator.tool_inventory.list_tools();
    let allowed_servers = ["server1"];
    let matching: Vec<_> = tools
        .into_iter()
        .filter(|(name, server_key, _)| {
            name == "nonexistent_tool" && allowed_servers.contains(&server_key.as_str())
        })
        .collect();

    // Should find 0 matches
    assert_eq!(matching.len(), 0);
}

/// The index of connected builtin servers: the first server registered for a type keeps it,
/// the same settings put back (what a recovery does) change nothing, a connected server
/// answers before a configured one, and a shutdown leaves the configured one.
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
    // Create config with a server configured for web_search_preview
    let config = McpConfig {
        servers: vec![McpServerConfig {
            builtin_type: Some(BuiltinToolType::WebSearchPreview),
            builtin_tool_name: Some("brave_web_search".to_string()),
            ..sse_server("brave", "https://mcp.brave.com/sse")
        }],
        ..Default::default()
    };

    let orchestrator = McpOrchestrator::new_test_with_config(config);

    // Should find the brave server for web_search_preview
    let result = orchestrator.find_builtin_server(BuiltinToolType::WebSearchPreview);
    assert!(result.is_some());

    let (server_key, tool_name) = result.unwrap();
    assert_eq!(server_key, "brave");
    assert_eq!(tool_name, "brave_web_search");

    // Should NOT find a server for code_interpreter
    let result = orchestrator.find_builtin_server(BuiltinToolType::CodeInterpreter);
    assert!(result.is_none());
}

#[test]
fn test_find_builtin_server_with_custom_response_format() {
    // Create config with custom response_format for the tool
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

    // No servers configured for any builtin type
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

/// Every client of the crate names `identity` as the content coding it
/// accepts, so a server that compresses every request naming no coding
/// answers this one in the clear and the body parses. Without the header
/// the server sends a gzip body, which the client, built without decoders,
/// cannot read.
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

/// Reads one request, its head and as many body bytes as its length names, so
/// no byte stays unread when the socket closes (a close with unread bytes
/// resets the connection under the answer). Returns the head.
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

/// The connect of a server entry whose server answers a redirect to another
/// address fails with one fixed sentence that names no address, and no header
/// of the entry reaches the address the redirect names (a 308 keeps the
/// method, the body and every header but the authorization and cookie ones on
/// a hop to another address).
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

    // The address the redirect names: it counts the requests that carry the
    // entry's header.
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

/// A server that answers its first `redirects` requests with a 307 to the
/// location `location` writes from its own address and every later one with
/// a 200, and counts the connections it takes.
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

/// A redirect inside the origin of the entry (its scheme, host and port, as
/// a server mounted under a path answers the slash form) is followed.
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

/// A redirect loop inside the origin of the entry ends in an error at the hop
/// limit: the first request and ten followed hops reach the server.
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

/// A redirect to another host on the same port is an error that reads the
/// fixed sentence, and the server takes one connection.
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

/// A redirect to another scheme on the same host and port is an error that
/// reads the fixed sentence, and the server takes one connection.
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

/// A server that answers every call. With a gate it first says that the call
/// reached it and then waits to be released.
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

/// Lists `whoami` under `category` for the server at `url` and pools a
/// connection to `server`, served in memory, as the one a request made to
/// that address. Returns a session bound to that connection and the served
/// end, which answers while it is held.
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

/// The latency stats of a dynamic server's tools leave with its last pooled
/// connection: three addresses called in turn through a pool of one leave
/// the stats of the one still pooled.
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
        // Pooling this address evicts the one before it.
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

/// A call still in flight when its dynamic server's last pooled connection
/// is evicted ends behind the eviction and keeps no latency stats. A tool
/// listed as a configured server's keeps them: it has no pooled connection
/// to leave with.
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
            // A second address takes the one place of the pool.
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

/// A server that answers one tool a page, its description `description_len`
/// bytes long, and names a next page until page `last`, or always.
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

/// The tool listing of a [`Paging`] server through an in-process client,
/// with the count of the pages it was asked.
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
    let listing = tools_of(&client, "paging", ToolCategory::Dynamic);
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

/// A listing whose items pass the byte bound by a single byte fails.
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

/// A listing of one page is taken as the server sent it, whatever its bytes;
/// once a listing names a second page its bytes count from its first page.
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

/// A listing whose items fill the byte bound to its last byte is taken: the
/// bound is the most bytes the items of a listing hold.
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

/// An item that cannot be serialized counts past the byte bound, so a
/// listing that names a second page fails on it.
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

/// The refresh of a configured server whose tool listing never ends gives
/// way, at the attempt bound, to the refresh asked behind it.
#[tokio::test]
async fn a_refresh_whose_tool_listing_never_ends_gives_way_to_the_next() {
    use rmcp::{
        model::{ListToolsResult, PaginatedRequestParams, ServerCapabilities, ServerConfig},
        service::RequestContext,
        RoleServer, ServerHandler, ServiceExt,
    };

    /// A server whose tool listing never answers.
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

/// The messages of the warnings written on the thread it is the default of.
#[derive(Clone, Default)]
struct Warnings(Arc<parking_lot::Mutex<Vec<String>>>);

impl tracing::Subscriber for Warnings {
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

        if *event.metadata().level() == tracing::Level::WARN {
            let mut message = String::new();
            event.record(&mut Message(&mut message));
            self.0.lock().push(message);
        }
    }

    fn enter(&self, _: &tracing::span::Id) {}

    fn exit(&self, _: &tracing::span::Id) {}
}

#[tokio::test]
async fn a_listing_that_does_not_end_in_time_gives_way_with_a_warning() {
    let warnings = Warnings::default();
    let _default = tracing::subscriber::set_default(warnings.clone());

    let listed = listed_within(
        Duration::from_millis(1),
        std::future::pending::<Option<Vec<(String, Prompt)>>>(),
        "slow",
        "prompts",
    )
    .await;

    assert!(listed.is_none());
    assert_eq!(
        *warnings.0.lock(),
        ["Listing prompts from 'slow' did not end in time"]
    );
}

/// An orchestrator told to connect to no server dials none: a server of
/// the configuration, a server a request names, and a server a request's
/// own context adds are each refused before any connection reaches the
/// address, which a listener there counts.
#[tokio::test]
async fn an_orchestrator_that_refuses_servers_dials_none() {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}/sse", listener.local_addr().unwrap());
    let dialled = Arc::new(AtomicUsize::new(0));
    let counted = Arc::clone(&dialled);
    #[expect(
        clippy::disallowed_methods,
        reason = "the listener's task; the test aborts it at its end"
    )]
    let accepting = tokio::spawn(async move {
        while listener.accept().await.is_ok() {
            counted.fetch_add(1, Ordering::SeqCst);
        }
    });

    let orchestrator = McpOrchestrator::new_test();
    orchestrator.refuse_servers();
    let config = sse_server("tools", &url);

    let refusals = [
        orchestrator.connect_static_server(&config).await.err(),
        orchestrator
            .connect_dynamic_server(config.clone())
            .await
            .err(),
        orchestrator
            .create_request_context(
                "request",
                TenantContext::default(),
                ApprovalMode::PolicyOnly,
            )
            .add_dynamic_server(&config)
            .await
            .err(),
    ];
    for refusal in refusals {
        let Some(McpError::ServerAccessDenied(reason)) = refusal else {
            panic!("not refused as a server this gateway does not connect to: {refusal:?}");
        };
        assert_eq!(reason, "tools: this gateway connects to no MCP server");
    }
    assert!(orchestrator.list_servers().is_empty());

    accepting.abort();
    assert_eq!(dialled.load(Ordering::SeqCst), 0);
}
