use std::{
    collections::{HashMap, HashSet},
    sync::{
        atomic::{AtomicBool, AtomicUsize, Ordering},
        Arc,
    },
    time::Duration,
};

use axum::http::StatusCode;
use openai_protocol::{
    common::Function,
    responses::{
        CodeInterpreterTool, FunctionTool, ImageGenerationTool, McpTool, ResponseOutputItem,
        ResponseTool, WebSearchPreviewTool,
    },
};
use serde_json::json;
use smg_mcp::{
    core::config::McpProxyConfig, McpConfig, McpToolSession, ResponseFormatConfig, ToolConfig,
    ToolExecutionInput,
};
use tokio::sync::{oneshot, Notify};

use super::*;
use crate::test_support::{answering, RefusedAddress};

async fn create_test_orchestrator_with_builtin() -> (Arc<McpOrchestrator>, FormatRegistry) {
    let mut tools_config = HashMap::new();
    tools_config.insert(
        "web_search".to_string(),
        ToolConfig {
            response_format: Some(ResponseFormatConfig::WebSearchCall),
            ..Default::default()
        },
    );

    let server = McpServerConfig {
        name: "search-server".to_string(),
        transport: McpTransport::Streamable {
            url: "http://localhost:9999/mcp".to_string(),
            token: None,
            headers: HashMap::new(),
        },
        proxy: None,
        required: false,
        tools: Some(tools_config),
        builtin_type: Some(BuiltinToolType::WebSearchPreview),
        builtin_tool_name: Some("web_search".to_string()),
        internal: false,
    };

    let config = McpConfig {
        servers: vec![server.clone()],
        pool: Default::default(),
        proxy: None,
        warmup: Vec::new(),
        inventory: Default::default(),
        policy: Default::default(),
    };

    let registry = FormatRegistry::new();
    registry.populate_from_server_config(&server);

    (
        Arc::new(McpOrchestrator::new(config).await.unwrap()),
        registry,
    )
}

async fn create_test_orchestrator_no_builtin() -> (Arc<McpOrchestrator>, FormatRegistry) {
    let config = McpConfig {
        servers: vec![],
        pool: Default::default(),
        proxy: None,
        warmup: Vec::new(),
        inventory: Default::default(),
        policy: Default::default(),
    };

    (
        Arc::new(McpOrchestrator::new(config).await.unwrap()),
        FormatRegistry::new(),
    )
}

#[derive(Clone, Default)]
struct LocalServer {
    tools: Option<&'static [&'static str]>,
    relisted: Option<Arc<AtomicBool>>,
    refused_bearer: Option<&'static str>,
    refusing: Option<Arc<AtomicBool>>,
    list_delay: Duration,
    arrived: Option<Arc<Notify>>,
    hold: Option<Arc<Hold>>,
    changed: Option<Arc<Notify>>,
    numbered: Option<Arc<AtomicUsize>>,
    prompts_gate: Option<Arc<Gate>>,
    drops_calls: bool,
}

#[derive(Default)]
struct Hold {
    holding: AtomicBool,
    release: Notify,
}

#[derive(Default)]
struct Gate {
    arrived: Notify,
    hold: Hold,
}

async fn serve_local_mcp_server(server: LocalServer) -> String {
    use axum::{
        extract::State,
        http::{header::AUTHORIZATION, HeaderMap, HeaderValue, StatusCode},
        routing::post,
        Json, Router,
    };

    async fn mcp(
        State(server): State<LocalServer>,
        headers: HeaderMap,
        Json(message): Json<Value>,
    ) -> Response {
        use axum::response::IntoResponse;
        let id = message.get("id").cloned().unwrap_or(Value::Null);
        if message["method"] == "prompts/list" {
            let gate = server.prompts_gate.as_ref();
            if let Some(gate) = gate.filter(|gate| gate.hold.holding.load(Ordering::SeqCst)) {
                gate.arrived.notify_one();
                gate.hold.release.notified().await;
            }
        }
        let mut response = match message.get("method").and_then(Value::as_str) {
            Some("initialize") => Json(json!({
                "jsonrpc": "2.0", "id": id,
                "result": {
                    "protocolVersion": message["params"]["protocolVersion"],
                    "capabilities": {"tools": {}},
                    "serverInfo": {"name": "listing-fails", "version": "1"}
                }
            }))
            .into_response(),
            Some("tools/list") => {
                let refused = server
                    .refusing
                    .as_ref()
                    .is_some_and(|flag| flag.load(Ordering::SeqCst))
                    || server.refused_bearer.is_some_and(|token| {
                        headers
                            .get(AUTHORIZATION)
                            .and_then(|value| value.to_str().ok())
                            .is_some_and(|value| value == format!("Bearer {token}"))
                    });
                let held = server
                    .hold
                    .as_ref()
                    .filter(|hold| hold.holding.load(Ordering::SeqCst));
                if let Some(arrived) = &server.arrived {
                    arrived.notify_one();
                }
                if let Some(hold) = held {
                    hold.release.notified().await;
                }
                if !server.list_delay.is_zero() {
                    tokio::time::sleep(server.list_delay).await;
                }
                let relisted = server
                    .relisted
                    .as_ref()
                    .is_some_and(|flag| flag.load(Ordering::SeqCst));
                let note = if relisted { ", relisted" } else { "" };
                let moment = server
                    .numbered
                    .as_ref()
                    .map(|moment| moment.load(Ordering::SeqCst));
                let numbered = |name: &str| match moment {
                    Some(moment) => format!("{name}-{moment}"),
                    None => name.to_string(),
                };
                match server.tools {
                    Some(names) if !refused => Json(json!({
                        "jsonrpc": "2.0", "id": id,
                        "result": {"tools": names.iter().skip(usize::from(relisted)).map(|name| json!({
                            "name": numbered(name),
                            "description": format!("the {name} tool{note}"),
                            "inputSchema": {"type": "object", "properties": {}}
                        })).collect::<Vec<_>>()}
                    }))
                    .into_response(),
                    _ => Json(json!({
                        "jsonrpc": "2.0", "id": id,
                        "error": {"code": -32603, "message": "tools/list refused by the server"}
                    }))
                    .into_response(),
                }
            }
            Some("tools/call") if server.drops_calls => {
                StatusCode::INTERNAL_SERVER_ERROR.into_response()
            }
            Some(method) if method.starts_with("notifications/") => {
                StatusCode::ACCEPTED.into_response()
            }
            _ => Json(json!({
                "jsonrpc": "2.0", "id": id,
                "error": {"code": -32601, "message": "method not found"}
            }))
            .into_response(),
        };
        if server.changed.is_some() {
            response
                .headers_mut()
                .insert("mcp-session-id", HeaderValue::from_static("local"));
        }
        response
    }

    async fn changes(State(server): State<LocalServer>) -> Response {
        use axum::response::{
            sse::{Event, Sse},
            IntoResponse,
        };
        let Some(changed) = server.changed else {
            return StatusCode::METHOD_NOT_ALLOWED.into_response();
        };
        Sse::new(futures::stream::unfold(changed, |changed| async move {
            changed.notified().await;
            let notice = json!({"jsonrpc": "2.0", "method": "notifications/tools/list_changed"});
            Some((Event::default().json_data(notice), changed))
        }))
        .into_response()
    }

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("a loopback port of the system's choice");
    let port = listener.local_addr().expect("the bound address").port();
    #[expect(
        clippy::disallowed_methods,
        reason = "a test server that lives as long as the test's runtime; nothing waits for it"
    )]
    tokio::spawn(async move {
        axum::serve(
            listener,
            Router::new()
                .route("/mcp", post(mcp).get(changes))
                .with_state(server),
        )
        .await
        .expect("the local MCP server serves");
    });
    format!("http://127.0.0.1:{port}/mcp")
}

fn list_item_error(
    orchestrator: &McpOrchestrator,
    bindings: Vec<McpServerBinding>,
    label: &str,
) -> Option<Value> {
    let server_key = bindings
        .iter()
        .find(|binding| binding.label == label)
        .expect("the label is bound")
        .server_key
        .clone();
    let session = McpToolSession::new(orchestrator, bindings, "test-request");
    openai_bridge::mcp_list_tools_json(&session, label, &server_key)
        .get("error")
        .cloned()
}

#[tokio::test]
async fn a_failed_tools_list_is_the_list_items_error() {
    let (orchestrator, format_registry) = create_test_orchestrator_no_builtin().await;
    let url = serve_local_mcp_server(LocalServer::default()).await;
    let inputs = [McpServerInput {
        label: "conf".to_string(),
        url: Some(url),
        authorization: None,
        headers: HashMap::new(),
        allowed_tools: None,
    }];

    let bindings = connect_mcp_servers(&orchestrator, &format_registry, &inputs).await;
    assert_eq!(bindings.len(), 1, "a reachable server is bound");
    let server_key = bindings[0].server_key.clone();
    let session = McpToolSession::new(&orchestrator, bindings, "test-request");

    let item = openai_bridge::mcp_list_tools_item(&session, "conf", &server_key);
    let ResponseOutputItem::McpListTools { tools, error, .. } = &item else {
        panic!("a list-tools item, got {item:?}");
    };
    assert!(tools.is_empty());
    let error = error
        .as_deref()
        .expect("the listing's failure is the item's error");
    assert!(
        error.contains("tools/list refused by the server"),
        "the error names the server's message: {error}"
    );

    let json = openai_bridge::mcp_list_tools_json(&session, "conf", &server_key);
    assert_eq!(json["error"].as_str(), Some(error));
    assert_eq!(json["tools"], json!([]));
}

#[tokio::test]
async fn a_bindings_listing_failure_survives_its_connections_eviction() {
    let mut config = McpConfig::default();
    config.pool.max_connections = 1;
    let orchestrator = Arc::new(McpOrchestrator::new(config).await.unwrap());
    let format_registry = FormatRegistry::new();
    let refusing = serve_local_mcp_server(LocalServer::default()).await;
    let listing = serve_local_mcp_server(LocalServer {
        tools: Some(&["echo"]),
        ..Default::default()
    })
    .await;
    let input = |label: &str, url: &str| McpServerInput {
        label: label.to_string(),
        url: Some(url.to_string()),
        authorization: None,
        headers: HashMap::new(),
        allowed_tools: None,
    };
    let item_error = |bindings, label| list_item_error(&orchestrator, bindings, label);

    let first =
        connect_mcp_servers(&orchestrator, &format_registry, &[input("a", &refusing)]).await;
    assert_eq!(first.len(), 1);
    assert!(
        item_error(first.clone(), "a").is_some_and(|error| error.is_string()),
        "the failure stands while its connection is pooled"
    );

    let second =
        connect_mcp_servers(&orchestrator, &format_registry, &[input("b", &listing)]).await;
    assert_eq!(second.len(), 1);
    let bindings = [first, second].concat();
    assert_eq!(item_error(bindings.clone(), "b"), None);
    assert!(
        item_error(bindings, "a").is_some_and(|error| error.is_string()),
        "the first binding keeps the failure its own connect saw"
    );
}

#[tokio::test]
async fn a_listing_refused_for_one_caller_is_not_anothers_error() {
    let (orchestrator, format_registry) = create_test_orchestrator_no_builtin().await;
    let url = serve_local_mcp_server(LocalServer {
        tools: Some(&["echo"]),
        refused_bearer: Some("refused-token"),
        ..Default::default()
    })
    .await;
    let input = |label: &str, token: &str| McpServerInput {
        label: label.to_string(),
        url: Some(url.clone()),
        authorization: Some(token.to_string()),
        headers: HashMap::new(),
        allowed_tools: None,
    };
    let item_error = |bindings: Vec<McpServerBinding>| {
        let label = bindings.first().expect("one binding").label.clone();
        list_item_error(&orchestrator, bindings, &label)
    };

    let refused = connect_mcp_servers(
        &orchestrator,
        &format_registry,
        &[input("a", "refused-token")],
    )
    .await;
    let listed =
        connect_mcp_servers(&orchestrator, &format_registry, &[input("b", "good-token")]).await;
    assert_eq!((refused.len(), listed.len()), (1, 1));
    assert_eq!(
        refused[0].server_key, listed[0].server_key,
        "one URL, two connections"
    );
    assert!(
        item_error(refused.clone()).is_some_and(|error| error.is_string()),
        "the refused caller's item carries the refusal"
    );
    assert_eq!(
        item_error(listed),
        None,
        "a refusal another caller met is not this caller's error"
    );
}

#[tokio::test]
async fn a_hit_on_a_connection_whose_listing_failed_lists_again() {
    let (orchestrator, format_registry) = create_test_orchestrator_no_builtin().await;
    let refusing = Arc::new(AtomicBool::new(true));
    let url = serve_local_mcp_server(LocalServer {
        tools: Some(&["echo"]),
        refusing: Some(Arc::clone(&refusing)),
        ..Default::default()
    })
    .await;
    let input = || McpServerInput {
        label: "conf".to_string(),
        url: Some(url.clone()),
        authorization: None,
        headers: HashMap::new(),
        allowed_tools: None,
    };

    let first = connect_mcp_servers(&orchestrator, &format_registry, &[input()]).await;
    assert!(
        list_item_error(&orchestrator, first, "conf").is_some_and(|error| error.is_string()),
        "the first request's listing was refused"
    );

    refusing.store(false, Ordering::SeqCst);
    let second = connect_mcp_servers(&orchestrator, &format_registry, &[input()]).await;
    assert_eq!(
        list_item_error(&orchestrator, second, "conf"),
        None,
        "the pooled connection listed again for the second request"
    );
}

#[tokio::test]
async fn a_hit_during_anothers_listing_lists_for_itself() {
    let (orchestrator, format_registry) = create_test_orchestrator_no_builtin().await;
    let url = serve_local_mcp_server(LocalServer {
        list_delay: Duration::from_millis(400),
        ..Default::default()
    })
    .await;
    let input = || McpServerInput {
        label: "conf".to_string(),
        url: Some(url.clone()),
        authorization: None,
        headers: HashMap::new(),
        allowed_tools: None,
    };

    let (first_input, second_input) = ([input()], [input()]);
    let (first, second) = tokio::join!(
        connect_mcp_servers(&orchestrator, &format_registry, &first_input),
        async {
            tokio::time::sleep(Duration::from_millis(150)).await;
            connect_mcp_servers(&orchestrator, &format_registry, &second_input).await
        }
    );
    for (which, bindings) in [("first", first), ("second", second)] {
        assert_eq!(bindings.len(), 1, "the {which} request binds the server");
        assert!(
            list_item_error(&orchestrator, bindings, "conf").is_some_and(|error| error.is_string()),
            "the {which} request's item carries the refusal"
        );
    }
}

#[tokio::test]
async fn an_evicted_connections_late_listing_is_not_its_successors() {
    let mut config = McpConfig::default();
    config.pool.max_connections = 1;
    let orchestrator = Arc::new(McpOrchestrator::new(config).await.unwrap());
    let format_registry = FormatRegistry::new();
    let refusing = Arc::new(AtomicBool::new(false));
    let arrived = Arc::new(Notify::new());
    let hold = Arc::new(Hold {
        holding: AtomicBool::new(true),
        release: Notify::new(),
    });
    let url = serve_local_mcp_server(LocalServer {
        tools: Some(&["echo"]),
        refusing: Some(Arc::clone(&refusing)),
        arrived: Some(Arc::clone(&arrived)),
        hold: Some(Arc::clone(&hold)),
        ..Default::default()
    })
    .await;
    let input = |label: &str, token: Option<&str>| McpServerInput {
        label: label.to_string(),
        url: Some(url.clone()),
        authorization: token.map(str::to_string),
        headers: HashMap::new(),
        allowed_tools: None,
    };
    let item_error = |bindings: Vec<McpServerBinding>| {
        let label = bindings.first().expect("one binding").label.clone();
        list_item_error(&orchestrator, bindings, &label)
    };

    let (first_input, evicting_input, second_input) = (
        [input("first", None)],
        [input("other", Some("other-token"))],
        [input("second", None)],
    );
    let (first, second) = tokio::join!(
        connect_mcp_servers(&orchestrator, &format_registry, &first_input),
        async {
            tokio::time::timeout(Duration::from_secs(10), arrived.notified())
                .await
                .expect("the first connection's tools/list reaches the server");
            hold.holding.store(false, Ordering::SeqCst);
            refusing.store(true, Ordering::SeqCst);
            connect_mcp_servers(&orchestrator, &format_registry, &evicting_input).await;
            let second = connect_mcp_servers(&orchestrator, &format_registry, &second_input).await;
            hold.release.notify_one();
            second
        }
    );
    assert_eq!(item_error(first), None, "the first connection listed");
    assert!(
        item_error(second).is_some_and(|error| error.is_string()),
        "the second connection's listing was refused"
    );

    let next_input = [input("next", None)];
    let next = connect_mcp_servers(&orchestrator, &format_registry, &next_input).await;
    assert!(
        item_error(next).is_some_and(|error| error.is_string()),
        "the evicted connection's listing is not the pooled connection's record"
    );
}

#[tokio::test]
async fn a_server_url_bound_under_two_labels_is_two_bindings_and_two_list_items() {
    let (orchestrator, format_registry) = create_test_orchestrator_no_builtin().await;
    let url = serve_local_mcp_server(LocalServer {
        tools: Some(&["echo", "big"]),
        ..Default::default()
    })
    .await;
    let inputs = [
        McpServerInput {
            label: "conf".to_string(),
            url: Some(url.clone()),
            authorization: None,
            headers: HashMap::new(),
            allowed_tools: None,
        },
        McpServerInput {
            label: "conf-b".to_string(),
            url: Some(url),
            authorization: None,
            headers: HashMap::new(),
            allowed_tools: Some(vec!["echo".to_string()]),
        },
    ];

    let bindings = connect_mcp_servers(&orchestrator, &format_registry, &inputs).await;
    assert_eq!(
        bindings
            .iter()
            .map(|b| b.label.as_str())
            .collect::<Vec<_>>(),
        ["conf", "conf-b"],
        "one binding per label"
    );
    assert_eq!(bindings[0].server_key, bindings[1].server_key);
    assert_eq!(
        bindings[1].allowed_tools.as_deref(),
        Some(&["echo".to_string()][..])
    );

    let session = McpToolSession::new(&orchestrator, bindings, "test-request");
    let mut output = Vec::new();
    openai_bridge::inject_client_visible_mcp_output_items(
        &session,
        &mut output,
        Vec::new(),
        &HashSet::new(),
    );
    let lists: Vec<(&str, Vec<&str>)> = output
        .iter()
        .filter_map(|item| match item {
            ResponseOutputItem::McpListTools {
                server_label,
                tools,
                ..
            } => {
                let mut names: Vec<&str> = tools.iter().map(|t| t.name.as_str()).collect();
                names.sort_unstable();
                Some((server_label.as_str(), names))
            }
            _ => None,
        })
        .collect();
    assert_eq!(
        lists,
        [("conf", vec!["big", "echo"]), ("conf-b", vec!["echo"])]
    );
}

#[tokio::test]
async fn a_builtin_server_registered_after_start_up_is_found_by_its_type() {
    let builtin = |name: &str, url: String| McpServerConfig {
        name: name.to_string(),
        transport: McpTransport::Streamable {
            url,
            token: None,
            headers: HashMap::new(),
        },
        proxy: None,
        required: false,
        tools: None,
        builtin_type: Some(BuiltinToolType::WebSearchPreview),
        builtin_tool_name: Some("echo".to_string()),
        internal: false,
    };
    let orchestrator = McpOrchestrator::new(McpConfig::default()).await.unwrap();
    let found = || orchestrator.find_builtin_server(BuiltinToolType::WebSearchPreview);
    assert_eq!(found(), None);

    for name in ["first", "second"] {
        let url = serve_local_mcp_server(LocalServer::default()).await;
        orchestrator
            .connect_static_server(&builtin(name, url))
            .await
            .expect("the server connects");
    }
    assert_eq!(found(), Some(("first".to_string(), "echo".to_string())));

    orchestrator.shutdown().await;
    assert_eq!(found(), None);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_refreshed_listing_is_published_before_its_success_is() {
    let names: &'static [&'static str] = (0..2000)
        .map(|n| &*format!("tool-{n}").leak())
        .collect::<Vec<_>>()
        .leak();
    let refusing = Arc::new(AtomicBool::new(true));
    let changed = Arc::new(Notify::new());
    let url = serve_local_mcp_server(LocalServer {
        tools: Some(names),
        refusing: Some(Arc::clone(&refusing)),
        changed: Some(Arc::clone(&changed)),
        ..Default::default()
    })
    .await;
    let orchestrator = Arc::new(McpOrchestrator::new(McpConfig::default()).await.unwrap());
    orchestrator
        .connect_static_server(&McpServerConfig {
            name: "conf".to_string(),
            transport: McpTransport::Streamable {
                url,
                token: None,
                headers: HashMap::new(),
            },
            proxy: None,
            required: false,
            tools: None,
            builtin_type: None,
            builtin_tool_name: None,
            internal: false,
        })
        .await
        .expect("the server connects");
    assert!(
        orchestrator.list_error_for_server("conf").is_some(),
        "the first listing was refused"
    );

    let (spinning, spins) = oneshot::channel();
    let reader = tokio::task::spawn_blocking({
        let orchestrator = Arc::clone(&orchestrator);
        move || {
            let _ = spinning.send(());
            let end = std::time::Instant::now() + Duration::from_secs(10);
            while std::time::Instant::now() < end {
                if orchestrator.list_error_for_server("conf").is_none() {
                    let conf = ["conf".to_string()];
                    return Some(orchestrator.list_tools_for_servers(&conf).len());
                }
            }
            None
        }
    });
    spins.await.expect("the reader runs");
    refusing.store(false, Ordering::SeqCst);
    changed.notify_one();
    assert_eq!(
        reader.await.expect("the reader ends"),
        Some(names.len()),
        "what a reader finds once the listing error is gone (None: no refresh in ten seconds)"
    );
}

#[tokio::test]
async fn a_refresh_drops_the_tool_the_server_no_longer_lists() {
    let relisted = Arc::new(AtomicBool::new(false));
    let changed = Arc::new(Notify::new());
    let arrived = Arc::new(Notify::new());
    let url = serve_local_mcp_server(LocalServer {
        tools: Some(&["gone", "kept"]),
        relisted: Some(Arc::clone(&relisted)),
        changed: Some(Arc::clone(&changed)),
        arrived: Some(Arc::clone(&arrived)),
        ..Default::default()
    })
    .await;
    let alias = |name: &str| ToolConfig {
        alias: Some(name.to_string()),
        ..Default::default()
    };
    let orchestrator = Arc::new(McpOrchestrator::new(McpConfig::default()).await.unwrap());
    orchestrator
        .connect_static_server(&McpServerConfig {
            name: "conf".to_string(),
            transport: McpTransport::Streamable {
                url,
                token: None,
                headers: HashMap::new(),
            },
            proxy: None,
            required: false,
            tools: Some(HashMap::from([
                ("gone".to_string(), alias("gone_alias")),
                ("kept".to_string(), alias("kept_alias")),
            ])),
            builtin_type: None,
            builtin_tool_name: None,
            internal: false,
        })
        .await
        .expect("the server connects");
    arrived.notified().await;
    orchestrator
        .register_alias("kept_too", "conf", "kept", None)
        .expect("the kept tool is listed");
    let inventory = orchestrator.tool_inventory();
    let described = |name: &str| {
        inventory
            .get_tool_or_alias(name)
            .and_then(|(_, tool)| tool.description.map(|text| text.into_owned()))
    };
    assert_eq!(described("gone_alias").as_deref(), Some("the gone tool"));
    assert_eq!(described("kept_too").as_deref(), Some("the kept tool"));

    relisted.store(true, Ordering::SeqCst);
    // The second refresh's listing reaches the server only after the first's write-back.
    for _ in 0..2 {
        changed.notify_one();
        tokio::time::timeout(Duration::from_secs(10), arrived.notified())
            .await
            .expect("a refresh's listing reaches the server");
    }

    assert!(inventory.get_entry("conf", "gone").is_none());
    assert!(inventory.resolve_alias("gone_alias").is_none());
    assert_eq!(described("gone_alias"), None);
    for name in ["kept", "kept_alias", "kept_too"] {
        assert_eq!(
            described(name).as_deref(),
            Some("the kept tool, relisted"),
            "the description under {name} after the refresh"
        );
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_refresh_keeps_the_tools_both_listings_hold() {
    let names: &'static [&'static str] = (0..2000)
        .map(|n| &*format!("tool-{n}").leak())
        .collect::<Vec<_>>()
        .leak();
    let changed = Arc::new(Notify::new());
    let arrived = Arc::new(Notify::new());
    let url = serve_local_mcp_server(LocalServer {
        tools: Some(names),
        changed: Some(Arc::clone(&changed)),
        arrived: Some(Arc::clone(&arrived)),
        ..Default::default()
    })
    .await;
    let orchestrator = Arc::new(McpOrchestrator::new(McpConfig::default()).await.unwrap());
    orchestrator
        .connect_static_server(&McpServerConfig {
            name: "conf".to_string(),
            transport: McpTransport::Streamable {
                url,
                token: None,
                headers: HashMap::new(),
            },
            proxy: None,
            required: false,
            tools: None,
            builtin_type: None,
            builtin_tool_name: None,
            internal: false,
        })
        .await
        .expect("the server connects");
    arrived.notified().await;

    let (spinning, spins) = oneshot::channel();
    let stop = Arc::new(AtomicBool::new(false));
    let reader = tokio::task::spawn_blocking({
        let (orchestrator, stop) = (Arc::clone(&orchestrator), Arc::clone(&stop));
        move || {
            let conf = ["conf".to_string()];
            let mut fewest = orchestrator.list_tools_for_servers(&conf).len();
            let _ = spinning.send(());
            // Its own end: were a wait below to time out, a reader still
            // looping would hold the runtime open and hang the test.
            let end = std::time::Instant::now() + Duration::from_secs(30);
            while !stop.load(Ordering::SeqCst) && std::time::Instant::now() < end {
                fewest = fewest.min(orchestrator.list_tools_for_servers(&conf).len());
            }
            fewest
        }
    });
    spins.await.expect("the reader runs");
    for _ in 0..2 {
        changed.notify_one();
        tokio::time::timeout(Duration::from_secs(10), arrived.notified())
            .await
            .expect("a refresh's listing reaches the server");
    }
    stop.store(true, Ordering::SeqCst);
    assert_eq!(
        reader.await.expect("the reader ends"),
        names.len(),
        "the fewest tools a reader found through a refresh"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_refreshed_tool_keeps_its_argument_mapping() {
    let names: &'static [&'static str] = (0..2000)
        .map(|n| &*format!("tool-{n}").leak())
        .collect::<Vec<_>>()
        .leak();
    let changed = Arc::new(Notify::new());
    let arrived = Arc::new(Notify::new());
    let url = serve_local_mcp_server(LocalServer {
        tools: Some(names),
        changed: Some(Arc::clone(&changed)),
        arrived: Some(Arc::clone(&arrived)),
        ..Default::default()
    })
    .await;
    let with_mapping = || ToolConfig {
        arg_mapping: Some(smg_mcp::ArgMappingConfig {
            defaults: HashMap::from([("limit".to_string(), json!(5))]),
            ..Default::default()
        }),
        ..Default::default()
    };
    let orchestrator = Arc::new(McpOrchestrator::new(McpConfig::default()).await.unwrap());
    orchestrator
        .connect_static_server(&McpServerConfig {
            name: "conf".to_string(),
            transport: McpTransport::Streamable {
                url,
                token: None,
                headers: HashMap::new(),
            },
            proxy: None,
            required: false,
            tools: Some(
                names
                    .iter()
                    .map(|name| (name.to_string(), with_mapping()))
                    .collect(),
            ),
            builtin_type: None,
            builtin_tool_name: None,
            internal: false,
        })
        .await
        .expect("the server connects");
    arrived.notified().await;

    let (spinning, spins) = oneshot::channel();
    let stop = Arc::new(AtomicBool::new(false));
    let reader = tokio::task::spawn_blocking({
        let (orchestrator, stop) = (Arc::clone(&orchestrator), Arc::clone(&stop));
        move || {
            let inventory = orchestrator.tool_inventory();
            let mapped = || {
                inventory
                    .get_entry("conf", names[0])
                    .is_some_and(|entry| entry.arg_mapping.is_some())
            };
            let mut always = mapped();
            let _ = spinning.send(());
            let end = std::time::Instant::now() + Duration::from_secs(30);
            while !stop.load(Ordering::SeqCst) && std::time::Instant::now() < end {
                always &= mapped();
            }
            always
        }
    });
    spins.await.expect("the reader runs");
    for _ in 0..2 {
        changed.notify_one();
        tokio::time::timeout(Duration::from_secs(10), arrived.notified())
            .await
            .expect("a refresh's listing reaches the server");
    }
    stop.store(true, Ordering::SeqCst);
    assert!(
        reader.await.expect("the reader ends"),
        "a reader found the tool with its argument mapping at every read through a refresh"
    );
}

async fn reached(signal: &Notify, step: &str) {
    tokio::time::timeout(Duration::from_secs(10), signal.notified())
        .await
        .expect(step);
}

async fn orchestrator_connected_to(url: String) -> Arc<McpOrchestrator> {
    let orchestrator = Arc::new(McpOrchestrator::new(McpConfig::default()).await.unwrap());
    orchestrator
        .connect_static_server(&McpServerConfig {
            name: "conf".to_string(),
            transport: McpTransport::Streamable {
                url,
                token: None,
                headers: HashMap::new(),
            },
            proxy: None,
            required: false,
            tools: None,
            builtin_type: None,
            builtin_tool_name: None,
            internal: false,
        })
        .await
        .expect("the server connects");
    orchestrator
}

async fn call_on_conf(orchestrator: &McpOrchestrator, tool: &str) -> bool {
    let conf = McpServerBinding {
        label: "conf".to_string(),
        server_key: "conf".to_string(),
        allowed_tools: None,
        list_error: None,
        pool_key: None,
    };
    McpToolSession::new(orchestrator, vec![conf], "test-request")
        .execute_tool(ToolExecutionInput {
            call_id: "call-1".to_string(),
            tool_name: tool.to_string(),
            arguments: json!({}),
        })
        .await
        .is_error
}

#[tokio::test]
async fn a_recovery_keeps_the_tools_until_its_listing_is_in() {
    let arrived = Arc::new(Notify::new());
    let hold = Arc::new(Hold::default());
    let url = serve_local_mcp_server(LocalServer {
        tools: Some(&["echo"]),
        arrived: Some(Arc::clone(&arrived)),
        hold: Some(Arc::clone(&hold)),
        drops_calls: true,
        ..Default::default()
    })
    .await;
    let orchestrator = orchestrator_connected_to(url).await;
    arrived.notified().await;
    hold.holding.store(true, Ordering::SeqCst);

    let conf = ["conf".to_string()];
    let (dropped, read) = tokio::join!(call_on_conf(&orchestrator, "echo"), async {
        reached(&arrived, "the dropped call's recovery lists again").await;
        let read = (
            orchestrator.list_error_for_server("conf"),
            orchestrator.list_tools_for_servers(&conf).len(),
        );
        hold.holding.store(false, Ordering::SeqCst);
        hold.release.notify_one();
        read
    });
    assert!(dropped, "the call the server dropped fails");
    assert_eq!(
        read,
        (None, 1),
        "the listing error and the tools a request reads while the recovery lists"
    );
    assert_eq!(
        orchestrator.list_tools_for_servers(&conf).len(),
        1,
        "the tools after the recovery"
    );
}

#[tokio::test]
async fn a_dropped_connections_refresh_does_not_stand_over_the_recovery() {
    let moment = Arc::new(AtomicUsize::new(0));
    let changed = Arc::new(Notify::new());
    let gate = Arc::new(Gate::default());
    let url = serve_local_mcp_server(LocalServer {
        tools: Some(&["echo"]),
        changed: Some(Arc::clone(&changed)),
        numbered: Some(Arc::clone(&moment)),
        prompts_gate: Some(Arc::clone(&gate)),
        drops_calls: true,
        ..Default::default()
    })
    .await;
    let orchestrator = orchestrator_connected_to(url).await;
    let conf = ["conf".to_string()];
    let names = || -> Vec<String> {
        orchestrator
            .list_tools_for_servers(&conf)
            .iter()
            .map(|tool| tool.tool_name().to_string())
            .collect()
    };
    assert_eq!(names(), ["echo-0"], "the first load's listing");

    gate.hold.holding.store(true, Ordering::SeqCst);
    moment.store(1, Ordering::SeqCst);
    changed.notify_one();
    reached(&gate.arrived, "the refresh reaches its prompts listing").await;

    moment.store(2, Ordering::SeqCst);
    let (dropped, ()) = tokio::join!(call_on_conf(&orchestrator, "echo-0"), async {
        reached(&gate.arrived, "the recovery reaches its prompts listing").await;
        gate.hold.release.notify_one();
        tokio::time::timeout(Duration::from_secs(10), async {
            while names() != ["echo-1"] {
                tokio::task::yield_now().await;
            }
        })
        .await
        .expect("the refresh writes back while the entry holds its connection");
        gate.hold.release.notify_one();
    });
    assert!(dropped, "the call the server dropped fails");
    assert_eq!(
        names(),
        ["echo-2"],
        "the recovery's listing stands, not the dropped connection's"
    );
}

async fn orchestrator_holding_conf_static() -> (Arc<McpOrchestrator>, FormatRegistry) {
    let url = serve_local_mcp_server(LocalServer {
        tools: Some(&["echo"]),
        ..Default::default()
    })
    .await;
    let config = McpConfig {
        servers: vec![McpServerConfig {
            name: "conf-static".to_string(),
            transport: McpTransport::Streamable {
                url,
                token: None,
                headers: HashMap::new(),
            },
            proxy: None,
            required: false,
            tools: None,
            builtin_type: None,
            builtin_tool_name: None,
            internal: false,
        }],
        pool: Default::default(),
        proxy: None,
        warmup: Vec::new(),
        inventory: Default::default(),
        policy: Default::default(),
    };
    let orchestrator = Arc::new(McpOrchestrator::new(config).await.unwrap());
    let format_registry = FormatRegistry::new();
    (orchestrator, format_registry)
}

#[tokio::test]
async fn a_label_without_a_server_url_binds_only_a_configured_server() {
    let (orchestrator, format_registry) = orchestrator_holding_conf_static().await;
    let label_only = |label: &str| McpServerInput {
        label: label.to_string(),
        url: None,
        authorization: None,
        headers: HashMap::new(),
        allowed_tools: None,
    };

    let bindings = connect_mcp_servers(
        &orchestrator,
        &format_registry,
        &[label_only("conf-static")],
    )
    .await;
    assert_eq!(
        bindings.len(),
        1,
        "the configured server binds: {bindings:?}"
    );
    assert_eq!(bindings[0].server_key, "conf-static");
    let session = McpToolSession::new(&orchestrator, bindings, "test-request");
    assert_eq!(session.list_tools_for_server("conf-static").len(), 1);

    let bindings =
        connect_mcp_servers(&orchestrator, &format_registry, &[label_only("conf")]).await;
    assert!(
        bindings.is_empty(),
        "no configured server is named conf: {bindings:?}"
    );
}

#[tokio::test]
async fn an_mcp_tool_that_binds_nothing_is_refused_before_the_forward() {
    let (orchestrator, format_registry) = orchestrator_holding_conf_static().await;
    let mcp = |label: &str| -> ResponseTool {
        serde_json::from_value(json!({"type": "mcp", "server_label": label}))
            .expect("an mcp tool with no server_url")
    };

    let refused = ensure_request_mcp_routing(&orchestrator, &format_registry, &[mcp("conf")]).await;
    let response = refused.expect_err("a lone unknown label is refused");
    assert_eq!(response.status(), StatusCode::FAILED_DEPENDENCY);
    assert!(error::is_client_fault(&response));
    let body = axum::body::to_bytes(response.into_body(), usize::MAX)
        .await
        .expect("the refusal's body");
    let body: Value = serde_json::from_slice(&body).expect("a JSON error");
    assert_eq!(body["error"]["code"], "connect_mcp_server_failed");
    assert_eq!(
        body["error"]["message"],
        "Failed to connect to MCP servers. Check server_url and authorization, or that a \
             server_label without server_url names a configured server."
    );

    let routed = ensure_request_mcp_routing(
        &orchestrator,
        &format_registry,
        &[mcp("conf"), mcp("conf-static")],
    )
    .await
    .expect("the configured server routes the request");
    let bindings = routed.expect("one binding");
    assert_eq!(bindings.len(), 1, "{bindings:?}");
    assert_eq!(bindings[0].server_key, "conf-static");
}

#[tokio::test]
async fn failed_optional_static_server_is_not_client_fault_while_unknown_label_is() {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind loopback listener");
    let port = listener.local_addr().expect("listener addr").port();
    let config = McpConfig {
        servers: vec![McpServerConfig {
            name: "optional-down".to_string(),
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
        }],
        pool: Default::default(),
        proxy: None,
        warmup: Vec::new(),
        inventory: Default::default(),
        policy: Default::default(),
    };
    let accept = async {
        while let Ok((stream, _)) = listener.accept().await {
            drop(stream);
        }
        std::future::pending().await
    };
    let orchestrator = Arc::new(
        tokio::select! {
            res = McpOrchestrator::new(config) => res,
            res = accept => res,
        }
        .expect("optional static server failure still initializes orchestrator"),
    );
    assert!(!orchestrator.has_static_server("optional-down"));
    let format_registry = FormatRegistry::new();

    let optional_tool: ResponseTool =
        serde_json::from_value(json!({"type": "mcp", "server_label": "optional-down"}))
            .expect("label-only mcp tool");
    let optional_resp =
        ensure_request_mcp_routing(&orchestrator, &format_registry, &[optional_tool])
            .await
            .expect_err("unconnected optional server returns 424");
    assert_eq!(optional_resp.status(), StatusCode::FAILED_DEPENDENCY);
    assert!(
        !error::is_client_fault(&optional_resp),
        "configured but unconnected static server must stay a dependency failure"
    );

    orchestrator.note_configured_static_servers(["retrying-static".to_string()]);
    let retrying_tool: ResponseTool =
        serde_json::from_value(json!({"type": "mcp", "server_label": "retrying-static"}))
            .expect("label-only retrying mcp tool");
    let retrying_resp =
        ensure_request_mcp_routing(&orchestrator, &format_registry, &[retrying_tool])
            .await
            .expect_err("retrying static server returns 424");
    assert_eq!(retrying_resp.status(), StatusCode::FAILED_DEPENDENCY);
    assert!(
        !error::is_client_fault(&retrying_resp),
        "retrying configured static server must stay a dependency failure"
    );

    let unknown_tool: ResponseTool =
        serde_json::from_value(json!({"type": "mcp", "server_label": "typo"}))
            .expect("unknown label-only mcp tool");
    let unknown_resp = ensure_request_mcp_routing(&orchestrator, &format_registry, &[unknown_tool])
        .await
        .expect_err("unknown label returns 424");
    assert_eq!(unknown_resp.status(), StatusCode::FAILED_DEPENDENCY);
    assert!(error::is_client_fault(&unknown_resp));
}

#[tokio::test]
async fn removed_sse_server_url_is_marked_client_fault() {
    let (orchestrator, format_registry) = orchestrator_holding_conf_static().await;
    for label in ["deepwiki", "conf-static"] {
        let sse_tool: ResponseTool = serde_json::from_value(json!({
            "type": "mcp",
            "server_label": label,
            "server_url": "https://example.com/sse"
        }))
        .expect("sse mcp tool");
        let sse_resp = ensure_request_mcp_routing(&orchestrator, &format_registry, &[sse_tool])
            .await
            .expect_err("removed SSE server_url returns 424");
        assert_eq!(sse_resp.status(), StatusCode::FAILED_DEPENDENCY);
        assert!(
            error::is_client_fault(&sse_resp),
            "undialed https /sse URL must be marked client fault (label={label})"
        );
    }
}

#[tokio::test]
async fn sse_classification_checks_url_path_not_hostname_or_query() {
    for url in [
        "https://sse.example.com/mcp",
        "https://example.com/mcp?redirect=/sse",
        "https://example.com/mcp#/sse",
        "https://sse:secret@example.com/mcp",
        "https://example.com/sse-proxy/mcp",
    ] {
        assert!(
            dials_server_url(url),
            "streamable HTTP URL must be dialed ({url})"
        );
    }
    for url in [
        "https://example.com/sse",
        "https://example.com/v1/sse",
        "https://example.com/sse/",
        "https://example.com/sse?token=1",
        "wss://example.com/mcp",
        "https://example.com:65536/sse",
        "https://my server/mcp",
        "https://",
    ] {
        assert!(
            !dials_server_url(url),
            "undialed URL must not be marked dialable ({url})"
        );
    }

    let local_url = serve_local_mcp_server(LocalServer {
        tools: Some(&["echo"]),
        ..Default::default()
    })
    .await;
    let (plain_orchestrator, format_registry) = create_test_orchestrator_no_builtin().await;
    let query_sse_tool: ResponseTool = serde_json::from_value(json!({
        "type": "mcp",
        "server_label": "query-sse",
        "server_url": format!("{local_url}?redirect=/sse")
    }))
    .expect("mcp tool with /sse in query");
    let bindings =
        ensure_request_mcp_routing(&plain_orchestrator, &format_registry, &[query_sse_tool])
            .await
            .expect("streamable HTTP endpoint with /sse in query must bind")
            .expect("one binding");
    assert_eq!(bindings.len(), 1);

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind loopback proxy listener");
    let port = listener.local_addr().expect("listener addr").port();
    let proxy_url = format!("http://127.0.0.1:{port}");
    let proxy_orchestrator = Arc::new(
        McpOrchestrator::new(McpConfig {
            servers: vec![],
            pool: Default::default(),
            proxy: Some(McpProxyConfig {
                http: Some(proxy_url.clone()),
                https: Some(proxy_url),
                no_proxy: None,
                username: None,
                password: None,
            }),
            warmup: Vec::new(),
            inventory: Default::default(),
            policy: Default::default(),
        })
        .await
        .expect("proxy mcp orchestrator"),
    );

    let dials = AtomicUsize::new(0);
    for url in [
        "https://sse.example.com/mcp",
        "https://example.com/mcp?redirect=/sse",
    ] {
        dials.store(0, Ordering::SeqCst);
        let tool: ResponseTool = serde_json::from_value(json!({
            "type": "mcp",
            "server_label": "streamable",
            "server_url": url
        }))
        .expect("streamable mcp tool");
        let tools = [tool];
        let accept = async {
            while let Ok((stream, _)) = listener.accept().await {
                dials.fetch_add(1, Ordering::SeqCst);
                drop(stream);
            }
            std::future::pending().await
        };
        let resp = tokio::select! {
            res = ensure_request_mcp_routing(&proxy_orchestrator, &format_registry, &tools) => res,
            res = accept => res,
        }
        .expect_err("failed streamable dial returns 424");
        assert_eq!(resp.status(), StatusCode::FAILED_DEPENDENCY, "{url}");
        assert!(
            !error::is_client_fault(&resp),
            "streamable HTTP URL must stay a dependency failure ({url})"
        );
        assert!(
            dials.load(Ordering::SeqCst) > 0,
            "streamable HTTP URL must be dialed ({url})"
        );
    }

    for url in [
        "https://example.com/sse",
        "https://example.com/v1/sse",
        "https://example.com/sse/",
        "https://example.com/sse?token=1",
        "wss://example.com/mcp",
        "https://example.com:65536/sse",
        "https://my server/mcp",
        "https://",
    ] {
        dials.store(0, Ordering::SeqCst);
        let tool: ResponseTool = serde_json::from_value(json!({
            "type": "mcp",
            "server_label": "undialed",
            "server_url": url
        }))
        .expect("undialed mcp tool");
        let tools = [tool];
        let accept = async {
            while let Ok((stream, _)) = listener.accept().await {
                dials.fetch_add(1, Ordering::SeqCst);
                drop(stream);
            }
            std::future::pending().await
        };
        let resp = tokio::select! {
            res = ensure_request_mcp_routing(&proxy_orchestrator, &format_registry, &tools) => res,
            res = accept => res,
        }
        .expect_err("undialed server_url returns 424");
        assert_eq!(resp.status(), StatusCode::FAILED_DEPENDENCY, "{url}");
        assert!(
            error::is_client_fault(&resp),
            "undialed URL must be marked client fault ({url})"
        );
        assert_eq!(
            dials.load(Ordering::SeqCst),
            0,
            "undialed URL must not open a network connection ({url})"
        );
    }
}

#[tracing_test::traced_test]
#[tokio::test]
async fn a_server_url_of_another_scheme_is_ignored_and_not_shown() {
    let (orchestrator, format_registry) = create_test_orchestrator_no_builtin().await;
    let inputs = [McpServerInput {
        label: "tools".to_string(),
        url: Some("wss://user:secret@127.0.0.1:1/sse".to_string()),
        authorization: None,
        headers: HashMap::new(),
        allowed_tools: None,
    }];

    let bindings = connect_mcp_servers(&orchestrator, &format_registry, &inputs).await;

    assert!(!logs_contain("secret"));
    assert!(bindings.is_empty());
    assert!(logs_contain(
        "Ignoring an MCP server_url that does not start with http:// or https://"
    ));
}

#[tracing_test::traced_test]
#[tokio::test]
async fn no_warning_of_an_unbound_server_shows_a_credential_or_the_servers_words() {
    const DENIED: &str = "denied for /mcp?api_key=s3cret";
    const RPC_ERROR: &str =
        r#"{"jsonrpc":"2.0","id":0,"error":{"code":-32600,"message":"no key s3cret"}}"#;
    let (refused, refused_too) = (RefusedAddress::reserve(), RefusedAddress::reserve());
    let (port, other_port) = (refused.port(), refused_too.port());
    let denies = answering(401, DENIED, false).await;
    let errs = answering(200, RPC_ERROR, false).await;
    let (orchestrator, format_registry) = create_test_orchestrator_no_builtin().await;
    let long_key = format!("sk-{}", "a".repeat(64));

    let mut missing = Vec::new();
    for (label, url, warning) in [
        (
            "tools",
            Some(format!(
                "http://user:s3cret@127.0.0.1:{port}/s3cret/mcp?api_key=s3cret#s3cret"
            )),
            format!("http://127.0.0.1:{port}: Connection failed: streamable: no answer: connection refused"),
        ),
        (
            "tools",
            Some(format!("http://user:s3cret@{denies}/mcp")),
            format!("http://{denies}: Connection failed: streamable: HTTP 401"),
        ),
        (
            "tools",
            Some(format!("https://user:s3cret@{denies}/mcp")),
            format!("https://{denies}: Connection failed: streamable: the TLS handshake failed"),
        ),
        (
            "tools",
            Some("http://user:s3cret@no-such-host.invalid/mcp".to_string()),
            "http://no-such-host.invalid: Connection failed: streamable: the host was not found"
                .to_string(),
        ),
        (
            "tools",
            Some(format!("http://{errs}/mcp?api_key=s3cret")),
            format!("http://{errs}: Connection failed: streamable: JSON-RPC error -32600"),
        ),
        // The backslash ends the authority: the password stands in the path.
        (
            "tools",
            Some(format!("http://127.0.0.1:{other_port}\\alice:s3cret@host/mcp")),
            format!("http://127.0.0.1:{other_port}: Connection failed: streamable: no answer"),
        ),
        (
            "user:s3cret@h",
            Some("https:///user:s3cret@mcp.example.com/sse?q={s3cret}".to_string()),
            "https://mcp.example.com: Transport error: server 'unnamed'".to_string(),
        ),
        (
            "mF_9.B5f-4.1JqM",
            Some("https://sse.example.com/sse".to_string()),
            "https://sse.example.com: Transport error: server 'unnamed'".to_string(),
        ),
        (
            long_key.as_str(),
            Some("https://long-key.example.com/sse".to_string()),
            "https://long-key.example.com: Transport error: server 'unnamed'".to_string(),
        ),
        (
            "tools",
            Some("https://user:s3cret/@mcp.example.com/mcp".to_string()),
            "Ignoring malformed MCP server_url: invalid port number".to_string(),
        ),
        (
            "https://h/s3cret/mcp",
            None,
            "Ignoring MCP tool 'unnamed'".to_string(),
        ),
        (
            "tools",
            Some("https:/user:s3cret@mcp.example.com/s3cret/mcp".to_string()),
            "Ignoring an MCP server_url that does not start with http:// or https://".to_string(),
        ),
    ] {
        let input = McpServerInput {
            label: label.to_string(),
            url,
            authorization: None,
            headers: HashMap::new(),
            allowed_tools: None,
        };
        let bindings = connect_mcp_servers(&orchestrator, &format_registry, &[input]).await;
        assert!(bindings.is_empty());
        if !logs_contain(&warning) {
            missing.push(warning);
        }
    }
    assert!(missing.is_empty(), "not logged: {missing:#?}");
    assert!(!logs_contain("s3cret"));
    assert!(!logs_contain("mF_9.B5f-4.1JqM"));
    assert!(!logs_contain(&long_key));
}

#[tracing_test::traced_test]
#[tokio::test]
async fn a_malformed_server_url_is_ignored_without_selecting_transport() {
    let (orchestrator, format_registry) = create_test_orchestrator_no_builtin().await;
    let inputs = [
        McpServerInput {
            label: "bad-port".to_string(),
            url: Some("https://example.com:65536/sse".to_string()),
            authorization: None,
            headers: HashMap::new(),
            allowed_tools: None,
        },
        McpServerInput {
            label: "bad-host".to_string(),
            url: Some("https://user:secret@my server/mcp".to_string()),
            authorization: None,
            headers: HashMap::new(),
            allowed_tools: None,
        },
    ];

    let bindings = connect_mcp_servers(&orchestrator, &format_registry, &inputs).await;

    assert!(bindings.is_empty());
    assert!(!logs_contain("secret"));
    assert!(!logs_contain("Failed to connect MCP server"));
    assert!(logs_contain(
        "Ignoring malformed MCP server_url: invalid port number"
    ));
    assert!(logs_contain(
        "Ignoring malformed MCP server_url: invalid international domain name"
    ));
}

#[tokio::test]
async fn the_gateway_manages_explicit_mcp_tools_but_only_configured_builtins() {
    let (configured, _) = create_test_orchestrator_with_builtin().await;
    let (plain, _) = create_test_orchestrator_no_builtin().await;
    let search = ResponseTool::WebSearchPreview(WebSearchPreviewTool::default());
    let explicit = serde_json::from_value(json!({"type":"mcp", "server_label":"docs"})).unwrap();
    let function =
        serde_json::from_value(json!({"type":"function", "name":"lookup", "parameters":{}}))
            .unwrap();

    assert!(is_gateway_managed(&plain, &explicit));
    assert!(!is_gateway_managed(&plain, &search));
    assert!(is_gateway_managed(&configured, &search));
    assert!(!is_gateway_managed(&configured, &function));
}

#[tokio::test]
async fn test_collect_builtin_routing_with_configured_server() {
    let (orchestrator, format_registry) = create_test_orchestrator_with_builtin().await;

    let tools = vec![ResponseTool::WebSearchPreview(
        WebSearchPreviewTool::default(),
    )];

    let routing = collect_builtin_routing(&orchestrator, &format_registry, Some(&tools));

    assert_eq!(routing.len(), 1);
    assert_eq!(routing[0].builtin_type, BuiltinToolType::WebSearchPreview);
    assert_eq!(routing[0].server_name, "search-server");
    assert_eq!(routing[0].tool_name, "web_search");
    assert_eq!(routing[0].response_format, ResponseFormat::WebSearchCall);
}

#[tokio::test]
async fn test_collect_builtin_routing_no_configured_server() {
    let (orchestrator, format_registry) = create_test_orchestrator_no_builtin().await;

    let tools = vec![ResponseTool::WebSearchPreview(
        WebSearchPreviewTool::default(),
    )];

    let routing = collect_builtin_routing(&orchestrator, &format_registry, Some(&tools));

    assert!(routing.is_empty());
}

#[tokio::test]
async fn test_collect_builtin_routing_ignores_mcp_tools() {
    let (orchestrator, format_registry) = create_test_orchestrator_with_builtin().await;

    let tools = vec![ResponseTool::Mcp(McpTool {
        server_url: Some("http://example.com/mcp".to_string()),
        authorization: None,
        headers: None,
        server_label: "mcp".to_string(),
        server_description: None,
        require_approval: None,
        allowed_tools: None,
        connector_id: None,
        defer_loading: None,
        allowed_callers: None,
        tunnel_id: None,
    })];

    let routing = collect_builtin_routing(&orchestrator, &format_registry, Some(&tools));

    assert!(routing.is_empty());
}

#[tokio::test]
async fn test_collect_builtin_routing_ignores_function_tools() {
    let (orchestrator, format_registry) = create_test_orchestrator_with_builtin().await;

    let tools = vec![ResponseTool::Function(FunctionTool {
        function: Function {
            name: "dummy".to_string(),
            description: None,
            parameters: Some(json!({})),
            strict: None,
            extra: Default::default(),
        },
    })];

    let routing = collect_builtin_routing(&orchestrator, &format_registry, Some(&tools));

    assert!(routing.is_empty());
}

#[tokio::test]
async fn test_collect_builtin_routing_none_tools() {
    let (orchestrator, format_registry) = create_test_orchestrator_no_builtin().await;

    let routing = collect_builtin_routing(&orchestrator, &format_registry, None);

    assert!(routing.is_empty());
}

#[tokio::test]
async fn test_collect_builtin_routing_multiple_builtin_tools() {
    let mut web_search_tools = HashMap::new();
    web_search_tools.insert(
        "web_search".to_string(),
        ToolConfig {
            response_format: Some(ResponseFormatConfig::WebSearchCall),
            ..Default::default()
        },
    );

    let mut code_interp_tools = HashMap::new();
    code_interp_tools.insert(
        "run_code".to_string(),
        ToolConfig {
            response_format: Some(ResponseFormatConfig::CodeInterpreterCall),
            ..Default::default()
        },
    );

    let config = McpConfig {
        servers: vec![
            McpServerConfig {
                name: "search-server".to_string(),
                transport: McpTransport::Streamable {
                    url: "http://localhost:9999/search".to_string(),
                    token: None,
                    headers: HashMap::new(),
                },
                proxy: None,
                required: false,
                tools: Some(web_search_tools),
                builtin_type: Some(BuiltinToolType::WebSearchPreview),
                builtin_tool_name: Some("web_search".to_string()),
                internal: false,
            },
            McpServerConfig {
                name: "code-server".to_string(),
                transport: McpTransport::Streamable {
                    url: "http://localhost:9998/code".to_string(),
                    token: None,
                    headers: HashMap::new(),
                },
                proxy: None,
                required: false,
                tools: Some(code_interp_tools),
                builtin_type: Some(BuiltinToolType::CodeInterpreter),
                builtin_tool_name: Some("run_code".to_string()),
                internal: false,
            },
        ],
        pool: Default::default(),
        proxy: None,
        warmup: Vec::new(),
        inventory: Default::default(),
        policy: Default::default(),
    };

    let format_registry = FormatRegistry::new();
    for server in &config.servers {
        format_registry.populate_from_server_config(server);
    }
    let orchestrator = Arc::new(McpOrchestrator::new(config).await.unwrap());

    let tools = vec![
        ResponseTool::WebSearchPreview(WebSearchPreviewTool::default()),
        ResponseTool::CodeInterpreter(CodeInterpreterTool::default()),
    ];

    let routing = collect_builtin_routing(&orchestrator, &format_registry, Some(&tools));

    assert_eq!(routing.len(), 2);

    let web_routing = routing
        .iter()
        .find(|r| r.builtin_type == BuiltinToolType::WebSearchPreview)
        .expect("Should have web search routing");
    assert_eq!(web_routing.server_name, "search-server");
    assert_eq!(web_routing.tool_name, "web_search");
    assert_eq!(web_routing.response_format, ResponseFormat::WebSearchCall);

    let code_routing = routing
        .iter()
        .find(|r| r.builtin_type == BuiltinToolType::CodeInterpreter)
        .expect("Should have code interpreter routing");
    assert_eq!(code_routing.server_name, "code-server");
    assert_eq!(code_routing.tool_name, "run_code");
    assert_eq!(
        code_routing.response_format,
        ResponseFormat::CodeInterpreterCall
    );
}

#[tokio::test]
async fn test_collect_builtin_routing_image_generation() {
    let mut image_gen_tools = HashMap::new();
    image_gen_tools.insert(
        "generate_image".to_string(),
        ToolConfig {
            response_format: Some(ResponseFormatConfig::ImageGenerationCall),
            ..Default::default()
        },
    );

    let config = McpConfig {
        servers: vec![McpServerConfig {
            name: "image-server".to_string(),
            transport: McpTransport::Streamable {
                url: "http://localhost:9997/image".to_string(),
                token: None,
                headers: HashMap::new(),
            },
            proxy: None,
            required: false,
            tools: Some(image_gen_tools),
            builtin_type: Some(BuiltinToolType::ImageGeneration),
            builtin_tool_name: Some("generate_image".to_string()),
            internal: false,
        }],
        pool: Default::default(),
        proxy: None,
        warmup: Vec::new(),
        inventory: Default::default(),
        policy: Default::default(),
    };

    let format_registry = FormatRegistry::new();
    for server in &config.servers {
        format_registry.populate_from_server_config(server);
    }
    let orchestrator = Arc::new(McpOrchestrator::new(config).await.unwrap());

    let tools = vec![ResponseTool::ImageGeneration(ImageGenerationTool::default())];

    let routing = collect_builtin_routing(&orchestrator, &format_registry, Some(&tools));

    assert_eq!(routing.len(), 1);
    assert_eq!(routing[0].builtin_type, BuiltinToolType::ImageGeneration);
    assert_eq!(routing[0].server_name, "image-server");
    assert_eq!(routing[0].tool_name, "generate_image");
    assert_eq!(
        routing[0].response_format,
        ResponseFormat::ImageGenerationCall
    );
}

#[tokio::test]
async fn test_ensure_request_mcp_client_with_builtin_routing() {
    let (orchestrator, format_registry) = create_test_orchestrator_with_builtin().await;

    let tools = vec![ResponseTool::WebSearchPreview(
        WebSearchPreviewTool::default(),
    )];

    let result = ensure_request_mcp_client(&orchestrator, &format_registry, &tools).await;

    assert!(result.is_some());

    let mcp_servers = result.unwrap();
    assert_eq!(mcp_servers.len(), 1);

    assert_eq!(mcp_servers[0].label, "search-server");
    assert_eq!(mcp_servers[0].server_key, "search-server");
}

#[tokio::test]
async fn test_ensure_request_mcp_client_no_builtin_routing() {
    let (orchestrator, format_registry) = create_test_orchestrator_no_builtin().await;

    let tools = vec![ResponseTool::WebSearchPreview(
        WebSearchPreviewTool::default(),
    )];

    let result = ensure_request_mcp_client(&orchestrator, &format_registry, &tools).await;

    assert!(result.is_none());
}

#[tokio::test]
async fn test_ensure_request_mcp_client_function_tools_only() {
    let (orchestrator, format_registry) = create_test_orchestrator_with_builtin().await;

    let tools = vec![ResponseTool::Function(FunctionTool {
        function: Function {
            name: "dummy".to_string(),
            description: None,
            parameters: Some(json!({})),
            strict: None,
            extra: Default::default(),
        },
    })];

    let result = ensure_request_mcp_client(&orchestrator, &format_registry, &tools).await;

    assert!(result.is_none());
}

#[tokio::test]
async fn test_ensure_request_mcp_client_mixed_tools() {
    let (orchestrator, format_registry) = create_test_orchestrator_with_builtin().await;

    let tools = vec![
        ResponseTool::Function(FunctionTool {
            function: Function {
                name: "dummy".to_string(),
                description: None,
                parameters: Some(json!({})),
                strict: None,
                extra: Default::default(),
            },
        }),
        ResponseTool::WebSearchPreview(WebSearchPreviewTool::default()),
    ];

    let result = ensure_request_mcp_client(&orchestrator, &format_registry, &tools).await;

    assert!(result.is_some());

    let mcp_servers = result.unwrap();
    assert_eq!(mcp_servers.len(), 1);
    assert_eq!(mcp_servers[0].label, "search-server");
}

use openai_protocol::responses::McpToolFilter;

#[test]
fn test_project_allowed_tools_none() {
    assert_eq!(project_allowed_tools(None), None);
}

#[test]
fn test_project_allowed_tools_list_variant() {
    let value = McpAllowedTools::List(vec!["a".to_string(), "b".to_string()]);
    assert_eq!(
        project_allowed_tools(Some(&value)),
        Some(vec!["a".to_string(), "b".to_string()])
    );
}

#[test]
fn test_project_allowed_tools_filter_with_tool_names() {
    let value = McpAllowedTools::Filter(McpToolFilter {
        read_only: None,
        tool_names: Some(vec!["x".to_string()]),
    });
    assert_eq!(
        project_allowed_tools(Some(&value)),
        Some(vec!["x".to_string()])
    );
}

#[test]
fn test_project_allowed_tools_filter_read_only_only_is_fail_closed() {
    let value = McpAllowedTools::Filter(McpToolFilter {
        read_only: Some(true),
        tool_names: None,
    });
    assert_eq!(project_allowed_tools(Some(&value)), Some(Vec::new()));
}

#[test]
fn test_project_allowed_tools_filter_empty_is_unconstrained() {
    let value = McpAllowedTools::Filter(McpToolFilter::default());
    assert_eq!(project_allowed_tools(Some(&value)), None);
}

#[test]
fn test_project_allowed_tools_filter_read_only_plus_names_is_fail_closed() {
    let value = McpAllowedTools::Filter(McpToolFilter {
        read_only: Some(true),
        tool_names: Some(vec!["mutating_tool".to_string()]),
    });
    assert_eq!(project_allowed_tools(Some(&value)), Some(Vec::new()));
}

#[test]
fn inject_user_hosted_format_overwrites_model_supplied_null() {
    let mut args = json!({"prompt": "a cat", "user": null});
    inject_user_into_hosted_args(
        &mut args,
        ResponseFormat::ImageGenerationCall,
        Some("user-123"),
    );
    assert_eq!(args.get("user"), Some(&json!("user-123")));
}

#[test]
fn inject_user_hosted_format_inserts_user_into_clean_args() {
    let mut args = json!({"prompt": "a cat"});
    inject_user_into_hosted_args(
        &mut args,
        ResponseFormat::ImageGenerationCall,
        Some("user-123"),
    );
    assert_eq!(args.get("user"), Some(&json!("user-123")));
    assert_eq!(args.get("prompt"), Some(&json!("a cat")));
}

#[test]
fn inject_user_hosted_format_preserves_existing_user_key() {
    let mut args = json!({"prompt": "a cat", "user": "model-supplied"});
    inject_user_into_hosted_args(
        &mut args,
        ResponseFormat::ImageGenerationCall,
        Some("request-level"),
    );
    assert_eq!(args.get("user"), Some(&json!("model-supplied")));
}

#[test]
fn inject_user_passthrough_format_is_noop() {
    let mut args = json!({"q": "weather"});
    inject_user_into_hosted_args(&mut args, ResponseFormat::Passthrough, Some("user-123"));
    assert!(
        !args.as_object().unwrap().contains_key("user"),
        "passthrough format must not receive an injected user key"
    );
}

#[test]
fn inject_user_empty_or_missing_user_is_noop() {
    let mut args_none = json!({"prompt": "x"});
    inject_user_into_hosted_args(&mut args_none, ResponseFormat::WebSearchCall, None);
    assert!(!args_none.as_object().unwrap().contains_key("user"));

    let mut args_empty = json!({"prompt": "x"});
    inject_user_into_hosted_args(&mut args_empty, ResponseFormat::WebSearchCall, Some(""));
    assert!(!args_empty.as_object().unwrap().contains_key("user"));
}

#[test]
fn inject_user_non_object_args_is_noop() {
    let mut args = json!("not-an-object");
    inject_user_into_hosted_args(&mut args, ResponseFormat::FileSearchCall, Some("u1"));
    assert_eq!(args, json!("not-an-object"));
}

#[test]
fn inject_user_covers_every_hosted_format() {
    for format in [
        ResponseFormat::ImageGenerationCall,
        ResponseFormat::WebSearchCall,
        ResponseFormat::CodeInterpreterCall,
        ResponseFormat::FileSearchCall,
    ] {
        let mut args = json!({});
        inject_user_into_hosted_args(&mut args, format, Some("user-xyz"));
        assert_eq!(
            args.get("user"),
            Some(&json!("user-xyz")),
            "expected user injection for format {format:?}"
        );
    }
}
#[test]
fn collect_namespace_function_names_preserves_user_routing() {
    let request: ResponsesRequest = serde_json::from_value(json!({
        "model": "test-model", "input": "Check the weather",
        "tools": [
            {"type": "namespace", "name": "weather", "description": "Weather tools", "tools": [
                {"type": "function", "name": "lookup", "parameters": {}}
            ]},
            {"type": "namespace", "name": "travel", "description": "Travel tools", "tools": [
                {"type": "function", "name": "lookup", "parameters": {}}
            ]}
        ]
    }))
    .unwrap();
    let names = collect_user_function_names(&request);
    assert_eq!(
        names,
        HashSet::from(["weather.lookup".into(), "travel.lookup".into()])
    );
}

#[test]
fn is_http_server_url_and_dials_accept_case_insensitive_http_schemes() {
    for valid in [
        "http://mcp.example.com/mcp",
        "https://mcp.example.com/mcp",
        "HTTP://mcp.example.com/mcp",
        "HTTPS://mcp.example.com/mcp",
        "HtTp://mcp.example.com/mcp",
        "HtTpS://mcp.example.com/mcp",
    ] {
        assert!(is_http_server_url(valid), "expected http(s) URL: {valid}");
        assert!(dials_server_url(valid), "expected dialable URL: {valid}");
    }

    assert!(is_http_server_url("HTTPS://mcp.example.com/sse"));
    assert!(
        !dials_server_url("HTTPS://mcp.example.com/sse"),
        "SSE path must remain undialable regardless of scheme case"
    );

    for invalid in [
        "",
        "http",
        "http:/mcp.example.com",
        "https:",
        "ftp://mcp.example.com/mcp",
        "FTP://mcp.example.com/mcp",
        "ws://mcp.example.com/mcp",
        "javascript:alert(1)",
        "abcdefé",
    ] {
        assert!(
            !is_http_server_url(invalid),
            "expected non-http(s) URL rejected: {invalid}"
        );
        assert!(
            !dials_server_url(invalid),
            "expected non-http(s) URL undialable: {invalid}"
        );
    }
}

#[tokio::test]
async fn connect_mcp_servers_accepts_uppercase_http_scheme() {
    let url = serve_local_mcp_server(LocalServer {
        tools: Some(&["echo"]),
        ..Default::default()
    })
    .await;
    let upper_url = url.replacen("http://", "HTTP://", 1);
    let (orchestrator, registry) = create_test_orchestrator_no_builtin().await;

    let bindings = connect_mcp_servers(
        &orchestrator,
        &registry,
        &[McpServerInput {
            label: "upper".to_string(),
            url: Some(upper_url),
            authorization: None,
            headers: HashMap::new(),
            allowed_tools: None,
        }],
    )
    .await;

    assert_eq!(bindings.len(), 1);
    assert_eq!(bindings[0].label, "upper");
    assert!(bindings[0].list_error.is_none());
}
