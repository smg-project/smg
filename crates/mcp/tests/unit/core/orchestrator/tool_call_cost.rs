//! What the crate adds to one tool call: a measurement, not a check. Run in
//! release, by name:
//!
//! ```text
//! cargo test -p smg-mcp --release --lib tool_call_cost -- --ignored --nocapture
//! ```
//!
//! The tool server is rmcp's own, served in process over a pipe, and its one
//! tool answers at once, so a row holds the client's work, not a server's.
//! A call's clock starts once its input is built, as a caller hands in a call
//! it already holds. Rows, each in microseconds a call:
//!
//! 1. `bare`: the protocol call on the configured server's connection;
//! 2. `configured`: the same tool through a request's session, on that
//!    configured server;
//! 3. `named`: through a session on a server the request names, its
//!    connection pooled and listed by the crate's own connect;
//! 4. `turn_at_once`: the four calls of one turn through `execute_tools`, on
//!    the configured server; `turn_one_by_one`: the same four, one after
//!    another.
//!
//! The last line, `added`, is row 2 less row 1: what the crate adds to one
//! call. Each row is timed twice, the second time in turned order, and its
//! line gives the mean of the two and their spread: a difference inside the
//! spread is no difference. Each line also gives the host's parallelism,
//! which sizes the shards of the orchestrator's maps a call reads.

use rmcp::{
    model::{
        CallToolResponse, ContentBlock, ListToolsResult, PaginatedRequestParams,
        ServerCapabilities, ServerConfig,
    },
    service::RequestContext,
    RoleServer, ServerHandler, ServiceExt,
};

use super::*;
use crate::core::session::{McpServerBinding, McpToolSession};

/// The server's one tool.
const TOOL: &str = "answer";
/// The calls of a row, each time it is timed.
const CALLS: u32 = 20_000;
/// The calls of a row before the first timing: more than the 10,000
/// decisions the approval log keeps, so every timed call finds it full, as
/// it is in a gateway that has run a while.
const WARM_UP: u32 = 12_000;
/// The call ids of one turn's four calls.
const TURN: [&str; 4] = ["call_0", "call_1", "call_2", "call_3"];
/// The rows, in their order.
const ROWS: usize = 5;

/// A tool server whose one tool answers at once.
struct Answers;

impl ServerHandler for Answers {
    fn get_info(&self) -> ServerConfig {
        ServerConfig::new(ServerCapabilities::builder().enable_tools().build())
    }

    async fn list_tools(
        &self,
        _request: Option<PaginatedRequestParams>,
        _context: RequestContext<RoleServer>,
    ) -> Result<ListToolsResult, rmcp::ErrorData> {
        Ok(ListToolsResult::with_all_items(vec![create_test_tool(
            TOOL,
        )]))
    }

    async fn call_tool(
        &self,
        _request: CallToolRequestParams,
        _context: RequestContext<RoleServer>,
    ) -> Result<CallToolResponse, rmcp::ErrorData> {
        Ok(CallToolResult::success(vec![ContentBlock::text("ok")]).into())
    }
}

#[derive(Clone, Copy)]
enum Row {
    Bare,
    Configured,
    Named,
    TurnAtOnce,
    TurnOneByOne,
}

impl Row {
    const ALL: [Self; ROWS] = [
        Self::Bare,
        Self::Configured,
        Self::Named,
        Self::TurnAtOnce,
        Self::TurnOneByOne,
    ];

    fn name(self) -> &'static str {
        match self {
            Self::Bare => "bare",
            Self::Configured => "configured",
            Self::Named => "named",
            Self::TurnAtOnce => "turn_at_once",
            Self::TurnOneByOne => "turn_one_by_one",
        }
    }
}

/// A server a configuration or a request gives by `name` at `url`.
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

/// A call of the server's tool, as a model gives it.
fn input(call_id: &str) -> ToolExecutionInput {
    ToolExecutionInput {
        call_id: call_id.to_string(),
        tool_name: TOOL.to_string(),
        arguments: Value::Object(serde_json::Map::new()),
    }
}

/// Fails the measurement on a call that did not reach the tool: an error
/// path would be timed as a faster call.
fn answered(output: ToolExecutionOutput) {
    assert!(
        !output.is_error,
        "the call reaches the tool: {:?}",
        output.error_message
    );
}

/// What the rows call through.
struct Bench<'a> {
    /// The two servers' ends: a server stops with its end.
    _servers: [RunningService<RoleServer, Answers>; 2],
    /// The configured server's connection, as its entry holds it.
    connection: Arc<McpClientWithHandler>,
    /// A request's session on the configured server.
    configured: McpToolSession<'a>,
    /// A request's session on the server it names.
    named: McpToolSession<'a>,
}

impl<'a> Bench<'a> {
    /// Puts a configured server in place as start-up leaves one (its entry
    /// under its name, the tools its listing gave in the inventory) and
    /// pools a server a request names, listed by the crate's connect.
    async fn connect(orchestrator: &'a McpOrchestrator) -> Self {
        let name = "configured";
        let handler = Arc::new(SmgClientHandler::new(
            name,
            Arc::clone(&orchestrator.approval_manager),
        ));
        let (server_io, client_io) = tokio::io::duplex(4096);
        let (configured_server, connection) = tokio::join!(
            Answers.serve(server_io),
            (*handler).clone().serve(client_io)
        );
        let connection = Arc::new(connection.unwrap());
        let tools = tools_of(connection.as_ref(), name, ToolCategory::Static).await;
        for entry in tools.unwrap() {
            orchestrator.tool_inventory().insert_entry(entry);
        }
        orchestrator.static_servers.insert(
            name.to_string(),
            ServerEntry {
                client: Arc::clone(&connection),
                handler,
                config: streamable(name, "http://configured.example/mcp"),
                list_error: None,
            },
        );

        let config = streamable("named", "http://named.example/mcp");
        let (server_io, client_io) = tokio::io::duplex(4096);
        let (named_server, pooled) = tokio::join!(Answers.serve(server_io), ().serve(client_io));
        let pooled = pooled.unwrap();
        orchestrator
            .connection_pool
            .get_or_create(
                PoolKey::from_config(&config, None),
                config.clone(),
                |_, _| std::future::ready(Ok(pooled)),
            )
            .await
            .unwrap();
        let connected = orchestrator.connect_dynamic_server(config).await.unwrap();
        assert_eq!(connected.list_error, None, "the named server is listed");

        let configured = McpToolSession::new(
            orchestrator,
            vec![McpServerBinding {
                label: name.to_string(),
                server_key: name.to_string(),
                allowed_tools: None,
                list_error: None,
                pool_key: None,
            }],
            "request",
        );
        let named = McpToolSession::new(
            orchestrator,
            vec![McpServerBinding {
                label: "named".to_string(),
                server_key: connected.server_key,
                allowed_tools: None,
                list_error: connected.list_error,
                pool_key: Some(connected.pool_key),
            }],
            "request",
        );
        assert!(configured.has_exposed_tool(TOOL) && named.has_exposed_tool(TOOL));
        Self {
            _servers: [configured_server.unwrap(), named_server.unwrap()],
            connection,
            configured,
            named,
        }
    }

    /// Times `calls` calls of `row`, in whole turns for a turn's row:
    /// microseconds a call. Each call, or each turn of a turn's row, is timed
    /// alone, from once its input is built to once its answers are checked.
    async fn micros_a_call(&self, row: Row, calls: u32) -> f64 {
        let mut elapsed = Duration::ZERO;
        let made = match row {
            Row::Bare => {
                for _ in 0..calls {
                    let request =
                        CallToolRequestParams::new(TOOL).with_arguments(serde_json::Map::new());
                    let start = Instant::now();
                    let answer = self.connection.call_tool(request).await;
                    assert_ne!(answer.unwrap().is_error, Some(true), "the tool answers");
                    elapsed += start.elapsed();
                }
                calls
            }
            Row::Configured => {
                for _ in 0..calls {
                    let call = input(TURN[0]);
                    let start = Instant::now();
                    answered(self.configured.execute_tool(call).await);
                    elapsed += start.elapsed();
                }
                calls
            }
            Row::Named => {
                for _ in 0..calls {
                    let call = input(TURN[0]);
                    let start = Instant::now();
                    answered(self.named.execute_tool(call).await);
                    elapsed += start.elapsed();
                }
                calls
            }
            Row::TurnAtOnce => {
                let turns = calls / 4;
                for _ in 0..turns {
                    let turn = Vec::from(TURN.map(input));
                    let start = Instant::now();
                    let outputs = self.configured.execute_tools(turn).await;
                    // A call the turn dropped would be timed as a faster one.
                    assert_eq!(outputs.len(), TURN.len(), "each call of the turn answers");
                    outputs.into_iter().for_each(answered);
                    elapsed += start.elapsed();
                }
                turns * 4
            }
            Row::TurnOneByOne => {
                let turns = calls / 4;
                for _ in 0..turns {
                    let turn = TURN.map(input);
                    let start = Instant::now();
                    for call in turn {
                        answered(self.configured.execute_tool(call).await);
                    }
                    elapsed += start.elapsed();
                }
                turns * 4
            }
        };
        elapsed.as_secs_f64() * 1e6 / f64::from(made)
    }

    /// Warms every row up, then times each twice: in the rows' order, then in
    /// turned order. Microseconds a call, by row, of each run.
    async fn runs(&self) -> ([f64; ROWS], [f64; ROWS]) {
        for row in Row::ALL {
            self.micros_a_call(row, WARM_UP).await;
        }
        let mut first = [0.0; ROWS];
        for (time, row) in first.iter_mut().zip(Row::ALL) {
            *time = self.micros_a_call(row, CALLS).await;
        }
        let mut second = [0.0; ROWS];
        for (time, row) in second.iter_mut().zip(Row::ALL).rev() {
            *time = self.micros_a_call(row, CALLS).await;
        }
        (first, second)
    }
}

/// One result line a row, then the line of what the crate adds to a call
/// (row 2 less row 1, with the two rows' spreads summed).
#[expect(
    clippy::print_stdout,
    reason = "the measurement reports its rows on stdout under --nocapture"
)]
fn report(first: &[f64; ROWS], second: &[f64; ROWS]) {
    let parallelism = std::thread::available_parallelism().map_or(1, usize::from);
    let mean = |row: Row| (first[row as usize] + second[row as usize]) / 2.0;
    let spread = |row: Row| (first[row as usize] - second[row as usize]).abs();
    let line = |metric: &str, value: f64, spread: f64| {
        println!(
            "RESULT metric=tool_call_cost/{metric} value={value:.2} unit=us spread={spread:.2} \
             parallelism={parallelism}"
        );
    };
    println!(
        "tool_call_cost: {CALLS} calls a row, timed twice after {WARM_UP}, the second time in \
         turned order; microseconds a call"
    );
    for row in Row::ALL {
        line(row.name(), mean(row), spread(row));
    }
    line(
        "added",
        mean(Row::Configured) - mean(Row::Bare),
        spread(Row::Configured) + spread(Row::Bare),
    );
}

/// The rows of the module's text, in five minutes at most.
#[tokio::test]
#[ignore = "a measurement, not a check: run in release with --ignored --nocapture"]
async fn what_the_crate_adds_to_one_tool_call() {
    let orchestrator = &McpOrchestrator::new(McpConfig::default()).await.unwrap();
    let bench = Bench::connect(orchestrator).await;
    let (first, second) = timeout(Duration::from_secs(300), bench.runs())
        .await
        .expect("the rows end within five minutes");
    report(&first, &second);
}
