use std::{
    net::{Ipv4Addr, SocketAddr},
    sync::{
        atomic::{AtomicUsize, Ordering},
        Arc,
    },
    time::Duration,
};

use axum::{
    http::{header::CONTENT_TYPE, StatusCode},
    response::IntoResponse,
    routing::post,
    Json,
};
use serde_json::json;
use smg_mcp::{
    McpConfig, McpOrchestrator, McpServerBinding, McpServerConfig, McpTransport, Tool as McpTool,
};
use tokio::net::TcpListener;

use super::*;
use crate::{
    anthropic::{
        context::{RequestContext, RouterContext},
        non_streaming, streaming,
    },
    mcp_utils::DEFAULT_MAX_ITERATIONS,
    openai_bridge::FormatRegistry,
    tenant::{TenantKey, TenantRequestMeta},
    test_support::{counting_alloc, only_debug_quotes, text_of, StubWorker, StubWorkers},
};

#[test]
fn mcp_tool_schema_keeps_the_servers_key_order() {
    let names = [
        "zeta", "alpha", "mu", "beta", "omega", "delta", "kappa", "gamma",
    ];
    let properties: Map<String, Value> = names
        .iter()
        .map(|name| (name.to_string(), json!({"type": "string"})))
        .collect();
    let schema = json!({
        "type": "object",
        "properties": properties,
        "required": ["mu", "alpha"],
        "title": "Lookup",
        "additionalProperties": false,
        "$defs": {}
    });
    let tool = McpTool::new(
        "lookup".to_string(),
        "look a value up",
        schema.as_object().unwrap().clone(),
    );
    let entry = ToolEntry::from_server_tool("server", tool);
    let custom = convert_tool_entry_to_anthropic_tool(&entry, false);
    assert_eq!(
        serde_json::to_string(&custom.input_schema).unwrap(),
        serde_json::to_string(&schema).unwrap()
    );
}

#[test]
fn the_answers_mcp_tool_results_say_whether_each_call_failed() {
    let message: Message = serde_json::from_value(json!({
        "id": "msg_1", "type": "message", "role": "assistant", "model": "m",
        "content": [{"type": "text", "text": "done"}],
        "stop_reason": "end_turn", "stop_sequence": null, "stop_details": null,
        "usage": {"input_tokens": 1, "output_tokens": 1}, "container": null
    }))
    .unwrap();
    let call = |id: &str, is_error| McpToolCall {
        original_id: format!("toolu_{id}"),
        mcp_id: format!("mcptoolu_{id}"),
        name: "lookup".to_string(),
        server_name: "srv".to_string(),
        input: json!({}),
        result_content: "42".to_string(),
        is_error,
    };
    let answer =
        rebuild_response_with_mcp_blocks(message, &[call("1", false), call("2", true)], &[]);
    let answer = serde_json::to_value(answer).unwrap();
    let results: Vec<&Value> = answer["content"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|block| block["type"] == "mcp_tool_result")
        .collect();
    assert_eq!(results.len(), 2, "{answer}");
    assert_eq!(results[0]["is_error"], json!(false));
    assert_eq!(results[1]["is_error"], json!(true));
}

fn turns(request: &CreateMessageRequest) -> Vec<String> {
    let label = |block: &InputContentBlock| match block {
        InputContentBlock::ToolUse(call) => format!("tool_use {}", call.id),
        InputContentBlock::ToolResult(result) => format!("tool_result {}", result.tool_use_id),
        InputContentBlock::Text(text) => format!("text {}", text.text),
        other => format!("{other:?}"),
    };
    request
        .messages
        .iter()
        .map(|message| {
            let role = format!("{:?}", message.role).to_lowercase();
            match &message.content {
                InputContent::String(text) => format!("{role}: {text}"),
                InputContent::Blocks(blocks) => {
                    let blocks: Vec<String> = blocks.iter().map(label).collect();
                    format!("{role}: [{}]", blocks.join(", "))
                }
            }
        })
        .collect()
}

fn blocks_of(request: &CreateMessageRequest, index: usize) -> &[InputContentBlock] {
    match &request.messages[index].content {
        InputContent::Blocks(blocks) => blocks,
        InputContent::String(text) => panic!("messages.{index} is the text {text:?}"),
    }
}

#[test]
fn a_replayed_mcp_exchange_goes_upstream_as_the_plain_pair() {
    let mut request: CreateMessageRequest = serde_json::from_value(json!({
        "model": "m", "max_tokens": 8,
        "messages": [
            {"role": "user", "content": "look it up"},
            {"role": "assistant", "content": [
                {"type": "mcp_tool_use", "id": "mcptoolu_1", "name": "lookup", "server_name": "s", "input": {"q": "x"}},
                {"type": "mcp_tool_result", "tool_use_id": "mcptoolu_1", "content": [{"type": "text", "text": "42"}], "is_error": false},
                {"type": "text", "text": "it is 42"}
            ]},
            {"role": "user", "content": "thanks"}
        ]
    }))
    .expect("a request");
    plain_tool_pairs(&mut request.messages);
    assert_eq!(
        turns(&request),
        [
            "user: look it up",
            "assistant: [tool_use mcptoolu_1]",
            "user: [tool_result mcptoolu_1]",
            "assistant: [text it is 42]",
            "user: thanks",
        ]
    );
    match blocks_of(&request, 1) {
        [InputContentBlock::ToolUse(call)] => {
            assert_eq!(call.name, "lookup");
            assert_eq!(call.input, json!({"q": "x"}));
        }
        other => panic!("the plain call alone, not {other:?}"),
    }
    match blocks_of(&request, 2) {
        [InputContentBlock::ToolResult(result)] => {
            assert_eq!(result.is_error, Some(false));
            assert_eq!(
                serde_json::to_value(&result.content).unwrap(),
                json!([{"type": "text", "text": "42"}])
            );
        }
        other => panic!("the plain result alone, not {other:?}"),
    }
}

#[test]
fn a_replayed_exchange_of_two_calls_opens_a_user_turn_per_result() {
    let mut request: CreateMessageRequest = serde_json::from_value(json!({
        "model": "m", "max_tokens": 8,
        "messages": [
            {"role": "user", "content": "look both up"},
            {"role": "assistant", "content": [
                {"type": "mcp_tool_use", "id": "mcptoolu_1", "name": "lookup", "server_name": "s", "input": {"q": "x"}},
                {"type": "mcp_tool_result", "tool_use_id": "mcptoolu_1", "content": [{"type": "text", "text": "42"}], "is_error": false},
                {"type": "text", "text": "x is 42"},
                {"type": "mcp_tool_use", "id": "mcptoolu_2", "name": "lookup", "server_name": "s", "input": {"q": "y"}},
                {"type": "mcp_tool_result", "tool_use_id": "mcptoolu_2", "content": [{"type": "text", "text": "7"}], "is_error": false},
                {"type": "text", "text": "y is 7"}
            ]}
        ]
    }))
    .expect("a request");
    plain_tool_pairs(&mut request.messages);
    assert_eq!(
        turns(&request),
        [
            "user: look both up",
            "assistant: [tool_use mcptoolu_1]",
            "user: [tool_result mcptoolu_1]",
            "assistant: [text x is 42, tool_use mcptoolu_2]",
            "user: [tool_result mcptoolu_2]",
            "assistant: [text y is 7]",
        ]
    );
}

#[test]
fn a_replayed_answer_of_sequential_pairs_keeps_its_parallel_calls_in_one_turn() {
    let mut request: CreateMessageRequest = serde_json::from_value(json!({
        "model": "m", "max_tokens": 8,
        "messages": [
            {"role": "user", "content": "look both up"},
            {"role": "assistant", "content": [
                {"type": "mcp_tool_use", "id": "mcptoolu_1", "name": "lookup", "server_name": "s", "input": {"q": "x"}},
                {"type": "mcp_tool_result", "tool_use_id": "mcptoolu_1", "content": [{"type": "text", "text": "42"}], "is_error": false},
                {"type": "mcp_tool_use", "id": "mcptoolu_2", "name": "lookup", "server_name": "s", "input": {"q": "y"}},
                {"type": "mcp_tool_result", "tool_use_id": "mcptoolu_2", "content": [{"type": "text", "text": "7"}], "is_error": false},
                {"type": "text", "text": "x is 42, y is 7"}
            ]}
        ]
    }))
    .expect("a request");
    plain_tool_pairs(&mut request.messages);
    assert_eq!(
        turns(&request),
        [
            "user: look both up",
            "assistant: [tool_use mcptoolu_1, tool_use mcptoolu_2]",
            "user: [tool_result mcptoolu_1, tool_result mcptoolu_2]",
            "assistant: [text x is 42, y is 7]",
        ]
    );
}

#[test]
fn a_replayed_answer_ending_with_its_result_closes_on_the_user_turn() {
    let mut request: CreateMessageRequest = serde_json::from_value(json!({
        "model": "m", "max_tokens": 8,
        "messages": [
            {"role": "user", "content": "look it up"},
            {"role": "assistant", "content": [
                {"type": "mcp_tool_use", "id": "mcptoolu_1", "name": "lookup", "server_name": "s", "input": {"q": "x"}},
                {"type": "mcp_tool_result", "tool_use_id": "mcptoolu_1", "content": [{"type": "text", "text": "42"}], "is_error": false}
            ]}
        ]
    }))
    .expect("a request");
    plain_tool_pairs(&mut request.messages);
    assert_eq!(
        turns(&request),
        [
            "user: look it up",
            "assistant: [tool_use mcptoolu_1]",
            "user: [tool_result mcptoolu_1]",
        ]
    );
}

#[test]
fn a_request_without_mcp_blocks_is_left_as_it_came() {
    let messages = json!([
        {"role": "user", "content": "look it up"},
        {"role": "assistant", "content": [
            {"type": "tool_use", "id": "toolu_1", "name": "lookup", "input": {"q": "x"}}
        ]},
        {"role": "user", "content": [
            {"type": "tool_result", "tool_use_id": "toolu_1", "content": "42"}
        ]}
    ]);
    let mut request: CreateMessageRequest = serde_json::from_value(json!({
        "model": "m", "max_tokens": 8, "messages": messages
    }))
    .expect("a request");
    let before: Vec<InputMessage> = serde_json::from_value(messages).expect("messages");
    plain_tool_pairs(&mut request.messages);
    assert_eq!(
        serde_json::to_value(&request.messages).unwrap(),
        serde_json::to_value(&before).unwrap()
    );
}

fn round_message(blocks: usize) -> Message {
    let content: Vec<Value> = (0..blocks)
        .map(|i| match i % 3 {
            0 => json!({"type": "text", "text": format!("paragraph {i} of the answer, long enough to live on the heap")}),
            1 => json!({"type": "tool_use", "id": format!("toolu_{i}"), "name": "lookup",
                "input": {"query": format!("q{i}"), "limit": 10, "fields": ["a", "b", "c"]}}),
            _ => json!({"type": "thinking", "thinking": format!("step {i}"), "signature": "sig"}),
        })
        .collect();
    serde_json::from_value(json!({
        "id": "msg_1", "type": "message", "role": "assistant", "content": content,
        "model": "m", "stop_reason": "tool_use", "stop_sequence": null,
        "usage": {"input_tokens": 1, "output_tokens": 1}
    }))
    .expect("a message")
}

#[test]
fn an_answer_block_the_next_round_cannot_carry_stops_the_loop() {
    let readable: Vec<ContentBlock> = serde_json::from_value(json!([
        {"type": "text", "text": "before"},
        {"type": "search_result", "source": "https://example.com", "title": "t",
         "content": [{"type": "text", "text": "found"}]},
        {"type": "tool_use", "id": "toolu_1", "name": "lookup", "input": {}}
    ]))
    .unwrap();
    assert!(matches!(readable[1], ContentBlock::Other(_)));
    let blocks = build_assistant_content_blocks(&readable).expect("the request reads it");
    assert_eq!(blocks.len(), 3);
    assert!(
        matches!(blocks[1], InputContentBlock::SearchResult(_)),
        "{:?}",
        blocks[1]
    );

    let unreadable: Vec<ContentBlock> = serde_json::from_value(json!([
        {"type": "server_tool_use", "id": "srvtoolu_1", "name": "a_tool", "input": {}},
        {"type": "a_block_kind_of_no_api", "tool_use_id": "srvtoolu_1"},
        {"type": "tool_use", "id": "toolu_1", "name": "lookup", "input": {}}
    ]))
    .unwrap();
    let error = build_assistant_content_blocks(&unreadable).expect_err("the loop stops");
    assert!(error.contains("'a_block_kind_of_no_api'"), "{error}");
}

#[test]
#[expect(
    clippy::print_stderr,
    reason = "the count a pin reads is printed for the Numbers table"
)]
fn a_round_takes_the_message_content_and_copies_it_once() {
    let blocks = 6;
    let copied = round_message(blocks);
    let mut moved = round_message(blocks);
    let expected = serde_json::to_value(&copied.content).expect("blocks as JSON");

    let before = counting_alloc::calls();
    let content_blocks = copied.content.clone();
    let tool_use_blocks = extract_tool_calls(&content_blocks);
    let assistant = build_assistant_content_blocks(&content_blocks).expect("readable blocks");
    let mut prior: Vec<ContentBlock> = Vec::new();
    prior.extend(copied.content.clone());
    let copied_calls = counting_alloc::calls() - before;
    drop((content_blocks, tool_use_blocks, assistant, prior));

    let before = counting_alloc::calls();
    let result = IterationResult::take_from(&mut moved);
    let assistant =
        build_assistant_content_blocks(&result.content_blocks).expect("readable blocks");
    let mut prior: Vec<ContentBlock> = Vec::new();
    prior.extend(result.content_blocks);
    let moved_calls = counting_alloc::calls() - before;

    eprintln!(
        "a round's content handling, {blocks} blocks: copied shape {copied_calls} allocation calls, moved shape {moved_calls}"
    );
    assert!(moved.content.is_empty(), "the message's content is taken");
    assert_eq!(
        serde_json::to_value(&prior).expect("blocks as JSON"),
        expected
    );
    assert_eq!(assistant.len(), blocks);
    assert_eq!(result.tool_use_blocks.len(), blocks / 3);
    assert!(moved_calls < copied_calls, "{moved_calls} < {copied_calls}");
    // Pinned at today's count: the conversion of the blocks (about 32 calls for these six), the
    // tool-call extraction's copies (about 25) and the prior vector's buffer (1).
    assert_eq!(
        moved_calls, PINNED_ROUND_CALLS,
        "the moved shape's allocation calls changed"
    );
}

const PINNED_ROUND_CALLS: usize = 58;

const COUNTING_SERVER: &str = "counting-server";

async fn serve(app: axum::Router) -> SocketAddr {
    let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0))
        .await
        .expect("a loopback port");
    let addr = listener.local_addr().expect("the bound address");
    #[expect(
        clippy::disallowed_methods,
        reason = "a test server that lives as long as the test's runtime; nothing waits for it"
    )]
    tokio::spawn(async move {
        axum::serve(listener, app).await.expect("the stub serves");
    });
    addr
}

async fn counting_mcp_server(calls: Arc<AtomicUsize>) -> String {
    mcp_server(move || {
        let call = calls.fetch_add(1, Ordering::SeqCst) + 1;
        Ok(json!({"content": [{"type": "text", "text": format!("result {call}")}]}))
    })
    .await
}

/// `answer` gives the result of a tool call, or the message of its JSON-RPC error.
async fn mcp_server(
    answer: impl Fn() -> Result<Value, &'static str> + Clone + Send + Sync + 'static,
) -> String {
    let mcp = move |Json(message): Json<Value>| {
        let answer = answer.clone();
        async move {
            let result = match message["method"].as_str() {
                Some("initialize") => json!({
                    "protocolVersion": message["params"]["protocolVersion"],
                    "capabilities": {"tools": {}},
                    "serverInfo": {"name": "counting", "version": "1"}
                }),
                Some("tools/list") => json!({"tools": [{
                    "name": "lookup", "description": "the lookup tool",
                    "inputSchema": {"type": "object", "properties": {}}
                }]}),
                Some("prompts/list") => json!({"prompts": []}),
                Some("resources/list") => json!({"resources": []}),
                Some("tools/call") => match answer() {
                    Ok(result) => result,
                    Err(text) => {
                        return Json(json!({
                            "jsonrpc": "2.0", "id": message["id"],
                            "error": {"code": -32603, "message": text}
                        }))
                        .into_response()
                    }
                },
                _ => return StatusCode::ACCEPTED.into_response(),
            };
            Json(json!({"jsonrpc": "2.0", "id": message["id"], "result": result})).into_response()
        }
    };
    let addr = serve(axum::Router::new().route("/mcp", post(mcp))).await;
    format!("http://{addr}/mcp")
}

async fn model_answering(content_type: &'static str, answers: Vec<String>) -> String {
    let turn = Arc::new(AtomicUsize::new(0));
    let messages = move || {
        let n = turn.fetch_add(1, Ordering::SeqCst).min(answers.len() - 1);
        let answer = answers[n].clone();
        async move { ([(CONTENT_TYPE, content_type)], answer).into_response() }
    };
    let addr = serve(axum::Router::new().route("/v1/messages", post(messages))).await;
    format!("http://{addr}")
}

fn model_turn(first: usize, calls: usize) -> Value {
    let content: Vec<Value> = (first..first + calls)
        .map(|i| json!({"type": "tool_use", "id": format!("toolu_{i}"), "name": "lookup", "input": {}}))
        .collect();
    let (content, stop_reason) = if calls == 0 {
        (vec![json!({"type": "text", "text": "done"})], "end_turn")
    } else {
        (content, "tool_use")
    };
    json!({
        "id": "msg_1", "type": "message", "role": "assistant", "content": content,
        "model": "m", "stop_reason": stop_reason, "stop_sequence": null,
        "usage": {"input_tokens": 1, "output_tokens": 1}
    })
}

fn model_turn_streamed(first: usize, calls: usize) -> String {
    let event = |name: &str, data: Value| format!("event: {name}\ndata: {data}\n\n");
    let mut turn = model_turn(first, calls);
    let blocks = turn["content"].as_array_mut().map(std::mem::take);
    let mut text = event(
        "message_start",
        json!({"type": "message_start", "message": {
            "id": "msg_1", "type": "message", "role": "assistant", "content": [], "model": "m",
            "stop_reason": null, "stop_sequence": null,
            "usage": {"input_tokens": 1, "output_tokens": 1}
        }}),
    );
    for (index, mut block) in blocks.unwrap_or_default().into_iter().enumerate() {
        let delta = if block["type"] == "text" {
            block["text"] = json!("");
            json!({"type": "text_delta", "text": "done"})
        } else {
            json!({"type": "input_json_delta", "partial_json": "{}"})
        };
        text += &event(
            "content_block_start",
            json!({"type": "content_block_start", "index": index, "content_block": block}),
        );
        text += &event(
            "content_block_delta",
            json!({"type": "content_block_delta", "index": index, "delta": delta}),
        );
        text += &event(
            "content_block_stop",
            json!({"type": "content_block_stop", "index": index}),
        );
    }
    text += &event(
        "message_delta",
        json!({"type": "message_delta",
            "delta": {"stop_reason": turn["stop_reason"], "stop_sequence": null},
            "usage": {"output_tokens": 1}}),
    );
    text + &event("message_stop", json!({"type": "message_stop"}))
}

async fn relay_to(model_url: &str, mcp_url: &str, stream: bool) -> (RouterContext, RequestContext) {
    let orchestrator = McpOrchestrator::new(McpConfig {
        servers: vec![McpServerConfig {
            name: COUNTING_SERVER.to_string(),
            transport: McpTransport::Streamable {
                url: mcp_url.to_string(),
                token: None,
                headers: Default::default(),
            },
            proxy: None,
            required: true,
            tools: None,
            builtin_type: None,
            builtin_tool_name: None,
            internal: false,
        }],
        ..Default::default()
    })
    .await
    .expect("the orchestrator connects to the counting server");
    let binding = McpServerBinding {
        label: "counting".to_string(),
        server_key: COUNTING_SERVER.to_string(),
        allowed_tools: None,
        list_error: None,
        pool_key: None,
    };
    assert!(
        McpToolSession::new(&orchestrator, vec![binding.clone()], "probe")
            .has_exposed_tool("lookup"),
        "the model's calls name the tool as the session exposes it"
    );
    let router = RouterContext {
        mcp_orchestrator: Arc::new(orchestrator),
        mcp_format_registry: FormatRegistry::new(),
        workers: Arc::new(StubWorkers::default()),
        request_timeout: Duration::from_secs(30),
    };
    let request = serde_json::from_value(json!({
        "model": "m", "max_tokens": 64, "stream": stream,
        "messages": [{"role": "user", "content": "look it up"}]
    }))
    .expect("a request");
    let req_ctx = RequestContext {
        request,
        headers: None,
        model_id: "m".to_string(),
        tenant_request_meta: TenantRequestMeta::new(TenantKey::new("t")),
        mcp_servers: Some(vec![binding]),
        worker: StubWorker::at(model_url),
    };
    (router, req_ctx)
}

async fn run_turns(turns: &[usize]) -> (usize, Vec<Value>) {
    let calls = Arc::new(AtomicUsize::new(0));
    let mcp_url = counting_mcp_server(Arc::clone(&calls)).await;
    let mut answers = Vec::new();
    let mut first = 0;
    for &n in turns.iter().chain([0].iter()) {
        answers.push(model_turn(first, n).to_string());
        first += n;
    }
    let model_url = model_answering("application/json", answers).await;
    let (router, req_ctx) = relay_to(&model_url, &mcp_url, false).await;

    let response = non_streaming::execute(&router, req_ctx).await;

    assert_eq!(response.status(), StatusCode::OK);
    let answer: Value = serde_json::from_str(&text_of(response).await).expect("a JSON answer");
    let results = answer["content"]
        .as_array()
        .expect("the answer's blocks")
        .iter()
        .filter(|block| block["type"] == "mcp_tool_result")
        .cloned()
        .collect();
    (calls.load(Ordering::SeqCst), results)
}

const NOT_RUN_PAST_ALLOWANCE: &str =
    "Not executed - the tool call limit of this request was reached";

fn not_executed(result: &Value) -> bool {
    result["is_error"] == true && result.to_string().contains(NOT_RUN_PAST_ALLOWANCE)
}

#[tokio::test]
async fn calls_past_the_requests_allowance_come_back_not_executed() {
    let (calls, results) = run_turns(&[25]).await;

    assert_eq!(calls, DEFAULT_MAX_ITERATIONS);
    assert_eq!(results.len(), 25);
    for (i, result) in results.iter().enumerate() {
        assert_eq!(
            not_executed(result),
            i >= DEFAULT_MAX_ITERATIONS,
            "{i}: {result}"
        );
    }
}

#[tokio::test]
async fn the_allowance_counts_the_calls_of_every_turn() {
    let (calls, results) = run_turns(&[4, 4, 4]).await;

    assert_eq!(calls, DEFAULT_MAX_ITERATIONS);
    assert_eq!(results.len(), 12);
    for (i, result) in results.iter().enumerate() {
        assert_eq!(
            not_executed(result),
            i >= DEFAULT_MAX_ITERATIONS,
            "{i}: {result}"
        );
    }
}

#[tokio::test]
async fn calls_within_the_allowance_all_run() {
    let (calls, results) = run_turns(&[3]).await;

    assert_eq!(calls, 3);
    assert_eq!(results.len(), 3);
    assert!(
        results.iter().all(|result| result["is_error"] != true),
        "{results:?}"
    );
}

#[tokio::test]
async fn a_streamed_request_keeps_the_allowance() {
    let calls = Arc::new(AtomicUsize::new(0));
    let mcp_url = counting_mcp_server(Arc::clone(&calls)).await;
    let answers = vec![model_turn_streamed(0, 25), model_turn_streamed(25, 0)];
    let model_url = model_answering("text/event-stream", answers).await;
    let (router, req_ctx) = relay_to(&model_url, &mcp_url, true).await;

    let response = streaming::execute(&router, req_ctx).await;

    assert_eq!(response.status(), StatusCode::OK);
    let body = text_of(response).await;
    assert_eq!(calls.load(Ordering::SeqCst), DEFAULT_MAX_ITERATIONS);
    let not_run = body
        .split("\n\n")
        .filter(|frame| {
            frame.contains(NOT_RUN_PAST_ALLOWANCE) && frame.contains(r#""is_error":true"#)
        })
        .count();
    assert_eq!(not_run, 25 - DEFAULT_MAX_ITERATIONS, "{body}");
    assert!(body.contains("event: message_stop"), "{body}");
    assert!(!body.contains("event: error"), "{body}");
}

#[tracing_test::traced_test]
#[tokio::test]
async fn a_failed_tool_call_is_logged_without_the_servers_text_or_name() {
    let mcp_url = mcp_server(|| Err("no record of my private argument")).await;
    let answers = vec![model_turn(0, 1).to_string(), model_turn(1, 0).to_string()];
    let model_url = model_answering("application/json", answers).await;
    let (router, mut req_ctx) = relay_to(&model_url, &mcp_url, false).await;
    let named_by_the_caller = "https://user:my-private-key@mcp.example";
    req_ctx.mcp_servers.as_mut().expect("a server")[0].label = named_by_the_caller.to_string();

    let response = non_streaming::execute(&router, req_ctx).await;

    assert!(text_of(response).await.contains("my private argument"));
    assert!(logs_contain("MCP tool execution failed"));
    logs_assert(only_debug_quotes("my private argument"));
    logs_assert(|lines| {
        let mut quoting = lines.iter().filter(|line| line.contains("my-private-key"));
        match quoting.find(|line| !line.contains(" DEBUG ")) {
            Some(line) => Err(format!("a line above DEBUG holds the credential: {line}")),
            None => Ok(()),
        }
    });
}

#[test]
fn managed_mcp_detects_foreign_toolsets_and_removes_replayed_listings() {
    let mut request:CreateMessageRequest = serde_json::from_value(json!({
        "model":"m","max_tokens":64,"tools":[{"type":"mcp_toolset","mcp_server_name":"srv"},{"type":"browser_toolset_20260801"}],
        "messages":[
            {"role":"user","content":"start"},
            {"role":"assistant","content":[{"type":"mcp_tool_listing","mcp_server_name":"srv","tools":[]}]},
            {"role":"assistant","content":[{"type":"mcp_tool_listing","mcp_server_name":"srv","tools":[]},{"type":"text","text":"ok"}]}
        ]
    })).expect("request");
    assert!(has_foreign_toolsets(&request));
    request.tools.as_mut().expect("tools").pop();
    assert!(!has_foreign_toolsets(&request));
    plain_tool_pairs(&mut request.messages);
    assert_eq!(request.messages.len(), 2);
    assert_eq!(
        serde_json::to_value(&request.messages[1]).expect("message")["content"],
        json!([{"type":"text","text":"ok"}])
    );
}
