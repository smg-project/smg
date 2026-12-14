//! A turn of a Responses tool loop behind the first copies no image text of
//! the request again: the loop keeps the chat messages it folded and folds
//! the items the last turn appended alone.
//!
//! Counted through the route, over a scripted engine and a hosted tool: the
//! bytes the calling thread allocates while a request runs, read from the
//! allocator's own per-thread counter. This integration test is a separate
//! executable so that it runs under the allocator the gateway runs under.

#![cfg(all(
    feature = "jemalloc-stats",
    not(target_env = "msvc"),
    not(target_env = "musl")
))]

use std::{sync::Arc, time::Duration};

use axum::{body::to_bytes, http::StatusCode};
use llm_tokenizer::{traits::Tokenizer, TokenizerRegistry};
use openai_protocol::{model_card::ModelCard, worker::HealthCheckConfig};
use serde_json::json;
use smg::{
    config::{RouterConfig, RoutingMode},
    middleware::TenantRequestMeta,
    routers::{grpc::backend_client::BasicWorkerBuilder, RouterFactory},
    tenant::TenantKey,
};
use smg_test_harness::{
    create_test_context_with_tokenizer_registry, mock_mcp_server::MockMCPServer,
    scripted_tokenizer::ScriptedTokenizer, scripted_worker::ScriptedWorker,
};
use smg_worker::identity::basic::{ConnectionMode, RuntimeType, WorkerType};
use tokio::{net::TcpListener, time::timeout};

smg::stock_allocator!();

const MODEL: &str = "responses-tool-loop-pins-model";

/// The base64 characters of one image of the request, and its images.
const IMAGE_TEXT: usize = 1 << 20;
const IMAGES: usize = 4;

/// What the model says until the loop has answered its calls.
const TOOL_CALL: &str = r#"<tool_call>{"name":"brave_web_search","arguments":{"query":"Rust release notes"}}</tool_call>"#;

/// Writes a text part as its text and any other part as a marker, so the
/// prompt holds no image text.
const CHAT_TEMPLATE: &str = "{% for message in messages %}{% if message['content'] is string %}{{ message['content'] }}{% elif message['content'] %}{% for part in message['content'] %}{% if part['type'] == 'text' %}{{ part['text'] }}{% else %}<image>{% endif %}{% endfor %}{% endif %}\n{% endfor %}";

/// The most a turn behind the first may allocate on the thread of its
/// request where the message holds the four images: under a third of an
/// image text over what such a turn allocates.
const PIN: u64 = 5_898_240;

/// The same for a message with no image.
const TEXT_PIN: u64 = 458_752;

/// One `POST /v1/responses` of a user message, with the four images or of its
/// text alone, to a model that calls the hosted tool `tool_results` times and
/// then answers: the bytes this thread allocated while the route ran, and the
/// calls the tool server took.
#[expect(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::disallowed_methods,
    reason = "test helper: failures should panic; the in-process worker is aborted after the request"
)]
async fn loop_of(tool_results: usize, images: bool) -> (u64, usize) {
    let mut mcp = MockMCPServer::start().await.unwrap();
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = listener.local_addr().unwrap().port();
    let server = tokio::spawn(
        ScriptedWorker {
            output_tokens: 2,
            finish_reasons: vec!["stop"],
            generation: Default::default(),
            requests: Default::default(),
        }
        .serve(listener),
    );
    let worker = Arc::new(
        BasicWorkerBuilder::new(format!("grpc://127.0.0.1:{port}"))
            .worker_type(WorkerType::Regular)
            .connection_mode(ConnectionMode::Grpc)
            .runtime_type(RuntimeType::TokenSpeed)
            .model(ModelCard::new(MODEL))
            .health_config(HealthCheckConfig {
                disable_health_check: true,
                ..Default::default()
            })
            .build(),
    );
    let mut config = RouterConfig::builder()
        .mode(RoutingMode::Regular {
            worker_urls: vec![],
        })
        .grpc_connection()
        .random_policy()
        .host("127.0.0.1")
        .port(0)
        .max_payload_size(64 * 1024 * 1024)
        .build_unchecked();
    config.health_check.disable_health_check = true;
    config.tool_call_parser = Some("qwen3".to_string());
    let tokenizers = Arc::new(TokenizerRegistry::new());
    let tokenizer: Arc<dyn Tokenizer> = Arc::new(
        ScriptedTokenizer::from_chunks(vec![TOOL_CALL.to_string()])
            .with_final_answer(tool_results, "Search complete.")
            .rendering_media_as_text()
            .with_chat_template(CHAT_TEMPLATE)
            .unwrap(),
    );
    tokenizers
        .load(
            "tokenizer-id",
            MODEL,
            "test",
            || async move { Ok(tokenizer) },
        )
        .await
        .unwrap();
    let context = create_test_context_with_tokenizer_registry(config, tokenizers).await;
    let hosted: smg_mcp::McpServerConfig = serde_json::from_value(json!({
        "name": "brave", "protocol": "streamable", "url": mcp.url(),
        "builtin_type": "web_search_preview", "builtin_tool_name": "brave_web_search"
    }))
    .unwrap();
    context
        .mcp_orchestrator
        .get()
        .unwrap()
        .connect_static_server(&hosted)
        .await
        .unwrap();
    context
        .mcp_format_registry
        .populate_from_server_config(&hosted);
    context.worker_registry.register(worker).unwrap();
    let router = RouterFactory::create_router(&context).await.unwrap();
    let tenant = TenantRequestMeta::new(TenantKey::new("test-tenant"));

    let image = format!("data:image/jpeg;base64,{}", "A".repeat(IMAGE_TEXT));
    let mut content = vec![json!({"type": "input_text", "text": "What do these four show?"})];
    if images {
        content.extend((0..IMAGES).map(|_| json!({"type": "input_image", "image_url": image})));
    }
    let request = serde_json::from_value(json!({
        "model": MODEL, "stream": false, "store": false, "max_output_tokens": 16,
        "input": [
            {"type": "additional_tools", "role": "developer", "tools": [
                {"type": "web_search_preview", "search_context_size": "low"}
            ]},
            {"type": "message", "role": "user", "content": content}
        ]
    }))
    .unwrap();

    let allocated = tikv_jemalloc_ctl::thread::allocatedp::read().expect("thread.allocatedp");
    let before = allocated.get();
    let (status, bytes) = timeout(Duration::from_secs(60), async {
        let response = router.route_responses(None, &tenant, request, MODEL).await;
        let status = response.status();
        (
            status,
            to_bytes(response.into_body(), 1024 * 1024).await.unwrap(),
        )
    })
    .await
    .expect("the Responses answer ends");
    let allocated = allocated.get() - before;
    server.abort();
    assert_eq!(
        status,
        StatusCode::OK,
        "{}",
        String::from_utf8_lossy(&bytes)
    );
    let calls = mcp.call_count();
    mcp.stop().await;
    (allocated, calls)
}

/// Two loops over the same request, of two turns and of six: what each of the
/// four turns between them allocates on the thread of the request, and the
/// two loops.
async fn a_later_turn(images: bool) -> (u64, u64, u64) {
    // What the process sets up once is paid by a loop that is not counted.
    loop_of(1, images).await;
    let (short, short_calls) = loop_of(1, images).await;
    let (long, long_calls) = loop_of(5, images).await;
    assert_eq!(
        (short_calls, long_calls),
        (1, 5),
        "the calls the tool server took in the two loops"
    );
    (long.saturating_sub(short) / 4, short, long)
}

/// A turn behind the first allocates under the pin. A loop that converts its
/// whole input again on every turn copies every image text of the request
/// once more a turn, and one image text more breaks the pin.
#[tokio::test]
async fn a_turn_of_the_tool_loop_copies_no_image_text_of_an_earlier_turn() {
    let (a_turn, short, long) = a_later_turn(true).await;
    assert!(
        a_turn <= PIN,
        "a turn behind the first allocates {a_turn} bytes on its thread (a loop of two turns \
         {short}, of six {long}); the pin is {PIN}"
    );
}

/// A turn of a loop over a message with no image allocates under its pin. The
/// pin bounds the bytes of the whole turn; that such a loop copies no earlier
/// text again is held by the lib case
/// `a_text_tool_loop_whose_requests_come_back_folds_the_new_items_alone`.
#[tokio::test]
async fn a_turn_of_a_tool_loop_without_an_image_allocates_under_its_pin() {
    let (a_turn, short, long) = a_later_turn(false).await;
    assert!(
        a_turn <= TEXT_PIN,
        "a turn of a loop without an image allocates {a_turn} bytes on its thread (a loop of \
         two turns {short}, of six {long}); the pin is {TEXT_PIN}"
    );
}
