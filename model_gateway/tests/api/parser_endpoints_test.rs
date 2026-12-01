use std::sync::Arc;

use axum::{
    body::Body,
    extract::Request,
    http::{header::CONTENT_TYPE, StatusCode},
};
use reqwest::Client;
use serde_json::json;
use smg::{
    app_context::AppContext,
    config::{ParserChoice, RouterConfig, RoutingMode},
    routers::{grpc::utils::ALIASES, RouterFactory, RouterTrait},
};
use symphony::formats::Table;
use tower::ServiceExt;

use crate::common::{
    create_test_context_with_parsers,
    mock_worker::{MockWorker, MockWorkerConfig},
    test_app::create_test_app_with_context,
};

/// Test context that manages mock workers and app
struct ParserTestContext {
    workers: Vec<MockWorker>,
    router: Arc<dyn RouterTrait>,
    _client: Client,
    _config: RouterConfig,
    app_context: Arc<AppContext>,
}

impl ParserTestContext {
    async fn new(worker_configs: Vec<MockWorkerConfig>) -> Self {
        Self::new_with_config(Self::config(), worker_configs).await
    }

    /// The router config of these tests, with the default parser choice.
    fn config() -> RouterConfig {
        // Create router config with parser support enabled
        let mut config = RouterConfig::builder()
            .regular_mode(vec![])
            .random_policy()
            .host("127.0.0.1")
            .port(3003)
            .max_payload_size(256 * 1024 * 1024)
            .request_timeout_secs(600)
            .worker_startup_timeout_secs(1)
            .worker_startup_check_interval_secs(1)
            .max_concurrent_requests(64)
            .queue_timeout_secs(60)
            .build_unchecked();
        config.health_check.disable_health_check = true;
        config
    }

    #[expect(clippy::unwrap_used, reason = "test helper with known-valid setup")]
    async fn new_with_config(
        mut config: RouterConfig,
        worker_configs: Vec<MockWorkerConfig>,
    ) -> Self {
        let mut workers = Vec::new();
        let mut worker_urls = Vec::new();

        // Start mock workers if any
        for worker_config in worker_configs {
            let mut worker = MockWorker::new(worker_config);
            let url = worker.start().await.unwrap();
            worker_urls.push(url);
            workers.push(worker);
        }

        if !workers.is_empty() {
            tokio::time::sleep(tokio::time::Duration::from_millis(200)).await;
        }

        // Update config with worker URLs if not already set
        match &mut config.mode {
            RoutingMode::Regular {
                worker_urls: ref mut urls,
            }
            | RoutingMode::OpenAI {
                worker_urls: ref mut urls,
            } if urls.is_empty() => {
                urls.clone_from(&worker_urls);
            }
            _ => {} // PrefillDecode mode has its own setup
        }

        let client = smg::server::http_client_builder()
            .timeout(std::time::Duration::from_secs(config.request_timeout_secs))
            .build()
            .unwrap();

        // Create app context with parser factories initialized
        let app_context = create_test_context_with_parsers(config.clone()).await;

        // Create router
        let router = RouterFactory::create_router(&app_context).await.unwrap();
        let router = Arc::from(router);

        Self {
            workers,
            router,
            _client: client,
            _config: config,
            app_context,
        }
    }

    fn create_app(&self) -> axum::Router {
        create_test_app_with_context(Arc::clone(&self.router), Arc::clone(&self.app_context))
    }

    async fn shutdown(mut self) {
        for worker in &mut self.workers {
            worker.stop().await;
        }
    }
}

#[cfg(test)]
mod parse_function_call_tests {
    use super::*;

    #[tokio::test]
    async fn test_parse_function_call_success() {
        let ctx = ParserTestContext::new(vec![]).await;
        let app = ctx.create_app();

        let payload = json!({
            "text": r#"I need to call the weather function <tool_call>{"function_name": "get_weather", "parameters": {"location": "Beijing"}}</tool_call>"#,
            "tool_call_parser": "json",
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": "get_weather",
                        "description": "Get weather information",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "location": {
                                    "type": "string",
                                    "description": "The location"
                                }
                            },
                            "required": ["location"]
                        }
                    }
                }
            ]
        });

        let req = Request::builder()
            .method("POST")
            .uri("/parse/function_call")
            .header(CONTENT_TYPE, "application/json")
            .body(Body::from(serde_json::to_string(&payload).unwrap()))
            .unwrap();

        let resp = app.oneshot(req).await.unwrap();

        // Parser endpoint should return 200 for valid requests
        assert_eq!(
            resp.status(),
            StatusCode::OK,
            "Expected OK (200), got {}",
            resp.status()
        );

        // Verify response contains tool_calls
        let body = axum::body::to_bytes(resp.into_body(), usize::MAX)
            .await
            .unwrap();
        let body_json: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(body_json["success"], true);
        assert!(body_json["tool_calls"].is_array());

        ctx.shutdown().await;
    }

    #[tokio::test]
    async fn test_parse_function_call_invalid_parser() {
        let ctx = ParserTestContext::new(vec![]).await;
        let app = ctx.create_app();

        let payload = json!({
            "text": "some text",
            "tool_call_parser": "nonexistent_parser",
            "tools": []
        });

        let req = Request::builder()
            .method("POST")
            .uri("/parse/function_call")
            .header(CONTENT_TYPE, "application/json")
            .body(Body::from(serde_json::to_string(&payload).unwrap()))
            .unwrap();

        let resp = app.oneshot(req).await.unwrap();

        // Should return 400 (parser not found)
        assert_eq!(
            resp.status(),
            StatusCode::BAD_REQUEST,
            "Expected BAD_REQUEST (400), got {}",
            resp.status()
        );

        let body = axum::body::to_bytes(resp.into_body(), usize::MAX)
            .await
            .unwrap();
        let body_json: serde_json::Value = serde_json::from_slice(&body).unwrap();

        assert_eq!(body_json["success"], false);

        ctx.shutdown().await;
    }

    #[tokio::test]
    async fn test_parse_function_call_missing_fields() {
        let ctx = ParserTestContext::new(vec![]).await;
        let app = ctx.create_app();

        // Missing 'text' field
        let payload = json!({
            "tool_call_parser": "json",
            "tools": []
        });

        let req = Request::builder()
            .method("POST")
            .uri("/parse/function_call")
            .header(CONTENT_TYPE, "application/json")
            .body(Body::from(serde_json::to_string(&payload).unwrap()))
            .unwrap();

        let resp = app.clone().oneshot(req).await.unwrap();

        assert_eq!(resp.status(), StatusCode::BAD_REQUEST);

        // Missing 'tool_call_parser' field
        let payload = json!({
            "text": "some text",
            "tools": []
        });

        let req = Request::builder()
            .method("POST")
            .uri("/parse/function_call")
            .header(CONTENT_TYPE, "application/json")
            .body(Body::from(serde_json::to_string(&payload).unwrap()))
            .unwrap();

        let resp = app.clone().oneshot(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::BAD_REQUEST);

        ctx.shutdown().await;
    }

    #[tokio::test]
    async fn test_parse_function_call_empty_text() {
        let ctx = ParserTestContext::new(vec![]).await;
        let app = ctx.create_app();

        let payload = json!({
            "text": "",
            "tool_call_parser": "json",
            "tools": []
        });

        let req = Request::builder()
            .method("POST")
            .uri("/parse/function_call")
            .header(CONTENT_TYPE, "application/json")
            .body(Body::from(serde_json::to_string(&payload).unwrap()))
            .unwrap();

        let resp = app.oneshot(req).await.unwrap();

        // Parser should handle empty text gracefully - return 200
        assert_eq!(
            resp.status(),
            StatusCode::OK,
            "Expected OK (200), got {}",
            resp.status()
        );

        ctx.shutdown().await;
    }
}

#[cfg(test)]
mod separate_reasoning_tests {
    use super::*;

    #[tokio::test]
    async fn test_separate_reasoning_success() {
        let ctx = ParserTestContext::new(vec![]).await;
        let app = ctx.create_app();

        let payload = json!({
            "text": "<think>Let me think about this problem. The user is asking for help.</think>Sure, I can help you with that.",
            "reasoning_parser": "step3"
        });

        let req = Request::builder()
            .method("POST")
            .uri("/parse/reasoning")
            .header(CONTENT_TYPE, "application/json")
            .body(Body::from(serde_json::to_string(&payload).unwrap()))
            .unwrap();

        let resp = app.oneshot(req).await.unwrap();

        // Should return 200 with parser factory initialized
        assert_eq!(
            resp.status(),
            StatusCode::OK,
            "Expected OK (200), got {}",
            resp.status()
        );

        let body = axum::body::to_bytes(resp.into_body(), usize::MAX)
            .await
            .unwrap();
        let body_json: serde_json::Value = serde_json::from_slice(&body).unwrap();

        // Check response structure
        assert_eq!(body_json["success"], true);
        assert!(body_json.get("normal_text").is_some());
        assert!(body_json.get("reasoning_text").is_some());

        ctx.shutdown().await;
    }

    #[tokio::test]
    async fn test_separate_reasoning_invalid_parser() {
        let ctx = ParserTestContext::new(vec![]).await;
        let app = ctx.create_app();

        let payload = json!({
            "text": "some text",
            "reasoning_parser": "invalid_parser_type"
        });

        let req = Request::builder()
            .method("POST")
            .uri("/parse/reasoning")
            .header(CONTENT_TYPE, "application/json")
            .body(Body::from(serde_json::to_string(&payload).unwrap()))
            .unwrap();

        let resp = app.oneshot(req).await.unwrap();

        // Should return 400 (parser not found)
        assert_eq!(
            resp.status(),
            StatusCode::BAD_REQUEST,
            "Expected BAD_REQUEST (400), got {}",
            resp.status()
        );

        let body = axum::body::to_bytes(resp.into_body(), usize::MAX)
            .await
            .unwrap();
        let body_json: serde_json::Value = serde_json::from_slice(&body).unwrap();

        assert_eq!(body_json["success"], false);

        ctx.shutdown().await;
    }

    #[tokio::test]
    async fn test_separate_reasoning_missing_fields() {
        let ctx = ParserTestContext::new(vec![]).await;
        let app = ctx.create_app();

        // Missing 'text' field
        let payload = json!({
            "reasoning_parser": "step3"
        });

        let req = Request::builder()
            .method("POST")
            .uri("/parse/reasoning")
            .header(CONTENT_TYPE, "application/json")
            .body(Body::from(serde_json::to_string(&payload).unwrap()))
            .unwrap();

        let resp = app.clone().oneshot(req).await.unwrap();

        assert_eq!(resp.status(), StatusCode::BAD_REQUEST);

        // Missing 'reasoning_parser' field
        let payload = json!({
            "text": "some text"
        });

        let req = Request::builder()
            .method("POST")
            .uri("/parse/reasoning")
            .header(CONTENT_TYPE, "application/json")
            .body(Body::from(serde_json::to_string(&payload).unwrap()))
            .unwrap();

        let resp = app.clone().oneshot(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::BAD_REQUEST);

        ctx.shutdown().await;
    }

    #[tokio::test]
    async fn test_separate_reasoning_empty_text() {
        let ctx = ParserTestContext::new(vec![]).await;
        let app = ctx.create_app();

        let payload = json!({
            "text": "",
            "reasoning_parser": "step3"
        });

        let req = Request::builder()
            .method("POST")
            .uri("/parse/reasoning")
            .header(CONTENT_TYPE, "application/json")
            .body(Body::from(serde_json::to_string(&payload).unwrap()))
            .unwrap();

        let resp = app.oneshot(req).await.unwrap();

        // Parser should handle empty text gracefully
        assert_eq!(
            resp.status(),
            StatusCode::OK,
            "Expected OK (200), got {}",
            resp.status()
        );

        ctx.shutdown().await;
    }

    #[tokio::test]
    async fn test_separate_reasoning_without_reasoning_tags() {
        let ctx = ParserTestContext::new(vec![]).await;
        let app = ctx.create_app();

        let payload = json!({
            "text": "Just a normal text without any reasoning tags",
            "reasoning_parser": "step3"
        });

        let req = Request::builder()
            .method("POST")
            .uri("/parse/reasoning")
            .header(CONTENT_TYPE, "application/json")
            .body(Body::from(serde_json::to_string(&payload).unwrap()))
            .unwrap();

        let resp = app.oneshot(req).await.unwrap();

        // Should return 200, parser should handle gracefully
        assert_eq!(
            resp.status(),
            StatusCode::OK,
            "Expected OK (200), got {}",
            resp.status()
        );

        let body = axum::body::to_bytes(resp.into_body(), usize::MAX)
            .await
            .unwrap();
        let body_json: serde_json::Value = serde_json::from_slice(&body).unwrap();

        assert_eq!(body_json["success"], true);
        // When there are no reasoning tags, parser returns empty normal_text and empty reasoning_text
        // since the detect_and_parse_reasoning method only extracts if it finds reasoning markers
        assert!(body_json.get("normal_text").is_some());
        assert!(body_json.get("reasoning_text").is_some());

        ctx.shutdown().await;
    }

    #[tokio::test]
    async fn test_separate_reasoning_multiple_reasoning_blocks() {
        let ctx = ParserTestContext::new(vec![]).await;
        let app = ctx.create_app();

        // Some parsers may handle multiple reasoning blocks
        let payload = json!({
            "text": "<think>First thought</think>Text 1<think>Second thought</think>Text 2",
            "reasoning_parser": "step3"
        });

        let req = Request::builder()
            .method("POST")
            .uri("/parse/reasoning")
            .header(CONTENT_TYPE, "application/json")
            .body(Body::from(serde_json::to_string(&payload).unwrap()))
            .unwrap();

        let resp = app.oneshot(req).await.unwrap();

        // Should handle multiple blocks gracefully
        assert_eq!(
            resp.status(),
            StatusCode::OK,
            "Expected OK (200), got {}",
            resp.status()
        );

        ctx.shutdown().await;
    }
}

#[cfg(test)]
mod api_routing_tests {
    use super::*;

    #[tokio::test]
    async fn test_admin_routes_accessible() {
        let ctx = ParserTestContext::new(vec![]).await;
        let app = ctx.create_app();

        // Test that both endpoints exist and are accessible (even if parser factory not initialized)
        let payload = json!({
            "text": "test",
            "tool_call_parser": "json",
            "tools": []
        });

        let req = Request::builder()
            .method("POST")
            .uri("/parse/function_call")
            .header(CONTENT_TYPE, "application/json")
            .body(Body::from(serde_json::to_string(&payload).unwrap()))
            .unwrap();

        let resp = app.clone().oneshot(req).await.unwrap();

        // Should not be 404
        assert_ne!(resp.status(), StatusCode::NOT_FOUND);

        let payload = json!({
            "text": "test",
            "reasoning_parser": "step3"
        });

        let req = Request::builder()
            .method("POST")
            .uri("/parse/reasoning")
            .header(CONTENT_TYPE, "application/json")
            .body(Body::from(serde_json::to_string(&payload).unwrap()))
            .unwrap();

        let resp = app.oneshot(req).await.unwrap();

        // Should not be 404
        assert_ne!(resp.status(), StatusCode::NOT_FOUND);

        ctx.shutdown().await;
    }

    #[tokio::test]
    async fn test_endpoints_only_accept_post() {
        let ctx = ParserTestContext::new(vec![]).await;
        let app = ctx.create_app();

        // Test GET request to parse/function_call
        let req = Request::builder()
            .method("GET")
            .uri("/parse/function_call")
            .body(Body::empty())
            .unwrap();

        let resp = app.clone().oneshot(req).await.unwrap();

        // Should not accept GET (should be 405 or 404)
        assert!(
            resp.status() == StatusCode::METHOD_NOT_ALLOWED
                || resp.status() == StatusCode::NOT_FOUND,
            "Expected METHOD_NOT_ALLOWED (405) or NOT_FOUND (404), got {}",
            resp.status()
        );

        // Test GET request to parse/reasoning
        let req = Request::builder()
            .method("GET")
            .uri("/parse/reasoning")
            .body(Body::empty())
            .unwrap();

        let resp = app.oneshot(req).await.unwrap();

        // Should not accept GET
        assert!(
            resp.status() == StatusCode::METHOD_NOT_ALLOWED
                || resp.status() == StatusCode::NOT_FOUND,
            "Expected METHOD_NOT_ALLOWED (405) or NOT_FOUND (404), got {}",
            resp.status()
        );

        ctx.shutdown().await;
    }

    /// `qwen3` on the function-call route and `qwen` on the reasoning route are no older
    /// parser's name: the Qwen3 table answers to both, and each route leaves the other's part
    /// of the text as written.
    #[tokio::test]
    async fn a_name_only_a_table_answers_to_is_read_by_the_table_on_both_routes() {
        let ctx = ParserTestContext::new(vec![]).await;
        let app = ctx.create_app();
        let call = "<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Paris\"}}\n</tool_call>";
        let text = format!("<think>plan</think>Checking.{call}");
        let tools = weather_tools();
        let cases = [
            (
                "/parse/function_call",
                json!({"text": text, "tool_call_parser": "qwen3", "tools": tools}),
                json!({
                    "remaining_text": "<think>plan</think>Checking.",
                    "tool_calls": [{"function": {
                        "name": "get_weather",
                        "arguments": "{\"city\": \"Paris\"}"
                    }}],
                    "success": true
                }),
            ),
            (
                "/parse/reasoning",
                json!({"text": text, "reasoning_parser": "qwen"}),
                json!({
                    "normal_text": format!("Checking.{call}"),
                    "reasoning_text": "plan",
                    "success": true
                }),
            ),
        ];
        for (path, payload, read) in cases {
            let (status, body) = answer(&app, path, payload).await;
            assert_eq!(status, StatusCode::OK, "{path}");
            assert_eq!(body, read, "{path}");
        }
        ctx.shutdown().await;
    }

    /// Under the legacy parser choice both routes read with the older parsers, as a chat
    /// completion does then: the two names of the case above, which only a table answers to, are
    /// refused as unknown names, and `json` on the function-call route reads the call list
    /// inside `<TOOLCALL>` tags that its table reads as text. A text over the size limit of a
    /// table's read is refused as an unknown name too, not with its size: no table would have
    /// read it under this choice.
    #[tokio::test]
    async fn under_the_legacy_parser_choice_both_routes_read_with_the_older_parsers() {
        let mut config = ParserTestContext::config();
        config.parser = ParserChoice::Legacy;
        let ctx = ParserTestContext::new_with_config(config, vec![]).await;
        let app = ctx.create_app();
        let text = "<think>plan</think>Checking.";
        let list = "<TOOLCALL>[{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Paris\"}}]</TOOLCALL>";
        let tools = weather_tools();

        let payload = json!({"text": text, "tool_call_parser": "qwen3", "tools": tools});
        let (status, body) = answer(&app, "/parse/function_call", payload).await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert_eq!(body["error"], json!("Unknown tool parser: qwen3"));

        let payload = json!({"text": text, "reasoning_parser": "qwen"});
        let (status, body) = answer(&app, "/parse/reasoning", payload).await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert_eq!(body["error"], json!("Unknown reasoning parser: qwen"));

        let payload = json!({"text": list, "tool_call_parser": "json", "tools": tools});
        let (status, body) = answer(&app, "/parse/function_call", payload).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(
            body["tool_calls"][0]["function"]["name"],
            json!("get_weather")
        );
        assert_eq!(body["remaining_text"], json!("<TOOLCALL></TOOLCALL>"));

        let over = "a".repeat(4 * 1024 * 1024 + 1);
        let payload = json!({"text": over, "tool_call_parser": "qwen3", "tools": tools});
        let (status, body) = answer(&app, "/parse/function_call", payload).await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert_eq!(body["error"], json!("Unknown tool parser: qwen3"));
        ctx.shutdown().await;
    }

    /// The one tool the cases declare.
    fn weather_tools() -> serde_json::Value {
        json!([{
            "type": "function",
            "function": {
                "name": "get_weather",
                "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}
            }
        }])
    }

    /// The status and the JSON that `path` answers to `payload`.
    async fn answer(
        app: &axum::Router,
        path: &str,
        payload: serde_json::Value,
    ) -> (StatusCode, serde_json::Value) {
        let req = Request::builder()
            .method("POST")
            .uri(path)
            .header(CONTENT_TYPE, "application/json")
            .body(Body::from(payload.to_string()))
            .unwrap();
        let resp = app.clone().oneshot(req).await.unwrap();
        let status = resp.status();
        let body = axum::body::to_bytes(resp.into_body(), usize::MAX)
            .await
            .unwrap();
        (status, serde_json::from_slice(&body).unwrap())
    }

    /// The two routes in a row under a table that frames each message (`inkling`): the reasoning
    /// route takes the thought out and hands the rest on with the frame of each message as the
    /// model wrote it, and of that text the function-call route reads the answer and both calls.
    #[tokio::test]
    async fn a_framed_text_the_reasoning_route_hands_on_reads_its_answer_and_both_calls() {
        let ctx = ParserTestContext::new(vec![]).await;
        let app = ctx.create_app();
        let call = |city: &str| {
            format!(
                "<|message_model|>get_weather<|content_invoke_tool_json|>{{\"name\":\"get_weather\",\"args\":{{\"city\":\"{city}\"}}}}<|end_message|>"
            )
        };
        let handed = format!(
            "<|end_message|><|message_model|><|content_text|>Checking now.<|end_message|>{}{}",
            call("Paris"),
            call("Rome")
        );
        let text = format!("<|content_thinking|>plan{handed}");
        let (status, body) = answer(
            &app,
            "/parse/reasoning",
            json!({"text": text, "reasoning_parser": "inkling"}),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(
            body,
            json!({"normal_text": handed, "reasoning_text": "plan", "success": true})
        );
        let (status, body) = answer(
            &app,
            "/parse/function_call",
            json!({"text": handed, "tool_call_parser": "inkling", "tools": weather_tools()}),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(
            body,
            json!({
                "remaining_text": "Checking now.",
                "tool_calls": [
                    {"function": {"name": "get_weather", "arguments": "{\"city\":\"Paris\"}"}},
                    {"function": {"name": "get_weather", "arguments": "{\"city\":\"Rome\"}"}}
                ],
                "success": true
            })
        );
        ctx.shutdown().await;
    }

    /// The reasoning route alone under a table that frames each message (`inkling`): a turn with
    /// no call is the thought and the answer as the table reads them, the answer without its
    /// frame, with a thought before it or with none, and with its end mark or cut short of it.
    #[tokio::test]
    async fn a_framed_turn_with_no_call_reads_its_answer_alone_on_the_reasoning_route() {
        let ctx = ParserTestContext::new(vec![]).await;
        let app = ctx.create_app();
        let cases = [
            ("<|content_text|>Hello!<|end_message|>", ""),
            ("<|content_text|>Hello!", ""),
            (
                "<|content_thinking|>plan<|end_message|><|message_model|><|content_text|>Hello!<|end_message|>",
                "plan",
            ),
        ];
        for (text, thought) in cases {
            let (status, body) = answer(
                &app,
                "/parse/reasoning",
                json!({"text": text, "reasoning_parser": "inkling"}),
            )
            .await;
            assert_eq!(status, StatusCode::OK, "{text}");
            assert_eq!(
                body,
                json!({"normal_text": "Hello!", "reasoning_text": thought, "success": true}),
                "{text}"
            );
        }
        ctx.shutdown().await;
    }

    /// Where its table meets a call, with no tool declared, the reasoning route hands the text on
    /// with the call as the model wrote it and, under a table that frames its messages, with
    /// the frame of each message; only a marker that also opens the thought is not shown, and
    /// neither text here holds one: a call the table gives up (under `inkling` a message that
    /// names a tool and writes no call, handed on with every frame), and a call it tells (under
    /// `lfm2.5` a list of calls between its markers, handed on with them).
    #[tokio::test]
    async fn a_call_the_table_tells_or_gives_up_is_handed_on_as_written() {
        let ctx = ParserTestContext::new(vec![]).await;
        let app = ctx.create_app();
        let cases = [
            (
                "inkling",
                "<|content_text|>Checking now.<|end_message|><|message_model|>get_weather<|end_message|>",
            ),
            (
                "lfm2.5",
                "Checking now.<|tool_call_start|>[get_weather(city=\"Paris\")]<|tool_call_end|>",
            ),
        ];
        for (name, text) in cases {
            let (status, body) = answer(
                &app,
                "/parse/reasoning",
                json!({"text": text, "reasoning_parser": name}),
            )
            .await;
            assert_eq!(status, StatusCode::OK, "{name}");
            assert_eq!(
                body,
                json!({"normal_text": text, "reasoning_text": "", "success": true}),
                "{name}"
            );
        }
        ctx.shutdown().await;
    }

    /// A route carries no prompt, and the prompt of `kimi_k3` opens the answer by a marker of its
    /// own: a text that ends with the close of that answer began inside it, so both routes read
    /// the close and give the answer back without it.
    #[tokio::test]
    async fn an_answer_the_prompt_opened_is_read_to_its_close_on_both_routes() {
        let ctx = ParserTestContext::new(vec![]).await;
        let app = ctx.create_app();
        let cases = [
            (
                "/parse/function_call",
                json!({
                    "text": "Checking now.<|close|>response<|sep|>",
                    "tool_call_parser": "kimi_k3",
                    "tools": weather_tools()
                }),
                json!({"remaining_text": "Checking now.", "tool_calls": [], "success": true}),
            ),
            (
                "/parse/reasoning",
                json!({"text": "Hello!<|close|>response<|sep|>", "reasoning_parser": "kimi_k3"}),
                json!({"normal_text": "Hello!", "reasoning_text": "", "success": true}),
            ),
        ];
        for (path, payload, read) in cases {
            let (status, body) = answer(&app, path, payload).await;
            assert_eq!(status, StatusCode::OK, "{path}");
            assert_eq!(body, read, "{path}");
        }
        ctx.shutdown().await;
    }

    /// The reasoning route under six names, each with a thought between its tags, with the
    /// closing tag alone and with no tag; a route carries no prompt to say where a text begins.
    /// `deepseek_r1` and `qwen3_thinking` are names no table answers to: their older parsers
    /// begin inside the thought, so a text with no tag is a thought whole. The tables of
    /// `qwen3`, `kimi_thinking` and `step3` begin inside the thought where the closing tag comes
    /// first, and a text with no tag is the answer. `minimax` reads with the table of its family's
    /// current line, whose thought has other tags: these tags are text.
    #[tokio::test]
    async fn a_thought_name_reads_its_tag_pair_the_closing_tag_alone_and_no_tag() {
        let ctx = ParserTestContext::new(vec![]).await;
        let app = ctx.create_app();
        let pair = "<think>plan</think>answer";
        let close = "plan</think>answer";
        let none = "an answer with no tag";
        // The name, the text, the normal text and the reasoning text.
        let rows = [
            ("deepseek_r1", pair, "answer", "plan"),
            ("deepseek_r1", close, "answer", "plan"),
            ("deepseek_r1", none, "", none),
            ("qwen3_thinking", pair, "answer", "plan"),
            ("qwen3_thinking", close, "answer", "plan"),
            ("qwen3_thinking", none, "", none),
            ("step3", pair, "answer", "plan"),
            ("step3", close, "answer", "plan"),
            ("step3", none, none, ""),
            ("qwen3", pair, "answer", "plan"),
            ("qwen3", close, "answer", "plan"),
            ("qwen3", none, none, ""),
            ("kimi_thinking", pair, "answer", "plan"),
            ("kimi_thinking", close, "answer", "plan"),
            ("kimi_thinking", none, none, ""),
            ("minimax", pair, pair, ""),
            ("minimax", close, close, ""),
            ("minimax", none, none, ""),
        ];
        for (name, text, normal, thought) in rows {
            let payload = json!({"text": text, "reasoning_parser": name});
            let (status, body) = answer(&app, "/parse/reasoning", payload).await;
            assert_eq!(status, StatusCode::OK, "{name}: {text}");
            let read = json!({"normal_text": normal, "reasoning_text": thought, "success": true});
            assert_eq!(body, read, "{name}: {text}");
        }
        ctx.shutdown().await;
    }

    /// A text that closes a thought it never opened (`plan</think>answer`), through each route
    /// under `step3`, a name of both kinds that a table answers to. A route carries no prompt,
    /// so the table is told that nothing is open, and it takes the closing tag for the end of a
    /// thought, as the older parser of the name does, which begins inside its thought. Under
    /// either parser choice the reasoning route answers the thought and the answer, and the
    /// function-call route, which leaves a thought to the reasoning route, hands the text on
    /// whole.
    #[tokio::test]
    async fn a_text_that_closes_a_thought_it_never_opened_reads_alike_on_each_route() {
        let text = "plan</think>answer";
        let tools = weather_tools();
        let mut read = Vec::new();
        for choice in [ParserChoice::Legacy, ParserChoice::Symphony] {
            let mut config = ParserTestContext::config();
            config.parser = choice;
            let ctx = ParserTestContext::new_with_config(config, vec![]).await;
            let app = ctx.create_app();
            let payload = json!({"text": text, "reasoning_parser": "step3"});
            let reasoning = answer(&app, "/parse/reasoning", payload).await;
            let payload = json!({"text": text, "tool_call_parser": "step3", "tools": tools});
            let calling = answer(&app, "/parse/function_call", payload).await;
            read.push((reasoning, calling));
            ctx.shutdown().await;
        }
        let told = json!({"normal_text": "answer", "reasoning_text": "plan", "success": true});
        let handed_on = json!({"remaining_text": text, "tool_calls": [], "success": true});
        let both = ((StatusCode::OK, told), (StatusCode::OK, handed_on));
        assert_eq!(read, [both.clone(), both]);
    }

    /// The size limit of a table's read, on the reasoning route under `qwen3`. A text of exactly
    /// 4 MiB is read by the table, which ends a thought at a closing tag alone. One byte more and
    /// the route answers as it did before: the older parser of that name refuses a text of that
    /// size. A name that only a table answers to (`qwen3` on the function-call route, `json` on
    /// the reasoning route) is refused with the size then, not as an unknown name. A name
    /// nothing answers to stays an unknown name at that size.
    #[tokio::test]
    async fn a_text_over_four_mebibytes_is_left_to_the_older_parser_or_refused_with_its_size() {
        let ctx = ParserTestContext::new(vec![]).await;
        let app = ctx.create_app();
        let limit = 4 * 1024 * 1024;
        let head = "plan</think>";
        let at_the_limit = format!("{head}{}", "a".repeat(limit - head.len()));
        let one_over = format!("{at_the_limit}a");

        let payload = json!({"text": at_the_limit, "reasoning_parser": "qwen3"});
        let (status, body) = answer(&app, "/parse/reasoning", payload).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(body["reasoning_text"], json!("plan"));
        let rest = body["normal_text"].as_str().map(str::len);
        assert_eq!(rest, Some(limit - head.len()));

        let payload = json!({"text": one_over, "reasoning_parser": "qwen3"});
        let (status, body) = answer(&app, "/parse/reasoning", payload).await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert_eq!(body["success"], json!(false));

        let size = "text of 4194305 bytes exceeds the maximum of 4194304";
        let payload = json!({"text": at_the_limit, "tool_call_parser": "qwen3", "tools": []});
        let (status, _) = answer(&app, "/parse/function_call", payload).await;
        assert_eq!(status, StatusCode::OK);
        let payload = json!({"text": one_over, "tool_call_parser": "qwen3", "tools": []});
        let (status, body) = answer(&app, "/parse/function_call", payload).await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        let refusal = format!("Failed to parse function calls: {size}");
        assert_eq!(body["error"], json!(refusal));

        let payload = json!({"text": one_over, "reasoning_parser": "json"});
        let (status, body) = answer(&app, "/parse/reasoning", payload).await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        let refusal = format!("Failed to separate reasoning: {size}");
        assert_eq!(body["error"], json!(refusal));

        let payload = json!({"text": one_over, "tool_call_parser": "no_such_parser", "tools": []});
        let (status, body) = answer(&app, "/parse/function_call", payload).await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert_eq!(body["error"], json!("Unknown tool parser: no_such_parser"));
        ctx.shutdown().await;
    }

    /// The function-call route under two older tool-call parser names a table answers to.
    /// `qwen`: the arguments of a call come back as the model spelled them. `json`: the table
    /// reads a JSON answer, and a call list inside `<TOOLCALL>` tags, which the older parser of
    /// that name found anywhere in a text, is text. A text over the size limit of a table's read
    /// is not refused under such a name: the older parser of `qwen` reads it.
    #[tokio::test]
    async fn an_older_call_name_a_table_answers_to_is_read_by_the_table() {
        let ctx = ParserTestContext::new(vec![]).await;
        let app = ctx.create_app();
        let tools = weather_tools();
        let call = "<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Paris\"}}\n</tool_call>";
        let list = "<TOOLCALL>[{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Paris\"}}]</TOOLCALL>";
        let rows = [
            (
                "qwen",
                format!("<think>plan</think>Checking.{call}"),
                json!({
                    "remaining_text": "<think>plan</think>Checking.",
                    "tool_calls": [{"function": {
                        "name": "get_weather",
                        "arguments": "{\"city\": \"Paris\"}"
                    }}],
                    "success": true
                }),
            ),
            (
                "json",
                list.to_string(),
                json!({"remaining_text": list, "tool_calls": [], "success": true}),
            ),
        ];
        for (name, text, read) in rows {
            let payload = json!({"text": text, "tool_call_parser": name, "tools": tools});
            let (status, body) = answer(&app, "/parse/function_call", payload).await;
            assert_eq!(status, StatusCode::OK, "{name}");
            assert_eq!(body, read, "{name}");
        }

        let over = "a".repeat(4 * 1024 * 1024 + 1);
        let payload = json!({"text": over, "tool_call_parser": "qwen", "tools": tools});
        let (status, body) = answer(&app, "/parse/function_call", payload).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(body["tool_calls"], json!([]));
        let rest = body["remaining_text"].as_str().map(str::len);
        assert_eq!(rest, Some(over.len()));
        ctx.shutdown().await;
    }

    /// Every table's own name and every older name a table answers to is read on both routes:
    /// one text with a thought, an answer and a call answers 200 under each.
    #[tokio::test]
    async fn every_name_a_table_answers_to_is_read_on_both_routes() {
        let ctx = ParserTestContext::new(vec![]).await;
        let app = ctx.create_app();
        let tools = weather_tools();
        let text = "<think>plan</think>Checking.<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Paris\"}}\n</tool_call>";
        let tables = Table::ALL.iter().map(|table| table.name());
        let aliases = ALIASES.iter().map(|(alias, _)| *alias);
        for name in tables.chain(aliases) {
            let asks = [
                (
                    "/parse/function_call",
                    json!({"text": text, "tool_call_parser": name, "tools": tools}),
                ),
                (
                    "/parse/reasoning",
                    json!({"text": text, "reasoning_parser": name}),
                ),
            ];
            for (path, payload) in asks {
                let (status, body) = answer(&app, path, payload).await;
                assert_eq!(status, StatusCode::OK, "{name} on {path}: {body}");
                assert_eq!(body["success"], json!(true), "{name} on {path}");
            }
        }
        ctx.shutdown().await;
    }
}

/// The plain-body routes of the admin plane (the two parse routes, the two
/// profile routes) refuse a body the type does not take in the control
/// plane's envelope (`{"error", "code"}`), as the worker, WASM module and
/// tokenizer routes do, not with the framework's text/plain answer.
#[cfg(test)]
mod admin_body_refusals {
    use super::*;

    /// The status and the body of `body` posted to `path` under
    /// `content_type` (no header when `None`).
    async fn post(
        app: &axum::Router,
        path: &str,
        content_type: Option<&str>,
        body: &str,
    ) -> (StatusCode, String) {
        let mut req = Request::builder().method("POST").uri(path);
        if let Some(content_type) = content_type {
            req = req.header(CONTENT_TYPE, content_type);
        }
        let resp = app
            .clone()
            .oneshot(req.body(Body::from(body.to_string())).unwrap())
            .await
            .unwrap();
        let status = resp.status();
        let bytes = axum::body::to_bytes(resp.into_body(), usize::MAX)
            .await
            .unwrap();
        (status, String::from_utf8_lossy(&bytes).into_owned())
    }

    /// `text` is the control plane's envelope: an `error` string and the
    /// code `BAD_REQUEST`; the panic names the route and the body otherwise.
    fn assert_refusal(case: &str, status: StatusCode, text: &str) {
        assert_eq!(status, StatusCode::BAD_REQUEST, "{case}: {text}");
        let body: serde_json::Value = serde_json::from_str(text)
            .unwrap_or_else(|e| panic!("{case}: not the control plane's envelope ({e}): {text}"));
        assert_eq!(body["code"], "BAD_REQUEST", "{case}: {text}");
        assert!(body["error"].is_string(), "{case}: {text}");
    }

    /// An array, null, a string and broken JSON under `application/json`
    /// are a 400 in the envelope on the parse routes and on `/start_profile`;
    /// `/stop_profile` refuses the same bodies but an array, which serde
    /// reads as a struct of defaults from an empty positional form. An object
    /// under no content type is refused on the parse routes, whose body is
    /// required, and read as no body on the profile routes, whose optional
    /// form reads a request without a content-type header as no body, as
    /// the framework's does. A profile route with no body at all answers as
    /// it does with an empty object: the defaults.
    #[tokio::test]
    async fn the_plain_body_routes_refuse_a_body_the_type_does_not_take_in_the_envelope() {
        let ctx = ParserTestContext::new(vec![]).await;
        let app = ctx.create_app();
        let bodies = [
            (Some("application/json"), "[]"),
            (Some("application/json"), "null"),
            (Some("application/json"), r#""text""#),
            (Some("application/json"), "{not json"),
            (None, "{}"),
        ];
        for path in [
            "/parse/function_call",
            "/parse/reasoning",
            "/start_profile",
            "/stop_profile",
        ] {
            for (content_type, body) in bodies {
                if path == "/stop_profile" && body == "[]" {
                    continue;
                }
                if path.ends_with("_profile") && content_type.is_none() {
                    continue;
                }
                let (status, text) = post(&app, path, content_type, body).await;
                assert_refusal(
                    &format!("{path} {content_type:?} {body}"),
                    status,
                    text.as_str(),
                );
            }
        }
        for path in ["/start_profile", "/stop_profile"] {
            let (without_body, _) = post(&app, path, None, "").await;
            let (empty_object, _) = post(&app, path, Some("application/json"), "{}").await;
            assert_eq!(
                without_body, empty_object,
                "{path}: no body and an empty object take the same defaults"
            );
            assert_ne!(
                without_body,
                StatusCode::BAD_REQUEST,
                "{path}: no body is not a refusal"
            );
            let (no_content_type, _) = post(&app, path, None, "{}").await;
            assert_eq!(
                without_body, no_content_type,
                "{path}: an object under no content type is read as no body"
            );
        }
        ctx.shutdown().await;
    }
}
