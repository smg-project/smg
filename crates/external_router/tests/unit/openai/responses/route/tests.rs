//! R1 wire-contract tests: the OpenAI-compat Responses router forwards
//! the caller's request body to the upstream provider by serialising the
//! `ResponsesRequest` value (see [`route_responses`] around the
//! `to_value(&request_body)` site). These tests lock the shape that the
//! post-P1 content-part variants produce, so any future change to the
//! serde layer surfaces here before it reaches an upstream.
use openai_protocol::{
    common::{to_value_exact, Detail},
    responses::{
        Annotation, FileDetail, ResponseContentPart, ResponseInput, ResponseInputOutputItem,
        ResponsesRequest,
    },
};
use serde_json::json;

fn build_request_with_mixed_content() -> ResponsesRequest {
    ResponsesRequest {
        model: "gpt-5.4".to_string(),
        input: ResponseInput::Items(vec![ResponseInputOutputItem::Message {
            id: "msg_r1".to_string(),
            role: "user".to_string(),
            content: vec![
                ResponseContentPart::InputText {
                    text: "what is in this image and this file?".to_string(),
                },
                ResponseContentPart::InputImage {
                    detail: Some(Detail::Auto),
                    file_id: Some("file-img".to_string()),
                    image_url: Some("https://example.com/dog.jpg".to_string()),
                },
                ResponseContentPart::InputFile {
                    detail: Some(FileDetail::High),
                    file_data: Some("JVBERi0xLjQK".to_string()),
                    file_id: Some("file-pdf".to_string()),
                    file_url: Some("https://example.com/report.pdf".to_string()),
                    filename: Some("report.pdf".to_string()),
                },
                ResponseContentPart::Refusal {
                    refusal: "I cannot process that request.".to_string(),
                },
            ],
            status: Some("completed".to_string()),
            phase: None,
        }]),
        ..Default::default()
    }
}

fn serialize_like_router(req: &ResponsesRequest) -> serde_json::Value {
    to_value_exact(req).expect("router serializes ResponsesRequest without error")
}

#[test]
fn router_serialization_keeps_f32_fields_as_the_client_wrote_them() {
    let req: ResponsesRequest = serde_json::from_value(json!({
        "model": "m",
        "input": "hi",
        "temperature": 0.7,
        "top_p": 0.95
    }))
    .expect("responses request");
    let payload = serialize_like_router(&req);
    assert_eq!(payload["top_p"], json!(0.95));
    assert_eq!(payload["temperature"], json!(0.7));
}

#[test]
fn router_serialization_preserves_input_image_fields() {
    let req = build_request_with_mixed_content();
    let payload = serialize_like_router(&req);
    let content = &payload["input"][0]["content"];

    assert_eq!(content[1]["type"], json!("input_image"));
    assert_eq!(content[1]["detail"], json!("auto"));
    assert_eq!(content[1]["file_id"], json!("file-img"));
    assert_eq!(
        content[1]["image_url"],
        json!("https://example.com/dog.jpg")
    );
}

#[test]
fn router_serialization_preserves_input_file_fields() {
    let req = build_request_with_mixed_content();
    let payload = serialize_like_router(&req);
    let content = &payload["input"][0]["content"];

    assert_eq!(content[2]["type"], json!("input_file"));
    assert_eq!(content[2]["detail"], json!("high"));
    assert_eq!(content[2]["file_data"], json!("JVBERi0xLjQK"));
    assert_eq!(content[2]["file_id"], json!("file-pdf"));
    assert_eq!(
        content[2]["file_url"],
        json!("https://example.com/report.pdf")
    );
    assert_eq!(content[2]["filename"], json!("report.pdf"));
}

#[test]
fn router_serialization_preserves_refusal() {
    let req = build_request_with_mixed_content();
    let payload = serialize_like_router(&req);
    let content = &payload["input"][0]["content"];

    assert_eq!(content[3]["type"], json!("refusal"));
    assert_eq!(
        content[3]["refusal"],
        json!("I cannot process that request.")
    );
}

#[test]
fn router_serialization_omits_empty_input_image_fields() {
    let req = ResponsesRequest {
        model: "gpt-5.4".to_string(),
        input: ResponseInput::Items(vec![ResponseInputOutputItem::Message {
            id: "msg_sparse".to_string(),
            role: "user".to_string(),
            content: vec![ResponseContentPart::InputImage {
                detail: None,
                file_id: Some("file-only".to_string()),
                image_url: None,
            }],
            status: None,
            phase: None,
        }]),
        ..Default::default()
    };
    let payload = serialize_like_router(&req);
    let image = &payload["input"][0]["content"][0];

    assert_eq!(image["type"], json!("input_image"));
    assert_eq!(image["file_id"], json!("file-only"));
    assert!(
        image.get("detail").is_none(),
        "detail should be omitted when None"
    );
    assert!(
        image.get("image_url").is_none(),
        "image_url should be omitted when None"
    );
}

#[test]
fn router_serialization_round_trips_typed_annotations_on_output_text() {
    let req = ResponsesRequest {
        model: "gpt-5.4".to_string(),
        input: ResponseInput::Items(vec![ResponseInputOutputItem::Message {
            id: "msg_prior".to_string(),
            role: "assistant".to_string(),
            content: vec![ResponseContentPart::OutputText {
                text: "Here are three citations.".to_string(),
                annotations: vec![
                    Annotation::FileCitation {
                        file_id: "file-1".to_string(),
                        filename: "spec.pdf".to_string(),
                        index: 0,
                    },
                    Annotation::UrlCitation {
                        url: "https://example.com".to_string(),
                        title: "Example".to_string(),
                        start_index: 10,
                        end_index: 24,
                    },
                    Annotation::FilePath {
                        file_id: "file-2".to_string(),
                        index: 2,
                    },
                ],
                logprobs: None,
            }],
            status: Some("completed".to_string()),
            phase: None,
        }]),
        ..Default::default()
    };

    let payload = serialize_like_router(&req);
    let annotations = &payload["input"][0]["content"][0]["annotations"];
    assert_eq!(annotations[0]["type"], json!("file_citation"));
    assert_eq!(annotations[0]["filename"], json!("spec.pdf"));
    assert_eq!(annotations[1]["type"], json!("url_citation"));
    assert_eq!(annotations[1]["url"], json!("https://example.com"));
    assert_eq!(annotations[1]["start_index"], json!(10));
    assert_eq!(annotations[2]["type"], json!("file_path"));
    assert_eq!(annotations[2]["index"], json!(2));
}

#[test]
fn router_serialization_preserves_empty_annotations_on_output_text() {
    let req = ResponsesRequest {
        model: "gpt-5.4".to_string(),
        input: ResponseInput::Items(vec![ResponseInputOutputItem::Message {
            id: "msg_prior".to_string(),
            role: "assistant".to_string(),
            content: vec![ResponseContentPart::OutputText {
                text: "Prior answer.".to_string(),
                annotations: vec![],
                logprobs: None,
            }],
            status: Some("completed".to_string()),
            phase: None,
        }]),
        ..Default::default()
    };

    let payload = serialize_like_router(&req);
    let output_text = &payload["input"][0]["content"][0];

    assert_eq!(output_text["type"], json!("output_text"));
    assert_eq!(output_text["annotations"], json!([]));
}

#[test]
fn router_serialization_preserves_codex_additional_tools_and_agent_message() {
    let input = json!([
        {
            "type": "additional_tools",
            "id": "at_1",
            "role": "developer",
            "tools": [{
                "type": "function",
                "name": "exec_command",
                "parameters": {"type": "object"}
            }]
        },
        {
            "type": "agent_message",
            "id": "am_1",
            "author": "/root",
            "recipient": "/root/sub",
            "content": [
                {"type": "input_text", "text": "Header"},
                {"type": "encrypted_content", "encrypted_content": "gAAAAB-opaque"}
            ]
        }
    ]);
    let req: ResponsesRequest = serde_json::from_value(json!({
        "model": "gpt-5.4",
        "input": input
    }))
    .expect("Codex request parses");

    let payload = serialize_like_router(&req);
    assert_eq!(payload["input"], input);
}

#[tokio::test]
async fn glm53_responses_refuses_none_and_normalizes_valid_efforts() {
    use std::sync::{Arc, Mutex};

    use async_trait::async_trait;
    use axum::{
        body::to_bytes,
        http::{header::CONTENT_TYPE, StatusCode},
        response::Response,
    };
    use smg_data_connector::{
        MemoryConversationItemStorage, MemoryConversationStorage, MemoryResponseStorage,
    };
    use smg_mcp::{McpConfig, McpOrchestrator};

    use super::{route_responses, ResponsesRouterContext};
    use crate::{
        openai::{context::ResponsesComponents, provider::ProviderRegistry},
        tenant::{TenantKey, TenantRequestMeta},
        test_support::StubWorker,
        worker::{ExternalWorker, SelectWorkerRequest, WorkerSource, WorkerStats},
        RetryConfig,
    };

    #[derive(Debug)]
    struct OneWorker(Arc<dyn ExternalWorker>);

    #[async_trait]
    impl WorkerSource for OneWorker {
        async fn select(
            &self,
            _req: &SelectWorkerRequest<'_>,
        ) -> Result<Arc<dyn ExternalWorker>, Response> {
            Ok(Arc::clone(&self.0))
        }

        fn retry_config(&self, _model_id: &str) -> Option<RetryConfig> {
            None
        }

        fn stats(&self) -> WorkerStats {
            WorkerStats::default()
        }

        fn external_workers(&self) -> Vec<Arc<dyn ExternalWorker>> {
            vec![Arc::clone(&self.0)]
        }
    }

    let captured = Arc::new(Mutex::new(Vec::<serde_json::Value>::new()));
    let seen = Arc::clone(&captured);
    let app = axum::Router::new().route(
        "/v1/responses",
        axum::routing::post(move |axum::Json(payload): axum::Json<serde_json::Value>| {
            let seen = Arc::clone(&seen);
            async move {
                seen.lock().unwrap().push(payload);
                (
                    StatusCode::OK,
                    [(CONTENT_TYPE, "application/json")],
                    json!({
                        "id": "resp_ext_glm53",
                        "object": "response",
                        "created_at": 0,
                        "status": "completed",
                        "model": "zai-org/GLM-5.3",
                        "output": []
                    })
                    .to_string(),
                )
            }
        }),
    );
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    #[expect(
        clippy::disallowed_methods,
        reason = "test stub server lives for the duration of the test process"
    )]
    tokio::spawn(async move {
        axum::serve(listener, app).await.unwrap();
    });

    let url = format!("http://{addr}");
    let workers: Arc<dyn WorkerSource> = Arc::new(OneWorker(StubWorker::at(&url)));
    let provider_registry = ProviderRegistry::new();
    let components = Arc::new(ResponsesComponents {
        mcp_orchestrator: Arc::new(
            McpOrchestrator::new(McpConfig::default())
                .await
                .expect("orchestrator"),
        ),
        mcp_format_registry: Default::default(),
        response_storage: Arc::new(MemoryResponseStorage::new()),
        conversation_storage: Arc::new(MemoryConversationStorage::new()),
        conversation_item_storage: Arc::new(MemoryConversationItemStorage::new()),
    });
    let deps = ResponsesRouterContext {
        workers: &workers,
        provider_registry: &provider_registry,
        responses_components: &components,
    };
    let tenant = TenantRequestMeta::new(TenantKey::new("test-glm53"));

    let none_req: ResponsesRequest = serde_json::from_value(json!({
        "model": "zai-org/GLM-5.3",
        "input": "hi",
        "store": false,
        "reasoning": {"effort": "none"}
    }))
    .expect("request");
    let refused = route_responses(&deps, None, &tenant, &none_req, "zai-org/GLM-5.3").await;
    assert_eq!(refused.status(), StatusCode::BAD_REQUEST);
    let bytes = to_bytes(refused.into_body(), usize::MAX).await.unwrap();
    let body: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
    assert_eq!(
        body["error"]["code"], "reasoning_effort_not_allowed",
        "{body}"
    );
    assert_eq!(body["error"]["param"], "reasoning.effort", "{body}");
    assert!(captured.lock().unwrap().is_empty());

    let medium_req: ResponsesRequest = serde_json::from_value(json!({
        "model": "zai-org/GLM-5.3",
        "input": "hi",
        "store": false,
        "reasoning": {"effort": "medium"}
    }))
    .expect("request");
    let served = route_responses(&deps, None, &tenant, &medium_req, "zai-org/GLM-5.3").await;
    assert_eq!(served.status(), StatusCode::OK);

    let glm52_req: ResponsesRequest = serde_json::from_value(json!({
        "model": "zai-org/GLM-5.2",
        "input": "hi",
        "store": false,
        "reasoning": {"effort": "none"}
    }))
    .expect("request");
    let served = route_responses(&deps, None, &tenant, &glm52_req, "zai-org/GLM-5.2").await;
    assert_eq!(served.status(), StatusCode::OK);

    let seen = captured.lock().unwrap();
    assert_eq!(seen.len(), 2);
    assert_eq!(seen[0]["reasoning"]["effort"], "high");
    assert_eq!(seen[1]["reasoning"]["effort"], "none");
}
